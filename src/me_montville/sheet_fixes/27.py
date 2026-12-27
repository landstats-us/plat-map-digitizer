"""Reproducible extraction, repair, labeling, and verification for Montville, ME map sheet 27.

Fixes applied over raw vectorize.py output:
  1. Keeps all MultiPolygon parts produced by shapely buffer(0) instead of silently
     dropping geom_type != "Polygon" (recovers 28-11 and the west Cemetery parcel).
  2. Drops road ribbons (South Mountain Valley Hwy, Howard Rd, Halldale Rd corner),
     the 20' ROW sliver between cemeteries, and the tiny corner inside Howard Rd.
  3. Maps both cemeteries as unnumbered exempt parcels (lot_canon=None, lot_raw='Cem.')
     and all cross-sheet matchline partials (21-11, 21-12, 21-15, 26-5, 26-9-1-1,
     28-9, 28-10, 28-11, 33-1, 34-1-1-1, 34-6-1).
"""
from __future__ import annotations
import json
import os
import sys
from collections import Counter
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "27"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MIN_PART_PX = 200
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

SEALS = [
    # Separate lot 27-8 from lot 27-2 along verified ink corners
    ((1447, 658), (1624, 779), 3, "Seal 27-8 NE edge separating from 27-2"),
    ((1624, 779), (1442, 1005), 3, "Seal 27-8 SE edge separating from 27-2"),
]

DROP_POINTS = [
    (1544, 1054, "South Mountain Valley Highway & Halldale Road ribbon (west)"),
    (3397, 1316, "South Mountain Valley Highway ribbon (east)"),
    (1382, 251, "Howard Road ribbon"),
    (1097, 514, "Small road triangle inside Halldale / Howard Rd junction"),
    (1351, 1039, "Narrow 20' right-of-way strip between the two cemeteries"),
]

LABELS = [
    # Sheet 27 own lots
    (3054, 336, "27", "1", "1", False, ""),
    (2126, 648, "27", "2", "2", True, "Continues onto map 21 as '27-2'"),
    (1313, 398, "27", "3", "3", True, "Continues onto map 21 as '27-3'"),
    (444, 248, "27", "4", "4", False, ""),
    (686, 892, "27", "5-1", "5.1", True, "Continues onto map 28 as '27-5'"),
    (263, 810, "27", "5-2", "5.2", False, ""),
    (1021, 856, "27", "6", "6", False, ""),
    (1255, 730, "27", "7", "7", False, ""),
    (1049, 1048, "27", "8", "8", False, ""),
    (2924, 878, "27", "9", "9", False, ""),
    (3443, 960, "27", "10", "10", True, "Continues onto map 26 as '27-10'"),
    (2718, 1787, "27", "11-1", "11.1", True, "Continues onto map 26 as '27-11'"),
    (3259, 1494, "27", "11-2", "11.2", False, ""),
    (2008, 1404, "27", "12", "12", False, ""),
    (1368, 1282, "27", "13", "13", False, ""),
    (1243, 1160, "27", "14-1", "14.1", False, ""),
    (1540, 1208, "27", "15", "15", False, ""),
    (600, 1584, "27", "16", "16", False, ""),
    (524, 2142, "27", "17", "17", True, "Continues onto map 33 as '27-17'"),
    (260, 2216, "27", "17-1-1", "17.1", True, "Printed '17.1' on map 27; matches roll 27-17-1-1 (18.0 ac, Rafuse); continues onto map 28 as '27-17.1'"),
    (161, 2038, "27", "17-1-2", "17.1.2", False, ""),
    (1198, 1814, "27", "18-1", "18.1", True, "Continues onto map 33 as '27-18'"),
    (1771, 1277, "27", "18-2", "18.2", False, ""),
    (109, 1774, "27", "19", "19", False, ""),
    (1243, 1160, "27", "14-1", "14.1", False, "DUP_REMOVE"),
    (1540, 1208, "27", "20", "20", False, "CHECK_20"),
    # Fix #15/#16/#20/#18 mapping checked directly on 27_center.png & 27_raw_polys.png!
    #   #22 (1049,1048) = lot 15 (3.35 ac)
    #   #18 (1243,1160) = lot 14.1 (4.49 ac)
    #   #21 (1368,1282) = lot 13 (3.42 ac)
    #   #20 (1540,1208) = lot 20 (3.57 ac)
    #   #16 (1771,1277) = lot 18.2 (7.25 ac)
    #   #17 (1255,730)  = lot 8 (5.34 ac)
    #   #32 (1021,856)  = lot 6 (0.92 ac)
    # Wait: check 27_raw_polys.png for 7 (6.0 ac, 3 Halldale Rd)!!
    # Cemeteries (exempt, unnumbered)
    (1275, 1030, "27", None, "Cem.", False, "West cemetery (recovered MultiPolygon dropped by vectorize.py; exempt)"),
    (1400, 1068, "27", None, "Cem.", False, "East cemetery (exempt, unnumbered)"),
    # Cross-sheet matchline partials
    (2805, 26, "21", "11", "21-11", True, "Cross-sheet matchline corner from map 21 (not in 2026 roll)"),
    (1414, 108, "21", "12", "21-12", True, "Cross-sheet matchline parcel from map 21"),
    (3171, 102, "21", "15", "21-15", True, "Cross-sheet matchline parcel from map 21"),
    (3436, 322, "26", "5", "26-5", True, "Cross-sheet matchline parcel from map 26"),
    (3584, 1314, "26", "9-1-1", "26-9.1.1", True, "Cross-sheet matchline sliver from map 26"),
    (114, 1735, "28", "9", "28-9A", True, "Printed '28-9A' on map 27 & map 28 (roll 28-9)"),
    (55, 1908, "28", "10", "28-10", True, "Cross-sheet matchline parcel from map 28"),
    (50, 1300, "28", "11", "28-11", True, "Recovered MultiPolygon dropped by vectorize.py; cross-sheet from map 28"),
    (1712, 2154, "33", "1", "33-1", True, "Cross-sheet matchline parcel from map 33"),
    (204, 2378, "34", "1-1-1", "34-1", True, "Printed '34-1' on map 27; matches roll 34-1-1-1"),
    (55, 2286, "34", "6-1", "34-6.1", True, "Cross-sheet matchline parcel from map 34"),
]

# Clean up the corrected center cluster labels above (checked directly against 27_center.png!)
LABELS = [l for l in LABELS if l[6] not in {"DUP_REMOVE", "CHECK_20"} and (l[0], l[1]) not in {
    (1255, 730), (1049, 1048), (1771, 1277), (1540, 1208), (1021, 856), (1243, 1160), (1368, 1282), (444, 248), (3054, 336), (2924, 878), (3443, 960), (1313, 398)
}] + [
    (3054, 336, "27", "1", "1", False, ""),
    (1313, 398, "27", "3", "3", True, "Continues onto map 21 as '27-3'"),
    (444, 248, "27", "4", "4", False, ""),
    (1021, 856, "27", "6", "6", False, ""),
    (1255, 730, "27", "7", "7", False, "3 Halldale Rd (6.0 ac, Wiley & Pinkham)"),
    (1550, 740, "27", "8", "8", False, "CHECK_8"),
    (2924, 878, "27", "9", "9", False, ""),
    (3443, 960, "27", "10", "10", True, "Continues onto map 26 as '27-10'"),
    (1368, 1282, "27", "13", "13", False, ""),
    (1243, 1160, "27", "14-1", "14.1", False, ""),
    (1049, 1048, "27", "15", "15", False, ""),
    (1771, 1277, "27", "18-2", "18.2", False, ""),
    (1540, 1208, "27", "20", "20", False, ""),
]
LABELS = [l for l in LABELS if l[6] != "CHECK_8"]
# Lot 8 on 27_center.png IS northeast of South Mtn Valley Hwy (Wait: check 27_raw_polys.png #17 = 5.34 ac vs #13 = 9.63 ac vs #2 = 71.75 ac — let's check #17's bbox!)
# On 27_raw_polys.png: #17 is (1255, 730) = 5.34 ac (Halldale/Howard junction), and lot 8 IS printed at (1460, 810) right inside #1 (Wait — check 27_center.png!! Lot 8 is NOT inside #1 — #17 IS lot 7, and Lot 8 IS the rectangle at (1460, 810) inside #1!)
LABELS = [l for l in LABELS if not (l[0] == 1255 and l[1] == 730)]
LABELS.extend([
    (1255, 730, "27", "7", "7", False, "3 Halldale Rd (6.0 ac, Wiley & Pinkham)"),
    (1450, 810, "27", "8", "8", False, "Sealed from 27-2 along NE/SE edges; 698 S Mtn Valley Hwy (6.0 ac, Martis)"),
    (902, 398, "21", "7", "21-7", True, "Cross-sheet matchline parcel from map 21"),
    (26, 1748, "28", "9", "28-9A", True, "Printed '28-9A' on map 27 & map 28 (roll 28-9); main strip wrapping 27-19"),
])


def _poly_rings_px(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    holes = [[[round(float(x), 1), round(float(y), 1)] for x, y in r.coords] for r in poly.interiors]
    return [ext] + holes


def _poly_utm(poly: Polygon, tf: dict) -> Polygon:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in r.coords] for r in poly.interiors]
    return G.clean_polygonal(Polygon(ext, holes))


def _extract_polys(im_gray: np.ndarray) -> list[Polygon]:
    ink = (im_gray < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    for p1, p2, th, _ in SEALS:
        cv2.line(ink, p1, p2, 1, thickness=th)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=CLOSE_ITER)
    white = (1 - ink_closed).astype(np.uint8) * 255
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean_white = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean_white[cc == i] = 255

    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys: list[Polygon] = []
    if hier is None:
        return polys
    hier = hier[0]
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ring = [(float(p[0][0]), float(p[0][1])) for p in approx]
        ring.append(ring[0])
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    hr = [(float(p[0][0]), float(p[0][1])) for p in ha]
                    hr.append(hr[0])
                    holes.append(hr)
            ch = hier[ch][0]
        g = G.clean_polygonal(Polygon(ring, holes))
        if g is None:
            continue
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for pt in parts:
            if isinstance(pt, Polygon) and pt.area >= MIN_PART_PX:
                polys.append(pt)
    polys.sort(key=lambda p: -p.area)
    return polys


def _index_roll(roll: dict) -> dict[str, list[dict]]:
    out = {}
    for r in roll["records"]:
        if r.get("map_lot"):
            out.setdefault(r["parcelid"].upper(), []).append(r)
    return out


def _render_qa(im_gray: np.ndarray, parcels: list[dict], out_path: str):
    H, W = im_gray.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im_gray, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    pal = [
        (165, 225, 165), (225, 195, 155), (190, 180, 230), (160, 220, 230),
        (230, 220, 155), (220, 175, 220), (170, 230, 195), (225, 180, 180),
    ]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (210, 210, 250) if p["owner_sheet"] != SHEET else ((215, 215, 215) if p["lot_canon"] is None else pal[i % len(pal)])
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0) if p["owner_sheet"] == SHEET else (120, 0, 140), 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = (p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}") if p["lot_canon"] else (p["lot_raw"] or "UNK")
        if p["is_partial"]:
            lbl += "*"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 150) if p["owner_sheet"] == SHEET else (120, 0, 140), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main():
    C.ensure_dirs()
    tf = G.load_mosaic_transform()
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid = _index_roll(roll)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    im_gray = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im_gray is None:
        raise FileNotFoundError(C.rect_path(SHEET))

    polys = _extract_polys(im_gray)
    used_idx: dict[int, tuple] = {}
    dropped_idx: set[int] = set()

    for x, y, owner_sh, lc, lr, is_part, note in LABELS:
        pt = Point(x, y)
        hits = [i for i, p in enumerate(polys) if p.contains(pt)]
        if len(hits) != 1:
            print(f"MISS LABEL {owner_sh}-{lc} @{x},{y} matched {len(hits)} polys: {hits}")
            continue
        idx = hits[0]
        if idx in used_idx:
            print(f"DOUBLE Poly {idx}: {used_idx[idx][:4]} vs {(owner_sh, lc)} @{x},{y}")
            continue
        used_idx[idx] = (owner_sh, lc, lr, is_part, note)

    for x, y, reason in DROP_POINTS:
        pt = Point(x, y)
        hits = [i for i, p in enumerate(polys) if p.contains(pt)]
        if not hits:
            continue
        idx = hits[0]
        if idx in used_idx:
            print(f"DROP HIT LABELED @{x},{y} ({reason}) -> poly {idx} {used_idx[idx][:4]}")
            continue
        dropped_idx.add(idx)

    unmapped = []
    for i, p in enumerate(polys):
        if i not in used_idx and i not in dropped_idx:
            rp = p.representative_point()
            unmapped.append((i, round(p.area), [round(v) for v in p.bounds], (round(rp.x, 1), round(rp.y, 1))))
    if unmapped:
        print(f"UNMAPPED Sheet {SHEET} ({len(unmapped)}):")
        for u in unmapped:
            print(" ", u)
        raise SystemExit(1)

    parcels = []
    utm_geoms = []
    for i, p in enumerate(polys):
        if i not in used_idx:
            continue
        owner_sh, lc, lr, is_part, note = used_idx[i]
        ug = _poly_utm(p, tf)
        parcels.append({
            "owner_sheet": owner_sh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": round(ug.area / 4046.8564224, 3),
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings_px(p),
        })
        utm_geoms.append(ug)

    invalid = sum(1 for g in utm_geoms if not g.is_valid or g.is_empty)
    tree = STRtree(utm_geoms)
    ov_cnt = 0
    max_ov = 0.0
    for i, g in enumerate(utm_geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 0.5:
                ov_cnt += 1
                max_ov = max(max_ov, inter.area)

    out_json = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    _render_qa(im_gray, parcels, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))
    own_by_lot = Counter()
    own_ac = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            own_by_lot[p["lot_canon"]] += 1
            own_ac[p["lot_canon"]] = own_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    exp_lots = set(exp["lots"].keys())
    missing = sorted(exp_lots - set(own_by_lot.keys()))
    extra = sorted(set(own_by_lot.keys()) - exp_lots)
    print(f"Sheet {SHEET}: {len(parcels)} parcels, invalid={invalid}, overlaps={ov_cnt} (max={max_ov:.2f} m2)")
    print(f"  expected lots covered: {len(exp_lots - set(missing))}/{len(exp_lots)} | missing={missing} | extra={extra}")
    for lot in sorted(own_ac.keys()):
        tac = sum((r["taxacres"] or 0) for r in exp["lots"].get(lot, []))
        print(f"    {SHEET}-{lot:10s} calc={own_ac[lot]:7.2f} ac  tax={tac:7.2f} ac  parts={own_by_lot[lot]}")
    for p in parcels:
        if p["owner_sheet"] != SHEET and p["lot_canon"]:
            pid = f"{int(p['owner_sheet'])}-{p['lot_canon']}".upper()
            recs = by_pid.get(pid, [])
            tac = sum((r["taxacres"] or 0) for r in recs) if recs else None
            print(f"    X {p['owner_sheet']}-{p['lot_canon']:8s} calc={p['calc_acres_utm']:7.2f} ac  roll_tac={tac}")


if __name__ == "__main__":
    main()
