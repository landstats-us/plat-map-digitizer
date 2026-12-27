"""Reproducible extraction, repair, labeling, and verification for Montville, ME map sheet 24.

Fixes applied over raw vectorize.py output:
  1. Seals 3 faint/broken road-edge segments along Morrill Road (State north edge,
     lot 16 south edge, lot 2.2 south edge) so State, 24-16, and 24-2-2 separate cleanly
     from the Morrill Road ribbon instead of leaking into one 371k-px MultiPolygon.
  2. Keeps all MultiPolygon parts produced by shapely buffer(0) instead of silently
     dropping geom_type != "Polygon" (recovers 24-19 and the newly sealed parcels).
  3. Drops outside-town Morrill area, road ribbons (Morrill, Pierce Hill, Howes, Frye Mtn),
     Thompson Brook water ribbons, digit-'0' loop inside '20', and neatline border slivers.
  4. Maps cross-sheet matchline partials (18-7, 18-8, 18-12, 25-1, 30-1, 13-99 Frye Mt.).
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
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "24"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MIN_PART_PX = 200
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Exact road-edge ink seals verified against rectified/24.png: (p1, p2, thickness, reason)
SEALS = [
    # State parcel NW edge along south side of Morrill Road
    ((565, 1083), (845, 1022), 3, "Seal State NW edge along Morrill Rd south line"),
    ((845, 1022), (1125, 860), 3, "Seal State NW edge along Morrill Rd bend"),
    ((1125, 860), (1266, 796), 3, "Seal State N edge along Morrill Rd south line"),
    # Lot 24-16 SE edge along north side of Morrill Road
    ((1753, 795), (1935, 783), 3, "Seal 24-16 SE edge along Morrill Rd north line"),
    ((1935, 783), (2400, 618), 3, "Seal 24-16 SE edge along Morrill Rd north line"),
    # Lot 24-2-2 SW edge along north side of Morrill Road
    ((2933, 723), (3209, 859), 3, "Seal 24-2-2 SW edge along Morrill Rd north line"),
]

# Non-parcel faces to drop, keyed by interior pixel (x, y)
DROP_POINTS = [
    (3250, 1410, "Town of Morrill (outside Montville town line)"),
    (1500, 775, "Morrill Road ribbon"),
    (824, 1011, "Morrill Road west segment north of State"),
    (2170, 343, "Pierce Hill Road ribbon"),
    (297, 1144, "Morrill Road west ribbon"),
    (575, 2230, "Howes Road south ribbon"),
    (3152, 276, "Frye Mountain Road ribbon"),
    (3338, 721, "Frye Mountain Road east ribbon"),
    (3310, 634, "Text loop inside Frye Mtn Rd 'Rd.'"),
    (2051, 2255, "Thompson Brook water ribbon (south)"),
    (2434, 2000, "Thompson Brook water ribbon (east)"),
    (2377, 2111, "Thompson Brook crossing at 24-12/24-20 line"),
    (1604, 36, "Dashed Pierce Hill Rd ROW sliver between State and Cem."),
    (2612, 1020, "Inside loop of digit '0' in printed '20'"),
    (238, 2392, "Bottom-left neatline border sliver"),
    (3520, 2394, "Bottom-right neatline border sliver"),
    (3360, 2393, "Bottom neatline sliver (if any)"),
    (3420, 2393, "Bottom neatline sliver (if any)"),
]

# Visually verified parcel labels: (x, y, owner_sheet, lot_canon, lot_raw, is_partial, note)
LABELS = [
    # Frye Mt. State Game Management Area -> roll 13-99 (2,725 ac)
    (489, 512, "13", "99", "State Frye Mt.", True, "Frye Mt. State Game Management Area; roll 13-99"),
    (1570, 18, "13", "99", "State", True, "Small north tip of State land beside Cem. north of Pierce Hill Rd"),
    (1050, 1000, "13", "99", "State", True, "State of Maine land south of Morrill Rd (confirmed inside MDIFW Frye Mountain WMA IFW_ID 0333001; dissolves into 13-99)"),
    # Unnumbered exempt Cemetery parcel
    (1681, 48, "24", None, "Cem.", False, "Cemetery north of Pierce Hill Rd (exempt, unnumbered)"),
    # Sheet 24 own lots
    (2746, 248, "24", "2-1-1-1", "2.1.1.1", True, "Continues onto map 18 as '24-2.1.1'"),
    (2850, 516, "24", "2-1-1-2", "2.1.1.2", False, ""),
    (3018, 340, "24", "2-1-2", "2.1.2", False, ""),
    (3020, 710, "24", "2-2", "2.2", False, "Sealed along Morrill Rd north line"),
    (3168, 614, "24", "2-2-1", "2.2.1", False, ""),
    (2664, 551, "24", "3", "3", False, ""),
    (2595, 96, "24", "4", "4", True, "Continues onto map 18 as '24-4'"),
    (1513, 443, "24", "5", "5", False, ""),
    (1273, 1106, "24", "7", "7", False, ""),
    (583, 1222, "24", "8", "8", False, ""),
    (242, 972, "24", "9", "9", True, "Tiny corner continues onto map 25 as '24-9'"),
    (437, 1746, "24", "10", "10", True, "Continues onto map 25 as '24-10'"),
    (339, 2210, "24", "11", "11", True, "Tiny corner continues onto map 25 as '24-11' and map 31"),
    (1374, 1896, "24", "12", "12", True, "Continues onto map 30 as '24-12'"),
    (2190, 2269, "24", "12", "12", True, "East hook of 24-12 across Thompson Brook; continues onto map 30 as '24-12'"),
    (1727, 1320, "24", "13", "13", False, "Deed/roll variance vs 24-20 (both Curtz, Jacob)"),
    (1586, 984, "24", "14", "14", False, ""),
    (2000, 620, "24", "16", "16", False, "Sealed along Morrill Rd north line"),
    (2430, 548, "24", "17", "17", False, ""),
    (3291, 216, "24", "18", "18", True, "Continues onto map 18 as '24-18'"),
    (3350, 560, "24", "19", "19", False, "Recovered MultiPolygon part dropped by vectorize.py"),
    (2604, 1334, "24", "20", "20", True, "Main body of 24-20 (west of Thompson Brook & Morrill town line)"),
    (2449, 2048, "24", "20", "20", True, "East hook of 24-20 across Thompson Brook west of Morrill town line"),
    (2343, 346, "24", "21", "21", False, ""),
    # Cross-sheet matchline partials
    (2118, 144, "18", "7", "18-7", True, "Cross-sheet matchline parcel from map 18"),
    (3009, 74, "18", "8", "18-8", True, "Cross-sheet matchline parcel from map 18"),
    (3515, 210, "18", "12", "18-12", True, "Cross-sheet matchline parcel from map 18"),
    (32, 950, "25", "1", "25-1", True, "Cross-sheet matchline parcel from map 25"),
    (806, 2288, "30", "1", "30-1", True, "Cross-sheet matchline parcel from map 30"),
]


def _poly_rings_px(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    holes = [[[round(float(x), 1), round(float(y), 1)] for x, y in r.coords] for r in poly.interiors]
    return [ext] + holes


def _poly_utm(poly: Polygon, tf: dict) -> Polygon:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in r.coords] for r in poly.interiors]
    g = G.clean_polygonal(Polygon(ext, holes))
    return g


def _extract_polys(im_gray: np.ndarray) -> list[Polygon]:
    H, W = im_gray.shape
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
        if hier[idx][3] != -1:
            continue
        if cv2.contourArea(cnt) < MIN_FACE_PX:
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
        if not r.get("map_lot"):
            continue
        pid = r["parcelid"].upper()
        out.setdefault(pid, []).append(r)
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
        if p["owner_sheet"] != SHEET:
            col = (210, 210, 250)
        elif p["lot_canon"] is None:
            col = (215, 215, 215)
        else:
            col = pal[i % len(pal)]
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
        if p["lot_canon"]:
            lbl = p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}"
        else:
            lbl = p["lot_raw"] or "UNK"
        if p["is_partial"]:
            lbl += "*"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(2, cx - 34), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        col = (0, 0, 150) if p["owner_sheet"] == SHEET else (120, 0, 140)
        if p["lot_canon"] is None:
            col = (40, 40, 40)
        cv2.putText(blended, tag, (max(2, cx - 34), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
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
        hits = sorted([i for i, p in enumerate(polys) if p.contains(pt)], key=lambda i: polys[i].area)
        if not hits:
            raise RuntimeError(f"LABEL {owner_sh}-{lc} @{x},{y} matched 0 polys")
        idx = hits[0]
        if idx in used_idx:
            raise RuntimeError(f"Poly {idx} double-labeled: {used_idx[idx][:4]} vs {(owner_sh, lc)}")
        used_idx[idx] = (owner_sh, lc, lr, is_part, note)

    for x, y, reason in DROP_POINTS:
        pt = Point(x, y)
        hits = sorted([i for i, p in enumerate(polys) if p.contains(pt)], key=lambda i: polys[i].area)
        if not hits:
            continue  # optional border sliver absent after seals
        idx = hits[0]
        if idx in used_idx:
            raise RuntimeError(f"DROP_POINT @{x},{y} ({reason}) hit labeled poly {idx} {used_idx[idx][:4]}")
        dropped_idx.add(idx)

    unmapped = []
    for i, p in enumerate(polys):
        if i not in used_idx and i not in dropped_idx:
            rp = p.representative_point()
            unmapped.append((i, round(p.area), [round(v) for v in p.bounds], (round(rp.x, 1), round(rp.y, 1))))
    if unmapped:
        print(f"ERROR Sheet {SHEET} unmapped polys ({len(unmapped)}):")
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
        if ug is None or not ug.is_valid or ug.is_empty:
            raise RuntimeError(f"Invalid UTM geom for {owner_sh}-{lc} poly {i}")
        ac_utm = round(ug.area / 4046.8564224, 3)
        parcels.append({
            "owner_sheet": owner_sh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": ac_utm,
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings_px(p),
        })
        utm_geoms.append(ug)

    # Validate internal geometry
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
    vp = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(vp, "w") as f:
        json.dump(out_json, f, indent=2)
    qp = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(im_gray, parcels, qp)

    # Summary vs expected_roll
    own_by_lot = Counter()
    own_ac = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            own_by_lot[p["lot_canon"]] += 1
            own_ac[p["lot_canon"]] = own_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    exp_lots = set(exp["lots"].keys())
    missing = sorted(exp_lots - set(own_by_lot.keys()))
    extra = sorted(set(own_by_lot.keys()) - exp_lots)
    print(f"Sheet {SHEET}: {len(parcels)} parcels ({sum(1 for p in parcels if p['owner_sheet']==SHEET)} own, {sum(1 for p in parcels if p['owner_sheet']!=SHEET)} cross-sheet), invalid={invalid}, overlaps={ov_cnt} (max={max_ov:.2f} m2)")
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
