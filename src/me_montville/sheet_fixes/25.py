"""Reproducible extraction, repair, labeling, and verification for Montville, ME map sheet 25.

Fixes applied over raw vectorize.py output:
  1. Seals the diagonal boundary line separating cross-sheet parcels 26-12 and 32-88
     (west edge, merged in raw_polys.json) and seals the bottom-right corner of 24-11.
  2. Keeps all MultiPolygon parts produced by shapely buffer(0) instead of silently
     dropping geom_type != "Polygon" (recovers 25-4-1-2-1-2, 25-22-2, 25-14-2 west of
     Bartlett Stream, and 24-11).
  3. Drops the 'TOWN OF MONTVILLE' top header banner, road ribbons (Center, Morrill,
     North Ridge, Lefty Lane slivers), and neatline artifacts.
  4. Maps cross-sheet matchline partials (13-99 Frye Mt., 19-8, 19-9, 19-12, 24-9,
     24-10, 24-11, 26-12-1, 31-2, 31-3, 31-4-1, 31-5, 31-7, 32-88-2).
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

SHEET = "25"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MIN_PART_PX = 200
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

SEALS = [
    # Split 26-12 (north) from 32-88 (south) along crisp diagonal ink line
    ((0, 1874), (502, 2145), 3, "Seal 26-12 / 32-88 diagonal boundary line"),
    # Ensure bottom-right 24-11 triangle closes cleanly at right & bottom edges
    ((3553, 2398), (3598, 2347), 3, "Seal 24-11 corner boundary line"),
]

DROP_POINTS = [
    (1800, 26, "Top 'TOWN OF MONTVILLE' header banner above north neatline"),
    (1906, 1232, "Center / Morrill / North Ridge Road ribbon"),
    (3521, 1400, "Lefty Lane road ribbon"),
    (3511, 1446, "Lefty Lane dashed ROW sliver"),
    (3484, 1508, "Lefty Lane dashed ROW sliver"),
    (3492, 1462, "Lefty Lane dashed ROW sliver (MultiPolygon part)"),
]

LABELS = [
    # Frye Mt. State Game Management Area -> roll 13-99
    (3350, 378, "13", "99", "Frye Mt. State Game Mgt. Area", True, "Frye Mt. State Game Management Area; roll 13-99"),
    # Sheet 25 own lots
    (2955, 687, "25", "1", "1", False, ""),
    (2454, 548, "25", "2", "2", False, ""),
    (1424, 374, "25", "3-1-1", "3.1.1", False, ""),
    (1137, 252, "25", "3-1-2", "3.1.2", True, "Continues onto map 19"),
    (1924, 565, "25", "3-2", "3.2", False, ""),
    (694, 375, "25", "4", "4", False, ""),
    (869, 519, "25", "4-1-1", "4.1.1", False, ""),
    (1006, 602, "25", "4-1-2-1-3", "4.1.2.1.3", False, "Printed '4.1.2.1.3' on 2021 map; 2026 roll has '4-1-2-1-1' (9.0 ac, Thompson)"),
    (1030, 760, "25", "4-1-2-1-2", "4.1.2.1.2", False, "Recovered MultiPolygon dropped by vectorize.py"),
    (1239, 644, "25", "4-1-2-2", "4.1.2.2", False, ""),
    (339, 656, "25", "5", "5", True, "Continues onto map 26 as '25-5'"),
    (1545, 2137, "25", "6-1-1", "6.1.1", False, ""),
    (1015, 1710, "25", "6-1-2", "6.1.2", False, ""),
    (1758, 2034, "25", "6-2", "6.2", False, ""),
    (1333, 1522, "25", "6-3", "6.3", False, ""),
    (636, 1176, "25", "6-3-1", "6.3.1", False, ""),
    (1730, 1289, "25", "7", "7", False, ""),
    (1933, 996, "25", "8", "8", False, ""),
    (2114, 1216, "25", "9", "9", False, ""),
    (2455, 1094, "25", "10-1", "10.1", False, "Printed '10.1' on map 25; combined with 10.2 on roll as '25-10' (12.0 ac, Lamont)"),
    (2391, 846, "25", "10-2", "10.2", False, "Printed '10.2' on map 25; combined with 10.1 on roll as '25-10' (12.0 ac, Lamont)"),
    (3008, 1251, "25", "11", "11", False, ""),
    (2972, 1384, "25", "12", "12", False, ""),
    (3252, 1398, "25", "13", "13", False, ""),
    (2793, 1427, "25", "14-1-1", "14.1.1", False, ""),
    (3180, 1646, "25", "14-1-2", "14.1.2", False, ""),
    (2896, 1516, "25", "14-1-3", "14.1.3", False, ""),
    (3018, 1620, "25", "14-1-4", "14.1.4", False, ""),
    (2774, 1639, "25", "14-2", "14.2", True, "East of Bartlett Stream; land-hooked to west piece across stream"),
    (2550, 1500, "25", "14-2", "14.2", True, "West of Bartlett Stream (recovered MultiPolygon); land-hooked to east piece of 25-14-2"),
    (2529, 1804, "25", "14-3-1", "14.3.1", False, "Deed/roll variance (calc ~12.1 vs tax 5.0 ac)"),
    (2316, 1596, "25", "15", "15", False, ""),
    (2132, 1644, "25", "16", "16", False, "Union Harvest Grange (exempt)"),
    (1941, 1616, "25", "17", "17", False, ""),
    (1946, 1809, "25", "18", "18", False, ""),
    (929, 2067, "25", "20", "20", True, "Continues onto map 31 as '25-20'"),
    (1494, 2315, "25", "21", "21", True, "Continues onto map 31 as '25-21' (not listed separately in 2026 roll)"),
    (1889, 2240, "25", "22-1", "22.1", True, "Continues onto map 31 as '25-22.1'"),
    (1790, 2280, "25", "22-2", "22.2", True, "Recovered MultiPolygon; continues onto map 31 as '25-22.2'"),
    (1956, 1994, "25", "23", "23", False, ""),
    (2119, 1788, "25", "24", "24", False, "Town House (exempt)"),
    (2158, 2010, "25", "25", "25", False, "Schoolhouse & Town (exempt)"),
    (2190, 1789, "25", "26-1", "26.1", False, ""),
    (2370, 1903, "25", "26-2", "26.2", False, ""),
    (2623, 2228, "25", "28", "28", False, ""),
    (2342, 482, "25", "29", "29", False, ""),
    (1271, 870, "25", "31", "31", False, ""),
    (2434, 2266, "25", "34", "34", False, "Town of Montville (exempt)"),
    (2294, 2236, "25", "34B", "34B", True, "Continues onto map 31 as '25-34B'"),
    (1480, 1090, "25", "36", "36", False, ""),
    # Cross-sheet matchline partials
    (1687, 138, "19", "8", "19-8", True, "Cross-sheet matchline parcel from map 19"),
    (2316, 106, "19", "9", "19-9", True, "Cross-sheet matchline parcel from map 19"),
    (920, 126, "19", "12", "19-12", True, "Cross-sheet matchline parcel from map 19"),
    (3591, 1216, "24", "9", "24-9", True, "Cross-sheet matchline sliver from map 24"),
    (3312, 1853, "24", "10", "24-10", True, "Cross-sheet matchline parcel from map 24"),
    (3582, 2380, "24", "11", "24-11", True, "Cross-sheet matchline corner from map 24 (sealed/recovered MultiPolygon)"),
    (300, 1600, "26", "12-1", "26-12", True, "Cross-sheet matchline parcel from map 26; split from 32-88 via diagonal seal"),
    (3023, 2317, "31", "2", "31-2", True, "Cross-sheet matchline parcel from map 31"),
    (2763, 2215, "31", "3", "31-3", True, "Cross-sheet matchline parcel from map 31"),
    (2508, 2335, "31", "4-1", "31-4", True, "Printed '31-4' on map 25; matches '4.1' (roll 31-4-1) on map 31"),
    (1678, 2380, "31", "5", "31-5", True, "Cross-sheet matchline corner from map 31"),
    (470, 2319, "31", "7", "31-7", True, "Cross-sheet matchline parcel from map 31"),
    (200, 2200, "32", "88-2", "32-88", True, "Cross-sheet matchline parcel from map 32 (roll 32-88-2); split from 26-12"),
]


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
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 150) if p["owner_sheet"] == SHEET else (120, 0, 140), 1, cv2.LINE_AA)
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
            raise RuntimeError(f"LABEL {owner_sh}-{lc} @{x},{y} matched {len(hits)} polys: {hits}")
        idx = hits[0]
        if idx in used_idx:
            raise RuntimeError(f"Poly {idx} double-labeled: {used_idx[idx][:4]} vs {(owner_sh, lc)}")
        used_idx[idx] = (owner_sh, lc, lr, is_part, note)

    for x, y, reason in DROP_POINTS:
        pt = Point(x, y)
        hits = [i for i, p in enumerate(polys) if p.contains(pt)]
        if not hits:
            continue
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
