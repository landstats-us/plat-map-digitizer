"""Reproducible verification and labeling script for Montville, ME tax-map sheet 07.

Reads rectified scan `data/montville/rectified/07.png`, extracts connected white
parcel components cleanly (recovering four parcels dropped by `vectorize.py`'s
MultiPolygon/hierarchy filter: `7-29-1`, `7-18-1`, `7-29` north of stream, and
`7-23-1-1`), validates topology and internal overlaps, cross-checks against the
2026 tax roll, and writes `data/montville/work/07.verified.json` and
`qa/montville/07_verified.png`.
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "07"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
PARCEL_SEEDS = [
    # --- Main Sheet 07 lots ---
    (3494, 549, "07", "1", "1", True, "Roll 7-1 = 12.0 ac (continues onto sheets 06 and 04)"),
    (3054, 411, "07", "2-1", "2.1", True, "Roll 7-2-1 = 18.0 ac (continues onto sheet 04)"),
    (3429, 686, "07", "2-2", "2.2", False, "Roll 7-2-2 = 2.0 ac"),
    (2958, 669, "07", "3", "3", False, "Roll 7-3 = 0.5 ac"),
    (2769, 296, "07", "4-1", "4.1", True, "Roll 7-4-1 = 4.6 ac (continues onto sheet 04)"),
    (2545, 220, "07", "4-2", "4.2", True, "Roll 7-4-2 = 20.5 ac (continues onto sheet 04)"),
    (2727, 548, "07", "5", "5", False, "Roll 7-5 = 5.2 ac (Town) + 1.5 ac (Lamont) secondary account"),
    (2484, 508, "07", "6", "6", False, "Roll 7-6 = 4.2 ac; sub-account 7-6-ON links here"),
    (2348, 420, "07", "7", "7", False, "Roll 7-7 = 11.0 ac"),
    (2020, 584, "07", "8", "8", False, "Roll 7-8 = 2.0 ac"),
    (2102, 461, "07", "9", "9", False, "Roll 7-9 = 0.93 ac (North Montville Baptist Church)"),
    (2202, 383, "07", "10", "10", False, "Roll 7-10 = 1.0 ac"),
    (1221, 496, "07", "11", "11", True, "Roll 7-11 = 149.0 ac (continues onto sheet 04)"),
    (516, 1262, "07", "13-1-1-1", "13.1.1", False, "Printed 13.1.1; roll 7-13-1-1-1 = 4.5 ac"),
    (271, 533, "07", "13-1-1-2", "13.1.1.2", True, "Roll 7-13-1-1-2 = 45.0 ac (continues onto sheets 04 and 08)"),
    (188, 1306, "07", "13-1-2", "13.1.2", True, "Roll 7-13-1-2 = 16.0 ac (continues onto sheet 08)"),
    (112, 1480, "07", "13-2", "13.2", True, "Roll 7-13-2 = 9.38 ac (continues onto sheet 08)"),
    (246, 938, "07", "13-3", "13.3", True, "Roll 7-13-3 = 30.0 ac (continues onto sheet 08)"),
    (248, 1577, "07", "14", "14", False, "Roll 7-14 = 1.18 ac"),
    (1043, 1091, "07", "15", "15", False, "Roll 7-15 = 2.0 ac"),
    (884, 1485, "07", "16", "16", False, "Roll 7-16 = 7.0 ac"),
    (1100, 1300, "07", "17", "17", False, "Roll 7-17 = 6.0 ac"),
    (1342, 1276, "07", "17-1", "17.1", False, "Roll 7-17-1 = 1.57 ac"),
    # 7-18 main body + two pockets across Halfmoon Stream along exact SW/SE line extensions (total 34.3 vs 36.0 ac)
    (2118, 1613, "07", "18", "18", False, "Main body of 7-18 (roll = 36.0 ac)"),
    (2716, 2157, "07", "18", "18", False, "7-18 pocket south of Halfmoon Stream (continuation of 36/18 line)"),
    (3060, 1992, "07", "18", "18", False, "7-18 SE wedge south of Halfmoon Stream between 10-2 and 31-1"),
    (1549, 1145, "07", "18-1", "18.1", False, "Recovered CC (contains dashed Clarence Lane); roll 7-18-1 = 10.0 ac"),
    (1794, 872, "07", "19", "19", False, "Roll 7-19 = 14.0 ac"),
    (2179, 837, "07", "20", "20", False, "Roll 7-20 = 3.0 ac"),
    (2175, 1387, "07", "21-1", "21.1", False, "Roll 7-21-1 = 54.17 ac"),
    (2539, 1489, "07", "21-2", "21.2", False, "Roll 7-21-2 = 10.83 ac"),
    (2726, 912, "07", "23-1", "23.1", False, "Printed 23.1; not separate in 2026 roll"),
    (2906, 1339, "07", "23-1-1", "23.1.1", False, "Recovered CC (550.1'x333.79' ~4.2 ac); roll 7-23-1-1 = 2.5 ac"),
    (2781, 1180, "07", "23-1-2", "23.1.2", False, "Roll 7-23-1-2 = 2.5 ac"),
    (2688, 1403, "07", "23-2", "23.2", False, "Roll 7-23-2 = 11.0 ac (2022 deed w/ 7-25-1, map shows 5.9 ac)"),
    (1293, 890, "07", "24", "24", False, "Roll 7-24 = 2.0 ac"),
    (2801, 1062, "07", "25", "25", False, "Printed 25; roll has 7-25-1 (9.3 ac, Morrison) instead of 7-25"),
    (2881, 1076, "07", "25-2", "25.2", False, "Printed 25.2; absent from 2026 roll (likely combined into 7-25-1)"),
    (2852, 867, "07", "26", "26", False, "Roll 7-26 = 1.27 ac"),
    (2991, 933, "07", "28", "28", False, "Roll 7-28 = 2.9 ac"),
    # 7-29 (south of stream, tiny strip along Hwy, north of stream; continues onto sheet 06)
    (3358, 1676, "07", "29", "29", True, "Main 7-29 south of Halfmoon Stream (continues onto sheet 06)"),
    (3355, 1284, "07", "29", "29", True, "Recovered CC; 7-29 north of Halfmoon Stream"),
    (3111, 1709, "07", "29", "29", True, "7-29 tiny piece west of N Mtn Valley Hwy across Halfmoon Stream"),
    # 7-29-1 (main CC north of stream + #39 south of stream; continues onto sheet 06)
    (3101, 987, "07", "29-1", "29.1", True, "Recovered CC; main 7-29-1 (continues onto sheet 06)"),
    (3540, 1339, "07", "29-1", "29.1", True, "7-29-1 corner south of Halfmoon Stream matching 06 7-29.1"),
    (3384, 2003, "07", "30", "30", True, "Roll 7-30 = 20.0 ac (continues onto sheets 06 and 09)"),
    (3175, 2077, "07", "31-1", "31.1", False, "Roll 7-31-1 = 4.0 ac (Town of Montville)"),
    (3268, 2250, "07", "31-2", "31.2", False, "Roll 7-31-2 = 4.0 ac"),
    (1938, 1199, "07", "32", "32", False, "Roll 7-32 = 2.0 ac"),
    (1099, 1865, "07", "33-1-1", "33.1", True, "Roll 7-33-1-1 = 94.0 ac (continues onto sheet 10; includes faint erased '10-3' annotation at bottom edge)"),
    (310, 1943, "07", "33-2", "33.2", False, "Roll 7-33-2 = 10.0 ac"),
    (605, 2124, "07", "33-2-1", "33.2.1", True, "Roll 7-33-2-1 = 45.0 ac (continues onto sheet 10)"),
    (2572, 576, "07", "34", "34", False, "Roll 7-34 = 1.6 ac (Town of Montville)"),
    (1787, 1772, "07", "36", "36", False, "Roll 7-36 = 37.5 ac"),
    (700, 1272, "07", "38", "38", False, "Roll 7-38 = 1.0 ac"),
    (720, 1171, "07", "40", "40", False, "Roll 7-40 = 1.5 ac"),
    (1148, 979, "07", "41", "41", False, "Roll 7-41 = 2.4 ac"),
    (843, 984, "07", "42", "42", False, "Roll 7-42 = 5.2 ac (map shows 8.9 ac; faint erased internal line)"),

    # --- Cross-sheet matchline partials ---
    (3557, 62, "03", "5", "3-5", True, "Cross-sheet from map 03/04 (printed 3-5; roll has 3-5-2)"),
    (3284, 256, "04", "20", "4-20", True, "Cross-sheet from map 04 (printed 4-20)"),
    (1850, 110, "04", "30", "4-30", True, "Cross-sheet from map 04 (printed 4-30)"),
    (2147, 27, "04", "31", "4-31", True, "Cross-sheet from map 04 (printed 4-31)"),
    (3595, 681, "06", "8", "6-8", True, "Cross-sheet arrow from printed '6-8' label (north tip)"),
    (3585, 825, "06", "8", "6-8", True, "Cross-sheet arrow from printed '6-8' label (south edge)"),
    (38, 140, "08", "1", "8-1", True, "Cross-sheet from map 08 (printed 8-1)"),
    (36, 2009, "08", "6", "8-6", True, "Cross-sheet from map 08 (printed 8-6)"),
    (3564, 2285, "09", "2", "9-2", True, "Cross-sheet from map 09 (printed 9-2; absent from 2026 roll)"),
    (3123, 2284, "10", "1", "10-1", True, "Cross-sheet from map 10 (printed 10-1)"),
    (2898, 2229, "10", "2", "10-2", True, "Cross-sheet from map 10 (printed 10-2 south of Halfmoon Stream)"),
    (2303, 2259, "10", "2", "10-2", True, "Cross-sheet 10-2 wedge north of Halfmoon Stream (east of 10-3)"),
    (17, 2318, "10", "5-1", "10-5.1", True, "Cross-sheet from map 10 (printed 10-5.1)"),
    (283, 2260, "10", "5-2", "10-5", True, "Cross-sheet from map 10 (printed 10-5; matches 10 #0 labeled 5.2 = roll 10-5-2)"),
]

DROP_SEEDS = [
    (2939, 1005, "Road ribbon network (Halldale Rd, Randlett Rd, N Mtn Valley Hwy)"),
    (3413, 800, "Morse Road east ribbon"),
    (3167, 763, "Morse Road text ribbon ('Morse')"),
    (3214, 762, "Morse Road text ribbon ('Road')"),
]


def _pick_cc(cc: np.ndarray, x: int, y: int) -> int:
    H, W = cc.shape
    c = int(cc[y, x])
    if c > 0:
        return c
    for r in range(1, 20):
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        sub = cc[y0:y1, x0:x1]
        nz = sub[sub > 0]
        if nz.size:
            return int(np.bincount(nz).argmax())
    raise ValueError(f"No white CC near ({x}, {y})")


def _cc_to_poly(cc: np.ndarray, cid: int, stats: np.ndarray) -> Polygon:
    x, y, w, h, _ = stats[cid]
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(cc.shape[1], x + w + pad), min(cc.shape[0], y + h + pad)
    mask = (cc[y0:y1, x0:x1] == cid).astype(np.uint8) * 255
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None or not contours:
        raise ValueError(f"Empty contour for cc={cid}")
    hier = hier[0]
    best = None
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ext = [(round(float(p[0][0] + x0), 1), round(float(p[0][1] + y0), 1)) for p in approx]
        ext.append(ext[0])
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    hr = [(round(float(p[0][0] + x0), 1), round(float(p[0][1] + y0), 1)) for p in ha]
                    hr.append(hr[0])
                    holes.append(hr)
            ch = hier[ch][0]
        g = G.clean_polygonal(Polygon(ext, holes))
        if isinstance(g, MultiPolygon):
            g = max(g.geoms, key=lambda p: p.area)
        if g is not None and (best is None or g.area > best.area):
            best = g
    if best is None or best.is_empty:
        raise ValueError(f"Failed to build valid Polygon for cc={cid}")
    return best


def _poly_rings(poly: Polygon) -> list:
    rings = [[[round(x, 1), round(y, 1)] for x, y in poly.exterior.coords]]
    for intr in poly.interiors:
        rings.append([[round(x, 1), round(y, 1)] for x, y in intr.coords])
    return rings


def _utm_poly(rings: list, sheet: str, tf: dict) -> Polygon:
    ext = [G.rect_px_to_utm(sheet, x, y, tf) for x, y in rings[0]]
    holes = [[G.rect_px_to_utm(sheet, x, y, tf) for x, y in h] for h in rings[1:]]
    g = Polygon(ext, holes)
    return g if g.is_valid else make_valid(g)


def _render_qa(im: np.ndarray, parcels: list[dict], out_path: str):
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] is None:
            col, edge = (200, 215, 245), (0, 120, 220)
        elif p["owner_sheet"] != SHEET:
            col, edge = (235, 205, 235), (160, 0, 140)
        else:
            col, edge = palette[i % len(palette)], (150, 50, 0)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, edge, 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["lot_canon"] is None:
            lbl = f"UNK ({p['calc_acres_utm']:.1f})"
        elif p["owner_sheet"] != SHEET:
            lbl = f"{int(p['owner_sheet'])}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            lbl = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, lbl, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        col_txt = (140, 0, 120) if (p["lot_canon"] and p["owner_sheet"] != SHEET) else ((0, 80, 180) if p["lot_canon"] is None else (120, 0, 0))
        cv2.putText(blended, lbl, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col_txt, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main():
    C.ensure_dirs()
    tf = G.load_mosaic_transform()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))

    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1; ink[-4:, :] = 1; ink[:, :4] = 1; ink[:, -4:] = 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = (1 - ink_closed).astype(np.uint8)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(white)

    claimed: dict[int, str] = {}
    parcels = []
    utm_geoms = []
    for sx, sy, osh, lc, lraw, is_part, note in PARCEL_SEEDS:
        cid = _pick_cc(cc, sx, sy)
        if cid in claimed:
            raise RuntimeError(f"Duplicate CC {cid} for ({osh},{lc}) vs {claimed[cid]}")
        claimed[cid] = f"{osh}-{lc}"
        poly = _cc_to_poly(cc, cid, stats)
        rings = _poly_rings(poly)
        ug = _utm_poly(rings, SHEET, tf)
        ac_utm = round(abs(ug.area) / 4046.8564224, 3)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac_utm,
            "is_partial": bool(is_part),
            "note": note,
            "rings": rings,
        })
        utm_geoms.append(ug)

    dropped_cids = set()
    for sx, sy, reason in DROP_SEEDS:
        cid = _pick_cc(cc, sx, sy)
        if cid in claimed:
            raise RuntimeError(f"Drop seed ({sx},{sy}, {reason}) hit claimed CC {cid} ({claimed[cid]})")
        dropped_cids.add(cid)

    unaccounted = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= MIN_FACE_PX and cid not in claimed and cid not in dropped_cids:
            x, y, w, h = [int(stats[cid, k]) for k in range(4)]
            unaccounted.append((cid, area, [x, y, x + w, y + h]))
    if unaccounted:
        raise RuntimeError(f"Unaccounted CCs >= {MIN_FACE_PX}px on sheet {SHEET}: {unaccounted}")

    invalid = sum(1 for g in utm_geoms if (not g.is_valid or g.is_empty))
    tree = STRtree(utm_geoms)
    overlaps = 0
    max_ov = 0.0
    for i, g in enumerate(utm_geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 0.5:
                overlaps += 1
                max_ov = max(max_ov, inter.area)

    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f)

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(im, parcels, out_png)

    roll = json.load(open(C.TAX_ROLL_JSON))
    roll_by_pid = {}
    for r in roll["records"]:
        if r.get("map_lot") and not r["map_lot"].get("is_sub_acct"):
            roll_by_pid.setdefault(r["parcelid"].upper(), []).append(r)
    by_lot = defaultdict(float)
    partial_lot = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            pid = f"{int(SHEET)}-{p['lot_canon']}".upper()
            by_lot[pid] += p["calc_acres_utm"]
            partial_lot[pid] = partial_lot.get(pid, False) or p["is_partial"]

    print(f"Sheet {SHEET}: wrote {len(parcels)} parcels ({sum(1 for p in parcels if p['owner_sheet']==SHEET and p['lot_canon'])} own-sheet, {sum(1 for p in parcels if p['owner_sheet']!=SHEET)} cross-sheet, {sum(1 for p in parcels if p['lot_canon'] is None)} unlabeled)")
    print(f"  invalid={invalid} overlaps(>0.5m2)={overlaps} (max={max_ov:.2f}m2) dropped_cc={len(dropped_cids)}")
    print(f"  Own-sheet lot comparison vs 2026 roll:")
    for pid in sorted(by_lot):
        recs = roll_by_pid.get(pid, [])
        tac = recs[0]["taxacres"] if recs else None
        flag = "P" if partial_lot[pid] else " "
        ratio = f"{by_lot[pid]/tac:.2f}" if (tac and tac > 0) else "  - "
        print(f"    {pid:12s} [{flag}] calc={by_lot[pid]:6.2f} roll={str(tac):>6s} ratio={ratio}")
    roll_own = sorted(pid for pid in roll_by_pid if pid.startswith(f"{int(SHEET)}-"))
    missing = [pid for pid in roll_own if pid not in by_lot]
    print(f"  Roll lots not on sheet {SHEET}: {missing}")


if __name__ == "__main__":
    main()
