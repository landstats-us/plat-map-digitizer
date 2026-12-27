"""Reproducible verification and labeling script for Montville, ME tax-map sheet 06.

Reads rectified scan `data/montville/rectified/06.png`, extracts connected white
parcel components cleanly (recovering three parcels dropped by `vectorize.py`'s
MultiPolygon/hierarchy filter: `6-19-2-1`, `7-29-1` north of stream, and `6-10-2`),
validates topology and internal overlaps, cross-checks against the 2026 tax roll,
and writes `data/montville/work/06.verified.json` and `qa/montville/06_verified.png`.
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

SHEET = "06"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
# Seeds come from raw_polys.json rep_pt (plus task-85 verified CCs for recovered faces).
PARCEL_SEEDS = [
    # --- Main Sheet 06 lots ---
    (2494, 439, "06", "1", "1", False, "Roll 6-1 = 45.0 ac"),
    (1600, 228, "06", "2", "2", False, "Roll 6-2 = 18.0 ac"),
    (1241, 344, "06", "3", "3", False, "Roll 6-3 = 15.0 ac"),
    (1044, 616, "06", "4", "4", False, "Roll 6-4 = 3.0 ac"),
    (885, 697, "06", "5", "5", False, "Roll 6-5 = 1.0 ac"),
    # 6-6 split by meandering Halfmoon Stream into 6 pieces (total ~19.3 ac vs roll 19.0 ac)
    (820, 494, "06", "6", "6", False, "Main piece of 6-6 south of Halfmoon Stream"),
    (1103, 112, "06", "6", "6", False, "6-6 north/east bank of Halfmoon Stream"),
    (825, 317, "06", "6", "6", False, "6-6 sliver cut by Halfmoon Stream"),
    (564, 493, "06", "6", "6", False, "6-6 west pocket cut by Halfmoon Stream"),
    (660, 426, "06", "6", "6", False, "6-6 tiny pocket cut by Halfmoon Stream"),
    (1078, 180, "06", "6", "6", False, "6-6 tiny loop along Halfmoon Stream"),
    (395, 758, "06", "7", "7", False, "Roll 6-7 = 8.0 ac"),
    (84, 822, "06", "8", "8", False, "Roll 6-8 = 1.0 ac (continues onto sheet 07)"),
    (245, 526, "06", "8-1", "8.1", False, "Roll 6-8-1 = 7.0 ac"),
    (429, 1121, "06", "10-1", "10-1", False, "Roll 6-10-1 = 1.2 ac; sub-account 6-10-1-ON links here"),
    (362, 1226, "06", "10-2", "10-2", False, "Recovered CC (313.5'x110', roll 6-10-2 = 0.8 ac)"),
    (869, 1384, "06", "11", "11", False, "Roll 6-11 = 37.0 ac"),
    (619, 971, "06", "12", "12", False, "Roll 6-12 = 1.0 ac"),
    (699, 891, "06", "13", "13", False, "Printed 13; absent from 2026 roll (likely merged/retired)"),
    (832, 830, "06", "14", "14", False, "Roll 6-14 = 2.0 ac"),
    (999, 802, "06", "15", "15", False, "Roll 6-15 = 0.83 ac"),
    (1380, 1181, "06", "16", "16", False, "Roll 6-16 = 76.0 ac (includes dashed 'AREA IN DISPUTE' arc)"),
    (2010, 1207, "06", "17-1-1", "17.1.1", False, "Roll 6-17-1-1 = 5.5 ac"),
    (2123, 1137, "06", "17-1-1-2", "17.1.2", False, "Printed 17.1.2; roll 6-17-1-1-2 = 1.1 ac (65 Stewart Rd, Hubbard)"),
    (2001, 1701, "06", "17-1", "17.1", False, "Roll 6-17-1 = 47.0 ac"),
    (1919, 1055, "06", "17-2", "17.2", False, "Roll 6-17-2 = 8.0 ac"),
    (2124, 732, "06", "18", "18", False, "Roll 6-18 = 27.0 ac"),
    (3456, 1814, "06", "19-1", "19.1", False, "Roll 6-19-1 = 10.0 ac (map parcel is 2.9 ac inside Frye Mtn area)"),
    (3134, 1720, "06", "19-2", "19.2.2", False, "Printed 19.2.2; roll 6-19-2 = 30.0 ac (Hebert & Waltz, 111 Stewart Rd)"),
    (2375, 1435, "06", "19-2-1", "19.2.1", False, "Recovered CC; roll 6-19-2-1 = 35.0 ac (Spaulding, 91 Stewart Rd)"),
    (979, 1891, "06", "21", "21", True, "Roll 6-21 = 25.0 ac (continues onto sheet 09)"),
    (1120, 2143, "06", "22-1", "22.1", True, "Roll 6-22-1 = 14.9 ac (continues onto sheet 09)"),
    (1590, 2033, "06", "22-2", "22.2", True, "Roll 6-22-2 = 45.0 ac (continues onto sheet 09)"),
    (464, 1748, "06", "23", "23", True, "Roll 6-23 = 60.0 ac (continues onto sheet 09)"),
    (1676, 896, "06", "24", "24", False, "Roll 6-24 = 15.0 ac"),
    (789, 716, "06", "25", "25", False, "Roll 6-25 = 1.0 ac"),

    # --- Unlabeled drawn parcels / exempt state land / cemetery ---
    (3386, 1254, "13", "99", "Frye Mountain WMA", True, "Frye Mountain State Game Management Area (confirmed by MDIFW surveyed WMA layer IFW_ID 0333001; dissolves into 13-99)"),
    (2556, 1147, "06", None, None, False, "Cemetery (†) in NW corner of 6-19-2-1 (95.6'x78.59'x121.75')"),

    # --- Cross-sheet matchline partials ---
    (2018, 214, "03", "2", "3-2", True, "Cross-sheet from map 03 (printed 3-2, obscured by raw id #16)"),
    (1023, 79, "03", "4-3", "3-4.3", True, "Cross-sheet from map 03 (printed 3-4.3; absent from 2026 roll)"),
    (793, 183, "03", "5-1", "3-5.1", True, "Cross-sheet from map 03 (printed 3-5.1; roll only has 3-5-2)"),
    (371, 233, "03", "5-2", "3-5.2", True, "Cross-sheet from map 03 (printed 3-5.2)"),
    (11, 167, "04", "20", "4-20", True, "Tiny corner aligned with 07 #9 (4-20)"),
    (68, 404, "07", "1", "7-1", True, "Cross-sheet from map 07 (printed 7-1)"),
    (20, 748, "07", "1", "7-1", True, "Tiny edge piece of 7-1 (printed 7-1)"),
    (152, 1782, "07", "29", "7-29", True, "Cross-sheet from map 07 (printed 7-29)"),
    (171, 1438, "07", "29-1", "7-29.1", True, "Cross-sheet from map 07 (printed 7-29.1 south of stream)"),
    (260, 1023, "07", "29-1", "7-29.1", True, "Recovered CC; cross-sheet 7-29.1 north of Halfmoon Stream"),
    (336, 1042, "07", "29-1", "7-29.1", True, "7-29.1 sliver tied by hook across 167' line"),
    (18, 2173, "07", "30", "7-30", True, "Cross-sheet 7-30 lower half split by label text"),
    (22, 2123, "07", "30", "7-30", True, "Cross-sheet 7-30 upper half split by label text"),
    (870, 2335, "09", "1", "9-1", True, "Cross-sheet from map 09 (printed 9-1)"),
]

# Non-parcel CCs >= 250 px explicitly dropped (roads, out-of-town Knox, tiny text pockets).
DROP_SEEDS = [
    (3411, 417, "Outside Montville (Town of Knox)"),
    (1766, 679, "Morse Rd / Stewart Rd road ribbon"),
    (2039, 900, "Stewart Rd ribbon fragment"),
    (2096, 954, "Stewart Rd ribbon fragment"),
    (2144, 987, "Stewart Rd ribbon fragment"),
    (2195, 1036, "Stewart Rd ribbon fragment"),
    (12, 780, "Tiny left-edge ink/text pocket near 7-1 / 8"),
]


def _pick_cc(cc: np.ndarray, x: int, y: int) -> int:
    H, W = cc.shape
    c = int(cc[y, x])
    if c > 0:
        return c
    for r in range(1, 16):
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
        cv2.putText(blended, lbl, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        col_txt = (140, 0, 120) if (p["lot_canon"] and p["owner_sheet"] != SHEET) else ((0, 80, 180) if p["lot_canon"] is None else (120, 0, 0))
        cv2.putText(blended, lbl, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_txt, 1, cv2.LINE_AA)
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

    # Validate geometry & internal overlaps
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

    # Cross-check own-sheet acreage vs 2026 tax roll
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
