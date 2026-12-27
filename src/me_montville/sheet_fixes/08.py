"""Reproducible verification and labeling script for Montville, ME tax-map sheet 08.

Reads rectified scan `data/montville/rectified/08.png`, extracts connected white
parcel components cleanly (recovering `8-5-1-3` dropped by `vectorize.py`'s
MultiPolygon/hierarchy filter), drops Freedom outside-town sky and road ribbons,
validates topology and internal overlaps, cross-checks against the 2026 tax roll,
and writes `data/montville/work/08.verified.json` and `qa/montville/08_verified.png`.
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

SHEET = "08"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
PARCEL_SEEDS = [
    # --- Main Sheet 08 lots ---
    (3377, 245, "08", "1", "1", True, "Roll 8-1 = 43.0 ac (continues onto sheets 05, 04, and 07)"),
    (2307, 969, "08", "2-1", "2", False, "Printed 2; roll 8-2-1 = 34.5 ac (8-2-2 2.5 ac split in 2019, not drawn)"),
    (1922, 1250, "08", "3", "3", False, "Roll 8-3 = 4.0 ac"),
    (2211, 1946, "08", "4", "4", True, "Roll 8-4 = 24.0 ac (continues onto sheet 11; 8-4-ON links here)"),
    (1924, 1538, "08", "4-1", "4.1", False, "Roll 8-4-1 = 1.0 ac"),
    (2791, 2314, "08", "4-2", "4.2", True, "Roll 8-4-2 = 15.0 ac (continues onto sheet 11)"),
    (1792, 1425, "08", "4-3", "4.3", False, "Roll 8-4-3 = 0.25 ac"),
    (2760, 1808, "08", "5-1", "5.1.1", False, "Printed 5.1.1; roll 8-5-1 = 37.0 ac (O'Keeffe, 181 Goosepecker Ridge)"),
    (2559, 647, "08", "5-1-3", "5.1.3", False, "Recovered CC; roll 8-5-1-3 = 67.5 ac (dashed internal tie line)"),
    (2313, 1625, "08", "5-2-1", "5.2.1", False, "Roll 8-5-2-1 = 13.5 ac"),
    (1962, 1466, "08", "5-2-2", "5.2.2", False, "Roll 8-5-2-2 = 0.5 ac"),
    (3274, 2074, "08", "6", "6", True, "Roll 8-6 = 50.0 ac (continues onto sheets 07 and 11)"),
    (1782, 1937, "08", "7-1", "7.1", True, "Printed 7.1 (5.0 ac); note possible swap w/ 8-7-2 (5.0 ac) vs 8-7-1 (19.5 ac) on roll"),
    (2005, 2203, "08", "7-2", "7.2", True, "Printed 7.2 (11.1 ac, + 11 #16 = 18.7 ac); note possible swap w/ 8-7-1 (19.5 ac) on roll"),
    (1531, 1873, "08", "8", "8", False, "Printed 8; absent from 2026 roll (not 8-6-1 which is on Halldale Rd)"),

    # --- Cross-sheet matchline partials ---
    (2163, 349, "05", "21", "5-21", True, "Cross-sheet from map 05 (printed 5-21)"),
    (3557, 384, "07", "13-1-1-2", "7-13.1.1.2", True, "Cross-sheet from map 07 (printed 7-13.1.1.2)"),
    (3334, 1249, "07", "13-1-2", "7-13.1.2", True, "Cross-sheet from map 07 (printed 7-13.1.2)"),
    (3551, 1590, "07", "13-2", "7-13.2", True, "Cross-sheet from map 07 (printed 7-13.2)"),
    (3482, 890, "07", "13-3", "7-13.3", True, "Cross-sheet from map 07 (printed 7-13.3)"),
    (3035, 2372, "11", "1", "11-1", True, "Cross-sheet arrow from printed '11-1' label"),
    (1487, 2138, "11", "5", "11-5", True, "Cross-sheet from map 11 (printed 11-5)"),
]

DROP_SEEDS = [
    (928, 1201, "Outside Montville (Town of Freedom)"),
    (2442, 375, "Goose Ridge Rd ribbon"),
    (1696, 2050, "Penny Road ribbon"),
    (2010, 1202, "Goose Pecker Ridge Rd north spur ribbon"),
    (1771, 1468, "Goose Pecker Ridge Rd mid fragment"),
    (1892, 1434, "Goose Pecker Ridge Rd fragment"),
    (1702, 1505, "Goose Pecker Ridge Rd west tip"),
    (261, 2392, "Bottom-left Freedom border sliver"),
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
