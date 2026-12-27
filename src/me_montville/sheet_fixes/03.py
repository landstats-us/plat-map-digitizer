"""Reproducible verification and labeling script for Montville, ME Tax Map 3 (sheet 03).

Raw vectorization (21 polys) -> 19 verified parcels (13 own-sheet + 6 cross-sheet partials).
Dropped 2 non-parcel polygons:
  - #0  (357.113 ac): outside-town sky (Knox)
  - #17 (0.439 ac):   Morse Rd ribbon

Z-hook continuity verified geometrically via fitted boundary lines across Halfmoon Stream:
  - #1 <-> #9:  lot 3-3 (NE of blue line)
  - #3 <-> #10: lot 3-7 (between blue and green lines)
  - #2 <-> #11: lot 3-4-1-2 (between green line and lot 3-2 boundary; red 4.1.2/4.1.1 line meets SW corner of 6-6)
  - #16 <-> #20: cross-sheet lot 6-6 (Z-hook across Halfmoon Stream near matchline)

2026 tax roll check: 7/8 accounts directly matched on sheet 03; 3-4-2 (66.5 ac, Weiler)
is drawn across the matchline on sheet 04 (#4, #45 labeled '3-4.2'), yielding 8/8 town-wide.
Legacy map sub-lots 4.1.1, 4.3, and 5.1 are not in the 2026 roll (consolidated into 3-4-1-2 and 3-5-2).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "03"

KEEP: dict[int, tuple[str, str | None, str, bool, str]] = {
    18: ("03", "1", "1", False,
         "calc 0.387 ac vs 0.62 ac roll (-37.6%); small triangle/rect across Morse Rd from lot 6."),
    4:  ("03", "2", "2", True,
         "calc 40.575 ac vs 56.0 ac roll (-27.5%); abuts south matchline (Map 6)."),
    1:  ("03", "3", "3", True,
         "Z-hooked across Halfmoon Stream to #9; continues onto sheets 01 (#10) and 04 (#12); combined 90.572 ac vs 78.0 ac roll (+16.1%)."),
    9:  ("03", "3", "p/o 3 (E of Halfmoon Stream)", True,
         "Z-hooked across Halfmoon Stream to #1 (lot 3-3)."),
    3:  ("03", "7", "7", True,
         "Z-hooked across Halfmoon Stream to #10; combined 62.962 ac vs 75.0 ac roll (-16.1%)."),
    10: ("03", "7", "p/o 7 (E of Halfmoon Stream)", True,
         "Z-hooked across Halfmoon Stream to #3 (lot 3-7)."),
    2:  ("03", "4-1-2", "4.1.2", True,
         "Z-hooked across Halfmoon Stream to #11; 63.934 ac on sheet 03 (roll 3-4-1-2 = 106.0 ac, likely merged with 4.1.1 + 4.3 + sheet 04 partials = 109.2 ac)."),
    11: ("03", "4-1-2", "p/o 4.1.2 (E of Halfmoon Stream)", True,
         "Z-hooked across Halfmoon Stream to #2; geometrically bounded by 7/4.1.2 line (N) and 3-2 line (SE)."),
    7:  ("03", "4-1-1", "4.1.1", True,
         "Not in 2026 roll; continues onto sheet 04 (#27 '3-4.1.1'); combined 16.742 ac (likely consolidated into 3-4-1-2)."),
    5:  ("03", "4-3", "4.3", True,
         "Not in 2026 roll; continues onto sheet 04 (#20 '3-4.3'); combined 28.423 ac (likely consolidated into 3-4-1-2)."),
    8:  ("03", "5-1", "5.1", False,
         "Not in 2026 roll (likely consolidated into 3-5-2, 33.5 ac, with 5.2 and sheet 04 #34 '3-5')."),
    6:  ("03", "5-2", "5.2", True,
         "calc 12.394 ac vs 33.5 ac roll (with 5.1 + sheet 04 #34 '3-5' = 23.486 ac; touches S/W matchlines)."),
    12: ("03", "6", "6", False,
         "calc 3.239 ac vs 3.67 ac roll (-11.7%)."),
    15: ("04", "34", "4-34", True,
         "Cross-sheet matchline partial of 4-34; joins sheet 04 (#39); combined 4.162 ac vs 5.0 ac roll (-16.8%)."),
    13: ("06", "1", "6-1", True,
         "Cross-sheet matchline partial of 6-1 (45.0 ac roll)."),
    19: ("06", "2", "6-2", True,
         "Cross-sheet matchline partial of 6-2 (18.0 ac roll)."),
    14: ("06", "3", "6-3", True,
         "Cross-sheet matchline partial of 6-3 (15.0 ac roll)."),
    16: ("06", "6", "6-6", True,
         "Cross-sheet matchline partial of 6-6 (19.0 ac roll); Z-hooked across Halfmoon Stream to #20."),
    20: ("06", "6", "p/o 6-6 (W of Halfmoon Stream)", True,
         "Tiny sliver W of Halfmoon Stream Z-hooked to #16 (6-6)."),
}


def _poly_utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _render_qa(parcels: list[dict], out_png: str, exp_lots: set[str], direct: int) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET:
            col = (225, 195, 110)  # teal = cross-sheet partial
        elif p["lot_canon"] not in exp_lots:
            col = (120, 225, 245)  # yellow = drawn lot not in 2026 roll
        elif p["is_partial"]:
            col = (140, 225, 190)  # mint = own-sheet partial
        else:
            col = (135, 220, 135)  # green = own-sheet full
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            cv2.fillPoly(overlay, [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.34, vis, 0.66, 0)
    for p in parcels:
        rp = Polygon(p["rings"][0], p["rings"][1:]).representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            lbl = f"{int(p['owner_sheet'])}-{p['lot_canon']}"
        else:
            lbl = f"{p['lot_canon']}" + ("*" if p["is_partial"] else "")
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(4, cx - 28), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 28), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct}/{len(exp_lots)} (3-4-2 on sh04) | green=own mint=own-part teal=cross yellow=not-in-roll",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 4, cv2.LINE_AA,
    )
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct}/{len(exp_lots)} (3-4-2 on sh04) | green=own mint=own-part teal=cross yellow=not-in-roll",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 140), 1, cv2.LINE_AA,
    )
    cv2.imwrite(out_png, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    by_id = {p["id"]: p for p in raw["polys"]}

    parcels = []
    for rid, (osh, lc, lraw, is_part, note) in KEEP.items():
        rings = by_id[rid]["rings"]
        poly = Polygon(rings[0], rings[1:])
        assert poly.is_valid and not poly.is_empty, f"Invalid poly #{rid}"
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(_poly_utm_acres(rings, tf), 3),
            "is_partial": is_part,
            "note": note,
            "rings": rings,
        })

    polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if polys[i].intersects(polys[j]) and polys[i].intersection(polys[j]).area > 1.0:
                raise RuntimeError(f"Overlap between {parcels[i]['lot_raw']} and {parcels[j]['lot_raw']}")

    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump({
            "sheet": SHEET,
            "map_num": C.SHEETS[SHEET]["map_num"],
            "map_code": C.SHEETS[SHEET]["map_code"],
            "parcels": parcels,
        }, f, indent=2)

    exp_lots = set(exp["lots"].keys())
    own_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"]}
    direct = len(own_lots & exp_lots)
    _render_qa(parcels, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"), exp_lots, direct)
    cross = sum(1 for p in parcels if p["owner_sheet"] != SHEET)
    print(f"Sheet {SHEET}: {len(parcels)} parcels ({len(parcels)-cross} own, {cross} cross-sheet), roll {direct}/{len(exp_lots)}, missing={sorted(exp_lots-own_lots)}, 0 invalid, 0 overlaps")


if __name__ == "__main__":
    main()
