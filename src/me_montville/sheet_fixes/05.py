"""Reproducible verification, repair, and labeling script for Montville, ME Tax Map 5 (sheet 05).

Raw vectorization (22 polys) -> 18 verified parcels (14 own-sheet + 4 cross-sheet partials).
Dropped 4 non-parcel polygons:
  - #0  (343.018 ac): Sandy Pond / Town of Freedom sky
  - #15 (1.076 ac):   Goose Pecker Ridge Rd (east segment)
  - #16 (0.617 ac):   Goose Pecker Ridge Rd (west segment)
  - #20 (0.057 ac):   'Pecker' text loop inside Goose Pecker Ridge Rd

Repair applied:
  - Reconstructed shoreline lot 16 (replacing raw #21, 0.050 ac -> ~0.11 ac vs 0.12 ac roll):
    The printed digits '16' bridged across both sidelines, cutting raw #21 in half. Replaced
    with exact 4-corner border centerline [(1939,1153),(1963,1140),(2000,1177),(1978,1195)]
    read from 8x pixel grid (grid_05_16b.png), and subtracted cleanly from lot 19 (#3).

2026 tax roll check: 14/14 accounts directly matched on sheet 05.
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

SHEET = "05"

# Exact border centerline corners read from 8x pixel grid of rectified 05.png (grid_05_16b.png)
LOT_16_RING = [
    [1939.0, 1153.0],
    [1963.0, 1140.0],
    [2000.0, 1177.0],
    [1978.0, 1195.0],
    [1939.0, 1153.0],
]

KEEP: dict[int, tuple[str, str | None, str, bool, str]] = {
    18: ("05", "2", "2", False,
         "Freedom Pond shore lot 2; calc 0.289 ac vs 0.30 ac roll (-3.7%)."),
    19: ("05", "5", "5", False,
         "Freedom Pond shore lot 5; calc 0.273 ac vs 0.35 ac roll (-22.0%)."),
    17: ("05", "8", "8", False,
         "Freedom Pond shore lot 8; calc 0.300 ac vs 0.35 ac roll (-14.3%)."),
    6:  ("05", "17", "17", True,
         "Continues onto sheets 02 (#1) and 04 (#22); combined 38.615 ac vs 41.0 ac roll (-5.8%)."),
    9:  ("05", "18-1-1", "18.1.1", False,
         "calc 3.442 ac vs 4.0 ac roll (-14.0%)."),
    2:  ("05", "18-1-2", "18.1.2", False,
         "calc 50.445 ac vs 48.0 ac roll (+5.1%)."),
    4:  ("05", "18-2", "18.2", False,
         "calc 38.063 ac vs 50.0 ac roll (-23.9%; abuts sheet 04 #35 '5-18', 3.865 ac -> 41.928 ac)."),
    3:  ("05", "19", "19", False,
         "Reconstructed lot 16 subtracted cleanly; calc vs 45.0 ac roll."),
    1:  ("05", "20", "20", True,
         "calc 73.475 ac vs 89.0 ac roll (-17.4%; abuts Freedom town line and south matchline)."),
    5:  ("05", "21", "21", False,
         "calc 33.204 ac vs 36.0 ac roll (-7.8%)."),
    12: ("05", "23", "23", False,
         "calc 1.797 ac vs 2.0 ac roll (-10.2%)."),
    11: ("05", "24", "24", False,
         "calc 1.958 ac vs 2.0 ac roll (-2.1%)."),
    13: ("05", "25", "25", False,
         "calc 1.712 ac vs 2.0 ac roll (-14.4%)."),
    # Cross-sheet matchline partials (4)
    8:  ("04", "3", "4-3", True,
         "Cross-sheet matchline partial of 4-3; joins sheets 01 (#4) and 04 (#0)."),
    14: ("04", "29-2", "4-29.2", True,
         "Cross-sheet matchline partial of 4-29-2 (7.0 ac roll, Raynor; note 4-29-1-2 on sheet 04 #30 is 4.965 ac -> 6.171 ac)."),
    10: ("04", "29-3", "4-29.3", True,
         "Cross-sheet matchline partial of 4-29-3; joins sheet 04 (#19); combined 13.725 ac vs 10.0 ac roll (+37.3%)."),
    7:  ("08", "1", "8-1", True,
         "Cross-sheet matchline partial of 8-1; joins sheet 04 (#31)."),
}


def _poly_utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    holes = [[[round(float(x), 1), round(float(y), 1)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + holes


def _render_qa(parcels: list[dict], out_png: str, exp_lots: set[str], direct: int) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] == SHEET and p["lot_canon"] == "16":
            col = (255, 165, 80)   # blue = reconstructed lot 16
        elif p["owner_sheet"] != SHEET:
            col = (225, 195, 110)  # teal = cross-sheet partial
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
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})" if p["calc_acres_utm"] >= 0.5 else lbl
        fs = 0.36 if p["calc_acres_utm"] < 1.0 else 0.42
        cv2.putText(blended, tag, (max(4, cx - 22), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 22), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (120, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct}/{len(exp_lots)} | blue=reconstructed(16) green=own mint=own-part teal=cross",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 4, cv2.LINE_AA,
    )
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct}/{len(exp_lots)} | blue=reconstructed(16) green=own mint=own-part teal=cross",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 140), 1, cv2.LINE_AA,
    )
    cv2.imwrite(out_png, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    by_id = {p["id"]: p for p in raw["polys"]}

    p_16 = Polygon(LOT_16_RING)
    assert p_16.is_valid and not p_16.is_empty

    parcels = []
    for rid, (osh, lc, lraw, is_part, note) in KEEP.items():
        poly = Polygon(by_id[rid]["rings"][0], by_id[rid]["rings"][1:])
        if not poly.is_valid:
            poly = G.clean_polygonal(poly.buffer(0))
        if rid == 3 or (poly.intersects(p_16) and poly.intersection(p_16).area > 0.5):
            poly = G.clean_polygonal(poly.difference(p_16))
        assert isinstance(poly, Polygon) and poly.is_valid and not poly.is_empty, f"Invalid poly #{rid}"
        rings = _poly_to_rings(poly)
        ac = round(_poly_utm_acres(rings, tf), 3)
        final_note = f"{note} (calc={ac:.3f} ac)." if rid == 3 else note
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": is_part,
            "note": final_note,
            "rings": rings,
        })

    rings_16 = _poly_to_rings(p_16)
    ac_16 = round(_poly_utm_acres(rings_16, tf), 3)
    parcels.append({
        "owner_sheet": SHEET,
        "lot_canon": "16",
        "lot_raw": "16",
        "map_acres": None,
        "calc_acres_utm": ac_16,
        "is_partial": False,
        "note": f"Reconstructed exact 4-corner shoreline lot (replacing raw #21, 0.050 ac, split by '16' label); calc={ac_16:.3f} ac vs 0.12 ac roll.",
        "rings": rings_16,
    })

    polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    for i in range(len(polys)):
        if not polys[i].is_valid:
            raise RuntimeError(f"Invalid poly: {parcels[i]['lot_raw']}")
        for j in range(i + 1, len(polys)):
            if polys[i].intersects(polys[j]):
                ia = polys[i].intersection(polys[j]).area
                if ia > 1.0:
                    raise RuntimeError(f"Overlap {ia:.2f} px^2 between {parcels[i]['lot_raw']} and {parcels[j]['lot_raw']}")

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
    print(f"  reconstructed 5-16: {ac_16:.3f} ac (roll 0.12 ac)")


if __name__ == "__main__":
    main()
