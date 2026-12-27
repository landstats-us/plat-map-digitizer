"""Reproducible verification and labeling script for Montville, ME Tax Map 2 (sheet 02).

Mostly Sandy Pond / Town of Freedom, with 3 real cross-sheet matchline parcel corners
in the SE corner (all verified visually on rectified 02.png and cropped zoom):
  - #0 (14.375 ac): 4-5  (joins sheets 01 #15 and 04 #6)
  - #1 (2.796 ac):  5-17 (joins sheets 04 #22 and 05 #6)
  - #2 (2.788 ac):  1-6  (joins sheets 01 #5 and 04 #59)

2026 tax roll check: 0/0 expected accounts on map 2.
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

SHEET = "02"

KEEP: dict[int, tuple[str, str | None, str, bool, str]] = {
    0: ("04", "5", "4-5", True,
        "Cross-sheet matchline partial of 4-5; joins sheets 01 (#15) and 04 (#6); combined 40.899 ac vs 53.0 ac roll (-22.8%)."),
    1: ("05", "17", "5-17", True,
        "Cross-sheet matchline partial of 5-17; joins sheets 04 (#22) and 05 (#6); combined 38.615 ac vs 41.0 ac roll (-5.8%)."),
    2: ("01", "6", "1-6", True,
        "Cross-sheet matchline partial of 1-6; joins sheets 01 (#5) and 04 (#59); combined 18.813 ac vs 19.0 ac roll (-1.0%)."),
}


def _poly_utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _render_qa(parcels: list[dict], out_png: str) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (225, 195, 110))
        cv2.polylines(vis, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.36, vis, 0.64, 0)
    for p in parcels:
        rp = Polygon(p["rings"][0], p["rings"][1:]).representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        tag = f"{int(p['owner_sheet'])}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(4, cx - 34), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 34), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} cross-sheet parcels | roll 0/0 | teal=cross-sheet partial",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4, cv2.LINE_AA,
    )
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} cross-sheet parcels | roll 0/0 | teal=cross-sheet partial",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 140), 1, cv2.LINE_AA,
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

    _render_qa(parcels, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))
    print(f"Sheet {SHEET}: {len(parcels)} parcels (0 own, {len(parcels)} cross-sheet), roll 0/{exp['expected_account_count']}, 0 invalid, 0 overlaps")


if __name__ == "__main__":
    main()
