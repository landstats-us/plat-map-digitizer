"""Reproducible verification and labeling script for Montville, ME Tax Map 1 (sheet 01).

Raw vectorization (20 polys) -> 13 verified parcels (8 own-sheet + 5 cross-sheet partials).
Dropped 7 non-parcel polygons:
  - #0  (437.158 ac): outside-town sky (Freedom / Knox)
  - #6  (11.679 ac):  title banner ("TOWN OF MONTVILLE")
  - #8  (8.426 ac):   road ribbon (Goose Pecker Ridge Rd / Freedom Pond Rd)
  - #16, #18, #19:    Sandy Pond text loops
  - #17 (0.035 ac):   North Mountain Valley Hwy text/edge speck

2026 tax roll check: 8/8 base lots directly matched; sub-account 1-5-ON (acct 352,
572 Goosepecker Ridge) is parent-covered by lot 5 -> 9/9 accounts covered.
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

SHEET = "01"

# raw_id -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
KEEP: dict[int, tuple[str, str | None, str, bool, str]] = {
    3:  ("01", "1", "1", True,
         "Continues S onto sheet 04 (#13, misprinted '4-1' on sheet 04); combined ~49.5 ac vs 41.0 ac roll (+20.6%)."),
    1:  ("01", "2", "2", False,
         "calc 41.814 ac vs 46.0 ac roll (-9.1%)."),
    13: ("01", "3", "3", False,
         "calc 3.119 ac vs 3.5 ac roll (-10.9%)."),
    11: ("01", "4", "4", False,
         "calc 3.695 ac vs 4.5 ac roll (-17.9%); faint NW line segment cleanly closed."),
    2:  ("01", "5", "5", False,
         "calc 36.241 ac vs 35.0 ac roll (+3.5%); covers sub-account 1-5-ON (acct 352)."),
    5:  ("01", "6", "6", True,
         "Continues onto sheets 02 (#2) and 04 (#59); combined 18.813 ac vs 19.0 ac roll (-1.0%)."),
    9:  ("01", "7", "7", False,
         "calc 6.765 ac vs 9.0 ac roll (-24.8%)."),
    7:  ("01", "8", "8", True,
         "Continues S onto sheet 04 (#28); combined 14.691 ac vs 17.0 ac roll (-13.6%)."),
    12: ("04", "1", "4-1", True,
         "Cross-sheet matchline partial of 4-1; joins sheet 04 (#9); combined 22.571 ac vs 22.0 ac roll (+2.6%)."),
    4:  ("04", "3", "4-3", True,
         "Cross-sheet matchline partial of 4-3; joins sheets 04 (#0) and 05 (#8); combined 93.220 ac vs 4-3 (14.6) + 4-3-A (72.9) = 87.5 ac roll (+6.5%)."),
    14: ("04", "4", "4-4", True,
         "Cross-sheet matchline partial of 4-4; joins sheet 04 (#36); combined 6.482 ac vs 8.7 ac roll (-25.5%)."),
    15: ("04", "5", "4-5", True,
         "Cross-sheet matchline partial of 4-5; joins sheets 02 (#0) and 04 (#6); combined 40.899 ac vs 53.0 ac roll (-22.8%)."),
    10: ("03", "3", "3-3", True,
         "Cross-sheet matchline partial of 3-3; joins sheets 03 (#1,#9) and 04 (#12); combined 90.572 ac vs 78.0 ac roll (+16.1%)."),
}


def _poly_utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _render_qa(parcels: list[dict], out_png: str, exp_accts: int, direct_matched: int, parent_covered: int) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] is None:
            col = (140, 180, 255)
        elif p["owner_sheet"] != SHEET:
            col = (225, 195, 110)  # teal/blue = cross-sheet partial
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
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["lot_canon"] is None:
            lbl = p["lot_raw"] or "UNK"
        elif p["owner_sheet"] != SHEET:
            lbl = f"{int(p['owner_sheet'])}-{p['lot_canon']}"
        else:
            lbl = f"{p['lot_canon']}" + ("*" if p["is_partial"] else "")
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(4, cx - 28), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 28), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct_matched}+{parent_covered}sub/{exp_accts} | green=own mint=own-part teal=cross-sheet",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4, cv2.LINE_AA,
    )
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct_matched}+{parent_covered}sub/{exp_accts} | green=own mint=own-part teal=cross-sheet",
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
        rp = by_id[rid]
        rings = rp["rings"]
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

    # Validate zero internal overlaps
    polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    for i in range(len(polys)):
        assert polys[i].is_valid, f"Invalid output poly {i}: {parcels[i]['lot_raw']}"
        for j in range(i + 1, len(polys)):
            if polys[i].intersects(polys[j]):
                ia = polys[i].intersection(polys[j]).area
                if ia > 1.0:
                    raise RuntimeError(f"Overlap {ia:.2f} px^2 between {parcels[i]['lot_raw']} and {parcels[j]['lot_raw']}")

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump({
            "sheet": SHEET,
            "map_num": C.SHEETS[SHEET]["map_num"],
            "map_code": C.SHEETS[SHEET]["map_code"],
            "parcels": parcels,
        }, f, indent=2)

    own_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"]}
    direct = sum(1 for k, vs in exp["lots"].items() if not vs[0]["is_sub_acct"] and k in own_lots)
    parent_cov = sum(1 for k, vs in exp["lots"].items() if vs[0]["is_sub_acct"] and vs[0]["parent_lot"] in own_lots)
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(parcels, qa_path, exp["expected_account_count"], direct, parent_cov)
    cross = sum(1 for p in parcels if p["owner_sheet"] != SHEET)
    print(f"Sheet {SHEET}: {len(parcels)} parcels ({len(parcels)-cross} own, {cross} cross-sheet), roll {direct}+{parent_cov}sub/{exp['expected_account_count']}, 0 invalid, 0 overlaps")


if __name__ == "__main__":
    main()
