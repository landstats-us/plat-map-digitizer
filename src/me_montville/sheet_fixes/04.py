"""Reproducible verification, repair, and labeling script for Montville, ME Tax Map 4 (sheet 04).

Repairs applied on top of 04.raw_polys.json (63 raw polys):
  1. Dropped 3 road ribbons:
     - #14 (15.164 ac): Freedom Pond Rd / North Mountain Valley Hwy / Halldale Rd Y-junction
     - #47 (1.629 ac):  Goose Pecker Ridge Rd (north segment)
     - #48 (1.145 ac):  Goose Pecker Ridge Rd (south segment)
  2. Recovered 3 dropped parcels caused by 8-connected diagonal leak / text pinch in vectorize.py:
     - 7.1   (31.884 ac vs 40.0 ac roll): 4-connected component at (1100, 1000)
     - 7.2   (9.723 ac vs 10.0 ac roll):  4-connected component at (800, 500)
     - 19.2.1 (~2.35 ac vs 2.8 ac roll):  4-connected component at (2600, 1650) with the '196.5'
       dimension text masked out inside the curve corner so the full valid boundary extracts cleanly.
  3. Reconstructed 19.2.2 (replacing raw #62, 0.119 ac -> ~0.23 ac vs 0.25 ac roll, 88' x 122'):
     The '88', arrow, and '122' labels bit away >50% of the tiny rectangle; replaced with the
     exact 4-corner border centerline [(2677,1479),(2725,1514),(2701,1546),(2653,1510)] and
     subtracted cleanly from adjacent 19.2.1 / 19.1 / 16.
  4. Verified matchline draftsman typo on #13:
     Seam alignment with sheet 01 proves #13 (15.268 ac) continues directly from sheet 01 #3 (lot 1-1,
     34.184 ac; combined 49.452 ac vs 41.0 ac roll), while #9 (19.328 ac, labeled '1') continues
     directly from sheet 01 #12 (lot 4-1, 3.243 ac; combined 22.571 ac vs 22.0 ac roll). Thus #13
     is assigned owner_sheet='01', lot_canon='1', lot_raw='4-1 (sic: 1-1)', is_partial=True.
  5. Preserved drawn Cemetery ('Cmt.', #53, 0.773 ac) as lot_canon=None (exempt, no roll lot).
  6. Verified #61 (0.319 ac, SE of 20.1) against sheet 07 top matchline as p/o 4-20.
  7. Verified #42 (2.432 ac) as 4-30 (continues onto sheet 07 as '4-30') and #17 (12.280 ac) as 4-36.

Total: 63 verified parcels (46 own-sheet labeled + 1 cemetery unlabeled + 16 cross-sheet partials).
2026 tax roll check: 44/46 directly matched on sheet 04:
  - 4-3-A (72.9 ac, Ashland): roll split not redrawn on 2021 map; covered inside drawn lot 4-3
    (combined 93.220 ac across sheets 01/04/05 vs 4-3 + 4-3-A = 87.5 ac).
  - 4-29-2 (7.0 ac, Raynor): drawn across the matchline on sheet 05 (#14, '4-29.2', 1.206 ac),
    yielding 45/46 town-wide (note 4-29-1-2, 4.965 ac on sheet 04 #30, is not in the 2026 roll
    and likely pairs/consolidates with 4-29-2 -> 6.171 ac).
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

SHEET = "04"
INK_THRESH = 222
SIMPLIFY_EPS_PX = 1.2

# Exact border centerline corners read from 6x pixel grid of rectified 04.png (grid_04_1922.png)
LOT_19_2_2_RING = [
    [2677.0, 1479.0],
    [2725.0, 1514.0],
    [2701.0, 1546.0],
    [2653.0, 1510.0],
    [2677.0, 1479.0],
]

# raw_id -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
# Note: raw #14, #47, #48 are roads (dropped); #62 is replaced by reconstructed LOT_19_2_2_RING.
KEEP: dict[int, tuple[str, str | None, str, bool, str]] = {
    9:  ("04", "1", "1", True,
         "Joins sheet 01 (#12 '4-1') across matchline; combined 22.571 ac vs 22.0 ac roll (+2.6%)."),
    16: ("04", "2", "2", False,
         "calc 13.494 ac vs 19.0 ac roll (-29.0%); visually complete."),
    0:  ("04", "3", "3", True,
         "Joins sheets 01 (#4) and 05 (#8); combined 93.220 ac vs 4-3 (14.6) + un-redrawn roll split 4-3-A (72.9) = 87.5 ac (+6.5%)."),
    36: ("04", "4", "4", True,
         "Joins sheet 01 (#14); combined 6.482 ac vs 8.7 ac roll (-25.5%)."),
    6:  ("04", "5", "5", True,
         "Joins sheets 01 (#15) and 02 (#0); combined 40.899 ac vs 53.0 ac roll (-22.8%)."),
    21: ("04", "6", "6", False,
         "calc 8.971 ac vs 8.37 ac roll (+7.2%)."),
    2:  ("04", "8", "8", False,
         "calc 45.841 ac vs 46.0 ac roll (-0.3%)."),
    52: ("04", "9", "9", False,
         "calc 0.859 ac vs 1.0 ac roll (-14.1%)."),
    40: ("04", "10", "10", False,
         "calc 2.838 ac vs 4.0 ac roll (-29.1%); contains faint erased '35' at N end."),
    41: ("04", "11-1", "11.1", False,
         "calc 2.734 ac vs 2.0 ac roll (+36.7%)."),
    38: ("04", "11-2", "11.2", False,
         "calc 3.142 ac vs 4.0 ac roll (-21.5%)."),
    32: ("04", "12", "12", False,
         "calc 4.523 ac vs 4.84 ac roll (-6.5%)."),
    57: ("04", "13", "13", False,
         "calc 0.473 ac vs 0.50 ac roll (-5.4%)."),
    26: ("04", "14", "14", False,
         "calc 6.601 ac vs 4.0 ac roll (+65.0%); visually complete between N Mtn Valley Hwy and 3-3/3-4.2."),
    51: ("04", "15", "15", False,
         "calc 0.888 ac vs 0.97 ac roll (-8.5%)."),
    10: ("04", "16", "16", False,
         "calc 16.582 ac vs 17.32 ac roll (-4.3%)."),
    23: ("04", "18", "18", False,
         "calc 7.998 ac vs 8.0 ac roll (0.0%)."),
    5:  ("04", "19-1", "19.1", False,
         "calc 24.419 ac vs 24.0 ac roll (+1.7%)."),
    15: ("04", "20", "20", True,
         "Continues S onto sheet 07 and SE as #61 (roll 4-20 = 37.0 ac)."),
    61: ("04", "20", "p/o 20", True,
         "Small triangle SE of 20.1; seam check against sheet 07 confirms continuation into 4-20."),
    37: ("04", "20-1", "20.1", False,
         "calc 3.228 ac vs 3.0 ac roll (+7.6%)."),
    54: ("04", "21", "21", False,
         "calc 0.727 ac vs 0.50 ac roll (+45.4%); visually complete rectangle."),
    24: ("04", "22-1", "22.1", False,
         "calc 7.928 ac vs 8.0 ac roll (-0.9%)."),
    50: ("04", "22-2", "22.2", False,
         "calc 0.946 ac vs 2.8 ac roll (-66.2%); minor text nibbles along perimeter (200'/219'/260'/15')."),
    49: ("04", "23", "23", False,
         "calc 1.059 ac vs 1.5 ac roll (-29.4%)."),
    7:  ("04", "24", "24", False,
         "calc 19.443 ac vs 19.0 ac roll (+2.3%)."),
    46: ("04", "24-1", "24.1", False,
         "calc 1.661 ac vs 2.0 ac roll (-17.0%)."),
    11: ("04", "25", "25", False,
         "calc 16.503 ac vs 23.83 ac roll (-30.7%)."),
    33: ("04", "25-1", "25.1", False,
         "calc 4.293 ac vs 5.27 ac roll (-18.5%)."),
    3:  ("04", "27", "27", False,
         "calc 29.156 ac vs 29.5 ac roll (-1.2%)."),
    18: ("04", "28", "28", False,
         "calc 11.802 ac vs 14.0 ac roll (-15.7%)."),
    8:  ("04", "29-1", "29.1", False,
         "calc 19.392 ac vs 23.0 ac roll (-15.7%)."),
    30: ("04", "29-1-2", "29.1.2", False,
         "calc 4.965 ac (960'x318' drawn); absent from 2026 roll (likely consolidated with 4-29-1 or 4-29-2; + sheet 05 #14 '4-29.2' = 6.171 ac vs 7.0 ac)."),
    19: ("04", "29-3", "29.3", True,
         "Continues W onto sheet 05 (#10 '4-29.3'); combined 13.725 ac vs 10.0 ac roll (+37.3%)."),
    42: ("04", "30", "30", True,
         "Verified via sheet 07 matchline ('4-30'); calc 2.432 ac partial (roll 4-30 = 9.0 ac)."),
    43: ("04", "31", "31", True,
         "Continues S onto sheet 07 ('4-31'); calc 1.960 ac partial (roll 4-31 = 3.0 ac)."),
    25: ("04", "32", "32", False,
         "calc 7.535 ac vs 8.0 ac roll (-5.8%)."),
    39: ("04", "34", "34", True,
         "Continues E onto sheet 03 (#15 '4-34'); combined 4.162 ac vs 5.0 ac roll (-16.8%)."),
    55: ("04", "35", "35", False,
         "calc 0.664 ac vs 1.0 ac roll (-33.6%); faint erased '35' remains in lot 10 below."),
    17: ("04", "36", "36", False,
         "calc 12.280 ac vs 12.0 ac roll (+2.3%); zoomed scan confirms label '36'."),
    58: ("04", "37", "37", False,
         "calc 0.480 ac vs 0.50 ac roll (-4.0%)."),
    56: ("04", "39", "39", False,
         "calc 0.573 ac vs 0.66 ac roll (-13.2%)."),
    53: ("04", None, "Cmt.", False,
         "Cemetery ('Cmt.'); exempt drawn parcel with no tax-roll lot."),
    # Cross-sheet matchline partials (16)
    13: ("01", "1", "4-1 (sic: 1-1)", True,
         "Draftsman typo on sheet 04: seam alignment with sheet 01 proves #13 continues from sheet 01 #3 ('1', lot 1-1, NEFF); combined 49.452 ac vs 41.0 ac roll (+20.6%)."),
    59: ("01", "6", "1-6", True,
         "Cross-sheet matchline partial of 1-6; joins sheets 01 (#5) and 02 (#2)."),
    28: ("01", "8", "1-8", True,
         "Cross-sheet matchline partial of 1-8; joins sheet 01 (#7)."),
    12: ("03", "3", "3-3", True,
         "Cross-sheet matchline partial of 3-3; joins sheets 01 (#10) and 03 (#1,#9)."),
    4:  ("03", "4-2", "3-4.2", True,
         "Cross-sheet matchline partial of 3-4-2 (66.5 ac roll, Weiler, 2059 N Mtn Valley Hwy); abuts 4.1.2 on sheet 03."),
    45: ("03", "4-2", "3-4.2", True,
         "Cross-sheet matchline partial of 3-4-2 (W side of N Mtn Valley Hwy, across from #4)."),
    27: ("03", "4-1-1", "3-4.1.1", True,
         "Cross-sheet matchline partial of legacy 3-4-1-1; joins sheet 03 (#7 '4.1.1'); not in 2026 roll (likely merged into 3-4-1-2)."),
    20: ("03", "4-3", "3-4.3", True,
         "Cross-sheet matchline partial of legacy 3-4-3; joins sheet 03 (#5 '4.3'); not in 2026 roll (likely merged into 3-4-1-2)."),
    34: ("03", "5", "3-5", True,
         "Cross-sheet matchline partial labeled '3-5'; joins sheet 03 (#6 '5.2', roll 3-5-2 = 33.5 ac) and continues onto sheet 07."),
    22: ("05", "17", "5-17", True,
         "Cross-sheet matchline partial of 5-17; joins sheets 02 (#1) and 05 (#6)."),
    35: ("05", "18", "5-18", True,
         "Cross-sheet matchline partial labeled '5-18'; abuts 5-18-2 on sheet 05 (#4)."),
    60: ("07", "4-1", "7-4.1", True,
         "Cross-sheet matchline partial of 7-4-1 (4.6 ac roll)."),
    29: ("07", "4-2", "7-4.2", True,
         "Cross-sheet matchline partial of 7-4-2 (20.5 ac roll)."),
    1:  ("07", "11", "7-11", True,
         "Cross-sheet matchline partial of 7-11 (149.0 ac roll)."),
    44: ("07", "13-1-1-2", "7-13.1.1.2", True,
         "Cross-sheet matchline partial of 7-13-1-1-2 (45.0 ac roll)."),
    31: ("08", "1", "8-1", True,
         "Cross-sheet matchline partial of 8-1; joins sheet 05 (#7)."),
}


def _poly_utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    holes = [[[round(float(x), 1), round(float(y), 1)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + holes


def _recover_cc4_poly(im: np.ndarray, seed_xy: tuple[int, int], erase_polys: list[list[tuple[int, int]]] | None = None) -> Polygon:
    work = im.copy()
    if erase_polys:
        for ep in erase_polys:
            cv2.fillPoly(work, [np.array(ep, dtype=np.int32)], 255)
    ink = (work < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = (1 - ink_closed).astype(np.uint8) * 255
    _, cc, _, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    lbl = int(cc[seed_xy[1], seed_xy[0]])
    if lbl == 0:
        raise RuntimeError(f"Seed {seed_xy} landed on ink")
    mask = (cc == lbl).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
    ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
    ring.append(ring[0])
    poly = G.clean_polygonal(Polygon(ring))
    assert isinstance(poly, Polygon) and poly.is_valid and not poly.is_empty
    return poly


def _render_qa(parcels: list[dict], out_png: str, exp_lots: set[str], direct: int, fixed_keys: set[tuple[str, str | None]]) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] is None:
            col = (140, 180, 255)  # orange = unlabeled cemetery
        elif (p["owner_sheet"], p["lot_canon"]) in fixed_keys:
            col = (255, 165, 80)   # bright blue = recovered/reconstructed
        elif p["owner_sheet"] != SHEET:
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
        if p["lot_canon"] is None:
            lbl = p["lot_raw"] or "UNK"
        elif p["owner_sheet"] != SHEET:
            lbl = f"{int(p['owner_sheet'])}-{p['lot_canon']}"
        else:
            lbl = f"{p['lot_canon']}" + ("*" if p["is_partial"] else "")
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})" if p["calc_acres_utm"] >= 1.0 else lbl
        fs = 0.34 if p["calc_acres_utm"] < 1.5 else 0.40
        cv2.putText(blended, tag, (max(4, cx - 22), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 22), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (120, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct}/{len(exp_lots)} | blue=fixed green=own teal=cross yellow=not-in-roll orange=Cmt",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 4, cv2.LINE_AA,
    )
    cv2.putText(
        blended,
        f"Sheet {SHEET} verified: {len(parcels)} parcels | roll {direct}/{len(exp_lots)} | blue=fixed green=own teal=cross yellow=not-in-roll orange=Cmt",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 140), 1, cv2.LINE_AA,
    )
    cv2.imwrite(out_png, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    by_id = {p["id"]: p for p in raw["polys"]}

    # Reconstruct 4-19-2-2 cleanly from border centerline
    p_1922 = Polygon(LOT_19_2_2_RING)
    assert p_1922.is_valid and not p_1922.is_empty

    # Recover 7.1, 7.2, and 19.2.1 (masking only the interior '196.5' digits that pinched the NW curve)
    p_71 = _recover_cc4_poly(im, (1100, 1000))
    p_72 = _recover_cc4_poly(im, (800, 500))
    p_1921 = _recover_cc4_poly(
        im,
        (2600, 1650),
        erase_polys=[[(2468, 1515), (2476, 1506), (2486, 1516), (2475, 1540), (2467, 1536)]],
    )
    # Trim any tiny border-line overlap between reconstructed 19.2.2 and neighbors
    p_1921 = G.clean_polygonal(p_1921.difference(p_1922))
    assert isinstance(p_1921, Polygon)

    parcels: list[dict] = []
    for rid, (osh, lc, lraw, is_part, note) in KEEP.items():
        poly = Polygon(by_id[rid]["rings"][0], by_id[rid]["rings"][1:])
        if not poly.is_valid:
            poly = G.clean_polygonal(poly.buffer(0))
        # Ensure reconstructed 19.2.2 does not overlap adjacent raw polys (19.1, 16)
        if poly.intersects(p_1922) and poly.intersection(p_1922).area > 0.5:
            poly = G.clean_polygonal(poly.difference(p_1922))
        assert isinstance(poly, Polygon) and poly.is_valid and not poly.is_empty, f"Invalid poly #{rid}"
        rings = _poly_to_rings(poly)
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

    # Add recovered & reconstructed parcels
    for lc, lraw, poly, note in [
        ("7-1", "7.1", p_71,
         "Recovered via 4-connected mask (vectorize.py 8-connectivity leaked diagonally across thin 7.1/7.2 line). calc vs 40.0 ac roll."),
        ("7-2", "7.2", p_72,
         "Recovered via 4-connected mask (vectorize.py 8-connectivity leaked diagonally across thin 7.1/7.2 line). calc vs 10.0 ac roll."),
        ("19-2-1", "19.2.1", p_1921,
         "Recovered via 4-connected mask with '196.5' text masked out inside NW curve corner (raw vectorize dropped pinched MultiPolygon). calc vs 2.8 ac roll."),
        ("19-2-2", "19.2.2", p_1922,
         "Reconstructed exact 4-corner rectangle (replacing raw #62, 0.119 ac, clipped >50% by '88'/arrow/'122' labels). calc vs 0.25 ac roll (88'x122')."),
    ]:
        rings = _poly_to_rings(poly)
        ac = round(_poly_utm_acres(rings, tf), 3)
        parcels.append({
            "owner_sheet": SHEET,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": False,
            "note": f"{note} (calc={ac:.3f} ac).",
            "rings": rings,
        })

    # Check zero invalid polygons & zero internal overlaps
    polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    overlaps = []
    for i in range(len(polys)):
        if not polys[i].is_valid:
            raise RuntimeError(f"Invalid poly: {parcels[i]['lot_raw']}")
        for j in range(i + 1, len(polys)):
            if polys[i].intersects(polys[j]):
                ia = polys[i].intersection(polys[j]).area
                if ia > 1.0:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 2)))
    if overlaps:
        raise RuntimeError(f"Overlaps on sheet {SHEET}: {overlaps}")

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
    fixed_keys = {("04", "7-1"), ("04", "7-2"), ("04", "19-2-1"), ("04", "19-2-2")}
    _render_qa(parcels, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"), exp_lots, direct, fixed_keys)
    cross = sum(1 for p in parcels if p["owner_sheet"] != SHEET)
    unlab = sum(1 for p in parcels if p["lot_canon"] is None)
    print(
        f"Sheet {SHEET}: {len(parcels)} parcels ({len(parcels)-cross-unlab} own, {unlab} unlab, {cross} cross-sheet), "
        f"roll {direct}/{len(exp_lots)}, missing={sorted(exp_lots-own_lots)}, 0 invalid, 0 overlaps"
    )
    for k in ("7-1", "7-2", "19-2-1", "19-2-2"):
        p = next(x for x in parcels if x["owner_sheet"] == SHEET and x["lot_canon"] == k)
        print(f"  fixed 4-{k}: {p['calc_acres_utm']:.3f} ac")


if __name__ == "__main__":
    main()
