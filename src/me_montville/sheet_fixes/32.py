"""Reproducible verification and fix script for Montville, ME Tax Map 32.

Fixes applied:
1. Re-extract rectified/32.png with thresh=210, isolated-digit ink removal (<380 px),
   close_it=1, and make_valid(raw_contour).simplify(0.8, preserve_topology=True) — this:
   - Rescues lot 32-88-1-2 (14.86 ac vs 17.0 ac roll; silently dropped as MultiPolygon by vectorize.py!).
   - Cleanly separates almost ALL Ledge Pond camp lots (1..9, 1a..5a, 10..31, 39..47,
     56..74, 83..85, 26-86, 26-47) instead of splitting them into 142 bold-digit halves!
   - Preserves Z-hook-merged groups: 56-59 -> '056TO059' (exact 2026 roll account!),
     12 & 13 -> '12-13' (unparsed roll record MARTIN, AARON 0.28 ac), 14 & 15 -> '14-15',
     45 & 46 -> '45-46'.
2. Drop non-parcel polygons: Ledge Pond water (24.31 ac), Hidden Valley / Kingdom Rd
   ROW ribbon (2.11 ac), Ledge Pond Rd & shoreline ROW ribbons, fork island, and
   bottom-edge border sliver.
3. Keep all genuine drawn Ledge Pond camp lots (even those without individual 2026 roll
   accounts) with printed lot labels; note shared unparsed roll records (032-012 & 013,
   032-015 & 016, 032-047 & 048) and 'UNKNOWN' parcels (SW of 56 is candidate for 32-55,
   Fuller, 1.4 ac).
4. Label all cross-sheet matchline partials (26-15, 26-16, 26-47, 26-86, 27-11-1, 31-9,
   31-9-1, 31-23, 33-1, 38-1, 38-9).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "32"
INK_THRESH = 210
DROP_SMALL_INK_PX = 380
CLOSE_IT = 1
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800

# (seed_x, seed_y, action/owner_sheet, lot_canon, lot_raw, is_partial, note)
# Seed points correspond 1-to-1 to all 124 extracted polygons verified visually
# against 4x zoomed crops (32_exact_ids.png, 32_s1.png, 32_s2.png, 32_s3.png).
RULES = [
    # --- Non-parcel drops (14) ---
    (773.5, 546.5, "DROP", None, "Ledge Pond", False, "Water body (Ledge Pond)."),
    (2594.5, 559.0, "DROP", None, "Hidden Valley Rd", False, "Road ROW ribbon."),
    (287.8, 2392.5, "DROP", None, "border sliver", False, "Bottom-edge scan border sliver."),
    (2632.5, 17.0, "DROP", None, "Kingdom Rd N", False, "Road ROW north stub at sheet 26 matchline."),
    (912.4, 14.0, "DROP", None, "road fork island", False, "Tiny road fork median/island north of Ledge Pond Rd."),
    (942.2, 25.0, "DROP", None, "Ledge Pond Rd (E fork)", False, "Road ROW fork ribbon north of lot 40."),
    (910.1, 60.0, "DROP", None, "Ledge Pond Rd (fork)", False, "Road ROW ribbon."),
    (818.8, 128.5, "DROP", None, "Ledge Pond Rd (NE)", False, "Road ROW ribbon."),
    (727.6, 271.5, "DROP", None, "Ledge Pond Rd (N)", False, "Road ROW ribbon."),
    (576.8, 295.0, "DROP", None, "Ledge Pond back strip", False, "Narrow rear ROW/offset strip behind lots 60-74."),
    (729.6, 387.0, "DROP", None, "Ledge Pond shore strip", False, "Narrow shore/ROW strip between lots 10-47 and Ledge Pond."),
    (409.3, 864.0, "DROP", None, "Ledge Pond shore strip (S)", False, "Narrow shore/ROW strip between lots 1-9 and Ledge Pond."),
    (342.0, 663.0, "DROP", None, "Ledge Pond Rd (S)", False, "Road ROW ribbon."),
    (321.4, 823.5, "DROP", None, "Ledge Pond Rd (SW)", False, "Road ROW ribbon."),
    (545.5, 472.0, "DROP", None, "Ledge Pond Rd (mid)", False, "Road ROW ribbon."),

    # --- Large Sheet 32 parcels (owning, 14) ---
    (3352.0, 511.5, "32", "88-1-2", "88.1.2", True, "Rescued MultiPolygon dropped by vectorize.py (14.86 ac + sheet 31 slivers 0.51 ac = 15.37 ac vs 17.0 ac roll, -9.6%)."),
    (2926.8, 273.5, "32", "88-1-1", "88.1.1", True, "Main part (5.34 ac) of 32-88-1-1; + sheet 31 (0.15 ac) = 5.49 ac vs 3.0 ac roll (+83.0%; visually complete)."),
    (3423.8, 256.0, "32", "88-2", "88.2", True, "Sheet 32 part (11.84 ac) of 32-88-2; continues onto sheets 31 (7.10 ac) and 26 (13.1 ac) = 32.0 ac vs 47.0 ac roll."),
    (2999.8, 667.0, "32", "89", "89", False, "Sheet 32 lot 89 (22.78 ac vs 24.0 ac roll, -5.1%)."),
    (2723.6, 934.5, "32", "90", "90", False, "Sheet 32 lot 90 (35.66 ac vs 55.0 ac roll, -35.2%; visually complete polygon)."),
    (2067.5, 544.0, "32", "91-1", "91.1", False, "Sheet 32 lot 91-1 (57.11 ac vs 100.0 ac roll, -42.9%; visually complete polygon)."),
    (2375.8, 190.5, "32", "91-2", "91.2", True, "Sheet 32 part (17.39 ac) of 32-91-2; + sheet 26 #10 (15.8 ac) = 33.19 ac vs 38.0 ac roll (-12.7%)."),
    (258.1, 361.0, "32", "92", "92", True, "Main body (21.17 ac) of 32-92 (roll = 43.0 ac, MARTIN, RICHARD; likely includes legacy camp/back lots)."),
    (240.2, 112.5, "32", "92", "p/o 92", True, "NW strip (1.56 ac) east of 27-11 line, north of old shoreline/road line."),
    (130.5, 744.5, "32", "92", "p/o 92 (SW)", True, "SW triangle (0.22 ac) between 27-11/33-1 corner and lot 1a."),
    (20.2, 678.5, "32", "92", "p/o 92 (edge)", True, "Small left-edge corner (0.09 ac) at 32/33 matchline north of 33-1."),
    (3301.1, 2056.5, "32", "94", "94", True, "Main part (25.26 ac) of 32-94; + sheet 31 #22 (10.83 ac) = 36.09 ac vs 45.6 ac roll (-20.8%)."),
    (2413.7, 1591.0, "32", "95", "95", True, "Main part (47.63 ac) of 32-95; + sheet 33 #15 (1.02 ac) = 48.66 ac vs 65.0 ac roll (-25.1%)."),
    (3003.9, 1809.5, "32", "96", "96", False, "Sheet 32 lot 96 (12.18 ac vs 10.0 ac roll, +21.8%)."),

    # --- Cross-sheet matchline partials (11) ---
    (2696.8, 31.5, "26", "15", "26-15", True, "Cross-sheet partial at sheet 26 matchline (near 26-15 / Kingdom Rd)."),
    (2918.2, 82.0, "26", "16", "26-16", True, "Cross-sheet partial owned by sheet 26 lot 16."),
    (1195.0, 11.5, "26", "47", "26-47", True, "Cross-sheet partial labeled 26-47 (arrow points to NE corner; not separate in 2026 roll)."),
    (892.8, 24.5, "26", "86", "26-86", True, "Cross-sheet partial labeled 26-86 (not separate in 2026 roll)."),
    (68.7, 186.0, "27", "11-1", "27-11", True, "Cross-sheet partial labeled 27-11; subdivided in 2026 roll as 27-11-1 (202 ac) & 27-11-2 (2 ac)."),
    (3532.0, 848.0, "31", "9", "31-9", True, "Cross-sheet partial owned by sheet 31 lot 9."),
    (3529.0, 1175.0, "31", "9-1", "31-9.1", True, "Cross-sheet partial owned by sheet 31 lot 9-1."),
    (3328.6, 1470.5, "31", "23", "31-23", True, "Cross-sheet partial owned by sheet 31 lot 23."),
    (1081.0, 1418.5, "33", "1", "33-1", True, "Cross-sheet partial owned by sheet 33 lot 1 (Kingdom Land LLC, 287.5 ac)."),
    (2679.5, 2309.5, "38", "1", "38-1", True, "Cross-sheet partial owned by sheet 38 lot 1."),
    (2952.2, 2273.0, "38", "9", "38-9", True, "Cross-sheet partial owned by sheet 38 lot 9."),

    # --- Ledge Pond 'UNKNOWN' parcels & dashed 31 strip (4) ---
    (285.2, 666.0, "32", "55", "UNKNOWN (32-55)", False, "Labeled 'UNKNOWN' SW of lot 56 (0.84 ac); matches roll acct 373 (32-55, Fuller, Loren & Terri A., 1.4 ac, deed B1708P126 shared with adjacent 056TO059 and 032-015 & 016)."),
    (736.4, 154.0, "32", None, "UNKNOWN", False, "Labeled 'UNKNOWN' between lots 74 and 83 (1.22 ac); Z-hooked across Ledge Pond Rd to unlabeled shore strip (1.29 ac)."),
    (824.4, 204.5, "32", None, "UNKNOWN (shore)", False, "Unlabeled shore strip (1.29 ac) east of Ledge Pond Rd; Z-hooked to 'UNKNOWN' (#24) and dashed/Z-hooked toward lot 39 (roll 32-39 = 0.15 ac)."),
    (783.6, 166.0, "32", "31", "p/o 31 (dashed)", True, "Small strip NE of lot 31 separated by dashed line with Z-hook to lot 31."),

    # --- Ledge Pond lots 1a..5a (9) ---
    (186.0, 816.5, "32", "1A", "1a", False, "Ledge Pond camp lot 1a (not separate in 2026 roll)."),
    (210.2, 801.5, "32", "2A", "2a", False, "Ledge Pond camp lot 2a (not separate in 2026 roll)."),
    (231.5, 785.0, "32", "3A", "3a", True, "Ledge Pond camp lot 3a (south of curvy line; not separate in 2026 roll)."),
    (205.0, 717.0, "32", "3A", "p/o 3a", True, "Ledge Pond camp lot 3a (north of curvy line)."),
    (250.2, 766.5, "32", "4A", "4a", True, "Ledge Pond camp lot 4a (south of curvy line; not separate in 2026 roll)."),
    (232.0, 709.5, "32", "4A", "p/o 4a", True, "Ledge Pond camp lot 4a (north of curvy line)."),
    (301.5, 781.0, "32", "5A", "5a", True, "Ledge Pond camp lot 5a (main, south of curvy line; not separate in 2026 roll)."),
    (317.8, 761.5, "32", "5A", "p/o 5a", True, "Ledge Pond camp lot 5a (SE corner split by bold digit/line)."),

    # --- Ledge Pond lots 1..11 (13) ---
    (276.3, 913.0, "32", "1", "1", False, "Ledge Pond camp lot 1 (not separate in 2026 roll)."),
    (297.6, 900.0, "32", "2", "2", False, "Ledge Pond camp lot 2 (not separate in 2026 roll)."),
    (327.6, 884.5, "32", "3", "3", False, "Ledge Pond camp lot 3 (not separate in 2026 roll)."),
    (333.5, 871.0, "32", "4", "4", False, "Ledge Pond camp lot 4 (not separate in 2026 roll)."),
    (348.9, 853.5, "32", "5", "5", True, "Ledge Pond camp lot 5 (NW half; not separate in 2026 roll)."),
    (381.4, 871.5, "32", "5", "p/o 5", True, "SE tip of lot 5 split by bold digit '5'."),
    (360.1, 838.0, "32", "6-7", "6 & 7", False, "Ledge Pond camp lots 6 & 7 (merged across faint interior divider, 0.172 ac combined; neither is separate in 2026 roll)."),
    (383.7, 807.0, "32", "8", "8", False, "Ledge Pond camp lot 8 (not separate in 2026 roll)."),
    (401.6, 782.5, "32", "9", "9", False, "Ledge Pond camp lot 9 (not separate in 2026 roll)."),
    (368.2, 717.5, "32", "10", "10", True, "Ledge Pond camp lot 10 (north of curvy line; not separate in 2026 roll)."),
    (361.0, 771.0, "32", "10", "p/o 10", True, "Ledge Pond camp lot 10 (south of curvy line)."),
    (375.0, 679.0, "32", "11", "11", False, "Ledge Pond camp lot 11 (not separate in 2026 roll)."),

    # --- Ledge Pond lots 12..31 (east/pond side, SW -> NE) ---
    (399.5, 660.5, "32", "12-13", "12 & 13", True, "Z-hook merged lots 12 & 13; matches unparsed 2026 roll record (MARTIN, AARON, 0.28 ac, 'Ledge Pond 032-012 & 013')."),
    (444.0, 645.5, "32", "12-13", "p/o 13", True, "SE corner of lot 13 split by Z-hook line."),
    (452.0, 616.0, "32", "15-16", "15 & 16", True, "Z-hook merged lots 15 & 16 (lot 15; previously mislabeled '14 & 15' while lot 14 was dropped by digit ink); matches 2026 roll acct 323 (Fuller, Loren & Terri A., 0.18 ac, B1708P126, 'Ledge Pond Rd. 032-015 & 016')."),
    (473.4, 594.0, "32", "15-16", "15 & 16", True, "Z-hook merged lots 15 & 16 (lot 16); matches 2026 roll acct 323 (Fuller, Loren & Terri A., 0.18 ac, B1708P126, 'Ledge Pond Rd. 032-015 & 016')."),
    (490.2, 574.0, "32", "17", "17", False, "2026 roll match 32-17 (MARTIN, RICHARD, 0.10 ac)."),
    (511.1, 553.5, "32", "18", "18", False, "Ledge Pond camp lot 18 (not separate in 2026 roll)."),
    (539.4, 529.5, "32", "19", "19", False, "2026 roll match 32-19 (Hood, Charlene, 0.23 ac)."),
    (560.3, 487.0, "32", "20", "20", True, "2026 roll match 32-20 (Graham, Robert, 0.11 ac); digit-split NW half."),
    (576.8, 520.5, "32", "20", "p/o 20", True, "SE half of lot 20 split by bold digit '20'."),
    (580.4, 469.5, "32", "21", "21", True, "Ledge Pond lot 21 (NW half; not separate in 2026 roll)."),
    (595.2, 491.5, "32", "21", "p/o 21", True, "SE half of lot 21 split by bold digit '21'."),
    (610.7, 475.5, "32", "22", "p/o 22 (SE)", True, "SE half of lot 22 split by bold digit '22'."),
    (599.4, 449.5, "32", "22", "22", True, "Ledge Pond lot 22 (NW half; not separate in 2026 roll)."),
    (627.8, 453.0, "32", "23", "23", False, "Ledge Pond lot 23 (SE half; not separate in 2026 roll)."),
    (653.5, 422.0, "32", "24", "24", False, "Ledge Pond lot 24 (not separate in 2026 roll)."),
    (661.8, 408.5, "32", "25", "25", True, "Ledge Pond lot 25 (SE half; not separate in 2026 roll)."),
    (656.2, 392.0, "32", "25", "p/o 25", True, "Ledge Pond lot 25 (NW half)."),
    (666.2, 377.0, "32", "26", "26", False, "Ledge Pond lot 26 (NW half; not separate in 2026 roll)."),
    (682.5, 359.5, "32", "27", "27", True, "Ledge Pond lot 27 (NW half; not separate in 2026 roll)."),
    (703.8, 376.0, "32", "27", "p/o 27", True, "Ledge Pond lot 27 (SE half)."),
    (697.9, 341.0, "32", "28", "28", True, "Ledge Pond lot 28 (NW half; not separate in 2026 roll)."),
    (723.1, 367.0, "32", "28", "p/o 28", True, "Ledge Pond lot 28 (SE half)."),
    (716.4, 330.0, "32", "29", "29", True, "Ledge Pond lot 29 (NW half; not separate in 2026 roll)."),
    (742.2, 349.5, "32", "29", "p/o 29", True, "Ledge Pond lot 29 (SE half)."),
    (725.2, 307.0, "32", "30", "30", True, "Ledge Pond lot 30 (NW half; not separate in 2026 roll)."),
    (759.7, 332.5, "32", "30", "p/o 30", True, "Ledge Pond lot 30 (SE half)."),
    (759.0, 301.5, "32", "31", "31", False, "Ledge Pond lot 31 (main; not separate in 2026 roll)."),

    # --- Ledge Pond lots 39..47 (NE pond side, 8) ---
    (925.9, 117.5, "32", "39", "39", False, "2026 roll match 32-39 (Edgecomb & Ross, 0.15 ac)."),
    (957.9, 102.0, "32", "40", "40", False, "Ledge Pond lot 40 (not separate in 2026 roll)."),
    (970.7, 87.0, "32", "41", "41", False, "Ledge Pond lot 41 (not separate in 2026 roll)."),
    (1006.5, 75.0, "32", "42", "42", False, "Ledge Pond lot 42 (not separate in 2026 roll)."),
    (1021.4, 58.5, "32", "43", "43", False, "2026 roll match 32-43 (Blessing, Carolyn, 1.5 ac; lot polygon is ~0.18 ac, -88% — roll likely includes back/adjacent acreage)."),
    (1051.0, 47.5, "32", "44", "44", False, "Ledge Pond lot 44 (not separate in 2026 roll)."),
    (1111.4, 41.5, "32", "45-46", "45 & 46", True, "Z-hook merged lots 45 & 46; matches 2026 roll acct 129 (BLESSING REAL ESTATE & TRUST, 0.75 ac, '29 Blessing Drive 032-045 & 046')."),
    (1157.8, 26.0, "26", "47", "47", True, "Cross-sheet south corner of lot 26-47 (arrow points north to sheet 26); dissolves into 26-47; roll acct 127 (Blessing, Carolyn, 'Ledge Pond 032-047 & 048')."),

    # --- Ledge Pond lots 56..74 (west/inland side, SW -> NE) ---
    (385.5, 568.5, "32", "056TO059", "56-59", False, "Z-hook merged lots 56-59; exact 2026 roll match 32-056TO059 (Fuller, Loren & Terri A., 0.8 ac vs ~0.53 ac drawn)."),
    (415.6, 513.5, "32", "60", "60", True, "Ledge Pond lot 60 (NW half; not separate in 2026 roll)."),
    (445.6, 547.5, "32", "60", "p/o 60", True, "SE half of lot 60."),
    (457.2, 504.0, "32", "61", "61", False, "Ledge Pond lot 61 (not separate in 2026 roll)."),
    (451.2, 483.5, "32", "62", "62", False, "Ledge Pond lot 62 (not separate in 2026 roll)."),
    (467.4, 452.0, "32", "63", "63", True, "Ledge Pond lot 63 (NW half; not separate in 2026 roll)."),
    (501.9, 482.5, "32", "63", "p/o 63", True, "SE half of lot 63."),
    (491.4, 447.0, "32", "64", "64", False, "Ledge Pond lot 64 (not separate in 2026 roll)."),
    (508.0, 427.5, "32", "65", "65", False, "Ledge Pond lot 65 (not separate in 2026 roll)."),
    (522.8, 395.0, "32", "66", "66", True, "Ledge Pond lot 66 (NW half; not separate in 2026 roll)."),
    (546.5, 391.0, "32", "67", "67", False, "Ledge Pond lot 67 (not separate in 2026 roll)."),
    (559.3, 426.0, "32", "66", "p/o 66", True, "SE half of lot 66."),
    (589.9, 372.0, "32", "68", "68", False, "Ledge Pond lot 68 (not separate in 2026 roll)."),
    (605.2, 351.5, "32", "69", "69", False, "Ledge Pond lot 69 (not separate in 2026 roll)."),
    (636.1, 350.5, "32", "70", "p/o 70 (SE)", True, "SE half of lot 70."),
    (597.5, 317.0, "32", "70", "70", True, "Ledge Pond lot 70 (NW half; not separate in 2026 roll)."),
    (666.8, 304.5, "32", "72", "p/o 72 (SE)", True, "SE half of lot 72."),
    (638.4, 311.5, "32", "71", "71", False, "Ledge Pond lot 71 (not separate in 2026 roll)."),
    (633.6, 277.5, "32", "72", "72", True, "Ledge Pond lot 72 (NW half; not separate in 2026 roll)."),
    (674.0, 270.5, "32", "73", "73", False, "Ledge Pond lot 73 (not separate in 2026 roll)."),
    (697.3, 251.5, "32", "74", "74", False, "Ledge Pond lot 74 (not separate in 2026 roll)."),

    # --- Ledge Pond lots 83..85 (top left, west of fork, 4) ---
    (793.5, 42.0, "32", "83", "83", True, "Ledge Pond lot 83 (NW half; not separate in 2026 roll)."),
    (830.7, 77.0, "32", "83", "p/o 83", True, "SE half of lot 83."),
    (833.8, 44.5, "32", "84", "84", False, "Ledge Pond lot 84 (not separate in 2026 roll)."),
    (874.1, 40.5, "32", "85", "85", False, "Ledge Pond lot 85 (not separate in 2026 roll)."),
]


def _utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + hs


def _iter_polys(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    out: list[Polygon] = []
    for g in getattr(geom, "geoms", []):
        out.extend(_iter_polys(g))
    return out


def _extract_polys(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    # Remove isolated bold-digit ink components while preserving connected parcel linework
    ni, lbi, sti, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros_like(ink)
    for i in range(1, ni):
        if sti[i, cv2.CC_STAT_AREA] >= DROP_SMALL_INK_PX:
            keep[lbi == i] = 1
    ink = keep
    ink[:4, :] = 1; ink[-4:, :] = 1; ink[:, :4] = 1; ink[:, -4:] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=CLOSE_IT)
    white = (1 - ink).astype(np.uint8) * 255
    nw, lbw, stw, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    cw = np.zeros_like(white)
    for i in range(1, nw):
        if stw[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            cw[lbw == i] = 255
    cnts, hier = cv2.findContours(cw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys: list[Polygon] = []
    if hier is not None:
        h0 = hier[0]
        for idx, c in enumerate(cnts):
            if h0[idx][3] != -1 or cv2.contourArea(c) < MIN_FACE_PX:
                continue
            pts = [(float(p[0][0]), float(p[0][1])) for p in c]
            if len(pts) < 3:
                continue
            holes = []
            ch = h0[idx][2]
            while ch != -1:
                if cv2.contourArea(cnts[ch]) >= MAX_HOLE_FILL_PX:
                    hpts = [(float(p[0][0]), float(p[0][1])) for p in cnts[ch]]
                    if len(hpts) >= 3:
                        holes.append(hpts)
                ch = h0[ch][0]
            g = Polygon(pts, holes)
            if not g.is_valid:
                g = make_valid(g)
            for part in _iter_polys(g):
                if part.area >= MIN_FACE_PX:
                    tol = 0.6 if part.area < 12000 else 1.2
                    sp = part.simplify(tol, preserve_topology=True)
                    if not sp.is_valid:
                        sp = make_valid(sp)
                    for pp in _iter_polys(sp):
                        if pp.area >= MIN_FACE_PX:
                            polys.append(pp)
    polys.sort(key=lambda g: -g.area)
    return polys


def _sort_key(p: dict):
    own = p["owner_sheet"] != SHEET
    if p["lot_canon"] is None:
        return (2, p["owner_sheet"], [], 0, p["rep_pt"][1], p["rep_pt"][0])
    parts = [(0, int(s), "") if s.isdigit() else (1, 0, s) for s in p["lot_canon"].split("-")]
    return (1 if own else 0, p["owner_sheet"], parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


def _render_qa(im_bgr: np.ndarray, parcels: list[dict], counts: dict, qa_path: str) -> None:
    sc = 0.5
    H, W = im_bgr.shape[:2]
    vis = cv2.resize(im_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    ov = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] == "88-1-2" and p["owner_sheet"] == SHEET:
            col = (255, 175, 40)      # blue = rescued 88-1-2
        elif p["in_roll_2026"]:
            col = (120, 220, 120)     # green = 2026 roll match
        elif p["owner_sheet"] == SHEET and p["lot_canon"] is None:
            col = (180, 180, 180)     # gray = UNKNOWN
        elif p["owner_sheet"] == SHEET:
            col = (90, 225, 255)      # yellow = camp lot not separate in roll
        else:
            col = (180, 200, 255)     # peach = cross-sheet
        cv2.fillPoly(ov, [pts], col)
        for h in p["rings"][1:]:
            cv2.fillPoly(ov, [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0), 1)
    vis = cv2.addWeighted(ov, 0.34, vis, 0.66, 0)
    for p in parcels:
        if p["calc_acres_utm"] < 0.4:
            continue
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_raw"] if p["lot_canon"] is None else (p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}")
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        tx, ty = max(4, min(vis.shape[1] - 90, cx - 22)), max(34, min(vis.shape[0] - 8, cy + 4))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 160), 1, cv2.LINE_AA)
    banner = (
        f"Sheet {SHEET} verified: polys={counts['polys']} own={counts['own_sheet_polys']} "
        f"cross={counts['cross_sheet_polys']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"invalid={counts['invalid']} overlaps={counts['overlaps']} (green=roll, yellow=camp, blue=rescued)"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (255, 255, 255), -1)
    cv2.putText(vis, banner, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 0, 120), 2, cv2.LINE_AA)
    cv2.imwrite(qa_path, vis)


def main() -> None:
    tf = G.load_mosaic_transform()
    im_bgr = cv2.imread(C.rect_path(SHEET))
    im_gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())

    polys = _extract_polys(im_gray)
    # Diagnostic dump mode if run with --dump
    if "--dump" in sys.argv:
        os.makedirs("/tmp/mv_28_33", exist_ok=True)
        sc = 2.0
        x0, y0, x1, y1 = 0, 0, 1260, 960
        vis = cv2.resize(im_bgr[y0:y1, x0:x1], (int((x1 - x0) * sc), int((y1 - y0) * sc)), interpolation=cv2.INTER_CUBIC)
        ov = vis.copy()
        pal = [(180, 230, 180), (230, 200, 170), (200, 185, 235), (170, 225, 235), (235, 225, 170), (225, 180, 225)]
        for i, g in enumerate(polys):
            rp = g.representative_point()
            if g.area > 50000 or rp.x > x1 or rp.y > y1:
                continue
            pts = np.array([[(x - x0) * sc, (y - y0) * sc] for x, y in g.exterior.coords], dtype=np.int32)
            cv2.fillPoly(ov, [pts], pal[i % len(pal)])
            cv2.polylines(vis, [pts], True, (180, 50, 0), 1)
        vis = cv2.addWeighted(ov, 0.35, vis, 0.65, 0)
        for i, g in enumerate(polys):
            rp = g.representative_point()
            if g.area > 50000 or rp.x > x1 or rp.y > y1:
                continue
            cx, cy = int((rp.x - x0) * sc), int((rp.y - y0) * sc)
            cv2.putText(vis, str(i), (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(vis, str(i), (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite("/tmp/mv_28_33/32_exact_ids.png", vis)
        print(f"Dumped {len(polys)} polys to /tmp/mv_28_33/32_exact_ids.png")
        for i, g in enumerate(polys):
            rp = g.representative_point()
            print(f"  #{i:3d} px={g.area:8.0f} rep=({rp.x:6.1f},{rp.y:6.1f})")
        return

    used_rules = set()
    parcels = []
    dropped = 0
    for idx, g in enumerate(polys):
        hits = [ri for ri, r in enumerate(RULES) if g.contains(Point(r[0], r[1]))]
        if len(hits) != 1:
            rp = g.representative_point()
            raise RuntimeError(f"Sheet {SHEET} poly #{idx} (area={g.area:.0f}, rep=({rp.x:.1f},{rp.y:.1f}), bounds={g.bounds}) matched rules {hits}")
        ri = hits[0]
        used_rules.add(ri)
        _, _, osh, lc, lr, isp, note = RULES[ri]
        if osh == "DROP":
            dropped += 1
            continue
        rp = g.representative_point()
        ac = round(_utm_acres(g, tf), 3)
        parcels.append({
            "id": 0,
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": bool(isp),
            "in_roll_2026": bool(osh == SHEET and lc and lc in exp_lots),
            "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
            "note": note,
            "rings": _poly_rings(g),
        })
    unused = [(i, RULES[i][4]) for i in range(len(RULES)) if i not in used_rules]
    if unused:
        raise RuntimeError(f"Sheet {SHEET} unused rules: {unused}")

    # Recover lot 14 (dropped below MIN_FACE_PX by bold digit '14' ink; exact corners
    # verified visually against 5x crop of rectified/32.png). Subtract from any
    # overlapping neighbor so internal overlaps remain strictly 0.
    lot14_poly = Polygon([(413.0, 621.0), (427.0, 607.0), (452.0, 637.0), (452.0, 661.0), (413.0, 621.0)])
    for p in parcels:
        pg = Polygon(p["rings"][0], p["rings"][1:])
        if pg.intersects(lot14_poly):
            diff = make_valid(pg.difference(lot14_poly))
            parts = _iter_polys(diff)
            if parts:
                best = max(parts, key=lambda z: z.area)
                p["rings"] = _poly_rings(best)
                rp = best.representative_point()
                p["rep_pt"] = [round(rp.x, 1), round(rp.y, 1)]
                p["calc_acres_utm"] = round(_utm_acres(best, tf), 3)
    rp14 = lot14_poly.representative_point()
    parcels.append({
        "id": 0,
        "owner_sheet": SHEET,
        "lot_canon": "14",
        "lot_raw": "14",
        "map_acres": None,
        "calc_acres_utm": round(_utm_acres(lot14_poly, tf), 3),
        "is_partial": False,
        "in_roll_2026": False,
        "rep_pt": [round(rp14.x, 1), round(rp14.y, 1)],
        "note": "Recovered Ledge Pond lot 14 from exact scan corners (dropped by bold digit '14' ink; no Z-hook; not separate in 2026 roll).",
        "rings": _poly_rings(lot14_poly),
    })

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    spolys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = sum(1 for g in spolys if not g.is_valid)
    overlaps = 0
    for i in range(len(spolys)):
        for j in range(i + 1, len(spolys)):
            if spolys[i].intersects(spolys[j]) and spolys[i].intersection(spolys[j]).area > 1.0:
                overlaps += 1
    assert invalid == 0 and overlaps == 0, f"invalid={invalid} overlaps={overlaps}"

    matched = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] in exp_lots}
    reasons = {
        "55": "Not labeled on the 2021 tax map (Fuller, Loren & Terri A., 1.4 ac, Ledge Pond Rd); likely corresponds to the 'UNKNOWN' parcel (1.04 ac) immediately SW of Fuller's lots 56-59.",
    }
    missing = [{"lot": lt, "reason": reasons.get(lt, "Unmapped.")} for lt in sorted(exp_lots - matched)]

    counts = {
        "polys": len(parcels),
        "dropped_non_parcels": dropped,
        "own_sheet_polys": sum(1 for p in parcels if p["owner_sheet"] == SHEET),
        "cross_sheet_polys": sum(1 for p in parcels if p["owner_sheet"] != SHEET),
        "in_roll_2026_uniq": len(matched),
        "expected_roll_2026": len(exp_lots),
        "invalid": invalid,
        "overlaps": overlaps,
    }
    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
        "missing_roll_lots": missing,
        "counts": counts,
    }
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out, f, indent=2)
    _render_qa(im_bgr, parcels, counts, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))

    by_lot = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            by_lot[p["lot_canon"]] = by_lot.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    print(f"Sheet {SHEET} VERIFIED: polys={counts['polys']} (own={counts['own_sheet_polys']}, cross={counts['cross_sheet_polys']}, dropped={dropped}) roll26={len(matched)}/{len(exp_lots)} invalid={invalid} overlaps={overlaps} missing={[m['lot'] for m in missing]}")
    for lt in sorted(exp_lots):
        ta = sum(r["taxacres"] or 0 for r in exp["lots"][lt])
        ca = by_lot.get(lt, 0)
        flag = "  <-- >25%" if ta > 0 and ca > 0 and abs(ca / ta - 1.0) > 0.25 else ""
        print(f"  {SHEET}-{lt:8s}: calc={ca:7.3f} ac  tax={ta:7.2f} ac{flag}")


if __name__ == "__main__":
    main()
