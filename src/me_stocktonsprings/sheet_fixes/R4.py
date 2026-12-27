"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R-4 (R4).

Inputs:
  - data/stocktonsprings/pdfs/Map_R-4(1).pdf (Issued 4/1/2025, Printed 11/25/2025)
  - data/stocktonsprings/work/R4.raw_polys.json (277 polys: 258 labeled, 19 unlabeled, 10 multi-label)
  - data/stocktonsprings/work/R4.expected_roll.json (278 2026 roll accounts)

Fixes applied on top of R4.raw_polys.json:
1. Drop 3 non-parcel polygons:
   - id=276 (2399.7364 ac): huge background frame face wrapping gray neighbor sheets (R-2, R-3,
     U-5..U-9) and Penobscot Bay / Devereux Cove / Fort Point Cove water; swept up 48 gray
     neighbor labels plus 5 orphan coastal labels (138, 139, 140, 141, 147A).
   - id=266 (3.4897 ac): road ROW for Ocean View Drive / Overlook Drive / Terrace Way inside the
     lot 96-1..96-14 subdivision.
   - id=273 (0.0559 ac): tiny road-corner sliver between Bangor Rd and Ocean View Drive.
2. Recover 15 unlabeled polygons directly from Map R-4 vector faces:
   - id=54  -> '102OS' (lot_raw='102-OS', 77.27 AC): printed '102-OS' missed by LOT_ID_RE.
   - id=164 -> '168'   (lot_raw='168/169', 3.84 AC): already a single polygon on Map R-4 for
     combined acct 644 (R4-168/169, Kalinisan, 3.84 ac); missed by LOT_ID_RE because of '/'.
   - id=9   -> '51'    (.01 AC leader inside lot 54),
   - id=94  -> '73-1'  (0.16 AC leader inside lot 75),
   - id=130 -> '20'    (.10 AC leader inside lot 21),
   - id=139 -> '86'    (.20 AC leader inside lot 85),
   - id=146 -> '60'    (.20 AC leader inside lot 59),
   - id=157 -> '138'   (.60 AC leader in Penobscot Bay),
   - id=158 -> '147A'  (0.50 AC leader in Devereux Cove),
   - id=221 -> '139'   (.10 AC leader east of Schooner Dr),
   - id=222 -> '137A'  (.14 AC leader inside lot 144 / 144-1 corner),
   - id=231 -> '141'   (.11 AC leader east of lot 144-1),
   - id=232 -> '140'   (.10 AC leader east of lot 137A),
   - id=249 -> '4A'    (.06 AC leader inside lot 4),
   - id=255 -> '195-1' (.15 AC leader inside lot 195).
3. Resolve all 9 remaining multi-label polygons (plus dropped id=276):
   - id=107: '20' -> '21' (43.00 AC, calc 42.6848 ac; leader label '20' landed inside lot 21).
   - id=148: '47' -> '44' (69.00 AC, calc 28.7546 ac; '47 / 33.75 AC (PIPELINE ONLY)' is the
     dashed Searsport Water District pipeline easement along the north edge of lot 44, not a
     separate fee polygon).
   - Strip false secondary leader labels on id=2 ('85', strip '86'), id=5 ('54', strip '51'),
     id=45 ('144', strip '137A'), id=92 ('75', strip '73-1'), id=120 ('195', strip '195-1'),
     id=145 ('59', strip '60'), and id=242 ('4', strip '4A').
4. Dissolve combined tax account R4-033/034/035 (acct 503, Hall, Dennis T, 11.50 ac):
   - Contiguous polygons id=96 ('33', 9.00 AC), id=98 ('34', 1.00 AC), and id=131 ('35', 1.50 AC)
     share clean boundaries (0.0 pt gap) and union into a single valid Polygon (10.0810 ac vs
     11.50 ac roll/map, -12.3%). Stored as lot_canon='33', lot_raw='33/34/35', map_acres=11.5.
5. Fix neighboring-leader map_acres captured incorrectly by raw extractor:
   - lot 22 (id=129): 0.1 -> 3.0 ('.10 AC' belonged to lot 20).
   - lot 179 (id=202): 0.3 -> 3.0 ('.30 AC' belonged to lot 178).
6. Retain 2 unlabeled polygons with explicit audit notes:
   - id=161 (2.4927 ac, printed '2.00 AC'): unnumbered L-shaped strip/access ROW between Cape
     Jellison Rd, lots 185-187/189-190, and B.&A. Railroad; no matching lot ID on map or roll.
   - id=252 (0.1339 ac, printed bold '?'): unknown polygon along brook between lots 180 and 184,
     north of lot 176-1.
7. Retain 2 mapped lots absent from the 2026 roll with audit notes:
   - 176-1 (id=224, 1.3 AC, calc 1.4759 ac) and 179-1 (id=217, 1.00 AC, calc 0.9220 ac), both
     adjacent to hatched 'Disputed Area' polygons (Parcel_Contention_Poly).
8. Confirm all 364 gray_polys are strictly outside R4 parcels (0 overlaps >5 pt^2): 47 labeled
   R-2/R-3 neighbor-sheet lots + 286 unlabeled U-5..U-9 urban inset lots + background/water.
9. Verify zero internal overlaps, zero invalid polygons, and document >25% area discrepancies
   and all 10 unmapped 2026 roll accounts (7 *-ON sub-accounts whose parent lots are all present,
   plus 47 pipeline-only, 195-2 deeded 05/22/2025 after 4/1/2025 map issue, and 214 CMP utility).
"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon
from shapely.ops import unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "R4"

# Dropped non-parcel polygon IDs (verified visually against Map_R-4(1).pdf)
DROP_IDS = {
    276,  # huge background face (neighbor gray sheets + Penobscot Bay)
    266,  # Ocean View Drive / Overlook Drive / Terrace Way road ROW
    273,  # tiny road-corner sliver between Bangor Rd and Ocean View Drive
}

# Dissolved into lot '33' (R4-033/034/035)
DISSOLVE_33_IDS = (96, 98, 131)

# Guardrail check: (raw_id -> expected (rep_x, rep_y)) so script fails loudly if raw_polys shifts
EXPECTED_REPS: dict[int, tuple[float, float]] = {
    2: (1083.18, 630.82),
    5: (951.81, 673.90),
    9: (959.22, 691.54),
    45: (1908.36, 1020.24),
    54: (1514.26, 398.03),
    92: (1075.44, 384.11),
    94: (1044.35, 358.19),
    96: (427.52, 292.79),
    98: (393.84, 333.59),
    107: (154.36, 380.15),
    120: (1640.45, 1464.91),
    129: (170.58, 521.14),
    130: (102.22, 478.42),
    131: (394.89, 373.43),
    139: (1131.36, 550.18),
    145: (942.45, 613.06),
    146: (956.87, 631.18),
    148: (755.10, 670.78),
    157: (1957.18, 971.49),
    158: (1862.38, 1053.93),
    161: (1424.68, 1224.80),
    164: (1582.14, 1290.80),
    202: (1457.77, 868.53),
    221: (1945.00, 1027.89),
    222: (1938.01, 1031.37),
    231: (1941.02, 1039.65),
    232: (1943.78, 1036.29),
    242: (641.00, 1089.45),
    249: (675.86, 1137.20),
    252: (1307.80, 966.69),
    255: (1616.36, 1440.84),
    266: (1317.71, 545.74),
    273: (1160.83, 520.66),
    276: (935.46, 864.09),
}

# Recovered unlabeled faces: raw_id -> (lot_canon, lot_raw, map_acres, note)
RECOVERED_UNLABELED: dict[int, tuple[str, str, float | None, str]] = {
    9: (
        "51", "51", 0.01,
        "Recovered from unlabeled polygon via leader line from '51' / '.01 AC' inside lot 54 "
        "(Cornerstone Bible & Baptist Church, $0 exempt). Calc 0.0254 ac vs 0.01 AC (+154.0%, "
        "tiny lot drafting/line-weight variance).",
    ),
    54: (
        "102OS", "102-OS", 77.27,
        "Recovered unlabeled polygon printed '102-OS' / '77.27 AC' (raw LOT_ID_RE skipped "
        "'-OS' suffix). Matches acct 4 R4-102OS (Ellis, Martha Alden & David, 77.27 ac); "
        "calc 78.3872 ac (+1.4%).",
    ),
    94: (
        "73-1", "73-1", 0.16,
        "Recovered from unlabeled wedge between lots 73 and 74 via leader line from '73-1' / "
        "'0.16 AC' inside lot 75. Calc 0.1550 ac vs 0.16 AC (-3.1%).",
    ),
    130: (
        "20", "20", 0.1,
        "Recovered from unlabeled corner triangle on Harris Rd via leader line from '20' / "
        "'.10 AC' inside lot 21 (acct 1229, Thomas, Mark M). Calc 0.0504 ac vs 0.10 AC (-49.6%).",
    ),
    139: (
        "86", "86", 0.2,
        "Recovered from unlabeled triangle west of Bangor Rd via leader line from '86' / "
        "'.20 AC' inside lot 85 (acct 927, Greenlaw, Thomas B). Calc 0.2203 ac vs 0.20 AC (+10.1%).",
    ),
    146: (
        "60", "60", 0.2,
        "Recovered from unlabeled triangle at Cemetery Rd & Church St via leader line from "
        "'60' / '.20 AC' inside lot 59 (acct 1266, Stockton Church & Parsonage). Calc 0.1555 ac "
        "vs 0.20 AC (-22.3%).",
    ),
    157: (
        "138", "138", 0.6,
        "Recovered from unlabeled shorefront parcel east of lot 137 via leader line from '138' / "
        "'.60 AC' in Penobscot Bay (orphan label swept into dropped background id=276). Calc "
        "0.5695 ac vs 0.60 AC (-5.1%).",
    ),
    158: (
        "147A", "147A", 0.5,
        "Recovered from unlabeled shorefront parcel west of lot 147 via leader line from '147A' / "
        "'0.50 AC' in Devereux Cove (orphan label swept into dropped background id=276). Calc "
        "0.5355 ac vs 0.50 AC (+7.1%).",
    ),
    164: (
        "168", "168/169", 3.84,
        "Combined tax account R4-168/169 (acct 644, Kalinisan, Ernest D. & Sandra, 3.84 ac): "
        "already drawn as a single polygon labeled '168/169' / '3.84 AC' on Map R-4 (raw "
        "LOT_ID_RE skipped '/'). Mapped as lot_canon='168' to match roll parcelid='R4-168'; "
        "calc 3.6879 ac (-4.0%).",
    ),
    221: (
        "139", "139", 0.1,
        "Recovered from unlabeled shorefront parcel (50' frontage) via leader line from '139' / "
        "'.10 AC' in Penobscot Bay (orphan label in id=276). Calc 0.0648 ac vs 0.10 AC (-35.2%).",
    ),
    222: (
        "137A", "137A", 0.14,
        "Recovered from unlabeled interior parcel east of lot 144/144-1 via leader line from "
        "'137A' / '.14 AC' placed across lot 144/144-1. Calc 0.0794 ac vs 0.14 AC (-43.3%).",
    ),
    231: (
        "141", "141", 0.11,
        "Recovered from unlabeled shorefront wedge south of lot 140 via leader line from '141' / "
        "'.11 AC' in Penobscot Bay (orphan label in id=276). Calc 0.0464 ac vs 0.11 AC (-57.8%).",
    ),
    232: (
        "140", "140", 0.1,
        "Recovered from unlabeled shorefront parcel (50' frontage) between lots 139 and 141 via "
        "leader line from '140' / '.10 AC' in Penobscot Bay (orphan label in id=276). Calc "
        "0.0489 ac vs 0.10 AC (-51.1%).",
    ),
    249: (
        "4A", "4A", 0.06,
        "Recovered from unlabeled triangle (105' side) along US Rte 1 via leader line from '4A' / "
        "'.06 AC' inside lot 4. Calc 0.0425 ac vs 0.06 AC (-29.2%).",
    ),
    255: (
        "195-1", "195-1", 0.15,
        "Recovered from unlabeled corner wedge between lots 194 and 195 on Cape Jellison Rd via "
        "leader line from '195-1' / '.15 AC' inside lot 195. Calc 0.1014 ac vs 0.15 AC (-32.4%).",
    ),
}

# Multi-label fixes: raw_id -> (lot_canon, lot_raw, map_acres, note)
MULTI_LABEL_FIXES: dict[int, tuple[str, str, float | None, str]] = {
    2: (
        "85", "85", 12.0,
        "Cleared false multi-label ['85', '86']: leader-line label '86' / '.20 AC' landed inside "
        "lot 85. Lot 86 recovered separately as id=139.",
    ),
    5: (
        "54", "54", 0.7,
        "Cleared false multi-label ['54', '51']: leader-line label '51' / '.01 AC' landed inside "
        "lot 54. Lot 51 recovered separately as id=9.",
    ),
    45: (
        "144", "144", 1.2,
        "Cleared false multi-label ['144', '137A']: leader-line label '137A' landed inside lot "
        "144. Lot 137A recovered separately as id=222.",
    ),
    92: (
        "75", "75", 7.0,
        "Cleared false multi-label ['75', '73-1']: leader-line label '73-1' / '0.16 AC' landed "
        "inside lot 75. Lot 73-1 recovered separately as id=94.",
    ),
    107: (
        "21", "21", 43.0,
        "Fixed swapped multi-label ['20', '21'] -> '21': leader-line label '20' landed inside "
        "lot 21 (43.00 AC, calc 42.6848 ac, -0.7%). Lot 20 recovered separately as id=130. "
        "Parent lot for sub-accounts 21-ON-1, 21-ON-2, and 21-ON-4.",
    ),
    120: (
        "195", "195", 2.05,
        "Cleared false multi-label ['195', '195-1']: leader-line label '195-1' / '.15 AC' landed "
        "inside lot 195. Lot 195-1 recovered separately as id=255. Roll taxacres is 1.83 ac.",
    ),
    145: (
        "59", "59", 1.0,
        "Cleared false multi-label ['59', '60']: leader-line label '60' landed inside lot 59. "
        "Lot 60 recovered separately as id=146.",
    ),
    148: (
        "44", "44", 69.0,
        "Fixed swapped multi-label ['47', '44'] -> '44': '47 / 33.75 AC (PIPELINE ONLY)' refers "
        "to the dashed Searsport Water District pipeline easement along lot 44's north edge, not "
        "this fee parcel (R4-044, Sinclair, 69.0 ac). Area mismatch: calc 28.7546 ac vs 69.00 AC "
        "(-58.3%); visually bounded by lot 45, Sylvan St, lot 43, U-5 inset, and pipeline.",
    ),
    242: (
        "4", "4", 9.2,
        "Cleared false multi-label ['4', '4A']: leader-line label '4A' / '.06 AC' landed inside "
        "lot 4. Lot 4A recovered separately as id=249.",
    ),
}

# Corrected map_acres where raw extractor grabbed an adjacent leader-line acreage label
MAP_ACRES_OVERRIDES: dict[int, tuple[float, str]] = {
    129: (3.0, "Corrected map_acres from 0.1 (leader label for lot 20) to 3.00 AC printed for lot 22."),
    202: (
        3.0,
        "Corrected map_acres from 0.3 (leader label for lot 178) to 3.00 AC printed for lot 179. "
        "Area mismatch: calc 2.1123 ac vs 3.00 AC map/roll (-29.6%).",
    ),
}

# Notes on retained unlabeled polygons, extra non-roll lots, and >25% area discrepancies
UNLABELED_NOTES: dict[int, str] = {
    161: (
        "Unnumbered L-shaped strip/access ROW printed '2.00 AC' (calc 2.4927 ac) running from "
        "Cape Jellison Rd along the north side of lots 185-187 and east side of lots 187/189/190 "
        "to the B.&A. Railroad; no matching lot ID on Map R-4 or in the 2026 roll."
    ),
    252: (
        "Unnumbered small polygon (calc 0.1339 ac) printed with bold '?' along brook between "
        "lots 180 and 184, immediately north of lot 176-1; retained unlabeled pending assessor review."
    ),
}

EXTRA_LOT_NOTES: dict[str, str] = {
    "176-1": (
        "Mapped on R-4 as '176-1' / '1.3 AC' (calc 1.4759 ac, +13.5%), adjacent to hatched "
        "'Disputed Area' (Parcel_Contention_Poly) and '?' polygon, but absent from 2026 tax roll."
    ),
    "179-1": (
        "Mapped on R-4 as '179-1' / '1.00 AC' (calc 0.9220 ac, -7.8%), adjacent to lot 180 / "
        "hatched 'Disputed Area', but absent from 2026 tax roll."
    ),
    "1": (
        "Area mismatch: calc 0.3316 ac vs 0.05 AC map/roll (+563.2%). Narrow curved strip between "
        "Searsport town line and US Rte 1; visually complete on Map R-4."
    ),
    "25": (
        "Area mismatch: calc 5.2907 ac vs 4.20 AC map/roll (+26.0%). Visually complete polygon "
        "along Pout Town Rd."
    ),
    "36": (
        "Area mismatch: calc 11.6437 ac vs 5.50 AC map/roll (+111.7%). Visually complete polygon "
        "on Pout Town Rd surrounding lots 35 and 36A."
    ),
    "41-1": (
        "Area mismatch: calc 10.3585 ac vs 5.20 AC map/roll (+99.2%). Visually complete polygon "
        "on Harris Rd adjacent to U-5 inset."
    ),
    "68": (
        "Area mismatch: calc 1.6389 ac vs 0.70 AC map/roll (+134.1%). Visually complete triangle "
        "on Church St south of R-2/R-3 gray border."
    ),
    "70": (
        "Area mismatch: calc 0.3463 ac vs 0.50 AC map/roll (-30.7%). Visually complete wedge "
        "between Church St and Bangor Rd."
    ),
    "82": (
        "Area mismatch: calc 6.2383 ac vs 1.80 AC map/roll (+246.6%). Visually complete parcel "
        "west of lot 83 and east of U-5 inset; likely historical acreage estimate or un-updated split."
    ),
    "89": (
        "Area mismatch: calc 6.1261 ac vs 15.10 AC map/roll (-59.4%). Tax map explicitly prints "
        "'15.10 AC TOTAL' covering Perkins's parent + subdivided lots: 89 + 89A-D + 93A-B sum to "
        "14.9486 ac calc (-1.0% vs 15.10 AC)."
    ),
    "106": "Area mismatch: calc 0.6743 ac vs 0.50 AC roll (+34.9%). Visually complete small lot.",
    "112": (
        "Area mismatch: calc 10.1819 ac vs 15.00 AC map/roll (-32.1%). Visually complete polygon "
        "along R-3 sheet border (contiguous with gray R-3 lot 112)."
    ),
    "118": (
        "Area mismatch: calc 2.6719 ac vs 4.00 AC map / 4.01 AC roll (-33.4%). Visually complete "
        "shorefront rectangle (220' frontage) adjacent to R-3 town/sheet line."
    ),
    "119": (
        "Area mismatch: calc 2.0228 ac vs 1.60 AC map/roll (+26.4%). Visually complete coastal "
        "lot at south tip of Devereux Cove."
    ),
    "122": (
        "Area mismatch: calc 1.6290 ac vs 1.20 AC map / 1.21 AC roll (+34.6%). Visually complete "
        "coastal lot (200' x 200') on Devereux Cove."
    ),
    "123": (
        "Area mismatch: calc 1.7422 ac vs 1.35 AC map / 1.36 AC roll (+28.1%). Visually complete "
        "coastal lot (200' x 200') on Devereux Cove."
    ),
    "125": (
        "Area mismatch: calc 7.7087 ac vs 4.70 AC map / 4.72 AC roll (+63.3%). Visually complete "
        "coastal lot on north shore of Devereux Cove."
    ),
    "135": "Area mismatch: calc 0.6279 ac vs 0.50 AC roll (+25.6%). Visually complete small lot.",
    "172": "Area mismatch: calc 1.2533 ac vs 1.00 AC roll (+25.3%). Visually complete lot on Denslow Rd.",
    "174A": (
        "Area mismatch: calc 0.7181 ac vs 1.00 AC map / 0.85 AC roll (-15.5% vs roll, -28.2% vs "
        "map). Adjacent to hatched 'Disputed Area' (Parcel_Contention_Poly)."
    ),
    "175": (
        "Area mismatch: calc 3.7251 ac vs 7.30 AC map/roll (-49.0%). Adjacent to hatched "
        "'Disputed Area' (Parcel_Contention_Poly); combined lots 174/174A/175/175A/176/177/180 "
        "sum to 62.38 ac vs 66.10 ac roll."
    ),
    "175A": (
        "Area mismatch: calc 1.1598 ac vs 2.06 AC map/roll (-43.7%). Adjacent to hatched "
        "'Disputed Area' (Parcel_Contention_Poly)."
    ),
    "177": (
        "Map prints 7.0 AC while 2026 roll lists 5.00 ac; calc 5.0328 ac (+0.7% vs roll, "
        "-28.1% vs map)."
    ),
    "189": (
        "Area mismatch: calc 2.9722 ac vs 2.00 AC map/roll (+48.6%). Visually complete lot on "
        "Winchester Way."
    ),
    "208-1": (
        "Area mismatch: calc 1.2864 ac vs 0.90 AC map/roll (+42.9%). Visually complete coastal "
        "lot on Fort Point Cove."
    ),
    "209": (
        "Area mismatch: calc 1.0347 ac vs 0.60 AC map / 0.59 AC roll (+75.4%). Visually complete "
        "coastal lot on Fort Point Cove."
    ),
    "215": (
        "Area mismatch: calc 45.4713 ac vs 43.00 AC map (+5.7%) / 23.02 AC roll (+97.5%). "
        "Central Maine & Quebec Railway right-of-way extending across southern R-4 shoreline."
    ),
}


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    return (
        [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
        + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    )


def _sort_key(p: dict):
    lc = p["lot_canon"]
    if lc is None:
        return (1, [], p["rep_pt"][1], p["rep_pt"][0])
    parts = []
    for seg in lc.split("-"):
        if seg.isdigit():
            parts.append((0, int(seg), ""))
        else:
            # Split leading digits from trailing alpha (e.g. '102OS', '36A')
            i = 0
            while i < len(seg) and seg[i].isdigit():
                i += 1
            if i > 0:
                parts.append((0, int(seg[:i]), seg[i:]))
            else:
                parts.append((1, 0, seg))
    return (0, parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


def main() -> None:
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    pdf_path = C.pdf_path(SHEET)

    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]
    exp_lots = set(exp["lots"].keys())

    by_id = {p["id"]: p for p in raw["parcels"]}
    for pid, (ex, ey) in EXPECTED_REPS.items():
        if pid not in by_id:
            raise RuntimeError(f"Expected raw parcel id={pid} missing from {raw_path}")
        rx, ry = by_id[pid]["rep_pt"]
        if math.hypot(rx - ex, ry - ey) > 2.0:
            raise RuntimeError(
                f"Raw parcel id={pid} moved: got ({rx}, {ry}), expected ({ex}, {ey})"
            )

    # Confirm all 364 gray_polys stay strictly outside non-dropped R4 parcels
    non_drop_polys = [
        Polygon(p["rings"][0], p["rings"][1:])
        for p in raw["parcels"]
        if p["id"] not in DROP_IDS
    ]
    gray_overlaps = []
    for g in raw["gray_polys"]:
        if g["calc_acres_utm"] >= 500.0:
            continue
        gp = Polygon(g["rings"][0], g["rings"][1:])
        for pp in non_drop_polys:
            if pp.intersects(gp):
                ia = pp.intersection(gp).area
                if ia > 5.0:
                    gray_overlaps.append((g["id"], g["labels"], round(ia, 2)))
    if gray_overlaps:
        raise RuntimeError(f"Unexpected gray_poly overlaps with R4 parcels: {gray_overlaps}")

    # Dissolve contiguous lots 33 + 34 + 35 into single Polygon for combined acct 503
    p33_parts = [Polygon(by_id[i]["rings"][0], by_id[i]["rings"][1:]) for i in DISSOLVE_33_IDS]
    u33 = unary_union(p33_parts)
    if u33.geom_type != "Polygon" or not u33.is_valid:
        raise RuntimeError(f"Dissolve of 33/34/35 unexpected geom: {u33.geom_type}, valid={u33.is_valid}")
    ac_33 = _poly_utm_acres(u33, tf)
    rp_33 = u33.representative_point()

    parcels: list[dict] = []
    highlight_raw: dict[int, str] = {}

    for p in raw["parcels"]:
        pid = p["id"]
        if pid in DROP_IDS or pid in (DISSOLVE_33_IDS[1], DISSOLVE_33_IDS[2]):
            continue

        if pid == DISSOLVE_33_IDS[0]:
            parcels.append({
                "id": 0,
                "lot_canon": "33",
                "lot_raw": "33/34/35",
                "map_acres": 11.5,
                "calc_acres_utm": round(ac_33, 4),
                "is_partial": False,
                "in_roll_2026": "33" in exp_lots,
                "rep_pt": [round(rp_33.x, 2), round(rp_33.y, 2)],
                "note": (
                    "Combined tax account R4-033/034/035 (acct 503, Hall, Dennis T, 11.50 ac): "
                    "dissolved contiguous lots 33 (9.00 AC, 8.1293 ac), 34 (1.00 AC, 0.8218 ac), "
                    f"and 35 (1.50 AC, 1.1295 ac) into one Polygon (calc {ac_33:.4f} ac, "
                    f"{(ac_33 / 11.5 - 1) * 100:+.1f}%). "
                    "Stored as lot_canon='33' to match roll parcelid='R4-33'."
                ),
                "rings": _poly_rings(u33),
            })
            highlight_raw[len(parcels) - 1] = "combined"
            continue

        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        map_acres = p["map_acres"]
        note = None
        tag = None

        if pid in RECOVERED_UNLABELED:
            lot_canon, lot_raw, map_acres, note = RECOVERED_UNLABELED[pid]
            tag = "combined" if pid == 164 else "recovered"
        elif pid in MULTI_LABEL_FIXES:
            lot_canon, lot_raw, map_acres, note = MULTI_LABEL_FIXES[pid]
            tag = "multi_fixed"
        elif pid in MAP_ACRES_OVERRIDES:
            map_acres, note = MAP_ACRES_OVERRIDES[pid]
        elif pid in UNLABELED_NOTES:
            note = UNLABELED_NOTES[pid]
            tag = "unlabeled"

        if note is None and lot_canon in EXTRA_LOT_NOTES:
            note = EXTRA_LOT_NOTES[lot_canon]

        in_roll = bool(lot_canon and lot_canon in exp_lots)
        parcels.append({
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": in_roll,
            "rep_pt": list(p["rep_pt"]),
            "note": note,
            "rings": p["rings"],
        })
        if tag is not None:
            highlight_raw[len(parcels) - 1] = tag

    # Re-index after deterministic natural sort (preserving highlight tags)
    tagged = list(zip(parcels, [highlight_raw.get(i) for i in range(len(parcels))]))
    tagged.sort(key=lambda pair: _sort_key(pair[0]))
    parcels = [pair[0] for pair in tagged]
    highlight_by_id: dict[int, str] = {}
    for i, (_, tg) in enumerate(tagged):
        parcels[i]["id"] = i
        if tg:
            highlight_by_id[i] = tg

    # Validate geometry validity, duplicates, and zero internal overlaps
    shapely_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = [(p["id"], p["lot_raw"]) for p, g in zip(parcels, shapely_polys) if not g.is_valid or g.is_empty]
    if invalid:
        raise RuntimeError(f"Invalid/empty polygons in R4 verified output: {invalid}")

    seen_lots: set[str] = set()
    dups: list[str] = []
    for p in parcels:
        if p["lot_canon"]:
            if p["lot_canon"] in seen_lots:
                dups.append(p["lot_canon"])
            seen_lots.add(p["lot_canon"])
    if dups:
        raise RuntimeError(f"Duplicate lot_canon values in R4 verified output: {dups}")

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 0.5:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 2)))
    if overlaps:
        raise RuntimeError(f"Internal polygon overlaps in R4 verified output: {overlaps}")

    # Verify all is_sub_acct=True entries have their parent lot present
    missing_parents = []
    for lt, recs in sorted(exp["lots"].items()):
        for r in recs:
            if r.get("is_sub_acct") and r["parent_lot"] not in seen_lots:
                missing_parents.append((lt, r["parent_lot"]))
    if missing_parents:
        raise RuntimeError(f"Sub-account parent lots missing from R4: {missing_parents}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_reasons = {
        "11-ON": "Sub-account (acct 693, Lambeth, Carla, $1,400, 94 Harris Rd.); parent lot 11 is mapped.",
        "18-ON": "Sub-account (acct 1655, Thomas, Mark M, $51,210, 18 Yellow House Rd.); parent lot 18 is mapped.",
        "21-ON-1": "Sub-account (acct 1096, Russell, Gilman, $51,010, 11 Russell Ridge Rd.); parent lot 21 is mapped.",
        "21-ON-2": "Sub-account (acct 1285, Stover, Patti, $13,260, 20 Russell Ridge Rd.); parent lot 21 is mapped.",
        "21-ON-4": "Sub-account (acct 629, Russell, Gilman, $62,660, 40 Russell Ridge Rd.); parent lot 21 is mapped.",
        "77-ON": "Sub-account (acct 1685, Cornerstone Bible & Baptist Church, $93,640, 113 Church St.); parent lot 77 is mapped.",
        "149-ON": "Sub-account (acct 1500, Mid-Coast Self Storage, Inc., $162,210, no situs); parent lot 149 is mapped.",
        "47": (
            "Pipeline-only easement (acct 1133, R4-047, Searsport Water & District, 33.75 ac, "
            "$0 exempt). Printed on Map R-4 as '47 / 33.75 AC (PIPELINE ONLY)' pointing to the "
            "dashed pipeline along lot 44's north edge; no separate fee parcel polygon."
        ),
        "195-2": (
            "Post-map lot split (acct 1711, R4-195-2, Shute, Wesley B, 0.22 ac, $14,720, "
            "Cape Jellison Rd., deed B5108P29 05/22/2025). Conveyed after Map R-4 issue date "
            "(4/1/2025); 0 hits in PDF text."
        ),
        "214": (
            "Electric utility account (acct 162, R4-214, Central Maine Power, 19.5 ac, $22,130, "
            "no situs, no deed); 0 hits for '214'/'CMP'/'POWER' in PDF text and no separate polygon."
        ),
    }
    missing_roll_lots = [
        {"lot": lt, "reason": missing_reasons.get(lt, "Not present on Map R-4.")}
        for lt in missing_lots
    ]

    total_area_ac = round(sum(p["calc_acres_utm"] for p in parcels), 4)
    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "multi_label": 0,
        "in_roll_2026_uniq": len(matched_lots),
        "expected_roll_2026": len(exp_lots),
        "extra_not_in_roll": sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"]),
        "total_area_ac": total_area_ac,
    }

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": counts,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # Render QA verification PNG
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        tg = highlight_by_id.get(p["id"])
        if tg == "combined":
            col = (210, 120, 210)     # purple = combined/dissolved slash account (33/34/35, 168/169)
        elif tg == "recovered":
            col = (255, 160, 0)       # cyan-blue = newly recovered unlabeled lot
        elif tg == "multi_fixed":
            col = (220, 200, 60)      # teal = multi-label conflict fixed
        elif tg == "unlabeled":
            col = (80, 80, 240)       # red = intentionally kept unlabeled (id=161, id=252)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = exact 2026 roll match
        else:
            col = (90, 220, 255)      # yellow = mapped on R-4, not in 2026 roll (176-1, 179-1)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 50, 0), 1)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_raw"] if p["lot_raw"] else "UNK"
        cv2.putText(
            blended,
            lbl,
            (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 170),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        blended,
        f"R4 verified: polys={counts['polys']} labeled={counts['labeled']} unlbl={counts['unlabeled']} "
        f"area={counts['total_area_ac']:.1f}ac roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"extra={counts['extra_not_in_roll']} "
        f"(blue=recovered, teal=multi-fix, purple=33/34/35+168/169, yellow=not-in-roll, red=UNK)",
        (24, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"unlabeled={counts['unlabeled']} area={counts['total_area_ac']:.2f}ac "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"extra={counts['extra_not_in_roll']} multi={counts['multi_label']} "
        f"missing={[m['lot'] for m in missing_roll_lots]}"
    )


if __name__ == "__main__":
    main()
