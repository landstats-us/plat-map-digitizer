"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R-3 (R3).

Fixes applied on top of R3.raw_polys.json (179 raw Parcel_Poly faces):
1. Drop 4 non-parcel polygons:
   - id=178 (2331.5281 ac, false multi_label=['146', ...167 labels]): viewport surround /
     Penobscot Bay water polygonization artifact. No lot 146 exists on R3 ('146' falls
     inside gray U-1 overlap at (214.2, 531.7)).
   - id=117 (0.0228 ac): microscopic drafting sliver (~0.11 pt tall x 368 pt wide) along
     the line between 45A-1 and 43/52.
   - id=147 (0.7384 ac): private access road / ROW strip along the NW side of lots 126,
     127, and 128 (continuation of the dashed lane from 125; no parcel hook).
   - id=177 (3.4901 ac): curved subdivision road ROW inside the gray R-4 sheet area.
2. Split 3 false multi-label polygons and recover their 3 small leader-line lots:
   - id=11 (['35', '32']) -> lot 35 (11.1761 ac vs 12.0 AC); recover unlabeled id=12
     (0.1100 ac vs 0.10 AC) as lot 32 (gray leader line from '32 / .10 AC').
   - id=137 (['112-1', '124']) -> lot 124 (8.2056 ac vs 8.25 AC); recover unlabeled id=163
     (0.0627 ac vs 0.08 AC) as lot 112-1 (arrow leader line from '112-1 / .08 AC').
   - id=157 (['123', '115']) -> lot 115 (2.1208 ac vs 2.00 AC); recover unlabeled id=170
     (0.0325 ac vs 0.01 AC) as lot 123 (arrow leader line from '123 / .01 AC').
3. Recover 5 unlabeled hooked parcel parts confirmed by double-ended parcel hooks and
   owner/acreage/situs evidence:
   - id=64 (14.3046 ac) -> p/o 53 (hooked across CMP R/W 143; contains 'CURTIS LANE',
     matching R3-53 situs '9 Curtis Lane'; combined 51.4541 vs 55.0 AC, -6.4%).
   - id=75 (11.5519 ac) -> p/o 52 (hooked across CMP R/W 143; combined 42.8043 vs
     44.8 AC, -4.5%).
   - id=76 (0.8689 ac) & id=78 (3.8706 ac) -> p/o 36 (CMP Y-fork triangle and east tract
     south of Harding Rd wrapping west of Emery Shute Jr.'s lot 51, linked by chained
     double-ended hooks across both legs of CMP 143 to lot 36; combined 93.5778 vs
     99.0 AC, -5.5%).
   - id=161 (0.5202 ac) -> p/o 38 ('.60 AC', 133'x175' triangle hooked across Stagecoach
     Rd via a Z-hook to lot 38; combined 9.2483 vs 9.8 AC, -5.6%).
4. Normalize multi-part lot 54 (id=30 main 11.48 AC + id=41 hooked .80 AC east of RR as
   p/o 54, is_partial=True; combined 13.3339 vs 11.48 AC, +16.1%).
5. Fix leader-line / wrapped map_acres values verified visually on Map_R-3.pdf:
   - Notably 80-1: 0.7 -> 3.0 (raw extractor grabbed neighbor lot 79's '.70 AC' label
     sitting inside 80-1's polygon instead of '3 AC').
   - Plus wrapped/leader-line labels: 37, 39, 45, 46, 79, 87, 88, 94, 95, 103, 104, 105,
     113, 116, 120, 121, 122, 129, 137, 138, 140.
6. Retain lot 5-1 (id=50, 12.2341 ac, labeled '5-1 / 11.3 AC' between lots 5 and 7) with
   an audit note — it is drafted on Map_R-3.pdf but absent from the 2026 tax roll.
7. Verify gray_polys (287): id=286 is the background viewport surround; all 286 other
   gray polygons have zero overlap with R3 Parcel_Poly and belong to adjacent sheets
   U-1, U-2, R-1, R-2, and R-4. Similarly other_bold '102-OS' lies inside gray R-4.
"""
from __future__ import annotations

import json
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

SHEET = "R3"

# Raw polygon IDs to exclude (not R3 parcels)
DROP_IDS = {
    117,  # Microscopic drafting sliver (~0.11 pt x 368 pt) between 45A-1 and 43/52
    147,  # Private access road / ROW strip NW of lots 126, 127, 128
    177,  # Curved subdivision road ROW inside gray R-4 area
    178,  # Viewport surround / Penobscot Bay water polygonization artifact (false '146')
}

# Reassignments / recoveries keyed by raw polygon ID
OVERRIDES = {
    # Multi-label splits (clear stray leader-line label)
    11: {
        "lot_canon": "35",
        "lot_raw": "35",
        "map_acres": 12.0,
        "is_partial": False,
        "note": (
            "Cleared false multi-label ['35', '32']: leader-line text '32' / '.10 AC' "
            "sits inside lot 35; lot 32 recovered separately as id=12."
        ),
    },
    137: {
        "lot_canon": "124",
        "lot_raw": "124",
        "map_acres": 8.25,
        "is_partial": False,
        "note": (
            "Cleared false multi-label ['112-1', '124']: leader-line text '112-1' / '.08 AC' "
            "(and '.30 AC' for lot 113) sit inside lot 124; lot 112-1 recovered separately as id=163."
        ),
    },
    157: {
        "lot_canon": "115",
        "lot_raw": "115",
        "map_acres": 2.0,
        "is_partial": False,
        "note": (
            "Cleared false multi-label ['123', '115']: leader-line text '123' / '.01 AC' "
            "sits inside lot 115; lot 123 recovered separately as id=170."
        ),
    },
    # Recovered unlabeled small leader-line lots
    12: {
        "lot_canon": "32",
        "lot_raw": "32",
        "map_acres": 0.1,
        "is_partial": False,
        "note": (
            "Recovered from unlabeled triangle (0.1100 ac vs 0.10 AC roll/map, +10.0%); "
            "gray leader line connects '32 / .10 AC' label inside lot 35 to this face."
        ),
    },
    163: {
        "lot_canon": "112-1",
        "lot_raw": "112-1",
        "map_acres": 0.08,
        "is_partial": False,
        "note": (
            "Recovered from unlabeled narrow strip between lots 112 and 113 (0.0627 ac vs "
            "0.08 AC roll/map, -21.6%); gray arrow leader line points from '112-1 / .08 AC'."
        ),
    },
    170: {
        "lot_canon": "123",
        "lot_raw": "123",
        "map_acres": 0.01,
        "is_partial": False,
        "note": (
            "Recovered from unlabeled stepped rectangle north of lot 122 (0.0325 ac vs "
            "0.01 AC roll/map, Sandy Point Water Co.); gray arrow leader line points from "
            "'123 / .01 AC'."
        ),
    },
    # Recovered unlabeled hooked parcel parts
    64: {
        "lot_canon": "53",
        "lot_raw": "p/o 53 (hooked)",
        "map_acres": None,
        "is_partial": True,
        "note": (
            "Recovered unlabeled 14.3046-ac tract east of CMP R/W 143; linked to lot 53 "
            "by a double-ended parcel hook and contains 'CURTIS LANE' (R3-53 situs: "
            "'9 Curtis Lane'). Combined lot 53 = 51.4541 ac vs 55.0 AC map/roll (-6.4%)."
        ),
    },
    75: {
        "lot_canon": "52",
        "lot_raw": "p/o 52 (hooked)",
        "map_acres": None,
        "is_partial": True,
        "note": (
            "Recovered unlabeled 11.5519-ac tract east of CMP R/W 143 (north of Harding Rd, "
            "south of 52-1); linked to lot 52 by a double-ended parcel hook. Combined "
            "lot 52 = 42.8043 ac vs 44.8 AC map/roll (-4.5%)."
        ),
    },
    76: {
        "lot_canon": "36",
        "lot_raw": "p/o 36 (hooked)",
        "map_acres": None,
        "is_partial": True,
        "note": (
            "Recovered unlabeled 0.8689-ac triangle inside the CMP R/W 143 Y-fork north of "
            "45A/45; linked west across CMP to lot 36 (and east to id=78) by chained "
            "double-ended parcel hooks. Combined lot 36 = 93.5778 ac vs 99.0 AC (-5.5%)."
        ),
    },
    78: {
        "lot_canon": "36",
        "lot_raw": "p/o 36 (hooked)",
        "map_acres": None,
        "is_partial": True,
        "note": (
            "Recovered unlabeled 3.8706-ac tract south of Harding Rd, north of 47-49, "
            "wrapping west of lot 51 (also Emery Shute Jr.); linked west across CMP R/W "
            "143 via id=76 to lot 36 by chained double-ended parcel hooks. Combined "
            "lot 36 = 93.5778 ac vs 99.0 AC (-5.5%)."
        ),
    },
    161: {
        "lot_canon": "38",
        "lot_raw": "p/o 38 (hooked)",
        "map_acres": 0.6,
        "is_partial": True,
        "note": (
            "Recovered unlabeled 0.5202-ac triangle ('.60 AC', 133'x175') SW of lot 78; "
            "linked across Stagecoach Rd to lot 38 by a Z parcel hook. Combined lot 38 = "
            "9.2483 ac vs 9.8 AC map/roll (-5.6%)."
        ),
    },
    # Multi-part lot 54 smaller hooked piece
    41: {
        "lot_canon": "54",
        "lot_raw": "p/o 54",
        "map_acres": 0.8,
        "is_partial": True,
        "note": (
            "Hooked east strip of lot 54 ('.80 AC', 0.7643 ac) across the RR/lot 30 tip. "
            "Combined lot 54 = 13.3339 ac vs 11.48 AC map/roll (+16.1%)."
        ),
    },
}

# Verified map_acres corrections for wrapped / leader-line / misassigned labels
MAP_ACRES_FIXES = {
    "37": 0.8,
    "39": 0.4,
    "45": 2.25,
    "46": 1.0,
    "79": 0.7,
    "80-1": 3.0,   # Raw grabbed neighbor lot 79's '.70 AC' label sitting inside 80-1
    "87": 0.6,
    "88": 0.5,
    "94": 0.8,
    "95": 1.0,
    "103": 0.64,
    "104": 0.2,
    "105": 0.39,
    "113": 0.3,
    "116": 0.2,
    "120": 3.51,
    "121": 0.2,
    "122": 0.2,
    "129": 1.0,
    "137": 0.3,
    "138": 0.5,
    "140": 0.6,
}

# Audit notes on remaining >25% area discrepancies, multi-part parents, and unrolled lot
NOTES_BY_LOT = {
    "5-1": (
        "Drafted and labeled '5-1 / 11.3 AC' (calc 12.2341 ac, +8.3%) between lots 5 and 7 "
        "on Map_R-3.pdf, but absent from the 2026 tax roll (no R3-5-1 or matching Bangor Rd "
        "11.3 AC account). Kept for assessor review."
    ),
    "23": (
        "Calc 6.2442 ac matches printed map label '6.00 AC' (+4.1%). Tax roll lists "
        "taxacres=23.0 (-72.9%), likely a data-entry typo duplicating lot number 23."
    ),
    "24": (
        "Area mismatch: calc 5.0416 ac vs map/roll 4.0 AC (+26.0%). Clean rectangular strip "
        "along Harding Rd south of gray R-1 boundary."
    ),
    "36": (
        "Three-part lot after recovering hooked CMP Y-fork/east tracts id=76 (0.8689 ac) "
        "and id=78 (3.8706 ac): combined 93.5778 ac vs 99.0 AC map/roll (-5.5%)."
    ),
    "38": (
        "Two-part lot after recovering Z-hooked triangle id=161 (0.5202 ac, '.60 AC'): "
        "combined 9.2483 ac vs 9.8 AC map/roll (-5.6%)."
    ),
    "41": (
        "Area mismatch: calc 3.6579 ac vs map/roll 2.5 AC (+46.3%). Visually clean parcel "
        "between 38, 40, 42, and Stagecoach Rd ('550' ft frontage)."
    ),
    "52": (
        "Two-part lot after recovering hooked tract id=75 (11.5519 ac) east of CMP R/W 143: "
        "combined 42.8043 ac vs 44.8 AC map/roll (-4.5%)."
    ),
    "53": (
        "Two-part lot after recovering hooked tract id=64 (14.3046 ac, contains Curtis Lane) "
        "east of CMP R/W 143: combined 51.4541 ac vs 55.0 AC map/roll (-6.4%)."
    ),
    "54": (
        "Two-part lot (main 12.5696 ac + hooked east strip p/o 54 0.7643 ac = 13.3339 ac "
        "vs 11.48 AC map/roll, +16.1%)."
    ),
    "71": (
        "Area mismatch: calc 4.0917 ac vs map/roll 3.0 AC (+36.4%). Visually complete "
        "parcel between US Rte 1 ('520'), Sandy Point Rd ('480'), 64, 69, and 70."
    ),
    "72": (
        "Area mismatch: calc 3.0969 ac vs map/roll 1.5 AC (+106.5%). Visually clean 1020-ft "
        "strip between Sandy Point Rd, lot 73, and lot 74."
    ),
    "77": (
        "Area mismatch: calc 1.4032 ac vs map 2.0 AC (-29.8%) / roll 2.02 AC (-30.5%). "
        "Town-owned parcel along Stowers Rd / Penobscot Bay."
    ),
    "104": (
        "Area mismatch: calc 0.1477 ac vs map/roll 0.2 AC (-26.2%). Clean 70'x125' lot "
        "between 103, 105, and Steamboat Wharf Rd."
    ),
    "120-3": (
        "Area mismatch: calc 1.0259 ac vs map 1.6 AC (-35.9%) / roll 1.59 AC (-35.5%). "
        "Map prints 385'x380'x465' (~1.62 ac), but polygon is drafted smaller (~334'x340')."
    ),
    "122": (
        "Area mismatch: calc 0.2857 ac vs map/roll 0.2 AC (+42.8%). Clean 75'x128.52' "
        "parcel adjacent to Driftwood Lane and lot 123."
    ),
    "123": (
        "Recovered 0.0325-ac stepped water-co parcel vs 0.01 AC map/roll (+225.0%, "
        "small-parcel drafting exaggeration — Sandy Point Water Co.)."
    ),
    "126-1": (
        "Calc 5.0057 ac matches printed map label '5.1 AC' (-1.8%); tax roll lists "
        "3.83 AC (+30.7%)."
    ),
    "136-1": (
        "Area mismatch: calc 3.8811 ac vs map/roll 3.0 AC (+29.4%). Clean parcel between "
        "136, 136A, 135, and Steamboat Wharf Rd."
    ),
    "136A": (
        "Area mismatch: calc 2.7250 ac vs map/roll 2.03 AC (+34.2%). Clean parcel between "
        "B&A RR 145, 136-1, 135, and Steamboat Wharf Rd."
    ),
    "140": (
        "Area mismatch: calc 0.8375 ac vs map/roll 0.6 AC (+39.6%). Clean parcel at "
        "101 Hersey Retreat Rd ('125' ft frontage)."
    ),
    "143": (
        "Calc 5.3556 ac matches printed map label '5.36 AC' (-0.1%) for CMP R/W on R3. "
        "Tax roll lists taxacres=15.8 (-66.1%), likely multi-sheet/corridor acreage."
    ),
    "145": (
        "Calc 15.5235 ac matches printed map label '15.00 AC' (+3.5%) for B&A RR corridor. "
        "Tax roll lists taxacres=3.0 (+417.4%), likely partial/historical roll acreage."
    ),
}


def _sort_key(p: dict):
    parts = []
    for seg in (p["lot_canon"] or "").split("-"):
        m_num = ""
        m_suf = ""
        for ch in seg:
            if ch.isdigit() and not m_suf:
                m_num += ch
            else:
                m_suf += ch
        if m_num:
            parts.append((0, int(m_num), m_suf))
        else:
            parts.append((1, 0, seg))
    return (parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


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

    parcels = []
    for p in raw["parcels"]:
        pid = p["id"]
        if pid in DROP_IDS:
            continue

        ov = OVERRIDES.get(pid)
        if ov:
            lot_canon = ov["lot_canon"]
            lot_raw = ov["lot_raw"]
            map_acres = ov["map_acres"]
            is_partial = ov["is_partial"]
            note = ov["note"]
        else:
            lot_canon = p["lot_canon"]
            lot_raw = p["lot_raw"]
            map_acres = p["map_acres"]
            is_partial = bool(p["is_partial"])
            note = None
            if lot_canon in MAP_ACRES_FIXES:
                map_acres = MAP_ACRES_FIXES[lot_canon]

        if not lot_canon:
            raise RuntimeError(f"Unlabeled polygon id={pid} was neither dropped nor assigned!")

        if note is None and lot_canon in NOTES_BY_LOT:
            note = NOTES_BY_LOT[lot_canon]

        poly_pdf = Polygon(p["rings"][0], p["rings"][1:])
        if not poly_pdf.is_valid:
            poly_pdf = poly_pdf.buffer(0)
            if not poly_pdf.is_valid or poly_pdf.geom_type != "Polygon":
                raise RuntimeError(f"Invalid geometry for raw id={pid} lot={lot_raw}")
        ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly_pdf.exterior.coords]
        holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly_pdf.interiors]
        ac_utm = abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224
        rp = poly_pdf.representative_point()
        rings = (
            [[[round(x, 2), round(y, 2)] for x, y in poly_pdf.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly_pdf.interiors]
        )

        parcels.append({
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": round(ac_utm, 4),
            "is_partial": is_partial,
            "in_roll_2026": lot_canon in exp_lots,
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": rings,
            "note": note,
        })

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Validate zero invalid geometries and zero internal overlaps (>1.0 pt^2)
    shapely_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = [(parcels[i]["lot_raw"], not g.is_valid) for i, g in enumerate(shapely_polys) if not g.is_valid]
    if invalid:
        raise RuntimeError(f"Invalid geometries in {SHEET} verified output: {invalid}")

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 1.0:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 2)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps in {SHEET} verified output: {overlaps}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_reasons = {
        "84A-ON": (
            "Improvement/mobile-home sub-account (acct 723, Larrabee, Cassie, $46,230, "
            "taxacres=null, situs '111 Stagecoach Rd.') on parent lot 84A (acct 712, "
            "Larrabee, William & Julie, '115 Stagecoach Rd.')."
        ),
        "120-5-ON": (
            "Improvement sub-account (acct 1683, BROOKS, ROBERT N, $63,240, taxacres=null, "
            "situs '245 Hersey Retreat Rd.') on parent lot 120-5 (acct 167, BROOKS, ROBERT N, "
            "'245 Hersey Retreat Rd.')."
        ),
        "139-ON": (
            "Utility/improvement sub-account (acct 1640, Sandy Point Water Co., $14,720, "
            "taxacres=null, situs 'Steamboat Wharf Rd.') on parent lot 139 (acct 1358, "
            "Town Of Stockton Springs, 'Steamboat Wharf Rd.')."
        ),
    }
    missing_roll_lots = [
        {"lot": lt, "reason": missing_reasons.get(lt, "Not present on Map R-3.")}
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
        "partial_polys": sum(1 for p in parcels if p["is_partial"]),
        "total_calc_acres_utm": total_area_ac,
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

    # Render QA overlay PNG
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    recovered_raw_labels = {"32", "112-1", "123"}
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_raw"] in recovered_raw_labels or (p["is_partial"] and "hooked" in (p["lot_raw"] or "")):
            col = (255, 160, 0)       # blue/cyan = newly recovered or hooked
        elif p["is_partial"]:
            col = (220, 180, 70)      # teal = p/o multi-part (p/o 54)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = exact 2026 roll match
        else:
            col = (90, 220, 255)      # yellow = extra drafted lot not in roll (5-1)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["is_partial"]:
            lbl = f"p/o {p['lot_canon']}"
        else:
            lbl = p["lot_canon"]
        cv2.putText(
            blended,
            lbl,
            (cx - 11, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 170),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        blended,
        f"R3 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"area={total_area_ac:.1f}ac roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"unlbl={counts['unlabeled']} multi=0 extra={counts['extra_not_in_roll']} "
        f"(blue=recovered/hooked, teal=p/o, yellow=5-1)",
        (24, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    # Report any remaining >25% combined-area discrepancies
    by_lot: dict[str, list[dict]] = {}
    for p in parcels:
        by_lot.setdefault(p["lot_canon"], []).append(p)
    disc = []
    for lc, ps in sorted(by_lot.items()):
        tot = sum(p["calc_acres_utm"] for p in ps)
        macs = [p["map_acres"] for p in ps if p["map_acres"] is not None]
        mac = sum(macs) if macs else None
        tac = exp["lots"][lc][0]["taxacres"] if lc in exp["lots"] else None
        flags = []
        if mac and abs(tot / mac - 1.0) > 0.25:
            flags.append(f"map={mac}({(tot/mac-1)*100:+.1f}%)")
        if tac and abs(tot / tac - 1.0) > 0.25:
            flags.append(f"tax={tac}({(tot/tac-1)*100:+.1f}%)")
        if flags:
            disc.append((lc, round(tot, 4), " ".join(flags)))

    # Sanity check union of non-overlapping parcels equals sum of areas
    union_area_pdf = unary_union(shapely_polys).area
    sum_area_pdf = sum(g.area for g in shapely_polys)
    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"unlabeled={counts['unlabeled']} multi={counts['multi_label']} "
        f"area={total_area_ac:.4f} ac roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"extra={counts['extra_not_in_roll']} missing={[m['lot'] for m in missing_roll_lots]} "
        f"overlap_diff_pt2={sum_area_pdf - union_area_pdf:.4f}"
    )
    print(f"Remaining >25% area discrepancies ({len(disc)}):")
    for lc, tot, fl in disc:
        print(f"  {lc:8s} calc={tot:7.4f} {fl}")


if __name__ == "__main__":
    main()
