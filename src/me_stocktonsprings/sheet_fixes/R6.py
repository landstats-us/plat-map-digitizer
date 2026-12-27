"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R-6 (R6).

Fixes applied on top of R6.raw_polys.json (61 raw faces -> 60 verified polygons):
1. Drop huge background/water/neighbor-sheet face (raw id=60, 417.4782 ac, false label '13'):
   - Escaped extract_sheet.py's >25 ac filter because gray neighbor-sheet labels from Map R-7
     ('13', '15', '16', '17', '18', '19', '5-1', '5-2', '151', '152', '153') fall inside it.
2. Resolve multi-label polygon raw id=2 (['5E', '5I', '5I'], 49.5458 ac) -> parent lot '5I':
   - Historical parcel '5E' (1.23 AC) is separated from '5I' by a dashed Parcel_Line_OP
     (Original Parcel) line and linked into '5I' by a solid black parcel hook; '5E' has no
     2026 tax-roll account. Lot '5I' is labeled twice ('25.9 AC' and '18.36 AC'); combined
     map acreage 25.9 + 18.36 + 1.23 = 45.49 AC (calc 49.5458 ac, +8.9%).
   - All 64 Harbor View Dr condo accounts (R6-5I-A1..P64) share parent lot '5I'. The PDF
     draws 16 building footprints (BLDG. A..BLDG. P, 4 units each) with dashed interior unit
     dividers on Parcel_Line_OP/Parcel_Line_PV — NOT individual parcel polygons on Parcel_Poly
     or Parcel_Poly_Gray — so keeping single parent polygon '5I' is exact.
3. Assign unlabeled hooked triangle raw id=15 (0.0749 ac) -> 'p/o 163 (hooked)':
   - Connected directly to lot 163 (.25 AC) across their shared line by a black parcel hook;
     50-ft frontage on Cape Jellison Rd. Combined 163 area: 0.2826 + 0.0749 = 0.3575 ac
     vs 0.25 AC map/roll (+43.0%).
4. Correct leader-line / outside-placed map_acres values:
   - '146': 0.09 -> 24.19 AC (outside labels '.09 AC' for 146X & '.06 AC' for 174 fell in 146)
   - '146X': None -> 0.09 AC (leader arrow points to 146X)
   - '164': None -> 0.05 AC ('.05 AC' placed just outside inside 140-1)
   - '174': None -> 0.06 AC (leader arrow points to 174)
   - '20B': None -> 0.06 AC ('.06 AC' placed on R-7 side with leader arrow pointing to 20B)
5. Preserve all other clean Parcel_Poly polygons verbatim and add audit notes on:
   - '5F-1' (3.5193 ac vs 1.52 AC map, +131.5%; not in 2026 roll)
   - '5H-1' (0.6590 ac vs 0.66 AC map, -0.2%; not separately in 2026 roll — note 5H map
     5.23 AC + 0.66 AC = 5.89 AC vs R6-5H roll 5.93 AC, Town of Stockton Springs)
   - '5F' (1.7130 ac vs 2.28 AC map / 2.3 AC roll, -24.9% / -25.5%)
   - '165' (0.1233 ac vs 0.08 AC map/roll, +54.1%)
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "R6"
DROP_RAW_IDS = {60}
CONDO_PARENT = "5I"
MAP_ACRE_FIXES = {
    "146": 24.19,
    "146X": 0.09,
    "164": 0.05,
    "174": 0.06,
    "20B": 0.06,
}


def _natural_key(p: dict):
    parts = []
    for seg in (p["lot_canon"] or "").split("-"):
        if seg.isdigit():
            parts.append((0, int(seg), "", 0))
        else:
            digits = "".join(ch for ch in seg if ch.isdigit())
            alpha = "".join(ch for ch in seg if not ch.isdigit())
            parts.append((0 if digits else 1, int(digits) if digits else 0, alpha, 0))
    return (parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


def _to_utm_poly(rings: list[list[list[float]]], tf: dict) -> Polygon:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in rings[0]]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in rings[1:]]
    return Polygon(ext, holes)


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
    exp_lots = exp["lots"]
    exp_keys = set(exp_lots.keys())

    # Group expected condo sub-accounts under parent lot 5I
    sub_by_parent: dict[str, list[str]] = {}
    for k, accts in exp_lots.items():
        if any(a.get("is_sub_acct") for a in accts):
            parent = accts[0]["parent_lot"]
            sub_by_parent.setdefault(parent, []).append(k)

    parcels = []
    for p in raw["parcels"]:
        rid = p["id"]
        if rid in DROP_RAW_IDS:
            continue

        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        map_acres = p["map_acres"]
        is_partial = bool(p["is_partial"])
        note = None

        if rid == 2:
            lot_canon = CONDO_PARENT
            lot_raw = "5I"
            map_acres = 45.49
            is_partial = False
            note = (
                "Resolved multi-label ['5E', '5I', '5I'] to parent lot '5I'. Historical '5E' "
                "(1.23 AC) is separated only by a dashed Parcel_Line_OP line and joined to '5I' "
                "by a solid black parcel hook (no '5E' account in 2026 roll). '5I' carries two "
                "map acreage labels (25.9 AC + 18.36 AC); combined map total 45.49 AC vs calc "
                f"{p['calc_acres_utm']:.4f} ac (+8.9%). Parent lot for 64 Harbor View Dr condo "
                "units (R6-5I-A1..P64); PDF draws 16 dashed building footprints (BLDG. A..P, "
                "4 units each) on Parcel_Line_OP/Parcel_Line_PV, not individual parcel polygons."
            )
        elif rid == 15:
            lot_canon = "163"
            lot_raw = "p/o 163 (hooked)"
            map_acres = None
            is_partial = True
            note = (
                "Assigned unlabeled 0.0749-ac triangular strip (50 ft Cape Jellison Rd frontage) "
                "to lot '163'; explicitly connected to main '163' by a solid black parcel hook "
                "across their shared line. Main '163' (0.2826 ac) + hooked strip (0.0749 ac) = "
                "0.3575 ac vs 0.25 AC map/roll (+43.0%)."
            )
        else:
            if lot_canon in MAP_ACRE_FIXES:
                old_ac = map_acres
                map_acres = MAP_ACRE_FIXES[lot_canon]
                if lot_canon == "146":
                    note = (
                        f"Fixed map_acres {old_ac} -> 24.19 AC (raw extractor picked up outside "
                        "leader-line labels '.09 AC' for 146X and '.06 AC' for 174). "
                        f"calc={p['calc_acres_utm']:.4f} ac vs 24.19 AC map/roll (-7.3%)."
                    )
                elif lot_canon == "146X":
                    note = "Fixed map_acres None -> 0.09 AC ('.09 AC' sits outside with leader arrow)."
                elif lot_canon == "164":
                    note = (
                        "Fixed map_acres None -> 0.05 AC ('.05 AC' sits outside inside 140-1). "
                        f"Area variance: calc={p['calc_acres_utm']:.4f} ac vs 0.05 AC map/roll (+31.4%)."
                    )
                elif lot_canon == "174":
                    note = "Fixed map_acres None -> 0.06 AC ('.06 AC' sits outside with leader arrow)."
                elif lot_canon == "20B":
                    note = (
                        "Fixed map_acres None -> 0.06 AC ('.06 AC' sits on adjacent Map R-7 side "
                        "inside lot R7-19 with a leader arrow pointing into 20B)."
                    )

            # Audit notes on remaining notable lots / >25% discrepancies
            if lot_canon == "163" and note is None:
                note = (
                    "Main polygon is 0.2826 ac vs 0.25 AC map/roll (+13.0%). Hooked north "
                    "triangle (0.0749 ac) brings combined area to 0.3575 ac (+43.0%)."
                )
            elif lot_canon == "165":
                note = (
                    f"Area discrepancy: calc={p['calc_acres_utm']:.4f} ac vs 0.08 AC map/roll "
                    "(+54.1%). Visually clean 35-ft-frontage polygon; small-lot variance."
                )
            elif lot_canon == "5F":
                note = (
                    f"Area discrepancy: calc={p['calc_acres_utm']:.4f} ac vs 2.28 AC map (-24.9%) "
                    "/ 2.3 AC roll (-25.5%). Visually complete shoreline polygon."
                )
            elif lot_canon == "5F-1":
                note = (
                    f"Not in 2026 tax roll; clean solid-line polygon labeled '5F-1 / 1.52 AC'. "
                    f"Area discrepancy: calc={p['calc_acres_utm']:.4f} ac vs 1.52 AC map (+131.5%)."
                )
            elif lot_canon == "5H-1":
                note = (
                    "Not separately in 2026 tax roll; clean solid-line polygon labeled "
                    "'5H-1 / 0.66 AC' (calc 0.6590 ac, -0.2%). Note 5H map 5.23 AC + 0.66 AC = "
                    "5.89 AC vs R6-5H 2026 roll 5.93 AC (Town of Stockton Springs)."
                )
            elif lot_canon == "5H":
                note = (
                    "Map prints 5.23 AC (calc 5.2304 ac, +0.0%); 2026 roll lists 5.93 AC "
                    "(likely includes adjacent 5H-1, 0.66 AC -> sum 5.89 AC)."
                )

        parcels.append({
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": is_partial,
            "in_roll_2026": bool(lot_canon and lot_canon in exp_keys),
            "rep_pt": list(p["rep_pt"]),
            "rings": p["rings"],
            "note": note,
        })

    parcels.sort(key=_natural_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Validate geometry integrity and zero internal overlaps in UTM meters
    utm_polys = []
    invalid = []
    for p in parcels:
        g = _to_utm_poly(p["rings"], tf)
        if not g.is_valid or g.is_empty or g.area <= 0:
            invalid.append((p["id"], p["lot_raw"], g.is_valid, g.is_empty, round(g.area, 2)))
        utm_polys.append(g)
    if invalid:
        raise RuntimeError(f"Invalid polygons in {SHEET}: {invalid}")

    overlaps = []
    for i in range(len(utm_polys)):
        for j in range(i + 1, len(utm_polys)):
            if utm_polys[i].intersects(utm_polys[j]):
                ia = utm_polys[i].intersection(utm_polys[j]).area
                if ia > 1.0:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 2)))
    if overlaps:
        raise RuntimeError(f"Internal overlaps (>1 m2) in {SHEET}: {overlaps}")

    lot_set = {p["lot_canon"] for p in parcels if p["lot_canon"]}
    exact_matched = lot_set & exp_keys
    covered_via_parent = set()
    for parent, subs in sub_by_parent.items():
        if parent in lot_set:
            covered_via_parent.update(subs)
    all_covered = exact_matched | covered_via_parent
    missing_keys = sorted(exp_keys - all_covered)
    missing_roll_lots = [
        {
            "lot": k,
            "reason": "Unmapped 2026 roll lot.",
        }
        for k in missing_keys
    ]
    sub_account_summary = {
        parent: {
            "count": len(subs),
            "parent_present": parent in lot_set,
            "reason": (
                f"{len(subs)} Harbor View Dr condo units (R6-5I-A1..P64) sharing parent lot '5I'; "
                "PDF draws 16 dashed building footprints (BLDG. A..P), not separate parcel polygons."
                if parent == "5I"
                else f"{len(subs)} sub-accounts sharing parent lot '{parent}'."
            ),
        }
        for parent, subs in sorted(sub_by_parent.items())
    }

    extra_not_in_roll = sorted(
        p["lot_canon"]
        for p in parcels
        if p["lot_canon"] and p["lot_canon"] not in exp_keys and p["lot_canon"] not in sub_by_parent
    )
    total_area_ac = round(sum(p["calc_acres_utm"] for p in parcels), 4)
    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "multi_label": 0,
        "in_roll_2026_exact_uniq": len(exact_matched),
        "in_roll_2026_parent_sub_accts": len(covered_via_parent),
        "in_roll_2026_covered_uniq": len(all_covered),
        "expected_roll_2026": len(exp_keys),
        "extra_not_in_roll_uniq": len(extra_not_in_roll),
        "total_calc_acres_utm": total_area_ac,
        "invalid_polys": len(invalid),
        "overlaps_gt_1m2": len(overlaps),
    }

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "sub_accounts_by_parent": sub_account_summary,
        "missing_roll_lots": missing_roll_lots,
        "extra_not_in_roll": extra_not_in_roll,
        "counts": counts,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # Render QA verification overlay PNG
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] == CONDO_PARENT:
            col = (220, 170, 60)      # teal/blue = condo parent (5I -> 64 units)
        elif p["is_partial"]:
            col = (255, 160, 0)       # bright blue = hooked partial (p/o 163)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = exact 2026 roll match
        else:
            col = (90, 220, 255)      # yellow = labeled, not separately in roll (5F-1, 5H-1)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = "163*" if p["is_partial"] else (p["lot_canon"] or "")
        if p["lot_canon"] == CONDO_PARENT:
            lbl = "5I (64u)"
        cv2.putText(
            blended, lbl, (cx - 12, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 170), 1, cv2.LINE_AA,
        )

    banner = (
        f"R6 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_exact_uniq']}+{counts['in_roll_2026_parent_sub_accts']}sub"
        f"/{counts['expected_roll_2026']} area={total_area_ac:.2f}ac "
        f"(green=exact, teal=5I condo parent, blue=p/o 163*, yellow=extra 5F-1/5H-1)"
    )
    cv2.rectangle(blended, (10, 8), (1180, 34), (255, 255, 255), -1)
    cv2.putText(blended, banner, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 120), 1, cv2.LINE_AA)
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} area={total_area_ac:.2f} ac "
        f"roll26={counts['in_roll_2026_exact_uniq']} exact + "
        f"{counts['in_roll_2026_parent_sub_accts']} sub = "
        f"{counts['in_roll_2026_covered_uniq']}/{counts['expected_roll_2026']} "
        f"extra={extra_not_in_roll} missing={missing_keys} "
        f"invalid={counts['invalid_polys']} overlaps={counts['overlaps_gt_1m2']}"
    )


if __name__ == "__main__":
    main()
