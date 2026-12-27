"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R-7 (R7).

Fixes applied on top of R7.raw_polys.json (56 raw faces -> 55 verified polygons):
1. Drop huge background/water/neighbor-sheet face (raw id=55, 384.5493 ac, false label '143'):
   - Escaped extract_sheet.py's >25 ac filter because gray neighbor-sheet labels from Map R-6
     ('143', '143-1', '144', '144A', '145', ..., '5G-1', '5G-2', '5H', '5H-1', '5I') fall inside it.
2. Split multi-label polygon raw id=0 (['159B', '159C'], 9.6443 ac) -> lot '159C':
   - Annotation '159B / 0.15 AC' sits inside lot 159C with a curved black leader arrow pointing
     to the adjacent 100'x65' rectangle (raw id=30). Stripping '159B' leaves clean lot '159C'
     (map_acres=12.0 AC; 2026 roll 9.9 AC, calc 9.6443 ac = -2.6% vs roll, -19.6% vs map).
3. Assign unlabeled polygon raw id=30 (0.1493 ac) -> lot '159B':
   - Exact 100'x65' rectangle targeted by the curved leader arrow from '159B / 0.15 AC'
     (calc 0.1493 ac vs 0.15 AC map/roll, -0.5%).
4. Fix misassigned map_acres on lot '19' (raw id=52, 3.6962 ac):
   - Raw extractor picked up '.06 AC' (which sits inside lot 19 with a leader arrow pointing
     across the map edge onto adjacent Map R-6 lot 20B). Restored map_acres=3.9 AC
     (roll 3.9 AC, calc 3.6962 ac = -5.2%).
5. Preserve all other clean Parcel_Poly polygons verbatim and add audit notes on:
   - '5' (18.9542 ac vs 22 AC map, -13.8%): parent lot for 12 Spinnaker Ln condo units
     (R7-5-A1..C12); PDF draws 3 dashed building footprints (A: 1-4, B: 5-8, C: 9-12) on
     Parcel_Line_OP/Parcel_Line_FW, NOT individual parcel polygons on Parcel_Poly or
     Parcel_Poly_Gray, so keeping parent lot '5' is exact.
   - '5-1' (17.5880 ac vs 18.09 AC map, -2.8%): clean solid-line polygon, not in 2026 roll.
   - '151' (0.2620 ac vs 0.3 AC map/roll): parent lot for sub-account R7-151-ON (Pomeroy,
     Kandice, 316 Cape Jellison Rd., $34,120).
   - '113-1' (0.4967 ac vs 0.54 AC map/roll): parcel hook links to lot 112 (same owner,
     Harrison, Daniel); kept separate because R7-113-1 has its own 2026 roll account.
   - >25% area discrepancies: '109' (+56.0%), '110' (+34.0%), '156-1' (-26.0%),
     '159A-2' (+70.7% vs map / +70.3% vs roll), '6A' (+26.3%), '8' (+28.5%).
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

SHEET = "R7"
DROP_RAW_IDS = {55}
CONDO_PARENT = "5"

AREA_NOTES = {
    "109": (
        "Area discrepancy: calc=3.1196 ac vs 2.00 AC map/roll (+56.0%). Visually complete "
        "cleanly bounded polygon (330 ft frontage on Robbins Ave)."
    ),
    "110": (
        "Area discrepancy: calc=2.0096 ac vs 1.50 AC map/roll (+34.0%). Visually complete "
        "cleanly bounded polygon."
    ),
    "156-1": (
        "Area discrepancy: calc=1.4796 ac vs 2.0 AC map/roll (-26.0%). Visually complete "
        "cleanly bounded polygon labeled '156-01'."
    ),
    "159A-2": (
        "Area discrepancy: calc=6.8281 ac vs 4.00 AC map (+70.7%) / 4.01 AC roll (+70.3%). "
        "Visually complete polygon bounded by Mill Pond shoreline (335 ft), 159A, 159A-1, "
        "108, 109, and 159 (350 ft)."
    ),
    "6A": (
        "Area discrepancy: calc=3.1586 ac vs 2.5 AC map/roll (+26.3%). Visually complete "
        "polygon (382 ft frontage x 689 ft back line)."
    ),
    "8": (
        "Area discrepancy: calc=3.0973 ac vs 2.41 AC map/roll (+28.5%). Visually complete "
        "polygon (250 ft frontage x 565.1 ft depth)."
    ),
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

        if rid == 0:
            lot_canon = "159C"
            lot_raw = "159C"
            map_acres = 12.0
            note = (
                "Cleared false multi-label ['159B', '159C']: label '159B / 0.15 AC' sits inside "
                "159C with a curved leader arrow pointing to adjacent 100'x65' lot 159B (raw id=30). "
                f"calc={p['calc_acres_utm']:.4f} ac vs 12.0 AC map (-19.6%) / 9.9 AC roll (-2.6%)."
            )
        elif rid == 30:
            lot_canon = "159B"
            lot_raw = "159B"
            map_acres = 0.15
            note = (
                "Assigned unlabeled 100'x65' rectangle targeted by curved leader arrow from "
                f"'159B / 0.15 AC' inside lot 159C. calc={p['calc_acres_utm']:.4f} ac vs "
                "0.15 AC map/roll (-0.5%)."
            )
        elif rid == 52:
            map_acres = 3.9
            note = (
                "Fixed map_acres 0.06 -> 3.9 AC (raw extractor picked up '.06 AC' inside lot 19 "
                "whose leader arrow points off-sheet to adjacent Map R-6 lot 20B). "
                f"calc={p['calc_acres_utm']:.4f} ac vs 3.9 AC map/roll (-5.2%)."
            )
        elif lot_canon == CONDO_PARENT:
            note = (
                "Parent lot for 12 Spinnaker Ln condo units (R7-5-A1..C12); no separate taxable "
                "parent account in 2026 roll. PDF draws 3 dashed building footprints "
                "(A: 1-4, B: 5-8, C: 9-12) on Parcel_Line_OP/Parcel_Line_FW, not individual "
                f"parcel polygons. calc={p['calc_acres_utm']:.4f} ac vs 22 AC map (-13.8%)."
            )
        elif lot_canon == "5-1":
            note = (
                "Not in 2026 tax roll; clean solid-line polygon labeled '5-1 / 18.09 AC' "
                f"(calc={p['calc_acres_utm']:.4f} ac, -2.8%)."
            )
        elif lot_canon == "151":
            note = (
                "Parent lot (0.2620 ac vs 0.3 AC map/roll) for sub-account R7-151-ON "
                "(Pomeroy, Kandice, 316 Cape Jellison Rd., $34,120)."
            )
        elif lot_canon == "113-1":
            note = (
                "Parcel hook crosses north line to lot 112 (both owned by Harrison, Daniel); "
                "kept separate because R7-113-1 has its own 2026 roll account (0.54 AC)."
            )
        elif lot_canon in AREA_NOTES:
            note = AREA_NOTES[lot_canon]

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
        {"lot": k, "reason": "Unmapped 2026 roll lot."}
        for k in missing_keys
    ]
    sub_account_summary = {
        parent: {
            "count": len(subs),
            "parent_present": parent in lot_set,
            "reason": (
                f"{len(subs)} Spinnaker Ln condo units (R7-5-A1..C12) sharing parent lot '5'; "
                "PDF draws 3 dashed building footprints (A, B, C), not separate parcel polygons."
                if parent == "5"
                else f"Sub-account(s) {subs} sharing parent lot '{parent}'."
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
        if p["lot_canon"] in ("159B", "159C"):
            col = (255, 160, 0)       # bright blue = fixed 159B / 159C split
        elif p["lot_canon"] == CONDO_PARENT:
            col = (220, 170, 60)      # teal/blue = condo parent (5 -> 12 units)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = exact 2026 roll match
        else:
            col = (90, 220, 255)      # yellow = labeled extra (5-1)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] or ""
        if p["lot_canon"] == CONDO_PARENT:
            lbl = "5 (12u)"
        elif p["lot_canon"] == "151":
            lbl = "151 (+ON)"
        cv2.putText(
            blended, lbl, (cx - 12, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 170), 1, cv2.LINE_AA,
        )

    banner = (
        f"R7 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_exact_uniq']}+{counts['in_roll_2026_parent_sub_accts']}sub"
        f"/{counts['expected_roll_2026']} area={total_area_ac:.2f}ac "
        f"(green=exact, blue=fixed 159B/159C, teal=5 condo parent, yellow=extra 5-1)"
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
