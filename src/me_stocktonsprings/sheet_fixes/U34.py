"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U-34 (U34).

Fixes applied on top of U34.raw_polys.json:
1. Drop viewport-spanning background/adjacent-sheet surround face (raw id=72, 82.2586 ac,
   6 holes, touching all 4 viewport edges). Because it was <80% of the viewport area and
   enclosed 29 neighbor-sheet labels (U5, U6, R4), extract_sheet.py retained it with a
   false multi-label list (first hit '2', duplicating genuine lot 2 at raw id=33).
2. Preserve all 72 clean U34 parcels verbatim (72/72 expected 2026 tax roll lots, 0
   unlabeled, 0 multi-label, 0 extras, 0 overlaps, 0 invalid geometries).
   - Note: other_bold entry '41 & 41B' at (1977.4, 1203.4) lies in the gray adjacent
     sheet area for Map U-5 (outside U34's Parcel_Poly layer).
   - Note: '15' at the north edge (near R-4) and '15' at the east corner of lot 71 are
     an adjacent-sheet R-4 dimension/lot note and a 15-ft frontage dimension respectively;
     '1' at (2291.1, 895.7) is part of 'U.S. ROUTE 1'.
3. Annotate all >25% area discrepancies (calc_acres_utm vs map_acres/taxacres) with
   measured geometry dimensions confirming each polygon matches its drawn bearings/feet:
   - Lot 60: 1.1047 ac vs 0.85 AC (+30.0%) — drawn ~266' x 179' x 195' x 211' (incl. 15' R/W).
   - Lot 39: 0.3352 ac vs 0.20 AC (+67.6%) — drawn ~80'/102' x 148'/187' (printed 101' x 185').
   - Lot 32: 0.0949 ac vs 0.07 AC (+35.6%) — drawn notched lot, 66.3' west side (printed 68').
   - Lot 24: 0.1260 ac vs 0.10 AC (+26.0%) — drawn ~82' x 67' (printed 80' x 70' = 0.1286 ac).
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

SHEET = "U34"
AREA_FLAG_THRESHOLD = 0.25


def _touches_all_vp_edges(poly: Polygon, vp_ydown: list[float], tol: float = 2.0) -> bool:
    minx, miny, maxx, maxy = poly.bounds
    vx0, vy0, vx1, vy1 = vp_ydown
    return (
        abs(minx - vx0) < tol
        and abs(miny - vy0) < tol
        and abs(maxx - vx1) < tol
        and abs(maxy - vy1) < tol
    )


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _sort_key(p: dict):
    parts = []
    for seg in (p["lot_canon"] or "").split("-"):
        if seg.isdigit():
            parts.append((0, int(seg), ""))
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

    dropped_frames = []
    parcels = []

    area_notes = {
        "60": (
            "Area mismatch: calc 1.1047 ac vs map/roll 0.85 AC (+30.0%). Clean parcel; "
            "drawn dimensions (~266' N, 179'/190' W, 195' E, 211' S incl. dashed 15' R/W) "
            "yield ~48,121 sf (1.10 ac). Historical/assessed acreage underestimate."
        ),
        "39": (
            "Area mismatch: calc 0.3352 ac vs map/roll 0.20 AC (+67.6%). Clean parcel; "
            "drawn trapezoid (~101.6' N, 186.7' E, 79.6' S, 147.9' W; printed 101' x 185') "
            "yields ~14,601 sf (0.34 ac). Historical/assessed acreage underestimate."
        ),
        "32": (
            "Area mismatch: calc 0.0949 ac vs map/roll 0.07 AC (+35.6%). Clean notched lot "
            "(66.3' W edge vs printed 68') bounding lots 33 and 34; polygon area ~4,134 sf "
            "(0.095 ac). Historical/assessed acreage underestimate."
        ),
        "24": (
            "Area mismatch: calc 0.1260 ac vs map/roll 0.10 AC (+26.0%). Clean rectangle "
            "printed 80' x 70' (= 5,600 sf / 0.1286 ac); polygon measures ~82' x 67' "
            "(5,489 sf). Roll/map 0.10 AC is rounded down."
        ),
    }

    for p in raw["parcels"]:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        if _touches_all_vp_edges(poly, vp_ydown) and p["calc_acres_utm"] > 50.0:
            dropped_frames.append((p["id"], p["calc_acres_utm"], len(p.get("multi_labels") or [])))
            continue
        if p.get("multi_labels"):
            raise RuntimeError(f"Unexpected multi-label parcel remaining in {SHEET}: {p['id']} {p['multi_labels']}")
        if not p["lot_canon"]:
            raise RuntimeError(f"Unexpected unlabeled parcel remaining in {SHEET}: {p['id']}")

        calc_ac = round(_poly_utm_acres(poly, tf), 4)
        lc = p["lot_canon"]
        parcels.append({
            "id": 0,
            "lot_canon": lc,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": calc_ac,
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": lc in exp_lots,
            "rep_pt": list(p["rep_pt"]),
            "rings": p["rings"],
            "note": area_notes.get(lc),
        })

    if len(dropped_frames) != 1:
        raise RuntimeError(f"Expected exactly 1 background frame polygon in {SHEET}, dropped={dropped_frames}")

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Validate geometry integrity, uniqueness, and zero overlaps
    seen_lots = set()
    dups = []
    for p in parcels:
        if p["lot_canon"] in seen_lots:
            dups.append(p["lot_canon"])
        seen_lots.add(p["lot_canon"])
    if dups:
        raise RuntimeError(f"Duplicate lot_canon values in {SHEET}: {dups}")

    shapely_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = [parcels[i]["lot_raw"] for i, g in enumerate(shapely_polys) if g.is_empty or not g.is_valid]
    if invalid:
        raise RuntimeError(f"Invalid/empty polygons in {SHEET}: {invalid}")

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 0.5:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 2)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps in {SHEET}: {overlaps}")

    # Verify all >25% discrepancies are noted
    flagged = []
    for p in parcels:
        ma = p["map_acres"]
        if ma and ma > 0 and abs(p["calc_acres_utm"] / ma - 1.0) > AREA_FLAG_THRESHOLD:
            flagged.append((p["lot_canon"], p["calc_acres_utm"], ma))
            if not p["note"]:
                raise RuntimeError(f"Unannotated >25% discrepancy on {SHEET} lot {p['lot_canon']}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_roll_lots = [{"lot": lt, "reason": "Not present on Map U-34."} for lt in missing_lots]
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"])
    total_area_ac = round(sum(p["calc_acres_utm"] for p in parcels), 4)

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "multi_label": 0,
        "in_roll_2026_uniq": len(matched_lots),
        "expected_roll_2026": len(exp_lots),
        "extra_not_in_roll": extra_not_in_roll,
        "dropped_frame_polys": len(dropped_frames),
        "area_discrepancies_gt25": len(flagged),
        "total_acres_utm": total_area_ac,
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

    # Render QA verification overlay PNG
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    flagged_set = {lot for lot, _, _ in flagged}
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in flagged_set:
            col = (120, 225, 255)    # light amber = >25% area note (verified geometry)
            border = (0, 120, 210)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)    # green = verified 2026 roll match
            border = (140, 55, 0)
        else:
            col = (90, 220, 255)
            border = (0, 100, 180)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, border, 1)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = f"{p['lot_canon']}*" if p["lot_canon"] in flagged_set else p["lot_canon"]
        cv2.putText(
            blended,
            lbl,
            (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 0, 175),
            1,
            cv2.LINE_AA,
        )

    banner = (
        f"U34 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi=0 extra=0 area={total_area_ac:.2f}ac "
        f"(dropped frame id={dropped_frames[0][0]}; amber/*=>25% area note)"
    )
    cv2.rectangle(blended, (14, 6), (1240, 34), (255, 255, 255), -1)
    cv2.putText(blended, banner, (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 120), 2, cv2.LINE_AA)
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi={counts['multi_label']} extra={counts['extra_not_in_roll']} "
        f"area={total_area_ac:.2f}ac dropped_frames={dropped_frames} "
        f"flagged_gt25={flagged} missing={missing_lots}"
    )


if __name__ == "__main__":
    main()
