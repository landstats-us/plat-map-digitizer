"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U7.

Fixes applied on top of U7.raw_polys.json:
1. Drop multi-label background surround frame (raw poly 40, 111.2956 ac, 37 labels):
   - Covers the viewport exterior minus U7 parcel blocks; all 37 labels belong to
     adjacent sheets (U-5, U-6, U-8, U-9, R-4).
   - Dropping it also removes the duplicate lot_canon='5' (real lot 5 is raw poly 17,
     0.1852 ac vs 0.20 AC map/roll, -7.4%).
2. Preserve unlabeled 0.0166-ac (~723 sq ft) trapezoid (raw poly 37,
   rep ~(1206.65, 1296.80)) with an audit note:
   - Drawn on Parcel_Poly (3 segments closing against lot 17's northern 525.37' line)
     and straddles the southern dashed line of West Eagle Way (Parcel_Line_PV).
   - No lot label, acreage label, leader arrow, or hook appears on Map U-7, and all
     39/39 2026 roll lots already match their labeled polygons cleanly.
   - Left unlabeled rather than guessing between lot 17 (0.6113 ac vs 0.63 AC, -3.0%;
     0.6279 ac with stub, -0.3%), lot 14 (7.4513 ac vs 7.52 AC map, -0.9% / 7.54 ac
     roll, -1.2%), or a private-road turnaround/parking stub.
3. Preserve all other 39 clean polygons verbatim from U7.raw_polys.json, verify
   validity and zero internal overlaps, and add concise audit notes on >25% area
   discrepancies (lots 4, 9, 12, 13, 25).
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

SHEET = "U7"
FRAME_POLY_ID = 40
UNL_STUB_POLY_ID = 37


def _sort_key(p: dict):
    if not p["lot_canon"]:
        return ([(2, 0, "UNL")], 0, p["rep_pt"][1], p["rep_pt"][0])
    parts = []
    for seg in p["lot_canon"].split("-"):
        i = 0
        while i < len(seg) and seg[i].isdigit():
            i += 1
        if i > 0:
            parts.append((0, int(seg[:i]), seg[i:]))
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

    notes_by_lot = {
        "4": (
            "Area mismatch: calc 0.6665 ac vs 0.50 AC map/roll (+33.3%). Visually clean "
            "polygon bounded by Seaport Ave (125'), lot 3, and lot 6 (440' line along east side)."
        ),
        "9": (
            "Tax roll area mismatch: calc 0.1735 ac vs 0.20 AC map (-13.3%), but 2026 roll "
            "lists 0.50 ac (-65.3%). Visually clean ~61.3'x122.4' lot (~7,500 sq ft), matching "
            "neighboring 60'x120' lot 10 (0.1750 ac / 0.20 AC) — roll 0.5 is likely a typo for 0.2."
        ),
        "12": (
            "Area mismatch: calc 1.0193 ac vs 0.80 AC map/roll (+27.4%). Visually clean "
            "polygon; dashed line across north side is not on Parcel_Poly (easement/original line)."
        ),
        "13": (
            "Area mismatch: calc 1.0687 ac vs 0.773 AC map (+38.3%) / 0.77 ac roll (+38.8%). "
            "Visually clean polygon (~242'x175'-194' = ~1.07 ac); assessed acreage understated."
        ),
        "25": (
            "Area mismatch: calc 1.4252 ac vs 0.90 AC map/roll (+58.4%). Visually clean "
            "rectangle (183.2'x330.6'x186.4'x335.7' = ~1.43 ac); assessed acreage understated."
        ),
    }
    unl_note = (
        "Unlabeled Parcel_Poly trapezoid (0.0166 ac / ~723 sq ft, ~21.8'x44.3'x10.9') "
        "north of lot 17 straddling the south line of West Eagle Way (Parcel_Line_PV). "
        "No lot label, acreage label, leader arrow, or hook on Map U-7; all 39/39 roll lots "
        "already matched. Kept unlabeled rather than guessing between lot 17 (0.6113 ac vs "
        "0.63 AC map/roll, -3.0%; +stub = 0.6279 ac, -0.3%), lot 14 (7.4513 ac vs 7.52 AC "
        "map, -0.9% / 7.54 ac roll, -1.2%), or a private-road parking/turnaround stub."
    )

    parcels = []
    dropped = 0
    for p in raw["parcels"]:
        if p["id"] == FRAME_POLY_ID:
            if not p.get("multi_labels") or p["calc_acres_utm"] < 50.0:
                raise RuntimeError(f"Unexpected frame poly at id={FRAME_POLY_ID}: {p['lot_raw']}, {p['calc_acres_utm']}")
            dropped += 1
            continue

        lot_canon = p["lot_canon"]
        note = None
        if p["id"] == UNL_STUB_POLY_ID:
            if lot_canon is not None or abs(p["calc_acres_utm"] - 0.0166) > 0.005:
                raise RuntimeError(f"Unexpected unlabeled poly at id={UNL_STUB_POLY_ID}: {lot_canon}, {p['calc_acres_utm']}")
            note = unl_note
        elif lot_canon in notes_by_lot:
            note = notes_by_lot[lot_canon]

        parcels.append({
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": bool(lot_canon and lot_canon in exp_lots),
            "rep_pt": list(p["rep_pt"]),
            "note": note,
            "rings": p["rings"],
        })

    if dropped != 1:
        raise RuntimeError(f"Expected to drop 1 frame polygon, dropped {dropped}")

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Geometry validity and overlap checks
    shapely_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = [(parcels[i]["lot_raw"], shapely_polys[i].is_valid) for i in range(len(shapely_polys)) if not shapely_polys[i].is_valid]
    if invalid:
        raise RuntimeError(f"Invalid polygons in {SHEET}: {invalid}")

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 0.1:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 3)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps in {SHEET}: {overlaps}")

    # Check duplicate lot_canon
    seen_lots: dict[str, int] = {}
    for p in parcels:
        if p["lot_canon"]:
            seen_lots[p["lot_canon"]] = seen_lots.get(p["lot_canon"], 0) + 1
    dups = {k: v for k, v in seen_lots.items() if v > 1}
    if dups:
        raise RuntimeError(f"Duplicate lot_canon in {SHEET}: {dups}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_roll_lots = [{"lot": lt, "reason": "Not present on Map U-7."} for lt in missing_lots]
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"])
    total_acres = round(sum(p["calc_acres_utm"] for p in parcels), 4)

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2026_uniq": len(matched_lots),
        "expected_roll_2026": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
        "total_calc_acres_utm": total_acres,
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
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    flagged = {"4", "9", "12", "13", "25"}
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if not p["lot_canon"]:
            col = (60, 60, 240)       # red = unlabeled stub
        elif p["lot_canon"] in flagged:
            col = (0, 200, 255)       # amber/yellow = >25% area flag
        elif p["in_roll_2026"]:
            col = (90, 210, 90)       # green = verified 2026 roll match
        else:
            col = (255, 160, 0)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["lot_canon"]:
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 170), 1, cv2.LINE_AA)
        else:
            cv2.putText(blended, "UNL*", (cx - 14, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 220), 1, cv2.LINE_AA)

    cv2.rectangle(blended, (12, 6), (1180, 32), (255, 255, 255), -1)
    cv2.putText(
        blended,
        f"{SHEET} verified: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"unlbl={counts['unlabeled']} multi={counts['multi_label']} area={total_acres:.2f}ac "
        f"(red=UNL* West Eagle Way stub, amber=>25% area diff)",
        (18, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 120),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"unlabeled={counts['unlabeled']} extra={counts['extra_not_in_roll']} "
        f"multi={counts['multi_label']} area={total_acres:.4f}ac missing={missing_lots}"
    )


if __name__ == "__main__":
    main()
