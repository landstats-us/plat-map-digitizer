"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U6.

Fixes applied on top of U6.raw_polys.json:
1. Drop multi-label background surround frame (raw poly 64, 89.4777 ac, 35 labels):
   - Covers the viewport exterior minus U6 parcel blocks; 34 labels belong to
     adjacent sheets (R-4, U-34, U-5, U-7, U-8) and 1 label ('44') is a displaced
     leader label for U6 lot 44.
   - Dropping it also removes the duplicate lot_canon='6' (real lot 6 is raw poly 45,
     0.3967 ac vs 0.38 AC map/roll, +4.4%).
2. Recover lot 44 (raw poly 10, unlabeled 0.0093-ac / ~407 sq ft strip, ~8'x43',
   rep ~(2155.02, 148.44)):
   - Both the bold '44' label and '.01 AC' italic label sit outside the tiny strip
     with black leader arrows pointing directly into raw poly 10.
   - Matches missing 2026 roll lot U6-044 (Parkhurst-Skala, & Jennifer, 0.01 ac, $20).
3. Fix lot 43's map_acres (raw poly 8, 0.0715 ac):
   - Raw extractor captured '.01 AC' (the displaced leader label for lot 44) instead
     of '.083 AC' (printed inside lot 43). Roll U6-043 is 0.08 ac (Parkhurst-Skala,
     & Jennifer, $342,720); calc 0.0715 ac vs 0.083 AC map (-13.9%) / 0.08 roll (-10.6%).
4. Preserve all other 62 clean polygons verbatim from U6.raw_polys.json, verify
   validity and zero internal overlaps, and annotate the remaining >25% area
   discrepancy (lot 23: calc 0.1447 ac vs 0.20 AC map/roll, -27.7%).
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

SHEET = "U6"
FRAME_POLY_ID = 64
LOT44_POLY_ID = 10
LOT43_POLY_ID = 8


def _sort_key(p: dict):
    parts = []
    for seg in (p["lot_canon"] or "ZZZ").split("-"):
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
        "23": (
            "Area mismatch: calc 0.1447 ac vs 0.20 AC map/roll (-27.7%). Visually clean "
            "polygon bounded by lot 24 on 3 sides and road on NW; printed edges 75'x100' "
            "(measured ~71.5'x96.0'x72.4'x80.7' = ~6,303 sq ft); small-lot rounding/survey variance."
        ),
        "43": (
            "Fixed map_acres from 0.01 to 0.083: raw extractor picked up displaced '.01 AC' "
            "leader label belonging to adjacent lot 44 instead of '.083 AC' printed inside "
            "lot 43 (roll U6-043 taxacres=0.08; calc 0.0715 ac, -13.9% vs map, -10.6% vs roll)."
        ),
        "44": (
            "Recovered from unlabeled raw poly 10 (~8'x43' strip, 0.0093 ac / ~407 sq ft): "
            "both '44' and '.01 AC' sit outside the strip with black leader arrows pointing "
            "directly into it. Matches 2026 roll U6-044 (Parkhurst-Skala, & Jennifer, 0.01 ac, $20)."
        ),
    }

    parcels = []
    dropped = 0
    for p in raw["parcels"]:
        if p["id"] == FRAME_POLY_ID:
            if not p.get("multi_labels") or p["calc_acres_utm"] < 50.0:
                raise RuntimeError(f"Unexpected frame poly at id={FRAME_POLY_ID}: {p['lot_raw']}, {p['calc_acres_utm']}")
            dropped += 1
            continue

        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        map_acres = p["map_acres"]
        is_partial = bool(p["is_partial"])
        note = None

        if p["id"] == LOT44_POLY_ID:
            if lot_canon is not None or abs(p["calc_acres_utm"] - 0.0093) > 0.002:
                raise RuntimeError(f"Unexpected poly at id={LOT44_POLY_ID}: {lot_canon}, {p['calc_acres_utm']}")
            lot_canon = "44"
            lot_raw = "44"
            map_acres = 0.01
            is_partial = False
            note = notes_by_lot["44"]
        elif p["id"] == LOT43_POLY_ID:
            if lot_canon != "43":
                raise RuntimeError(f"Unexpected poly at id={LOT43_POLY_ID}: {lot_canon}")
            map_acres = 0.083
            note = notes_by_lot["43"]
        elif lot_canon in notes_by_lot:
            note = notes_by_lot[lot_canon]

        parcels.append({
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": is_partial,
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
    missing_roll_lots = [{"lot": lt, "reason": "Not present on Map U-6."} for lt in missing_lots]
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
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] == "44":
            col = (255, 130, 0)       # blue = recovered lot 44
        elif p["lot_canon"] == "43":
            col = (220, 190, 50)      # teal = fixed map_acres on lot 43
        elif p["lot_canon"] == "23":
            col = (0, 200, 255)       # amber/yellow = >25% area flag
        elif p["in_roll_2026"]:
            col = (90, 210, 90)       # green = verified 2026 roll match
        else:
            col = (120, 120, 240)     # red = unlabeled / extra
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] or "UNL"
        if lbl in ("43", "44", "45"):
            # Offset dense NE corner labels slightly so they stay legible
            dx, dy = {"43": (-18, 12), "44": (-6, -24), "45": (8, -6)}[lbl]
            cv2.putText(blended, lbl, (cx + dx, cy + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 180), 1, cv2.LINE_AA)
        else:
            cv2.putText(blended, lbl, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 170), 1, cv2.LINE_AA)

    cv2.rectangle(blended, (12, 6), (1180, 32), (255, 255, 255), -1)
    cv2.putText(
        blended,
        f"{SHEET} verified: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"unlbl={counts['unlabeled']} multi={counts['multi_label']} area={total_acres:.2f}ac "
        f"(blue=lot 44 recov, teal=lot 43 ac fix, amber=lot 23 >25% diff)",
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
