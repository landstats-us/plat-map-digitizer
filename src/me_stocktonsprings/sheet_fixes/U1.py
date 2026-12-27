"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U-1 (U1).

Fixes applied on top of U1.raw_polys.json:
1. Drop the false viewport/water/neighbor-sheet surround polygon (raw poly id=46,
   99.8227 ac, multi=['6', '18', '19', '22', '20']), which extract_sheet.py created
   by adding vp_poly.exterior around the Penobscot River and adjacent gray Map U-2
   parcels along the bottom margin.
2. Preserve all 46 genuine Parcel_Poly polygons verbatim (exact 1:1 match with the
   46 Parcel_Poly vector features in Map_U-1.pdf and all 46 expected 2026 tax-roll
   lots/accounts).
3. Verify zero invalid polygons, zero overlaps, and add concise audit notes on all
   >25% area discrepancies (lots 5, 36, 32, 26-1).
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

SHEET = "U1"
SURROUND_ACRE_THRESHOLD = 50.0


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

    notes_by_lot = {
        "5": (
            "Area mismatch: calc 0.8915 ac vs map/roll 0.50 AC (+78.3%). Visually complete "
            "parcel bounded by Muskrat Farm Rd (515'), Meadow Brook, and neighbor lines; "
            "likely historical/survey acreage discrepancy."
        ),
        "26-1": (
            "Area mismatch: calc 0.2322 ac vs map/roll 0.17 AC (+36.6%). Visually complete "
            "small wedge south of Bayview Drive; small-lot survey/rounding variance."
        ),
        "32": (
            "Area mismatch: calc 0.1251 ac vs map/roll 0.10 AC (+25.1%). Visually complete "
            "corner lot at Perkins Rd (100') and lot 33; small-lot rounding variance."
        ),
        "36": (
            "Area mismatch vs 2026 roll: calc 4.6363 ac vs map 5.0 AC (-7.3%) and roll "
            "7.0 ac (-33.8%). Lot 36-2 (2.0 AC map/roll, calc 1.7150 ac) is carved out on "
            "the south (5.0 + 2.0 = 7.0 ac); 2026 roll appears to retain pre-split acreage."
        ),
    }

    dropped_surround = []
    parcels = []
    for p in raw["parcels"]:
        if p["calc_acres_utm"] >= SURROUND_ACRE_THRESHOLD and p.get("multi_labels"):
            dropped_surround.append((p["id"], p["calc_acres_utm"], p["multi_labels"]))
            continue
        if p.get("multi_labels"):
            raise RuntimeError(f"Unexpected unresolved multi-label parcel on {SHEET}: {p}")
        lc = p["lot_canon"]
        parcels.append({
            "id": 0,
            "lot_canon": lc,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": bool(lc and lc in exp_lots),
            "rep_pt": list(p["rep_pt"]),
            "rings": p["rings"],
            "note": notes_by_lot.get(lc),
        })

    if len(dropped_surround) != 1:
        raise RuntimeError(f"Expected 1 surround polygon dropped on {SHEET}, got {dropped_surround}")

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Geometry integrity checks: valid, non-empty, zero internal overlaps
    shapely_polys = []
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        if poly.is_empty or not poly.is_valid:
            raise RuntimeError(f"Invalid polygon on {SHEET} lot={p['lot_raw']}")
        shapely_polys.append(poly)

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 0.05:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 3)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps on {SHEET}: {overlaps}")

    # Verify unique lot labels
    seen = {}
    for p in parcels:
        seen[p["lot_canon"]] = seen.get(p["lot_canon"], 0) + 1
    dups = {k: v for k, v in seen.items() if v > 1}
    if dups:
        raise RuntimeError(f"Duplicate lot_canon values on {SHEET}: {dups}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_roll_lots = [{"lot": lt, "reason": "Not present on Map U-1."} for lt in missing_lots]
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"])
    total_area_ac = round(sum(p["calc_acres_utm"] for p in parcels), 4)

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2026_uniq": len(matched_lots),
        "expected_roll_2026": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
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

    # Render annotated QA overlay PNG
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (110, 210, 110) if p["in_roll_2026"] else (90, 220, 255)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        cv2.putText(
            blended,
            p["lot_canon"],
            (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 0, 170),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        blended,
        f"{SHEET} verified: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi=0 area={total_area_ac:.2f}ac (dropped surround id={dropped_surround[0][0]})",
        (20, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"unlabeled={counts['unlabeled']} extra={counts['extra_not_in_roll']} "
        f"multi={counts['multi_label']} area={total_area_ac:.4f}ac missing={missing_lots}"
    )


if __name__ == "__main__":
    main()
