"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U-9 (U9).

Verification summary on top of U9.raw_polys.json:
1. All 27 Parcel_Poly polygons are clean, valid, non-overlapping, single-labeled, and match
   the embedded PDF lot label, single embedded acreage label, and 2026 tax roll 27/27.
   Specifically checked 2, 2A, 2B, 5/5-1/5-2/5-3, 13/14/15/16, 17, 18, 19, 20, 21, 22
   against zoomed PDF renders — zero swapped labels or missing lots.
2. Gray polygons (18 recorded) are all adjacent R-4 / U-7 / R-7 neighbor lots or outer
   framing polygons; none belong to U9.
3. Audit notes added for >25% or notable parcels:
   - Lot 19 (calc=0.1315 ac vs 0.1 AC map/roll, +31.5%): small waterfront/roadside corner
     lot (~66' x 89' x 75' x 76', curving along Cape Jellison Rd); map/roll rounds 0.10 AC
     to one decimal place. Visually complete.
   - Lot 15 (calc=0.2497 ac vs 0.2 AC map/roll, +24.8%): visually complete flag-shaped
     parcel including its ~10' x 127' access strip running north of lot 14 to Cape
     Jellison Rd (frontage ~11.6' total along the road arc, labeled '10'); small-parcel
     rounding variance.
   - Lot 16 (calc=2.0793 ac vs 2.0 AC map/roll, +4.0%): visually clean parcel bordering
     lot 15's 10' access strip on the south.
   - Lot 17 (calc=17.5199 ac vs 16.5 AC map / 16.51 AC roll, +6.2%): B. & A. Railroad
     (Central Maine & Quebec Railway U.S. Inc.). Blue dash-dot line (Parcel_Line_FW)
     crossing the western third is a stream/water feature, not a parcel split.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import Point, Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C

SHEET = "U9"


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
        "15": (
            "Near-threshold variance: calc=0.2497 ac vs 0.20 AC map/roll (+24.8%). "
            "Visually complete flag-shaped Parcel_Poly including the ~10' x 127' access "
            "strip north of lot 14 to Cape Jellison Rd (labeled '10' at road, 202 Cape "
            "Jellison Rd., same owner as lot 14/18); small-parcel rounding variance."
        ),
        "16": (
            "Visually clean parcel (2.0793 ac vs 2.00 AC map/roll, +4.0%). South line "
            "borders lot 15's ~10' access strip cleanly (Town of Stockton Springs)."
        ),
        "17": (
            "B. & A. Railroad / Central Maine & Quebec Railway U.S. Inc. (17.5199 ac vs "
            "16.50 AC map / 16.51 AC roll, +6.2%). Blue dash-dot line (Parcel_Line_FW) "
            "crossing the western third is a stream/water feature, not a parcel boundary."
        ),
        "19": (
            "Area mismatch: calc=0.1315 ac vs 0.10 AC map/roll (+31.5%). Visually complete "
            "roadside parcel on east side of Cape Jellison Rd (approx. 66' x 89' x 75' x 76' "
            "along slight road curve, ~0.13 ac); map/roll rounds to 0.1 AC."
        ),
    }

    parcels = []
    for p in raw["parcels"]:
        lc = p["lot_canon"]
        poly = Polygon(p["rings"][0], p["rings"][1:])
        # Confirm single embedded lot label and single embedded acreage label inside each polygon
        ll = [l["text"] for l in raw["all_lot_labels"] if poly.contains(Point(l["cx"], l["cy"]))]
        aa = [a["text"] for a in raw["all_acre_labels"] if poly.contains(Point(a["cx"], a["cy"]))]
        if ll != [p["lot_raw"]] or len(aa) != 1:
            raise RuntimeError(f"U9 label/acre mismatch on lot {lc}: ll={ll} aa={aa}")
        parcels.append({
            "id": 0,
            "lot_canon": lc,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": bool(lc in exp_lots),
            "rep_pt": list(p["rep_pt"]),
            "note": notes_by_lot.get(lc),
            "rings": p["rings"],
        })

    # Natural deterministic sort
    def _sort_key(p: dict):
        parts = []
        for seg in (p["lot_canon"] or "").split("-"):
            m_num = "".join(ch for ch in seg if ch.isdigit())
            m_suf = "".join(ch for ch in seg if not ch.isdigit())
            parts.append((int(m_num) if m_num else 0, m_suf))
        return (parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Validate geometry integrity and zero internal overlaps
    sh_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = [parcels[i]["lot_raw"] for i, g in enumerate(sh_polys) if not g.is_valid or g.is_empty]
    if invalid:
        raise RuntimeError(f"Invalid polygons in U9 verified output: {invalid}")
    overlaps = []
    for i in range(len(sh_polys)):
        for j in range(i + 1, len(sh_polys)):
            if sh_polys[i].intersects(sh_polys[j]):
                ia = sh_polys[i].intersection(sh_polys[j]).area
                if ia > 0.5:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 3)))
    if overlaps:
        raise RuntimeError(f"Overlaps in U9 verified output: {overlaps}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"])

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "multi_label": 0,
        "in_roll_2026_uniq": len(matched_lots),
        "expected_roll_2026": len(exp_lots),
        "extra_not_in_roll": extra_not_in_roll,
    }

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "missing_roll_lots": [{"lot": lt, "reason": "Missing"} for lt in missing_lots],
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
        if p["lot_canon"] in ("15", "19"):
            col = (60, 200, 255)      # amber = area-variance note (>24%)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = exact 2026 roll match
        else:
            col = (90, 220, 255)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        cv2.putText(
            blended, p["lot_canon"], (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 175), 1, cv2.LINE_AA,
        )
    tot_ac = sum(p["calc_acres_utm"] for p in parcels)
    cv2.putText(
        blended,
        f"U9 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi=0 area={tot_ac:.2f}ac (amber=area note 15/19)",
        (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 120), 2, cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi={counts['multi_label']} extra={counts['extra_not_in_roll']} "
        f"area={tot_ac:.4f} ac invalid=0 overlaps=0 missing={missing_lots}"
    )


if __name__ == "__main__":
    main()
