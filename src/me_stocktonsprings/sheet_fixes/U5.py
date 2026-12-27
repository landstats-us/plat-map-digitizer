"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U-5 (U5).

Fixes applied on top of U5.raw_polys.json:
1. Drop viewport-spanning background/adjacent-sheet surround face (raw id=48, 117.5387 ac,
   5 holes, touching all 4 viewport edges). Because it was <80% of the viewport area and
   enclosed 74 neighbor-sheet labels (U34, U6, R4, U7), extract_sheet.py retained it with a
   false multi-label list (first hit '17', duplicating genuine lot 17 at raw id=35).
2. Split multi-label conflict on lot 25 / recover lot 26 (raw ids 19 & 20):
   - Lot 26 (Fort Point Cove, Inc., acct 388, 0.01 AC, $1,500) is a ~20' x 20' square carved
     out of the north edge of lot 25 along Main St. (raw id=20, unlabeled, 0.0069 ac / 301 sf).
   - ArcGIS placed the bold label '26' and '.01 AC' inside lot 25 with a curved black leader
     arrow pointing directly into raw id=20, causing extract_sheet.py to assign ['25', '26']
     to lot 25 and leave raw id=20 unlabeled.
   - Strip '26' from lot 25 (2.1467 ac vs 2.00 AC, +7.3%) and assign lot 26 to raw id=20
     (map_acres=0.01, calc=0.0069 ac vs rounded 0.01 AC, -30.8%).
3. Assign combined undivided polygon '41 & 41B' (raw id=7, unlabeled, 5.5570 ac,
   map_acres=5.68 AC):
   - Map U-5 prints a single undivided polygon labeled '41 & 41B' / '5.68 AC' (saved in
     other_bold because '&' did not match LOT_ID_RE). No dividing line exists on Parcel_Poly
     or any Parcel_Line_* layer.
   - Both 2026 roll accounts share the exact same owner (Eugene Edward Ellis & Living Trust):
       * U5-41  (acct 334, 0.46 ac, 224 Main St., $116,310)
       * U5-41B (acct 336, 5.22 ac, 230 Main St., $282,040)
     Sum = 0.46 + 5.22 = 5.68 AC exact (calc 5.5570 ac, -2.2%).
   - Assign lot_canon='41B' (the dominant 5.22-ac / 91.9% area, $282,040 / 70.8% value lot)
     and lot_raw='41 & 41B', map_acres=5.68 so clip_merge.py links U5-41B cleanly (area ratio
     1.065x). Document U5-41 in missing_roll_lots and in the parcel note.
4. Document remaining expected roll sub-account U5-34-ON:
   - Acct 1702 (U5-034-ON, is_sub_acct=true, Laing, Margaret & Lecesne, Dirk A, taxacres=null,
     land=$0, bldg=$39,660, Cape Jellison Rd.) is an improvement-only sub-account on parent
     lot U5-34 (same owners, 3.50 AC, 12 Cape Jellison Rd.). No internal subdivision line
     exists on Map U-5; clip_merge.py automatically attaches it to U5-34 as a secondary account.
5. Annotate >25% area discrepancies (calc_acres_utm vs map_acres/taxacres):
   - Lot 3:  0.9737 ac vs 0.75 AC (+29.8%) — drawn ~241' x ~180' (42,414 sf).
   - Lot 26: 0.0069 ac vs 0.01 AC (-30.8%) — ~16' x 19' (301 sf) rounded to 0.01 AC on map/roll.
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
import geo_utils as G

SHEET = "U5"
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

    # Locate '41 & 41B' in other_bold
    ob_41 = [ob for ob in raw["other_bold"] if ob["text"].strip() == "41 & 41B"]
    if len(ob_41) != 1:
        raise RuntimeError(f"Expected exactly 1 '41 & 41B' other_bold label in {SHEET}, got {ob_41}")
    pt_41 = Point(ob_41[0]["cx"], ob_41[0]["cy"])

    # Locate label '26' inside lot 25 (leader arrow points to tiny adjacent unlabeled square)
    lbl_26_cands = [
        lbl for lbl in raw["all_lot_labels"]
        if lbl["lot_canon"] == "26" and 1200 <= lbl["cx"] <= 1350 and 650 <= lbl["cy"] <= 750
    ]
    if len(lbl_26_cands) != 1:
        raise RuntimeError(f"Expected exactly 1 lot '26' label inside lot 25 area, got {lbl_26_cands}")
    pt_26_lbl = Point(lbl_26_cands[0]["cx"], lbl_26_cands[0]["cy"])

    dropped_frames = []
    recovered_raw_ids = set()
    parcels = []

    for p in raw["parcels"]:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        if _touches_all_vp_edges(poly, vp_ydown) and p["calc_acres_utm"] > 50.0:
            dropped_frames.append((p["id"], p["calc_acres_utm"], len(p.get("multi_labels") or [])))
            continue

        calc_ac = round(_poly_utm_acres(poly, tf), 4)
        lc = p["lot_canon"]
        lot_raw = p["lot_raw"]
        map_acres = p["map_acres"]
        note = None

        if p.get("multi_labels"):
            if lc == "25" and sorted(p["multi_labels"]) == ["25", "26"]:
                note = (
                    "Cleared false multi-label ['25', '26']: leader-line label '26' and '.01 AC' "
                    "fall inside lot 25's polygon, with a curved black arrow pointing to the tiny "
                    "adjacent square (raw id=20). Geometry is cleanly lot 25 only "
                    f"({calc_ac:.4f} ac vs 2.00 AC, {(calc_ac / 2.0 - 1) * 100:+.1f}%)."
                )
            else:
                raise RuntimeError(f"Unexpected multi-label parcel in {SHEET}: {p['id']} {p['multi_labels']}")
        elif not lc:
            if poly.contains(pt_41):
                lc = "41B"
                lot_raw = "41 & 41B"
                map_acres = 5.68
                recovered_raw_ids.add(p["id"])
                note = (
                    "Assigned from other_bold label '41 & 41B' / '5.68 AC'. Map U-5 depicts an "
                    "undivided polygon with no internal dividing line on any PDF layer. Both 2026 "
                    "roll accounts belong to Eugene Edward Ellis & Living Trust: U5-41 (acct 334, "
                    "0.46 ac, 224 Main St., $116,310) and U5-41B (acct 336, 5.22 ac, 230 Main St., "
                    "$282,040); sum = 5.68 AC exact "
                    f"(calc {calc_ac:.4f} ac, {(calc_ac / 5.68 - 1) * 100:+.1f}%). Tagged lot_canon='41B' "
                    f"(dominant 91.9% area / 70.8% value; {(calc_ac / 5.22 - 1) * 100:+.1f}% vs 5.22 AC) for clip_merge.py linkage."
                )
            elif calc_ac < 0.02 and poly.distance(pt_26_lbl) < 25.0:
                lc = "26"
                lot_raw = "26"
                map_acres = 0.01
                recovered_raw_ids.add(p["id"])
                note = (
                    "Assigned unlabeled ~16' x 19' square (printed dimension '20', 301 sf) via "
                    "curved black leader arrow from label '26' / '.01 AC' inside lot 25 (Fort Point "
                    f"Cove, Inc., acct 388, Main St., $1,500). calc={calc_ac:.4f} ac vs rounded "
                    f"map/roll 0.01 AC ({(calc_ac / 0.01 - 1) * 100:+.1f}%)."
                )
            else:
                raise RuntimeError(f"Unexpected unlabeled parcel in {SHEET}: {p['id']} ac={calc_ac} rep={p['rep_pt']}")
        elif lc == "3":
            note = (
                f"Area mismatch: calc {calc_ac:.4f} ac vs map/roll 0.75 AC "
                f"({(calc_ac / 0.75 - 1) * 100:+.1f}%). Clean parcel "
                "bounded by School St, lots 22, 21, and 4 (printed 241.08' S, 70' E rear "
                "jog); polygon measures ~42,414 sf (0.97 ac). Historical/assessed underestimate."
            )
        elif lc == "34":
            note = (
                f"Parent lot 34 ({calc_ac:.4f} ac vs 3.50 AC, {(calc_ac / 3.5 - 1) * 100:+.1f}%) "
                "also carries improvement-only sub-account U5-34-ON (acct 1702, same owners "
                "Laing, Margaret & Lecesne, Dirk A, land=$0, bldg=$39,660, Cape Jellison Rd.); "
                "no separate parcel line on Map U-5."
            )

        parcels.append({
            "id": 0,
            "lot_canon": lc,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": calc_ac,
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": lc in exp_lots,
            "rep_pt": list(p["rep_pt"]),
            "rings": p["rings"],
            "note": note,
            "_recovered": p["id"] in recovered_raw_ids,
        })

    if len(dropped_frames) != 1:
        raise RuntimeError(f"Expected exactly 1 background frame polygon in {SHEET}, dropped={dropped_frames}")
    if len(recovered_raw_ids) != 2:
        raise RuntimeError(f"Expected to assign 2 unlabeled parcels (26, 41 & 41B) in {SHEET}, got {recovered_raw_ids}")

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Track recovered flags separately before dropping internal helper key from JSON output
    recovered_lots = {p["lot_canon"] for p in parcels if p.pop("_recovered")}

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
    missing_reasons = {
        "34-ON": (
            "Improvement-only sub-account (acct 1702, U5-034-ON, is_sub_acct=true, "
            "Laing, Margaret & Lecesne, Dirk A, taxacres=null, land=$0, bldg=$39,660, "
            "Cape Jellison Rd.) on parent lot U5-34 (same owners, 3.50 AC, 12 Cape Jellison Rd.). "
            "Auto-linked as secondary_account in clip_merge.py; no separate polygon on Map U-5."
        ),
        "41": (
            "Combined undivided on Map U-5 with lot U5-41B as a single polygon labeled '41 & 41B' "
            "/ '5.68 AC' (no internal line on any PDF layer). Both accounts share owner Eugene "
            "Edward Ellis & Living Trust: U5-41 (acct 334, 0.46 ac, 224 Main St., $116,310) + "
            "U5-41B (acct 336, 5.22 ac, 230 Main St., $282,040) = 5.68 AC exact. Polygon is tagged "
            "lot_canon='41B' (dominant area/value) with lot_raw='41 & 41B'."
        ),
    }
    missing_roll_lots = [
        {"lot": lt, "reason": missing_reasons.get(lt, "Not present on Map U-5.")}
        for lt in missing_lots
    ]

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
        if p["lot_canon"] in recovered_lots:
            col = (255, 165, 0)      # blue/cyan = newly assigned/recovered ('26', '41 & 41B')
            border = (180, 70, 0)
        elif p["lot_canon"] in flagged_set:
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
        if p["lot_canon"] == "41B":
            lbl = "41&41B"
        elif p["lot_canon"] in flagged_set:
            lbl = f"{p['lot_canon']}*"
        else:
            lbl = p["lot_canon"]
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
        f"U5 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi=0 extra=0 area={total_area_ac:.2f}ac "
        f"(blue=assigned 26/41&41B; amber/*=>25% area note; missing: 34-ON sub, 41 combined)"
    )
    cv2.rectangle(blended, (14, 6), (1410, 34), (255, 255, 255), -1)
    cv2.putText(blended, banner, (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 120), 2, cv2.LINE_AA)
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi={counts['multi_label']} extra={counts['extra_not_in_roll']} "
        f"area={total_area_ac:.2f}ac dropped_frames={dropped_frames} "
        f"recovered={sorted(recovered_lots)} flagged_gt25={flagged} missing={missing_lots}"
    )


if __name__ == "__main__":
    main()
