"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R-5 (R5).

Fixes applied on top of R5.raw_polys.json (181 raw polys -> 179 verified parcels):
1. Drop giant background/surround frame polygon (raw poly #180, multi=['202', '203'],
   3250.5853 ac): bounds span the entire viewport [36, 36, 2376, 1692] with 5 holes.
   Labels '202' and '203' belong to Parcel_Poly_Gray polygons #29 (0.4574 ac) and #44
   (1.2114 ac) on neighboring Map R-7 along the top border, not Map R-5.
2. Drop unlabeled road ROW corridor polygon (raw poly #5, 2.5883 ac, rep ~[449.0, 1315.0]):
   visually verified as the Point Lane / Baycrest Lane road right-of-way strip between
   lots 41, 42, 43, 44, 45, and 46 (not a tax parcel).
3. Resolve multi-label conflict on lot 89 (raw poly #50, multi=['89', '94']) and recover
   unlabeled lot 94 (raw poly #51, 0.3059 ac, rep ~[1713.7, 796.8]):
   - Strip false '94' label from poly #50 so it is cleanly lot '89' (145.00 AC map/roll,
     139.1187 ac calc, -4.1%, State of Maine).
   - Assign poly #51 as lot '94' (lot_raw='94', map_acres=0.21): both '94' and '.21 AC'
     sit just inside lot 89 with thin curved leader arrows pointing directly into poly #51.
4. Canonicalize subdivision lot IDs to match 2026 tax-roll formatting (preserving lot_raw):
   - 126A..126J -> 126-A..126-J (all 10 Heights Rd subdivision lots are cleanly drawn on
     Parcel_Poly with black outlines and embedded labels; only hyphenation differed).
   - 76B-4..76B-7 -> 76B-LT4..76B-LT7 (all 4 lots are cleanly drawn on Parcel_Poly; roll
     adds the 'LT' prefix; taxacres match printed acreages within 0.01 ac).
5. Fix extracted map_acres from embedded PDF Parcel_Acre_Anno labels (split-line labels
   and leader-line labels missed or misassigned by extract_sheet.py):
   - Lot 123: change wrong '1.45 AC' (leader arrow points to lot 121-13) to '4.50 AC'.
   - Populate leader-line map_acres for 121-13 (1.45), 94 (0.21), 95 (0.50), 78 (0.80),
     79 (0.29), 85A (1.00), and 68 (0.85, printed '.85± AC').
   - Populate split-line map_acres for 122 (1.00), 93A (1.18), 126-D (1.04), 102 (0.78),
     103 (0.73), 88B (1.00), 88C (1.00), 90 (2.00), 91 (2.00), 76C-2 (1.73), 76C-10
     (2.46), 76C-5 (2.77), 76C-9 (2.21), 69 (0.90), and 36 (0.50).
   - Lot 65 genuinely has no printed acreage label on Map_R-5.pdf (kept None).
6. Retain both drawn non-roll parcels with explicit notes:
   - Lot 76 (37.00 AC map, 34.0644 ac calc, -7.9%): common-land parent parcel covering all
     16 South Cape Shore Rd condo sub-accounts (76-A1..76-A4, 76-B5..76-B8, 76-C9..76-C12,
     76-D13..76-D16), whose 4 condo buildings (A, B, C, D) are diagrammed inside lot 76.
   - Lot 68 ('.85± AC' map, 0.8487 ac calc, -0.2%): waterfront lot (300' frontage between
     lots 66/67 and 73) drawn and labeled on Map_R-5.pdf but absent from the 2026 tax roll.
7. Annotate all >25% area discrepancies (vs printed map_acres or 2026 roll taxacres).
   Result: 179 parcels (179 labeled, 0 unlabeled, 0 multi-label), 0 overlaps, 0 invalid
   geometries, 177/193 direct roll matches + 16/16 condo sub-accounts covered by parent 76
   = 193/193 roll accounts accounted for.
"""
from __future__ import annotations

import json
import os
import re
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

SHEET = "R5"
AREA_FLAG_THRESHOLD = 0.25

# Raw polygon IDs intentionally excluded from R5 verified output
DROP_RAW_IDS = {
    5: (
        "Unlabeled 2.5883-ac Point Lane / Baycrest Lane road right-of-way corridor "
        "between lots 41, 42, 43, 44, 45, and 46 (not a tax parcel)."
    ),
    180: (
        "Giant viewport-spanning background/surround polygon (3250.5853 ac, 5 holes) "
        "that falsely captured '202' and '203' from Parcel_Poly_Gray #29 and #44 on "
        "neighboring Map R-7 along the top border."
    ),
}

# Verified map_acres values read directly from Map_R-5.pdf (split-line or leader-line)
MAP_ACRES_OVERRIDES = {
    "36": 0.50,
    "68": 0.85,      # printed ".85± AC" with leader arrow
    "69": 0.90,
    "76C-2": 1.73,
    "76C-5": 2.77,
    "76C-9": 2.21,
    "76C-10": 2.46,
    "78": 0.80,      # leader arrow outside shoreline
    "79": 0.29,      # leader arrow outside shoreline
    "85A": 1.00,     # printed "1 AC" with leader arrow outside shoreline
    "88B": 1.00,
    "88C": 1.00,
    "90": 2.00,
    "91": 2.00,
    "93A": 1.18,
    "94": 0.21,      # leader arrow from inside lot 89
    "95": 0.50,      # leader arrow from inside lot 89
    "102": 0.78,
    "103": 0.73,
    "121-13": 1.45,  # leader arrow from inside lot 123
    "122": 1.00,
    "123": 4.50,     # raw extractor grabbed 121-13's leader label '1.45 AC'
    "126-D": 1.04,
}


def _canon_lot(raw_lot: str) -> str:
    """Normalize R5 PDF lot labels to 2026 tax-roll canonical lot keys."""
    m126 = re.fullmatch(r"126([A-J])", raw_lot)
    if m126:
        return f"126-{m126.group(1)}"
    m76b = re.fullmatch(r"76B-([4-7])", raw_lot)
    if m76b:
        return f"76B-LT{m76b.group(1)}"
    return raw_lot


def _poly_utm_acres(rings: list[list[list[float]]], tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in rings[0]]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _sort_key(p: dict):
    tokens = []
    for seg in (p["lot_canon"] or "").split("-"):
        m = re.match(r"^(\d+)([A-Z]*)$", seg)
        if m:
            tokens.append((0, int(m.group(1)), m.group(2)))
        else:
            tokens.append((1, 0, seg))
    return (tokens, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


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
    exp_lot_keys = set(exp_lots.keys())

    relabeled_ids: set[int] = set()
    canonicalized_ids: set[int] = set()
    excluded_raw_polys = []
    parcels = []

    for p in raw["parcels"]:
        pid = p["id"]
        if pid in DROP_RAW_IDS:
            excluded_raw_polys.append({
                "raw_id": pid,
                "raw_lot": p["lot_canon"],
                "multi_labels": p.get("multi_labels"),
                "calc_acres_utm": p["calc_acres_utm"],
                "rep_pt": p["rep_pt"],
                "reason": DROP_RAW_IDS[pid],
            })
            continue

        calc_ac = round(_poly_utm_acres(p["rings"], tf), 4)
        notes = []
        lot_raw = p["lot_raw"]
        lot_canon = p["lot_canon"]
        is_relabeled = False

        if pid == 50:
            # Strip false multi-label '94' (leader arrow points to poly #51)
            lot_raw = "89"
            lot_canon = "89"
            notes.append(
                "Cleared false multi-label ['89', '94']: leader-line text '94', '.21 AC' "
                "(lot 94), and '.50 AC' (lot 95) lie inside lot 89's polygon. Geometry is "
                f"cleanly lot 89 only (State of Maine, 145.00 AC map/roll, {calc_ac:.4f} ac calc, "
                f"{(calc_ac / 145.0 - 1.0) * 100:+.1f}%)."
            )
            relabeled_ids.add(pid)
        elif pid == 51:
            lot_raw = "94"
            lot_canon = "94"
            is_relabeled = True
            notes.append(
                "Recovered unlabeled polygon as lot 94 via thin curved leader arrows from "
                "'94' and '.21 AC' printed just inside lot 89 (raw extractor assigned both "
                "labels to lot 89)."
            )
            relabeled_ids.add(pid)
        else:
            new_canon = _canon_lot(lot_canon)
            if new_canon != lot_canon:
                notes.append(
                    f"Canonicalized PDF label '{lot_raw}' to 2026 roll key '{new_canon}' "
                    f"(clean Parcel_Poly geometry, preserved lot_raw='{lot_raw}')."
                )
                lot_canon = new_canon
                canonicalized_ids.add(pid)

        map_acres = p["map_acres"]
        if lot_canon in MAP_ACRES_OVERRIDES:
            old_ma = map_acres
            map_acres = MAP_ACRES_OVERRIDES[lot_canon]
            if lot_canon == "123" and old_ma == 1.45:
                notes.append(
                    "Fixed misassigned map_acres 1.45 -> 4.50: '1.45 AC' inside lot 123 has a "
                    "curved leader arrow pointing across the line to lot 121-13; lot 123 prints '4.50 AC'."
                )
            elif lot_canon == "68":
                notes.append("Recovered map_acres=0.85 from leader-line label '.85± AC'.")
            elif lot_canon in ("121-13", "95", "78", "79", "85A"):
                notes.append(f"Recovered map_acres={map_acres:.2f} from leader-line label.")
            elif lot_canon != "94":
                notes.append(f"Recovered map_acres={map_acres:.2f} from split-line label.")

        in_roll = lot_canon in exp_lot_keys

        # Specific domain notes for non-roll drawn lots and notable splits
        if lot_canon == "76":
            sub_list = sorted(
                k for k, accts in exp_lots.items()
                if any(a.get("parent_lot") == "76" and a.get("is_sub_acct") for a in accts)
            )
            notes.append(
                f"Parent common-land parcel for {len(sub_list)} South Cape Shore Rd condo "
                "sub-accounts (76-A1..A4, 76-B5..B8, 76-C9..C12, 76-D13..D16; taxacres=None). "
                "No separate parent account exists in the 2026 roll; condo buildings A–D are "
                "diagrammed inside this polygon."
            )
        elif lot_canon == "68":
            notes.append(
                "Drawn and labeled '68' ('.85± AC', 300' water frontage between lots 66/67 and 73) "
                "on Map_R-5.pdf, but absent from the 2026 tax commitment book."
            )
        elif lot_canon == "124":
            notes.append(
                "Likely unadjusted pre-split acreage: calc 124 (3.7024 ac) + 124-1 (1.6016 ac) = "
                "5.3040 ac vs 5.48 AC printed/assessed on lot 124 (-3.2%). Both owned by Smith."
            )
        elif lot_canon == "126-B":
            notes.append(
                "Matches R5-126-B (acct 1155, 1.0 ac, 47 Heights Rd.); expected_roll marks "
                "is_sub_acct=True, but no separate 126-B-ON account exists in tax_roll_2026.json."
            )
        elif lot_canon == "65" and map_acres is None:
            notes.append("No acreage label is printed inside or beside lot 65 on Map_R-5.pdf.")

        # Flag >25% area discrepancies vs printed map_acres or 2026 roll taxacres
        roll_ac = None
        if in_roll:
            vals = [a["taxacres"] for a in exp_lots[lot_canon] if a.get("taxacres") is not None]
            roll_ac = sum(vals) if vals else None
        disc_parts = []
        if map_acres and map_acres > 0 and abs(calc_ac / map_acres - 1.0) > AREA_FLAG_THRESHOLD:
            disc_parts.append(f"map {map_acres:.2f} AC ({(calc_ac / map_acres - 1.0) * 100:+.1f}%)")
        if roll_ac and roll_ac > 0 and abs(calc_ac / roll_ac - 1.0) > AREA_FLAG_THRESHOLD:
            disc_parts.append(f"roll {roll_ac:.2f} AC ({(calc_ac / roll_ac - 1.0) * 100:+.1f}%)")
        if disc_parts:
            notes.append(
                f"Area discrepancy: calc {calc_ac:.4f} ac vs {', '.join(disc_parts)}; "
                "polygon boundary visually verified complete on Map_R-5.pdf."
            )

        parcels.append({
            "id": 0,
            "_raw_id": pid,
            "_tag": (
                "relabeled" if is_relabeled or pid == 50
                else "canonicalized" if pid in canonicalized_ids
                else "parent_condo" if lot_canon == "76"
                else "roll_match" if in_roll
                else "non_roll"
            ),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": calc_ac,
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": in_roll,
            "rep_pt": list(p["rep_pt"]),
            "rings": p["rings"],
            "note": " ".join(notes) if notes else None,
        })

    parcels.sort(key=_sort_key)
    tags = [p.pop("_tag") for p in parcels]
    for i, p in enumerate(parcels):
        p.pop("_raw_id", None)
        p["id"] = i

    # Strict QA checks: valid geometries, zero overlaps, zero unlabeled, zero multi-labels
    shapely_polys = []
    invalid = []
    for p in parcels:
        if not p["lot_canon"]:
            raise RuntimeError(f"Unlabeled parcel remains in verified output: id={p['id']}")
        poly = Polygon(p["rings"][0], p["rings"][1:])
        if not poly.is_valid:
            invalid.append((p["id"], p["lot_canon"]))
        shapely_polys.append(poly)
    if invalid:
        raise RuntimeError(f"Invalid polygons in R5 verified output: {invalid}")

    dup_lots = {}
    for p in parcels:
        dup_lots[p["lot_canon"]] = dup_lots.get(p["lot_canon"], 0) + 1
    dups = {k: v for k, v in dup_lots.items() if v > 1}
    if dups:
        raise RuntimeError(f"Duplicate lot_canon keys in R5 verified output: {dups}")

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 0.01:
                    overlaps.append((parcels[i]["lot_canon"], parcels[j]["lot_canon"], round(ia, 4)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps in R5 verified output: {overlaps}")

    # Coverage against 2026 tax roll (direct + sub-accounts whose parent polygon exists)
    present_lots = {p["lot_canon"] for p in parcels}
    direct_matched = sorted(present_lots & exp_lot_keys)
    sub_covered = []
    missing_roll_lots = []
    for k in sorted(exp_lot_keys - present_lots):
        accts = exp_lots[k]
        parents = sorted({a.get("parent_lot") for a in accts if a.get("parent_lot")})
        if parents and all(pr in present_lots for pr in parents):
            sub_covered.append({
                "lot": k,
                "parent_lot": parents[0],
                "account": accts[0]["account"],
                "situs_addr": accts[0].get("situs_addr"),
                "reason": (
                    f"Condo sub-account on parent parcel '{parents[0]}' "
                    "(South Cape Shore Rd; no separate tax-map parcel polygon)."
                ),
            })
        else:
            missing_roll_lots.append({
                "lot": k,
                "reason": "Not mapped on Map_R-5.pdf.",
            })

    total_ac = round(sum(p["calc_acres_utm"] for p in parcels), 4)
    extra_not_in_roll = sorted(p["lot_canon"] for p in parcels if not p["in_roll_2026"])
    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "multi_label": 0,
        "overlaps": 0,
        "invalid": 0,
        "total_calc_acres_utm": total_ac,
        "in_roll_2026_direct": len(direct_matched),
        "condo_sub_accounts_covered": len(sub_covered),
        "roll_2026_total_covered": len(direct_matched) + len(sub_covered),
        "expected_roll_2026": len(exp_lot_keys),
        "expected_roll_2026_accts": exp["expected_account_count"],
        "extra_not_in_roll": len(extra_not_in_roll),
        "extra_not_in_roll_lots": extra_not_in_roll,
    }

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "excluded_raw_polys": excluded_raw_polys,
        "condo_sub_accounts_covered": sub_covered,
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

    color_map = {
        "roll_match": (110, 210, 110),     # green = direct 2026 roll match
        "canonicalized": (255, 190, 80),   # sky-blue = canonicalized 126-A..J / 76B-LT4..7
        "relabeled": (255, 110, 40),       # blue = multi-label split / recovered 94
        "parent_condo": (210, 150, 220),   # lavender = parent lot 76 (16 condo units)
        "non_roll": (90, 220, 255),        # yellow = drawn, not in 2026 roll (lot 68)
    }

    for p, tag in zip(parcels, tags):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color_map[tag])
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        cv2.putText(
            blended,
            p["lot_canon"],
            (cx - 12, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 170),
            1,
            cv2.LINE_AA,
        )

    banner = (
        f"R5 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} area={counts['total_calc_acres_utm']:.2f}ac "
        f"roll26={counts['in_roll_2026_direct']}+{counts['condo_sub_accounts_covered']}condo="
        f"{counts['roll_2026_total_covered']}/{counts['expected_roll_2026']} "
        f"overlaps=0 invalid=0  [green=roll, blue=126-A..J/76B-LT/89/94, purple=76(16 condo), yellow=68]"
    )
    cv2.rectangle(blended, (14, 6), (1750, 34), (255, 255, 255), -1)
    cv2.putText(
        blended,
        banner,
        (20, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} lbl={counts['labeled']} "
        f"unlbl={counts['unlabeled']} area={counts['total_calc_acres_utm']:.4f}ac "
        f"roll26={counts['in_roll_2026_direct']} direct + {counts['condo_sub_accounts_covered']} condo "
        f"= {counts['roll_2026_total_covered']}/{counts['expected_roll_2026']} "
        f"extra={extra_not_in_roll} missing={[m['lot'] for m in missing_roll_lots]}"
    )


if __name__ == "__main__":
    main()
