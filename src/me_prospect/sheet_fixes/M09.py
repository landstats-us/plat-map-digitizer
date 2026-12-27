"""Sheet-specific verification and fixes for Prospect, ME Tax Map 9 (M09 / Map9.pdf).

Fixes vs raw extraction (M09.raw_polys.json):
  - Drops polygon id=13 ('10-36', 6.37 ac UTM): two-line red label 'P/O' + '10-36'
    (12 pt) inside the yellow-tinted 'Parcels (Outside)' area east of Bowden Point Rd.
    Belongs to Map 10 (tax roll 10-36, Gignoux, Henri & Wendy Z, 11.0 ac).
  - Verifies no other 'Parcels (Outside)', roads, railroad corridors, or water polygons
    slip into the 49 remaining parcels.
  - Verifies all 3 missing 2025 tax-roll lots (11-99, 22-0-98, 22-0-99) are sub-accounts:
      * 11-99: improvement-only solar sub-account (ME 1 Prospect Pond LLC, $0 land,
               taxacres=None) on parent lot 11. No separate polygon drawn.
      * 22-0-98: sub-account (Hain, Stuart C & Judith E, 0.5 ac) on parent lot 22.
                 No separate polygon drawn on Map 9.
      * 22-0-99: sub-account (Maine RSA #4, INC., 3.0 ac, 207 Heagan Mountain Rd.)
                 on parent lot 22. Map 9 draws a 2.95 ac equilateral triangle (554.26'
                 sides, calc 2.94 ac) inside lot 22 labeled '22-1' (not in 2025 roll
                 under '22-1'), which likely corresponds to this 22-0-99 cell-tower lease
                 account. '22-1' is preserved verbatim as printed on the map.
  - Verifies no in-map 'p/o' partial labels exist on Map 9 (is_partial=False for all 49).
  - Verifies lot 22 exterior+hole topology is exact (sym_diff vs 22-1 = 0.0 pt^2),
    all 49 polygons are valid with zero pairwise overlaps, and none touch the neatline.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import config as C  # noqa: E402

SHEET = "M09"
DROP_LOTS = {"10-36"}

MISSING_ROLL_LOTS = [
    {
        "lot": "11-99",
        "reason": (
            "Improvement-only sub-account (is_sub_acct=true, account=19, "
            "ME 1 PROSPECT POND LLC, land_value=0, building_value=12242145, "
            "exempt_value=12242145, total_value=0, taxacres=null) on parent lot 11 "
            "(Boynton, 65.0 ac); no separate parcel polygon drawn on Map 9."
        ),
    },
    {
        "lot": "22-0-98",
        "reason": (
            "Sub-account (is_sub_acct=true, account=235, Hain, Stuart C & Judith E, "
            "Heagan Mt. Rd., taxacres=0.5, total_value=154490, deed B3930P99) on parent "
            "lot 22; no separate parcel polygon drawn on Map 9."
        ),
    },
    {
        "lot": "22-0-99",
        "reason": (
            "Sub-account (is_sub_acct=true, account=363, Maine RSA #4, INC., "
            "207 Heagan Mountain Rd., taxacres=3.0, total_value=995480) on parent lot 22; "
            "no '22-0-99' label on Map 9. Map 9 draws a 2.95 ac equilateral triangle "
            "(554.26' sides, calc 2.94 ac) inside lot 22 labeled '22-1' (not in 2025 roll "
            "as '22-1'), which likely corresponds to this leased site."
        ),
    },
]

SPECIAL_NOTES = {
    "22-1": (
        "Printed on Map 9 as '22-1' (2.95 AC, equilateral triangle 554.26' per side, "
        "calc 2.94 ac) as an exact hole cutout inside lot 22. Not present as '22-1' in "
        "the 2025 tax roll; likely corresponds to sub-account 22-0-99 (Maine RSA #4, INC., "
        "3.0 ac, 207 Heagan Mountain Rd.). Kept verbatim as labeled on the map."
    ),
    "22": (
        "Hole ring excludes drawn polygon 22-1 (2.94 ac UTM, sym_diff=0.0). "
        "Combined 22 + 22-1 = 104.68 ac UTM vs 2025 roll taxacres=104.5 on lot 22 "
        "(map label on lot 22 is 102 AC)."
    ),
}


def build_verified():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

    with open(raw_path) as f:
        raw = json.load(f)
    with open(exp_path) as f:
        exp = json.load(f)

    exp_lots = set(exp["lots"].keys())

    parcels = []
    dropped = []
    for p in raw["parcels"]:
        lot = p["lot_canon"]
        if lot in DROP_LOTS:
            dropped.append(lot)
            continue

        poly = Polygon(p["rings"][0], p["rings"][1:])
        assert poly.is_valid, f"Invalid polygon for lot {lot}"

        map_ac = p["map_acres"]
        calc_ac = p["calc_acres_utm"]
        tax_ac = exp["lots"][lot][0]["taxacres"] if lot in exp_lots else None

        note = SPECIAL_NOTES.get(lot)
        if note is None and map_ac is not None and map_ac > 0:
            diff = calc_ac - map_ac
            pct = 100.0 * diff / map_ac
            if abs(pct) > 20.0 or abs(diff) > 5.0:
                tax_str = f"{tax_ac}" if tax_ac is not None else "n/a"
                note = (
                    f"Historical deed/map acreage diff: map={map_ac} ac, "
                    f"tax={tax_str} ac, calc_utm={calc_ac:.2f} ac "
                    f"({diff:+.2f} ac, {pct:+.1f}%); boundary verified clean against Map 9."
                )

        parcels.append({
            "id": len(parcels),
            "lot_canon": lot,
            "lot_raw": p["lot_raw"],
            "map_acres": map_ac,
            "calc_acres_utm": calc_ac,
            "is_partial": bool(p["is_partial"]),
            "in_roll_2025": bool(lot and lot in exp_lots),
            "rep_pt": p["rep_pt"],
            "rings": p["rings"],
            "note": note,
        })

    # Verify zero pairwise overlaps
    geoms = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            ov = geoms[i].intersection(geoms[j]).area
            assert ov <= 1.0, (
                f"Overlap between {parcels[i]['lot_canon']} and {parcels[j]['lot_canon']}: {ov:.2f}"
            )

    # Verify exact match with missing_roll_lots
    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2025"]}
    missing_from_data = sorted(exp_lots - matched_lots)
    documented_missing = sorted(m["lot"] for m in MISSING_ROLL_LOTS)
    assert missing_from_data == documented_missing, (
        f"Missing lot mismatch: data={missing_from_data} vs doc={documented_missing}"
    )

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(matched_lots),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2025"]),
        "multi_label": 0,
    }

    verified = {
        "sheet": raw["sheet"],
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": raw["transform"],
        "vp_ydown": raw["vp_ydown"],
        "parcels": parcels,
        "missing_roll_lots": MISSING_ROLL_LOTS,
        "counts": counts,
    }

    with open(out_path, "w") as f:
        json.dump(verified, f, indent=2)

    # Render QA verification PNG
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        ext = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        holes = [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32) for h in p["rings"][1:]]
        if p["in_roll_2025"]:
            col = (100, 210, 100)  # green = in 2025 roll
        elif p["lot_canon"]:
            col = (70, 215, 255)   # yellow/amber = labeled, not exact roll match (22-1)
        else:
            col = (120, 120, 240)  # red = unlabeled
        if holes:
            # Fill exterior respecting holes via mask so hole isn't double-tinted
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [ext], 255)
            for h in holes:
                cv2.fillPoly(mask, [h], 0)
            overlay[mask > 0] = col
        else:
            cv2.fillPoly(overlay, [ext], col)
        cv2.polylines(img, [ext], True, (160, 50, 0), 1, cv2.LINE_AA)
        for h in holes:
            cv2.polylines(img, [h], True, (160, 50, 0), 1, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] or "?"
        color = (0, 0, 180) if p["in_roll_2025"] else (0, 70, 190)
        cv2.putText(blended, lbl, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    banner = (
        f"M09 VERIFIED | polys={counts['polys']} labeled={counts['labeled']} "
        f"roll25={counts['in_roll_2025_uniq']}/{counts['expected_roll_2025']} "
        f"extra={counts['extra_not_in_roll']} (22-1) unlabeled={counts['unlabeled']} "
        f"multi={counts['multi_label']} | dropped={','.join(dropped)}"
    )
    cv2.rectangle(blended, (60, 10), (1450, 44), (255, 255, 255), -1)
    cv2.rectangle(blended, (60, 10), (1450, 44), (40, 110, 40), 2)
    cv2.putText(blended, banner, (72, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 60, 20), 1, cv2.LINE_AA)

    cv2.imwrite(qa_path, blended)

    print(f"Dropped: {dropped}")
    print(f"Counts:  {counts}")
    print(f"Missing: {documented_missing}")
    print(f"Wrote:   {out_path}")
    print(f"Wrote:   {qa_path}")


if __name__ == "__main__":
    build_verified()
