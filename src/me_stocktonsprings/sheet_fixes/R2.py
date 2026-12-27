"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R2 (Map_R-2.pdf).

Fixes applied on top of R2.raw_polys.json (260 polys, 244 labeled, 16 unlabeled, 11 multi-label,
241/263 roll26):

1. Drop unclosed road-ROW / neighbor-sheet background face (raw poly 259, 954.3185 ac,
   multi=['8A','6','11A','8C','8B','8','11','108','8','6','69','70']):
   - All labels except '108' belong to neighboring R-1/R-3 gray parcels (Parcel_Poly_Gray).
2. Recover lot 108 directly from its Parcel_Poly stroke in Map_R-2.pdf:
   - The open bottom endpoints of lot 108 stop at y=1691.94617, leaving a 0.00005-pt gap to
     vp_ydown[3]=1691.94622 that leaked it into poly 259. Closing along the viewport bottom edge
     and subtracting tiny boundary slivers shared with lots 55 and 107 recovers 3.6589 ac
     (marked is_partial=True; south ~1.54 ac extends past the R2 neatline vs 5.20 AC map/roll).
3. Drop road ROW & CMP-corridor drafting slivers (8 unlabeled polygons):
   - raw poly 56 (6.2624 ac): Sherer Road ROW closed off on the west by the brook line.
   - raw polys 46 (0.0301 ac), 48 (0.0473 ac), 61 (0.0319 ac), 66 (0.0462 ac), 67 (0.0229 ac),
     68 (0.0345 ac), 70 (0.0348 ac): narrow 1-16 ft drafting slivers along CMP corridor lot 16
     edges (total 0.2477 ac).
4. Resolve all 10 interior multi-label conflicts & recover 8 leader-displaced tax lots:
   - raw 19  (129-5, ['129-5','130']): strip '130' (leader points to dashed Parcel_Line_UW
     easement/ROW crossing 129-5; '130' is not in the 2026 roll).
   - raw 35  (128, ['128','128C']): strip '128C'; recover raw 82 (0.2465 ac) as '128C' (0.2 AC).
   - raw 47  (16, ['16','16','32']): deduplicate '16' (set map_acres=53.34 matching NE label &
     roll; SW label prints 53.30 AC) and strip '32'; recover raw 213 (0.4091 ac) as '32' (0.3 AC).
   - raw 71  (13, ['13','14']): strip '14'; recover raw 245 (0.1638 ac) as '14' (0.1 AC).
   - raw 87  (45, ['45','44']): strip '44' (leader points to dashed Searsport Water District
     double-line corridor crossing lot 45; no separate Parcel_Poly polygon).
   - raw 96  (157, ['157','158-1']): strip '158-1'; recover raw 209 (0.8818 ac) as '158-1' (0.5 AC).
   - raw 121 (65, ['65','66']): strip '66'; recover raw 168 (0.0571 ac) as '66' (0.1 AC).
   - raw 156 (48, ['48','33']): strip '33'; recover raw 176 (0.2676 ac) as '33' (0.2 AC).
   - raw 218 (103, ['103','105']): relabel outer polygon from '103' to '105' (5.2410 ac vs
     5.79 AC map/roll); recover inner 70'x70' square raw 252 (0.1125 ac) as '103' (0.1 AC).
   - raw 227 (159, ['159','159-1']): strip '159-1'; recover raw 258 (0.2294 ac) as '159-1' (0.12 AC).
5. Normalize raw '151B' (raw 166, 11.7191 ac, 13.00 AC) to lot_canon='151-B' (lot_raw='151B')
   to match the 2026 roll key R2-151-B (13.0 AC, Mitchell, Keenan).
6. Populate leader-displaced map_acres on lots 74 (0.90 AC) and 155 (1.00 AC), mark the smaller
   north part of double-arrow-hooked lot 123B (raw 74) as is_partial=True, and document every
   >25% area variance and missing 2026 roll account.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import explain_validity

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "R2"

DROP_RAW_IDS = {
    259,  # unclosed road ROW / adjacent R-1, R-3 gray-parcel background face (954.32 ac)
    56,   # Sherer Road ROW closed on west by brook line (6.26 ac)
    46,   # narrow drafting sliver along CMP corridor lot 16 (0.03 ac, ~3.5 ft wide)
    48,   # narrow drafting sliver along CMP corridor lot 16 (0.05 ac, ~15.6 ft wide)
    61,   # narrow drafting sliver along CMP corridor lot 16 (0.03 ac, ~1.2 ft wide)
    66,   # narrow drafting sliver along CMP corridor lot 16 (0.05 ac, ~9.7 ft wide)
    67,   # narrow drafting sliver along CMP corridor lot 16 (0.02 ac, ~3.1 ft wide)
    68,   # narrow drafting sliver along CMP corridor lot 16 (0.03 ac, ~2.9 ft wide)
    70,   # narrow drafting sliver along CMP corridor lot 16 (0.03 ac, ~15.0 ft wide)
}

RECOVER_UNLABELED = {
    82: ("128C", "128C", 0.2, "Recovered via Parcel_Lot_Anno leader from inside lot 128 (0.2465 ac vs 0.2 AC map/roll, +23.3%)."),
    168: ("66", "66", 0.1, "Recovered via Parcel_Lot_Anno leader from inside lot 65 (Searsport Water District ~50'x50' lot; 0.0571 ac vs 0.1 AC map/roll, -42.9%)."),
    176: ("33", "33", 0.2, "Recovered via Parcel_Lot_Anno leader from inside lot 48 (triangle 140'x155'x195'; 0.2676 ac vs 0.2 AC map/roll, +33.8%)."),
    209: ("158-1", "158-1", 0.5, "Recovered via Parcel_Lot_Anno arrow leader from inside lot 157 (108+/- x 264' east of lot 158; 0.8818 ac vs 0.5 AC map/roll, +76.4%)."),
    213: ("32", "32", 0.3, "Recovered via Parcel_Lot_Anno leader from inside lot 16 (Town of Stockton Springs lot at Sherer Rd; 0.4091 ac vs 0.3 AC map/roll, +36.4%)."),
    245: ("14", "14", 0.1, "Recovered via Parcel_Lot_Anno leader from inside lot 13 (triangle at Green Valley Rd / CMP; 0.1638 ac vs 0.1 AC map/roll, +63.8%)."),
    252: ("103", "103", 0.1, "Recovered via Parcel_Lot_Anno leader from inside lot 105 (exact 70'x70' Town square; 0.1125 ac vs 0.1 AC map/roll, +12.5%)."),
    258: ("159-1", "159-1", 0.12, "Recovered via Parcel_Lot_Anno arrow leader from inside lot 159 (wedge 261.9'x76.6'/2=0.230 ac; 0.2294 ac vs 0.12 AC map/roll, +91.2%)."),
}


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    return (
        [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
        + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    )


def _extract_lot_108(pdf_path: str, vp_ydown: list[float], neighbors: list[Polygon]) -> Polygon:
    """Recover lot 108 from its Parcel_Poly stroke closed along vp_ydown[3]."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    vp_y_bot = vp_ydown[3]
    target_rect = pymupdf.Rect(1460, 1660, 1585, 1692)
    best_items = None
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcel_Poly":
            continue
        r = d["rect"]
        if r.x0 >= 1460 and r.x1 <= 1585 and r.y0 >= 1660 and r.y1 <= 1693:
            if r.height > 20 and r.width > 80:
                best_items = d["items"]
                break
    if not best_items:
        raise RuntimeError("Could not locate Parcel_Poly stroke for lot 108")

    # Build ordered polyline from consecutive 'l' items
    pts: list[tuple[float, float]] = []
    for it in best_items:
        if it[0] != "l":
            continue
        a = (it[1].x, it[1].y)
        b = (it[2].x, it[2].y)
        if not pts:
            pts.append(a)
        pts.append(b)
    # Close along the viewport bottom edge (bridges 0.00005-pt gap to vp_ydown[3])
    pts.append((pts[-1][0], vp_y_bot))
    pts.append((pts[0][0], vp_y_bot))
    pts.append(pts[0])
    poly = G.clean_polygonal(Polygon(pts))
    if poly is None or not isinstance(poly, Polygon):
        raise RuntimeError("Failed to construct valid Polygon for lot 108")

    # Clip tiny un-noded overlaps with adjacent Parcel_Poly neighbors (lots 55 & 107)
    touching = [n for n in neighbors if n.intersects(poly) and n.intersection(poly).area > 0.0]
    if touching:
        clipped = poly.difference(unary_union(touching))
        clipped = G.clean_polygonal(clipped)
        if isinstance(clipped, Polygon):
            poly = clipped
        else:
            poly = max(clipped.geoms, key=lambda g: g.area)
    return poly


def _sort_key(p: dict):
    parts = []
    for seg in (p["lot_canon"] or "").split("-"):
        if seg.isdigit():
            parts.append((0, int(seg), ""))
        else:
            # Split leading digits + alpha suffix for natural ordering (e.g. 9A, 151A, 151-B)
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

    parcels: list[dict] = []
    neighbor_geoms_for_108: list[Polygon] = []
    recovered_raw_ids = set(RECOVER_UNLABELED.keys())

    for p in raw["parcels"]:
        rid = p["id"]
        if rid in DROP_RAW_IDS:
            continue

        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        map_acres = p["map_acres"]
        calc_ac = p["calc_acres_utm"]
        is_partial = bool(p["is_partial"])
        note = None

        if rid in RECOVER_UNLABELED:
            lot_canon, lot_raw, map_acres, note = RECOVER_UNLABELED[rid]
        elif rid == 19:
            note = (
                "Cleared false multi-label ['129-5', '130']: leader line from '130' points "
                "to the dashed easement/ROW line (Parcel_Line_UW) crossing lot 129-5; '130' "
                "is not in the 2026 roll."
            )
        elif rid == 35:
            note = (
                "Cleared false multi-label ['128', '128C']: leader-line text '128C' and "
                "'0.2 AC' fall inside lot 128; lot 128C recovered separately as raw poly 82."
            )
        elif rid == 47:
            map_acres = 53.34
            note = (
                "Cleared multi-label ['16', '16', '32']: continuous CMP corridor prints '16' "
                "twice (53.30 AC SW and 53.34 AC NE, roll 53.34 AC); leader-line text '32' "
                "belongs to raw poly 213 (recovered separately)."
            )
        elif rid == 71:
            note = (
                "Cleared false multi-label ['13', '14']: leader-line text '14' and '.10 AC' "
                "fall inside lot 13; lot 14 recovered separately as raw poly 245."
            )
        elif rid == 87:
            note = (
                "Cleared false multi-label ['45', '44']: leader line from '44' points to the "
                "dashed double-line Searsport Water District corridor crossing lot 45 (no "
                "separate Parcel_Poly polygon). Calc 59.1703 ac vs 75.0 AC map/roll (-21.1%)."
            )
        elif rid == 96:
            note = (
                "Cleared false multi-label ['157', '158-1']: arrow leader text '158-1' and "
                "'.5 AC' fall inside lot 157; lot 158-1 recovered separately as raw poly 209."
            )
        elif rid == 121:
            note = (
                "Cleared false multi-label ['65', '66']: leader-line text '66' and '.10 AC' "
                "fall inside lot 65; lot 66 recovered separately as raw poly 168."
            )
        elif rid == 156:
            note = (
                "Cleared false multi-label ['48', '33']: leader-line text '33' and '.20 AC' "
                "fall inside lot 48; lot 33 recovered separately as raw poly 176."
            )
        elif rid == 218:
            lot_canon = "105"
            lot_raw = "105"
            map_acres = 5.79
            note = (
                "Relabeled from '103' to '105' (raw multi=['103', '105']): leader-line text "
                "'103' and '.10 AC' fell inside lot 105; inner 70'x70' square (raw poly 252) "
                "recovered separately as lot 103. Calc 5.2410 ac vs 5.79 AC map/roll (-9.5%)."
            )
        elif rid == 227:
            note = (
                "Cleared false multi-label ['159', '159-1']: arrow leader text '159-1' and "
                "'.12 AC' fall inside lot 159; lot 159-1 recovered separately as raw poly 258. "
                "Legacy double-arrow hook crosses line to lot 160, which has a separate owner "
                "and exact area (12.3022 vs 12.30 AC) in the 2026 roll."
            )
        elif rid == 166:
            lot_canon = "151-B"
            lot_raw = "151B"
            note = (
                "Normalized lot_canon from '151B' (as printed on Map R-2) to '151-B' to match "
                "2026 roll key R2-151-B (13.0 AC, Mitchell, Keenan; flagged is_sub_acct=true "
                "in roll JSON due to hyphen-letter suffix). Calc 11.7191 ac vs 13.0 AC (-9.9%)."
            )
        elif rid == 74:
            is_partial = True
            note = (
                "North part of two-part lot 123B (10.00 AC label; linked across Old County Rd "
                "to 82.00 AC south part by a double-arrow parcel hook). Combined 99.3654 ac vs "
                "92.0 AC roll (+8.0%)."
            )
        elif rid == 8:
            note = (
                "South/main part of two-part lot 123B (82.00 AC label; linked across Old County "
                "Rd to 10.00 AC north part raw poly 74 by a double-arrow hook). Combined "
                "99.3654 ac vs 92.0 AC roll (+8.0%)."
            )
        elif rid == 136:
            map_acres = 0.9
            note = (
                "Populated displaced map_acres=0.90 AC (curved leader from inside lot 75). "
                "Area mismatch: calc 0.5871 ac vs 0.90 AC map/roll (-34.8%); visually clean "
                "500'x75' strip on Old County Rd."
            )
        elif rid == 3:
            map_acres = 1.0
            note = (
                "Populated displaced map_acres=1.00 AC (arrow leader from inside lot 152). "
                "Area mismatch: calc 0.7295 ac vs 1.00 AC map/roll (-27.0%); visually clean "
                "trapezoid (176'x270' front/north) on Bangor Rd."
            )

        rec = {
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": calc_ac,
            "is_partial": is_partial,
            "in_roll_2026": bool(lot_canon and lot_canon in exp_lots),
            "rep_pt": list(p["rep_pt"]),
            "rings": p["rings"],
            "note": note,
        }
        parcels.append(rec)
        if lot_canon in ("55", "107"):
            neighbor_geoms_for_108.append(Polygon(p["rings"][0], p["rings"][1:]))

    # Recover lot 108 directly from Parcel_Poly closed along viewport bottom neatline
    p108 = _extract_lot_108(pdf_path, vp_ydown, neighbor_geoms_for_108)
    p108_ac = _poly_utm_acres(p108, tf)
    p108_rp = p108.representative_point()
    parcels.append({
        "id": 0,
        "lot_canon": "108",
        "lot_raw": "108",
        "map_acres": 5.2,
        "calc_acres_utm": round(p108_ac, 4),
        "is_partial": True,
        "in_roll_2026": "108" in exp_lots,
        "rep_pt": [round(p108_rp.x, 2), round(p108_rp.y, 2)],
        "rings": _poly_rings(p108),
        "note": (
            "Recovered from Parcel_Poly stroke closed at vp_ydown[3] (0.00005-pt gap had "
            "leaked lot 108 into background face raw poly 259; tiny slivers shared with lots "
            f"55 and 107 subtracted). Clipped at south neatline: calc {p108_ac:.4f} ac vs "
            f"5.20 AC map/roll ({(p108_ac / 5.2 - 1) * 100:+.1f}%); south portion (~1.54 ac) "
            "continues past Map R-2 edge."
        ),
    })

    # Audit notes for remaining >25% area discrepancies and legacy hook
    extra_notes = {
        "7": (
            "Pre-split parent parcel labeled 42.8 AC on Map R-2 (calc 42.1957 ac, -1.4% vs "
            "map). 2026 roll splits into lot 7 (6.65 AC) + 7A (30.98 AC) + 7B (5.17 AC) = "
            "42.80 AC exact; internal split lines are not yet drawn on Map R-2 (issued 4/1/2025)."
        ),
        "18": (
            "Area mismatch: calc 3.7806 ac vs 3.00 AC map/roll (+26.0%). Visually clean parcel "
            "bounded by Green Valley Rd, town line/stream, and CMP corridor lot 16."
        ),
        "29": (
            "Area mismatch: calc 1.9933 ac vs 1.20 AC map/roll (+66.1%). Visually clean strip "
            "between Green Valley Rd (930') and lot 30; likely historical acreage estimate."
        ),
        "39": (
            "Area mismatch: calc 16.4362 ac vs 8.02 AC map/roll (+104.9%). Visually complete "
            "solid-line polygon (Coastal Mountains Land Trust, $0 exempt) with a dashed line "
            "to the west and stream cutting across the east side."
        ),
        "77": (
            "Area mismatch: calc 3.4539 ac vs 1.40 AC map/roll (+146.7%). Visually complete "
            "CMP parcel along the Prospect town line and curved stream bank."
        ),
        "82": (
            "Area mismatch: calc 10.4121 ac vs 8.20 AC map/roll (+27.0%). Visually clean "
            "trapezoid (550' south line) between lots 73 and 82A on Old County Rd."
        ),
        "96-1": (
            "Area mismatch: calc 4.4477 ac vs 3.20 AC map/roll (+39.0%). Visually clean "
            "200'-frontage rectangular lot south of lot 96 on Pout Town Rd."
        ),
        "105C": (
            "Area mismatch: calc 2.4952 ac vs 1.85 AC map/roll (+34.9%). Visually clean "
            "Town-owned polygon incorporating the Third Hill Drive apron to Pout Town Rd "
            "(west block matches 479'x150'=1.65 AC lot 105B above it)."
        ),
        "152": (
            "Area mismatch: calc 16.9649 ac vs 9.9 AC map/roll (+71.4%). Visually complete "
            "strip south of 151B wrapping behind lots 153/151A/151/155 to Bangor Rd."
        ),
        "158": (
            "Area mismatch: calc 8.1999 ac vs 5.58 AC map/roll (+47.0%). Visually clean "
            "961.6'x369' (~8.15 ac) polygon; map/roll acreage appears historical/outdated."
        ),
        "160": (
            "Exact area match (12.3022 vs 12.30 AC). Legacy double-arrow hook crosses north "
            "line to lot 159 (separate owner in 2026 roll). Parent of utility/tower sub-accounts "
            "160-ON, 160-ON-2, and 160-ON-3."
        ),
    }
    for p in parcels:
        if p["note"] is None and p["lot_canon"] in extra_notes:
            p["note"] = extra_notes[p["lot_canon"]]

    # Sort deterministically and renumber IDs
    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Strict validation: zero invalid, zero unlabeled, zero overlaps > 0.01 pt^2
    s_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    unlabeled = [p["id"] for p in parcels if not p["lot_canon"]]
    if unlabeled:
        raise RuntimeError(f"Unlabeled polygons remain in R2 verified output: {unlabeled}")
    invalid = [(p["id"], p["lot_canon"], explain_validity(g)) for p, g in zip(parcels, s_polys) if not g.is_valid]
    if invalid:
        raise RuntimeError(f"Invalid polygons in R2 verified output: {invalid}")

    tree = STRtree(s_polys)
    overlaps = []
    for i, g in enumerate(s_polys):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            if g.intersects(s_polys[j]):
                ia = g.intersection(s_polys[j]).area
                if ia > 0.01:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 4)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps in R2 verified output: {overlaps}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_reasons = {
        "7A": (
            "Unmapped 2026 split of lot 7 (acct 1712, DUFAULT, DEREK, 30.98 AC, Green Valley Rd.). "
            "Map R-2 still shows pre-split lot 7 labeled 42.8 AC (7: 6.65 + 7A: 30.98 + 7B: 5.17 = 42.80 AC)."
        ),
        "7B": (
            "Unmapped 2026 split of lot 7 (acct 1844, WISEMAN, META, 5.17 AC, Green Valley Rd.). "
            "Map R-2 still shows pre-split lot 7 labeled 42.8 AC (7: 6.65 + 7A: 30.98 + 7B: 5.17 = 42.80 AC)."
        ),
        "16-1": (
            "Utility transmission/infrastructure account on parent lot 16 (acct 159, Central Maine Power, "
            "taxacres=null, $4,405,370). Parent lot 16 (53.34 AC land corridor) is mapped."
        ),
        "44": (
            "Water-main corridor account (acct 1131, Searsport Water District, 0.6 AC, $0 exempt). "
            "Leader line on Map R-2 points to the dashed double-line corridor crossing lot 45 — "
            "no separate Parcel_Poly polygon."
        ),
        "62-ON": (
            "Improvement-on-leased/other-land sub-account (acct 60, Bishop, Gerald & Cassandra, "
            "taxacres=null, 503 Harris Rd.). Parent lot 62 (61.7113 ac vs 73.05 AC) is mapped."
        ),
        "65-ON": (
            "Improvement sub-account (acct 1664, McIntyre, Carly, taxacres=null, 591 Harris Rd.). "
            "Parent lot 65 (107.5931 ac vs 110.0 AC) is mapped."
        ),
        "79-1": (
            "Unmapped split/small lot (acct 463, Gray, Parker & Bonnie, 1.22 AC, Old County Rd., $10,730). "
            "Not drawn on Map R-2 (issued 4/1/2025); parent lot 79 (Gray, William & Heidi, 35.78 AC, "
            "calc 35.1439 ac) is mapped intact."
        ),
        "98-ON": (
            "Improvement sub-account (acct 1635, Mello, Daniel, taxacres=null, 298 Pout Town Rd.). "
            "Parent lot 98 (8.5962 ac vs 8.0 AC) is mapped."
        ),
        "9A-ON": (
            "Improvement sub-account (acct 1103, SULLIVAN, BRUCE, taxacres=null, 625 Old County Rd.). "
            "Parent lot 9A (3.5597 ac vs 3.06 AC) is mapped."
        ),
        "160-ON": (
            "Cell-tower/improvement sub-account (acct 1490, Maine RSA #1, Inc., taxacres=null, Bangor Rd.). "
            "Parent lot 160 (12.3022 ac vs 12.30 AC) is mapped."
        ),
        "160-ON-2": (
            "Cell-tower/improvement sub-account (acct 1600, Portland Cellular / Verizon Wireless, "
            "taxacres=null, Bangor Rd.). Parent lot 160 is mapped."
        ),
        "160-ON-3": (
            "Rail/improvement sub-account (acct 1654, Canadian Pacific Railway, taxacres=null, Bangor Rd.). "
            "Parent lot 160 is mapped."
        ),
    }
    missing_roll_lots = [
        {"lot": lt, "reason": missing_reasons.get(lt, "Not present on Map R-2.")}
        for lt in missing_lots
    ]

    total_ac = round(sum(p["calc_acres_utm"] for p in parcels), 4)
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"])
    sub_accts_parent_ok = [
        k for k, v in sorted(exp["lots"].items())
        if v[0].get("is_sub_acct") and k not in matched_lots and v[0].get("parent_lot") in matched_lots
    ]
    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unlabeled": 0,
        "in_roll_2026_uniq": len(matched_lots),
        "sub_accts_parent_present": len(sub_accts_parent_ok),
        "in_roll_2026_with_sub_parents": len(matched_lots) + len(sub_accts_parent_ok),
        "expected_roll_2026": len(exp_lots),
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
        "total_calc_acres_utm": total_ac,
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
    sc = 0.80
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    recovered_lots = {"128C", "66", "33", "158-1", "32", "14", "103", "159-1", "108", "105", "151-B"}
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in recovered_lots:
            col = (255, 160, 0)       # blue = recovered / relabeled / normalized
        elif p["is_partial"]:
            col = (220, 180, 70)      # teal = multi-part / clipped partial
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = verified 2026 roll match
        else:
            col = (90, 220, 255)      # yellow = extra not in roll
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] if not p["is_partial"] else f"{p['lot_canon']}*"
        cv2.putText(
            blended,
            lbl,
            (cx - 10, cy + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 170),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        blended,
        f"R2 verified: polys={counts['polys']} lbl={counts['labeled']} unlbl=0 multi=0 "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"(+{counts['sub_accts_parent_present']} sub-accts w/ parent) "
        f"area={total_ac:.2f} ac (blue=fixed/recovered, teal=partial)",
        (28, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"unlabeled={counts['unlabeled']} multi={counts['multi_label']} "
        f"area={total_ac:.4f} ac "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"(+{counts['sub_accts_parent_present']} sub-accts w/ parent = "
        f"{counts['in_roll_2026_with_sub_parents']}/{counts['expected_roll_2026']}) "
        f"extra={counts['extra_not_in_roll']} "
        f"missing={missing_lots}"
    )


if __name__ == "__main__":
    main()
