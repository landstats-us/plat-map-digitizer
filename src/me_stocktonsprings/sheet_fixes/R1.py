"""Reproducible verification and fix script for Stockton Springs, ME Tax Map R-1 (R1).

Fixes applied on top of R1.raw_polys.json (re-reading Map_R-1.pdf for dropped face 19):
1. Drop raw poly 176 (1607.6913 ac): outer viewport/road-ROW/gray-sheet background frame
   created by polygonizing Parcel_Poly with the viewport border. Contained 24 neighbor
   (R-2/R-3) labels including a duplicate '36A' from R-2; true R1 lot 36A is raw poly 57.
2. Drop raw poly 25 (0.0532 ac): 0.49-pt-thick digitization sliver hidden inside the north
   boundary stroke of lot 128-1.
3. Resolve multi-label conflict on lot 119 (raw poly 56, multi=['119', '117']) and recover
   lot 117 from unlabeled raw poly 64 (0.4995 ac):
   - ArcGIS placed '117' and '.50 AC' inside lot 119 with a Parcel_Lot_Anno leader arrow
     pointing into raw poly 64 (exact match to roll R1-117, 0.5 ac, -0.1%).
4. Resolve multi-label conflict on lot 24 (raw poly 144, multi=['24', '25']) and recover
   lot 25 from unlabeled raw poly 146 (0.0496 ac):
   - ArcGIS placed '25' inside lot 24 and '.04 AC' in the road with Parcel_Lot_Anno /
     Parcel_Acre_Anno leader arrows pointing into raw poly 146 (exact match to roll R1-25,
     0.04 ac, +24.0%).
5. Recover the three CMP-corridor-split hooked parcels (explicit Parcel_Line_CH Z-hooks):
   - p/o 120-1: relabel raw poly 20 (7.1732 ac) -> '120-1' (is_partial=True). Combined with
     main #27 (6.2755 ac) = 13.4487 ac vs 13.50 AC map/roll (-0.4%).
   - p/o 120: recover dropped 62.0224-ac west body directly from Parcel_Poly in Map_R-1.pdf
     (extract_sheet.py dropped it as >25 ac unlabeled) -> '120' (is_partial=True). Combined
     with main #28 (7.7056 ac) = 69.7280 ac vs 70.60 AC map/roll (-1.2%).
   - p/o 120A: relabel raw poly 33 (1.4638 ac) -> '120A' (is_partial=True). Combined with
     main #29 (3.1612 ac) = 4.6250 ac vs 5.00 AC map/roll (-7.5%).
6. Keep unlabeled raw poly 121 (0.4269 ac, ~72'x300' strip between lots 8C, 9, and 7 north
   of Old County Rd) with lot_canon=None and an audit note: no label, no Z-hook, no missing
   roll account, and surrounding lots already match roll acreages closely.
7. Fix map_acres where Parcel_Acre_Anno arrows pointed outside the polygon or '1.00 AC'
   wrapped across two spans:
   - 31: 0.2 -> 3.0 ('.20 AC' belongs to lot 65 via leader arrow; 31 prints '3.00 AC')
   - 65: None -> 0.2, 30: None -> 1.0, 40: None -> 1.0, 41: None -> 0.9,
     50: None -> 0.5, 134: None -> 0.8, 17: None -> 1.0, 100: None -> 1.0.
8. Annotate parent lot 30 for sub-account R1-30-ON (Woods, Roberta, 7 Blanket Lane,
   $2,760, taxacres=None), legacy Parcel_Line_CH hook between separate lots 82/82-1,
   CMP corridor 139 (6.93 AC map vs 19.8 ac town-wide/multi-sheet roll), and all >25%
   verified area discrepancies.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import geo_utils as G

SHEET = "R1"
DROP_RAW_IDS = {25, 176}
HOOKED_WEST_120_PT = (1940.3, 641.7)


def _polygonize_parcel_poly(pdf_path: str, vp_ydown: list[float]) -> list[Polygon]:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    vp_poly = box(*vp_ydown)

    lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcel_Poly":
            continue
        for a, b in ES._extract_items_as_segs(d.get("items") or []):
            lines.append(LineString([a, b]))

    clipped = []
    vp_buf = vp_poly.buffer(1.0)
    for ls in lines:
        inter = ls.intersection(vp_buf)
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)

    noded = unary_union(clipped)
    return [p for p in polygonize(noded) if not p.is_empty and p.area >= 20.0]


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    return (
        [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
        + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    )


def _find_face_containing(faces: list[Polygon], x: float, y: float) -> Polygon:
    pt = Point(x, y)
    hits = [f for f in faces if f.contains(pt)]
    if not hits:
        raise RuntimeError(f"No polygonized Parcel_Poly face contains ({x}, {y})")
    return min(hits, key=lambda g: g.area)


def _sort_key(p: dict):
    lc = p["lot_canon"]
    if lc is None:
        return (1, [], 2, p["rep_pt"][1], p["rep_pt"][0])
    parts = []
    for seg in lc.split("-"):
        i = 0
        while i < len(seg) and seg[i].isdigit():
            i += 1
        if i > 0:
            parts.append((0, int(seg[:i]), seg[i:]))
        else:
            parts.append((1, 0, seg))
    return (0, parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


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

    # Map-printed acreage fixes (leader-arrowed Parcel_Acre_Anno labels & wrapped '1.00 / AC' spans)
    map_acres_overrides = {
        "17": 1.0,   # wrapped across two text spans ('1.00' + 'AC')
        "30": 1.0,   # Parcel_Acre_Anno leader arrow
        "31": 3.0,   # raw grabbed neighbor 65's '.20 AC'; 31 prints '3.00 AC' inside
        "40": 1.0,   # Parcel_Acre_Anno leader arrow
        "41": 0.9,   # Parcel_Acre_Anno leader arrow
        "50": 0.5,   # Parcel_Acre_Anno leader arrow
        "65": 0.2,   # Parcel_Acre_Anno leader arrow inside lot 31
        "100": 1.0,  # wrapped across two text spans ('1.00' + 'AC')
        "134": 0.8,  # '.80 AC' printed just west of dashed line
    }

    # Verify dropped raw IDs match expectations before skipping
    raw_by_id = {p["id"]: p for p in raw["parcels"]}
    assert raw_by_id[176]["calc_acres_utm"] > 1000.0, "Unexpected raw id 176"
    assert raw_by_id[25]["calc_acres_utm"] < 0.1 and raw_by_id[25]["lot_canon"] is None, "Unexpected raw id 25"

    parcels: list[dict] = []
    recovered_raw_ids: set[int] = set()

    for p in raw["parcels"]:
        rid = p["id"]
        if rid in DROP_RAW_IDS:
            continue

        lot_canon = p["lot_canon"].upper() if p["lot_canon"] else None
        lot_raw = p["lot_raw"]
        map_acres = p["map_acres"]
        is_partial = bool(p["is_partial"])
        note = None

        if rid == 56:
            # Lot 119: strip spurious '117' label
            assert lot_canon == "119"
            note = (
                "Cleared false multi-label ['119', '117']: '117' and '.50 AC' sit inside "
                "lot 119 with a Parcel_Lot_Anno leader arrow into raw poly 64 (0.4995 ac). "
                "Lot 119 itself is 16.6665 ac vs 15.70 AC map / 15.71 ac roll (+6.2%)."
            )
        elif rid == 64:
            # Unlabeled raw poly 64 -> lot 117
            lot_canon = "117"
            lot_raw = "117"
            map_acres = 0.5
            recovered_raw_ids.add(rid)
            note = (
                "Assigned unlabeled raw poly 64 to lot 117 via Parcel_Lot_Anno leader arrow "
                "from '117' / '.50 AC' inside lot 119 (calc 0.4995 ac vs 0.50 AC map/roll, "
                "-0.1%; Town of Stockton Springs)."
            )
        elif rid == 144:
            # Lot 24: strip spurious '25' label
            assert lot_canon == "24"
            note = (
                "Cleared false multi-label ['24', '25']: '25' sits inside lot 24 with a "
                "Parcel_Lot_Anno leader arrow into raw poly 146 (0.0496 ac). Area mismatch: "
                "calc 14.1291 ac vs 7.70 AC map/roll (+83.5%); visually complete single "
                "polygon with no internal divider lines — assessor map/roll acreage understated."
            )
        elif rid == 146:
            # Unlabeled raw poly 146 -> lot 25
            lot_canon = "25"
            lot_raw = "25"
            map_acres = 0.04
            recovered_raw_ids.add(rid)
            note = (
                "Assigned unlabeled raw poly 146 to lot 25 via Parcel_Lot_Anno and "
                "Parcel_Acre_Anno leader arrows from '25' / '.04 AC' (calc 0.0496 ac vs "
                "0.04 AC map/roll, +24.0%; Town of Stockton Springs, Sorey Rd)."
            )
        elif rid == 20:
            # Unlabeled raw poly 20 -> hooked west portion of lot 120-1
            lot_canon = "120-1"
            lot_raw = "p/o 120-1 (hooked)"
            map_acres = None
            is_partial = True
            recovered_raw_ids.add(rid)
            note = (
                "Assigned unlabeled raw poly 20 (7.1732 ac) west of CMP corridor 139 to "
                "lot 120-1 via explicit Parcel_Line_CH Z-hook. Combined with east body "
                "(6.2755 ac) = 13.4487 ac vs 13.50 AC map/roll (-0.4%)."
            )
        elif rid == 33:
            # Unlabeled raw poly 33 -> hooked west portion of lot 120A
            lot_canon = "120A"
            lot_raw = "p/o 120A (hooked)"
            map_acres = None
            is_partial = True
            recovered_raw_ids.add(rid)
            note = (
                "Assigned unlabeled raw poly 33 (1.4638 ac) west of CMP corridor 139 to "
                "lot 120A via explicit Parcel_Line_CH Z-hook. Combined with east body "
                "(3.1612 ac) = 4.6250 ac vs 5.00 AC map/roll (-7.5%)."
            )
        elif rid == 121:
            # Kept unlabeled orphan strip between 8C, 9, and 7
            lot_canon = None
            lot_raw = None
            map_acres = None
            note = (
                "Kept unlabeled (~72'x300', 0.4269 ac) strip between lots 8C, 9, and 7 north "
                "of Old County Rd: bounded by solid Parcel_Poly lines with no lot label, no "
                "acreage label, no Z-hook, and no missing roll account. Adjacent lots 8C "
                "(2.1463 vs 2.14 ac), 9 (1.2650 vs 1.30 ac), 7 (1.5590 vs 1.70 ac), and 10 "
                "(8.6951 vs 8.50 ac) already match roll acreages closely."
            )

        if lot_canon in map_acres_overrides and not is_partial:
            map_acres = map_acres_overrides[lot_canon]

        parcels.append({
            "id": 0,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": is_partial,
            "in_roll_2026": bool(lot_canon and lot_canon in exp_lot_keys),
            "rep_pt": list(p["rep_pt"]),
            "note": note,
            "rings": p["rings"],
        })

    # Recover dropped 62.0224-ac west body of lot 120 directly from Map_R-1.pdf Parcel_Poly
    faces = _polygonize_parcel_poly(pdf_path, vp_ydown)
    p120_west = _find_face_containing(faces, *HOOKED_WEST_120_PT)
    p120_west_ac = _poly_utm_acres(p120_west, tf)
    assert 58.0 <= p120_west_ac <= 66.0, f"Unexpected p/o 120 west area: {p120_west_ac:.4f}"
    p120_west_rp = p120_west.representative_point()
    parcels.append({
        "id": 0,
        "lot_canon": "120",
        "lot_raw": "p/o 120 (hooked)",
        "map_acres": None,
        "calc_acres_utm": round(p120_west_ac, 4),
        "is_partial": True,
        "in_roll_2026": "120" in exp_lot_keys,
        "rep_pt": [round(p120_west_rp.x, 2), round(p120_west_rp.y, 2)],
        "note": (
            f"Recovered unlabeled west body ({p120_west_ac:.4f} ac) directly from Parcel_Poly "
            "in Map_R-1.pdf (extract_sheet.py dropped it as >25 ac unlabeled). Linked across "
            "CMP corridor 139 to east body lot 120 (7.7056 ac) by explicit Parcel_Line_CH "
            f"Z-hook; combined = {7.7056 + p120_west_ac:.4f} ac vs 70.60 AC map/roll "
            f"({((7.7056 + p120_west_ac) / 70.6 - 1) * 100:+.1f}%)."
        ),
        "rings": _poly_rings(p120_west),
    })

    # Audit notes for main hooked lots, sub-account parent, map_acres fixes, and >25% diffs
    audit_notes = {
        "17": "Populated map_acres=1.0 (PDF wrapped '1.00' / 'AC' across two text spans); calc 1.0276 ac (+2.8%).",
        "30": (
            "Populated map_acres=1.0 via Parcel_Acre_Anno leader arrow (calc 0.9546 ac, -4.5%). "
            "Parent parcel of sub-account R1-30-ON (Woods, Roberta, 7 Blanket Lane, $2,760, taxacres=None)."
        ),
        "31": (
            "Fixed map_acres 0.2 -> 3.0 (raw grabbed neighbor lot 65's '.20 AC' label; lot 31 "
            "prints '3.00 AC' inside polygon). Calc 3.1644 ac vs 3.00 AC (+5.5%)."
        ),
        "31-1": (
            "Area mismatch: calc 3.8125 ac vs 10.00 AC map/roll (-61.9%). Visually complete "
            "polygon bounded by 31A, 31, 43, and railroad ROW — map/roll acreage overstated."
        ),
        "32": "Area mismatch: calc 52.1399 ac vs 41.24 AC map/roll (+26.4%). Visually complete polygon.",
        "34B": "Area mismatch: calc 18.6730 ac vs 13.50 AC map/roll (+38.3%). Visually complete polygon.",
        "34C": "Area mismatch: calc 2.0993 ac vs 3.00 AC map/roll (-30.0%). Visually complete polygon.",
        "36B": "Area mismatch: calc 3.1021 ac vs 4.93 AC map/roll (-37.1%). Visually complete polygon.",
        "37": "Area mismatch: calc 35.5218 ac vs 51.00 AC map/roll (-30.3%). Visually complete polygon.",
        "40": (
            "Populated map_acres=1.0 via Parcel_Acre_Anno leader arrow. Area mismatch: calc "
            "0.6180 ac vs 1.00 AC map/roll (-38.2%). Visually complete narrow wedge."
        ),
        "41": "Populated map_acres=0.9 via Parcel_Acre_Anno leader arrow; calc 0.8287 ac (-7.9%).",
        "47": "Area mismatch: calc 0.6570 ac vs 0.50 AC map/roll (+31.4%). Visually complete polygon.",
        "48": "Area mismatch: calc 2.1611 ac vs 1.70 AC map/roll (+27.1%). Visually complete polygon.",
        "50": "Populated map_acres=0.5 via Parcel_Acre_Anno leader arrow; calc 0.4721 ac (-5.6%).",
        "56": "Area mismatch: calc 1.4155 ac vs 2.00 AC map/roll (-29.2%). Visually complete polygon.",
        "57": "Area mismatch: calc 2.1949 ac vs 1.50 AC map/roll (+46.3%). Visually complete polygon.",
        "65": "Populated map_acres=0.2 via Parcel_Acre_Anno leader arrow inside lot 31; calc 0.1759 ac (-12.1%).",
        "82": (
            "Calc 1.1345 ac vs 1.06 AC map/roll (+7.0%). Legacy Parcel_Line_CH hook connects "
            "toward lot 82-1 (same owner EJG ENTERPRISES LLC), but 82 and 82-1 are separate "
            "2026 roll accounts and kept separate."
        ),
        "82-1": (
            "Area mismatch: calc 0.5309 ac vs 0.41 AC map/roll (+29.5%). Visually complete "
            "triangle; legacy Parcel_Line_CH hook toward lot 82 (separate 2026 roll accounts)."
        ),
        "100": "Populated map_acres=1.0 (PDF wrapped '1.00' / 'AC' across two text spans); calc 1.2141 ac (+21.4%).",
        "120": (
            f"East body (7.7056 ac) linked across CMP corridor 139 by Parcel_Line_CH Z-hook "
            f"to recovered west body ({p120_west_ac:.4f} ac); combined = "
            f"{7.7056 + p120_west_ac:.4f} ac vs 70.60 AC map/roll "
            f"({((7.7056 + p120_west_ac) / 70.6 - 1) * 100:+.1f}%)."
        ),
        "120-1": (
            "East body (6.2755 ac) linked across CMP corridor 139 by Parcel_Line_CH Z-hook "
            "to west body (7.1732 ac); combined = 13.4487 ac vs 13.50 AC map/roll (-0.4%)."
        ),
        "120A": (
            "East body (3.1612 ac) linked across CMP corridor 139 by Parcel_Line_CH Z-hook "
            "to west body (1.4638 ac); combined = 4.6250 ac vs 5.00 AC map/roll (-7.5%)."
        ),
        "126": "Area mismatch: calc 11.7790 ac vs 6.62 AC map/roll (+77.9%). Visually complete polygon.",
        "134": "Populated map_acres=0.8 (printed just west of dashed line); calc 0.6829 ac (-14.6%).",
        "137B": "Area mismatch: calc 1.6113 ac vs 2.20 AC map/roll (-26.8%). Visually complete polygon.",
        "139": (
            "CMP corridor matches map label (6.9090 ac vs 6.93 AC, -0.3%); 2026 roll taxacres "
            "is 19.8 ac (-65.1%), likely spanning beyond Sheet R1."
        ),
    }

    for p in parcels:
        if p["note"] is None and not p["is_partial"] and p["lot_canon"] in audit_notes:
            p["note"] = audit_notes[p["lot_canon"]]

    # Deterministic sort and sequential ID assignment
    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    # Strict validation: valid polygons and zero significant internal overlaps
    shapely_polys = []
    invalid = []
    for p in parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        if not g.is_valid:
            invalid.append((p["id"], p["lot_raw"]))
        shapely_polys.append(g)
    if invalid:
        raise RuntimeError(f"Invalid polygons in R1 verified output: {invalid}")

    overlaps = []
    for i in range(len(shapely_polys)):
        for j in range(i + 1, len(shapely_polys)):
            if shapely_polys[i].intersects(shapely_polys[j]):
                ia = shapely_polys[i].intersection(shapely_polys[j]).area
                if ia > 1.0:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 2)))
    if overlaps:
        raise RuntimeError(f"Unexpected polygon overlaps in R1 verified output: {overlaps}")

    # Verify roll 2026 coverage (non-sub-accounts directly; sub-accounts via parent polygon)
    matched_lots = {p["lot_canon"] for p in parcels if p["lot_canon"] and p["in_roll_2026"]}
    missing_direct = sorted(exp_lot_keys - matched_lots)
    sub_matched = []
    missing_roll_lots = []
    for lt in missing_direct:
        recs = exp_lots[lt]
        if all(r.get("is_sub_acct") for r in recs):
            parent = recs[0]["parent_lot"].upper()
            if parent in matched_lots:
                sub_matched.append(lt)
                missing_roll_lots.append({
                    "lot": lt,
                    "reason": (
                        f"Sub-account ({recs[0]['map_lot_raw']}, acct {recs[0]['account']}, "
                        f"{recs[0]['owner']}, situs {recs[0]['situs_addr']}, "
                        f"total_value=${recs[0]['total_value']:,}, taxacres={recs[0]['taxacres']}) "
                        f"on parent lot {parent}, which exists as a verified polygon."
                    ),
                })
                continue
        missing_roll_lots.append({"lot": lt, "reason": "Not mapped on Sheet R1."})

    # Verify no unexpected >25% combined-lot discrepancies are unannotated
    by_lot: dict[str, list[dict]] = {}
    for p in parcels:
        if p["lot_canon"]:
            by_lot.setdefault(p["lot_canon"], []).append(p)
    unnoted_diffs = []
    for lt, grp in sorted(by_lot.items()):
        calc_sum = sum(x["calc_acres_utm"] for x in grp)
        ma = next((x["map_acres"] for x in grp if x["map_acres"] is not None), None)
        ta_vals = [r["taxacres"] for r in exp_lots.get(lt, []) if r.get("taxacres") is not None]
        ta = sum(ta_vals) if ta_vals else None
        flag_m = ma and ma > 0 and abs(calc_sum / ma - 1.0) > 0.25
        flag_t = ta and ta > 0 and abs(calc_sum / ta - 1.0) > 0.25
        if (flag_m or flag_t) and not any(x["note"] for x in grp):
            unnoted_diffs.append((lt, round(calc_sum, 4), ma, ta))

    total_area_ac = sum(p["calc_acres_utm"] for p in parcels)
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2026"])
    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "unique_lots": len(by_lot),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "in_roll_2026_direct": len(matched_lots),
        "in_roll_2026_sub_via_parent": len(sub_matched),
        "in_roll_2026_total": len(matched_lots) + len(sub_matched),
        "expected_roll_2026": len(exp_lot_keys),
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
        "total_calc_acres_utm": round(total_area_ac, 4),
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
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    recovered_tags = {
        "117",
        "25",
        "p/o 120 (hooked)",
        "p/o 120-1 (hooked)",
        "p/o 120A (hooked)",
    }
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_raw"] in recovered_tags:
            col = (255, 160, 0)       # blue = recovered / hooked assignment
        elif p["lot_canon"] is None:
            col = (110, 110, 240)     # red = unlabeled orphan strip (#121)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)     # green = verified 2026 roll match
        else:
            col = (90, 220, 255)      # yellow = extra not in roll
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["lot_canon"] is None:
            lbl = "UNLBL"
        elif p["is_partial"]:
            lbl = f"{p['lot_canon']}*"
        else:
            lbl = p["lot_canon"]
        cv2.putText(
            blended,
            lbl,
            (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 170),
            1,
            cv2.LINE_AA,
        )

    banner = (
        f"R1 verified: polys={counts['polys']} labeled={counts['labeled']} "
        f"unlbl={counts['unlabeled']} uniq={counts['unique_lots']} "
        f"roll26={counts['in_roll_2026_total']}/{counts['expected_roll_2026']} "
        f"({counts['in_roll_2026_direct']} direct + {counts['in_roll_2026_sub_via_parent']} sub) "
        f"area={counts['total_calc_acres_utm']:.2f} ac "
        f"(blue=recovered/hooked, red=unlabeled #121)"
    )
    cv2.putText(blended, banner, (24, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 120), 2, cv2.LINE_AA)
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"uniq={counts['unique_lots']} unlbl={counts['unlabeled']} "
        f"roll26={counts['in_roll_2026_total']}/{counts['expected_roll_2026']} "
        f"({counts['in_roll_2026_direct']} direct + {counts['in_roll_2026_sub_via_parent']} sub) "
        f"area={counts['total_calc_acres_utm']:.4f} ac extra={counts['extra_not_in_roll']} "
        f"multi={counts['multi_label']} unnoted_diffs={unnoted_diffs}"
    )


if __name__ == "__main__":
    main()
