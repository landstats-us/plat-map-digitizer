"""Verified per-sheet fix script for Prospect, ME Tax Map 5 (M05).

Reads data/prospect/work/M05.raw_polys.json, M05.expected_roll.json, and Map5.pdf
(re-polygonizing strictly from the 'Parcels' vector layer clipped to the Tax Map
viewport) and applies the audited fixes for M05:

1. Recover lot 17 (0.23 AC, Searsport Water & District) from the unlabeled 0.167 AC
   'Parcels' polygon east of Clark Rd linked by the red Parcel_ID_Anno leader line
   [1194.8..1208.6, 980.4..987.0].
2. Fix multi-label polygon 8-2 (['8-2', '17']): keep lot 8-2 only and restore its
   true map_acres from 0.23 (which belonged to 17) to 10.9.
3. Merge hooked strip directly north of 44-1-1 (black Misc_Lines parcel hook at
   [1741.4..1749.1, 505.5..515.7]) into 44-1-1 (2.831 + 1.184 = 4.015 AC vs 3.54 AC roll).
4. Merge the two hooked strips directly north and south of 55 (black Misc_Lines
   parcel hooks at [2080.6..2088.3, 1338.7..1348.9] and [2090.0..2097.7, 1372.2..1382.5])
   into 55 (2.307 + 2.369 + 2.597 = 7.273 AC vs 7.60 AC roll).
5. Merge lot 27 ('(w/ 5-27-3)', 71.145 ac, $0 acct 167, deed B4913P240) into
   lot 27-3 (7.875 ac, 68.3 ac roll acct 168, deed B4913P240) following the
   black Misc_Lines parcel hook at [1829.3..1838.9, 1256.8..1261.9]. Combined
   area = 79.02 ac geo vs 68.3 ac roll (1.157x). clip_merge.py rolls acct 167
   onto 5-27-3 as a secondary account.
6. Document 13-1 (drawn and labeled '13-1 / 0 AC (?)' on Map 5, absent from 2025 roll),
   5-2 ('0 AC (?)' on Map 5, $0 / null-acre roll account), and exempt Clark Cemetery
   cutout (unlabeled, not in roll, excluded).
7. Record the 5 building-only sub-accounts (30-0-98, 30-0-99, 33-0-99, 55-0-99,
   56-1-99) in missing_roll_lots with exact roll details.
"""
from __future__ import annotations

import json
import math
import os
import sys
import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config as C  # noqa: E402
import geo_utils as G  # noqa: E402

SHEET = "M05"

# Exact points inside the recovered/hooked 'Parcels' layer polygons (PDF y-down pt)
LOT_17_PT = (1194.6, 988.5)            # 0.167 AC box east of Clark Rd (red leader from '17')
HOOK_44_1_1_NORTH_PT = (1741.0, 498.7) # 1.184 AC strip hooked to 44-1-1
HOOK_55_NORTH_PT = (2050.2, 1332.8)    # 2.307 AC strip hooked to 55
HOOK_55_SOUTH_PT = (2059.0, 1402.6)    # 2.597 AC strip hooked to 55

MISSING_SUB_ACCOUNT_REASONS = {
    "30-0-98": (
        "Building-only sub-account (map_lot 05-30-00-98, land_value=0, building_value=68580, "
        "total_value=43580, taxacres=null, 192 Clark Rd.) located on parent lot 30; "
        "no separate parcel polygon drawn on Map 5."
    ),
    "30-0-99": (
        "Building-only sub-account (map_lot 05-30-00-99, land_value=0, building_value=135700, "
        "total_value=110700, taxacres=null, 194 Clark Rd.) located on parent lot 30; "
        "no separate parcel polygon drawn on Map 5."
    ),
    "33-0-99": (
        "Building-only sub-account (map_lot 05-33-00-99, land_value=0, building_value=21000, "
        "total_value=21000, taxacres=null, Clark Rd.) located on parent lot 33; "
        "no separate parcel polygon drawn on Map 5."
    ),
    "55-0-99": (
        "Building-only sub-account (map_lot 05-55-00-99, land_value=0, building_value=45440, "
        "total_value=45440, taxacres=null, 45 Clark Rd) located on parent lot 55; "
        "no separate parcel polygon drawn on Map 5."
    ),
    "56-1-99": (
        "Building-only sub-account (map_lot 05-56-01-99, land_value=0, building_value=37140, "
        "total_value=12140, taxacres=null, 29 Clark Rd.) located on parent lot 56-1; "
        "no separate parcel polygon drawn on Map 5."
    ),
}


def _extract_items_as_segs(items):
    out = []
    for it in items:
        kind = it[0]
        if kind == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif kind == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for k in range(1, 9):
                t = k / 8.0
                u = 1.0 - t
                x = (
                    u**3 * pts[0].x
                    + 3 * u**2 * t * pts[1].x
                    + 3 * u * t**2 * pts[2].x
                    + t**3 * pts[3].x
                )
                y = (
                    u**3 * pts[0].y
                    + 3 * u**2 * t * pts[1].y
                    + 3 * u * t**2 * pts[2].y
                    + t**3 * pts[3].y
                )
                if math.hypot(x - prev[0], y - prev[1]) > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif kind == "re":
            r = it[1]
            c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for k in range(4):
                out.append((c[k], c[(k + 1) % 4]))
        elif kind == "qu":
            q = it[1]
            c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
            for k in range(4):
                out.append((c[k], c[(k + 1) % 4]))
    return out


def _polygonize_parcels_layer(pg: pymupdf.Page, vp_ydown: list[float]) -> list[Polygon]:
    vp_poly = box(*vp_ydown)
    clipped = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in _extract_items_as_segs(d.get("items") or []):
            inter = LineString([a, b]).intersection(vp_poly.buffer(1.0))
            if inter.is_empty:
                continue
            for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
                if isinstance(g, LineString) and g.length > 0.02:
                    clipped.append(g)
    clipped.append(vp_poly.exterior)
    return list(polygonize(unary_union(clipped)))


def _find_face(faces: list[Polygon], xy: tuple[float, float]) -> Polygon:
    pt = Point(*xy)
    hits = [f for f in faces if f.contains(pt)]
    if not hits:
        raise RuntimeError(f"No 'Parcels' face contains point {xy}")
    return min(hits, key=lambda f: f.area)


def _utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    return [
        [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
    ] + [
        [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
    ]


def _render_qa(pg: pymupdf.Page, parcels: list[dict], out_path: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    highlighted = {"17", "8-2", "44-1-1", "55", "27", "27-3"}
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in highlighted:
            col = (255, 190, 80)   # light blue-orange border highlight for edited/noted lots
        elif p["in_roll_2025"]:
            col = (110, 210, 110)  # green = verified 2025 roll lot
        elif p["lot_canon"]:
            col = (90, 220, 255)   # yellow = drawn on map, not in 2025 roll (13-1)
        else:
            col = (120, 120, 240)  # red = unlabeled
        cv2.fillPoly(overlay, [pts], col)
        border = (0, 90, 220) if p["lot_canon"] in highlighted else (150, 60, 0)
        thick = 2 if p["lot_canon"] in highlighted else 1
        cv2.polylines(img, [pts], True, border, thick)

    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["lot_canon"]:
            lbl = p["lot_canon"]
            fs = 0.36 if len(lbl) >= 5 else 0.44
            cv2.putText(
                blended, lbl, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 160), 1, cv2.LINE_AA
            )

    # Small legend in empty bottom-right margin of PDF
    cv2.putText(
        blended,
        f"M05 verified: {len(parcels)} polys | roll 112/117 (5 sub-accts)",
        (20, blended.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        blended,
        "Blue outline: fixed/hook-merged/noted (17, 8-2, 44-1-1, 55, 27, 27-3) | Yellow: 13-1 (not in roll)",
        (560, blended.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 60, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(out_path, blended)


def build_verified():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = set(exp["lots"].keys())

    tf = raw["transform"]          # preserved verbatim
    vp_ydown = raw["vp_ydown"]     # preserved verbatim

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    faces = _polygonize_parcels_layer(pg, vp_ydown)

    face_17 = _find_face(faces, LOT_17_PT)
    face_44_1_1_n = _find_face(faces, HOOK_44_1_1_NORTH_PT)
    face_55_n = _find_face(faces, HOOK_55_NORTH_PT)
    face_55_s = _find_face(faces, HOOK_55_SOUTH_PT)

    parcels: list[dict] = []
    for rp in raw["parcels"]:
        lc = rp["lot_canon"]
        lot_raw_val = rp["lot_raw"]
        is_part_val = bool(rp["is_partial"])
        poly = Polygon(rp["rings"][0], rp["rings"][1:])
        map_acres = rp["map_acres"]
        calc_ac = rp["calc_acres_utm"]
        note = ""

        if lc == "27":
            lc = "27-3"
            lot_raw_val = "27 (w/ 5-27-3)"
            is_part_val = True
            map_acres = None
            note = (
                "Labeled '(w/ 5-27-3)' on Map 5; merged into 5-27-3 following Misc_Lines black "
                "parcel hook and shared deed B4913P240 (acct 167 rolled onto 5-27-3 as secondary)."
            )
        elif lc == "8-2":
            # Raw extractor caught '17' and '0.23 AC' inside 8-2 due to callout placement
            map_acres = 10.9
            note = (
                "Fixed multi-label ['8-2', '17']: separated leader-line callout lot 17 "
                "and restored map_acres from 0.23 to 10.9 (matching roll 10.9 AC)."
            )
        elif lc == "44-1-1":
            old_ac = calc_ac
            base_face = _find_face(faces, tuple(rp["rep_pt"]))
            merged = G.clean_polygonal(unary_union([base_face, face_44_1_1_n]))
            assert isinstance(merged, Polygon), f"Expected single Polygon for 44-1-1, got {type(merged)}"
            poly = merged
            calc_ac = round(_utm_acres(poly, tf), 4)
            note = (
                f"Merged north hooked strip (1.184 AC, Misc_Lines parcel hook) into 44-1-1: "
                f"calc_acres_utm {old_ac:.3f} -> {calc_ac:.3f} AC (vs 3.54 AC map/roll)."
            )
        elif lc == "55":
            old_ac = calc_ac
            base_face = _find_face(faces, tuple(rp["rep_pt"]))
            merged = G.clean_polygonal(unary_union([base_face, face_55_n, face_55_s]))
            assert isinstance(merged, Polygon), f"Expected single Polygon for 55, got {type(merged)}"
            poly = merged
            calc_ac = round(_utm_acres(poly, tf), 4)
            note = (
                f"Merged north (2.307 AC) and south (2.597 AC) hooked strips (2 Misc_Lines "
                f"parcel hooks) into 55: calc_acres_utm {old_ac:.3f} -> {calc_ac:.3f} AC "
                f"(vs 7.60 AC map/roll)."
            )
        elif lc == "27-3":
            note = (
                "Merged with hooked lot 27 ('w/ 5-27-3', shared deed B4913P240; acct 167 "
                "secondary): combined 78.957 ac UTM / 79.020 ac geo vs 68.3 AC roll (1.157x)."
            )
        elif lc == "13-1":
            note = (
                "Drawn and labeled '13-1 / 0 AC (?)' on Map 5 (along Halfmoon Stream); "
                "no corresponding account in 2025 commitment roll."
            )
        elif lc == "5-2":
            note = (
                "Labeled '5-2 / 0 AC (?)' on Map 5; matches 2025 roll account 564 "
                "(taxacres=null, total_value=0)."
            )
        elif lc == "36":
            note = "Labeled '4.50 AC (?)' on Map 5; drawn area is ~2.015 AC (map uncertainty marker)."
        elif lc == "9":
            note = "Labeled '43.0 AC (?)' on Map 5; drawn area is ~71.804 AC (map uncertainty marker)."
        elif lc == "52-1":
            note = "Labeled '3.00 AC (?)' on Map 5; drawn area is ~1.853 AC (map uncertainty marker)."
        elif lc == "37":
            note = "Adjacent unlabeled Clark Cemetery cutout (1.014 AC, exempt, not in roll) excluded."

        rpt = poly.representative_point()
        parcels.append({
            "id": len(parcels),
            "lot_canon": lc,
            "lot_raw": lot_raw_val,
            "map_acres": map_acres,
            "calc_acres_utm": round(float(calc_ac), 4),
            "is_partial": is_part_val,
            "in_roll_2025": bool(lc and lc in exp_lots),
            "rep_pt": [round(rpt.x, 2), round(rpt.y, 2)],
            "rings": _poly_to_rings(poly),
            "note": note,
        })

    # Recover lot 17 from unlabeled 'Parcels' face east of Clark Rd
    rp17 = face_17.representative_point()
    ac17 = round(_utm_acres(face_17, tf), 4)
    parcels.append({
        "id": len(parcels),
        "lot_canon": "17",
        "lot_raw": "17",
        "map_acres": 0.23,
        "calc_acres_utm": ac17,
        "is_partial": False,
        "in_roll_2025": "17" in exp_lots,
        "rep_pt": [round(rp17.x, 2), round(rp17.y, 2)],
        "rings": _poly_to_rings(face_17),
        "note": (
            "Recovered from unlabeled 0.167 AC 'Parcels' polygon east of Clark Rd linked "
            "via red Parcel_ID_Anno leader line from '17' (Searsport Water & District, "
            "map/roll 0.23 AC)."
        ),
    })

    # Validate geometry integrity: valid, no duplicate non-partial lot_canon, no significant overlaps
    lot_seen = set()
    geoms = []
    for p in parcels:
        lc = p["lot_canon"]
        if not p["is_partial"]:
            if lc in lot_seen:
                raise AssertionError(f"Duplicate lot_canon: {lc}")
            lot_seen.add(lc)
        g = Polygon(p["rings"][0], p["rings"][1:])
        assert g.is_valid and g.area > 0, f"Invalid polygon for {lc}: {g.is_valid}"
        geoms.append((lc, g))

    max_overlap_pt2 = 0.0
    for i in range(len(geoms)):
        la, ga = geoms[i]
        for j in range(i + 1, len(geoms)):
            lb, gb = geoms[j]
            if ga.intersects(gb):
                oa = ga.intersection(gb).area
                if oa > max_overlap_pt2:
                    max_overlap_pt2 = oa
                if oa > 1.0:
                    raise AssertionError(f"Significant overlap {oa:.2f} pt^2 between {la} and {lb}")

    present_roll = {p["lot_canon"] for p in parcels if p["in_roll_2025"]}
    missing_lots = sorted(exp_lots - present_roll)
    missing_roll_lots = []
    for lot in missing_lots:
        if lot == "27":
            reason = (
                "Merged into 5-27-3 (black Misc_Lines hook, '(w/ 5-27-3)', shared deed "
                "B4913P240; acct 167 attached as secondary in clip_merge.py)."
            )
        else:
            reason = MISSING_SUB_ACCOUNT_REASONS.get(lot, "Missing from map")
        missing_roll_lots.append({"lot": lot, "reason": reason})

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(present_roll),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2025"]),
        "multi_label": 0,
    }

    verified = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": counts,
    }

    with open(out_path, "w") as f:
        json.dump(verified, f, indent=2)

    _render_qa(pg, parcels, qa_path)
    print(f"M05 verified: {counts} | max_overlap_pt2={max_overlap_pt2:.4f}")
    print(f"Missing roll lots ({len(missing_roll_lots)}): {[m['lot'] for m in missing_roll_lots]}")


if __name__ == "__main__":
    build_verified()
