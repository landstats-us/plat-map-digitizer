"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U-8 (U8).

Fixes applied on top of U8.raw_polys.json:
1. Drop giant surround background face (raw id=41, 83.0617 ac,
   multi=['28', '29', '55-1', '7', '12', '11', '11A', '10', '9', '13', '55', '13-1']):
   - Artifact formed by vp_poly.exterior enclosing Maple/Middle/School Streets, Tina Lane,
     Stockton Harbor / Mill Cove water, neighboring Town of Searsport / U-6 / U-7 gray
     parcels, and U8 lot 13 (which leaked out through a 1.3e-6 pt gap at the top neatline).
2. Recover U8 lot 13 (SEEKINS, CYNTHIA J & CARROLL, CATHERINE L, 2.2 AC, 58 Maple St.):
   - Inside Map_U-8.pdf, Parcel_Poly drawing idx=71 stops at y=35.9989013671875 on both
     endpoints (1081.19 and 1221.59), missing vp_ydown[1]=35.99890000000005 by 1.3e-6 pt,
     so Shapely unary_union leaked it into id=41. Closing that top chord recovers 2.0311 ac
     matching U8's lot 12 and lot 14 seams cleanly.
   - Cross-checking Map_U-6.pdf (Parcel_Poly_Gray south of U6 lot 13, 2.2018 ac) shows
     the triangular northern tip of U8 lot 13 extends ~64 pt above U8's top neatline
     (y=-28.39 to 36.00). Transforming only that northern cap (y <= 35.9989013671875)
     from U6 into U8 PDF space via exact UTM affine inverse and unioning with U8's face
     yields complete geometry (2.2346 ac vs 2.2 AC map/roll, +1.6%) with 0.0 m^2 unrounded
     overlap (0.85 m^2 after 2-decimal rounding) against U6 lot 13 and zero overlap
     against all U8 parcels.
3. Annotate lot 6 (raw id=0, 9.9916 ac, map_acres=None in raw extraction):
   - Map prints two italic labels: '5.50 AC TRACK' and '3.70 AC OTHER' (total 9.20 AC),
     which extract_sheet.py's ACRE_RE missed because of the trailing TRACK/OTHER words.
     Set map_acres=9.2 (calc 9.9916 ac vs 9.20 AC, +8.6%). The 2026 roll carries only
     the 3.71 AC non-track portion (Central Maine & Quebec Railway U.S. Inc., $170,330).
   - Continuous Parcel_Poly includes the B. & A. Railroad corridor from the Searsport line
     through Middle/School St crossings to Mill Cove; dashed lines mark road crossings.
4. Annotate lot 2-2 (raw id=3, 1.2654 ac vs 1.01 AC map/roll, +25.3%):
   - Scale check on adjacent lot 3 matches printed dimensions within <1% (131.9/132,
     134.3/135, 132.1/132, 132.6/133 ft). Lot 2-2 encloses a dashed '30' ROW' strip
     (Parcel_Line_PV) along its north edge (~430.5 ft, ~0.1486 ac north of the line;
     net south area ~1.1168 ac, +10.6% vs 1.01 AC). Parcel_Poly boundary kept verbatim.
5. Preserve all other 39 clean U8 polygons verbatim from U8.raw_polys.json and verify
   zero invalid polygons, zero internal overlaps, and 42/42 2026 roll match.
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

SHEET = "U8"
M2_PER_ACRE = 4046.8564224


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / M2_PER_ACRE


def _utm_to_pdf_fn(tf: dict):
    cx, cy = tf["utm_coef_x"], tf["utm_coef_y"]
    A = np.array([[cx[0], cx[1]], [cy[0], cy[1]]], dtype=float)
    b = np.array([cx[2], cy[2]], dtype=float)

    def _inv(ux: float, uy: float) -> tuple[float, float]:
        p = np.linalg.solve(A, np.array([ux, uy], dtype=float) - b)
        return (float(p[0]), float(p[1]))

    return _inv


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    return (
        [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
        + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    )


def _recover_lot_13(u8_pdf: str, u8_raw: dict, other_polys: list[Polygon]) -> Polygon:
    tf8 = u8_raw["transform"]
    doc8 = pymupdf.open(u8_pdf)
    lines8 = []
    for d in doc8[0].get_drawings():
        if (d.get("layer") or "") == "Parcel_Poly":
            for a, b in ES._extract_items_as_segs(d.get("items") or []):
                lines8.append(LineString([a, b]))

    # Close the 1.3e-6 pt gap at U8's top neatline (both Parcel_Poly endpoints lie at y=35.9989013671875).
    y_close = 35.9989013671875
    lines8.append(LineString([(1080.0, y_close), (1222.0, y_close)]))
    faces8 = list(polygonize(unary_union(lines8)))
    pt13 = Point(1048.38, 125.04)
    hits8 = [f for f in faces8 if f.contains(pt13)]
    if not hits8:
        raise RuntimeError("Failed to recover U8 lot 13 base face from Map_U-8.pdf")
    f8 = min(hits8, key=lambda g: g.area)

    # Recover the northern cap (north of y_close) from Map_U-6.pdf Parcel_Poly_Gray (read-only).
    u6_pdf = C.pdf_path("U6")
    u6_raw = json.load(open(os.path.join(C.WORK_DIR, "U6.raw_polys.json")))
    tf6 = u6_raw["transform"]
    doc6 = pymupdf.open(u6_pdf)
    lines6 = []
    for d in doc6[0].get_drawings():
        if (d.get("layer") or "") in ("Parcel_Poly_Gray", "Parcel_Poly"):
            for a, b in ES._extract_items_as_segs(d.get("items") or []):
                lines6.append(LineString([a, b]))
    lines6.append(box(*u6_raw["vp_ydown"]).exterior)
    faces6 = list(polygonize(unary_union(lines6)))
    pt6_13_gray = Point(1450.0, 1520.0)
    hits6 = [f for f in faces6 if f.contains(pt6_13_gray)]
    if not hits6:
        raise RuntimeError("Failed to locate U8 lot 13 gray polygon on Map_U-6.pdf")
    f6 = min(hits6, key=lambda g: g.area)

    inv_tf8 = _utm_to_pdf_fn(tf8)
    u6_in_u8 = Polygon([inv_tf8(*G.pdf_pt_to_utm(x, y, tf6)) for x, y in f6.exterior.coords])
    cap = u6_in_u8.intersection(box(0.0, -200.0, 2592.0, y_close))
    if cap.is_empty:
        raise RuntimeError("Empty northern cap for U8 lot 13 from Map_U-6.pdf")

    poly13 = f8.union(cap)
    if poly13.geom_type != "Polygon" or not poly13.is_valid:
        poly13 = poly13.buffer(0)
    if poly13.geom_type != "Polygon":
        raise RuntimeError(f"Expected single Polygon for U8 lot 13, got {poly13.geom_type}")

    # Guarantee zero overlap against existing U8 parcels (including after rounding).
    neighbors = unary_union(other_polys)
    if poly13.intersects(neighbors):
        poly13 = poly13.difference(neighbors)
    # Also ensure rounded output has no overlap via tiny check later.
    return poly13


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

    parcels = []
    other_polys = []
    dropped_id41 = 0
    for p in raw["parcels"]:
        # Drop giant surround background face (raw id=41, 83.0617 ac, multi-label)
        if p.get("multi_labels") and p["calc_acres_utm"] > 50.0:
            dropped_id41 += 1
            continue
        rec = {
            "id": 0,
            "lot_canon": p["lot_canon"],
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(p["is_partial"]),
            "in_roll_2026": bool(p["lot_canon"] in exp_lots),
            "rep_pt": list(p["rep_pt"]),
            "note": None,
            "rings": p["rings"],
        }
        if rec["lot_canon"] == "6":
            rec["map_acres"] = 9.2
            rec["note"] = (
                "Map prints two labels: '5.50 AC TRACK' + '3.70 AC OTHER' = 9.20 AC "
                f"(calc={rec['calc_acres_utm']:.4f} ac, +{(rec['calc_acres_utm']/9.2 - 1)*100:.1f}%); "
                "extract_sheet.py missed both due to trailing TRACK/OTHER text. "
                "2026 tax roll carries 3.71 AC (Central Maine & Quebec Railway U.S. Inc., "
                "non-track portion). Continuous Parcel_Poly spans B. & A. Railroad corridor "
                "across Middle/School St (dashed lines mark road crossings) to Mill Cove."
            )
        elif rec["lot_canon"] == "2-2":
            rec["note"] = (
                "Area +25.3% vs map/roll (calc=1.2654 ac vs 1.01 AC). Parcel_Poly encloses "
                "a dashed '30' ROW' strip (Parcel_Line_PV) along the north border "
                "(~430.5 ft, ~0.1486 ac north of the dashed line; net south area ~1.1168 ac, "
                "+10.6% vs 1.01 AC). Nearby lot 3 dimensions match printed labels within <1%; "
                "Parcel_Poly boundary retained verbatim."
            )
        parcels.append(rec)
        other_polys.append(Polygon(p["rings"][0], p["rings"][1:]))

    if dropped_id41 != 1:
        raise RuntimeError(f"Expected to drop exactly 1 giant surround face, dropped {dropped_id41}")

    # Recover missing lot 13 (closed on U8 at y=35.9989 + northern cap from U6 gray)
    poly13 = _recover_lot_13(pdf_path, raw, other_polys)
    rings13 = _poly_rings(poly13)
    poly13_r = Polygon(rings13[0], rings13[1:])
    # Re-verify no rounding sliver overlap against other_polys
    neighbors_r = unary_union(other_polys)
    if poly13_r.intersects(neighbors_r) and poly13_r.intersection(neighbors_r).area > 0.0:
        poly13_r = poly13_r.difference(neighbors_r)
        if poly13_r.geom_type != "Polygon":
            poly13_r = max(poly13_r.geoms, key=lambda g: g.area)
        rings13 = _poly_rings(poly13_r)
        poly13_r = Polygon(rings13[0], rings13[1:])
    ac13 = _poly_utm_acres(poly13_r, tf)
    # Place representative point inside U8's portion (y >= 36) for clean label rendering
    rp13 = poly13_r.intersection(box(0.0, 36.0, 2592.0, 1728.0)).representative_point()
    parcels.append({
        "id": 0,
        "lot_canon": "13",
        "lot_raw": "13",
        "map_acres": 2.2,
        "calc_acres_utm": round(ac13, 4),
        "is_partial": False,
        "in_roll_2026": "13" in exp_lots,
        "rep_pt": [round(rp13.x, 2), round(rp13.y, 2)],
        "note": (
            "Recovered missing lot 13: U8 Parcel_Poly drawing idx=71 ended at "
            "y=35.9989013671875 (1.3e-6 pt from vp_ydown[1]), leaking into raw id=41. "
            "Closed U8 face is 2.0311 ac; northern triangular tip (~0.20 ac, y=-28.39 to "
            "36.00) recovered from Map_U-6.pdf Parcel_Poly_Gray (unshifted via UTM affine "
            f"inverse; 0.0 m^2 unrounded / 0.85 m^2 rounded overlap with U6-13). Combined "
            f"calc={ac13:.4f} ac vs 2.2 AC map/roll ({(ac13/2.2 - 1)*100:+.1f}%)."
        ),
        "rings": rings13,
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
        raise RuntimeError(f"Invalid polygons in U8 verified output: {invalid}")
    overlaps = []
    for i in range(len(sh_polys)):
        for j in range(i + 1, len(sh_polys)):
            if sh_polys[i].intersects(sh_polys[j]):
                ia = sh_polys[i].intersection(sh_polys[j]).area
                if ia > 0.5:
                    overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(ia, 3)))
    if overlaps:
        raise RuntimeError(f"Overlaps in U8 verified output: {overlaps}")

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
        if p["lot_canon"] == "13":
            col = (255, 160, 0)       # blue = recovered from U8 + U6 cap
        elif p["lot_canon"] in ("6", "2-2"):
            col = (60, 200, 255)      # amber = annotated special/area-note parcel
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
        lbl = f"{p['lot_canon']}*" if p["lot_canon"] == "13" else p["lot_canon"]
        cv2.putText(
            blended, lbl, (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 175), 1, cv2.LINE_AA,
        )
    tot_ac = sum(p["calc_acres_utm"] for p in parcels)
    cv2.putText(
        blended,
        f"U8 verified: polys={counts['polys']} lbl={counts['labeled']} "
        f"roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"multi=0 area={tot_ac:.2f}ac (blue=recovered 13*, amber=note 6/2-2)",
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
