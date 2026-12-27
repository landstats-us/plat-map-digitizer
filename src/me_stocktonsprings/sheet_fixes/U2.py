"""Reproducible verification and fix script for Stockton Springs, ME Tax Map U-2 (U2).

Fixes applied on top of U2.raw_polys.json:
1. Drop the false viewport/water/neighbor-sheet surround polygon (raw poly id=36,
   124.2429 ac, multi=['9', '1', '7', '17', '16', '28', '29', '14']), which
   extract_sheet.py created by adding vp_poly.exterior around the Penobscot River
   and adjacent gray Map U-1 parcels along the top margin.
2. Split multi-label raw poly id=29 (multi=['29', '30'], 1.0607 ac) along the two
   collinear dashed 'Parcel_Line_OP' boundaries of MOSSY ROCK ROAD (~19.3 ft wide,
   32 dashes per line, fit max residual <=0.13 pt). Exclude the 0.1319-ac road strip:
   - Lot 29: 0.3506 ac (map .50 AC / roll 0.40 ac, -12.4% vs roll; west frontage 54.1 ft vs 55').
   - Lot 30: 0.5783 ac (map/roll 0.50 AC, +15.7%; west frontage 78.3 ft vs 80').
3. Split multi-label raw poly id=35 (multi=['31', '32'], 1.2800 ac) along the two
   collinear dashed 'Parcel_Line_OP' boundaries of SEABAR (~18.9 ft wide, labeled 20',
   35/34 dashes per line, fit max residual <=0.13 pt). Exclude the 0.1467-ac road strip:
   - Lot 31: 0.5696 ac (map/roll 0.50 AC, +13.9%; west frontage 76.7 ft vs 80').
   - Lot 32: 0.5636 ac (map/roll 0.50 AC, +12.7%; west frontage 76.0 ft vs 80').
4. Preserve all other 34 clean Parcel_Poly polygons verbatim, verify zero invalid
   polygons and zero overlaps, and add concise audit notes on all >25% area
   discrepancies (lots 4, 8, 9, 10, 12, 17, 20, 27, 29).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import geo_utils as G

SHEET = "U2"
SURROUND_ACRE_THRESHOLD = 50.0


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    return (
        [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
        + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    )


def _fit_dashed_op_lines(pdf_path: str, target_poly: Polygon, y_centers: list[float]) -> list[LineString]:
    """Fit collinear dashed Parcel_Line_OP road-edge lines intersecting target_poly."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    buf = target_poly.buffer(2.0)
    groups: list[list[tuple[tuple[float, float], tuple[float, float]]]] = [[] for _ in y_centers]
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcel_Line_OP":
            continue
        for a, b in ES._extract_items_as_segs(d.get("items") or []):
            if not LineString([a, b]).intersects(buf):
                continue
            my = (a[1] + b[1]) / 2.0
            idx = min(range(len(y_centers)), key=lambda i: abs(my - y_centers[i]))
            if abs(my - y_centers[idx]) < 5.0:
                groups[idx].append((a, b))

    cutters = []
    minx, _, maxx, _ = target_poly.bounds
    for grp, yc in zip(groups, y_centers):
        if len(grp) < 10:
            raise RuntimeError(f"Too few OP dash segments near y={yc}: found {len(grp)}")
        pts = np.array([pt for ab in grp for pt in ab], dtype=float)
        m, c = np.polyfit(pts[:, 0], pts[:, 1], 1)
        resid = float(np.max(np.abs(pts[:, 1] - (m * pts[:, 0] + c))))
        if resid > 0.35:
            raise RuntimeError(f"Non-collinear OP dash fit near y={yc}: max_resid={resid:.3f} pt")
        x0, x1 = minx - 20.0, maxx + 20.0
        cutters.append(LineString([(x0, m * x0 + c), (x1, m * x1 + c)]))
    return cutters


def _split_by_road_edges(poly: Polygon, cutters: list[LineString]) -> tuple[Polygon, Polygon, Polygon]:
    """Split a merged 2-lot polygon by 2 parallel road-edge lines into (north, road, south)."""
    noded = unary_union([poly.boundary] + cutters)
    faces = [
        f for f in polygonize(noded)
        if not f.is_empty and f.area > 1.0 and poly.buffer(0.1).contains(f.representative_point())
    ]
    if len(faces) != 3:
        raise RuntimeError(f"Expected 3 faces (north, road, south), got {len(faces)}")
    faces.sort(key=lambda g: g.representative_point().y)
    return faces[0], faces[1], faces[2]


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
        "4": (
            "Area mismatch: calc 1.1517 ac vs map/roll 0.90 AC (+28.0%). Visually complete "
            "polygon (310' US Rte 1 frontage, Sandy Point Congregational Church, $0 exempt)."
        ),
        "8": (
            "Area mismatch: calc 0.1374 ac vs map/roll 0.10 AC (+37.4%). Visually complete "
            "triangle (182'x190') west of Sandy Point Rd; small-lot rounding variance."
        ),
        "9": (
            "Area mismatch: calc 0.7328 ac vs map/roll 0.40 AC (+83.2%). Visually complete "
            "parcel (American Legion Post 157, $0 exempt); historical acreage discrepancy."
        ),
        "10": (
            "Area mismatch: calc 1.6908 ac vs map/roll 2.94 AC (-42.5%). Visually complete "
            "parcel (Town of Stockton Springs, $0 exempt); historical acreage discrepancy."
        ),
        "12": (
            "Area mismatch: calc 2.7762 ac vs map/roll 2.00 AC (+38.8%). Visually complete "
            "Parcel_Poly spanning US Rte 1 (85' printed) across the B&A Railroad ROW to "
            "lot 16A (consistent with 16A/16/16C/16C-1 keeping railroad ROW in Parcel_Poly)."
        ),
        "17": (
            "Area mismatch: calc 0.3961 ac vs map/roll 0.30 AC (+32.0%). Visually complete "
            "trapezoid matching printed dimensions (96.5'/160.75' x 130' ~ 0.384 ac)."
        ),
        "20": (
            "Area mismatch: calc 0.1304 ac vs map/roll 0.10 AC (+30.4%). Visually complete "
            "waterfront lot north of Perkins Rd; small-lot rounding variance."
        ),
        "27": (
            "Area mismatch: calc 0.1686 ac vs map/roll 0.13 AC (+29.7%). Visually complete "
            "lot matching printed dimensions (66'/70' x 95.6' ~ 0.149 ac)."
        ),
    }

    dropped_surround = []
    split_lots: set[str] = set()
    parcels = []

    for p in raw["parcels"]:
        if p["calc_acres_utm"] >= SURROUND_ACRE_THRESHOLD and p.get("multi_labels"):
            dropped_surround.append((p["id"], p["calc_acres_utm"], p["multi_labels"]))
            continue

        ml = p.get("multi_labels")
        if ml and set(ml) == {"29", "30"}:
            merged = Polygon(p["rings"][0], p["rings"][1:])
            cutters = _fit_dashed_op_lines(pdf_path, merged, [1259.5, 1273.0])
            p29, rd_mossy, p30 = _split_by_road_edges(merged, cutters)
            rd_ac = _poly_utm_acres(rd_mossy, tf)
            for lot, poly in (("29", p29), ("30", p30)):
                ac = _poly_utm_acres(poly, tf)
                rp = poly.representative_point()
                tac = exp["lots"][lot][0]["taxacres"]
                note = (
                    f"Split from raw multi-label poly id={p['id']} ['29', '30'] along dashed "
                    f"Parcel_Line_OP edges of Mossy Rock Rd ({rd_ac:.4f} ac road strip excluded). "
                    f"calc={ac:.4f} ac vs map 0.50 AC ({(ac / 0.50 - 1) * 100:+.1f}%) / "
                    f"2026 roll {tac:.2f} ac ({(ac / tac - 1) * 100:+.1f}%)."
                )
                parcels.append({
                    "id": 0,
                    "lot_canon": lot,
                    "lot_raw": lot,
                    "map_acres": 0.5,
                    "calc_acres_utm": round(ac, 4),
                    "is_partial": False,
                    "in_roll_2026": lot in exp_lots,
                    "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
                    "rings": _poly_rings(poly),
                    "note": note,
                })
                split_lots.add(lot)
            continue

        if ml and set(ml) == {"31", "32"}:
            merged = Polygon(p["rings"][0], p["rings"][1:])
            cutters = _fit_dashed_op_lines(pdf_path, merged, [1384.5, 1398.5])
            p31, rd_seabar, p32 = _split_by_road_edges(merged, cutters)
            rd_ac = _poly_utm_acres(rd_seabar, tf)
            for lot, poly in (("31", p31), ("32", p32)):
                ac = _poly_utm_acres(poly, tf)
                rp = poly.representative_point()
                tac = exp["lots"][lot][0]["taxacres"]
                note = (
                    f"Split from raw multi-label poly id={p['id']} ['31', '32'] along dashed "
                    f"Parcel_Line_OP edges of Seabar 20' road ({rd_ac:.4f} ac strip excluded). "
                    f"calc={ac:.4f} ac vs map 0.50 AC ({(ac / 0.50 - 1) * 100:+.1f}%) / "
                    f"2026 roll {tac:.2f} ac ({(ac / tac - 1) * 100:+.1f}%)."
                )
                parcels.append({
                    "id": 0,
                    "lot_canon": lot,
                    "lot_raw": lot,
                    "map_acres": 0.5,
                    "calc_acres_utm": round(ac, 4),
                    "is_partial": False,
                    "in_roll_2026": lot in exp_lots,
                    "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
                    "rings": _poly_rings(poly),
                    "note": note,
                })
                split_lots.add(lot)
            continue

        if ml:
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

    seen = {}
    for p in parcels:
        seen[p["lot_canon"]] = seen.get(p["lot_canon"], 0) + 1
    dups = {k: v for k, v in seen.items() if v > 1}
    if dups:
        raise RuntimeError(f"Duplicate lot_canon values on {SHEET}: {dups}")

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2026"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_roll_lots = [{"lot": lt, "reason": "Not present on Map U-2."} for lt in missing_lots]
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

    # Render annotated QA overlay PNG (highlight newly split 29-32 in cyan-blue)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in split_lots:
            col = (255, 160, 0)    # cyan-blue = newly split from merged poly
        elif p["in_roll_2026"]:
            col = (110, 210, 110)  # green = verified exact 2026 roll match
        else:
            col = (90, 220, 255)   # yellow = extra not in roll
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
        f"multi=0 area={total_area_ac:.2f}ac (blue=split 29-32, dropped surround id={dropped_surround[0][0]})",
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
