"""Sheet-specific verification and fixes for Prospect, ME Tax Map 2 (M02).

Fixes applied on top of M02.raw_polys.json:
  1. Remove misassigned raw id=24 ('8-2'): its label floated inside yellow
     outside-map parcel P/O 6-11 (34.8075 ac, out_frac=0.9999).
  2. Recover true lot '8-2' (0.08 ac map/tax) from the red leader line dot at
     (1278.93, 325.63) -> wedge between P/O 6-11, stream curve, and CMP
     corridor 6-3 (0.1530 ac UTM, out_frac=0.0).
  3. Clear multi-label on raw id=25 ('7', multi=['7', '6-2']): '6-2' label
     floated over lot 7 with a red leader line pointing east of Partridge Rd.
  4. Recover true lot '6-2' (0.04 ac map/tax) from the red leader line dot at
     (827.08, 835.88) -> triangle on east side of Partridge Rd (0.0422 ac UTM,
     exact match to 0.04 ac map/tax).
  5. Recover two unlabeled corridor segments of '6-3' (Central Maine Power,
     43.5 ac map/tax) connected by parcel hooks across Partridge Rd and Hatch Rd:
       - Middle segment between Hatch Rd and Partridge Rd (17.9277 ac UTM)
       - Southwest segment south of Hatch Rd to Stockton Springs line (5.4744 ac UTM)
     Combined 3-part area = 42.2136 ac UTM (0.97x of 43.5 ac map/tax).
  6. Repair degenerate 0-area self-intersection pinch vertices on lots '4-1'
     and '9' via make_valid (keeping largest polygon; area change < 1e-4 pt^2).

Remaining missing 2025 roll lot (1 of 42):
  - '6-0-99': sub-account of lot 6 (is_sub_acct=true, DALEY, CAROL A,
    86 Partridge Rd., taxacres=null); no separate polygon drawn on Map2.pdf.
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
from shapely.validation import make_valid

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as E
import geo_utils as G

SHEET = "M02"

# Anchor points (PyMuPDF y-down pt) verified visually and via red leader dots.
RECOVERED_SPECS = [
    {
        "lot_canon": "6-2",
        "lot_raw": "6-2",
        "map_acres": 0.04,
        "anchor_pt": (827.08, 835.88),  # red leader dot from '6-2' label
        "note": "recovered via red leader line dot (827.08, 835.88); east side of Partridge Rd",
    },
    {
        "lot_canon": "8-2",
        "lot_raw": "8-2",
        "map_acres": 0.08,
        "anchor_pt": (1278.93, 325.63),  # red leader dot from '8-2' label
        "note": "recovered via red leader line dot (1278.93, 325.63); replaced misassigned P/O 6-11",
    },
    {
        "lot_canon": "6-3",
        "lot_raw": "6-3",
        "map_acres": 43.5,
        "anchor_pt": (553.8, 1172.2),  # CMP corridor between Hatch Rd and Partridge Rd
        "note": "CMP corridor part 2 of 3 (hooked across Partridge Rd)",
    },
    {
        "lot_canon": "6-3",
        "lot_raw": "6-3",
        "map_acres": 43.5,
        "anchor_pt": (336.7, 1441.6),  # CMP corridor south of Hatch Rd to town line
        "note": "CMP corridor part 3 of 3 (hooked across Hatch Rd; dashed line inside is Streams layer)",
    },
]


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _largest_valid_poly(poly: Polygon) -> Polygon:
    if poly.is_valid:
        return poly
    mv = make_valid(poly)
    if isinstance(mv, Polygon):
        return mv
    polys = []
    if hasattr(mv, "geoms"):
        for g in mv.geoms:
            if isinstance(g, Polygon) and g.area > 0:
                polys.append(g)
    if not polys:
        raise RuntimeError("make_valid produced no polygonal geometry")
    return max(polys, key=lambda p: p.area)


def _dedup_ring(coords) -> list[list[float]]:
    out = []
    for x, y in coords:
        pt = [round(x, 2), round(y, 2)]
        if not out or pt != out[-1]:
            out.append(pt)
    if len(out) >= 2 and out[0] != out[-1]:
        out.append(list(out[0]))
    return out


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = _dedup_ring(poly.exterior.coords)
    holes = [_dedup_ring(h.coords) for h in poly.interiors]
    return [ext] + holes


def _extract_all_parcel_faces(pg: pymupdf.Page, vp_ydown: tuple[float, float, float, float]) -> list[Polygon]:
    vp_poly = box(*vp_ydown)
    parcel_lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in E._extract_items_as_segs(d.get("items") or []):
            parcel_lines.append(LineString([a, b]))
    clipped = []
    for ls in parcel_lines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)
    return list(polygonize(unary_union(clipped)))


def _extract_outside_union(pg: pymupdf.Page):
    outside_polys = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") == "Parcels (Outside)" and d.get("fill"):
            pts = []
            for it in (d.get("items") or []):
                if it[0] == "l":
                    if not pts:
                        pts.append((it[1].x, it[1].y))
                    pts.append((it[2].x, it[2].y))
                elif it[0] == "c":
                    if not pts:
                        pts.append((it[1].x, it[1].y))
                    pts.append((it[4].x, it[4].y))
            if len(pts) >= 3:
                outside_polys.append(make_valid(Polygon(pts)))
    return make_valid(unary_union(outside_polys)) if outside_polys else None


def build_verified() -> dict:
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]
    exp_lot_set = set(exp_lots.keys())

    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    faces = _extract_all_parcel_faces(pg, tuple(vp_ydown))
    outside_u = _extract_outside_union(pg)

    parcels_out = []

    for p in raw["parcels"]:
        lc = p["lot_canon"]
        # 1. Drop misassigned raw 8-2 (P/O 6-11 outside parcel, 34.8075 ac)
        if p["id"] == 24 and lc == "8-2" and p["calc_acres_utm"] > 10.0:
            continue

        poly = Polygon(p["rings"][0], p["rings"][1:])
        note = None
        if not poly.is_valid:
            old_area = poly.area
            poly = _largest_valid_poly(poly)
            note = f"repaired self-intersection pinch via make_valid (dArea={poly.area - old_area:.6f} pt2)"

        # 2. Clear spurious multi-label on lot 7 (6-2 label floated over lot 7)
        if p["id"] == 25 and lc == "7" and p.get("multi_labels"):
            msg = "cleared spurious multi-label '6-2' (leader line points east of Partridge Rd)"
            note = f"{note}; {msg}" if note else msg

        # 3. Annotate main labeled segment of 6-3
        if lc == "6-3":
            msg = "CMP corridor part 1 of 3 (main labeled segment)"
            note = f"{note}; {msg}" if note else msg

        ac = _poly_utm_acres(poly, tf)
        rp = poly.representative_point()
        parcels_out.append({
            "id": len(parcels_out),
            "lot_canon": lc,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": round(ac, 4),
            "is_partial": bool(p["is_partial"]),
            "in_roll_2025": bool(lc and lc in exp_lot_set),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": _poly_to_rings(poly),
            "note": note,
        })

    # 4. Recover 6-2, 8-2, and the two hooked segments of 6-3
    for spec in RECOVERED_SPECS:
        pt = Point(*spec["anchor_pt"])
        hits = [f for f in faces if f.contains(pt)]
        if not hits:
            raise RuntimeError(f"No Parcels face contains anchor {spec['anchor_pt']} for {spec['lot_canon']}")
        poly = _largest_valid_poly(min(hits, key=lambda f: f.area))
        ac = _poly_utm_acres(poly, tf)
        rp = poly.representative_point()
        lc = spec["lot_canon"]
        parcels_out.append({
            "id": len(parcels_out),
            "lot_canon": lc,
            "lot_raw": spec["lot_raw"],
            "map_acres": spec["map_acres"],
            "calc_acres_utm": round(ac, 4),
            "is_partial": False,
            "in_roll_2025": bool(lc in exp_lot_set),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": _poly_to_rings(poly),
            "note": spec["note"],
        })

    # Validation checks
    poly_objs = []
    for p in parcels_out:
        g = Polygon(p["rings"][0], p["rings"][1:])
        assert g.is_valid and g.area > 0, f"Invalid polygon for {p['lot_canon']} (id={p['id']})"
        if outside_u is not None:
            of = g.intersection(outside_u).area / g.area
            assert of < 0.01, f"Parcel {p['lot_canon']} overlaps Parcels (Outside): {of:.4f}"
        poly_objs.append(g)

    for i in range(len(poly_objs)):
        for j in range(i + 1, len(poly_objs)):
            if not poly_objs[i].intersects(poly_objs[j]):
                continue
            ia = poly_objs[i].intersection(poly_objs[j]).area
            min_a = min(poly_objs[i].area, poly_objs[j].area)
            if ia / min_a > 0.01:
                raise AssertionError(
                    f"Overlap between {parcels_out[i]['lot_canon']} (id={i}) and "
                    f"{parcels_out[j]['lot_canon']} (id={j}): {ia/min_a:.4f}"
                )

    matched_lots = {p["lot_canon"] for p in parcels_out if p["in_roll_2025"]}
    missing_lots = sorted(exp_lot_set - matched_lots)
    missing_roll_lots = []
    for lot in missing_lots:
        recs = exp_lots[lot]
        is_sub = all(r.get("is_sub_acct") for r in recs)
        if lot == "6-0-99" and is_sub:
            reason = (
                "sub-account of lot 6 (is_sub_acct=true, DALEY, CAROL A, "
                "86 Partridge Rd., taxacres=null); no separate polygon drawn on Map2.pdf"
            )
        else:
            reason = "not found on Map2.pdf"
        missing_roll_lots.append({"lot": lot, "reason": reason})

    unlabeled = sum(1 for p in parcels_out if not p["lot_canon"])
    extra_not_in_roll = sum(1 for p in parcels_out if p["lot_canon"] and not p["in_roll_2025"])

    counts = {
        "polys": len(parcels_out),
        "labeled": sum(1 for p in parcels_out if p["lot_canon"]),
        "in_roll_2025_uniq": len(matched_lots),
        "expected_roll_2025": len(exp_lot_set),
        "unlabeled": unlabeled,
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
    }

    verified = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels_out,
        "missing_roll_lots": missing_roll_lots,
        "counts": counts,
    }

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(verified, f)

    # Render QA verification image
    _render_qa(pg, parcels_out, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll25={counts['in_roll_2025_uniq']}/{counts['expected_roll_2025']} "
        f"unlabeled={counts['unlabeled']} extra={counts['extra_not_in_roll']} "
        f"multi={counts['multi_label']} missing={[m['lot'] for m in missing_roll_lots]}"
    )
    # Summary of 6-3 total area
    a63 = sum(p["calc_acres_utm"] for p in parcels_out if p["lot_canon"] == "6-3")
    print(f"  6-3 (3 parts) total UTM acres = {a63:.4f} (map/tax = 43.5)")
    for lot in ["6-2", "8-2", "7", "4", "4-1", "9"]:
        matches = [p for p in parcels_out if p["lot_canon"] == lot]
        for m in matches:
            print(f"  lot {lot:4s} id={m['id']:2d} map_ac={m['map_acres']} utm_ac={m['calc_acres_utm']:.4f} note={m['note']}")

    return verified


def _render_qa(pg: pymupdf.Page, parcels: list[dict], out_path: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in ("6-2", "8-2"):
            fill_col = (255, 140, 0)    # bright blue-cyan/orange-blue highlight for recovered tiny lots
            edge_col = (200, 0, 0)
            lw = 2
        elif p["lot_canon"] == "6-3":
            fill_col = (255, 210, 120)  # distinct light blue tint for 3-part CMP corridor
            edge_col = (180, 70, 0)
            lw = 2
        elif p["in_roll_2025"]:
            fill_col = (110, 210, 110)  # green = exact 2025 roll match
            edge_col = (130, 50, 0)
            lw = 1
        else:
            fill_col = (90, 220, 255)
            edge_col = (0, 100, 180)
            lw = 1
        cv2.fillPoly(overlay, [pts], fill_col)
        cv2.polylines(img, [pts], True, edge_col, lw)

    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lc = p["lot_canon"]
        if not lc:
            continue
        if lc == "6-2":
            cv2.circle(blended, (cx, cy), 8, (0, 0, 220), 2)
            cv2.putText(blended, "6-2", (cx + 10, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 2, cv2.LINE_AA)
        elif lc == "8-2":
            cv2.circle(blended, (cx, cy), 8, (0, 0, 220), 2)
            cv2.putText(blended, "8-2", (cx + 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 2, cv2.LINE_AA)
        else:
            cv2.putText(blended, lc, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, blended)


if __name__ == "__main__":
    build_verified()
