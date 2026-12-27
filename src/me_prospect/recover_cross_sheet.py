"""Reproducible recovery of audited cross-sheet 'P/O M-L' Prospect, ME parcels.

Recovers exact vector faces from neighboring sheets' 'Parcels' layers (in UTM 19N)
where a large parcel extends beyond its home map sheet and was previously dropped as
'Parcels (Outside)':
  * 10-9-1 (CMP transmission corridor, 192.0 ac roll, home sheet M10 = 27.45 ac):
      M02 (5 faces), M03 (4 faces incl. hooked face#299), M04 (1 face),
      M06 (4 faces), M08 (1 face), M12 (3 faces).
  * 3-1 (State of Maine Marsh River / shoreline corridor, 266.0 ac roll, home sheet M03):
      M09 (POFACE #9 'P/O 3-1', plus adjacent unlabeled yellow Marsh River faces
      POFACE #31 and POFACE #34, clipped free of 'Water (Parcels)' / 'Adj_Twp_Hydro'),
      M11 ('P/O 3-1' 98.69 ac west/south peninsula shore, clipped free of water).
  * 8-9 (Boynton, 301.0 ac roll, home sheet M08):
      M06 (unlabeled yellow triangle south of M08 neatline, 2.95 ac uncovered),
      M12 ('P/O 8-9' south of M08 neatline, 1.29 ac uncovered).

All probe points (PyMuPDF y-down pt) and expected areas were verified during the
10-subagent forensic audit of Map1.pdf..Map12.pdf.
"""
from __future__ import annotations

import pymupdf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

import config as C
import extract_sheet as ES
import geo_utils as G

# (source_sheet, target_map_num, target_lot_canon, probe_xy_pt, expected_ac, subtract_water, note)
CROSS_SHEET_SPECS = [
    # --- 10-9-1 (Central Maine Power Co. transmission corridor; home sheet M10) ---
    ("M02", "10", "9-1", (1110.3, 111.4), 5.06, False, "M02 P/O 10-9-1 west of Hawes Bridge Rd"),
    ("M02", "10", "9-1", (1327.8, 193.3), 13.29, False, "M02 P/O 10-9-1 Y-branch"),
    ("M02", "10", "9-1", (1545.6, 136.8), 1.29, False, "M02 10-9-1 connector between Bangor Rd and RR"),
    ("M02", "10", "9-1", (1651.3, 105.3), 6.47, False, "M02 P/O 10-9-1 east of RR"),
    ("M02", "10", "9-1", (1677.3, 121.7), 1.12, False, "M02 10-9-1 south thin strip (hooked on Map3)"),
    ("M03", "10", "9-1", (188.0, 1231.4), 11.11, False, "M03 P/O 10-9-1 west"),
    ("M03", "10", "9-1", (709.4, 1007.3), 21.56, False, "M03 P/O 10-9-1 central"),
    ("M03", "10", "9-1", (492.6, 1098.1), 1.12, False, "M03 10-9-1 unlabeled strip hooked to face#124"),
    ("M03", "10", "9-1", (1849.4, 677.1), 41.38, False, "M03 P/O 10-9-1 east"),
    ("M04", "10", "9-1", (1156.3, 423.6), 54.67, False, "M04 P/O 10-9-1 corridor"),
    ("M06", "10", "9-1", (1244.3, 643.0), 42.23, False, "M06 P/O 10-9-1 main diagonal"),
    ("M06", "10", "9-1", (1766.6, 1104.6), 13.31, False, "M06 P/O 10-9-1 south branch"),
    ("M06", "10", "9-1", (1984.4, 1048.1), 1.29, False, "M06 10-9-1 Rt 1A / RR crossing connector"),
    ("M06", "10", "9-1", (2187.9, 984.8), 9.23, False, "M06 P/O 10-9-1 east of RR"),
    ("M08", "10", "9-1", (917.5, 1133.6), 40.84, False, "M08 P/O 10-9-1 corridor"),
    ("M12", "10", "9-1", (452.0, 810.3), 15.89, False, "M12 P/O 10-9-1 west"),
    ("M12", "10", "9-1", (904.4, 1211.9), 13.31, False, "M12 P/O 10-9-1 south"),
    ("M12", "10", "9-1", (1846.4, 943.0), 14.38, False, "M12 P/O 10-9-1 east"),
    # --- 3-1 (State of Maine Marsh River / shoreline corridor; home sheet M03) ---
    ("M09", "3", "1", (784.0, 867.4), 76.26, True, "M09 P/O 3-1 Marsh River east-bank corridor"),
    ("M09", "3", "1", (708.1, 879.7), 17.72, True, "M09 unlabeled Marsh River upper west bank (P/O 3-1)"),
    ("M09", "3", "1", (656.7, 1426.4), 19.20, True, "M09 unlabeled Marsh River oxbow & lower west bank (P/O 3-1)"),
    ("M11", "3", "1", (449.4, 1130.4), 98.69, True, "M11 P/O 3-1 west/south peninsula shore"),
    # --- 8-9 (Boynton; home sheet M08) ---
    ("M06", "8", "9", (1265.0, 709.8), 5.63, False, "M06 P/O 8-9 south of M08 neatline"),
    ("M12", "8", "9", (307.2, 252.8), 33.77, False, "M12 P/O 8-9 south of M08 neatline"),
]


def _polygonize_layer_fills(pg: pymupdf.Page, vp_poly, layer_names: set[str]):
    polys = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") not in layer_names:
            continue
        if d.get("fill") is None:
            continue
        segs = ES._extract_items_as_segs(d.get("items") or [])
        if not segs:
            continue
        ls_list = [LineString([a, b]) for a, b in segs]
        for f in polygonize(unary_union(ls_list)):
            inter = f.intersection(vp_poly.buffer(1.0))
            if not inter.is_empty:
                p = G.clean_polygonal(inter)
                if p is not None and p.area > 1.0:
                    polys.append(p)
    return G.clean_polygonal(unary_union(polys)) if polys else None


def _load_sheet_context(sheet: str):
    tf = G.read_geopdf_transform(C.pdf_path(sheet))
    bx0, by0, bx1, by1 = tf["bbox_yup"]
    ph = tf["page_size_pt"][1]
    vp_ydown = (bx0, ph - by1, bx1, ph - by0)
    vp_poly = box(*vp_ydown)

    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in ES._extract_items_as_segs(d.get("items") or []):
            inter = LineString([a, b]).intersection(vp_poly.buffer(1.0))
            if inter.is_empty:
                continue
            for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
                if isinstance(g, LineString) and g.length > 0.02:
                    lines.append(g)
    lines.append(vp_poly.exterior)
    faces = list(polygonize(unary_union(lines)))
    water_u = _polygonize_layer_fills(pg, vp_poly, {"Water (Parcels)", "Adj_Twp_Hydro"})
    return faces, tf, water_u


def _to_utm_geom(poly_pt, tf: dict):
    def _conv(p):
        ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in p.exterior.coords]
        holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in p.interiors]
        return Polygon(ext, holes)

    if isinstance(poly_pt, Polygon):
        return G.clean_polygonal(_conv(poly_pt))
    parts = [_conv(g) for g in getattr(poly_pt, "geoms", []) if isinstance(g, Polygon)]
    return G.clean_polygonal(unary_union(parts)) if parts else None


def extract_cross_sheet_partials() -> list[dict]:
    """Return cross-sheet partial items in EPSG:26919 ready for clip_merge.py."""
    by_sheet: dict[str, list[tuple]] = {}
    for spec in CROSS_SHEET_SPECS:
        by_sheet.setdefault(spec[0], []).append(spec)

    out = []
    for sheet, specs in sorted(by_sheet.items()):
        faces, tf, water_u = _load_sheet_context(sheet)
        for _, tgt_map, tgt_lot, (px, py), exp_ac, sub_water, note in specs:
            pt = Point(px, py)
            hits = [f for f in faces if f.contains(pt)]
            if not hits:
                raise RuntimeError(f"Cross-sheet {sheet} ({px},{py}) -> {tgt_map}-{tgt_lot}: no Parcels face")
            face = min(hits, key=lambda f: f.area)
            raw_utm = _to_utm_geom(face, tf)
            raw_ac = raw_utm.area / 4046.8564224
            if abs(raw_ac - exp_ac) / max(exp_ac, 0.1) > 0.05:
                raise RuntimeError(
                    f"Cross-sheet {sheet} ({px},{py}) -> {tgt_map}-{tgt_lot}: "
                    f"area {raw_ac:.2f} ac != expected {exp_ac:.2f} ac"
                )
            geom_pt = face
            water_trimmed = 0.0
            if sub_water and water_u is not None and not water_u.is_empty:
                trimmed = G.clean_polygonal(face.difference(water_u))
                if trimmed is not None and not trimmed.is_empty:
                    geom_utm = _to_utm_geom(trimmed, tf)
                    water_trimmed = raw_ac - (geom_utm.area / 4046.8564224)
                else:
                    geom_utm = None
            else:
                geom_utm = raw_utm
            if geom_utm is None or geom_utm.area < 20.0:
                continue
            final_note = note
            if water_trimmed > 0.05:
                final_note += f" (clipped {water_trimmed:.2f} ac Water/Hydro)"
            out.append({
                "sheet": sheet,
                "map_num": tgt_map,
                "map_code": f"{int(tgt_map):02d}",
                "lot_canon": tgt_lot,
                "lot_raw": f"P/O {tgt_map}-{tgt_lot} ({sheet})",
                "map_acres": None,
                "is_partial": True,
                "is_cross_sheet": True,
                "note": final_note,
                "geom": geom_utm,
            })
            print(
                f"  cross-sheet {sheet} -> {tgt_map}-{tgt_lot}: "
                f"raw={raw_ac:.2f} ac, kept={geom_utm.area/4046.8564224:.2f} ac ({note})"
            )
    return out


if __name__ == "__main__":
    items = extract_cross_sheet_partials()
    print(f"Total cross-sheet partials extracted: {len(items)}")
