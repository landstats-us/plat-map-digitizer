"""Build the seamless whole-town April 2026 parcel fabric for Farmingdale, ME.

Uses:
  * April 1, 2026 vector PDFs split under data/farmingdale/pdfs_2026/sheets/
  * Exact Index-to-sheet registration (data/farmingdale/georef/index_match_2026.json)
    using each sheet's /VP scale (1:200 = 6.11186 ft/pt, 1:100 = 3.05593 ft/pt)
    and Index = 30.55931 ft/pt (exact 5:1 and 10:1 ratios).
  * Global Index -> Maine State Plane West (EPSG:26984) transform fitted against
    TIGER roads (S1100, S1200, S1400): rot = -13.020 deg (matches red north arrow
    -13.02 deg!), scale = 30.5685 ft/pt (0.03% from /VP), road median residual 9.3 m.
  * 2024 PDFs solely as semantic masks (red = north arrow template to strip;
    gray = road ROW edges to identify road corridors).
  * Template-furniture deduplication: any black segment appearing at identical page
    coordinates across >= 3 sheets is stripped (removes legend/scalebar/titleblock/
    neatline without cropping real parcels on Map12, Map13, Map18, Map23, Map31).

Outputs:
  data/farmingdale/work/clean_faces_spwest.geojsonl
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np
import pymupdf
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

import config as C
import geo_utils as G

ROOT_2026 = os.path.join(C.DATA_DIR, "pdfs_2026", "sheets")
ROOT_2024 = C.PDF_DIR
MATCH_JSON = os.path.join(C.GEOREF_DIR, "index_match_2026.json")
TIGER_EDGES = os.path.join(C.REF_DIR, "tiger_edges_spwest.geojson")
OUT_FACES = os.path.join(C.WORK_DIR, "clean_faces_spwest.geojsonl")

# Global Index display-pt -> EPSG:26984 (m) fitted from TIGER roads (median 9.3 m)
S_IDX_M_PER_PT = 30.5685 * C.M_PER_FT
ROT_DEG = -13.020
_TH = np.radians(ROT_DEG)
R_IDX = np.array([[np.cos(_TH), -np.sin(_TH)], [np.sin(_TH), np.cos(_TH)]])
T_IDX = np.array([922603.1177691462, 163451.2226407437])

# Inverse transform (EPSG:26984 -> Index display pt) for back-projecting centroids to PDFs
R_IDX_INV = R_IDX.T

# Non-standard legend boxes (x0, y0, x1, y1 in display pt)
FX_MIN, FY_MIN, FX_MAX, FY_MAX = 95.0, 15.0, 1190.0, 775.0


def load_placements() -> dict:
    return json.load(open(MATCH_JSON))


def det_to_world(sheet: str, pts, pl: dict) -> np.ndarray:
    p = pl[sheet]
    r = p["ratio"]
    ox, oy = p["ox"], p["oy"]
    a = np.asarray(pts, float)
    ix = a[:, 0] / r + ox
    iy = -(a[:, 1] / r + oy)
    return S_IDX_M_PER_PT * (R_IDX @ np.column_stack([ix, iy]).T).T + T_IDX


def world_to_det(sheet: str, pts_w, pl: dict) -> np.ndarray:
    p = pl[sheet]
    r = p["ratio"]
    ox, oy = p["ox"], p["oy"]
    a = np.asarray(pts_w, float)
    ip = (R_IDX_INV @ ((a - T_IDX) / S_IDX_M_PER_PT).T).T
    ix = ip[:, 0]
    iy = -ip[:, 1]
    return np.column_stack([(ix - ox) * r, (iy - oy) * r])


def _seg_key(a, b, prec=0.5):
    p1 = (round(a.x / prec), round(a.y / prec))
    p2 = (round(b.x / prec), round(b.y / prec))
    return (min(p1, p2), max(p1, p2))


def _in_legend(sheet: str, a, b) -> bool:
    mx, my = (a.x + b.x) / 2.0, (a.y + b.y) / 2.0
    if mx < FX_MIN or mx > FX_MAX or my < FY_MIN or my > FY_MAX:
        return True
    if sheet == "Map13":
        if mx < 236 and my > 530:
            return True
        if mx > 960 and my > 712:
            return True
    elif sheet == "Map18":
        if mx > 820 and my < 140:
            return True
        if 340 < mx < 600 and my > 690:
            return True
        if mx > 960 and my > 718:
            return True
    else:
        if my > 722:
            return True
    return False


def _detect_template_keys() -> set:
    sheet_keys: Counter = Counter()
    for s in C.PARCEL_SHEETS:
        doc = pymupdf.open(os.path.join(ROOT_2026, f"{s}.pdf"))
        pg = doc[0]
        m = pg.rotation_matrix
        seen = set()
        for d in pg.get_drawings():
            c = d.get("color")
            w = round(d.get("width") or 0, 2)
            if not c or max(c) >= 0.2 or w < 0.6:
                continue
            for it in d["items"]:
                if it[0] != "l":
                    continue
                k = _seg_key(it[1] * m, it[2] * m, 0.5)
                if k not in seen:
                    seen.add(k)
                    sheet_keys[k] += 1
        doc.close()
    return {k for k, cnt in sheet_keys.items() if cnt >= 3}


def _sheet_bounds_world(pl: dict) -> dict[str, Polygon]:
    """Approximate SP-West polygon of each sheet's active map face (non-legend)."""
    bounds = {}
    for s in C.PARCEL_SHEETS:
        if s == "Map13":
            rect = [(130, 18), (1183, 18), (1183, 712), (236, 712), (236, 530), (130, 530)]
        elif s == "Map18":
            rect = [(145, 18), (820, 18), (820, 140), (1183, 140), (1183, 718), (960, 718), (960, 770), (145, 770)]
        elif s == "Map31":
            rect = [(108, 18), (1183, 18), (1183, 722), (108, 722)]
        elif s in ("Map12", "Map23"):
            rect = [(140, 18), (1183, 18), (1183, 722), (140, 722)]
        else:
            rect = [(236, 18), (1183, 18), (1183, 722), (236, 722)]
        wpts = det_to_world(s, rect, pl)
        bounds[s] = Polygon(wpts)
    return bounds


def _obb_dims(poly: Polygon) -> tuple[float, float]:
    r = poly.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return 0.0, 0.0
    xs, ys = r.exterior.coords.xy
    pts = list(zip(xs, ys))[:4]
    e = [
        ((pts[i][0] - pts[(i + 1) % 4][0]) ** 2 + (pts[i][1] - pts[(i + 1) % 4][1]) ** 2) ** 0.5
        for i in range(4)
    ]
    return min(e[0], e[1]), max(e[0], e[1])


def _fill_sliver_holes(poly: Polygon, min_hole_m2: float = 800.0) -> Polygon:
    """Drop tiny interior-hole slivers (< min_hole_m2) caused by text-glyph/artifact faces."""
    if not poly.interiors:
        return poly
    keep = []
    for ring in poly.interiors:
        try:
            hp = Polygon(ring)
            if hp.area >= min_hole_m2:
                keep.append(ring)
        except Exception:
            pass
    return Polygon(poly.exterior, keep)


def _load_tiger_corridors():
    te = json.load(open(TIGER_EDGES))
    roads, rails = [], []
    for f in te["features"]:
        mt = f["properties"]["mtfcc"]
        g = shape(f["geometry"])
        if mt in ("S1100", "S1200", "S1400"):
            roads.append(g)
        elif mt == "R1011":
            rails.append(g)
    road_union = unary_union(roads) if roads else None
    road_buf = road_union.buffer(14.0) if road_union else None
    i95_lines = [shape(f["geometry"]) for f in te["features"] if f["properties"]["mtfcc"] == "S1100"]
    i95_buf = unary_union(i95_lines).buffer(32.0) if i95_lines else None
    rail_buf = unary_union(rails).buffer(18.0) if rails else None
    return road_union, road_buf, i95_buf, rail_buf


def main():
    pl = load_placements()
    cou = G.load_cousub_work()
    template_keys = _detect_template_keys()
    print(f"Template furniture keys (>=3 sheets): {len(template_keys)}")

    wall_segs, road_segs, town_segs, water_segs = [], [], [], []
    seg_sheet_counts = Counter()

    for s in C.PARCEL_SHEETS:
        red_k, gray_k = set(), set()
        red_pts = []
        p24_path = os.path.join(ROOT_2024, f"{s}.pdf")
        if os.path.exists(p24_path):
            d24 = pymupdf.open(p24_path)
            pg24 = d24[0]
            m24 = pg24.rotation_matrix
            for d in pg24.get_drawings():
                c = d.get("color")
                if not c:
                    continue
                is_red = c[0] > 0.9 and c[1] < 0.1 and c[2] < 0.1
                is_gray = abs(c[0] - 0.6) < 0.06 and abs(c[1] - 0.6) < 0.06 and abs(c[2] - 0.6) < 0.06
                if not (is_red or is_gray):
                    continue
                for it in d["items"]:
                    if it[0] != "l":
                        continue
                    a, b = it[1] * m24, it[2] * m24
                    k = _seg_key(a, b, 0.5)
                    if is_red:
                        red_k.add(k)
                        if a.y < 600:
                            red_pts.extend([(a.x, a.y), (b.x, b.y)])
                    else:
                        gray_k.add(k)
            d24.close()
        # Tight north-arrow bbox mask (catches arrow shaft/N/text even if width/pos drifted slightly)
        na_bbox = None
        if red_pts:
            rx = [p[0] for p in red_pts]
            ry = [p[1] for p in red_pts]
            if max(rx) - min(rx) < 80 and max(ry) - min(ry) < 220:
                na_bbox = (min(rx) - 4, min(ry) - 4, max(rx) + 4, max(ry) + 4)

        d26 = pymupdf.open(os.path.join(ROOT_2026, f"{s}.pdf"))
        pg26 = d26[0]
        m26 = pg26.rotation_matrix
        pts_buf, roles_buf = [], []
        for d in pg26.get_drawings():
            c = d.get("color")
            w = round(d.get("width") or 0, 2)
            if not c:
                continue
            is_blue = c[2] > 0.8 and c[0] < 0.2
            is_wall = max(c) < 0.2 and abs(w - 0.72) <= 0.10
            is_town = max(c) < 0.2 and w >= 1.00
            if not (is_blue or is_wall or is_town):
                continue
            for it in d["items"]:
                if it[0] == "l":
                    pairs = [(it[1], it[2])]
                elif it[0] == "c":
                    pairs = [(it[1], it[4])]
                else:
                    continue
                for p0, p1 in pairs:
                    a, b = p0 * m26, p1 * m26
                    if a == b or _in_legend(s, a, b):
                        continue
                    k = _seg_key(a, b, 0.5)
                    if k in template_keys or k in red_k:
                        continue
                    if na_bbox and na_bbox[0] <= a.x <= na_bbox[2] and na_bbox[1] <= a.y <= na_bbox[3] and na_bbox[0] <= b.x <= na_bbox[2] and na_bbox[1] <= b.y <= na_bbox[3]:
                        continue
                    if abs(a.x - b.x) < 0.2 and (a.x > 1183 or a.x < 102):
                        continue
                    if abs(a.y - b.y) < 0.2 and (a.y < 20.5 or a.y > 770):
                        continue
                    pts_buf.append((a.x, a.y))
                    pts_buf.append((b.x, b.y))
                    if is_blue:
                        roles_buf.append("water")
                    elif is_town:
                        roles_buf.append("town")
                    elif k in gray_k:
                        roles_buf.append("road")
                    else:
                        roles_buf.append("wall")
        d26.close()

        if pts_buf:
            W = det_to_world(s, pts_buf, pl)
            for i, role in enumerate(roles_buf):
                seg = (tuple(W[2 * i]), tuple(W[2 * i + 1]))
                if role == "water":
                    water_segs.append(seg)
                elif role == "town":
                    town_segs.append(seg)
                elif role == "road":
                    road_segs.append(seg)
                else:
                    wall_segs.append(seg)
            seg_sheet_counts[s] = len(roles_buf)

    print(f"SP-West raw segs: wall={len(wall_segs)}, road(24gray)={len(road_segs)}, town={len(town_segs)}, water={len(water_segs)}")

    # Add TIGER cousub boundary
    bc = list(cou.exterior.coords)
    cou_segs = [(bc[i], bc[i + 1]) for i in range(len(bc) - 1)]

    # Deduplicate (0.3 m grid)
    seen_s = set()
    uniq_segs = []
    for a, b in wall_segs + road_segs + town_segs + cou_segs:
        k1 = (round(a[0] / 0.3), round(a[1] / 0.3))
        k2 = (round(b[0] / 0.3), round(b[1] / 0.3))
        if k1 == k2:
            continue
        k = (min(k1, k2), max(k1, k2))
        if k in seen_s:
            continue
        seen_s.add(k)
        uniq_segs.append((a, b))
    print(f"Unique structural segs: {len(uniq_segs)}")

    # Endpoint bridging (<= 7.5 m) + T-junction perpendicular snaps (<= 5.0 m)
    ep = []
    for i, (a, b) in enumerate(uniq_segs):
        ep.append((a[0], a[1], i))
        ep.append((b[0], b[1], i))
    pts = np.array([(e[0], e[1]) for e in ep])
    ow = np.array([e[2] for e in ep])
    kt = cKDTree(pts)
    d2, _ = kt.query(pts, k=2)
    dang_idxs = np.where(d2[:, 1] > 0.6)[0]

    bridges = []
    seen_b = set()
    d_k, i_k = kt.query(pts[dang_idxs], k=8)
    for row, a_idx in enumerate(dang_idxs):
        for dist, b_idx in zip(d_k[row], i_k[row]):
            if b_idx == a_idx or dist <= 0 or dist > 7.5 or ow[b_idx] == ow[a_idx]:
                continue
            k = (min(int(a_idx), int(b_idx)), max(int(a_idx), int(b_idx)))
            if k not in seen_b:
                seen_b.add(k)
                bridges.append(LineString([tuple(pts[a_idx]), tuple(pts[b_idx])]))
            break

    seg_geoms = [LineString(s) for s in uniq_segs]
    st = STRtree(seg_geoms)
    n_t = 0
    for a_idx in dang_idxs:
        pt = Point(pts[a_idx])
        my_seg = ow[a_idx]
        best_d = 5.0
        best_p = None
        for j in st.query(pt.buffer(5.0)):
            j = int(j)
            if j == my_seg:
                continue
            sg = seg_geoms[j]
            dd = sg.distance(pt)
            if 0.05 < dd < best_d:
                best_d = dd
                best_p = sg.interpolate(sg.project(pt))
        if best_p is not None:
            bridges.append(LineString([pt, best_p]))
            n_t += 1

    print(f"Bridges: endpoint={len(bridges) - n_t}, T-junction={n_t}")

    net = shapely.node(shapely.set_precision(unary_union(seg_geoms + bridges), 0.25))
    raw_faces = list(polygonize(net))
    print(f"Raw polygonized faces: {len(raw_faces)}")

    # Build buffers for road/rail/water rejection
    road_buf_24 = unary_union([LineString(s) for s in road_segs]).buffer(3.0) if road_segs else None
    tiger_road_union, tiger_road_buf, i95_buf, rail_buf = _load_tiger_corridors()
    water_poly_u = None
    if water_segs:
        # Fast polygonize without global node/precision overhead
        water_polys = [p for p in polygonize([LineString(s) for s in water_segs]) if p.area > 500]
        water_poly_u = unary_union(water_polys) if water_polys else None

    # Rescue any large non-river faces that leaked through an open street mouth (e.g. Map24/25/26
    # Bowman St + Grant St + Maine Ave): split ONLY those elongated mega-faces along TIGER road lines!
    expanded_faces = []
    tiger_cut = tiger_road_union.buffer(6.0) if tiger_road_union is not None else None
    n_split = 0
    for f in raw_faces:
        if f.area > 60000 and (f.length ** 2) / f.area > 180.0 and tiger_cut is not None:
            # Skip Kennebec River eastern water band (far east & mostly east of Maine Ave)
            if f.centroid.x > 931350 and f.area > 300000:
                expanded_faces.append(f)
                continue
            parts = f.difference(tiger_cut)
            if not parts.is_empty:
                sub = list(parts.geoms) if parts.geom_type in ("MultiPolygon", "GeometryCollection") else [parts]
                sub_polys = [p for p in sub if p.geom_type == "Polygon" and p.area >= 120.0]
                if len(sub_polys) >= 2:
                    expanded_faces.extend(sub_polys)
                    n_split += 1
                    continue
        expanded_faces.append(f)
    print(f"Split {n_split} street-leaked mega-faces along TIGER roads -> {len(expanded_faces)} faces")
    raw_faces = expanded_faces

    sheet_bounds = _sheet_bounds_world(pl)
    # Prefer village 1:100 sheets (Map21..33) over rural 1:200 stubs when both cover a point!
    sheet_order = [f"Map{n:02d}" for n in range(21, 34)] + [f"Map{n:02d}" for n in range(1, 21)]

    # Filter faces -> clean candidate parcels
    kept = []
    drops = Counter()
    for f in raw_faces:
        if f.area < 80.0:  # < 0.02 ac (label counters / CAD micro-slivers)
            drops["tiny_lt80m2"] += 1
            continue
        if not cou.intersects(f):
            drops["outside_cousub"] += 1
            continue
        g = f.intersection(cou)
        if g.is_empty:
            drops["outside_cousub"] += 1
            continue
        if not g.is_valid:
            g = shapely.make_valid(g)
        if g.geom_type == "GeometryCollection":
            polys = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")]
            g = unary_union(polys) if polys else Polygon()
        if g.is_empty or g.area < 80.0:
            drops["clip_tiny"] += 1
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        if g.geom_type != "Polygon":
            drops["non_poly"] += 1
            continue

        # 1. Text letter-counter rejection: median edge length < 3.0 m
        cc = list(g.exterior.coords)
        edges = [((cc[i][0] - cc[i + 1][0]) ** 2 + (cc[i][1] - cc[i + 1][1]) ** 2) ** 0.5 for i in range(len(cc) - 1)]
        med_edge = float(np.median(edges)) if edges else 0.0
        if med_edge < 3.0 and g.area < 12000.0:
            drops["letter_counter"] += 1
            continue

        # 2. Extreme elongation (river strip / long road / rail corridor)
        elong = (g.length ** 2) / g.area
        short, long = _obb_dims(g)
        ar = (long / short) if short > 0 else 1e9

        # Drop Kennebec River eastern water band (very elongated along eastern town border)
        cx_g = g.centroid.x
        if cx_g > 931150 and elong > 280 and g.area > 300000:
            drops["kennebec_river"] += 1
            continue
        # Drop Hutchinson Pond / Jamies Pond open-water slivers touching west border
        if water_poly_u is not None and water_poly_u.intersection(g).area > 0.75 * g.area:
            drops["pond_water"] += 1
            continue
        # Drop very elongated & narrow road/ROW corridors
        if elong > 260.0 and short < 45.0:
            drops["elongated_row"] += 1
            continue
        if ar >= 6.0 and short < 24.0:
            # Check if it's actually a road/rail corridor vs a rare long skinny lot (we keep borderline 20-24m for OCR check)
            if (tiger_road_buf is not None and g.intersection(tiger_road_buf).area > 0.50 * g.area) or (
                rail_buf is not None and g.intersection(rail_buf).area > 0.50 * g.area
            ):
                drops["road_rail_narrow"] += 1
                continue
            if short < 16.0:
                drops["thin_sliver_row"] += 1
                continue
        # Drop I-95 Turnpike highway corridor faces
        if i95_buf is not None and g.intersection(i95_buf).area > 0.72 * g.area and g.area > 1000.0:
            drops["i95_corridor"] += 1
            continue
        # Drop faces mostly inside TIGER road corridor (Northern Ave, Maple St, Litchfield Rd, Bowman St, etc.)
        if tiger_road_buf is not None and ar >= 2.8 and short < 42.0 and g.intersection(tiger_road_buf).area > 0.65 * g.area:
            drops["tiger_road_face"] += 1
            continue
        # Drop faces mostly bounded by 2024 gray road ROW edges
        if road_buf_24 is not None and g.area < 40000:
            if g.exterior.intersection(road_buf_24).length > 0.55 * g.exterior.length:
                drops["gray24_road_face"] += 1
                continue

        # Keep polygon intact (do NOT blindly fill holes here — a hole <800 m2 can be a real village lot!)
        if not g.is_valid:
            g = shapely.make_valid(g)
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda p: p.area)

        # Assign primary covering sheet (preferring 1:100 village sheets) + list of all covering sheets
        covering = []
        for s in sheet_order:
            ov = g.intersection(sheet_bounds[s]).area
            if ov > 0.05 * g.area:
                covering.append((s, ov))
        if not covering:
            pt = g.representative_point()
            best_s = min(sheet_order, key=lambda s: sheet_bounds[s].distance(pt))
            covering = [(best_s, 0.0)]
        # Primary sheet: prefer 1:100 if it covers >= 60%, else largest overlap
        village_cov = [x for x in covering if int(x[0][3:]) >= 21 and x[1] >= 0.60 * g.area]
        if village_cov:
            primary_sheet = max(village_cov, key=lambda x: x[1])[0]
        else:
            primary_sheet = max(covering, key=lambda x: x[1])[0]
        all_sheets = [x[0] for x in sorted(covering, key=lambda x: -x[1])[:3]]

        kept.append({
            "fid": len(kept),
            "geom": g,
            "sheet": primary_sheet,
            "sheets": all_sheets,
            "area_m2": round(g.area, 2),
            "acres_spw": round(g.area / 4046.8564224, 3),
            "elong": round(elong, 1),
            "obb_w_m": round(short, 1),
            "obb_ar": round(ar, 2),
        })

    # Safe hole-sliver guard: fill interior holes < 800 m2 ONLY if empty (no other kept parcel sits inside!)
    kept_geoms = [r["geom"] for r in kept]
    kt_kept = STRtree(kept_geoms)
    filled_holes = 0
    for i, rec in enumerate(kept):
        g = rec["geom"]
        if not g.interiors:
            continue
        keep_rings = []
        for ring in g.interiors:
            hp = Polygon(ring)
            if hp.area < 800.0:
                occupied = False
                for j in kt_kept.query(hp):
                    j = int(j)
                    if j != i and kept_geoms[j].intersection(hp).area > 1.0:
                        occupied = True
                        break
                if not occupied:
                    filled_holes += 1
                    continue
            keep_rings.append(ring)
        if len(keep_rings) < len(g.interiors):
            ng = Polygon(g.exterior, keep_rings)
            if ng.is_valid:
                rec["geom"] = ng
                rec["area_m2"] = round(ng.area, 2)
                rec["acres_spw"] = round(ng.area / 4046.8564224, 3)
    print(f"Safely filled {filled_holes} empty interior-hole slivers (<800 m2)")
    print(f"Kept {len(kept)} candidate parcels; drops={dict(drops)}")

    # Check if any large gap exists because of a dropped interior polygon hole vs real parcel
    # (Write out in SP-West GeoJSONL)
    with open(OUT_FACES, "w") as out:
        for rec in kept:
            ft = {
                "type": "Feature",
                "properties": {k: v for k, v in rec.items() if k != "geom"},
                "geometry": mapping(rec["geom"]),
            }
            out.write(json.dumps(ft) + "\n")

    tot_ac = sum(r["area_m2"] for r in kept) / 4046.8564224
    print(f"Total kept area: {tot_ac:.1f} ac ({tot_ac / 7389.1 * 100:.1f}% of town)")
    print(f"By sheet: {dict(sorted(Counter(r['sheet'] for r in kept).items()))}")
    print(f"Wrote {OUT_FACES}")


if __name__ == "__main__":
    main()
