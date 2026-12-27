"""Polygonize CAD vector parcel boundaries and attach native PDF lot labels for all 24 Canaan sheets."""
from __future__ import annotations
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

import config as C
from geo_utils import (
    compactness,
    ensure_dir,
    extract_polygonal,
    norm_lot_code,
    norm_map_code,
    remove_sliver_holes,
    to_geo,
    to_work,
    write_geojsonl,
)


def _load_geojson_utm(path: str):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        fc = json.load(f)
    return [to_work(shape(ft["geometry"])) for ft in fc["features"]]


def _snap_and_bridge_pdf(segs: List[List[float]], snap_tol: float = 0.8, ray_tol: float = 6.0, dash_tol: float = 22.0) -> List[LineString]:
    """Close AutoCAD rounding micro-gaps and collinear dashed shoreline/lot breaks in PDF pt coords."""
    if not segs:
        return []
    # 1. Endpoint snapping via union-find clustering
    pts = []
    pairs = []
    for x0, y0, x1, y1 in segs:
        if math.hypot(x1 - x0, y1 - y0) < 0.15:
            continue
        i0 = len(pts)
        pts.append((x0, y0))
        i1 = len(pts)
        pts.append((x1, y1))
        pairs.append((i0, i1))
    if not pairs:
        return []
    arr = np.asarray(pts, dtype=np.float64)
    tree = cKDTree(arr)
    parent = list(range(len(arr)))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in tree.query_pairs(snap_tol):
        _union(a, b)

    # Compute cluster centroids
    clusters: Dict[int, List[int]] = {}
    for i in range(len(arr)):
        clusters.setdefault(_find(i), []).append(i)
    cent = {}
    for cid, idxs in clusters.items():
        cent[cid] = (float(arr[idxs, 0].mean()), float(arr[idxs, 1].mean()))

    lines = []
    node_deg: Dict[int, List[Tuple[np.ndarray, int]]] = {}
    for li, (i0, i1) in enumerate(pairs):
        c0, c1 = _find(i0), _find(i1)
        if c0 == c1:
            continue
        p0, p1 = cent[c0], cent[c1]
        v = np.array([p1[0] - p0[0], p1[1] - p0[1]])
        L = float(np.linalg.norm(v))
        if L < 0.2:
            continue
        u = v / L
        lines.append(LineString([p0, p1]))
        node_deg.setdefault(c0, []).append((-u, len(lines) - 1))
        node_deg.setdefault(c1, []).append((u, len(lines) - 1))

    # 2. Identify degree-1 dangles
    dangles = [(cid, cent[cid], info[0][0], info[0][1]) for cid, info in node_deg.items() if len(info) == 1]
    bridges = []
    if dangles:
        used = set()
        # 2a. Unconditional T-junction snap FIRST (0 < d <= 1.5 pt onto any other segment)
        if lines:
            stree = STRtree(lines)
            for i, (cid_i, pi, ui, li) in enumerate(dangles):
                p_pt = Point(pi)
                best_pt = None
                best_d = 1.51
                for ci in stree.query(p_pt.buffer(1.5)):
                    if ci == li:
                        continue
                    ls = lines[ci]
                    d = ls.distance(p_pt)
                    if d <= 1.5 and d < best_d:
                        proj = ls.interpolate(ls.project(p_pt))
                        best_d = d
                        best_pt = (proj.x, proj.y)
                if best_pt is not None:
                    used.add(i)
                    # Overshoot by 0.05 pt so GEOS unary_union is guaranteed to node the crossing
                    dv = np.array([best_pt[0] - pi[0], best_pt[1] - pi[1]])
                    dn = float(np.linalg.norm(dv))
                    if dn > 1e-6:
                        ext = (best_pt[0] + 0.05 * dv[0] / dn, best_pt[1] + 0.05 * dv[1] / dn)
                    else:
                        ext = (pi[0] - 0.05 * ui[0], pi[1] - 0.05 * ui[1])
                    bridges.append(LineString([pi, ext]))

        # 2b. Remaining dangles: collinear dangle-to-dangle (bridges dashed lines & wipeout breaks)
        dpts = np.array([d[1] for d in dangles])
        dtree = cKDTree(dpts)
        for i, (cid_i, pi, ui, li) in enumerate(dangles):
            if i in used:
                continue
            pa = np.array(pi)
            best = None
            best_d = dash_tol + 1
            for j in dtree.query_ball_point(pa, dash_tol):
                if j == i or j in used:
                    continue
                _, pj, uj, lj = dangles[j]
                if li == lj:
                    continue
                pb = np.array(pj)
                dv = pb - pa
                dist = float(np.linalg.norm(dv))
                if dist < 0.1 or dist > dash_tol:
                    continue
                du = dv / dist
                cos_a = float(np.dot(ui, du))
                cos_b = float(np.dot(uj, -du))
                if (dist <= ray_tol and cos_a >= 0.65 and cos_b >= 0.65) or (dist <= dash_tol and cos_a >= 0.90 and cos_b >= 0.90):
                    if dist < best_d:
                        best_d = dist
                        best = j
            if best is not None:
                used.add(i)
                used.add(best)
                bridges.append(LineString([pi, dangles[best][1]]))

        # 2c. Remaining dangles: forward ray snap onto any nearby segment within ray_tol
        if lines:
            for i, (cid_i, pi, ui, li) in enumerate(dangles):
                if i in used:
                    continue
                p_pt = Point(pi)
                best_pt = None
                best_d = ray_tol + 1
                for ci in stree.query(p_pt.buffer(ray_tol)):
                    if ci == li:
                        continue
                    ls = lines[ci]
                    d = ls.distance(p_pt)
                    if d > ray_tol or d >= best_d:
                        continue
                    proj = ls.interpolate(ls.project(p_pt))
                    dv = np.array([proj.x - pi[0], proj.y - pi[1]])
                    dn = float(np.linalg.norm(dv))
                    if dn > 0 and float(np.dot(ui, dv / dn)) >= 0.25:
                        best_d = d
                        best_pt = (proj.x, proj.y)
                if best_pt is not None:
                    dv = np.array([best_pt[0] - pi[0], best_pt[1] - pi[1]])
                    dn = float(np.linalg.norm(dv))
                    ext = (best_pt[0] + 0.05 * dv[0] / dn, best_pt[1] + 0.05 * dv[1] / dn) if dn > 1e-6 else best_pt
                    bridges.append(LineString([pi, ext]))

    return lines + bridges


def _apply_sim_xy(x: float, y: float, xf: dict) -> Tuple[float, float]:
    c, s = math.cos(xf["theta_rad"]), math.sin(xf["theta_rad"])
    sc = xf["scale_m_per_pt"]
    return (
        sc * (c * x - s * (-y)) + xf["tx"],
        sc * (s * x + c * (-y)) + xf["ty"],
    )


def _apply_sim_poly(poly: Polygon, xf: dict) -> Polygon:
    ext = [_apply_sim_xy(x, y, xf) for x, y in poly.exterior.coords]
    ints = [[_apply_sim_xy(x, y, xf) for x, y in r.coords] for r in poly.interiors]
    return Polygon(ext, ints)


def _min_rect_width(poly: Polygon) -> float:
    try:
        r = poly.minimum_rotated_rectangle
        cs = list(r.exterior.coords)
        if len(cs) < 4:
            return 0.0
        d0 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
        d1 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
        return min(d0, d1)
    except Exception:
        return 0.0


def _utm_to_pdf_xy(X: float, Y: float, xf: dict) -> Tuple[float, float]:
    c, s = math.cos(xf["theta_rad"]), math.sin(xf["theta_rad"])
    sc = xf["scale_m_per_pt"]
    dx, dy = (X - xf["tx"]) / sc, (Y - xf["ty"]) / sc
    x = c * dx + s * dy
    y_neg = -s * dx + c * dy
    return (x, -y_neg)


def _bdy_segs_in_pdf(bdy_utm, xf: dict) -> List[List[float]]:
    """Project TIGER town boundary into sheet PDF space (clipped to generous sheet bbox)."""
    polys = [bdy_utm] if isinstance(bdy_utm, Polygon) else list(bdy_utm.geoms)
    segs = []
    for p in polys:
        cs = list(p.exterior.coords)
        for i in range(len(cs) - 1):
            x0, y0 = _utm_to_pdf_xy(cs[i][0], cs[i][1], xf)
            x1, y1 = _utm_to_pdf_xy(cs[i + 1][0], cs[i + 1][1], xf)
            if (-150 <= x0 <= 2750 and -150 <= y0 <= 1880) or (-150 <= x1 <= 2750 and -150 <= y1 <= 1880):
                segs.append([x0, y0, x1, y1])
    return segs


def process_sheet(sid: str, xf: dict, road_union_buf, water_union, bdy_utm) -> Tuple[List[dict], dict]:
    with open(os.path.join(C.SHEETS_RAW_DIR, f"{sid}.json")) as f:
        sd = json.load(f)
    mcode = sd["map_code"]
    fpi = sd["ft_per_in"]
    segs = list(sd["segments"]["boundary"])
    if sid in ("01A", "04A"):
        segs = segs + sd["segments"]["medium"]
    # Add TIGER town boundary on rural/border sheets so open border lots (14-4, 13-2, 1-39..44, etc.) close cleanly!
    if fpi >= 400:
        segs = segs + _bdy_segs_in_pdf(bdy_utm, xf)
    # Snap/bridge tolerances in pt
    if sid in ("13", "14"):
        dash_tol, ray_tol = 40.0, 20.0
    elif sid in ("08", "06", "10", "11", "12"):
        dash_tol, ray_tol = 45.0, 20.0
    elif fpi >= 400:
        dash_tol, ray_tol = 36.0, 12.0
    else:
        dash_tol, ray_tol = 20.0, 5.0
    lines_pdf = _snap_and_bridge_pdf(segs, snap_tol=0.8, ray_tol=ray_tol, dash_tol=dash_tol)
    if not lines_pdf:
        return [], {"sheet_id": sid, "n_polys": 0, "n_labeled": 0, "n_unplaced": 0}

    noded = unary_union(lines_pdf)
    raw_polys_pdf = list(polygonize(noded))

    # Transform labels into UTM
    lot_labs = []
    for lb in sd["labels"]["lot_labels"]:
        X, Y = _apply_sim_xy(lb["x"], lb["y"], xf)
        lot_labs.append({**lb, "X": X, "Y": Y, "pt": Point(X, Y), "map": mcode, "is_part_of": False})
    for lb in sd["labels"]["part_of_labels"]:
        X, Y = _apply_sim_xy(lb["x"], lb["y"], xf)
        lot_labs.append({**lb, "X": X, "Y": Y, "pt": Point(X, Y), "is_part_of": True})

    all_labs = lot_labs
    placed_lab_idxs = set()

    # Keep polygons >= 40 m^2 initially; filter water/road corridors unless labeled
    out_feats = []
    dropped_road = 0
    dropped_water = 0
    dropped_small = 0
    multi_label_count = 0

    for poly_pdf in raw_polys_pdf:
        pg = extract_polygonal(_apply_sim_poly(poly_pdf, xf))
        if pg is None:
            continue
        polys = [pg] if isinstance(pg, Polygon) else list(pg.geoms)
        for p in polys:
            if p.area < C.MIN_PARCEL_AREA_M2:
                dropped_small += 1
                continue
            # Drop giant bounding-frame artifacts if outside town
            if p.intersection(bdy_utm.buffer(350)).area / p.area < 0.25:
                continue

            # Find labels inside polygon
            hits = []
            for idx, lb in enumerate(all_labs):
                if p.contains(lb["pt"]):
                    hits.append((idx, lb))

            # Water check
            w_frac = (p.intersection(water_union).area / p.area) if (water_union is not None and not water_union.is_empty) else 0.0
            if w_frac >= 0.70 and not hits:
                dropped_water += 1
                continue
            if w_frac >= 0.85:
                dropped_water += 1
                continue

            # Road corridor check (unlabeled narrow polygons sitting on E911/TIGER roads)
            r_frac = (p.intersection(road_union_buf).area / p.area) if (road_union_buf is not None and not road_union_buf.is_empty) else 0.0
            w_rect = _min_rect_width(p)
            comp = compactness(p)
            if not hits:
                if (r_frac >= 0.50 and w_rect <= 34.0) or (r_frac >= 0.72 and w_rect <= 48.0):
                    dropped_road += 1
                    continue
                if comp < 0.08 and w_rect <= 28.0:
                    dropped_road += 1
                    continue
                # Very narrow unlabeled sliver (< 200 m^2)
                if p.area < 200.0 and comp < 0.25:
                    dropped_small += 1
                    continue

            # Remove tiny/skinny interior holes from polygon
            pc = remove_sliver_holes(p)
            if pc is None or pc.area < C.MIN_PARCEL_AREA_M2:
                continue

            # Choose label
            lot_map = mcode
            lot_code = None
            label_raw = None
            is_part_of = False
            multi_labels = None
            if len(hits) == 1:
                idx, lb = hits[0]
                placed_lab_idxs.add(idx)
                lot_map = lb["map"]
                lot_code = lb["lot"]
                label_raw = lb.get("raw", lot_code)
                is_part_of = lb["is_part_of"]
            elif len(hits) > 1:
                multi_label_count += 1
                # Prefer part_of? No, prefer native map lot label (largest font size)
                hits_sorted = sorted(hits, key=lambda t: (t[1]["is_part_of"], -t[1].get("size", 14.0)))
                idx, lb = hits_sorted[0]
                for ii, _ in hits:
                    placed_lab_idxs.add(ii)
                lot_map = lb["map"]
                lot_code = lb["lot"]
                label_raw = lb.get("raw", lot_code)
                is_part_of = lb["is_part_of"]
                multi_labels = [f"{h[1]['map']}-{h[1]['lot']}" for h in hits_sorted]

            out_feats.append({
                "type": "Feature",
                "properties": {
                    "sheet_id": sid,
                    "source_page": sd["page_no"],
                    "priority": sd["priority"],
                    "map": lot_map,
                    "lot": lot_code,
                    "label_raw": label_raw,
                    "is_part_of": is_part_of,
                    "multi_labels": multi_labels,
                    "calcacres": round(pc.area / C.M2_PER_ACRE, 4),
                    "water_frac": round(w_frac, 3),
                },
                "geometry": mapping(to_geo(pc)),
            })

    unplaced = [
        {"map": lb["map"], "lot": lb["lot"], "raw": lb.get("raw"), "x": round(lb["x"], 1), "y": round(lb["y"], 1)}
        for idx, lb in enumerate(all_labs)
        if idx not in placed_lab_idxs
    ]
    stats = {
        "sheet_id": sid,
        "map_code": mcode,
        "n_polys": len(out_feats),
        "n_labeled": sum(1 for ft in out_feats if ft["properties"]["lot"] is not None),
        "n_labels_total": len(all_labs),
        "n_unplaced": len(unplaced),
        "n_multi_label_polys": multi_label_count,
        "dropped_road": dropped_road,
        "dropped_water": dropped_water,
        "dropped_small": dropped_small,
        "area_ac": round(sum(ft["properties"]["calcacres"] for ft in out_feats), 1),
        "unplaced_sample": unplaced[:12],
    }
    write_geojsonl(os.path.join(C.SHEETS_OUT_DIR, f"map_{sid.lower()}.geojsonl"), out_feats)
    return out_feats, stats


def main():
    with open(C.SHEET_TRANSFORMS_JSON) as f:
        transforms = json.load(f)
    e911 = _load_geojson_utm(os.path.join(C.REF_DIR, "index_e911_roads.geojson"))
    tiger_rd = _load_geojson_utm(os.path.join(C.REF_DIR, "tiger_roads.geojson"))
    water_list = _load_geojson_utm(os.path.join(C.REF_DIR, "tiger_water.geojson"))
    road_union_buf = unary_union([g.buffer(11.0) for g in (e911 + tiger_rd) if not g.is_empty])
    water_union = unary_union([g for g in water_list if not g.is_empty]) if water_list else None
    with open(C.BOUNDARY_GEOJSON) as f:
        bdy_utm = to_work(shape(json.load(f)["features"][0]["geometry"]))

    all_stats = []
    for sid in C.SHEET_IDS:
        _, st = process_sheet(sid, transforms[sid], road_union_buf, water_union, bdy_utm)
        all_stats.append(st)
        print(
            f"  {sid:3s}: polys={st['n_polys']:3d} labeled={st['n_labeled']:3d}/{st['n_labels_total']:3d} "
            f"unplaced={st['n_unplaced']:2d} multi={st['n_multi_label_polys']:2d} "
            f"drop(rd={st['dropped_road']:2d},w={st['dropped_water']:2d},sm={st['dropped_small']:3d}) "
            f"area={st['area_ac']:6.1f} ac"
        )
    ensure_dir(C.WORK_DIR)
    with open(os.path.join(C.WORK_DIR, "sheet_polygonize_stats.json"), "w") as f:
        json.dump(all_stats, f, indent=2)
    tot_p = sum(s["n_polys"] for s in all_stats)
    tot_l = sum(s["n_labeled"] for s in all_stats)
    tot_lab = sum(s["n_labels_total"] for s in all_stats)
    tot_unp = sum(s["n_unplaced"] for s in all_stats)
    print(f"TOTAL: polys={tot_p}, labeled={tot_l} ({tot_lab} labels, {tot_unp} unplaced)")


if __name__ == "__main__":
    main()
