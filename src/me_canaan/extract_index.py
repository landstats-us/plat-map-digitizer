"""Extract GIS & sheet-boundary layers from Canaan Index maps and georeference to EPSG:26919."""
from __future__ import annotations
import json
import math
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import psycopg2
import pymupdf
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Polygon, mapping, shape
from shapely.ops import linemerge, polygonize, unary_union

import config as C
from geo_utils import (
    ensure_dir,
    extract_polygonal,
    load_boundary_work,
    norm_map_code,
    to_geo,
    to_work,
)


def export_tiger_references() -> Tuple[List[LineString], List[LineString], List[Polygon]]:
    """Export TIGER 2024 roads, hydro lines, and permanent water faces in EPSG:26919."""
    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    ensure_dir(C.TIGER_REF_DIR)
    bdy = load_boundary_work()
    minx, miny, maxx, maxy = bdy.buffer(1500).bounds

    def _dump(sql: str, fname: str):
        with conn.cursor() as cur:
            cur.execute(sql, (minx, miny, maxx, maxy))
            feats = []
            for row in cur.fetchall():
                props, gj = row[0], json.loads(row[1])
                feats.append({"type": "Feature", "properties": props, "geometry": gj})
        path = os.path.join(C.TIGER_REF_DIR, fname)
        with open(path, "w") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)
        return feats

    try:
        roads_fc = _dump(
            """
            SELECT jsonb_build_object('tlid', tlid, 'fullname', fullname, 'mtfcc', mtfcc),
                   ST_AsGeoJSON(ST_Transform(the_geom, 4326))
            FROM tiger_data.me_edges
            WHERE roadflg = 'Y'
              AND ST_Intersects(
                    the_geom,
                    ST_Transform(ST_MakeEnvelope(%s, %s, %s, %s, 26919), 4269)
                  )
            """,
            "tiger_roads.geojson",
        )
        hydro_fc = _dump(
            """
            SELECT jsonb_build_object('tlid', tlid, 'fullname', fullname, 'mtfcc', mtfcc),
                   ST_AsGeoJSON(ST_Transform(the_geom, 4326))
            FROM tiger_data.me_edges
            WHERE hydroflg = 'Y'
              AND ST_Intersects(
                    the_geom,
                    ST_Transform(ST_MakeEnvelope(%s, %s, %s, %s, 26919), 4269)
                  )
            """,
            "tiger_hydro.geojson",
        )
        water_fc = _dump(
            """
            SELECT jsonb_build_object('tfid', tfid, 'lwflag', lwflag),
                   ST_AsGeoJSON(ST_Transform(the_geom, 4326))
            FROM tiger_data.me_faces
            WHERE lwflag = 'P'
              AND ST_Intersects(
                    the_geom,
                    ST_Transform(ST_MakeEnvelope(%s, %s, %s, %s, 26919), 4269)
                  )
            """,
            "tiger_water.geojson",
        )
    finally:
        conn.close()

    roads = [to_work(shape(ft["geometry"])) for ft in roads_fc]
    hydro = [to_work(shape(ft["geometry"])) for ft in hydro_fc]
    water = [extract_polygonal(to_work(shape(ft["geometry"]))) for ft in water_fc]
    water = [w for w in water if w is not None]
    print(f"Exported TIGER refs: {len(roads)} roads, {len(hydro)} hydro, {len(water)} water faces")
    return roads, hydro, water


def _extract_layer_segments(page: pymupdf.Page, vp_bbox_pdf=None) -> Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    rot = page.rotation_matrix
    out: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
    for d in page.get_drawings():
        lay = d.get("layer") or ""
        if not lay:
            continue
        segs = out.setdefault(lay, [])
        for it in d["items"]:
            op = it[0]
            if op == "l":
                p1 = it[1] * rot
                p2 = it[2] * rot
                segs.append(((p1.x, p1.y), (p2.x, p2.y)))
            elif op == "c":
                pts = [it[k] * rot for k in (1, 2, 3, 4)]
                prev = (pts[0].x, pts[0].y)
                for t in (0.25, 0.5, 0.75, 1.0):
                    mt = 1.0 - t
                    x = mt**3 * pts[0].x + 3 * mt**2 * t * pts[1].x + 3 * mt * t**2 * pts[2].x + t**3 * pts[3].x
                    y = mt**3 * pts[0].y + 3 * mt**2 * t * pts[1].y + 3 * mt * t**2 * pts[2].y + t**3 * pts[3].y
                    segs.append((prev, (x, y)))
                    prev = (x, y)
            elif op == "re":
                r = it[1] * rot
                c0, c1, c2, c3 = (r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)
                segs.extend([(c0, c1), (c1, c2), (c2, c3), (c3, c0)])
    return out


def _sample_segs(segs, step: float = 5.0, max_pts: int = 12000) -> np.ndarray:
    pts = []
    for (x0, y0), (x1, y1) in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        n = max(1, int(math.ceil(L / step)))
        for k in range(n + 1):
            t = k / n
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
        arr = arr[idx]
    return arr


def _sample_geoms(geoms, step: float = 15.0, max_pts: int = 25000) -> np.ndarray:
    pts = []
    for g in geoms:
        if g.is_empty:
            continue
        if hasattr(g, "boundary") and g.geom_type in ("Polygon", "MultiPolygon"):
            g = g.boundary
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for ls in parts:
            if ls.geom_type != "LineString" or ls.length <= 0:
                continue
            n = max(1, int(math.ceil(ls.length / step)))
            for k in range(n + 1):
                p = ls.interpolate(k / n, normalized=True)
                pts.append((p.x, p.y))
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
        arr = arr[idx]
    return arr


def _apply_sim(pts: np.ndarray, scale: float, theta_rad: float, tx: float, ty: float) -> np.ndarray:
    """Apply similarity transform mapping PDF displayed (x, y-down) to UTM (E, N)."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    # Flip y (PDF y increases downward, UTM N increases upward)
    x = pts[:, 0]
    y = -pts[:, 1]
    X = scale * (c * x - s * y) + tx
    Y = scale * (s * x + c * y) + ty
    return np.column_stack([X, Y])


def _get_vp_ft_per_pt(doc: pymupdf.Document, page: pymupdf.Page, bbox_hint: str = "largest_map") -> Tuple[float, List[float]]:
    vp = doc.xref_get_key(page.xref, "VP")[1]
    # Split each viewport dict individually so /C never crosses into the next viewport
    vps = []
    for m in re.finditer(r"/X\[\s*<</C\s+([\d.]+).*?/BBox\[\s*([\d.\s]+)\]", vp):
        c = float(m.group(1))
        if c < 1.0:
            continue
        bb = [float(x) for x in m.group(2).split()]
        area = (bb[2] - bb[0]) * (bb[3] - bb[1])
        vps.append((c, bb, area))
    if not vps:
        raise RuntimeError(f"No viewport scale found in VP: {vp}")
    # Largest map viewport (ignore full-page 1727x2592 if any other exists)
    non_page = [v for v in vps if not (v[1][2] - v[1][0] > 1700 and v[1][3] - v[1][1] > 2500)]
    pick = non_page if non_page else vps
    pick.sort(key=lambda t: t[2], reverse=True)
    return pick[0][0], pick[0][1]


def _bridge_dashed(segs, max_gap: float = 20.0, cos_thresh: float = 0.90):
    """Bridge collinear dashed segments (e.g. Town Boundary, Tax Map Boundary)."""
    lines = [LineString([a, b]) for a, b in segs if math.hypot(b[0] - a[0], b[1] - a[1]) > 0.2]
    if not lines:
        return lines
    endpoints = []
    dirs = []
    for i, ls in enumerate(lines):
        coords = list(ls.coords)
        p0, p1 = np.array(coords[0]), np.array(coords[-1])
        v = p1 - p0
        L = np.linalg.norm(v)
        if L < 1e-6:
            continue
        u = v / L
        endpoints.append((p0, -u, i))
        endpoints.append((p1, u, i))
    if not endpoints:
        return lines
    pts = np.array([e[0] for e in endpoints])
    tree = cKDTree(pts)
    bridges = []
    used = set()
    for a_idx, (pa, ua, li) in enumerate(endpoints):
        if a_idx in used:
            continue
        best = None
        best_d = max_gap + 1
        for b_idx in tree.query_ball_point(pa, max_gap):
            if b_idx == a_idx or b_idx in used:
                continue
            pb, ub, lj = endpoints[b_idx]
            if li == lj:
                continue
            dvec = pb - pa
            dist = float(np.linalg.norm(dvec))
            if dist < 0.05 or dist > max_gap:
                continue
            du = dvec / dist
            if float(np.dot(ua, du)) >= cos_thresh and float(np.dot(ub, -du)) >= cos_thresh:
                if dist < best_d:
                    best_d = dist
                    best = b_idx
        if best is not None:
            used.add(a_idx)
            used.add(best)
            pb = endpoints[best][0]
            bridges.append(LineString([(float(pa[0]), float(pa[1])), (float(pb[0]), float(pb[1]))]))
    return lines + bridges


def fit_index_page(page_no: int, roads_utm, bdy_utm, hydro_utm):
    doc = pymupdf.open(C.MAPS_PDF_PATH)
    page = doc[page_no - 1]
    ft_per_pt, vp_bb = _get_vp_ft_per_pt(doc, page)
    scale_nom = ft_per_pt * C.M_PER_FT
    layers = _extract_layer_segments(page)

    tb_segs = layers.get("Town Boundary", [])
    rd_segs = layers.get("_GIS-E911RDS", [])
    tmb_segs = layers.get("Tax Map Boundary", [])
    hy_segs = layers.get("_GIS-HYD24P", [])
    print(
        f"Index p{page_no}: scale_nom={scale_nom:.5f} m/pt ({ft_per_pt*72:.1f} ft/in) | "
        f"TB={len(tb_segs)} RDS={len(rd_segs)} TMB={len(tmb_segs)} HYD={len(hy_segs)}"
    )

    tb_pts = _sample_segs(tb_segs, step=3.0, max_pts=6000)
    rd_pts = _sample_segs(rd_segs, step=3.0, max_pts=10000)
    bdy_pts = _sample_geoms([bdy_utm], step=15.0, max_pts=15000)
    road_pts = _sample_geoms(roads_utm, step=15.0, max_pts=20000)
    bdy_tree = cKDTree(bdy_pts)
    road_tree = cKDTree(road_pts)

    # Initial translation from centroids
    tb_c_pdf = np.array([tb_pts[:, 0].mean(), -tb_pts[:, 1].mean()])
    bdy_c_utm = np.array([bdy_utm.centroid.x, bdy_utm.centroid.y])

    def _cost(params, w_bdy=2.0, w_rd=1.0, huber=40.0):
        sc, th, dx, dy = params
        tx = bdy_c_utm[0] + dx - sc * (math.cos(th) * tb_c_pdf[0] - math.sin(th) * tb_c_pdf[1])
        ty = bdy_c_utm[1] + dy - sc * (math.sin(th) * tb_c_pdf[0] + math.cos(th) * tb_c_pdf[1])
        tb_t = _apply_sim(tb_pts, sc, th, tx, ty)
        d_bdy, _ = bdy_tree.query(tb_t)
        c_bdy = np.mean(np.minimum(d_bdy, huber) + 0.05 * d_bdy)
        if len(rd_pts) > 0:
            rd_t = _apply_sim(rd_pts, sc, th, tx, ty)
            d_rd, _ = road_tree.query(rd_t)
            c_rd = np.mean(np.minimum(d_rd, huber) + 0.05 * d_rd)
        else:
            c_rd = 0.0
        return w_bdy * c_bdy + w_rd * c_rd

    # Standardize parameters: u = [scale/scale_nom - 1, theta_deg, dx_km, dy_km]
    def _unpack(u):
        return (scale_nom * (1.0 + u[0]), math.radians(u[1]), u[2] * 1000.0, u[3] * 1000.0)

    # First coarse scan over theta_deg (-20..+20) and check whether scale_nom is exact (fixed scale!)
    tb_mid_pdf = np.array([
        0.5 * (tb_pts[:, 0].min() + tb_pts[:, 0].max()),
        -0.5 * (tb_pts[:, 1].min() + tb_pts[:, 1].max()),
    ])
    bminx, bminy, bmaxx, bmaxy = bdy_utm.bounds
    bdy_mid_utm = np.array([0.5 * (bminx + bmaxx), 0.5 * (bminy + bmaxy)])
    tb_c_pdf = tb_mid_pdf
    bdy_c_utm = bdy_mid_utm

    best_u, best_c = [0.0, 0.0, 0.0, 0.0], 1e18
    for th_deg in np.linspace(-20, 20, 81):
        c = _cost(_unpack([0.0, th_deg, 0.0, 0.0]), w_bdy=2.5, w_rd=0.5, huber=200.0)
        if c < best_c:
            best_c = c
            best_u = [0.0, float(th_deg), 0.0, 0.0]

    # Stage 1: optimize translation + rotation with generous simplex, scale near nominal
    simp1 = np.array([
        best_u,
        [best_u[0] + 0.02, best_u[1], best_u[2], best_u[3]],
        [best_u[0], best_u[1] + 4.0, best_u[2], best_u[3]],
        [best_u[0], best_u[1], best_u[2] + 0.5, best_u[3]],
        [best_u[0], best_u[1], best_u[2], best_u[3] + 0.5],
    ])
    res = minimize(
        lambda u: _cost(_unpack(u), w_bdy=2.0, w_rd=1.5, huber=120.0),
        x0=best_u,
        method="Nelder-Mead",
        options={"initial_simplex": simp1, "maxiter": 800, "xatol": 1e-4, "fatol": 1e-3},
    )
    # Stage 2: tighten on roads + boundary
    u1 = res.x
    simp2 = np.array([
        u1,
        [u1[0] + 0.005, u1[1], u1[2], u1[3]],
        [u1[0], u1[1] + 1.0, u1[2], u1[3]],
        [u1[0], u1[1], u1[2] + 0.15, u1[3]],
        [u1[0], u1[1], u1[2], u1[3] + 0.15],
    ])
    res2 = minimize(
        lambda u: _cost(_unpack(u), w_bdy=1.0, w_rd=3.0, huber=40.0),
        x0=u1,
        method="Nelder-Mead",
        options={"initial_simplex": simp2, "maxiter": 1000, "xatol": 1e-5, "fatol": 1e-4},
    )
    sc, th, dx, dy = _unpack(res2.x)
    tx = bdy_c_utm[0] + dx - sc * (math.cos(th) * tb_c_pdf[0] - math.sin(th) * tb_c_pdf[1])
    ty = bdy_c_utm[1] + dy - sc * (math.sin(th) * tb_c_pdf[0] + math.cos(th) * tb_c_pdf[1])

    tb_t = _apply_sim(tb_pts, sc, th, tx, ty)
    d_bdy, _ = bdy_tree.query(tb_t)
    rd_t = _apply_sim(rd_pts, sc, th, tx, ty)
    d_rd, _ = road_tree.query(rd_t)
    print(
        f"  Fit p{page_no}: scale={sc:.6f} m/pt (ratio={sc/scale_nom:.5f}), "
        f"theta={math.degrees(th):.4f} deg, tx={tx:.2f}, ty={ty:.2f} | "
        f"bdy_med={np.median(d_bdy):.2f} m, bdy_p90={np.percentile(d_bdy,90):.2f} m, "
        f"rd_med={np.median(d_rd):.2f} m, rd_p90={np.percentile(d_rd,90):.2f} m"
    )
    return {
        "page_no": page_no,
        "scale_nom_m_per_pt": scale_nom,
        "scale_m_per_pt": float(sc),
        "theta_rad": float(th),
        "theta_deg": float(math.degrees(th)),
        "tx": float(tx),
        "ty": float(ty),
        "bdy_med_m": float(np.median(d_bdy)),
        "bdy_p90_m": float(np.percentile(d_bdy, 90)),
        "rd_med_m": float(np.median(d_rd)),
        "rd_p90_m": float(np.percentile(d_rd, 90)),
    }, layers


def _seg_list_to_utm_lines(segs, xf):
    if not segs:
        return []
    arr = np.array([p for s in segs for p in s], dtype=np.float64)
    arr_t = _apply_sim(arr, xf["scale_m_per_pt"], xf["theta_rad"], xf["tx"], xf["ty"])
    out = []
    for i in range(0, len(arr_t), 2):
        p0, p1 = tuple(arr_t[i]), tuple(arr_t[i + 1])
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.2:
            out.append(LineString([p0, p1]))
    return out


def extract_sheet_boundaries(xf_idx: dict, layers: dict, page_no: int, bdy_utm) -> dict:
    """Polygonize Tax Map Boundary + Town Boundary from Index map and label with map text."""
    doc = pymupdf.open(C.MAPS_PDF_PATH)
    page = doc[page_no - 1]
    rot = page.rotation_matrix

    # Collect map labels from text spans (PyMuPDF get_text('dict') returns unrotated PDF coords -> wait: apply rot only if bbox falls outside display page)
    labels = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                t = s["text"].strip()
                if not t or s["size"] < 20:
                    continue
                if re.fullmatch(r"U-?[1-4]|1[0-4]|[1-9]|1A|4A|7A|8A|8B|10A", t, re.I):
                    # PyMuPDF get_text('dict') returns unrotated mediabox coords -> apply page.rotation_matrix!
                    r = pymupdf.Rect(s["bbox"]) * rot
                    cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
                    pt = _apply_sim(np.array([[cx, cy]]), xf_idx["scale_m_per_pt"], xf_idx["theta_rad"], xf_idx["tx"], xf_idx["ty"])[0]
                    labels.append((norm_map_code(t.replace("-", "")), (float(pt[0]), float(pt[1])), float(s["size"])))

    # Print labels found
    print(f"Index p{page_no} map labels ({len(labels)}):", sorted([(l[0], round(l[2], 1)) for l in labels]))

    # Save index layers as GeoJSON for georeferencing detail sheets directly against E911RDS + HYD24P + Town Boundary!
    e911_lines = _seg_list_to_utm_lines(layers.get("_GIS-E911RDS", []), xf_idx)
    hyd_lines = _seg_list_to_utm_lines(layers.get("_GIS-HYD24P", []), xf_idx)
    stm_lines = _seg_list_to_utm_lines(layers.get("Stream", []), xf_idx)
    tb_lines = _seg_list_to_utm_lines(layers.get("Town Boundary", []), xf_idx)
    tmb_lines = _seg_list_to_utm_lines(layers.get("Tax Map Boundary", []), xf_idx)

    # Save as GeoJSON in EPSG:4326
    for name, lines in [
        ("index_e911_roads.geojson", e911_lines),
        ("index_hyd24p.geojson", hyd_lines + stm_lines),
        ("index_town_boundary.geojson", tb_lines),
        ("index_taxmap_boundary.geojson", tmb_lines),
    ]:
        feats = [{"type": "Feature", "properties": {}, "geometry": mapping(to_geo(ls))} for ls in lines]
        with open(os.path.join(C.REF_DIR, name), "w") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)

    # Bridge dashed Tax Map Boundary + Town Boundary in PDF space, also close tiny gaps with 12m polygonize buffer fallback
    bridged_tmb = _bridge_dashed(layers.get("Tax Map Boundary", []), max_gap=32.0, cos_thresh=0.80)
    bridged_tb = _bridge_dashed(layers.get("Town Boundary", []), max_gap=32.0, cos_thresh=0.80)
    all_pdf_segs = []
    for ls in bridged_tmb + bridged_tb:
        cs = list(ls.coords)
        all_pdf_segs.append((cs[0], cs[-1]))
    utm_lines = _seg_list_to_utm_lines(all_pdf_segs, xf_idx)
    # Also include outer town boundary slightly simplified so dashed border gaps never leak
    noded = unary_union(utm_lines + [bdy_utm.boundary])
    polys = [p for p in polygonize(noded) if p.area > 5000]  # > 5000 m^2 (~1.2 ac)
    # Keep polys mostly inside town boundary
    inside = [p for p in polys if p.intersection(bdy_utm.buffer(250)).area / p.area > 0.5]
    print(f"Polygonized {len(polys)} total, {len(inside)} inside town from Index p{page_no} (areas ac: {sorted([round(p.area/C.M2_PER_ACRE,1) for p in inside], reverse=True)[:15]})")

    # Assign labels by containment
    from shapely.geometry import Point
    sheet_polys: Dict[str, Polygon] = {}
    for code, (lx, ly), sz in labels:
        pt = Point(lx, ly)
        hits = [p for p in inside if p.contains(pt)]
        if hits:
            # smallest enclosing polygon
            hits.sort(key=lambda p: p.area)
            p = hits[0]
            if code in sheet_polys:
                sheet_polys[code] = unary_union([sheet_polys[code], p])
            else:
                sheet_polys[code] = p

    feats = []
    for code, g in sorted(sheet_polys.items()):
        feats.append({
            "type": "Feature",
            "properties": {"map_code": code, "area_ac": round(g.area / C.M2_PER_ACRE, 1)},
            "geometry": mapping(to_geo(g)),
        })
    with open(C.SHEET_BOUNDS_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    print(f"Saved {len(feats)} labeled sheet boundaries to {C.SHEET_BOUNDS_GEOJSON}: {sorted(sheet_polys.keys())}")
    return {"labels": [{"code": c, "x": xy[0], "y": xy[1], "size": sz} for c, xy, sz in labels], "n_polys": len(inside)}


def plot_index_qa(xf_idx: dict, layers: dict, roads_utm, hydro_utm, bdy_utm) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(C.QA_DIR)
    fig, ax = plt.subplots(figsize=(10, 12), dpi=130)
    # TIGER town boundary
    for g in (bdy_utm.geoms if hasattr(bdy_utm, "geoms") else [bdy_utm]):
        x, y = g.exterior.xy
        ax.plot(x, y, color="black", lw=1.8, label="TIGER 2302509935")
    for ls in roads_utm:
        for g in (ls.geoms if hasattr(ls, "geoms") else [ls]):
            x, y = g.xy
            ax.plot(x, y, color="#ff9999", lw=0.6, alpha=0.8)
    for ls in _seg_list_to_utm_lines(layers.get("_GIS-E911RDS", []), xf_idx):
        x, y = ls.xy
        ax.plot(x, y, color="#0055cc", lw=0.5, alpha=0.8)
    for ls in _seg_list_to_utm_lines(layers.get("Tax Map Boundary", []), xf_idx):
        x, y = ls.xy
        ax.plot(x, y, color="#00aa44", lw=0.6, alpha=0.8)
    ax.set_aspect("equal")
    ax.set_title(
        f"Canaan Index p{xf_idx['page_no']} vs TIGER | "
        f"bdy_med={xf_idx['bdy_med_m']:.1f}m rd_med={xf_idx['rd_med_m']:.1f}m "
        f"theta={xf_idx['theta_deg']:.3f}°"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(C.QA_DIR, "index_vs_tiger.png"))
    plt.close(fig)


def main():
    roads, hydro, water = export_tiger_references()
    bdy = load_boundary_work()
    # Fit both Index All (p5, whole town, 1"=2640') and Index 1 (p2, south half, 1"=1320')
    xf_all, lay_all = fit_index_page(C.INDEX_PAGE_ALL, roads, bdy, hydro)
    xf_1, lay_1 = fit_index_page(C.INDEX_PAGE_1, roads, bdy, hydro)
    # Use Index All (p5) because it covers the entire town (all 24 sheets!)
    best_xf, best_lay = xf_all, lay_all
    print(f"Selected Index p{best_xf['page_no']} as master reference (whole town)")
    sb_info = extract_sheet_boundaries(best_xf, best_lay, best_xf["page_no"], bdy)
    plot_index_qa(best_xf, best_lay, roads, hydro, bdy)
    ensure_dir(C.REF_DIR)
    with open(C.INDEX_GEOREF_JSON, "w") as f:
        json.dump({"index_all": xf_all, "index_1": xf_1, "selected": best_xf, "sheet_bounds_info": sb_info}, f, indent=2)


if __name__ == "__main__":
    main()
