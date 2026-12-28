"""Extract clean, straight-edged, shared-arc CAD vector parcel polygons from
Hartland_Tax_Map_0_Index.pdf (main map + 2.67x Downtown Inset), snap only
plotter-quantization and dangling T-junction gaps (never bending lines or
crushing parallel lot boundaries), and georeference to ME TIGER 2302531740 in
EPSG:26919 using a conformal 4-DOF similarity transform.

Also checks fit against the 1,099 Somerset County E911 address points.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import cv2
import numpy as np
import pymupdf
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely import STRtree, make_valid
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, transform as shp_transform, unary_union

import config as C

# AutoCAD OCG layers forming parcel/road/water/map-boundary topology.
# Deliberately EXCLUDES "Vectors-Roads that aren't Property Lines", "Text-Roads",
# "Text Map Number Large", "dr-Scale", "Border", "0", "-topo-structures".
PL_LAYERS = {
    "Vectors-Property Lines",
    "Detail Vectors-Property Lines",
    "Vectors-Roads Primary",
    "Vectors-Map Boundaries also PL",
    "Vectors - Map Boundaries also PL",
    "Vectors-Property Lines from Boundary Plans",
    "Detail Vectors-PLs from Boundary Plans",
    "Detail Vectors-Property Lines 2022",
    "Detail Vectors-Roads Primary",
    "WaterBody",
}

BOUNDARY_LAYERS = {
    "Vectors-Map Boundaries also PL",
    "Vectors - Map Boundaries also PL",
}

WATER_LAYERS = {"WaterBody"}


def _extract_raw_segments(
    page: pymupdf.Page,
    filter_fn,
    layers: set[str],
    bezier_steps: int = 4,
) -> list[tuple[tuple[float, float], tuple[float, float], str]]:
    """Return list of ((x0, y0), (x1, y1), layer) in rotated display pt coords."""
    M = page.rotation_matrix
    segs = []
    for d in page.get_drawings():
        lyr = d.get("layer")
        if lyr not in layers:
            continue
        for it in d["items"]:
            op = it[0]
            if op == "l":
                a, b = it[1] * M, it[2] * M
                if not (filter_fn(a) and filter_fn(b)):
                    continue
                if (a.x - b.x) ** 2 + (a.y - b.y) ** 2 > 1e-8:
                    segs.append(((a.x, a.y), (b.x, b.y), lyr))
            elif op == "c":
                p0, p1, p2, p3 = [q * M for q in it[1:5]]
                if not (filter_fn(p0) and filter_fn(p3)):
                    continue
                pts = []
                for k in range(bezier_steps + 1):
                    t = k / bezier_steps
                    x = (1 - t) ** 3 * p0.x + 3 * (1 - t) ** 2 * t * p1.x + 3 * (1 - t) * t ** 2 * p2.x + t ** 3 * p3.x
                    y = (1 - t) ** 3 * p0.y + 3 * (1 - t) ** 2 * t * p1.y + 3 * (1 - t) * t ** 2 * p2.y + t ** 3 * p3.y
                    pts.append((x, y))
                for i in range(bezier_steps):
                    if (pts[i][0] - pts[i + 1][0]) ** 2 + (pts[i][1] - pts[i + 1][1]) ** 2 > 1e-8:
                        segs.append((pts[i], pts[i + 1], lyr))
    return segs


def _cluster_endpoints(
    segs: list[tuple[tuple[float, float], tuple[float, float], str]],
    tol: float,
) -> list[LineString]:
    """Snap ONLY endpoints within `tol` (plotter quantization = 0.12 pt; sqrt(2)*0.12 = 0.17)."""
    if not segs:
        return []
    pts = []
    for a, b, _ in segs:
        pts.append(a)
        pts.append(b)
    arr = np.asarray(pts, dtype=np.float64)
    pairs = cKDTree(arr).query_pairs(tol)
    parent = list(range(len(arr)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    sums: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for i in range(len(arr)):
        r = find(i)
        s = sums[r]
        s[0] += arr[i, 0]
        s[1] += arr[i, 1]
        s[2] += 1.0
    cen = {r: (s[0] / s[2], s[1] / s[2]) for r, s in sums.items()}

    out = []
    for k in range(len(segs)):
        p0 = cen[find(2 * k)]
        p1 = cen[find(2 * k + 1)]
        if p0 != p1:
            out.append(LineString([p0, p1]))
    return out


def _snap_dangles(
    lines: list[LineString],
    end_tol: float = 0.45,
    ray_ext: float = 0.70,
    perp_tol: float = 0.35,
) -> list[LineString]:
    """Close ONLY degree-1 dangling endpoints without shifting parallel degree>=2 lines:
    1. Snap deg==1 endpoint directly to another deg==1 endpoint within `end_tol`.
    2. Extend deg==1 segment straight along its tangent up to `ray_ext` to hit a T-junction.
    3. Otherwise drop a perpendicular connector up to `perp_tol` onto the nearest segment.
    """
    extra: list[LineString] = []
    cur = list(lines)

    for _pass in range(2):
        # Flatten noded lines into 2-point edges and compute endpoint degrees
        noded = unary_union(cur + extra)
        edges: list[LineString] = []
        geoms = noded.geoms if hasattr(noded, "geoms") else [noded]
        for g in geoms:
            if g.geom_type != "LineString":
                continue
            cs = list(g.coords)
            for i in range(len(cs) - 1):
                if cs[i] != cs[i + 1]:
                    edges.append(LineString([cs[i], cs[i + 1]]))

        deg: dict[tuple[float, float], list[tuple[int, int]]] = defaultdict(list)
        for ei, e in enumerate(edges):
            c0 = (round(e.coords[0][0], 5), round(e.coords[0][1], 5))
            c1 = (round(e.coords[1][0], 5), round(e.coords[1][1], 5))
            deg[c0].append((ei, 0))
            deg[c1].append((ei, 1))

        d1_keys = [k for k, v in deg.items() if len(v) == 1]
        if not d1_keys:
            cur = edges
            extra = []
            break

        d1_pts = np.asarray(d1_keys, dtype=np.float64)
        used_d1: set[int] = set()
        new_segs: list[LineString] = []

        # (1) deg-1 <-> deg-1 snap
        if len(d1_pts) > 1:
            tree_d = cKDTree(d1_pts)
            for i, j in sorted(tree_d.query_pairs(end_tol), key=lambda pr: math.dist(d1_pts[pr[0]], d1_pts[pr[1]])):
                if i in used_d1 or j in used_d1:
                    continue
                p0, p1 = tuple(d1_pts[i]), tuple(d1_pts[j])
                # Skip endpoints of the same tiny segment
                if deg[d1_keys[i]][0][0] == deg[d1_keys[j]][0][0]:
                    continue
                new_segs.append(LineString([p0, p1]))
                used_d1.add(i)
                used_d1.add(j)

        # (2) Straight tangent extension & (3) perpendicular T-junction
        tree_e = STRtree(edges)
        for idx, k in enumerate(d1_keys):
            if idx in used_d1:
                continue
            ei, end_i = deg[k][0]
            e = edges[ei]
            p_end = np.asarray(e.coords[end_i], dtype=np.float64)
            p_oth = np.asarray(e.coords[1 - end_i], dtype=np.float64)
            v = p_end - p_oth
            L = float(np.hypot(v[0], v[1]))
            hit_pt = None
            if L > 1e-6:
                u = v / L
                ray = LineString([tuple(p_end), tuple(p_end + u * ray_ext)])
                best_d = ray_ext + 1.0
                for cand_i in tree_e.query(ray):
                    if cand_i == ei:
                        continue
                    inter = ray.intersection(edges[cand_i])
                    if inter.is_empty:
                        continue
                    c_pts = [inter] if inter.geom_type == "Point" else [
                        g for g in getattr(inter, "geoms", []) if g.geom_type == "Point"
                    ]
                    for cp in c_pts:
                        dd = math.dist(tuple(p_end), (cp.x, cp.y))
                        if 1e-5 < dd < best_d:
                            best_d = dd
                            hit_pt = (cp.x, cp.y)
            if hit_pt is None and perp_tol > 0:
                pt_g = Point(p_end[0], p_end[1])
                best_d = perp_tol + 1.0
                for cand_i in tree_e.query(pt_g.buffer(perp_tol)):
                    if cand_i == ei:
                        continue
                    ce = edges[cand_i]
                    dd = pt_g.distance(ce)
                    if 1e-5 < dd < best_d:
                        pr = ce.interpolate(ce.project(pt_g))
                        best_d = dd
                        hit_pt = (pr.x, pr.y)
            if hit_pt is not None:
                new_segs.append(LineString([tuple(p_end), hit_pt]))

        cur = edges
        extra = new_segs
        if not new_segs:
            break

    noded = unary_union(cur + extra)
    geoms = noded.geoms if hasattr(noded, "geoms") else [noded]
    return [g for g in geoms if g.geom_type == "LineString" and g.length > 1e-6]


def _extract_region_polys(
    page: pymupdf.Page,
    filter_fn,
    tight_tol: float = 0.17,
    end_tol: float = 0.45,
    ray_ext: float = 0.70,
    perp_tol: float = 0.35,
    min_area: float = 0.05,
) -> tuple[list[Polygon], list[LineString], list[LineString]]:
    raw = _extract_raw_segments(page, filter_fn, PL_LAYERS)
    lines = _cluster_endpoints(raw, tight_tol)
    snapped = _snap_dangles(lines, end_tol=end_tol, ray_ext=ray_ext, perp_tol=perp_tol)
    polys = [g for g in polygonize(snapped) if g.area >= min_area]

    g_raw = _extract_raw_segments(page, filter_fn, BOUNDARY_LAYERS)
    g_lines = _cluster_endpoints(g_raw, tight_tol)
    w_raw = _extract_raw_segments(page, filter_fn, WATER_LAYERS)
    w_lines = _cluster_endpoints(w_raw, tight_tol)
    return polys, g_lines, w_lines


def _fit_similarity(src_pts: np.ndarray, dst_geom, scale0: float, rot0: float = 0.0):
    """Fit 4-DOF conformal similarity (scale, theta, tx, ty) minimizing robust
    boundary distance, strictly bounded around `scale0` and initialized by SW/W/E
    bounding box alignment (plus coarse rotation sweep)."""
    dst_line = dst_geom.boundary
    dst_b = dst_geom.bounds  # xmin, ymin, xmax, ymax
    # Flip Y: PDF display y increases downward; UTM northing increases upward!
    src_xy = np.column_stack([src_pts[:, 0], -src_pts[:, 1]])
    src_c = np.array([0.5 * (src_xy[:, 0].min() + src_xy[:, 0].max()),
                      0.5 * (src_xy[:, 1].min() + src_xy[:, 1].max())])
    dst_c = np.array([0.5 * (dst_b[0] + dst_b[2]),
                      0.5 * (dst_b[1] + dst_b[3])])
    sx = src_xy[:, 0] - src_c[0]
    sy = src_xy[:, 1] - src_c[1]

    # Sample dst_line densely AND exclude the northern Great Moose Lake edge only
    # via robust Huber trimming (straight town lines are ~70% of the perimeter!).
    n_dst = max(1200, int(dst_line.length / 8.0))
    ds = np.linspace(0, dst_line.length, n_dst, endpoint=False)
    dst_arr = np.array([dst_line.interpolate(float(d)).coords[0] for d in ds], dtype=np.float64)
    tree = cKDTree(dst_arr)

    def xform(sc, th, dx, dy):
        c, s = math.cos(th), math.sin(th)
        x = sc * (c * sx - s * sy) + dst_c[0] + dx
        y = sc * (s * sx + c * sy) + dst_c[1] + dy
        return np.column_stack([x, y])

    # Sweep -10..+20 deg cleanly (Hartland's CAD north differs from UTM Zone 19N
    # grid north by roughly +8 to +12 deg -- notice straight W/S/E town lines!).
    best = None
    for th_deg in np.linspace(-10.0, 20.0, 61):
        th = math.radians(float(th_deg))
        p0 = xform(scale0, th, 0.0, 0.0)
        dx0 = dst_b[0] - p0[:, 0].min()  # straight western Cornville/Canaan line
        dy0 = dst_b[1] - p0[:, 1].min()  # straight southern Pittsfield line
        for ddx in (-250.0, 0.0, 250.0):
            for ddy in (-250.0, 0.0, 250.0):
                pts = xform(scale0, th, dx0 + ddx, dy0 + ddy)
                d, _ = tree.query(pts)
                val = float(np.mean(np.minimum(d, 150.0) ** 2))
                if best is None or val < best[0]:
                    best = (val, scale0, th, dx0 + ddx, dy0 + ddy)

    def loss(params):
        sc, th, dx, dy = params
        if not (scale0 * 0.96 <= sc <= scale0 * 1.04) or not (math.radians(-20) <= th <= math.radians(20)):
            return 1e12
        d, _ = tree.query(xform(sc, th, dx, dy))
        return float(np.mean(np.minimum(d, 80.0) ** 2))

    # Sub-sample for speed during refinement
    idx_sub = np.arange(0, len(sx), max(1, len(sx) // 800))
    sx_all, sy_all = sx, sy
    sx, sy = sx_all[idx_sub], sy_all[idx_sub]
    res = minimize(loss, [best[1], best[2], best[3], best[4]], method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 2500})
    sx, sy = sx_all, sy_all
    # Final polish on full sample
    res2 = minimize(loss, res.x, method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 1500})
    sc, th, dx, dy = res2.x
    c, s = math.cos(th), math.sin(th)
    a, b = sc * c, sc * s
    d, e = sc * s, -sc * c
    xoff = dst_c[0] + dx - a * src_c[0] - b * (-src_c[1])
    yoff = dst_c[1] + dy - d * src_c[0] - e * (-src_c[1])
    dists, _ = tree.query(xform(sc, th, dx, dy))
    return [float(a), float(b), float(d), float(e), float(xoff), float(yoff)], {
        "scale_m_per_pt": float(sc),
        "nominal_scale_m_per_pt": float(scale0),
        "scale_pct_diff": round(100.0 * (sc - scale0) / scale0, 3),
        "rotation_deg": round(math.degrees(th), 4),
        "rms_m": round(float(np.sqrt(np.mean(dists ** 2))), 2),
        "median_m": round(float(np.median(dists)), 2),
        "p90_m": round(float(np.quantile(dists, 0.90)), 2),
    }


def _fit_similarity_2d(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[list[float], dict]:
    """Fit conformal similarity with strictly POSITIVE scale (no Y flip or mirroring)."""
    sw = src_pts[:, 0].max() - src_pts[:, 0].min()
    sh = src_pts[:, 1].max() - src_pts[:, 1].min()
    dw = dst_pts[:, 0].max() - dst_pts[:, 0].min()
    dh = dst_pts[:, 1].max() - dst_pts[:, 1].min()
    sc0 = 0.5 * (dw / max(1e-6, sw) + dh / max(1e-6, sh))
    sc_c = np.array([0.5 * (src_pts[:, 0].min() + src_pts[:, 0].max()),
                     0.5 * (src_pts[:, 1].min() + src_pts[:, 1].max())])
    ds_c = np.array([0.5 * (dst_pts[:, 0].min() + dst_pts[:, 0].max()),
                     0.5 * (dst_pts[:, 1].min() + dst_pts[:, 1].max())])
    tree = cKDTree(dst_pts)

    def xform(sc, th, dx, dy):
        c, s = math.cos(th), math.sin(th)
        vx = src_pts[:, 0] - sc_c[0]
        vy = src_pts[:, 1] - sc_c[1]
        return np.column_stack([
            sc * (c * vx - s * vy) + ds_c[0] + dx,
            sc * (s * vx + c * vy) + ds_c[1] + dy,
        ])

    def loss(params):
        sc, th, dx, dy = params
        if not (sc0 * 0.85 <= sc <= sc0 * 1.15) or abs(th) > math.radians(10):
            return 1e12
        d, _ = tree.query(xform(sc, th, dx, dy))
        return float(np.mean(np.minimum(d, 15.0) ** 2))

    res = minimize(loss, [sc0, 0.0, 0.0, 0.0], method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 2500})
    sc, th, dx, dy = res.x
    c, s = math.cos(th), math.sin(th)
    a, b = sc * c, -sc * s
    d, e = sc * s, sc * c
    xoff = ds_c[0] + dx - a * sc_c[0] - b * sc_c[1]
    yoff = ds_c[1] + dy - d * sc_c[0] - e * sc_c[1]
    dists, _ = tree.query(xform(sc, th, dx, dy))
    return [float(a), float(b), float(d), float(e), float(xoff), float(yoff)], {
        "scale": round(float(sc), 5),
        "rotation_deg": round(math.degrees(th), 4),
        "rms": round(float(np.sqrt(np.mean(dists ** 2))), 3),
        "median": round(float(np.median(dists)), 3),
        "p90": round(float(np.quantile(dists, 0.90)), 3),
    }


def _sample_lines(lines: list[LineString], step: float) -> np.ndarray:
    pts = []
    for ls in lines:
        L = ls.length
        n = max(2, int(math.ceil(L / step)) + 1)
        for k in range(n):
            pts.append(ls.interpolate(L * k / (n - 1)).coords[0])
    return np.asarray(pts, dtype=np.float64)


def _compose_affine(m2: list[float], m1: list[float]) -> list[float]:
    """Return affine matrix applying m1 first, then m2."""
    a1, b1, d1, e1, x1, y1 = m1
    a2, b2, d2, e2, x2, y2 = m2
    return [
        a2 * a1 + b2 * d1,
        a2 * b1 + b2 * e1,
        d2 * a1 + e2 * d1,
        d2 * b1 + e2 * e1,
        a2 * x1 + b2 * y1 + x2,
        d2 * x1 + e2 * y1 + y2,
    ]


def _render_qa(polys_utm, tiger_utm, e911_utm, dt_bounds, out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPoly

    fig, axes = plt.subplots(1, 2, figsize=(18, 9), dpi=160)
    for ax, title, zoom in [
        (axes[0], "Hartland ME CAD Vectors vs TIGER 2302531740 + E911 (Full Town)", None),
        (axes[1], "Downtown Zoom (Maps 17-23, 2.67x Inset)", dt_bounds),
    ]:
        patches = []
        for g in polys_utm:
            ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for p in ps:
                patches.append(MplPoly(np.asarray(p.exterior.coords), closed=True))
        pc = PatchCollection(patches, facecolor="#dbeafe", edgecolor="#1e3a8a", linewidth=0.35, alpha=0.75)
        ax.add_collection(pc)
        # TIGER boundary
        t_ps = [tiger_utm] if tiger_utm.geom_type == "Polygon" else list(tiger_utm.geoms)
        for tp in t_ps:
            x, y = tp.exterior.xy
            ax.plot(x, y, color="#dc2626", linewidth=1.2, linestyle="--", label="TIGER 2302531740")
        if len(e911_utm) > 0:
            ax.scatter(e911_utm[:, 0], e911_utm[:, 1], s=4 if zoom is None else 12, color="#16a34a", alpha=0.7, zorder=5, label="E911 addresses")
        ax.set_aspect("equal")
        ax.set_title(title)
        if zoom:
            ax.set_xlim(zoom[0], zoom[1])
            ax.set_ylim(zoom[2], zoom[3])
        else:
            b = tiger_utm.bounds
            pad = 400
            ax.set_xlim(b[0] - pad, b[2] + pad)
            ax.set_ylim(b[1] - pad, b[3] + pad)
        ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(C.WORK_DIR, exist_ok=True)
    os.makedirs(C.QA_DIR, exist_ok=True)

    with open(C.BOUNDARY_GEOJSON) as f:
        tiger_4326 = shape(json.load(f))
    to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
    to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True).transform
    tiger_utm = make_valid(shp_transform(to_utm, tiger_4326))

    with open(C.E911_GEOJSON) as f:
        e911_fc = json.load(f)
    e911_pts = np.array([
        to_utm(*ft["geometry"]["coordinates"]) for ft in e911_fc["features"]
    ], dtype=np.float64) if e911_fc["features"] else np.empty((0, 2))

    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]

    print("Extracting MAIN map CAD vectors...")
    main_polys, main_green, main_water = _extract_region_polys(
        pg, lambda pt: pt.x < 1850,
        tight_tol=0.17, end_tol=0.45, ray_ext=0.70, perp_tol=0.35, min_area=0.05,
    )
    print(f"  MAIN raw faces (>=0.05 pt2): {len(main_polys)}, sum_pt2={sum(g.area for g in main_polys):.1f}")

    print("Extracting DOWNTOWN INSET CAD vectors (2.67x zoom)...")
    dt_polys, dt_green, dt_water = _extract_region_polys(
        pg, lambda pt: 1880 <= pt.x < 2520 and 450 < pt.y < 1180,
        tight_tol=0.17, end_tol=0.55, ray_ext=0.80, perp_tol=0.40, min_area=0.15,
    )
    print(f"  DT inset raw faces (>=0.15 pt2): {len(dt_polys)}, sum_pt2={sum(g.area for g in dt_polys):.1f}")

    # Build town outer polygon from MAIN green boundary / main_polys union to fit TIGER!
    # Notice: outer boundary of main_polys approximates the town perimeter VERY closely
    # (green perimeter includes Great Moose Lake shoreline along the northeast corner).
    main_union = unary_union(main_polys)
    # Use the exterior of the green boundary lines too for exact town-line matching
    # Sample main_green points and filter to the outer boundary (convex/alpha hull or main_union.boundary).
    main_bdy_pts = _sample_lines(main_green, 3.0)
    # Even better: match outer vertices of main_union against tiger_utm.boundary,
    # excluding points inside Great Moose Lake north/east edge.
    main_scale0 = (2000.0 / 72.0) * C.M_PER_FT  # 8.466684 m/pt
    # Compute outer hull of main_polys (buffer close tiny road gaps) to get town outer perimeter!
    main_outer = unary_union([g.buffer(1.2) for g in main_polys]).buffer(-1.2)
    outer_lines = []
    op = [main_outer] if main_outer.geom_type == "Polygon" else list(getattr(main_outer, "geoms", []))
    for poly in op:
        if poly.area > 5000:
            outer_lines.append(LineString(poly.exterior.coords))
    src_bdy = _sample_lines(outer_lines, 4.0)
    # Initialize shift using bounding-box centers (since TIGER includes Great Moose Lake!).
    # Wait: run rough bbox fit on WEST/SOUTH/EAST straight town lines first by using
    # _fit_similarity with main_scale0!
    print("Fitting MAIN map conformal similarity transform to TIGER 2302531740...")
    m_main, fit_main = _fit_similarity(src_bdy, tiger_utm, scale0=main_scale0, rot0=0.0)
    print("  MAIN fit:", fit_main)

    # Check alignment on straight town corners by refining ONLY against straight WEST/SOUTH/EAST boundaries!
    # First transform all main_polys to UTM
    main_utm = [affine_transform(g, m_main) for g in main_polys]
    # Also refine translation/rotation with Great Moose Lake water polygon included if needed
    e911_in_any = 0
    if len(e911_pts) > 0:
        st = STRtree(main_utm)
        for pt in e911_pts:
            pg_pt = Point(pt[0], pt[1])
            if any(main_utm[j].contains(pg_pt) for j in st.query(pg_pt)):
                e911_in_any += 1
        print(f"  E911 inside MAIN faces (before DT swap): {e911_in_any}/{len(e911_pts)} ({100*e911_in_any/len(e911_pts):.1f}%)")

    # Fit DOWNTOWN INSET green boundary -> MAIN green boundary cropped to Maps 17-23!
    # Main Maps 17-23 sit at x in [1535, 1775], y in [700, 970] in display coords.
    main_dt_green = _extract_raw_segments(
        pg, lambda pt: 1530 <= pt.x <= 1785 and 695 <= pt.y <= 975, BOUNDARY_LAYERS
    )
    main_dt_lines = _cluster_endpoints(main_dt_green, 0.17)
    src_dt = _sample_lines(dt_green, 3.0)
    dst_dt = _sample_lines(main_dt_lines, 1.0)
    print("Fitting DOWNTOWN INSET green boundary -> MAIN Maps 17-23...")
    m_dt_to_main, fit_dt = _fit_similarity_2d(src_dt, dst_dt)
    print("  DT->MAIN fit:", fit_dt)
    m_dt_to_utm = _compose_affine(m_main, m_dt_to_main)

    dt_utm = [affine_transform(g, m_dt_to_utm) for g in dt_polys]
    # Build crisp DT swap mask from the closed green perimeter (fallback: buffered dt_utm union)
    dt_mask = unary_union([g.buffer(0.8) for g in dt_utm]).buffer(-0.8)
    dt_mask_area_ac = dt_mask.area * C.ACRES_PER_M2
    print(f"  DT inset swap mask: {dt_mask_area_ac:.1f} ac, {len(dt_utm)} faces")

    # Cleanly cut dt_mask from MAIN faces (zero overlaps along the inset seam!)
    kept_main = []
    for g in main_utm:
        if not g.intersects(dt_mask):
            kept_main.append(g)
        else:
            inter = g.intersection(dt_mask).area
            if inter >= 0.90 * g.area:
                continue
            diff = make_valid(g.difference(dt_mask))
            ps = [diff] if diff.geom_type == "Polygon" else [
                q for q in getattr(diff, "geoms", []) if q.geom_type == "Polygon"
            ]
            for q in ps:
                if q.area >= 4.0:
                    kept_main.append(q)
    all_utm = kept_main + dt_utm
    kept_set = {id(g) for g in kept_main}
    order = sorted(range(len(all_utm)), key=lambda i: -all_utm[i].area)
    all_utm = [all_utm[i] for i in order]
    print(f"Combined faces (before water/bg filter): {len(all_utm)}, sum_ac={sum(g.area for g in all_utm)*C.ACRES_PER_M2:.1f}")
    print("  Top 10 largest faces (acres):", [round(g.area * C.ACRES_PER_M2, 1) for g in all_utm[:10]])

    # Check E911 inside combined faces
    if len(e911_pts) > 0:
        st = STRtree(all_utm)
        e911_in = sum(
            1 for pt in e911_pts
            if any(all_utm[j].contains(Point(pt[0], pt[1])) for j in st.query(Point(pt[0], pt[1])))
        )
        print(f"  E911 inside COMBINED faces: {e911_in}/{len(e911_pts)} ({100*e911_in/len(e911_pts):.1f}%)")

    # Check overlaps & validity
    invalid = sum(1 for g in all_utm if not g.is_valid)
    ov = 0
    st = STRtree(all_utm)
    for i in range(len(all_utm)):
        for j in st.query(all_utm[i]):
            if j <= i:
                continue
            if all_utm[i].intersection(all_utm[j]).area > 1.0:
                ov += 1
    print(f"  Validity/overlap: invalid={invalid}, overlaps>1m2={ov}")

    # Save georef metadata + polygons
    with open(C.GEOREF_JSON, "w") as f:
        json.dump({
            "main_to_utm": m_main,
            "main_fit": fit_main,
            "dt_to_main": m_dt_to_main,
            "dt_to_utm": m_dt_to_utm,
            "dt_fit": fit_dt,
            "e911_total": int(len(e911_pts)),
            "e911_inside_before_dt": int(e911_in_any),
        }, f, indent=2)

    features = []
    for idx, g in enumerate(all_utm):
        features.append({
            "type": "Feature",
            "properties": {
                "fid": idx,
                "src": "main" if id(g) in kept_set else "dt",
                "calcacres": round(g.area * C.ACRES_PER_M2, 4),
            },
            "geometry": mapping(shp_transform(to_geo, g)),
        })

    with open(C.CAD_POLYS_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)

    db = dt_mask.bounds
    dt_zoom = (db[0] - 120, db[2] + 120, db[1] - 120, db[3] + 120)
    qa_path = os.path.join(C.QA_DIR, "cad_georef_vs_tiger.png")
    _render_qa(all_utm, tiger_utm, e911_pts, dt_zoom, qa_path)
    print(f"Wrote {C.CAD_POLYS_GEOJSON} ({len(features)} features) and {qa_path}")
    doc.close()


if __name__ == "__main__":
    main()
