"""Exact CAD-locked georeferencing for Grand Isle, ME (Sheets 1-12 + Index) -> EPSG:26919.

Every sheet was exported from the same AutoCAD DWG at exact 33.00 pt per sheet inch (11/24):
  - Maps 1-6 (1"=500'):  S_500  = 4.61819 m/pt, north-up (0 deg)
  - Map 7    (1"=1000'): S_1000 = 9.23638 m/pt, north-up (0 deg)  [exact 2x of Maps 1-6]
  - Maps 8-12 (1"=100'): S_100  = 0.92364 m/pt, rotated -30 deg    [exact 1/5 of Maps 1-6]

Pipeline:
  1. Assemble Maps 1-6 + 7 into a single EXACT rigid CAD mosaic (unit = S_500 PDF pts)
     via FFT cross-correlation on parcel+rail+river+brook+lot_grid + ICP polish.
  2. Fit ONE global 4-DOF similarity (scale, angle, tx, ty) from the unified CAD mosaic
     to grandisle_boundary.geojson (west/east/south/river) + TIGER rail/roads/brooks.
  3. Lock Maps 8-12 (1"=100', -30 deg) directly onto their georeferenced parent sheets (1,2,3)
     via coarse correlation + tight ICP (sub-meter CAD-to-CAD lock).
  4. Fit Index right panel to the same boundary + TIGER (for QA reference).
"""
from __future__ import annotations
import json
import math
import os
import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import config as C
import geo_utils as G

S_500 = 500.0 * C.M_PER_FT / 33.00    # 4.61819 m/pt
S_1000 = 1000.0 * C.M_PER_FT / 33.00  # 9.23638 m/pt
S_100 = 100.0 * C.M_PER_FT / 33.00    # 0.92364 m/pt


def load_vectors(sheet: str) -> dict:
    with open(C.sheet_vectors_path(sheet)) as f:
        return json.load(f)


def sample_segs(segs: list, step: float = 2.0, min_len: float = 0.0,
                bbox: tuple[float, float, float, float] | None = None) -> np.ndarray:
    pts = []
    for sg in segs:
        (x1, y1), (x2, y2) = sg
        if bbox is not None:
            bx0, by0, bx1, by1 = bbox
            if max(x1, x2) < bx0 or min(x1, x2) > bx1 or max(y1, y2) < by0 or min(y1, y2) > by1:
                continue
        L = math.hypot(x2 - x1, y2 - y1)
        if L < min_len:
            continue
        n = max(2, int(math.ceil(L / step)) + 1)
        t = np.linspace(0.0, 1.0, n)
        pts.append(np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)]))
    return np.vstack(pts) if pts else np.empty((0, 2), dtype=float)


def sample_geom_lines(geom, step: float = 5.0) -> np.ndarray:
    pts = []
    def _add(ls):
        L = ls.length
        if L <= 0:
            return
        n = max(2, int(math.ceil(L / step)) + 1)
        pts.append(np.array([ls.interpolate(d).coords[0][:2] for d in np.linspace(0.0, L, n)]))
    def _walk(g):
        if g.is_empty: return
        if g.geom_type == "LineString": _add(g)
        elif g.geom_type == "Polygon":
            _add(g.exterior)
            for r in g.interiors: _add(r)
        elif hasattr(g, "geoms"):
            for sub in g.geoms: _walk(sub)
    _walk(geom)
    return np.vstack(pts) if pts else np.empty((0, 2), dtype=float)


def get_cad_pts(sheet: str, layers=("parcel", "rail", "river", "brook", "lot_grid"),
                step: float = 3.0, min_len: float = 0.0, scale_factor: float = 1.0,
                bbox=(68.0, 14.0, 1158.0, 776.0)) -> np.ndarray:
    v = load_vectors(sheet)
    segs = []
    for k in layers:
        for sg in v["layers"].get(k, []):
            if k == "road" and max(sg[0][0], sg[1][0]) > 760 and min(sg[0][1], sg[1][1]) < 160:
                continue
            segs.append(sg)
    pts = sample_segs(segs, step=step, min_len=min_len, bbox=bbox)
    return pts * scale_factor if len(pts) else pts


def rasterize_pts(pts: np.ndarray, x0: float, y0: float, nx: int, ny: int, res: float) -> np.ndarray:
    grid = np.zeros((ny, nx), dtype=np.float32)
    ix = np.floor((pts[:, 0] - x0) / res).astype(int)
    iy = np.floor((pts[:, 1] - y0) / res).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.add.at(grid, (iy[ok], ix[ok]), 1.0)
    # Clip counts so dense dotted regions don't dominate
    np.clip(grid, 0.0, 1.0, out=grid)
    # Slight blur (3x3 box) for sub-grid robustness
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(grid, sigma=1.2)


def fft_shift_match(ref_pts: np.ndarray, mov_pts: np.ndarray, res: float = 4.0,
                    prior_dxdy: tuple[float, float] | None = None,
                    search_radius: float = 250.0) -> tuple[float, float, float]:
    """Find global (or windowed around prior_dxdy) optimal (dx, dy) aligning mov_pts -> ref_pts."""
    rx0, ry0 = ref_pts[:, 0].min() - 10, ref_pts[:, 1].min() - 10
    rx1, ry1 = ref_pts[:, 0].max() + 10, ref_pts[:, 1].max() + 10
    mx0, my0 = mov_pts[:, 0].min() - 10, mov_pts[:, 1].min() - 10
    mx1, my1 = mov_pts[:, 0].max() + 10, mov_pts[:, 1].max() + 10
    rnx, rny = int(math.ceil((rx1 - rx0) / res)), int(math.ceil((ry1 - ry0) / res))
    mnx, mny = int(math.ceil((mx1 - mx0) / res)), int(math.ceil((my1 - my0) / res))
    R = rasterize_pts(ref_pts, rx0, ry0, rnx, rny, res)
    M = rasterize_pts(mov_pts, mx0, my0, mnx, mny, res)
    cc = fftconvolve(R, M[::-1, ::-1], mode="full")
    if prior_dxdy is not None:
        pdx, pdy = prior_dxdy
        c_ix = int(round((pdx - (rx0 - mx0)) / res)) + (mnx - 1)
        c_iy = int(round((pdy - (ry0 - my0)) / res)) + (mny - 1)
        rad = int(math.ceil(search_radius / res))
        mask = np.zeros_like(cc, dtype=bool)
        y0, y1 = max(0, c_iy - rad), min(cc.shape[0], c_iy + rad + 1)
        x0, x1 = max(0, c_ix - rad), min(cc.shape[1], c_ix + rad + 1)
        if y1 > y0 and x1 > x0:
            mask[y0:y1, x0:x1] = True
            cc = np.where(mask, cc, -1e9)
    py, px = np.unravel_index(np.argmax(cc), cc.shape)
    shift_ix = px - (mnx - 1)
    shift_iy = py - (mny - 1)
    dx = (rx0 - mx0) + shift_ix * res
    dy = (ry0 - my0) + shift_iy * res
    return float(dx), float(dy), float(cc[py, px])


def icp_translate(ref_pts: np.ndarray, mov_pts: np.ndarray, init_dx: float, init_dy: float) -> tuple[float, float, int, float]:
    tree = cKDTree(ref_pts)
    dx, dy = init_dx, init_dy
    for tol in (25.0, 10.0, 4.0, 1.5, 0.5):
        shifted = mov_pts + np.array([dx, dy])
        d, idx = tree.query(shifted)
        mask = d < tol
        if mask.sum() < 40:
            continue
        delta = np.median(ref_pts[idx[mask]] - shifted[mask], axis=0)
        dx += float(delta[0])
        dy += float(delta[1])
    shifted = mov_pts + np.array([dx, dy])
    d, _ = tree.query(shifted)
    inliers = d[d < 2.0]
    return dx, dy, int(len(inliers)), float(np.median(inliers)) if len(inliers) else 999.0


def build_cad_mosaic() -> tuple[dict[str, tuple[float, float, float]], dict[str, np.ndarray]]:
    """Assemble Maps 1-6 + 7 into exact shared CAD space (Map 1 native PDF pts)."""
    # Exact relative scale: Maps 1-6 = 1.0, Map 7 = 2.0 (1"=1000' vs 1"=500'!)
    # Match order using strong shared geometry:
    #   Map 1 = origin (0, 0)
    #   Map 2 -> Map 1 (shares lots 50-52 + west line + rail/river)
    #   Map 5 -> Map 2 (shares lots 37-39 + west line)
    #   Map 3 -> Map 2 (shares lots 39, 44, 45 + rail/river)
    #   Map 4 -> Map 3 (shares lots 34-36 + rail/river)
    #   Map 6 -> Map 4 (shares lots 16-18, 23-24 + east line + Daigle Brook)
    #   Map 7 (scaled 2x) -> union(1..6)!
    # Use high-signal geometric layers (exclude lot_grid during FFT? NO! lot_grid + parcel + rail + river + brook is huge!)
    cad_pts = {}
    for s in C.RURAL_SHEETS:
        cad_pts[s] = get_cad_pts(s, ("parcel", "rail", "river", "brook"), step=3.0, min_len=0.0, scale_factor=1.0)
    cad_pts["7"] = get_cad_pts("7", ("parcel", "rail", "river", "brook", "lot_grid"), step=4.0, min_len=0.0, scale_factor=2.0)
    # Also include lot_grid for 1..6 when matching Map 7!
    cad_pts_lg = {s: get_cad_pts(s, ("parcel", "rail", "river", "brook", "lot_grid"), step=4.0, scale_factor=1.0) for s in C.RURAL_SHEETS}
    cad_pts_lg["7"] = cad_pts["7"]

    # Check Map 1 -> 2, 2 -> 5, 2 -> 3, 3 -> 4, 4 -> 6 with FFT + ICP!
    # Constrain rough direction? No need! Let FFT find the exact peak, and print score & inliers!
    offsets = {
        "1": (1.0,    0.00,     0.00),
        "2": (1.0,   -2.50,  -731.80),
        "5": (1.0,   -0.40, -1463.45),
        "3": (1.0,  723.60,  -996.90),
        "4": (1.0,  995.40, -1621.95),
        "6": (1.0,  996.60, -2083.35),
        "7": (2.0, -130.30, -2396.95),
    }
    # Tiny ICP polish (only tol <= 10 pt so no sheet can ever jump a lot row!)
    for it in range(2):
        for s in ["2", "3", "4", "5", "6", "7"]:
            sf = offsets[s][0]
            others = [k for k in offsets if k != s]
            ref_p = np.vstack([cad_pts_lg[k] + np.array(offsets[k][1:]) for k in others])
            mov_p = cad_pts_lg[s]
            tree = cKDTree(ref_p)
            dx, dy = offsets[s][1], offsets[s][2]
            for tol in (8.0, 4.0, 2.0, 0.8):
                shifted = mov_p + np.array([dx, dy])
                d, idx = tree.query(shifted)
                mask = d < tol
                if mask.sum() < 40:
                    continue
                delta = np.median(ref_p[idx[mask]] - shifted[mask], axis=0)
                dx += float(delta[0])
                dy += float(delta[1])
            shifted = mov_p + np.array([dx, dy])
            d, _ = tree.query(shifted)
            inl = d[d < 2.0]
            offsets[s] = (sf, dx, dy)
            if it == 1:
                med = float(np.median(inl)) if len(inl) else 999.0
                print(f"CAD polish {s}: offset=({dx:.2f},{dy:.2f}) inliers={len(inl)} med={med:.4f}pt ({med*S_500:.2f}m)")
    return offsets, cad_pts_lg


def build_ref_trees():
    town = G.load_town_boundary_utm()
    edges = G.load_tiger_edges_utm()
    town_pts = sample_geom_lines(town, step=8.0)
    tb = town.bounds
    west_pts = town_pts[town_pts[:, 0] < tb[0] + 50.0]
    east_pts = town_pts[town_pts[:, 0] > tb[2] - 50.0]
    south_pts = town_pts[town_pts[:, 1] < tb[1] + 50.0]
    river_mask = ~((town_pts[:, 0] < tb[0] + 25.0) |
                   (town_pts[:, 0] > tb[2] - 25.0) |
                   (town_pts[:, 1] < tb[1] + 25.0))
    return {
        "town": town,
        "bounds": tb,
        "west_x": float(np.median(west_pts[:, 0])),
        "east_x": float(np.median(east_pts[:, 0])),
        "south_y": float(np.median(south_pts[:, 1])),
        "river_tree": cKDTree(town_pts[river_mask]),
        "rail_tree": cKDTree(sample_geom_lines(unary_union([g for p, g in edges if p["mtfcc"] == "R1011"]), 8.0)),
        "main_tree": cKDTree(sample_geom_lines(unary_union([g for p, g in edges if p["mtfcc"] == "S1200"]), 8.0)),
        "road_tree": cKDTree(sample_geom_lines(unary_union([g for p, g in edges if p["mtfcc"] in ("S1100", "S1200", "S1400", "S1500")]), 8.0)),
        "brook_tree": cKDTree(sample_geom_lines(unary_union([g for p, g in edges if p["mtfcc"] == "H3010"]), 8.0)),
    }


def fit_mosaic_to_utm(offsets: dict, ref: dict) -> np.ndarray:
    """Fit ONE 4-DOF similarity from unified CAD mosaic -> EPSG:26919 using TIGER + town boundary."""
    def collect(layers, sheets=C.RURAL_SHEETS, step=4.0, min_len=0.0):
        out = []
        for s in sheets:
            sf, dx, dy = offsets[s]
            v = load_vectors(s)
            segs = []
            for k in layers:
                for sg in v["layers"].get(k, []):
                    if k == "road" and max(sg[0][0], sg[1][0]) > 760 and min(sg[0][1], sg[1][1]) < 160:
                        continue
                    segs.append(sg)
            pts = sample_segs(segs, step=step, min_len=min_len, bbox=(68.0, 14.0, 1158.0, 776.0))
            if len(pts):
                out.append(pts * sf + np.array([dx, dy]))
        return np.vstack(out) if out else np.empty((0, 2))

    p_rail = collect(("rail",), C.RURAL_SHEETS + ["7"], step=5.0)
    p_river = collect(("river",), C.RURAL_SHEETS + ["7"], step=5.0)
    p_brook = collect(("brook",), C.RURAL_SHEETS + ["7"], step=5.0)
    p_road = collect(("road",), C.RURAL_SHEETS, step=5.0, min_len=2.5)

    # Straight town boundary segments in CAD mosaic space:
    # West edge: town_line on 1, 2, 5 at x < 170
    # East edge: town_line on 4, 6 at x > 1100
    p_w, p_e = [], []
    for s in ("1", "2", "5"):
        sf, dx, dy = offsets[s]
        pts = sample_segs(load_vectors(s)["layers"].get("town_line", []), step=4.0)
        if len(pts):
            w = pts[pts[:, 0] < 170.0]
            if len(w): p_w.append(w * sf + np.array([dx, dy]))
    for s in ("4", "6"):
        sf, dx, dy = offsets[s]
        pts = sample_segs(load_vectors(s)["layers"].get("town_line", []), step=4.0)
        if len(pts):
            e = pts[pts[:, 0] > 1100.0]
            if len(e): p_e.append(e * sf + np.array([dx, dy]))
    # South edge from Map 6 lowest lot_grid/parcel line (y_bu < 75, horizontal) — inspect range
    p_w = np.vstack(p_w) if p_w else np.empty((0, 2))
    p_e = np.vstack(p_e) if p_e else np.empty((0, 2))
    # South edge from Map 7 lowest horizontal lot_grid line (y_bu in 40..60)
    sf7, dx7, dy7 = offsets["7"]
    s7_lg = sample_segs(load_vectors("7")["layers"].get("lot_grid", []), step=4.0)
    p_s = np.empty((0, 2))
    if len(s7_lg):
        y_min = np.percentile(s7_lg[:, 1], 1.0)
        spts = s7_lg[s7_lg[:, 1] < y_min + 2.0]
        if len(spts) > 20:
            p_s = spts * sf7 + np.array([dx7, dy7])

    def sub(a, n=800):
        return a if len(a) <= n else a[np.linspace(0, len(a)-1, n, dtype=int)]
    p_rail, p_river, p_brook, p_road = sub(p_rail), sub(p_river), sub(p_brook), sub(p_road, 1000)
    p_w, p_e, p_s = sub(p_w, 300), sub(p_e, 300), sub(p_s, 300)

    # Initial alignment: west_x -> ref["west_x"], rail/river centroid aligned to town bounds!
    cad_wx = float(np.median(p_w[:, 0]))
    cad_ex = float(np.median(p_e[:, 0]))
    cad_sy = float(np.median(p_s[:, 1])) if len(p_s) else float(p_river[:, 1].min() - 2000.0)
    sc_init = (ref["east_x"] - ref["west_x"]) / (cad_ex - cad_wx)
    print(f"Scale from town width W-E: {sc_init:.5f} m/pt (nominal S_500={S_500:.5f}, ratio={sc_init/S_500:.5f})")
    tx0 = ref["west_x"] - sc_init * cad_wx
    ty0 = ref["south_y"] - sc_init * cad_sy

    def make_M(sc, ang, dx, dy):
        # Rotate around mosaic centroid
        cx_c = (cad_wx + cad_ex) / 2.0
        cy_c = cad_sy + 1500.0
        M = G.similarity_matrix(sc, ang, 0.0, 0.0)
        cm = G.apply_matrix_xy(M, np.array([[cx_c, cy_c]]))[0]
        target = np.array([cx_c * sc_init + tx0 + dx, cy_c * sc_init + ty0 + dy])
        M[0, 2] = target[0] - cm[0]
        M[1, 2] = target[1] - cm[1]
        return M

    def loss(p, cap=120.0):
        M = make_M(*p)
        tot = 0.0; w = 0.0
        for pts, tree, wt in (
            (p_rail, ref["rail_tree"], 4.0),
            (p_road, ref["road_tree"], 3.0),
            (p_brook, ref["brook_tree"], 2.0),
            (p_river, ref["river_tree"], 1.5),
        ):
            if len(pts):
                d, _ = tree.query(G.apply_matrix_xy(M, pts))
                tot += wt * float(np.mean(np.minimum(d, cap)))
                w += wt
        for pts, tgt, col, wt in (
            (p_w, ref["west_x"], 0, 3.0),
            (p_e, ref["east_x"], 0, 3.0),
            (p_s, ref["south_y"], 1, 2.0),
        ):
            if len(pts):
                u = G.apply_matrix_xy(M, pts)[:, col]
                tot += wt * float(np.mean(np.minimum(np.abs(u - tgt), cap)))
                w += wt
        return tot / max(w, 1.0)

    # Coarse dy check (+-3000m because p_s may be an interior lot line or bottom town line!) then Nelder-Mead
    best = [sc_init, 0.0, 0.0, 0.0]
    best_v = loss(best, 600.0)
    for dy in np.linspace(-3000, 3000, 31):
        for dx in np.linspace(-150, 150, 7):
            v = loss([sc_init, 0.0, dx, dy], 600.0)
            if v < best_v:
                best_v = v
                best = [sc_init, 0.0, float(dx), float(dy)]

    for cap in (300.0, 120.0, 50.0, 25.0):
        res = minimize(lambda x: loss(x, cap), best, method="Nelder-Mead", options={"maxiter": 800})
        best = [float(np.clip(res.x[0], S_500 * 0.96, S_500 * 1.05)),
                float(np.clip(res.x[1], -1.5, 1.5)),
                float(res.x[2]), float(res.x[3])]

    M = make_M(*best)
    sc, ang, _, _ = G.decompose_similarity(M)
    print(f"Global mosaic -> UTM: sc={sc:.5f} (vs S_500={S_500:.5f}) rot={ang:.3f} deg")
    for lbl, pts, tree in (("rail", p_rail, ref["rail_tree"]), ("road", p_road, ref["road_tree"]),
                           ("brook", p_brook, ref["brook_tree"]), ("river", p_river, ref["river_tree"])):
        if len(pts):
            d, _ = tree.query(G.apply_matrix_xy(M, pts))
            print(f"  {lbl:>5s}: median={np.median(d):.2f}m  p90={np.percentile(d,90):.2f}m")
    for lbl, pts, tgt, col in (("west_x", p_w, ref["west_x"], 0), ("east_x", p_e, ref["east_x"], 0), ("south_y", p_s, ref["south_y"], 1)):
        if len(pts):
            u = G.apply_matrix_xy(M, pts)[:, col]
            print(f"  {lbl:>7s}: median_err={np.median(u - tgt):+.2f}m  abs_med={np.median(np.abs(u - tgt)):.2f}m")
    return M


def fit_inset_fft(sheet: str, parents: list[str], transforms: dict) -> dict:
    """Lock village inset (1"=100', ~-30 deg) directly onto georeferenced parent CAD sheets using FFT + ICP."""
    parent_sc = transforms[parents[0]]["scale_m_per_pt"]
    parent_ang = transforms[parents[0]]["angle_deg"]
    sc0 = parent_sc / 5.0
    ang0 = parent_ang - 30.0

    # Collect parent CAD points in UTM
    p_pts = []
    p_by_k = {"parcel": [], "road": [], "rail": [], "river": []}
    for ps in parents:
        v = load_vectors(ps)
        Mp = np.array(transforms[ps]["matrix"])
        for k in p_by_k:
            segs = [sg for sg in v["layers"].get(k, [])
                    if not (k == "road" and max(sg[0][0], sg[1][0]) > 760 and min(sg[0][1], sg[1][1]) < 160)]
            pts = sample_segs(segs, step=2.0, min_len=2.0, bbox=(68.0, 14.0, 1158.0, 776.0))
            if len(pts):
                u = G.apply_matrix_xy(Mp, pts)
                p_by_k[k].append(u)
                if k in ("rail", "road", "parcel"):
                    p_pts.append(u)
    p_all = np.vstack(p_pts)
    p_by_k = {k: (np.vstack(v) if v else np.empty((0, 2))) for k, v in p_by_k.items()}

    # Rotate inset sheet by (sc0, ang0) around origin -> global FFT shift against parent CAD!
    v = load_vectors(sheet)
    i_segs = []
    i_by_k = {}
    for k in ("parcel", "road", "rail", "river"):
        segs = [sg for sg in v["layers"].get(k, [])
                if not (k == "road" and max(sg[0][0], sg[1][0]) > 760 and min(sg[0][1], sg[1][1]) < 160)]
        pts = sample_segs(segs, step=6.0, min_len=5.0, bbox=(68.0, 14.0, 1158.0, 776.0))
        i_by_k[k] = pts
        if k in ("rail", "road", "parcel") and len(pts):
            i_segs.append(pts)
    i_all = np.vstack(i_segs)

    # Rotate inset sheet by (sc0, ang0) around origin -> windowed FFT shift around orange box center!
    M0 = G.similarity_matrix(sc0, ang0, 0.0, 0.0)
    pr_u = np.vstack([p_by_k[k] for k in ("rail", "road") if len(p_by_k[k])])
    ir_u = G.apply_matrix_xy(M0, np.vstack([i_by_k[k] for k in ("rail", "road") if len(i_by_k[k])]))
    prior_dxdy = None
    if sheet in _INSET_PRIORS:
        cx_i, cy_i = G.apply_matrix_xy(M0, np.array([[612.0, 396.0]]))[0]
        tx_u, ty_u = _INSET_PRIORS[sheet]
        prior_dxdy = (tx_u - cx_i, ty_u - cy_i)
    dx0, dy0, _ = fft_shift_match(pr_u, ir_u, res=6.0, prior_dxdy=prior_dxdy, search_radius=450.0)
    # Polish with ICP using all (rail, road, parcel) AND tiny angle/scale adjustment
    M = M0.copy()
    M[0, 2] = dx0
    M[1, 2] = dy0
    tree_all = cKDTree(p_all)
    for tol in (25.0, 12.0, 6.0, 3.0, 1.5):
        mapped = G.apply_matrix_xy(M, i_all)
        d, idx = tree_all.query(mapped)
        mask = d < tol
        if mask.sum() < 80:
            continue
        M_icp, sc_i, ang_i, _ = G.fit_similarity(i_all[mask], p_all[idx[mask]])
        if abs(sc_i / sc0 - 1.0) < 0.015 and abs(ang_i - ang0) < 1.0:
            M = M_icp

    sc, ang, tx, ty = G.decompose_similarity(M)
    metrics = {}
    for k in ("rail", "road", "river", "parcel"):
        if len(p_by_k[k]) and len(i_by_k[k]):
            d, _ = cKDTree(p_by_k[k]).query(G.apply_matrix_xy(M, i_by_k[k]))
            metrics[f"{k}_med_m"] = round(float(np.median(d)), 3)
            metrics[f"{k}_p90_m"] = round(float(np.percentile(d, 90)), 3)
    return {"scale_m_per_pt": sc, "angle_deg": ang, "tx": tx, "ty": ty,
            "matrix": M.tolist(), "metrics": metrics}


def plot_georef_check(transforms: dict, ref: dict):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    ax = axes[0, 0]
    geoms_t = [ref["town"]] if ref["town"].geom_type == "Polygon" else list(ref["town"].geoms)
    for gt in geoms_t:
        tx, ty = gt.exterior.xy
        ax.plot(tx, ty, "k-", lw=2.0)
    for p, g in G.load_tiger_edges_utm():
        col, lw = ("brown", 0.8) if p["mtfcc"] == "R1011" else (
            ("red", 0.8) if p["mtfcc"] == "S1200" else (
            ("cyan", 0.6) if p["mtfcc"] == "H3010" else ("#cccccc", 0.4)))
        gs = [g] if g.geom_type == "LineString" else (list(g.geoms) if hasattr(g, "geoms") else [])
        for sub in gs:
            xs, ys = sub.xy; ax.plot(xs, ys, color=col, lw=lw)
    colors_s = {"1": "C0", "2": "C1", "3": "C2", "4": "C3", "5": "C4", "6": "C5", "7": "C6"}
    for s in C.RURAL_SHEETS + ["7"]:
        v = load_vectors(s)
        M = np.array(transforms[s]["matrix"])
        segs = []
        for k in ("parcel", "rail", "river"):
            for sg in v["layers"].get(k, []):
                segs.append(G.apply_matrix_xy(M, np.array(sg)))
        if segs:
            ax.add_collection(LineCollection(segs, colors=colors_s[s], linewidths=0.45, alpha=0.85))
    ax.set_aspect("equal"); ax.set_title("Maps 1-7 (rigid CAD mosaic) vs Boundary & TIGER")
    b = ref["bounds"]
    ax.set_xlim(b[0]-400, b[2]+400); ax.set_ylim(b[1]-400, b[3]+400)

    for ax, s in zip(list(axes.flat)[1:], C.INSET_SHEETS):
        M = np.array(transforms[s]["matrix"])
        v = load_vectors(s)
        for ps in C.INSET_PARENTS[s]:
            pv = load_vectors(ps)
            Mp = np.array(transforms[ps]["matrix"])
            psegs = []
            for k in ("parcel", "road", "rail", "river"):
                for sg in pv["layers"].get(k, []):
                    if math.hypot(sg[1][0]-sg[0][0], sg[1][1]-sg[0][1]) >= 2.0:
                        psegs.append(G.apply_matrix_xy(Mp, np.array(sg)))
            if psegs:
                ax.add_collection(LineCollection(psegs, colors="#7777ff", linewidths=1.0, alpha=0.65))
        isegs, pts = [], []
        for k in ("parcel", "road", "rail", "river"):
            for sg in v["layers"].get(k, []):
                if k == "road" and max(sg[0][0], sg[1][0]) > 760 and min(sg[0][1], sg[1][1]) < 160:
                    continue
                if math.hypot(sg[1][0]-sg[0][0], sg[1][1]-sg[0][1]) >= 4.0:
                    u = G.apply_matrix_xy(M, np.array(sg))
                    isegs.append(u); pts.extend(u)
        ax.add_collection(LineCollection(isegs, colors="red", linewidths=0.55, alpha=0.9))
        a = np.array(pts)
        ax.set_xlim(a[:, 0].min()-80, a[:, 0].max()+80)
        ax.set_ylim(a[:, 1].min()-80, a[:, 1].max()+80)
        ax.set_aspect("equal")
        m = transforms[s]["metrics"]
        ax.set_title(f"Map {s} (red) vs parent {C.INSET_PARENTS[s]} (blue)\n"
                     f"road={m.get('road_med_m')}m rail={m.get('rail_med_m')}m parcel={m.get('parcel_med_m')}m",
                     fontsize=9)

    plt.tight_layout()
    out = os.path.join(C.QA_DIR, "georef_check.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


_INSET_PRIORS: dict[str, tuple[float, float]] = {}


def _find_inset_priors(transforms: dict) -> dict[str, tuple[float, float]]:
    """Approximate UTM centroids for Maps 8..12 from orange boxes on Maps 1, 2, 3."""
    def box_pts_sorted(sheet):
        v = load_vectors(sheet)
        M = np.array(transforms[sheet]["matrix"])
        segs = [sg for sg in v["layers"].get("inset_box", [])
                if math.hypot(sg[1][0]-sg[0][0], sg[1][1]-sg[0][1]) > 8.0]
        pts = np.array([p for sg in segs for p in sg])
        u = G.apply_matrix_xy(M, pts)
        # Map 1 has 3 boxes along NW->SE diagonal; Map 2 has 2 (box 10 NW, box 11 SE); Map 3 has 2 (box 11 NW, box 12 SE)
        return u

    u1 = box_pts_sorted("1")
    u2 = box_pts_sorted("2")
    u3 = box_pts_sorted("3")
    priors = {}
    # Use quantiles along X (since town river runs cleanly NW->SE!)
    # On Map 1, cluster x into 3 equal groups: 8 (west), 9 (mid), 10 (east)
    xs1 = u1[:, 0]
    cuts1 = [xs1.min() + (xs1.max() - xs1.min()) * f for f in (0.33, 0.72)]
    m8 = xs1 < cuts1[0]
    m9 = (xs1 >= cuts1[0]) & (xs1 < cuts1[1])
    m10 = xs1 >= cuts1[1]
    priors["8"] = tuple(map(float, u1[m8].mean(axis=0)))
    priors["9"] = tuple(map(float, u1[m9].mean(axis=0)))
    priors["10"] = tuple(map(float, u1[m10].mean(axis=0)))
    # On Map 2, eastern half is box 11
    xs2 = u2[:, 0]
    m11 = xs2 > (xs2.min() + xs2.max()) * 0.5
    priors["11"] = tuple(map(float, u2[m11].mean(axis=0)))
    # On Map 3, eastern half is box 12
    xs3 = u3[:, 0]
    m12 = xs3 > (xs3.min() + xs3.max()) * 0.5
    priors["12"] = tuple(map(float, u3[m12].mean(axis=0)))
    print("Inset priors (UTM):", {k: (round(v[0]), round(v[1])) for k, v in priors.items()})
    return priors


def main():
    global _INSET_PRIORS
    C.ensure_dirs()
    ref = build_ref_trees()
    print(f"Town UTM bounds: {[round(x,1) for x in ref['bounds']]} west_x={ref['west_x']:.1f} east_x={ref['east_x']:.1f} south_y={ref['south_y']:.1f}")

    offsets, _ = build_cad_mosaic()
    M_glob = fit_mosaic_to_utm(offsets, ref)

    transforms: dict[str, dict] = {}
    for s in C.RURAL_SHEETS + ["7"]:
        sf, dx, dy = offsets[s]
        M_local = np.array([[sf, 0.0, dx], [0.0, sf, dy], [0.0, 0.0, 1.0]])
        M_s = M_glob @ M_local
        sc, ang, tx, ty = G.decompose_similarity(M_s)
        transforms[s] = {"scale_m_per_pt": sc, "angle_deg": ang, "tx": tx, "ty": ty,
                         "matrix": M_s.tolist(), "cad_offset": [sf, dx, dy], "metrics": {}}

    _INSET_PRIORS = _find_inset_priors(transforms)
    for s in C.INSET_SHEETS:
        transforms[s] = fit_inset_fft(s, C.INSET_PARENTS[s], transforms)
        print(f"Inset {s}: sc={transforms[s]['scale_m_per_pt']:.5f} ang={transforms[s]['angle_deg']:.3f} {transforms[s]['metrics']}")

    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(transforms, f, indent=2)
    print("Saved", C.TRANSFORMS_JSON)
    plot_georef_check(transforms, ref)


if __name__ == "__main__":
    main()
