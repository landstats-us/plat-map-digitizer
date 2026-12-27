"""Two-stage georeferencing of all 24 Canaan tax map sheets into EPSG:26919.

Stage 1: Align north-up 1"=500' rural sheets (01-14, U4) against Index All E911 roads,
         HYD24P streams/ponds, Town Boundary, and Tax Map Boundaries at exact /VP scale.
Stage 2: Align village/pond 1"=100' inset sheets (U1-U3, 01A, 04A, 07A, 08A, 08B, 10A)
         directly against Stage 1 parent-sheet parcel boundaries + E911 + HYD24P shoreline
         (with full 360-degree theta scan for rotated sheets 7A, 8A, 8B, 10A).
"""
from __future__ import annotations
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.geometry import LineString, shape

import config as C
from geo_utils import ensure_dir, load_boundary_work, to_work


def _load_geojson_lines_utm(path: str) -> List[LineString]:
    with open(path) as f:
        fc = json.load(f)
    out = []
    for ft in fc["features"]:
        g = to_work(shape(ft["geometry"]))
        if g.geom_type == "LineString":
            out.append(g)
        elif g.geom_type == "MultiLineString":
            out.extend(g.geoms)
    return out


def _sample_lines(lines: List[LineString], step: float = 8.0, max_pts: int = 40000) -> np.ndarray:
    pts = []
    for ls in lines:
        L = ls.length
        if L <= 0:
            continue
        n = max(1, int(math.ceil(L / step)))
        for k in range(n + 1):
            p = ls.interpolate(k / n, normalized=True)
            pts.append((p.x, p.y))
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) > max_pts:
        arr = arr[np.linspace(0, len(arr) - 1, max_pts, dtype=int)]
    return arr


def _sample_segs(segs: list, step: float = 4.0, max_pts: int = 6000) -> np.ndarray:
    pts = []
    for x0, y0, x1, y1 in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.5:
            continue
        n = max(1, int(math.ceil(L / step)))
        for k in range(n + 1):
            t = k / n
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) > max_pts:
        arr = arr[np.linspace(0, len(arr) - 1, max_pts, dtype=int)]
    return arr


def _apply_sim(pts: np.ndarray, scale: float, theta_rad: float, tx: float, ty: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    x = pts[:, 0]
    y = -pts[:, 1]
    return np.column_stack([scale * (c * x - s * y) + tx, scale * (s * x + c * y) + ty])


def _extract_road_corridor_pts(segs: list) -> np.ndarray:
    items = []
    for x0, y0, x1, y1 in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 10.0:
            continue
        items.append((x0, y0, x1, y1, (x1 - x0) / L, (y1 - y0) / L, L))
    if not items:
        return np.zeros((0, 2), dtype=np.float64)
    spts, sdir, sidx = [], [], []
    for i, (x0, y0, x1, y1, ux, uy, L) in enumerate(items):
        n = max(1, int(math.ceil(L / 8.0)))
        for k in range(n + 1):
            t = k / n
            spts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
            sdir.append((ux, uy))
            sidx.append(i)
    arr = np.asarray(spts, dtype=np.float64)
    dirs = np.asarray(sdir, dtype=np.float64)
    idxs = np.asarray(sidx, dtype=np.int32)
    tree = cKDTree(arr)
    center_pts = []
    for k in range(len(arr)):
        p, d = arr[k], dirs[k]
        for j in tree.query_ball_point(p, 35.0):
            if idxs[j] == idxs[k]:
                continue
            v = arr[j] - p
            dist = float(np.linalg.norm(v))
            if dist < 3.5 or dist > 35.0:
                continue
            if abs(float(np.dot(d, dirs[j]))) < 0.94:
                continue
            if abs(float(v[0] * (-d[1]) + v[1] * d[0])) >= 0.85 * dist:
                center_pts.append(0.5 * (p + arr[j]))
                break
    if not center_pts:
        return np.zeros((0, 2), dtype=np.float64)
    out = np.asarray(center_pts, dtype=np.float64)
    return out[np.linspace(0, len(out) - 1, min(len(out), 4000), dtype=int)]


def _build_dt_grid(ref_arr: np.ndarray, x_min, x_max, y_min, y_max, cell: float, cap_m: float):
    nx = int(math.ceil((x_max - x_min) / cell))
    ny = int(math.ceil((y_max - y_min) / cell))
    grid = np.ones((ny, nx), dtype=np.uint8)
    if len(ref_arr) > 0:
        ix = np.floor((ref_arr[:, 0] - x_min) / cell).astype(int)
        iy = np.floor((ref_arr[:, 1] - y_min) / cell).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        grid[iy[ok], ix[ok]] = 0
    return np.minimum(distance_transform_edt(grid) * cell, cap_m), nx, ny


def _fit_rural_sheet(sd: dict, anchor_xy, e911_pts, hyd_pts, tmb_pts, tb_pts, tiger_rd_pts, base_theta_deg=10.0) -> dict:
    sid = sd["sheet_id"]
    scale = sd["m_per_pt_nom"]
    # Sanity: Map 13 prints 1"=500' but VP says 489.1'/in — use printed 500/72 if closer to nominal town grid
    if sid == "13":
        scale = (500.0 / 72.0) * C.M_PER_FT
    segs = sd["segments"]["boundary"] + sd["segments"]["medium"]
    rc_pts = _extract_road_corridor_pts(sd["segments"]["boundary"])
    all_pts = _sample_segs(segs, step=5.0, max_pts=4500)
    mid_pdf = np.array([0.5 * (all_pts[:, 0].min() + all_pts[:, 0].max()), -0.5 * (all_pts[:, 1].min() + all_pts[:, 1].max())])

    ax, ay = anchor_xy
    win_r = 3000.0

    def _crop(arr):
        if len(arr) == 0:
            return arr
        return arr[(np.abs(arr[:, 0] - ax) <= win_r) & (np.abs(arr[:, 1] - ay) <= win_r)]

    loc_rd = _crop(e911_pts)
    if len(loc_rd) < 20:
        loc_rd = _crop(tiger_rd_pts)
    loc_hy = _crop(hyd_pts)
    loc_tmb = _crop(tmb_pts)
    loc_tb = _crop(tb_pts)
    ref_all = np.vstack([a for a in (loc_rd, loc_hy, loc_tb, loc_tmb) if len(a) > 0])
    rd_tree = cKDTree(loc_rd) if len(loc_rd) > 0 else None
    all_tree = cKDTree(ref_all)

    cell = 20.0
    x_min, x_max = ax - win_r, ax + win_r
    y_min, y_max = ay - win_r, ay + win_r
    dt_rd, nx, ny = _build_dt_grid(loc_rd, x_min, x_max, y_min, y_max, cell, 200.0)
    dt_all, _, _ = _build_dt_grid(ref_all, x_min, x_max, y_min, y_max, cell, 200.0)
    use_rc = len(rc_pts) >= 40 and sid not in ("13", "14")
    q_pts = (rc_pts[::max(1, len(rc_pts) // 250)] if use_rc else all_pts[::max(1, len(all_pts) // 400)])
    dt_search = (0.7 * dt_rd + 0.3 * dt_all) if use_rc else dt_all

    qx = q_pts[:, 0] - mid_pdf[0]
    qy = -q_pts[:, 1] - mid_pdf[1]
    dxs = np.arange(-1000.0, 1001.0, 60.0)
    dys = np.arange(-1000.0, 1001.0, 60.0)
    gxx, gyy = np.meshgrid(dxs, dys, indexing="xy")
    sx = np.round(gxx.ravel() / cell).astype(np.int32)
    sy = np.round(gyy.ravel() / cell).astype(np.int32)

    top_cands = []
    for th_deg in np.linspace(base_theta_deg - 4.0, base_theta_deg + 4.0, 17):
        th = math.radians(th_deg)
        c, s = math.cos(th), math.sin(th)
        bx = np.floor((scale * (c * qx - s * qy) + ax - x_min) / cell).astype(np.int32)
        by = np.floor((scale * (s * qx + c * qy) + ay - y_min) / cell).astype(np.int32)
        ix = bx[None, :] + sx[:, None]
        iy = by[None, :] + sy[:, None]
        inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        vals = np.where(inb, dt_search[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], 220.0)
        if use_rc:
            sc_vec = vals.mean(axis=1)
        else:
            k = max(1, int(0.45 * vals.shape[1]))
            sc_vec = np.partition(vals, k, axis=1)[:, :k].mean(axis=1)
        bi = int(np.argmin(sc_vec))
        top_cands.append((float(sc_vec[bi]), float(th_deg), float(gxx.ravel()[bi]), float(gyy.ravel()[bi])))
    top_cands.sort()

    rc_sub = rc_pts[::max(1, len(rc_pts) // 600)] if len(rc_pts) else np.zeros((0, 2))
    all_sub = all_pts[::max(1, len(all_pts) // 800)]

    def _exact_cost(u):
        th_deg, dx, dy = u
        th = math.radians(th_deg)
        c, s = math.cos(th), math.sin(th)
        def _tf(p):
            x, y = p[:, 0] - mid_pdf[0], -p[:, 1] - mid_pdf[1]
            return np.column_stack([scale * (c * x - s * y) + ax + dx, scale * (s * x + c * y) + ay + dy])
        cost = 0.0
        if rd_tree is not None and use_rc:
            d, _ = rd_tree.query(_tf(rc_sub))
            cost += 1.5 * float(np.mean(np.minimum(d, 35.0) + 0.05 * d))
            d_a, _ = all_tree.query(_tf(all_sub))
            k = max(10, int(0.30 * len(d_a)))
            cost += 0.5 * float(np.mean(np.minimum(np.sort(d_a)[:k], 35.0)))
        else:
            d_a, _ = all_tree.query(_tf(all_sub))
            k = max(10, int(0.40 * len(d_a)))
            cost += 2.0 * float(np.mean(np.minimum(np.sort(d_a)[:k], 40.0) + 0.05 * np.sort(d_a)[:k]))
        return cost

    best = (1e18, base_theta_deg, 0.0, 0.0)
    for _, th0, dx0, dy0 in top_cands[:5]:
        simp = np.array([[th0, dx0, dy0], [th0 + 1.0, dx0, dy0], [th0, dx0 + 35.0, dy0], [th0, dx0, dy0 + 35.0]])
        res = minimize(_exact_cost, [th0, dx0, dy0], method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 400, "xatol": 1e-3, "fatol": 1e-3})
        if res.fun < best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(res.x[2]))

    _, th_d, dx_f, dy_f = best
    th_f = math.radians(th_d)
    c, s = math.cos(th_f), math.sin(th_f)
    tx_f = ax + dx_f - scale * (c * mid_pdf[0] - s * mid_pdf[1])
    ty_f = ay + dy_f - scale * (s * mid_pdf[0] + c * mid_pdf[1])
    rc_med = float(np.median(rd_tree.query(_apply_sim(rc_pts, scale, th_f, tx_f, ty_f))[0])) if (rd_tree is not None and len(rc_pts)) else None
    all_p25 = float(np.percentile(all_tree.query(_apply_sim(all_pts, scale, th_f, tx_f, ty_f))[0], 25))
    return {
        "sheet_id": sid, "map_code": sd["map_code"], "stage": 1,
        "scale_m_per_pt": scale, "ft_per_in": sd["ft_per_in"],
        "theta_rad": th_f, "theta_deg": th_d, "tx": tx_f, "ty": ty_f,
        "anchor_xy": [ax, ay], "n_rc_pts": int(len(rc_pts)),
        "rc_med_m": rc_med, "all_p25_m": all_p25, "cost": best[0],
    }


def _fit_inset_against_parents(
    sd: dict,
    anchor_xy: Tuple[float, float],
    parent_utm_pts: np.ndarray,
    e911_pts: np.ndarray,
    hyd_pts: np.ndarray,
    theta_range_deg: Tuple[float, float, int],
    win_r: float = 950.0,
) -> dict:
    """Align a 1"=100' inset directly onto georeferenced parent-sheet parcel lines + E911 + HYD24P."""
    sid = sd["sheet_id"]
    scale = sd["m_per_pt_nom"]
    segs = sd["segments"]["boundary"]
    if len(segs) < 100:
        segs = segs + sd["segments"]["medium"]
    all_pts = _sample_segs(segs, step=6.0, max_pts=3000)
    mid_pdf = np.array([0.5 * (all_pts[:, 0].min() + all_pts[:, 0].max()), -0.5 * (all_pts[:, 1].min() + all_pts[:, 1].max())])

    ax, ay = anchor_xy

    def _crop(arr):
        if len(arr) == 0:
            return arr
        return arr[(np.abs(arr[:, 0] - ax) <= win_r) & (np.abs(arr[:, 1] - ay) <= win_r)]

    loc_par = _crop(parent_utm_pts)
    loc_rd = _crop(e911_pts)
    loc_hy = _crop(hyd_pts)
    ref_comb = np.vstack([a for a in (loc_par, loc_hy, loc_rd) if len(a) > 0])
    par_tree = cKDTree(loc_par) if len(loc_par) > 0 else cKDTree(ref_comb)
    comb_tree = cKDTree(ref_comb)

    cell = 8.0
    x_min, x_max = ax - win_r, ax + win_r
    y_min, y_max = ay - win_r, ay + win_r
    dt_par, nx, ny = _build_dt_grid(loc_par if len(loc_par) > 0 else ref_comb, x_min, x_max, y_min, y_max, cell, 120.0)

    q_pts = all_pts[::max(1, len(all_pts) // 280)]
    qx = q_pts[:, 0] - mid_pdf[0]
    qy = -q_pts[:, 1] - mid_pdf[1]
    step_xy = 24.0 if win_r > 700 else 16.0
    span_xy = win_r * 0.72
    dxs = np.arange(-span_xy, span_xy + 1, step_xy)
    dys = np.arange(-span_xy, span_xy + 1, step_xy)
    gxx, gyy = np.meshgrid(dxs, dys, indexing="xy")
    sx = np.round(gxx.ravel() / cell).astype(np.int32)
    sy = np.round(gyy.ravel() / cell).astype(np.int32)

    th0_r, th1_r, n_th = theta_range_deg
    top_cands = []
    for th_deg in np.linspace(th0_r, th1_r, n_th):
        th = math.radians(th_deg)
        c, s = math.cos(th), math.sin(th)
        bx = np.floor((scale * (c * qx - s * qy) + ax - x_min) / cell).astype(np.int32)
        by = np.floor((scale * (s * qx + c * qy) + ay - y_min) / cell).astype(np.int32)
        ix = bx[None, :] + sx[:, None]
        iy = by[None, :] + sy[:, None]
        inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        vals = np.where(inb, dt_par[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], 140.0)
        # Use trimmed lower 70% mean (some subdivided lot lines only exist on the 1"=100' inset!)
        k = max(10, int(0.70 * vals.shape[1]))
        sc_vec = np.partition(vals, k, axis=1)[:, :k].mean(axis=1)
        bi = int(np.argmin(sc_vec))
        top_cands.append((float(sc_vec[bi]), float(th_deg), float(gxx.ravel()[bi]), float(gyy.ravel()[bi])))

    top_cands.sort()
    all_sub = all_pts[::max(1, len(all_pts) // 800)]

    def _exact_cost(u):
        th_deg, dx, dy = u
        th = math.radians(th_deg)
        c, s = math.cos(th), math.sin(th)
        x, y = all_sub[:, 0] - mid_pdf[0], -all_sub[:, 1] - mid_pdf[1]
        pts_t = np.column_stack([scale * (c * x - s * y) + ax + dx, scale * (s * x + c * y) + ay + dy])
        d_p, _ = par_tree.query(pts_t)
        d_c, _ = comb_tree.query(pts_t)
        k = max(10, int(0.65 * len(d_p)))
        return 1.2 * float(np.mean(np.minimum(np.sort(d_p)[:k], 25.0) + 0.05 * np.sort(d_p)[:k])) + 0.5 * float(np.mean(np.minimum(np.sort(d_c)[:k], 20.0)))

    best = (1e18, top_cands[0][1], top_cands[0][2], top_cands[0][3])
    for _, th0, dx0, dy0 in top_cands[:8]:
        simp = np.array([[th0, dx0, dy0], [th0 + 2.0, dx0, dy0], [th0, dx0 + 18.0, dy0], [th0, dx0, dy0 + 18.0]])
        res = minimize(_exact_cost, [th0, dx0, dy0], method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 500, "xatol": 1e-3, "fatol": 1e-3})
        if res.fun < best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(res.x[2]))

    _, th_d, dx_f, dy_f = best
    th_f = math.radians(th_d)
    c, s = math.cos(th_f), math.sin(th_f)
    tx_f = ax + dx_f - scale * (c * mid_pdf[0] - s * mid_pdf[1])
    ty_f = ay + dy_f - scale * (s * mid_pdf[0] + c * mid_pdf[1])
    d_par, _ = par_tree.query(_apply_sim(all_pts, scale, th_f, tx_f, ty_f))
    return {
        "sheet_id": sid, "map_code": sd["map_code"], "stage": 2,
        "scale_m_per_pt": scale, "ft_per_in": sd["ft_per_in"],
        "theta_rad": th_f, "theta_deg": th_d, "tx": tx_f, "ty": ty_f,
        "anchor_xy": [ax, ay], "n_rc_pts": 0,
        "rc_med_m": float(np.median(d_par)),
        "all_p25_m": float(np.percentile(d_par, 25)),
        "cost": best[0],
    }


def _sheet_segs_to_utm_pts(sd: dict, xf: dict, step: float = 4.0) -> np.ndarray:
    segs = sd["segments"]["boundary"] + sd["segments"]["subdiv"]
    pts_pdf = _sample_segs(segs, step=step, max_pts=25000)
    if len(pts_pdf) == 0:
        return np.zeros((0, 2))
    return _apply_sim(pts_pdf, xf["scale_m_per_pt"], xf["theta_rad"], xf["tx"], xf["ty"])


def _parent_mention_utm(parent_sid: str, keyword: str, transforms: dict) -> Tuple[float, float] | None:
    import pymupdf
    doc = pymupdf.open(C.MAPS_PDF_PATH)
    pno = C.SHEET_BY_ID[parent_sid]["page_no"]
    page = doc[pno - 1]
    rot = page.rotation_matrix
    hits = page.search_for(keyword)
    if not hits:
        return None
    r = hits[0] * rot
    cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
    xf = transforms[parent_sid]
    pt = _apply_sim(np.array([[cx, cy]]), xf["scale_m_per_pt"], xf["theta_rad"], xf["tx"], xf["ty"])[0]
    return (float(pt[0]), float(pt[1]))


def plot_georef_qa(transforms: dict, bdy_utm, e911_lines) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(C.QA_DIR)
    fig, ax = plt.subplots(figsize=(11, 14), dpi=130)
    for g in (bdy_utm.geoms if hasattr(bdy_utm, "geoms") else [bdy_utm]):
        x, y = g.exterior.xy
        ax.plot(x, y, color="black", lw=1.6, zorder=10)
    for ls in e911_lines:
        x, y = ls.xy
        ax.plot(x, y, color="#bbbbbb", lw=0.6, zorder=1)
    cmap = plt.cm.tab20
    for i, sid in enumerate(C.SHEET_IDS):
        xf = transforms[sid]
        with open(os.path.join(C.SHEETS_RAW_DIR, f"{sid}.json")) as f:
            sd = json.load(f)
        col = cmap(i % 20)
        xs, ys = [], []
        c, s = math.cos(xf["theta_rad"]), math.sin(xf["theta_rad"])
        sc, tx, ty = xf["scale_m_per_pt"], xf["tx"], xf["ty"]
        for x0, y0, x1, y1 in sd["segments"]["boundary"]:
            xs.extend([sc * (c * x0 - s * (-y0)) + tx, sc * (c * x1 - s * (-y1)) + tx, None])
            ys.extend([sc * (s * x0 + c * (-y0)) + ty, sc * (s * x1 + c * (-y1)) + ty, None])
        ax.plot(xs, ys, color=col, lw=0.45, alpha=0.9, zorder=6 if sd["priority"] == 2 else 3)
        vx, vy = [v for v in xs if v is not None], [v for v in ys if v is not None]
        if vx:
            ax.text(np.median(vx), np.median(vy), sid, fontsize=7.5, fontweight="bold", color=col,
                    ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=12)
    ax.set_aspect("equal")
    ax.set_title("Canaan 24 Sheets Two-Stage Georef vs E911 & TIGER 2302509935")
    fig.tight_layout()
    fig.savefig(os.path.join(C.QA_DIR, "georef_sheets_vs_tiger.png"))
    plt.close(fig)

    # Also save zoomed-in inset QA (3x3 grid for U1, U2, U3, 01A, 04A, 07A, 08A, 08B, 10A vs parent sheets!)
    insets = ["U1", "U2", "U3", "01A", "04A", "07A", "08A", "08B", "10A"]
    parents_map = {
        "U1": ["U4", "04", "05", "07"], "U2": ["U4", "07"], "U3": ["U4", "07"],
        "01A": ["01"], "04A": ["04"], "07A": ["07"], "08A": ["08", "10"], "08B": ["08", "10"], "10A": ["10"],
    }
    fig, axes = plt.subplots(3, 3, figsize=(15, 14), dpi=120)
    for ax_i, sid in zip(axes.ravel(), insets):
        for psid in parents_map[sid]:
            with open(os.path.join(C.SHEETS_RAW_DIR, f"{psid}.json")) as f:
                psd = json.load(f)
            pxf = transforms[psid]
            c, s = math.cos(pxf["theta_rad"]), math.sin(pxf["theta_rad"])
            sc, tx, ty = pxf["scale_m_per_pt"], pxf["tx"], pxf["ty"]
            xs, ys = [], []
            for x0, y0, x1, y1 in psd["segments"]["boundary"]:
                xs.extend([sc * (c * x0 - s * (-y0)) + tx, sc * (c * x1 - s * (-y1)) + tx, None])
                ys.extend([sc * (s * x0 + c * (-y0)) + ty, sc * (s * x1 + c * (-y1)) + ty, None])
            ax_i.plot(xs, ys, color="#888888", lw=0.7, alpha=0.8)
        with open(os.path.join(C.SHEETS_RAW_DIR, f"{sid}.json")) as f:
            sd = json.load(f)
        xf = transforms[sid]
        c, s = math.cos(xf["theta_rad"]), math.sin(xf["theta_rad"])
        sc, tx, ty = xf["scale_m_per_pt"], xf["tx"], xf["ty"]
        xs, ys = [], []
        for x0, y0, x1, y1 in sd["segments"]["boundary"]:
            xs.extend([sc * (c * x0 - s * (-y0)) + tx, sc * (c * x1 - s * (-y1)) + tx, None])
            ys.extend([sc * (s * x0 + c * (-y0)) + ty, sc * (s * x1 + c * (-y1)) + ty, None])
        ax_i.plot(xs, ys, color="#e31a1c", lw=0.9, alpha=0.95)
        vx = [v for v in xs if v is not None]
        vy = [v for v in ys if v is not None]
        if vx:
            pad = 120.0
            ax_i.set_xlim(min(vx) - pad, max(vx) + pad)
            ax_i.set_ylim(min(vy) - pad, max(vy) + pad)
        ax_i.set_aspect("equal")
        ax_i.set_title(f"{sid} (θ={xf['theta_deg']:.1f}°, par_med={xf['rc_med_m']:.1f}m)", fontsize=10)
        ax_i.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(C.QA_DIR, "inset_georef_qa.png"))
    plt.close(fig)


def main():
    with open(C.INDEX_GEOREF_JSON) as f:
        idx_info = json.load(f)
    anchors: Dict[str, List[Tuple[float, float]]] = {}
    for lab in idx_info["sheet_bounds_info"]["labels"]:
        anchors.setdefault(lab["code"], []).append((lab["x"], lab["y"]))

    e911_lines = _load_geojson_lines_utm(os.path.join(C.REF_DIR, "index_e911_roads.geojson"))
    hyd_lines = _load_geojson_lines_utm(os.path.join(C.REF_DIR, "index_hyd24p.geojson"))
    tmb_lines = _load_geojson_lines_utm(os.path.join(C.REF_DIR, "index_taxmap_boundary.geojson"))
    tb_lines = _load_geojson_lines_utm(os.path.join(C.REF_DIR, "index_town_boundary.geojson"))
    tiger_roads = _load_geojson_lines_utm(os.path.join(C.REF_DIR, "tiger_roads.geojson"))

    e911_pts = _sample_lines(e911_lines, step=8.0)
    hyd_pts = _sample_lines(hyd_lines, step=10.0)
    tmb_pts = _sample_lines(tmb_lines, step=10.0)
    tb_pts = _sample_lines(tb_lines, step=10.0)
    tiger_rd_pts = _sample_lines(tiger_roads, step=10.0)

    transforms = {}
    raw_cache = {}
    for sid in C.SHEET_IDS:
        with open(os.path.join(C.SHEETS_RAW_DIR, f"{sid}.json")) as f:
            raw_cache[sid] = json.load(f)

    # STAGE 1: North-up 1"=500' sheets
    stage1_ids = ["U4", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14"]
    print("=== STAGE 1: Rural 1\"=500' + U4 ===")
    for sid in stage1_ids:
        sd = raw_cache[sid]
        pts_a = anchors[sd["map_code"]]
        ax, ay = float(np.mean([p[0] for p in pts_a])), float(np.mean([p[1] for p in pts_a]))
        xf = _fit_rural_sheet(sd, (ax, ay), e911_pts, hyd_pts, tmb_pts, tb_pts, tiger_rd_pts, base_theta_deg=10.0)
        transforms[sid] = xf
        rc_s = f"{xf['rc_med_m']:.1f}m" if xf["rc_med_m"] is not None else "n/a"
        print(f"  {sid:3s}: theta={xf['theta_deg']:6.2f}° | rc_med={rc_s:>6s} | all_p25={xf['all_p25_m']:5.1f}m | cost={xf['cost']:.2f}")

    # STAGE 2: 1"=100' village & pond insets against georeferenced parent sheets!
    print("=== STAGE 2: 1\"=100' Insets vs Parent Sheets ===")
    # Stage 2 refinements: tighter search windows & cell=5m with more candidates
    inset_specs = [
        ("U1",  ["U4", "04", "05", "07"], "idx",               (5.0, 20.0, 31),   650.0),
        ("U2",  ["U4", "07"],             "idx",               (5.0, 22.0, 35),   650.0),
        ("U3",  ["U4", "07"],             "idx",               (5.0, 20.0, 31),   650.0),
        ("01A", ["01"],                   ("01", "Lazy Lane"), (10.0, 35.0, 51),  450.0),
        ("04A", ["04"],                   ("04", "Shady"),     (0.0, 22.0, 45),   500.0),
        ("07A", ["07"],                   ("07", "Merritt"),   (72.0, 108.0, 73), 700.0),
        ("08A", ["08", "10"],             "idx",               (25.0, 55.0, 61),  850.0),
        ("08B", ["08", "10"],             "idx",               (70.0, 100.0, 61), 850.0),
        ("10A", ["10", "08"],             "idx",               (50.0, 80.0, 61),  850.0),
    ]
    for sid, parent_ids, anchor_spec, th_rng, win_r in inset_specs:
        sd = raw_cache[sid]
        if anchor_spec == "idx":
            pts_a = anchors[sd["map_code"]]
            anc = (float(np.mean([p[0] for p in pts_a])), float(np.mean([p[1] for p in pts_a])))
        else:
            p_sid, kw = anchor_spec
            anc = _parent_mention_utm(p_sid, kw, transforms)
            if anc is None:
                pts_a = anchors.get(sd["map_code"], anchors[C.SHEET_BY_ID[p_sid]["map_code"]])
                anc = (float(np.mean([p[0] for p in pts_a])), float(np.mean([p[1] for p in pts_a])))
        par_pts = np.vstack([_sheet_segs_to_utm_pts(raw_cache[p], transforms[p], step=3.0) for p in parent_ids])
        xf = _fit_inset_against_parents(sd, anc, par_pts, e911_pts, hyd_pts, th_rng, win_r=win_r)
        transforms[sid] = xf
        print(f"  {sid:3s}: theta={xf['theta_deg']:7.2f}° | par_med={xf['rc_med_m']:5.1f}m | all_p25={xf['all_p25_m']:4.1f}m | cost={xf['cost']:.2f}")

    with open(C.SHEET_TRANSFORMS_JSON, "w") as f:
        json.dump(transforms, f, indent=2)
    plot_georef_qa(transforms, load_boundary_work(), e911_lines)
    print("Saved sheet_transforms.json, georef_sheets_vs_tiger.png, and inset_georef_qa.png")


if __name__ == "__main__":
    main()
