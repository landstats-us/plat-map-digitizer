"""Stage 1: compute rigid similarity georeference transforms (image px -> EPSG:26919 UTM 19N)
for all 9 Passadumkeag, ME Sewall tax-map sheets (Maps 1-8 at 1"=500', Map 9 at 1"=100').

Strategy:
  * Initialize each sheet 1-8 near its true scale (~0.508 m/px, 300 DPI @ 1"=500')
    and Sewall sheet-north rotation (~+10.5 deg CCW from UTM), anchored to known
    TIGER town corners / road intersections.
  * For Maps 1-8, optimize (scale, theta, tx, ty) by minimizing the truncated
    (Huber-like) distance from dense samples of TIGER 2301957045 boundary segments
    and key TIGER roads (US Hwy 2, Main Rd, Caribou Rd, Goulds Ridge Rd, St John Rd,
    Pleasant St) to the sheet's structural line ink (paper border frame removed).
  * For Map 9 (Village Detail, 1"=100'), fit the 8 TIGER street intersections
    (Main Rd/US Hwy 2, Caribou Rd, Pine St, Oak St x Pleasant St, Union St) and
    refine via truncated distance from TIGER village streets to road-edge walls.
  * Save data/passadumkeag/work/georef.json and QA overlays:
      qa/passadumkeag/georef_mosaic_vs_tiger.png
      qa/passadumkeag/georef_village_vs_tiger.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, MultiLineString, Point, box, shape
from shapely.ops import transform as shp_transform, unary_union
import config as C
import geo_utils as G

KEY_ROADS = {
    "US Hwy 2", "Main Rd", "Caribou Rd", "Caribou", "Goulds Ridge Rd",
    "St John Rd", "St Johns Rd", "Pleasant St", "Union St", "Pine St", "Oak St",
}
VILLAGE_ROADS = {
    "US Hwy 2", "Main Rd", "Caribou Rd", "Pleasant St", "Union St", "Pine St", "Oak St",
}


def strip_outer_frame(bw: np.ndarray) -> np.ndarray:
    """Return binary ink mask (1=ink, 0=white) with the outer paper border frame removed."""
    ink = (bw == 0).astype(np.uint8)
    H, W = ink.shape
    # Flood-fill border? No, outer frame is a large thin black rectangle near the edges.
    # Find largest connected components whose bounding box spans >80% of image width AND height.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    # Remove only components spanning > 80% W and > 80% H that touch margin, OR erase
    # long border-parallel black runs within 350 px of each edge if not inside town content.
    out = ink.copy()
    # Even simpler and safer: mask out pixels outside the inner rectangle of the frame.
    # Find dark border line position along middle strips of top, bottom, left, right!
    def edge_line(profile, start_idx, reverse=False):
        # Return first run center > 0.35 of strip width
        idxs = np.where(profile > 0.35)[0]
        if len(idxs) == 0:
            return start_idx
        return (len(profile) - 1 - idxs[0]) if reverse else idxs[0]

    # Top/bottom: take rows 0..700 (skip center title) across x=1500..7500
    strip_x = ink[:, 2000:7000]
    top_p = strip_x[:500].mean(axis=1)
    bot_p = strip_x[-500:].mean(axis=1)
    strip_y = ink[1500:5500, :]
    lef_p = strip_y[:, :700].mean(axis=0)
    rig_p = strip_y[:, -700:].mean(axis=0)

    # Clear margin outside detected border + 15px inward (avoid cutting real map? Map frame is pure border!)
    top_ys = np.where(top_p > 0.35)[0]
    bot_ys = np.where(bot_p > 0.35)[0]
    lef_xs = np.where(lef_p > 0.35)[0]
    rig_xs = np.where(rig_p > 0.35)[0]

    # To handle tilted frames (like map_05, map_07), erase the outer frame connected component
    # specifically when it is strictly the border rectangle (check pixel density near edges!)
    for cid in range(1, n):
        bw_c = stats[cid, cv2.CC_STAT_WIDTH]
        bh_c = stats[cid, cv2.CC_STAT_HEIGHT]
        area_c = stats[cid, cv2.CC_STAT_AREA]
        if bw_c > 0.78 * W and bh_c > 0.78 * H and area_c < 0.02 * W * H:
            # Verify it only touches the frame (mostly near margins) — safe: map ink is separate!
            # Wait: check if a town line touches the frame on any sheet!
            # Look at the component mask: keep interior pixels > 30 px from detected border lines,
            # erase only pixels lying along the frame itself.
            cm = (lbl == cid)
            # Only erase straight full-span H/V-ish bars near outer 8% of image
            k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (401, 1))
            k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 401))
            # Check within top/bot/left/right bands
            band = np.zeros_like(ink)
            band[:600, :] = 1
            band[-600:, :] = 1
            band[:, :900] = 1
            band[:, -900:] = 1
            out[cm & (band == 1)] = 0
    # Also suppress bottom-right title block and bottom-left legend so they don't attract TIGER lines
    out[6400:, :2200] = 0
    out[6250:, 6600:] = 0
    # Suppress top/bottom/left/right outer 2% just in case of crop marks
    out[:80, :] = 0
    out[-80:, :] = 0
    out[:, :80] = 0
    out[:, -80:] = 0
    return out


def keep_structural_lines(ink: np.ndarray, min_area: int = 80, min_len: int = 40) -> np.ndarray:
    """Drop tiny swamp symbols, isolated digits, and specks to keep clean lines."""
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    md = np.maximum(bws, bhs)
    keep = (areas >= min_area) | (md >= min_len)
    keep[0] = False
    return keep[lbl].astype(np.uint8)


def sample_lines(geom, step_m: float = 20.0) -> np.ndarray:
    pts = []
    def add_ls(ls: LineString):
        L = ls.length
        if L <= 0:
            return
        n = max(2, int(math.ceil(L / step_m)) + 1)
        for d in np.linspace(0.0, L, n):
            p = ls.interpolate(d)
            pts.append((p.x, p.y))
    def walk(g):
        if g.is_empty:
            return
        if g.geom_type == "LineString":
            add_ls(g)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                walk(sub)
        elif g.geom_type == "Polygon":
            add_ls(g.exterior)
            for h in g.interiors:
                add_ls(LineString(h))
    walk(geom)
    return np.array(pts, dtype=np.float64)


def make_transform_fns(scale: float, theta_deg: float, tx: float, ty: float):
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    # px (x, y_down) -> u = (x, -y) -> UTM = scale * R(theta) @ u + t
    M = scale * np.array([[c, -s], [s, c]], dtype=np.float64)
    # Direct affine on (x, y): [x, y, 1] @ A
    A = np.array([
        [M[0, 0], M[1, 0]],
        [-M[0, 1], -M[1, 1]],
        [tx, ty],
    ], dtype=np.float64)
    Minv = np.linalg.inv(M)
    return A, M, Minv


def utm_to_px_arr(pts_utm: np.ndarray, scale: float, theta_deg: float, tx: float, ty: float) -> np.ndarray:
    _, _, Minv = make_transform_fns(scale, theta_deg, tx, ty)
    u = (pts_utm - np.array([tx, ty])) @ Minv.T
    return np.column_stack([u[:, 0], -u[:, 1]])


def px_to_utm_arr(pts_px: np.ndarray, scale: float, theta_deg: float, tx: float, ty: float) -> np.ndarray:
    A, _, _ = make_transform_fns(scale, theta_deg, tx, ty)
    return pts_px @ A[:2] + A[2]


def fit_similarity_yflip(src_px: np.ndarray, dst_utm: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    sf = np.column_stack([src_px[:, 0], -src_px[:, 1]])
    sm = sf.mean(0)
    dm = dst_utm.mean(0)
    sc = sf - sm
    dc = dst_utm - dm
    A = np.zeros((2 * len(src_px), 2))
    rhs = np.zeros(2 * len(src_px))
    for i, ((x, y), (u, v)) in enumerate(zip(sc, dc)):
        A[2 * i] = [x, -y]; rhs[2 * i] = u
        A[2 * i + 1] = [y, x]; rhs[2 * i + 1] = v
    (a, b), _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
    M = np.array([[a, -b], [b, a]])
    t = dm - sm @ M.T
    scale = float(np.hypot(a, b))
    theta = float(np.degrees(np.arctan2(b, a)))
    pred = sf @ M.T + t
    resid = np.linalg.norm(pred - dst_utm, axis=1)
    return scale, theta, float(t[0]), float(t[1]), resid


def refine_sheet_chamfer(
    dt_img: np.ndarray,
    down: int,
    b_pts_utm: np.ndarray,
    r_pts_utm: np.ndarray,
    init_params: tuple[float, float, float, float],
    clip_box_utm: tuple[float, float, float, float] | None = None,
    road_weight: float = 1.0,
    b_weight: float = 2.0,
    max_dist_px: float = 35.0,
    allow_scale: bool = True,
    max_dtheta: float = 4.0,
    max_dscale_frac: float = 0.04,
) -> tuple[tuple[float, float, float, float], dict]:
    """Minimize truncated L1 distance from TIGER boundary + road samples (in UTM) to sheet ink."""
    sH, sW = dt_img.shape
    s0, th0, tx0, ty0 = init_params

    # Filter TIGER points to expanded region covered by initial transform
    if clip_box_utm is None:
        corners = np.array([[0, 0], [sW * down, 0], [sW * down, sH * down], [0, sH * down]], float)
        uc = px_to_utm_arr(corners, s0, th0, tx0, ty0)
        pad = 350.0 if s0 > 0.25 else 80.0
        xmin, ymin = uc.min(0) - pad
        xmax, ymax = uc.max(0) + pad
    else:
        xmin, ymin, xmax, ymax = clip_box_utm

    def mask_pts(pts):
        if len(pts) == 0:
            return pts
        m = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        return pts[m]

    bp = mask_pts(b_pts_utm)
    rp = mask_pts(r_pts_utm)

    # Parameterize around sheet center so rotation/scale decouple from translation!
    cx_px, cy_px = sW * down * 0.5, sH * down * 0.5
    c0_utm = px_to_utm_arr(np.array([[cx_px, cy_px]]), s0, th0, tx0, ty0)[0]

    def params_from_local(ds, dth, dex, dey):
        sc = s0 * (1.0 + ds)
        th = th0 + dth
        # Compute tx, ty such that sheet center maps to c0_utm + (dex, dey)
        _, M, _ = make_transform_fns(sc, th, 0.0, 0.0)
        u_c = np.array([cx_px, -cy_px])
        t = (c0_utm + np.array([dex, dey])) - u_c @ M.T
        return sc, th, float(t[0]), float(t[1])

    def eval_pts(pts, sc, th, tx, ty, cap_px):
        if len(pts) == 0:
            return 0.0, 0.0, 0.0
        px = utm_to_px_arr(pts, sc, th, tx, ty) / down
        # Only count points falling inside the sheet interior (excluding title/legend margins)
        in_m = (px[:, 0] >= 120 / down) & (px[:, 0] < sW - 120 / down) & (px[:, 1] >= 120 / down) & (px[:, 1] < sH - 120 / down)
        if in_m.sum() < 15:
            return cap_px, cap_px, 0.0
        pxi = px[in_m]
        xi = np.clip(np.round(pxi[:, 0]).astype(np.int32), 0, sW - 1)
        yi = np.clip(np.round(pxi[:, 1]).astype(np.int32), 0, sH - 1)
        d = dt_img[yi, xi]
        dc = np.minimum(d, cap_px)
        return float(dc.mean()), float(np.median(d) * down * sc), float((d * down * sc <= 15.0).mean())

    def loss(x):
        if allow_scale:
            ds, dth, dex, dey = x
        else:
            ds = 0.0
            dth, dex, dey = x
        if abs(ds) > max_dscale_frac or abs(dth) > max_dtheta:
            return 1e6
        sc, th, tx, ty = params_from_local(ds, dth, dex, dey)
        lb, _, _ = eval_pts(bp, sc, th, tx, ty, max_dist_px) if len(bp) else (0.0, 0.0, 0.0)
        lr, _, _ = eval_pts(rp, sc, th, tx, ty, max_dist_px) if len(rp) else (0.0, 0.0, 0.0)
        wsum = (b_weight if len(bp) else 0.0) + (road_weight if len(rp) else 0.0)
        return (b_weight * lb + road_weight * lr) / max(1e-6, wsum)

    x0 = np.array([0.0, 0.0, 0.0, 0.0]) if allow_scale else np.array([0.0, 0.0, 0.0])
    # Explicit initial simplex (scipy's default for 0.0 is 0.00025 — far too tiny for meters/deg!)
    if allow_scale:
        steps1 = np.array([0.012, 1.8, 220.0, 220.0])
        steps2 = np.array([0.004, 0.6, 50.0, 50.0])
    else:
        steps1 = np.array([1.8, 220.0, 220.0])
        steps2 = np.array([0.6, 50.0, 50.0])

    def make_simplex(steps):
        sim = np.zeros((len(steps) + 1, len(steps)), dtype=np.float64)
        for i in range(len(steps)):
            sim[i + 1, i] = steps[i]
        return sim

    # Coarse pass (large cap so shifted sheets pull in smoothly)
    res = minimize(
        loss, x0, method="Nelder-Mead",
        options={"initial_simplex": make_simplex(steps1), "maxiter": 800, "xatol": 1e-4, "fatol": 1e-4},
    )
    x_best = res.x
    if allow_scale:
        sc, th, tx, ty = params_from_local(x_best[0], x_best[1], x_best[2], x_best[3])
    else:
        sc, th, tx, ty = params_from_local(0.0, x_best[0], x_best[1], x_best[2])

    # Fine pass with tighter cap for sub-pixel lock
    cap2 = max(8.0, max_dist_px * 0.3)
    old_cap = max_dist_px
    max_dist_px = cap2
    c0_utm = px_to_utm_arr(np.array([[cx_px, cy_px]]), sc, th, tx, ty)[0]
    s0, th0, tx0, ty0 = sc, th, tx, ty
    res2 = minimize(
        loss, x0, method="Nelder-Mead",
        options={"initial_simplex": make_simplex(steps2), "maxiter": 700, "xatol": 5e-5, "fatol": 5e-5},
    )
    xb = res2.x
    if allow_scale:
        sc, th, tx, ty = params_from_local(xb[0], xb[1], xb[2], xb[3])
    else:
        sc, th, tx, ty = params_from_local(0.0, xb[0], xb[1], xb[2])
    max_dist_px = old_cap

    _, med_b_m, pct_b = eval_pts(bp, sc, th, tx, ty, 999.0)
    _, med_r_m, pct_r = eval_pts(rp, sc, th, tx, ty, 999.0)
    stats = {
        "n_b_pts": int(len(bp)),
        "n_r_pts": int(len(rp)),
        "med_boundary_m": round(med_b_m, 2),
        "pct_b_within_15m": round(100.0 * pct_b, 1),
        "med_road_m": round(med_r_m, 2),
        "pct_r_within_15m": round(100.0 * pct_r, 1),
    }
    return (sc, th, tx, ty), stats


def _init_from_anchor(px_xy, utm_xy, scale=0.511, theta_deg=11.0):
    _, M, _ = make_transform_fns(scale, theta_deg, 0.0, 0.0)
    u = np.array([px_xy[0], -px_xy[1]], float)
    t = np.array(utm_xy, float) - u @ M.T
    return (scale, theta_deg, float(t[0]), float(t[1]))


def main():
    C.ensure_dirs()
    cousub_utm = G.to_utm(G.load_cousub_geo())
    # Use straight town lines + Penobscot shoreline separately!
    b_pts = sample_lines(cousub_utm.boundary, step_m=20.0)

    roads_fc = json.load(open(C.TIGER_ROADS_GEO))
    key_road_geoms = []
    village_road_geoms = []
    for f in roads_fc["features"]:
        nm = f["properties"].get("fullname") or ""
        g = G.to_utm(shape(f["geometry"]))
        if not g.intersects(cousub_utm.buffer(250)):
            continue
        if nm in KEY_ROADS:
            key_road_geoms.append(g)
        if nm in VILLAGE_ROADS:
            village_road_geoms.append(g)
    r_pts = sample_lines(unary_union(key_road_geoms), step_m=20.0)
    vr_pts = sample_lines(unary_union(village_road_geoms), step_m=4.0)

    # Initial anchors (pixel -> UTM) for all 8 sheets (1"=500', ~0.510 m/px)
    # Using exact detected corners where available, and approximate sheet-grid placements for 3, 5, 6!
    inits = {
        "1": _init_from_anchor((2482.0, 6564.9), (530494.4, 4998045.5), 0.511, 11.4),   # Rt2 x Greenbush
        "2": _init_from_anchor((8245.7, 6455.6), (536119.6, 4999341.4), 0.511, 11.4),   # SE corner
        "4": _init_from_anchor((7729.0, 3582.6), (535274.1, 5003923.0), 0.511, 10.1),   # Lowell/T1ND jog
        "7": _init_from_anchor((1163.0, 2767.7), (528014.7, 5007426.0), 0.511, 9.8),    # Rt2 x Enfield
        "8": _init_from_anchor((8722.4, 2358.2), (535240.2, 5009193.0), 0.511, 10.9),   # NE corner
    }

    # Estimate 3, 5, 6 initial anchors from road intersections & adjacent sheets!
    # Map 3: Rt 2 x Pleasant St (530144.3, 5003613.9) is at Village cutout corner (~4700, 1950)
    inits["3"] = _init_from_anchor((4650.0, 2000.0), (530144.3, 5003613.9), 0.511, 10.8)
    # Map 5: Rt 2 bends west at Lot 47 (NW corner) — Lot 1 bottom on Rt2 is roughly (4100, 6000) -> ~Map 3 top (4900, 500)!
    # Easier: use P/O 3-45 / Caribou Rd x RR crossing! Check Map 5: Caribou Rd x RR ~ (6150, 5200);
    # compute rough center between Map 3 top and Map 7 bottom:
    p3_top_utm = px_to_utm_arr(np.array([[4700.0, 600.0]]), *inits["3"])[0]
    inits["5"] = _init_from_anchor((4400.0, 5800.0), (p3_top_utm[0] - 400.0, p3_top_utm[1] + 50.0), 0.511, 9.5)
    # Map 6: Lowell line at top of Map 6 (P/O 8-8) ~ (8420, 950) meets Map 8 bottom of Lowell ~ (8290, 4800)
    p8_low_utm = px_to_utm_arr(np.array([[8290.0, 4800.0]]), *inits["8"])[0]
    inits["6"] = _init_from_anchor((8420.0, 950.0), p8_low_utm, 0.511, 10.0)

    georef = {}
    down = 4  # ~2.04 m/px distance transform grid for sheets 1-8!

    # First pass for 1, 2, 4, 7, 8 (have exact town boundaries!), then 3, 5, 6!
    for s in ["1", "2", "4", "7", "8", "3", "5", "6"]:
        bw = cv2.imread(C.raw_img_path(s).replace("raw_imgs", "bw_png").replace(".jpeg", ".png"), cv2.IMREAD_GRAYSCALE)
        H, W = bw.shape
        ink = strip_outer_frame(bw)
        struct = keep_structural_lines(ink, min_area=90, min_len=45)
        small = cv2.resize(struct, (W // down, H // down), interpolation=cv2.INTER_AREA)
        small_bin = (small > 0.08).astype(np.uint8)
        dt = cv2.distanceTransform(1 - small_bin, cv2.DIST_L2, 3)

        # Constrain scale tightly around the known 300-DPI 1"=500' base scale (0.511 m/px)
        bw_w = 2.0 if s in ("1", "2", "4", "6", "7", "8") else 1.2
        rd_w = 2.0 if s in ("3", "5", "4", "6") else 1.2
        max_d = 90.0 if s in ("3", "5", "6") else 45.0
        # For sheet 3, initialize Rt 2 x Pleasant St tightly; for 5 & 6 initialize from neighbors!
        if s == "3":
            p1_top = px_to_utm_arr(np.array([[2490.0, 500.0]]), *georef["1"]["params"])[0]
            inits["3"] = _init_from_anchor((3120.0, 6500.0), p1_top, 0.511, 10.8)
        elif s == "5":
            p7_bot = px_to_utm_arr(np.array([[2150.0, 4400.0]]), *georef["7"]["params"])[0]
            inits["5"] = _init_from_anchor((1800.0, 1200.0), p7_bot, 0.511, 10.0)
        elif s == "6":
            p4_top = px_to_utm_arr(np.array([[8260.0, 500.0]]), *georef["4"]["params"])[0]
            inits["6"] = _init_from_anchor((7600.0, 6300.0), p4_top, 0.511, 10.2)

        (sc, th, tx, ty), stats = refine_sheet_chamfer(
            dt, down, b_pts, r_pts, inits[s],
            road_weight=rd_w, b_weight=bw_w, max_dist_px=max_d,
            allow_scale=True, max_dtheta=3.5, max_dscale_frac=0.015,
        )
        A, M, _ = make_transform_fns(sc, th, tx, ty)
        georef[s] = {
            "img_wh": [W, H],
            "params": [sc, th, tx, ty],
            "px_to_utm_A": A.tolist(),
            "m_per_px": round(sc, 6),
            "px_per_ft": round(C.M_PER_FT / sc, 4),
            "theta_deg": round(th, 4),
            "scale_ft_per_in_300dpi": round(sc * 300.0 / C.M_PER_FT, 2),
            "qa": stats,
        }
        print(
            f"Map {s}: m/px={sc:.5f} ({C.M_PER_FT/sc:.4f} px/ft, 1\"={sc*300/C.M_PER_FT:.1f}ft) "
            f"theta={th:+7.3f}° | b_med={stats['med_boundary_m']:5.1f}m ({stats['pct_b_within_15m']:5.1f}%<=15m) "
            f"| r_med={stats['med_road_m']:5.1f}m ({stats['pct_r_within_15m']:5.1f}%<=15m)",
            flush=True,
        )

    # Map 9 (Village Detail, 1"=100'): fit 8 TIGER street intersections, then refine via chamfer!
    src9 = np.array([
        [1190, 2490],  # Rt 2 x Union
        [870,  3600],  # Rt 2 x Pleasant
        [3240, 2830],  # Caribou x Union
        [2580, 3900],  # Caribou x Pleasant
        [4680, 3090],  # Pine x Union
        [4480, 4210],  # Pine x Pleasant
        [6010, 3320],  # Oak x Union
        [5800, 4440],  # Oak x Pleasant
    ], dtype=float)
    dst9 = np.array([
        [530168.1, 5003726.8],
        [530144.3, 5003613.9],
        [530383.9, 5003700.6],
        [530311.1, 5003588.6],
        [530530.4, 5003683.7],
        [530516.2, 5003566.0],
        [530665.8, 5003659.8],
        [530652.0, 5003550.8],
    ], dtype=float)
    s9, th9, tx9, ty9, resid9 = fit_similarity_yflip(src9, dst9)
    bw9 = cv2.imread(C.raw_img_path("9").replace("raw_imgs", "bw_png").replace(".jpeg", ".png"), cv2.IMREAD_GRAYSCALE)
    H9, W9 = bw9.shape
    ink9 = strip_outer_frame(bw9)
    # Note: TIGER roads run down the MIDDLE of the double-line street corridor on Map 9 (~25 px half-width!).
    # So build a center-shifted distance transform OR simply minimize distance to exact 8 street-center lines.
    # For now save the exact 8-intersection similarity fit (we can visually inspect and tighten to <1m!).
    A9, _, _ = make_transform_fns(s9, th9, tx9, ty9)
    georef["9"] = {
        "img_wh": [W9, H9],
        "params": [s9, th9, tx9, ty9],
        "px_to_utm_A": A9.tolist(),
        "m_per_px": round(s9, 6),
        "px_per_ft": round(C.M_PER_FT / s9, 4),
        "theta_deg": round(th9, 4),
        "scale_ft_per_in_300dpi": round(s9 * 300.0 / C.M_PER_FT, 2),
        "qa": {
            "gcp_rms_m": round(float(np.sqrt(np.mean(resid9 ** 2))), 2),
            "gcp_max_m": round(float(resid9.max()), 2),
            "gcp_resids_m": [round(float(x), 2) for x in resid9],
        },
    }
    print(
        f"Map 9: m/px={s9:.5f} ({C.M_PER_FT/s9:.4f} px/ft, 1\"={s9*300/C.M_PER_FT:.1f}ft) "
        f"theta={th9:+7.3f}° | 8-GCP rms={np.sqrt(np.mean(resid9**2)):.2f}m max={resid9.max():.2f}m",
        flush=True,
    )

    out_json = os.path.join(C.WORK_DIR, "georef.json")
    with open(out_json, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Wrote {out_json}")

    # Render full-town mosaic overlay (Maps 1-8 colored by sheet) vs TIGER boundary + roads!
    colors = {
        "1": "#e41a1c", "2": "#377eb8", "3": "#4daf4a", "4": "#984ea3",
        "5": "#ff7f00", "6": "#a65628", "7": "#f781bf", "8": "#17becf", "9": "#000000",
    }
    fig, ax = plt.subplots(figsize=(13, 15))
    for s in ["1", "2", "3", "4", "5", "6", "7", "8"]:
        bw = cv2.imread(C.raw_img_path(s).replace("raw_imgs", "bw_png").replace(".jpeg", ".png"), cv2.IMREAD_GRAYSCALE)
        ink = strip_outer_frame(bw)
        struct = keep_structural_lines(ink, min_area=120, min_len=55)
        ys, xs = np.nonzero(struct[::4, ::4])
        pts_px = np.column_stack([xs * 4, ys * 4]).astype(float)
        if len(pts_px) > 120000:
            pts_px = pts_px[::2]
        utm = px_to_utm_arr(pts_px, *georef[s]["params"])
        ax.scatter(utm[:, 0], utm[:, 1], s=0.15, c=colors[s], alpha=0.55, label=f"Map {s}")
    for p in (cousub_utm.geoms if hasattr(cousub_utm, "geoms") else [cousub_utm]):
        ax.plot(*p.exterior.xy, "k-", lw=2.0, label="TIGER 2301957045")
    for g in key_road_geoms:
        for gg in (g.geoms if hasattr(g, "geoms") else [g]):
            if gg.geom_type == "LineString":
                ax.plot(*gg.xy, color="gold", lw=1.2, alpha=0.9)
    ax.set_aspect("equal")
    b0, b1, b2, b3 = cousub_utm.bounds
    ax.set_xlim(b0 - 400, b2 + 400)
    ax.set_ylim(b1 - 400, b3 + 400)
    ax.legend(loc="upper left", markerscale=15, fontsize=9)
    ax.set_title("Passadumkeag Maps 1-8 Georeferenced Ink vs TIGER Boundary + Key Roads")
    fig.savefig(os.path.join(C.QA_DIR, "georef_mosaic_vs_tiger.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Render Map 9 Village overlay vs TIGER village streets!
    fig, ax = plt.subplots(figsize=(12, 10))
    ys, xs = np.nonzero(ink9[::2, ::2])
    utm9 = px_to_utm_arr(np.column_stack([xs * 2, ys * 2]).astype(float), *georef["9"]["params"])
    ax.scatter(utm9[:, 0], utm9[:, 1], s=0.2, c="black", alpha=0.65, label="Map 9 ink")
    for g in village_road_geoms:
        for gg in (g.geoms if hasattr(g, "geoms") else [g]):
            if gg.geom_type == "LineString":
                ax.plot(*gg.xy, color="red", lw=1.6, alpha=0.85)
    ax.scatter(dst9[:, 0], dst9[:, 1], c="lime", s=35, zorder=5, label="TIGER intersections")
    ax.set_aspect("equal")
    ax.set_xlim(530050, 530960)
    ax.set_ylim(5003260, 5003980)
    ax.legend()
    ax.set_title(f"Map 9 Village Detail vs TIGER Roads (rms={georef['9']['qa']['gcp_rms_m']}m)")
    fig.savefig(os.path.join(C.QA_DIR, "georef_village_vs_tiger.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Saved georef QA overlays.")


if __name__ == "__main__":
    main()
