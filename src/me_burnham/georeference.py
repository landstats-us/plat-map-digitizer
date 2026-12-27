"""Georeference all 21 Burnham tax-map sheets into EPSG:26919 (UTM 19N).

Strategy:
1. Initial center (cx_utm, cy_utm) from the already-georeferenced Index Plan (`index_georef.json`).
2. Initial scale from printed sheet scale:
     - Rural maps 1..13 (1"=500' reduced 17/36 to 11"x17" @ 300 DPI): ~0.93 px/m
     - Inset maps 14..21 (1"=100' reduced 17/36 to 11"x17" @ 300 DPI): ~4.65 px/m
3. Initial rotation theta from the sheet's north arrow (0° for 1..15; exact measured angle for 16..21).
4. Refine (s, theta, tx, ty) via inverse-Chamfer projection of TIGER roads, TIGER water shorelines
   (Sebasticook River + Lake Winnecook), and the TIGER town boundary onto each sheet's ink EDT.
   For rural maps, we also enforce consistency with the known sheet-border region from Index Plan!
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, shape
import config as C
from geo_utils import load_cousub_utm, to_utm

# Index Plan pixel bbox (x0, y0, x1, y1) read from qa/burnham/index_grid.png
INDEX_BOXES = {
    "1":  (1500, 1860, 1990, 2470),
    "2":  (1960, 2000, 2680, 2570),
    "3":  (2600, 2040, 3190, 2670),
    "4":  (1240, 1320, 2050, 1920),
    "5":  (2040, 1450, 2720, 2150),
    "6":  (2660, 1450, 3260, 2150),
    "7":  (3160, 1550, 3740, 2160),
    "8":  (2160,  900, 2740, 1530),
    "9":  (2680,  940, 3360, 1600),
    "10": (3280,  920, 3720, 1660),
    "11": (2380,  350, 2860,  980),
    "12": (2720,  350, 3380, 1020),
    "13": (2530,  110, 3320,  420),
    "14": (1960, 1320, 2120, 1460),
    "15": (2070, 1370, 2200, 1520),
    "16": (3520, 1770, 3710, 1930),
    "17": (3460, 1930, 3600, 2080),
    "18": (3140, 2070, 3260, 2240),
    "19": (3210, 2150, 3370, 2310),
    "20": (3090, 2300, 3240, 2470),
    "21": (3120, 2420, 3260, 2580),
}

# North-arrow angles (degrees CW from image-up) — updated after reading north_arrows.png
NORTH_ARROW_DEG = {str(i): 0.0 for i in range(1, 22)}


def load_index_xform():
    m = json.load(open(os.path.join(C.WORK_DIR, "index_georef.json")))
    c, sn = math.cos(m["theta_rad"]), math.sin(m["theta_rad"])
    s = m["s_px_per_m"]

    def idx_px_to_utm(px: float, py: float) -> tuple[float, float]:
        rx = px - (m["icx"] + m["tx"])
        ry = -(py - (m["icy"] + m["ty"]))
        du = (c * rx + sn * ry) / s
        dv = (-sn * rx + c * ry) / s
        return m["bcx"] + du, m["bcy"] + dv

    return idx_px_to_utm


def sample_linestring(ls: LineString, step: float = 20.0) -> np.ndarray:
    L = ls.length
    if L <= 0:
        return np.empty((0, 2))
    n = max(2, int(math.ceil(L / step)) + 1)
    return np.array([ls.interpolate(d).coords[0][:2] for d in np.linspace(0, L, n)])


def load_reference_features():
    b_utm = load_cousub_utm()
    b_pts = sample_linestring(LineString(b_utm.exterior.coords), step=25.0)

    road_pts = []
    road_lines = []
    for ft in (json.load(open(C.ROADS_GEO))["features"] or []):
        g = to_utm(shape(ft["geometry"]))
        for ls in (g.geoms if hasattr(g, "geoms") else [g]):
            road_lines.append(ls)
            road_pts.append(sample_linestring(ls, step=20.0))
    road_pts = np.vstack(road_pts) if road_pts else np.empty((0, 2))

    water_pts = []
    water_lines = []
    for ft in (json.load(open(C.WATER_GEO))["features"] or []):
        g = to_utm(shape(ft["geometry"]))
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            ls = LineString(poly.exterior.coords)
            water_lines.append(ls)
            water_pts.append(sample_linestring(ls, step=20.0))
    water_pts = np.vstack(water_pts) if water_pts else np.empty((0, 2))

    return b_utm, b_pts, road_lines, road_pts, water_lines, water_pts


def make_content_mask(gray: np.ndarray, map_id: str) -> np.ndarray:
    """Return uint8 binary ink image with neatline, title block, legend, and north arrow masked out."""
    H, W = gray.shape
    ink = (gray < 185).astype(np.uint8)
    # Remove outer margins / neatline borders
    ink[:, :640] = 0
    ink[:, 4500:] = 0
    ink[3140:, :] = 0
    ink[:45, :] = 0
    # Mask bottom-right title block & APR 01 2022 stamp
    ink[2780:, 3320:] = 0
    # Mask bottom-left legend
    ink[2920:, :1600] = 0
    # Mask north arrow region (top-left)
    if int(map_id) >= 14:
        ink[:820, :1200] = 0
    else:
        ink[:850, :900] = 0
    return ink


def utm_to_px(pts_utm: np.ndarray, cx_utm: float, cy_utm: float, cx_px: float, cy_px: float, s: float, theta_rad: float):
    """Map UTM (E, N) -> image (px, py) with north arrow rotated by theta_rad (CW+).

    If the map's North arrow points at angle +theta CW from image-up:
      vector North (0, +1) -> (sin(th), -cos(th)) in image coords!
      vector East  (+1, 0) -> (cos(th),  sin(th)) in image coords!
    """
    c, sn = math.cos(theta_rad), math.sin(theta_rad)
    du = pts_utm[:, 0] - cx_utm
    dv = pts_utm[:, 1] - cy_utm
    px = cx_px + s * (c * du + sn * dv)
    py = cy_px + s * (sn * du - c * dv)
    return px, py


def px_to_utm_affine(cx_utm: float, cy_utm: float, cx_px: float, cy_px: float, s: float, theta_rad: float):
    """Exact inverse affine matrix mapping (px, py) -> (E, N):
      E = a * px + b * py + e0
      N = c * px + d * py + n0
    """
    co, sn = math.cos(theta_rad), math.sin(theta_rad)
    # rx = px - cx_px = s*(co*du + sn*dv)
    # ry = py - cy_px = s*(sn*du - co*dv)
    # Inverse orthogonal matrix:
    # du = ( co*rx + sn*ry)/s
    # dv = ( sn*rx - co*ry)/s
    a = co / s
    b = sn / s
    c = sn / s
    d = -co / s
    e0 = cx_utm - a * cx_px - b * cy_px
    n0 = cy_utm - c * cx_px - d * cy_px
    return [float(a), float(b), float(c), float(d), float(e0), float(n0)]


def apply_affine(pts_px: np.ndarray, aff: list[float]) -> np.ndarray:
    a, b, c, d, e0, n0 = aff
    x = a * pts_px[:, 0] + b * pts_px[:, 1] + e0
    y = c * pts_px[:, 0] + d * pts_px[:, 1] + n0
    return np.column_stack([x, y])


def fit_sheet(map_id: str, idx_px_to_utm, b_utm, b_pts, road_lines, road_pts, water_lines, water_pts, ds: int = 2):
    gray = cv2.imread(C.sheet_rect_path(map_id), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    ink = make_content_mask(gray, map_id)
    ys_i, xs_i = np.where(ink > 0)
    cx_px = float(np.mean([xs_i.min(), xs_i.max()]))
    cy_px = float(np.mean([ys_i.min(), ys_i.max()]))

    ink_ds = (cv2.resize(ink, (W // ds, H // ds), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    dist_ds = cv2.distanceTransform(1 - ink_ds, cv2.DIST_L2, 5) * ds

    x0, y0, x1, y1 = INDEX_BOXES[map_id]
    ux0, uy0 = idx_px_to_utm(x0, y1)  # SW
    ux1, uy1 = idx_px_to_utm(x1, y0)  # NE
    cx0, cy0 = 0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1)
    pad = 250.0 if int(map_id) <= 13 else 200.0
    in_box = lambda pts: pts[
        (pts[:, 0] >= ux0 - pad) & (pts[:, 0] <= ux1 + pad) &
        (pts[:, 1] >= uy0 - pad) & (pts[:, 1] <= uy1 + pad)
    ]

    r_sub = in_box(road_pts)
    w_sub = in_box(water_pts)
    b_sub = in_box(b_pts)
    # Remove Lake Winnecook offshore town-line portion (where TIGER puts town line in middle of lake)
    # Keep roads weighted highest, water shoreline medium-high, boundary medium
    # Filter Lake Winnecook interior-of-lake town line on maps 3 and 7 (which runs offshore)
    if len(b_sub) and int(map_id) in (3, 7):
        # Keep only boundary segments near land (western/southern/eastern straight edges)
        b_sub = b_sub[b_sub[:, 1] < 4951400] if map_id == "3" else b_sub[b_sub[:, 0] > 474000]
    pts_list, wt_list, kind_list = [], [], []
    if len(r_sub):
        pts_list.append(r_sub); wt_list.append(np.full(len(r_sub), 2.5)); kind_list.append(np.full(len(r_sub), 0))
    if len(w_sub):
        pts_list.append(w_sub); wt_list.append(np.full(len(w_sub), 1.5)); kind_list.append(np.full(len(w_sub), 1))
    if len(b_sub) and int(map_id) <= 13:
        pts_list.append(b_sub); wt_list.append(np.full(len(b_sub), 1.2)); kind_list.append(np.full(len(b_sub), 2))
    ref_pts = np.vstack(pts_list)
    ref_wt = np.concatenate(wt_list)
    ref_kind = np.concatenate(kind_list)

    # Use exact physical scale priors from Sewall 1"=500' (0.918 px/m) and 1"=100' (4.59 px/m)
    # reduced identically onto 11"x17" @ 300 DPI. Tight theta keeps north arrows honest.
    is_rural = int(map_id) <= 13
    s0 = 0.918 if is_rural else 4.60
    th0 = math.radians(NORTH_ARROW_DEG[map_id])
    s_tol = 0.025 if is_rural else 0.045
    th_tol_deg = 2.0 if is_rural else 4.0

    # Stage 1: wide coarse search over dx, dy at fixed s0 & th0 (with small th jitter)
    cap_px = 140.0 if is_rural else 300.0
    step_t = 120.0 if is_rural else 60.0

    def eval_loss(s, theta, dx_utm, dy_utm, cap):
        px, py = utm_to_px(ref_pts, cx0 + dx_utm, cy0 + dy_utm, cx_px, cy_px, s, theta)
        inside = (px >= 640) & (px < 4500) & (py >= 45) & (py < 3140)
        if inside.sum() < max(15, int(0.15 * len(ref_pts))):
            return 1e9
        ix = (px[inside] / ds).astype(int)
        iy = (py[inside] / ds).astype(int)
        d = dist_ds[iy, ix]
        wt = ref_wt[inside]
        err = np.minimum(d, cap) ** 2
        return float(np.sum(wt * err) / np.sum(wt))

    # Stage 1: coarse grid over dx, dy around Index center
    best_p = (s0, th0, 0.0, 0.0)
    best_v = 1e9
    shift_rng = np.linspace(-700, 700, 11) if is_rural else np.linspace(-450, 450, 11)
    th_rng = [th0] if is_rural else [th0 + math.radians(d) for d in (-3.0, 0.0, 3.0)]
    for th in th_rng:
        for dx in shift_rng:
            for dy in shift_rng:
                v = eval_loss(s0, th, dx, dy, cap_px)
                if v < best_v:
                    best_v = v
                    best_p = (s0, th, float(dx), float(dy))

    # Stage 2: Powell refinement (s, theta, dx, dy)
    bs, bth, bdx, bdy = best_p
    def obj(u):
        s = bs * (1.0 + u[0] * 0.01)
        if abs(s / s0 - 1.0) > s_tol:
            return 1e9
        th = bth + u[1] * 0.01
        if abs(th - th0) > math.radians(th_tol_deg):
            return 1e9
        return eval_loss(s, th, bdx + u[2] * step_t, bdy + u[3] * step_t, cap_px * 0.45)

    res = minimize(obj, [0.0, 0.0, 0.0, 0.0], method="Powell", options={"xtol": 1e-3, "ftol": 1e-3})
    s = bs * (1.0 + res.x[0] * 0.01)
    th = bth + res.x[1] * 0.01
    dx = bdx + res.x[2] * step_t
    dy = bdy + res.x[3] * step_t

    # Stage 3: tighter cap fine polish
    cap_fine = 35.0 if is_rural else 90.0
    def obj_fine(u):
        s_ = s * (1.0 + u[0] * 0.004)
        if abs(s_ / s0 - 1.0) > s_tol:
            return 1e9
        th_ = th + u[1] * 0.004
        if abs(th_ - th0) > math.radians(th_tol_deg):
            return 1e9
        return eval_loss(s_, th_, dx + u[2] * (step_t * 0.2), dy + u[3] * (step_t * 0.2), cap_fine)

    res2 = minimize(obj_fine, [0.0, 0.0, 0.0, 0.0], method="Powell", options={"xtol": 1e-3, "ftol": 1e-3})
    s = s * (1.0 + res2.x[0] * 0.004)
    th = th + res2.x[1] * 0.004
    dx = dx + res2.x[2] * (step_t * 0.2)
    dy = dy + res2.x[3] * (step_t * 0.2)

    # Metrics
    px, py = utm_to_px(ref_pts, cx0 + dx, cy0 + dy, cx_px, cy_px, s, th)
    inside = (px >= 640) & (px < 4500) & (py >= 45) & (py < 3140)
    d_m = dist_ds[(py[inside] / ds).astype(int), (px[inside] / ds).astype(int)] / s
    k_in = ref_kind[inside]
    r_med = float(np.median(d_m[k_in == 0])) if (k_in == 0).any() else None
    w_med = float(np.median(d_m[k_in == 1])) if (k_in == 1).any() else None
    b_med = float(np.median(d_m[k_in == 2])) if (k_in == 2).any() else None

    aff = px_to_utm_affine(cx0 + dx, cy0 + dy, cx_px, cy_px, s, th)
    info = {
        "map": map_id,
        "kind": C.MAP_KIND[map_id],
        "s_px_per_m": round(float(s), 6),
        "m_per_px": round(float(1.0 / s), 6),
        "theta_deg": round(math.degrees(th), 3),
        "cx_utm": round(float(cx0 + dx), 2),
        "cy_utm": round(float(cy0 + dy), 2),
        "cx_px": round(cx_px, 2),
        "cy_px": round(cy_px, 2),
        "px_to_utm": aff,
        "n_ref_pts": int(inside.sum()),
        "road_med_m": round(r_med, 1) if r_med is not None else None,
        "water_med_m": round(w_med, 1) if w_med is not None else None,
        "bdy_med_m": round(b_med, 1) if b_med is not None else None,
        "all_med_m": round(float(np.median(d_m)), 1),
    }

    # Build small QA overlay
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for ls in road_lines:
        pts = np.array(ls.coords)[:, :2]
        rpx, rpy = utm_to_px(pts, cx0 + dx, cy0 + dy, cx_px, cy_px, s, th)
        cv2.polylines(vis, [np.column_stack([rpx, rpy]).astype(np.int32)], False, (255, 80, 0), 3)
    for ls in water_lines:
        pts = np.array(ls.coords)[:, :2]
        wpx, wpy = utm_to_px(pts, cx0 + dx, cy0 + dy, cx_px, cy_px, s, th)
        cv2.polylines(vis, [np.column_stack([wpx, wpy]).astype(np.int32)], False, (200, 180, 0), 3)
    bpx, bpy = utm_to_px(b_pts, cx0 + dx, cy0 + dy, cx_px, cy_px, s, th)
    cv2.polylines(vis, [np.column_stack([bpx, bpy]).astype(np.int32)], True, (0, 0, 255), 3)
    return info, cv2.resize(vis, (640, 420))


def main():
    C.ensure_dirs()
    # Allow passing north arrows JSON override if present
    na_path = os.path.join(C.WORK_DIR, "north_arrows.json")
    if os.path.exists(na_path):
        NORTH_ARROW_DEG.update(json.load(open(na_path)))

    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    idx_px_to_utm = load_index_xform()
    refs = load_reference_features()

    out_path = C.GEOREF_JSON
    georef = json.load(open(out_path)) if os.path.exists(out_path) else {}
    panels = []
    for m in targets:
        info, vis = fit_sheet(m, idx_px_to_utm, *refs)
        georef[m] = info
        print(
            f"Map {int(m):2d} ({info['kind']:9s}): s={info['s_px_per_m']:.4f} px/m  "
            f"th={info['theta_deg']:+6.2f}°  road={info['road_med_m']}m  water={info['water_med_m']}m  "
            f"bdy={info['bdy_med_m']}m  all={info['all_med_m']}m  n={info['n_ref_pts']}"
        )
        lbl = f"M{m} s={info['s_px_per_m']:.3f} th={info['theta_deg']:+.1f} r={info['road_med_m']} w={info['water_med_m']}"
        cv2.putText(vis, lbl, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2)
        panels.append(vis)

    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)

    # Save panel montage
    cols = 4 if len(panels) > 4 else len(panels)
    rows = (len(panels) + cols - 1) // cols
    sheet = np.full((rows * 420, cols * 640, 3), 255, dtype=np.uint8)
    for i, pan in enumerate(panels):
        c, r = i % cols, i // cols
        sheet[r * 420 : (r + 1) * 420, c * 640 : (c + 1) * 640] = pan
    tag = "all_21" if len(targets) == 21 else "_".join(targets[:3])
    qa_out = os.path.join(C.QA_DIR, f"georef_{tag}.png")
    cv2.imwrite(qa_out, sheet)
    print(f"Saved {qa_out}")


if __name__ == "__main__":
    main()
