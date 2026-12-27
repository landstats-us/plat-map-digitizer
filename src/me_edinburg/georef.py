"""Stage 2 (v2): High-precision georeferencing of Edinburg sheets 1..5 to EPSG:26919.

Uses:
  - Straight land town borders ONLY (Lagrange W, Argyle S, Howland N) — excludes the
    Penobscot River midline which is offset ~50-150 m east of the west shoreline!
  - I-95 centerline (S1100) for Maps 1 & 2.
  - Route 116 / Edinburg Rd (S1200) for Maps 1, 3, 4 & 5.
  - Wide theta search on Maps 4 & 5 to resolve exact printed rotation.
Saves data/edinburg/work/georef.json and visual overlays qa/edinburg/georef_m{1..5}.png.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from scipy.optimize import minimize
import config as C
import tiger_control as T

MASK_RECTS_NORM = {
    "1": [(0.405, 0.37, 0.545, 0.85), (0.79, 0.89, 1.00, 1.00), (0.11, 0.90, 0.34, 1.00)],
    "2": [(0.79, 0.89, 1.00, 1.00), (0.11, 0.90, 0.34, 1.00)],
    "3": [(0.75, 0.47, 0.98, 0.80), (0.79, 0.89, 1.00, 1.00), (0.11, 0.90, 0.34, 1.00)],
    "4": [(0.67, 0.02, 0.98, 0.88), (0.59, 0.65, 0.72, 0.87), (0.79, 0.89, 1.00, 1.00), (0.11, 0.90, 0.34, 1.00)],
    "5": [(0.56, 0.02, 0.99, 0.62), (0.72, 0.61, 0.96, 0.90), (0.79, 0.89, 1.00, 1.00), (0.11, 0.90, 0.34, 1.00)],
}


def load_clean_ink_300(sheet: str, cal: dict):
    path = os.path.join(C.WORK_DIR, f"map_{sheet}_300.png")
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    x0, y0, x1, y1 = cal["sheets"][sheet]["neatline_px"]
    mask = np.zeros((H, W), dtype=bool)
    mask[max(0, y0 + 25):min(H, y1 - 25), max(0, x0 + 25):min(W, x1 - 25)] = True
    for rx0, ry0, rx1, ry1 in MASK_RECTS_NORM.get(sheet, []):
        mask[int(ry0 * H):int(ry1 * H), int(rx0 * W):int(rx1 * W)] = False
    ink = (gray < 135) & mask
    return gray, ink.astype(np.uint8)


def sim_params_to_matrix(cx, cy, m_per_px, theta_rad, e_center, n_center):
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    A = m_per_px * np.array([[c, s], [s, -c]], dtype=np.float64)
    t = np.array([e_center, n_center]) - A @ np.array([cx, cy])
    return np.hstack([A, t[:, None]])


def apply_affine(M, pts_xy):
    return pts_xy @ M[:, :2].T + M[:, 2]


def invert_affine(M):
    Ainv = np.linalg.inv(M[:, :2])
    tinv = -Ainv @ M[:, 2]
    return np.hstack([Ainv, tinv[:, None]])


def sample_land_border_pts(cousub_utm, side: str, step_m: float = 80.0):
    """Sample straight land borders only: 'west' (Lagrange), 'south' (Argyle), 'north' (Howland)."""
    ext = np.asarray(cousub_utm.exterior.coords, dtype=np.float64)
    sw = np.argmin(ext[:, 0] + ext[:, 1])
    nw = np.argmin(ext[:, 0] - ext[:, 1])
    se = np.argmax(ext[:, 0] - ext[:, 1])
    ne = np.argmax(ext[:, 1])
    from shapely.geometry import LineString
    if side == "west":
        line = LineString([ext[sw], ext[nw]])
    elif side == "south":
        line = LineString([ext[sw], ext[se]])
    elif side == "north":
        line = LineString([ext[nw], ext[ne]])
    else:
        raise ValueError(side)
    pts = []
    for s in np.arange(0, line.length + 1e-6, step_m):
        p = line.interpolate(min(s, line.length))
        pts.append((p.x, p.y))
    return pts


def sample_lines_pts(kind: str, step_m: float = 40.0, n_min: float = -1e9, n_max: float = 1e9):
    pts = []
    for _, g in T.load_edges_utm(kind):
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for pl in parts:
            L = pl.length
            for s in np.arange(0, L + 1e-6, step_m):
                p = pl.interpolate(min(s, L))
                if n_min <= p.y <= n_max:
                    pts.append((p.x, p.y))
    return pts


def build_dt_img(ink: np.ndarray, ds: int = 4):
    H, W = ink.shape
    sm = cv2.resize(ink * 255, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    bw = (sm > 20).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 12 or max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) >= 14:
            keep[i] = True
    clean_sm = keep[lbl].astype(np.uint8)
    return cv2.distanceTransform((clean_sm == 0).astype(np.uint8), cv2.DIST_L2, 3) * ds


def fit_sheet(sheet: str, ink: np.ndarray, ref: dict, spec: dict):
    H, W = ink.shape
    cx, cy = 0.5 * W, 0.5 * H
    ds = 4
    dt_img = build_dt_img(ink, ds=ds)
    sh, sw = dt_img.shape

    feats = []
    for side, w in spec.get("sides", []):
        for p in sample_land_border_pts(ref["cousub_utm"], side, step_m=80.0):
            feats.append((p[0], p[1], w, side))
    for kind, w, step, nmin, nmax in spec.get("lines", []):
        for p in sample_lines_pts(kind, step_m=step, n_min=nmin, n_max=nmax):
            feats.append((p[0], p[1], w, kind))

    en_arr = np.array([[a, b] for a, b, _, _ in feats], dtype=np.float64)
    w_arr = np.array([c for _, _, c, _ in feats], dtype=np.float64)
    lbl_arr = np.array([d for _, _, _, d in feats])

    y_min_px, y_max_px = int(0.02 * H), int(0.97 * H)
    x_min_px, x_max_px = int(0.12 * W), int(0.99 * W)

    init_m = spec["init_m"]
    m_lo, m_hi = init_m * 0.96, init_m * 1.04
    min_in = spec["min_in"]

    def score(p, cap_px=100.0, req_in=min_in):
        m, th, ec, nc = p
        if not (m_lo <= m <= m_hi):
            return 1e9
        M = sim_params_to_matrix(cx, cy, m, th, ec, nc)
        xy = apply_affine(invert_affine(M), en_arr)
        ins = (xy[:, 0] >= x_min_px) & (xy[:, 0] < x_max_px) & (xy[:, 1] >= y_min_px) & (xy[:, 1] < y_max_px)
        nin = int(ins.sum())
        if nin < req_in:
            return 1e9
        cols = np.clip(np.round(xy[ins, 0] / ds).astype(np.int32), 0, sw - 1)
        rows = np.clip(np.round(xy[ins, 1] / ds).astype(np.int32), 0, sh - 1)
        d = np.minimum(dt_img[rows, cols], cap_px)
        return float(np.average(d, weights=w_arr[ins]))

    # Grid search
    best_p = None
    best_s = 1e18
    ths = np.arange(spec["th_lo"], spec["th_hi"] + 1e-6, spec["th_step"])
    es = np.arange(spec["e_lo"], spec["e_hi"] + 1e-6, spec["en_step"])
    ns = np.arange(spec["n_lo"], spec["n_hi"] + 1e-6, spec["en_step"])
    for th_d in ths:
        th = np.radians(th_d)
        for ec in es:
            for nc in ns:
                sc = score((init_m, th, ec, nc), cap_px=140.0, req_in=min_in)
                if sc < best_s:
                    best_s = sc
                    best_p = (init_m, th, ec, nc)

    if best_p is None:
        raise RuntimeError(f"Map {sheet}: no valid grid candidate with >= {min_in} pts inside!")

    # Lock coverage near best_p so Nelder-Mead doesn't slide off the map
    M0 = sim_params_to_matrix(cx, cy, *best_p)
    xy0 = apply_affine(invert_affine(M0), en_arr)
    n0 = int(((xy0[:, 0] >= x_min_px) & (xy0[:, 0] < x_max_px) & (xy0[:, 1] >= y_min_px) & (xy0[:, 1] < y_max_px)).sum())
    lock_n = max(min_in, int(n0 * 0.90))

    r1 = minimize(lambda p: score(p, cap_px=80.0, req_in=lock_n), best_p, method="Nelder-Mead",
                  options={"maxiter": 800, "xatol": 1e-4, "fatol": 1e-2})
    r2 = minimize(lambda p: score(p, cap_px=25.0, req_in=lock_n), r1.x, method="Nelder-Mead",
                  options={"maxiter": 800, "xatol": 1e-5, "fatol": 1e-3})
    M_best = sim_params_to_matrix(cx, cy, *r2.x)

    xy_f = apply_affine(invert_affine(M_best), en_arr)
    ins = (xy_f[:, 0] >= x_min_px) & (xy_f[:, 0] < x_max_px) & (xy_f[:, 1] >= y_min_px) & (xy_f[:, 1] < y_max_px)
    cols = np.clip(np.round(xy_f[ins, 0] / ds).astype(np.int32), 0, sw - 1)
    rows = np.clip(np.round(xy_f[ins, 1] / ds).astype(np.int32), 0, sh - 1)
    d_m = dt_img[rows, cols] * r2.x[0]
    by_feat = {}
    for k in sorted(set(lbl_arr[ins])):
        mk = lbl_arr[ins] == k
        by_feat[str(k)] = {"n": int(mk.sum()), "med_m": round(float(np.median(d_m[mk])), 2)}

    stats = {
        "n_pts_in": int(ins.sum()),
        "n_pts_total": int(len(en_arr)),
        "median_err_m": round(float(np.median(d_m)), 2),
        "p90_err_m": round(float(np.percentile(d_m, 90)), 2),
        "pct_within_10m": round(100.0 * float((d_m <= 10.0).mean()), 1),
        "by_feat": by_feat,
    }
    return r2.x, M_best, stats


def render_overlay(sheet, gray, M, ref, out_path):
    H, W = gray.shape
    scale = 0.25
    vis = cv2.cvtColor(cv2.resize(gray, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    Minv = invert_affine(M)

    def draw_geom(geom, color, thickness=2):
        if geom.geom_type == "Polygon":
            lines = [geom.exterior.coords]
        elif geom.geom_type == "LineString":
            lines = [geom.coords]
        elif hasattr(geom, "geoms"):
            for g in geom.geoms:
                draw_geom(g, color, thickness)
            return
        else:
            return
        for cs in lines:
            arr = np.asarray(cs, dtype=np.float64)[:, :2]
            xy = apply_affine(Minv, arr) * scale
            cv2.polylines(vis, [np.round(xy).astype(np.int32)], geom.geom_type == "Polygon", color, thickness)

    for _, g in T.load_edges_utm("hydro"):
        draw_geom(g, (0, 170, 0), 1)
    for _, g in T.load_edges_utm("rte116"):
        draw_geom(g, (255, 100, 0), 2)
    for _, g in T.load_edges_utm("i95"):
        draw_geom(g, (255, 255, 0), 2)
    draw_geom(ref["cousub_utm"], (0, 0, 255), 3)
    cv2.imwrite(out_path, vis)


def main():
    C.ensure_dirs()
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    ref = T.build_reference_grid(resolution_m=5.0)
    b = ref["cousub_utm"].bounds

    # Precise specs: land borders + roads (NO Penobscot River midline distortion!)
    # Wait: nominal 300 dpi -> m_per_px:
    #   1"=1000' -> 1.0160 m/px
    #   1"=500'  -> 0.5080 m/px
    specs = {
        "1": dict(
            init_m=C.M_PER_FT / 0.300,
            th_lo=12.0, th_hi=14.5, th_step=0.5,
            e_lo=523700, e_hi=525200, n_lo=4998500, n_hi=5000100, en_step=250,
            sides=[("west", 3.0), ("south", 3.0)],
            lines=[("i95", 3.0, 60.0, 4995500, 5002000), ("rte116", 2.5, 40.0, 4996500, 5002000)],
            min_in=250,
        ),
        "2": dict(
            init_m=C.M_PER_FT / 0.300,
            th_lo=11.5, th_hi=14.0, th_step=0.5,
            e_lo=522400, e_hi=524000, n_lo=5003800, n_hi=5005600, en_step=250,
            sides=[("west", 3.0), ("north", 3.0)],
            lines=[("i95", 3.0, 60.0, 5000500, 5007600)],
            min_in=220,
        ),
        "3": dict(
            init_m=C.M_PER_FT / 0.600,
            th_lo=12.0, th_hi=17.0, th_step=0.5,
            e_lo=527800, e_hi=529400, n_lo=4998800, n_hi=5000800, en_step=200,
            sides=[],
            lines=[("rte116", 3.0, 25.0, 4997500, 5002200)],
            min_in=90,
        ),
        "4": dict(
            init_m=C.M_PER_FT / 0.600,
            th_lo=-2.0, th_hi=4.0, th_step=0.75,
            e_lo=527600, e_hi=529400, n_lo=5001600, n_hi=5003500, en_step=250,
            sides=[],
            lines=[("rte116", 3.0, 25.0, 5000200, 5004800)],
            min_in=100,
        ),
        "5": dict(
            init_m=C.M_PER_FT / 0.600,
            th_lo=10.0, th_hi=18.0, th_step=1.0,
            e_lo=527600, e_hi=529400, n_lo=5004500, n_hi=5006800, en_step=250,
            sides=[("north", 3.0)],
            lines=[("rte116", 3.0, 25.0, 5003500, 5007500)],
            min_in=100,
        ),
    }

    out = {"crs_work": C.CRS_WORK, "img_scale_dpi": 300, "sheets": {}}
    for s in C.ALL_SHEETS:
        gray, ink = load_clean_ink_300(s, cal)
        H, W = gray.shape
        cx, cy = 0.5 * W, 0.5 * H
        print(f"Fitting map_{s}...", flush=True)
        params, M, stats = fit_sheet(s, ink, ref, specs[s])
        m_fit, th_fit, ec_fit, nc_fit = params
        out["sheets"][s] = {
            "cx": cx, "cy": cy, "image_wh": [W, H],
            "m_per_px": round(float(m_fit), 6),
            "px_per_ft": round(float(C.M_PER_FT / m_fit), 6),
            "theta_deg": round(float(np.degrees(th_fit)), 4),
            "e_center": round(float(ec_fit), 2),
            "n_center": round(float(nc_fit), 2),
            "matrix_px_to_utm": [[round(float(v), 8) for v in row] for row in M],
            "stats": stats,
        }
        print(
            f"  map_{s}: m/px={m_fit:.5f} (px/ft={C.M_PER_FT/m_fit:.4f}) "
            f"th={np.degrees(th_fit):+.3f}d center=({ec_fit:.1f},{nc_fit:.1f}) "
            f"med={stats['median_err_m']}m p90={stats['p90_err_m']}m <=10m={stats['pct_within_10m']}% {stats['by_feat']}",
            flush=True,
        )
        render_overlay(s, gray, M, ref, os.path.join(C.QA_DIR, f"georef_m{s}.png"))

    gp = os.path.join(C.WORK_DIR, "georef.json")
    with open(gp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {gp}")


if __name__ == "__main__":
    main()
