"""Stage 2: Georeference all 8 rectified Alton tax-map sheets rigidly (with fine scale check)
against TIGER town boundary, roads, Bangor & Aroostook Railroad, and hydrography.

Uses chamfer distance-transform matching on text-filtered long linework extracted directly
from the rectified 400 dpi binary sheets, initialized on an oriented 4x2 grid inside Alton's
TIGER cousub boundary (2301901115).

Outputs:
  * data/alton/work/georef.json
  * qa/alton/georef_full.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon
import config as C
import geo_utils as G
import tiger_control as T

CAL_JSON = os.path.join(C.WORK_DIR, "calibration.json")
GEOREF_JSON = os.path.join(C.WORK_DIR, "georef.json")
LINES4X_DIR = os.path.join(C.WORK_DIR, "lines4x")


def transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float,
                  theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m  # y-up
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float,
               e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def _extract_feature_points(sheet: str, info: dict, max_pts: int = 10000):
    """Extract text-filtered long linework points (px in rectified sheet coords) for chamfer matching.
    Masks out outer frame border and bottom title block strip.
    """
    os.makedirs(LINES4X_DIR, exist_ok=True)
    gray = cv2.imread(info["rect_path"], cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    # Mask out outer frame edges (40 px) and title area
    ink = (gray < 128).astype(np.uint8)
    ink[:35, :] = 0
    ink[H - 35:, :] = 0
    ink[:, :35] = 0
    ink[:, W - 35:] = 0
    if sheet in ("1", "2", "3", "4", "5", "6"):
        ink[min(H, info["title_y"] - 15, H - 825):, :] = 0
    else:
        ink[min(H, info["title_y"] - 15, H - 790):, :] = 0
    # Mask Inset #1 on Map 8 during main-sheet georeferencing
    if sheet == "8":
        ink[4400:7800, 11400:] = 0

    # Keep only large connected components (roads, town lines, brooks, long lot lines)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    max_dim = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (areas >= 800) | (max_dim >= 140)
    keep[0] = False
    clean = keep[lbl].astype(np.uint8)

    # Save 4x downsampled linework for fast QA overlay
    s4 = cv2.resize(clean * 255, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(LINES4X_DIR, f"map_{int(sheet):02d}.png"), s4)

    ys, xs = np.where(s4 > 40)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

    rng = np.random.default_rng(2301901 + int(sheet))
    if len(xs) > max_pts:
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs_s, ys_s = xs[idx], ys[idx]
    else:
        xs_s, ys_s = xs, ys
    pts = np.column_stack([(xs_s + 0.5) * 4.0, (ys_s + 0.5) * 4.0])

    # Extract very-long outer/heavy border lines (good proxy for town line + major roads)
    # Using s4 eroded/dilated slightly? Better: also extract points strictly near sheet perimeter edges
    # by computing dense vertical/horizontal ink density is unreliable; instead sample a subset weighted
    # toward long components (max_dim >= 800).
    keep_long = (max_dim >= 1000)
    keep_long[0] = False
    long_m = keep_long[lbl].astype(np.uint8)
    s4_l = cv2.resize(long_m * 255, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    yl, xl = np.where(s4_l > 40)
    if len(xl) > 4000:
        idx = rng.choice(len(xl), size=4000, replace=False)
        xl, yl = xl[idx], yl[idx]
    long_pts = np.column_stack([(xl + 0.5) * 4.0, (yl + 0.5) * 4.0]) if len(xl) else pts
    return pts, long_pts


def _oriented_priors(cousub_utm: Polygon, tilt_deg: float = 10.6):
    """Compute nominal (e, n) center priors for Alton's 4x2 sheet layout."""
    th = np.radians(tilt_deg)
    c0 = cousub_utm.centroid
    coords = np.asarray(cousub_utm.exterior.coords, dtype=np.float64)
    dx, dy = coords[:, 0] - c0.x, coords[:, 1] - c0.y
    ct, st = np.cos(-th), np.sin(-th)
    ux = ct * dx - st * dy
    uy = st * dx + ct * dy
    xmin, xmax = float(ux.min()), float(ux.max())
    ymin, ymax = float(uy.min()), float(uy.max())
    ct2, st2 = np.cos(th), np.sin(th)
    priors = {}
    for s, (row, col) in C.GRID_POS.items():
        # col 0=west (~26%), col 1=east (~70%); row 0=south (~12.5%) .. row 3=north (~87.5%)
        fx = 0.25 if col == 0 else 0.72
        fy = (row + 0.5) / 4.0
        px = xmin + fx * (xmax - xmin)
        py = ymin + fy * (ymax - ymin)
        e = ct2 * px - st2 * py + c0.x
        n = st2 * px + ct2 * py + c0.y
        priors[s] = (float(e), float(n))
    return priors


def _score_pose(pts, long_pts, cx, cy, scale_m, theta, e0, n0, ref, sigma_feat, sigma_bdy, w_bdy=0.30):
    oe, on = ref["origin_e"], ref["origin_n"]
    res = ref["res"]
    le, ln = transform_pts(pts, cx, cy, scale_m, theta, e0, n0)
    # Match against union of roads + rail + hydro + town boundary!
    dt_all = np.minimum.reduce([ref["dt_roads"], ref["dt_rail"], ref["dt_hydro"], ref["dt_bdy"]])
    da = _sample_dt(dt_all, oe, on, res, le, ln)
    feat_score = float(np.mean(np.exp(-((da / sigma_feat) ** 2))))

    # Also reward long straight lines landing tightly on roads/rail/bdy
    be, bn = transform_pts(long_pts, cx, cy, scale_m, theta, e0, n0)
    db = _sample_dt(ref["dt_bdy"], oe, on, res, be, bn)
    bdy_score = float(np.mean(np.exp(-((db / sigma_bdy) ** 2))))

    # Penalize points drifting far outside town boundary (> 250 m)
    H, W = ref["bdy_mask"].shape
    r = np.round((on - ln) / res).astype(np.int32)
    c = np.round((le - oe) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    inside = np.zeros(len(le), dtype=bool)
    inside[ok] = ref["bdy_mask"][r[ok], c[ok]]
    in_frac = float(inside.mean())

    return (1.0 - w_bdy - 0.12) * feat_score + w_bdy * bdy_score + 0.12 * in_frac, feat_score, bdy_score, in_frac


def georeference():
    C.ensure_dirs()
    cal = json.load(open(CAL_JSON))
    cousub_utm = G.load_cousub_utm()
    ref = T.build_reference_grid(resolution_m=6.0, pad_m=2000.0)
    dt_all = np.minimum.reduce([ref["dt_roads"], ref["dt_rail"], ref["dt_hydro"], ref["dt_bdy"]])
    ref_fast = {**ref, "dt_all": dt_all}
    priors = _oriented_priors(cousub_utm, tilt_deg=10.6)

    scale_nom = C.M_PER_FT / C.NOMINAL_PX_PER_FT  # 0.381000762 m/px
    theta0 = 10.6
    out_sheets = {}

    def fast_score(pts, long_pts, cx, cy, scale_m, theta, e0, n0, sf, sb, w_bdy=0.25):
        oe, on, res = ref_fast["origin_e"], ref_fast["origin_n"], ref_fast["res"]
        le, ln = transform_pts(pts, cx, cy, scale_m, theta, e0, n0)
        da = _sample_dt(dt_all, oe, on, res, le, ln)
        feat_sc = float(np.mean(np.exp(-((da / sf) ** 2))))
        be, bn = transform_pts(long_pts, cx, cy, scale_m, theta, e0, n0)
        db = _sample_dt(ref["dt_bdy"], oe, on, res, be, bn)
        bdy_sc = float(np.mean(np.exp(-((db / sb) ** 2))))
        return (1.0 - w_bdy) * feat_sc + w_bdy * bdy_sc, feat_sc, bdy_sc

    for s in C.ALL_SHEETS:
        info = cal["sheets"][s]
        pts, long_pts = _extract_feature_points(s, info, max_pts=6000)
        H, W = info["rect_shape"]
        cx, cy = W / 2.0, H / 2.0
        pe, pn = priors[s]

        # Stage 1: fast coarse search around oriented 4x2 prior (+/- 1600 m, step 200 m; theta +/- 2.0 deg, step 0.5)
        pts_c = pts[::4]
        lpts_c = long_pts[::4]
        best = (-1.0, theta0, pe, pn, scale_nom, 0.0, 0.0)
        for dth in (-1.5, -0.75, 0.0, 0.75, 1.5):
            th = theta0 + float(dth)
            for de in range(-1600, 1601, 200):
                for dn in range(-1600, 1601, 200):
                    sc, fs, bs = fast_score(pts_c, lpts_c, cx, cy, scale_nom, th, pe + de, pn + dn, sf=160.0, sb=140.0)
                    if sc > best[0]:
                        best = (sc, th, pe + float(de), pn + float(dn), scale_nom, fs, bs)

        # Stage 2: medium search (+/- 240 m, step 40 m; theta +/- 0.8 deg, step 0.2)
        _, th_m, e_m, n_m, _, _, _ = best
        pts_m = pts[::2]
        lpts_m = long_pts[::2]
        best = (-1.0, th_m, e_m, n_m, scale_nom, 0.0, 0.0)
        for dth in (-0.8, -0.4, 0.0, 0.4, 0.8):
            th = th_m + float(dth)
            for de in range(-240, 241, 40):
                for dn in range(-240, 241, 40):
                    sc, fs, bs = fast_score(pts_m, lpts_m, cx, cy, scale_nom, th, e_m + de, n_m + dn, sf=60.0, sb=50.0)
                    if sc > best[0]:
                        best = (sc, th, e_m + float(de), n_m + float(dn), scale_nom, fs, bs)

        # Stage 3 & 4: Powell continuous optimization over (theta, scale, e0, n0)
        from scipy.optimize import minimize
        _, th_f, e_f, n_f, _, _, _ = best

        def _obj(u, sf, sb):
            sm = scale_nom * (1.0 + u[0] * 0.005)
            if abs(sm / scale_nom - 1.0) > 0.03:
                return 10.0
            th = th_f + u[1] * 0.2
            if abs(th - theta0) > 3.5:
                return 10.0
            e0 = e_f + u[2] * 15.0
            n0 = n_f + u[3] * 15.0
            sc, _, _ = fast_score(pts, long_pts, cx, cy, sm, th, e0, n0, sf=sf, sb=sb)
            return -sc

        res1 = minimize(_obj, [0.0, 0.0, 0.0, 0.0], args=(28.0, 24.0), method="Powell", options={"xtol": 0.02, "ftol": 1e-4, "maxiter": 60})
        res2 = minimize(_obj, res1.x, args=(14.0, 12.0), method="Powell", options={"xtol": 0.01, "ftol": 1e-4, "maxiter": 60})
        u = res2.x
        bscale = scale_nom * (1.0 + u[0] * 0.005)
        bth = th_f + u[1] * 0.2
        be0 = e_f + u[2] * 15.0
        bn0 = n_f + u[3] * 15.0
        bsc, bfs, bbs = fast_score(pts, long_pts, cx, cy, bscale, bth, be0, bn0, sf=14.0, sb=12.0)

        # Diagnostics
        le, ln = transform_pts(pts, cx, cy, bscale, bth, be0, bn0)
        da = _sample_dt(dt_all, ref["origin_e"], ref["origin_n"], ref["res"], le, ln)
        inliers = da[da < 40.0]
        med_m = float(np.median(inliers)) if len(inliers) else 999.0
        px_per_ft = C.M_PER_FT / bscale
        ft_per_in = C.NOMINAL_DPI / px_per_ft

        out_sheets[s] = {
            "sheet": s,
            "cx_px": cx,
            "cy_px": cy,
            "scale_m_per_px": round(float(bscale), 8),
            "px_per_ft": round(float(px_per_ft), 5),
            "scale_ft_per_in": round(float(ft_per_in), 2),
            "scale_ratio_vs_nom": round(float(bscale / scale_nom), 5),
            "theta_ccw_deg": round(float(bth), 4),
            "e0": round(float(be0), 2),
            "n0": round(float(bn0), 2),
            "shift_from_prior_m": [round(float(be0 - pe), 1), round(float(bn0 - pn), 1)],
            "score": round(float(bsc), 4),
            "feat_score": round(float(bfs), 4),
            "bdy_score": round(float(bbs), 4),
            "inlier_frac_40m": round(float(len(inliers) / max(1, len(da))), 3),
            "inlier_med_m": round(float(med_m), 2),
        }
        print(
            f"Map {s}: th={bth:+.3f}° scale={ft_per_in:.1f}'/in ({bscale/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} dprior=({be0-pe:+.0f},{bn0-pn:+.0f}) "
            f"sc={bsc:.3f} (feat={bfs:.3f} bdy={bbs:.3f}) in40={len(inliers)/max(1,len(da)):.2f} med={med_m:.1f}m",
            flush=True,
        )

    with open(GEOREF_JSON, "w") as f:
        json.dump(out_sheets, f, indent=2)

    # Render full mosaic QA overlay on TIGER town boundary + roads + rail + hydro
    _render_qa(cal, out_sheets, cousub_utm)
    print(f"Wrote {GEOREF_JSON} and {C.QA_DIR}/georef_full.png")


def _render_qa(cal, georef, cousub_utm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#17becf"]
    fig, ax = plt.subplots(figsize=(14, 15))
    for i, s in enumerate(C.ALL_SHEETS):
        tr = georef[s]
        s4 = cv2.imread(os.path.join(LINES4X_DIR, f"map_{int(s):02d}.png"), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.where(s4 > 60)
        if len(xs) > 16000:
            rng = np.random.default_rng(100 + i)
            idx = rng.choice(len(xs), size=16000, replace=False)
            xs, ys = xs[idx], ys[idx]
        pts = np.column_stack([(xs + 0.5) * 4.0, (ys + 0.5) * 4.0])
        e, n = transform_pts(pts, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        ax.scatter(e, n, s=0.35, c=colors[i], alpha=0.55, label=f"Map {s} ({tr['theta_ccw_deg']:.2f}°, {tr['scale_ft_per_in']:.0f}'/in, med={tr['inlier_med_m']}m)")

    for kind, col, lw in [("hydro", "#1f78b4", 0.9), ("rail", "#555555", 1.1), ("road", "#222222", 0.8)]:
        for _, g in G.load_edges_utm(kind):
            parts = list(g.geoms) if hasattr(g, "geoms") else [g]
            for pt in parts:
                c = np.asarray(pt.coords)
                ax.plot(c[:, 0], c[:, 1], color=col, lw=lw, alpha=0.75)
    bx, by = cousub_utm.exterior.xy
    ax.plot(bx, by, color="black", lw=2.0, linestyle="--", label="TIGER 2301901115")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8, markerscale=8)
    ax.set_title("Alton ME — 8-sheet chamfer georeferencing vs TIGER boundary/roads/rail/hydro")
    minx, miny, maxx, maxy = cousub_utm.bounds
    ax.set_xlim(minx - 700, maxx + 700)
    ax.set_ylim(miny - 700, maxy + 700)
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_full.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    georeference()
