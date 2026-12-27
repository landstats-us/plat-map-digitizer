"""Stage 2: Georeference all 20 Guilford tax-map sheets against town boundary, neighboring
town lines, Overture roads, Overture water shorelines, and USGS NHD+ streams.

Rural sheets (Maps 1-9, 1"=500'): initialized on Guilford's 3x3 survey grid, matched with
  chamfer distance transform over (theta, e0, n0, scale).
Village insets (Maps 10-16, 1"=100'): matched inside SW village zone against dense street grid
  + Piscataquis River shoreline (searching sheet rotation from the north-arrow/street geometry!).
Davis Pond insets (Maps 17-19, 1"=100'): matched inside NW First/Second Davis Pond zone against
  pond shorelines + roads + Willimantic/Abbot town lines.
Salmon Stream Pond inset (Map 20, 1"=200'): matched inside Map 5 / Salmon Stream Pond zone.

Outputs:
  * data/guilford/work/georef.json
  * qa/guilford/georef_full.png
  * qa/guilford/georef_insets.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon
import config as C
import geo_utils as G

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


def _rasterize_geoms(geoms, origin_e, origin_n, res, W, H, thickness=1):
    canvas = np.zeros((H, W), dtype=np.uint8)
    for g in geoms:
        if g is None or g.is_empty:
            continue
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for pt in parts:
            if isinstance(pt, Polygon):
                rings = [pt.exterior] + list(pt.interiors)
                for rg in rings:
                    cs = np.asarray(rg.coords, dtype=np.float64)
                    px = np.round((cs[:, 0] - origin_e) / res).astype(np.int32)
                    py = np.round((origin_n - cs[:, 1]) / res).astype(np.int32)
                    cv2.polylines(canvas, [np.column_stack([px, py])], False, 255, thickness)
            elif hasattr(pt, "coords"):
                cs = np.asarray(pt.coords, dtype=np.float64)
                if len(cs) < 2:
                    continue
                px = np.round((cs[:, 0] - origin_e) / res).astype(np.int32)
                py = np.round((origin_n - cs[:, 1]) / res).astype(np.int32)
                cv2.polylines(canvas, [np.column_stack([px, py])], False, 255, thickness)
    return canvas


def _build_dt_raster(cousub_utm, roads, hydro, res=10.0, pad=1200.0):
    minx, miny, maxx, maxy = cousub_utm.bounds
    origin_e = minx - pad
    origin_n = maxy + pad
    W = int(np.ceil((maxx - minx + 2 * pad) / res))
    H = int(np.ceil((maxy - miny + 2 * pad) / res))

    # Boundary line
    b_geoms = [cousub_utm.boundary]
    c_bdy = _rasterize_geoms(b_geoms, origin_e, origin_n, res, W, H, 1)
    c_road = _rasterize_geoms(roads, origin_e, origin_n, res, W, H, 1)
    c_hydro = _rasterize_geoms(hydro, origin_e, origin_n, res, W, H, 1)
    c_all = np.maximum.reduce([c_bdy, c_road, c_hydro])

    dt_all = cv2.distanceTransform((c_all == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_bdy = cv2.distanceTransform((c_bdy == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_road = cv2.distanceTransform((c_road == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_hydro = cv2.distanceTransform((c_hydro == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    return {
        "origin_e": origin_e,
        "origin_n": origin_n,
        "res": res,
        "dt_all": dt_all,
        "dt_bdy": dt_bdy,
        "dt_road": dt_road,
        "dt_hydro": dt_hydro,
    }


def _extract_feature_points(sheet: str, info: dict, max_pts: int = 8000):
    os.makedirs(LINES4X_DIR, exist_ok=True)
    gray = cv2.imread(info["rect_path"], cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    fx0, fy0, fx1, fy1 = info["frame_box"]
    ink = (gray < 160).astype(np.uint8)
    # Zero out outer frame border & title/legend blocks
    pad = 14
    ink[:fy0 + pad, :] = 0
    ink[fy1 - pad:, :] = 0
    ink[:, :fx0 + pad] = 0
    ink[:, fx1 - pad:] = 0
    ty = min(H, info["title_y"] + 80)
    ink[ty:, int(fx0 + (fx1 - fx0) * 0.72):] = 0
    ink[min(H, info["title_y"] + 210):, :int(fx0 + (fx1 - fx0) * 0.25)] = 0

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    max_dim = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (areas >= 900) | (max_dim >= 155)
    keep[0] = False
    clean = keep[lbl].astype(np.uint8)

    s4 = cv2.resize(clean * 255, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(LINES4X_DIR, f"map_{int(sheet):02d}.png"), s4)

    ys, xs = np.where(s4 > 40)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    rng = np.random.default_rng(2302100 + int(sheet))
    if len(xs) > max_pts:
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs_s, ys_s = xs[idx], ys[idx]
    else:
        xs_s, ys_s = xs, ys
    pts = np.column_stack([(xs_s + 0.5) * 4.0, (ys_s + 0.5) * 4.0])

    # Long linework points (major roads, riverbanks, town boundary)
    keep_l = max_dim >= 900
    keep_l[0] = False
    s4_l = cv2.resize(keep_l[lbl].astype(np.uint8) * 255, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    yl, xl = np.where(s4_l > 40)
    if len(xl) > 3500:
        idx = rng.choice(len(xl), size=3500, replace=False)
        xl, yl = xl[idx], yl[idx]
    long_pts = np.column_stack([(xl + 0.5) * 4.0, (yl + 0.5) * 4.0]) if len(xl) else pts
    return pts, long_pts


def _score_pts(pts, long_pts, cx, cy, sm, th, e0, n0, ref, sf=24.0, sb=24.0, w_bdy=0.35, w_road=0.45, w_hydro=0.20):
    le, ln = transform_pts(pts, cx, cy, sm, th, e0, n0)
    da = _sample_dt(ref["dt_all"], ref["origin_e"], ref["origin_n"], ref["res"], le, ln)
    dr = _sample_dt(ref["dt_road"], ref["origin_e"], ref["origin_n"], ref["res"], le, ln)
    dh = _sample_dt(ref["dt_hydro"], ref["origin_e"], ref["origin_n"], ref["res"], le, ln)
    s_all = float(np.mean(np.exp(-0.5 * (da / sf) ** 2)))
    s_road = float(np.mean(np.exp(-0.5 * (dr / sf) ** 2)))
    s_hydro = float(np.mean(np.exp(-0.5 * (dh / sf) ** 2)))
    if len(long_pts):
        be, bn = transform_pts(long_pts, cx, cy, sm, th, e0, n0)
        db = _sample_dt(ref["dt_bdy"], ref["origin_e"], ref["origin_n"], ref["res"], be, bn)
        s_bdy = float(np.mean(np.exp(-0.5 * (db / sb) ** 2)))
    else:
        s_bdy = 0.0
    total = (1.0 - w_bdy) * s_all + w_bdy * s_bdy + 0.15 * (w_road * s_road + w_hydro * s_hydro)
    return total, s_all, s_bdy, s_road, s_hydro


def _rural_priors(cousub_utm):
    """Compute approximate (e, n) center priors for Guilford's 3x3 rural grid."""
    minx, miny, maxx, maxy = cousub_utm.bounds
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    w, h = maxx - minx, maxy - miny
    priors = {}
    for s, (row, col) in C.GRID_POS.items():
        # col: 0=W, 1=C, 2=E ; row: 0=S, 1=M, 2=N
        pe = minx + (col + 0.5) * w / 3.0
        pn = miny + (row + 0.5) * h / 3.0
        priors[s] = (pe, pn)
    return priors


def _search_sheet(sheet, pts, long_pts, cx, cy, scale_nom, theta_grid, e_grid, n_grid, ref,
                  sf_coarse=45.0, sb_coarse=45.0, sf_fine=14.0, sb_fine=14.0,
                  max_dtheta=3.5, max_scale_dev=0.035, w_bdy=0.35, w_road=0.45, w_hydro=0.20,
                  e_bounds=None, n_bounds=None):
    # Stage 1: coarse grid
    best = (-1.0, theta_grid[0], e_grid[0], n_grid[0])
    # Subsample points for blazing speed during coarse grid
    p_c = pts[::4] if len(pts) > 1500 else pts
    lp_c = long_pts[::3] if len(long_pts) > 900 else long_pts
    for th in theta_grid:
        for e0 in e_grid:
            for n0 in n_grid:
                sc, *_ = _score_pts(p_c, lp_c, cx, cy, scale_nom, th, e0, n0, ref,
                                    sf=sf_coarse, sb=sb_coarse, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro)
                if sc > best[0]:
                    best = (sc, th, e0, n0)

    _, th_f, e_f, n_f = best
    # Stage 2: medium refinement grid around best
    de = (e_grid[1] - e_grid[0]) if len(e_grid) > 1 else 150.0
    dn = (n_grid[1] - n_grid[0]) if len(n_grid) > 1 else 150.0
    dt_step = abs(theta_grid[1] - theta_grid[0]) if len(theta_grid) > 1 else 2.0
    th2 = np.linspace(th_f - dt_step, th_f + dt_step, 5)
    e2 = np.linspace(e_f - de, e_f + de, 5)
    n2 = np.linspace(n_f - dn, n_f + dn, 5)
    p_m = pts[::2] if len(pts) > 2500 else pts
    lp_m = long_pts[::2] if len(long_pts) > 1500 else long_pts
    best2 = (-1.0, th_f, e_f, n_f)
    for th in th2:
        for e0 in e2:
            for n0 in n2:
                sc, *_ = _score_pts(p_m, lp_m, cx, cy, scale_nom, th, e0, n0, ref,
                                    sf=sf_coarse * 0.55, sb=sb_coarse * 0.55,
                                    w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro)
                if sc > best2[0]:
                    best2 = (sc, th, e0, n0)

    _, th0, e0_init, n0_init = best2

    # Stage 3: continuous Powell refinement (scale, theta, e0, n0)
    def _obj(u, sf, sb):
        sm = scale_nom * (1.0 + u[0] * 0.004)
        if abs(sm / scale_nom - 1.0) > max_scale_dev:
            return 10.0
        th = th0 + u[1] * 0.25
        if abs(th - th0) > max_dtheta:
            return 10.0
        ee = e0_init + u[2] * 12.0
        nn = n0_init + u[3] * 12.0
        if e_bounds and not (e_bounds[0] <= ee <= e_bounds[1]):
            return 10.0
        if n_bounds and not (n_bounds[0] <= nn <= n_bounds[1]):
            return 10.0
        sc, *_ = _score_pts(pts, long_pts, cx, cy, sm, th, ee, nn, ref,
                            sf=sf, sb=sb, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro)
        return -sc

    r1 = minimize(_obj, [0.0, 0.0, 0.0, 0.0], args=(sf_fine * 2.0, sb_fine * 2.0),
                  method="Powell", options={"xtol": 0.02, "ftol": 1e-4, "maxiter": 60})
    r2 = minimize(_obj, r1.x, args=(sf_fine, sb_fine),
                  method="Powell", options={"xtol": 0.01, "ftol": 1e-4, "maxiter": 60})
    u = r2.x
    bsm = scale_nom * (1.0 + u[0] * 0.004)
    bth = th0 + u[1] * 0.25
    be0 = e0_init + u[2] * 12.0
    bn0 = n0_init + u[3] * 12.0
    bsc, bsall, bsbdy, bsrd, bshy = _score_pts(pts, long_pts, cx, cy, bsm, bth, be0, bn0, ref,
                                               sf=sf_fine, sb=sb_fine, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro)
    return bsm, bth, be0, bn0, bsc, bsall, bsbdy, bsrd, bshy


def georeference(sheets_arg: list[str] | None = None):
    cal = json.load(open(CAL_JSON))
    cousub_utm = G.load_boundary_utm()
    roads = [g for p, g in G.load_edges_utm("road") if p.get("class") not in ("footway", "path", "steps", "track")]
    if not roads:
        roads = [g for _, g in G.load_edges_utm("tiger_road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")] + [g for _, g in G.load_edges_utm("hydro_stream")]
    hydro_shore = [g for _, g in G.load_edges_utm("hydro")]

    # Build two DT rasters: 10m for rural (fast, wide coverage) and 3m for insets (ultra-crisp streets/shore!)
    ref_rural = _build_dt_raster(cousub_utm, roads, hydro, res=10.0, pad=1800.0)
    ref_inset = _build_dt_raster(cousub_utm, roads, hydro_shore, res=4.0, pad=800.0)

    out_sheets = json.load(open(GEOREF_JSON)) if os.path.exists(GEOREF_JSON) else {}
    priors = _rural_priors(cousub_utm)
    targets = sheets_arg or C.ALL_SHEETS

    # First pass: rural sheets (discover shared dominant rotation from Map 1/2/4/5)
    rural_targets = [s for s in targets if s in C.RURAL_SHEETS]
    for s in rural_targets:
        info = cal[s]
        pts, long_pts = _extract_feature_points(s, info)
        cx, cy = info["width"] / 2.0, info["height"] / 2.0
        scale_nom = C.M_PER_FT / info["nominal_px_per_ft"]
        pe, pn = priors[s]
        # Allow wide theta search for first sheet; tighten once consistent or keep [-16..+16]
        th_grid = np.linspace(-15.0, 15.0, 13) if s in ("1", "2", "4", "7") and "1" not in out_sheets else np.linspace(-12.0, 12.0, 9)
        if "1" in out_sheets and abs(out_sheets["1"]["score"]) > 0.25:
            th0_r = out_sheets["1"]["theta_ccw_deg"]
            th_grid = np.linspace(th0_r - 3.0, th0_r + 3.0, 7)
        e_grid = np.linspace(pe - 1500.0, pe + 1500.0, 11)
        n_grid = np.linspace(pn - 1500.0, pn + 1500.0, 11)
        bsm, bth, be0, bn0, bsc, bsall, bsbdy, bsrd, bshy = _search_sheet(
            s, pts, long_pts, cx, cy, scale_nom, th_grid, e_grid, n_grid, ref_rural,
            sf_coarse=75.0, sb_coarse=75.0, sf_fine=16.0, sb_fine=16.0,
            max_dtheta=3.0, max_scale_dev=0.04, w_bdy=0.35, w_road=0.45, w_hydro=0.20,
        )
        le, ln = transform_pts(pts, cx, cy, bsm, bth, be0, bn0)
        da = _sample_dt(ref_rural["dt_all"], ref_rural["origin_e"], ref_rural["origin_n"], ref_rural["res"], le, ln)
        in40 = da[da < 40.0]
        px_per_ft = C.M_PER_FT / bsm
        ft_per_in = C.NOMINAL_DPI / px_per_ft
        out_sheets[s] = {
            "sheet": s, "kind": info["kind"], "cx_px": cx, "cy_px": cy,
            "scale_m_per_px": round(float(bsm), 8),
            "px_per_ft": round(float(px_per_ft), 5),
            "scale_ft_per_in": round(float(ft_per_in), 2),
            "scale_ratio_vs_nom": round(float(bsm / scale_nom), 5),
            "theta_ccw_deg": round(float(bth), 4),
            "e0": round(float(be0), 2), "n0": round(float(bn0), 2),
            "score": round(float(bsc), 4), "all_score": round(float(bsall), 4),
            "bdy_score": round(float(bsbdy), 4), "road_score": round(float(bsrd), 4),
            "hydro_score": round(float(bshy), 4),
            "inlier_frac_40m": round(float(len(in40) / max(1, len(da))), 3),
            "inlier_med_m": round(float(np.median(in40)) if len(in40) else 999.0, 2),
        }
        print(
            f"Map {int(s):02d} (rural): th={bth:+.3f}° sc={ft_per_in:.1f}'/in ({bsm/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} score={bsc:.3f} (bdy={bsbdy:.3f} rd={bsrd:.3f} hy={bshy:.3f}) "
            f"in40={len(in40)/max(1,len(da)):.2f} med={out_sheets[s]['inlier_med_m']:.1f}m",
            flush=True,
        )

    # Save after rural pass
    with open(GEOREF_JSON, "w") as f:
        json.dump(out_sheets, f, indent=2)

    # Second pass: inset sheets (village 10-16, Davis Pond 17-19, Salmon Stream Pond 20)
    inset_targets = [s for s in targets if s in C.INSET_SHEETS]
    for s in inset_targets:
        info = cal[s]
        pts, long_pts = _extract_feature_points(s, info)
        cx, cy = info["width"] / 2.0, info["height"] / 2.0
        scale_nom = C.M_PER_FT / info["nominal_px_per_ft"]
        if s in C.VILLAGE_SHEETS:
            # Guilford village SW corner: Piscataquis River & Rt 15/6/150 (e~467000..470800, n~5001200..5003600)
            e_grid = np.linspace(467000.0, 470600.0, 19)
            n_grid = np.linspace(5001400.0, 5003400.0, 11)
            th_grid = np.linspace(-25.0, 25.0, 21)
            w_bdy, w_road, w_hydro = 0.05, 0.70, 0.25
        elif s in C.POND_SHEETS:
            # First/Second Davis Pond NW corner (e~466800..469500, n~5008600..5011600)
            e_grid = np.linspace(466800.0, 469400.0, 14)
            n_grid = np.linspace(5008600.0, 5011400.0, 15)
            th_grid = np.linspace(-20.0, 20.0, 17)
            w_bdy, w_road, w_hydro = 0.15, 0.35, 0.50
        else:
            # Map 20: Salmon Stream Pond (e~473200..475400, n~5006400..5008600)
            e_grid = np.linspace(473200.0, 475400.0, 12)
            n_grid = np.linspace(5006400.0, 5008600.0, 12)
            th_grid = np.linspace(-20.0, 20.0, 17)
            w_bdy, w_road, w_hydro = 0.0, 0.45, 0.55

        bsm, bth, be0, bn0, bsc, bsall, bsbdy, bsrd, bshy = _search_sheet(
            s, pts, long_pts, cx, cy, scale_nom, th_grid, e_grid, n_grid, ref_inset,
            sf_coarse=45.0, sb_coarse=45.0, sf_fine=10.0, sb_fine=12.0,
            max_dtheta=4.0, max_scale_dev=0.05, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
            e_bounds=(e_grid[0] - 400, e_grid[-1] + 400),
            n_bounds=(n_grid[0] - 400, n_grid[-1] + 400),
        )
        le, ln = transform_pts(pts, cx, cy, bsm, bth, be0, bn0)
        da = _sample_dt(ref_inset["dt_all"], ref_inset["origin_e"], ref_inset["origin_n"], ref_inset["res"], le, ln)
        in20 = da[da < 20.0]
        px_per_ft = C.M_PER_FT / bsm
        ft_per_in = C.NOMINAL_DPI / px_per_ft
        out_sheets[s] = {
            "sheet": s, "kind": info["kind"], "cx_px": cx, "cy_px": cy,
            "scale_m_per_px": round(float(bsm), 8),
            "px_per_ft": round(float(px_per_ft), 5),
            "scale_ft_per_in": round(float(ft_per_in), 2),
            "scale_ratio_vs_nom": round(float(bsm / scale_nom), 5),
            "theta_ccw_deg": round(float(bth), 4),
            "e0": round(float(be0), 2), "n0": round(float(bn0), 2),
            "score": round(float(bsc), 4), "all_score": round(float(bsall), 4),
            "bdy_score": round(float(bsbdy), 4), "road_score": round(float(bsrd), 4),
            "hydro_score": round(float(bshy), 4),
            "inlier_frac_20m": round(float(len(in20) / max(1, len(da))), 3),
            "inlier_med_m": round(float(np.median(in20)) if len(in20) else 999.0, 2),
        }
        print(
            f"Map {int(s):02d} ({info['kind']:10s}): th={bth:+.3f}° sc={ft_per_in:.1f}'/in ({bsm/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} score={bsc:.3f} (rd={bsrd:.3f} hy={bshy:.3f}) "
            f"in20={len(in20)/max(1,len(da)):.2f} med={out_sheets[s]['inlier_med_m']:.1f}m",
            flush=True,
        )

    with open(GEOREF_JSON, "w") as f:
        json.dump(out_sheets, f, indent=2)

    _render_qa(out_sheets, cousub_utm, roads, hydro)
    print(f"Wrote {GEOREF_JSON} and QA plots in {C.QA_DIR}")


def _render_qa(georef, cousub_utm, roads, hydro):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(15, 14))
    for i, s in enumerate(C.ALL_SHEETS):
        if s not in georef:
            continue
        tr = georef[s]
        p4 = os.path.join(LINES4X_DIR, f"map_{int(s):02d}.png")
        if not os.path.exists(p4):
            continue
        s4 = cv2.imread(p4, cv2.IMREAD_GRAYSCALE)
        ys, xs = np.where(s4 > 60)
        if len(xs) > 10000:
            rng = np.random.default_rng(100 + i)
            idx = rng.choice(len(xs), size=10000, replace=False)
            xs, ys = xs[idx], ys[idx]
        pts = np.column_stack([(xs + 0.5) * 4.0, (ys + 0.5) * 4.0])
        e, n = transform_pts(pts, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        ax.scatter(e, n, s=0.3, color=cmap(i), alpha=0.55,
                   label=f"M{s} ({tr['theta_ccw_deg']:+.1f}°, {tr['scale_ft_per_in']:.0f}'/in, med={tr['inlier_med_m']}m)")

    for g_list, col, lw in [(hydro, "#1f78b4", 0.8), (roads, "#333333", 0.7)]:
        for g in g_list:
            parts = list(g.geoms) if hasattr(g, "geoms") else [g]
            for pt in parts:
                if hasattr(pt, "coords"):
                    c = np.asarray(pt.coords)
                    ax.plot(c[:, 0], c[:, 1], color=col, lw=lw, alpha=0.7)
    bdy_poly = max(cousub_utm.geoms, key=lambda g: g.area) if hasattr(cousub_utm, "geoms") else cousub_utm
    bx, by = bdy_poly.exterior.xy
    ax.plot(bx, by, "k--", lw=2.0, label="TIGER 2302130095")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, markerscale=10)
    minx, miny, maxx, maxy = cousub_utm.bounds
    ax.set_xlim(minx - 600, maxx + 600)
    ax.set_ylim(miny - 600, maxy + 600)
    ax.set_title("Guilford ME — 20-sheet georeferencing vs TIGER boundary, Overture roads & hydro")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_full.png"), dpi=140)
    plt.close(fig)

    # Zoomed 3-panel inset QA
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    panels = [
        ("Village (Maps 10-16)", C.VILLAGE_SHEETS, (466700, 470800, 5001000, 5003600)),
        ("Davis Pond (Maps 17-19)", C.POND_SHEETS, (466600, 469800, 5008300, 5011600)),
        ("Salmon Stream Pond (Map 20)", ["20", "5"], (473000, 475800, 5006200, 5008900)),
    ]
    for ax, (title, slist, (x0, x1, y0, y1)) in zip(axes, panels):
        for i, s in enumerate(slist):
            if s not in georef:
                continue
            tr = georef[s]
            p4 = os.path.join(LINES4X_DIR, f"map_{int(s):02d}.png")
            if not os.path.exists(p4):
                continue
            s4 = cv2.imread(p4, cv2.IMREAD_GRAYSCALE)
            ys, xs = np.where(s4 > 60)
            if len(xs) > 18000:
                rng = np.random.default_rng(200 + int(s))
                idx = rng.choice(len(xs), size=18000, replace=False)
                xs, ys = xs[idx], ys[idx]
            pts = np.column_stack([(xs + 0.5) * 4.0, (ys + 0.5) * 4.0])
            e, n = transform_pts(pts, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            ax.scatter(e, n, s=0.35, color=cmap(int(s) - 1), alpha=0.6, label=f"M{s} ({tr['theta_ccw_deg']:+.1f}°, {tr['inlier_med_m']}m)")
        for g_list, col, lw in [(hydro, "#1f78b4", 1.1), (roads, "#111111", 0.9)]:
            for g in g_list:
                parts = list(g.geoms) if hasattr(g, "geoms") else [g]
                for pt in parts:
                    if hasattr(pt, "coords"):
                        c = np.asarray(pt.coords)
                        ax.plot(c[:, 0], c[:, 1], color=col, lw=lw, alpha=0.7)
        ax.plot(bx, by, "k--", lw=1.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.legend(fontsize=7.5, markerscale=10, loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_insets.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    georeference(sys.argv[1:] or None)
