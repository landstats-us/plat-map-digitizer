"""Stage 2: Georeference all 27 Oakfield tax-map sheets against town boundary,
Overture roads, Overture water shorelines, and USGS NHD+ streams using chamfer distance transforms.

Outputs:
  * data/oakfield/work/georef.json
  * qa/oakfield/georef_full.png
  * qa/oakfield/georef_insets.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Polygon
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
                for rg in [pt.exterior] + list(pt.interiors):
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


def _build_dt_raster(cousub_utm, roads, hydro, res=10.0, pad=1500.0):
    minx, miny, maxx, maxy = cousub_utm.bounds
    origin_e = minx - pad
    origin_n = maxy + pad
    W = int(np.ceil((maxx - minx + 2 * pad) / res))
    H = int(np.ceil((maxy - miny + 2 * pad) / res))

    c_bdy = _rasterize_geoms([cousub_utm.boundary], origin_e, origin_n, res, W, H, 1)
    c_road = _rasterize_geoms(roads, origin_e, origin_n, res, W, H, 1)
    c_hydro = _rasterize_geoms(hydro, origin_e, origin_n, res, W, H, 1)
    c_all = np.maximum.reduce([c_bdy, c_road, c_hydro])

    return {
        "origin_e": origin_e,
        "origin_n": origin_n,
        "res": res,
        "dt_all": cv2.distanceTransform((c_all == 0).astype(np.uint8), cv2.DIST_L2, 3) * res,
        "dt_bdy": cv2.distanceTransform((c_bdy == 0).astype(np.uint8), cv2.DIST_L2, 3) * res,
        "dt_road": cv2.distanceTransform((c_road == 0).astype(np.uint8), cv2.DIST_L2, 3) * res,
        "dt_hydro": cv2.distanceTransform((c_hydro == 0).astype(np.uint8), cv2.DIST_L2, 3) * res,
    }


def _extract_feature_points(sheet: str, info: dict, max_pts: int = 7500):
    """Extract clean long-line feature points from 150 dpi flat-field grayscale sheet."""
    os.makedirs(LINES4X_DIR, exist_ok=True)
    gray = cv2.imread(info["rect_path"], cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    fx0, fy0, fx1, fy1 = info["frame_box"]
    ink = (gray < 190).astype(np.uint8)
    # Zero out outer margins/neatlines and bottom-right title block + bottom-left legend
    pad_l = max(18, fx0 + 18) if fx0 > 20 else 280
    pad_r = min(W - 18, fx1 - 18) if fx1 < W - 20 else W - 200
    pad_t = max(18, fy0 + 18) if fy0 > 20 else 160
    pad_b = min(H - 18, fy1 - 18) if fy1 < H - 20 else H - 220
    ink[:pad_t, :] = 0
    ink[pad_b:, :] = 0
    ink[:, :pad_l] = 0
    ink[:, pad_r:] = 0
    # Title block bottom-right & legend bottom-left
    ink[int(H * 0.85):, int(W * 0.72):] = 0
    ink[int(H * 0.88):, :int(W * 0.28)] = 0
    # North arrow strip (far left side on Sewall maps ~ x < 0.085*W? No, careful on Map 10/14/etc.)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    max_dim = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    # At 150 dpi, parcel text glyphs are ~10-24 px tall; parcel/road lines are >=55 px or >=160 px area
    keep = (areas >= 180) | (max_dim >= 58)
    keep[0] = False
    clean = keep[lbl].astype(np.uint8)

    s2 = cv2.resize(clean * 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(LINES4X_DIR, f"map_{sheet.lower()}.png"), s2)

    ys, xs = np.where(s2 > 35)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    rng = np.random.default_rng(2300300 + C.SHEETS[sheet]["index"])
    if len(xs) > max_pts:
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs_s, ys_s = xs[idx], ys[idx]
    else:
        xs_s, ys_s = xs, ys
    pts = np.column_stack([(xs_s + 0.5) * 2.0, (ys_s + 0.5) * 2.0])

    # Long linework points (major roads, lakeshores, town lines)
    keep_l = max_dim >= 280
    keep_l[0] = False
    s2_l = cv2.resize(keep_l[lbl].astype(np.uint8) * 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    yl, xl = np.where(s2_l > 35)
    if len(xl) > 3500:
        idx = rng.choice(len(xl), size=3500, replace=False)
        xl, yl = xl[idx], yl[idx]
    long_pts = np.column_stack([(xl + 0.5) * 2.0, (yl + 0.5) * 2.0]) if len(xl) else pts
    return pts, long_pts


def _score_pts(pts, long_pts, cx, cy, sm, th, e0, n0, ref, sf=24.0, sb=24.0,
               w_bdy=0.35, w_road=0.45, w_hydro=0.20):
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


def _search_sheet(pts, long_pts, cx, cy, scale_nom, theta_grid, e_grid, n_grid, ref,
                  sf_coarse=60.0, sb_coarse=60.0, sf_fine=14.0, sb_fine=14.0,
                  max_dtheta=4.0, max_scale_dev=0.05, w_bdy=0.35, w_road=0.45, w_hydro=0.20,
                  e_bounds=None, n_bounds=None):
    best = (-1.0, float(theta_grid[0]), float(e_grid[0]), float(n_grid[0]))
    p_c = pts[::4] if len(pts) > 1500 else pts
    lp_c = long_pts[::3] if len(long_pts) > 900 else long_pts
    for th in theta_grid:
        for e0 in e_grid:
            for n0 in n_grid:
                sc, *_ = _score_pts(
                    p_c, lp_c, cx, cy, scale_nom, th, e0, n0, ref,
                    sf=sf_coarse, sb=sb_coarse, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
                )
                if sc > best[0]:
                    best = (sc, float(th), float(e0), float(n0))

    _, th_f, e_f, n_f = best
    de = float(e_grid[1] - e_grid[0]) if len(e_grid) > 1 else 150.0
    dn = float(n_grid[1] - n_grid[0]) if len(n_grid) > 1 else 150.0
    dt_step = abs(float(theta_grid[1] - theta_grid[0])) if len(theta_grid) > 1 else 2.0
    th2 = np.linspace(th_f - dt_step, th_f + dt_step, 5)
    e2 = np.linspace(e_f - de, e_f + de, 5)
    n2 = np.linspace(n_f - dn, n_f + dn, 5)
    p_m = pts[::2] if len(pts) > 2500 else pts
    lp_m = long_pts[::2] if len(long_pts) > 1500 else long_pts
    best2 = (-1.0, th_f, e_f, n_f)
    for th in th2:
        for e0 in e2:
            for n0 in n2:
                sc, *_ = _score_pts(
                    p_m, lp_m, cx, cy, scale_nom, th, e0, n0, ref,
                    sf=sf_coarse * 0.5, sb=sb_coarse * 0.5,
                    w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
                )
                if sc > best2[0]:
                    best2 = (sc, float(th), float(e0), float(n0))

    _, th0, e0_init, n0_init = best2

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
        sc, *_ = _score_pts(
            pts, long_pts, cx, cy, sm, th, ee, nn, ref,
            sf=sf, sb=sb, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
        )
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
    bsc, bsall, bsbdy, bsrd, bshy = _score_pts(
        pts, long_pts, cx, cy, bsm, bth, be0, bn0, ref,
        sf=sf_fine, sb=sb_fine, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
    )
    return bsm, bth, be0, bn0, bsc, bsall, bsbdy, bsrd, bshy


def _rural_priors():
    """Approximate (e, n) center priors for Oakfield's 11 available rural sheets from TaxMapIndex.pdf.
    Town UTM bounds: E=564334..574286 (9.95 km), N=5098561..5108143 (9.58 km).
    """
    return {
        "1":  (566100.0, 5099800.0),
        "2":  (569200.0, 5099900.0),
        "3":  (572600.0, 5099900.0),
        "4":  (566100.0, 5102600.0),
        "5":  (569400.0, 5102800.0),
        "6":  (572600.0, 5102800.0),
        "7":  (566100.0, 5105600.0),
        "8":  (569300.0, 5105600.0),
        "10": (566200.0, 5107300.0),
        "11": (569400.0, 5107300.0),
        "12": (572500.0, 5107300.0),
    }


def _inset_search_spec(s: str):
    """Return (e_range, n_range, th_range, w_bdy, w_road, w_hydro) for each 1\"=100' inset sheet.
    North-arrow rotations verified visually from inset_north_arrows.png and check_arrows_6.png:
      * M22, M23, M23A, M24, M25: north points LEFT -> theta ~ -90 deg (CW 90).
      * M16, M16A: north tilts ~15-18 deg left -> theta ~ -18/-15 deg.
      * M13, M13A, M14, M15, M17, M18, M19, M20, M21: north points UP -> theta ~ 0 deg.
    """
    if s in ("13", "13A"):
        if s == "13":
            return (571500, 572800, 14), (5098300, 5099300, 11), (-6, 6, 13), 0.15, 0.20, 0.65
        return (572300, 573500, 13), (5098400, 5099200, 9), (-6, 6, 13), 0.15, 0.15, 0.70
    if s == "22":
        # Spaulding Lake west half (theta ~ -90)
        return (568500, 569250, 16), (5105900, 5106550, 14), (-96, -84, 13), 0.0, 0.20, 0.80
    if s == "23":
        # Spaulding Lake middle (theta ~ -90)
        return (569000, 569700, 15), (5105900, 5106600, 15), (-96, -84, 13), 0.0, 0.20, 0.80
    if s == "23A":
        # Spaulding Lake east lobe (theta ~ -90)
        return (569400, 570150, 16), (5106000, 5106750, 16), (-96, -84, 13), 0.0, 0.15, 0.85
    if s == "24":
        # Timoney Lake north half (Smyrna line is RIGHT edge on sheet -> top after -90 deg)
        return (570850, 571350, 11), (5107820, 5108120, 11), (-93, -87, 13), 0.15, 0.20, 0.65
    if s == "25":
        # Timoney Lake south/west half (theta ~ -90)
        return (570400, 571150, 16), (5107300, 5107950, 14), (-96, -84, 13), 0.05, 0.25, 0.70
    zones = {
        "14":  ((564700, 565050, 8),  (5104050, 5104450, 9),  (-5, 5, 11),    0.05, 0.55, 0.40),
        "15":  ((564400, 565200, 9),  (5104450, 5105300, 10), (-6, 6, 13),    0.15, 0.55, 0.30),
        "16":  ((564550, 565350, 9),  (5105050, 5105750, 9),  (-25, -10, 16), 0.05, 0.65, 0.30),
        "16A": ((564750, 565650, 10), (5105150, 5105850, 9),  (-24, -8, 17),  0.0,  0.65, 0.35),
        "17":  ((565250, 566250, 12), (5105250, 5106050, 10), (-6, 6, 13),    0.0,  0.85, 0.15),
        "18":  ((564900, 565400, 11), (5105750, 5106200, 10), (-4, 4, 9),     0.0,  0.50, 0.50),
        "19":  ((564400, 564850, 10), (5106100, 5106650, 12), (-4, 4, 9),     0.25, 0.50, 0.25),
        "20":  ((564400, 564850, 10), (5106800, 5107350, 12), (-4, 4, 9),     0.25, 0.55, 0.20),
        "21":  ((564300, 565150, 10), (5107350, 5108200, 10), (-6, 6, 13),    0.35, 0.45, 0.20),
    }
    return zones[s]


def georeference(sheets_arg: list[str] | None = None):
    cal = json.load(open(CAL_JSON))
    cousub_utm = G.load_boundary_utm()
    roads = [g for p, g in G.load_edges_utm("road") if p.get("class") not in ("footway", "path", "steps", "track")]
    if not roads:
        roads = [g for _, g in G.load_edges_utm("tiger_road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")] + [g for _, g in G.load_edges_utm("hydro_stream")]
    hydro_shore = [g for _, g in G.load_edges_utm("hydro")]

    ref_rural = _build_dt_raster(cousub_utm, roads, hydro, res=10.0, pad=1800.0)
    ref_inset = _build_dt_raster(cousub_utm, roads, hydro_shore, res=4.0, pad=800.0)

    out_sheets = json.load(open(GEOREF_JSON)) if os.path.exists(GEOREF_JSON) else {}
    priors = _rural_priors()
    targets = sheets_arg or C.ALL_SHEETS

    rural_targets = [s for s in targets if s in C.RURAL_SHEETS]
    for s in rural_targets:
        info = cal[s]
        pts, long_pts = _extract_feature_points(s, info)
        cx, cy = info["width"] / 2.0, info["height"] / 2.0
        scale_nom = C.M_PER_FT / info["nominal_px_per_ft"]
        pe, pn = priors[s]
        th_grid = np.linspace(-3.0, 3.0, 7) if s == "5" else np.linspace(-8.0, 8.0, 9)
        if s == "5":
            # Map 5 sits cleanly between Map 4 (east edge ~568100) and Map 6 (west edge ~570600)
            e_grid = np.linspace(568900.0, 570100.0, 13)
            n_grid = np.linspace(5102100.0, 5103400.0, 14)
            w_bdy, w_road, w_hydro = 0.0, 0.80, 0.20
            eb, nb = (568600.0, 570300.0), (5101800.0, 5103600.0)
        elif s == "2":
            # Map 2 sits right between Map 1 (e0=566202, n0=5099873) and Map 3 (e0=572656, n0=5099883)
            e_grid = np.linspace(569000.0, 570200.0, 13)
            n_grid = np.linspace(5099600.0, 5100200.0, 13)
            w_bdy, w_road, w_hydro = 0.45, 0.40, 0.15
            eb, nb = (568600.0, 570500.0), (5099400.0, 5100400.0)
        else:
            e_grid = np.linspace(pe - 1500.0, pe + 1500.0, 13)
            n_grid = np.linspace(pn - 1400.0, pn + 1400.0, 13)
            w_bdy, w_road, w_hydro = 0.35, 0.45, 0.20
            eb, nb = None, None
        bsm, bth, be0, bn0, bsc, bsall, bsbdy, bsrd, bshy = _search_sheet(
            pts, long_pts, cx, cy, scale_nom, th_grid, e_grid, n_grid, ref_rural,
            sf_coarse=75.0, sb_coarse=75.0, sf_fine=16.0, sb_fine=16.0,
            max_dtheta=3.0, max_scale_dev=0.04, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
            e_bounds=eb, n_bounds=nb,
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
            f"Map {s:>3s} (rural): th={bth:+.3f}° sc={ft_per_in:.1f}'/in ({bsm/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} score={bsc:.3f} (bdy={bsbdy:.3f} rd={bsrd:.3f} hy={bshy:.3f}) "
            f"in40={len(in40)/max(1,len(da)):.2f} med={out_sheets[s]['inlier_med_m']:.1f}m",
            flush=True,
        )

    with open(GEOREF_JSON, "w") as f:
        json.dump(out_sheets, f, indent=2)

    inset_targets = [s for s in targets if s in C.INSET_SHEETS]
    for s in inset_targets:
        info = cal[s]
        pts, long_pts = _extract_feature_points(s, info)
        cx, cy = info["width"] / 2.0, info["height"] / 2.0
        scale_nom = C.M_PER_FT / info["nominal_px_per_ft"]
        er, nr, thr, w_bdy, w_road, w_hydro = _inset_search_spec(s)
        e_grid = np.linspace(*er)
        n_grid = np.linspace(*nr)
        th_grid = np.linspace(*thr)
        bsm, bth, be0, bn0, bsc, bsall, bsbdy, bsrd, bshy = _search_sheet(
            pts, long_pts, cx, cy, scale_nom, th_grid, e_grid, n_grid, ref_inset,
            sf_coarse=45.0, sb_coarse=45.0, sf_fine=10.0, sb_fine=12.0,
            max_dtheta=4.0, max_scale_dev=0.03, w_bdy=w_bdy, w_road=w_road, w_hydro=w_hydro,
            e_bounds=(er[0] - 250, er[1] + 250),
            n_bounds=(nr[0] - 250, nr[1] + 250),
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
            f"Map {s:>3s} ({info['kind']:10s}): th={bth:+.3f}° sc={ft_per_in:.1f}'/in ({bsm/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} score={bsc:.3f} (bdy={bsbdy:.3f} rd={bsrd:.3f} hy={bshy:.3f}) "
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
        p2 = os.path.join(LINES4X_DIR, f"map_{s.lower()}.png")
        if not os.path.exists(p2):
            continue
        s2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
        ys, xs = np.where(s2 > 50)
        if len(xs) > 9000:
            rng = np.random.default_rng(100 + i)
            idx = rng.choice(len(xs), size=9000, replace=False)
            xs, ys = xs[idx], ys[idx]
        pts = np.column_stack([(xs + 0.5) * 2.0, (ys + 0.5) * 2.0])
        e, n = transform_pts(pts, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        ax.scatter(e, n, s=0.35, color=cmap(i % 20), alpha=0.55,
                   label=f"M{s} ({tr['theta_ccw_deg']:+.1f}°, {tr['scale_ft_per_in']:.0f}'/in, med={tr['inlier_med_m']}m)")

    for g_list, col, lw in [(hydro, "#1f78b4", 0.8), (roads, "#333333", 0.7)]:
        for g in g_list:
            for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
                if hasattr(pt, "coords"):
                    c = np.asarray(pt.coords)
                    ax.plot(c[:, 0], c[:, 1], color=col, lw=lw, alpha=0.7)
    bdy_poly = max(cousub_utm.geoms, key=lambda g: g.area) if hasattr(cousub_utm, "geoms") else cousub_utm
    bx, by = bdy_poly.exterior.xy
    ax.plot(bx, by, "k--", lw=2.0, label="TIGER 2300354385")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, markerscale=10)
    minx, miny, maxx, maxy = cousub_utm.bounds
    ax.set_xlim(minx - 600, maxx + 600)
    ax.set_ylim(miny - 600, maxy + 600)
    ax.set_title("Oakfield ME — 27-sheet georeferencing vs TIGER boundary, Overture roads & hydro")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_full.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    panels = [
        ("Village / West Strip (14-21)", C.VILLAGE_SHEETS, (564100, 566600, 5103700, 5108300)),
        ("Spaulding Lake (22, 23, 23A)", C.LAKE_SPAULDING_SHEETS + ["8"], (568200, 570400, 5105300, 5107100)),
        ("Timoney Lake (24, 25)", C.LAKE_TIMONEY_SHEETS + ["11"], (570000, 571900, 5106900, 5108400)),
        ("Skitacook Lake (13, 13A)", C.LAKE_SKITACOOK_SHEETS + ["3"], (571200, 573900, 5098200, 5099800)),
    ]
    for ax, (title, slist, (x0, x1, y0, y1)) in zip(axes.ravel(), panels):
        for i, s in enumerate(slist):
            if s not in georef:
                continue
            tr = georef[s]
            p2 = os.path.join(LINES4X_DIR, f"map_{s.lower()}.png")
            if not os.path.exists(p2):
                continue
            s2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
            ys, xs = np.where(s2 > 50)
            if len(xs) > 15000:
                rng = np.random.default_rng(200 + i)
                idx = rng.choice(len(xs), size=15000, replace=False)
                xs, ys = xs[idx], ys[idx]
            pts = np.column_stack([(xs + 0.5) * 2.0, (ys + 0.5) * 2.0])
            e, n = transform_pts(pts, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            ax.scatter(e, n, s=0.35, color=cmap(C.SHEETS[s]["index"] % 20), alpha=0.65,
                       label=f"M{s} ({tr['theta_ccw_deg']:+.1f}°, {tr['inlier_med_m']}m)")
        for g_list, col, lw in [(hydro, "#1f78b4", 1.1), (roads, "#111111", 0.9)]:
            for g in g_list:
                for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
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
