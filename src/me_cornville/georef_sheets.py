"""Stage 3: Georeference all 12 Cornville, ME sheets (MAP_1..MAP_12, 1"=500')
directly against TIGER 2024 boundary, roads, and hydro in EPSG:26919, initialized
from the registered INDEX grid (theta ~ 9.18 deg).

Outputs:
  * data/cornville/work/georef.json
  * qa/cornville/georef_full.png
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G
import tiger_control as T


def transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float,
                  theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def make_m2u_3x3(cx_px: float, cy_px: float, scale_m: float, theta_deg: float, e0: float, n0: float) -> np.ndarray:
    th = math.radians(theta_deg)
    ct, st = math.cos(th), math.sin(th)
    # e = ct*s*(x-cx) - st*s*(cy-y) + e0 = (ct*s)*x + (st*s)*y + (e0 - ct*s*cx - st*s*cy)
    # n = st*s*(x-cx) + ct*s*(cy-y) + n0 = (st*s)*x - (ct*s)*y + (n0 - st*s*cx + ct*s*cy)
    return np.array([
        [ct * scale_m, st * scale_m, e0 - ct * scale_m * cx_px - st * scale_m * cy_px],
        [st * scale_m, -ct * scale_m, n0 - st * scale_m * cx_px + ct * scale_m * cy_px],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float,
               e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def _oriented_grid_priors(cousub_utm: Polygon, tilt_deg: float = 9.18):
    th = np.radians(tilt_deg)
    ct, st = np.cos(-th), np.sin(-th)
    c0 = cousub_utm.centroid
    coords = np.asarray(cousub_utm.exterior.coords, dtype=np.float64)
    dx, dy = coords[:, 0] - c0.x, coords[:, 1] - c0.y
    ux = ct * dx - st * dy
    uy = st * dx + ct * dy
    xmin, xmax = float(ux.min()), float(ux.max())
    ymin, ymax = float(uy.min()), float(uy.max())
    ct2, st2 = np.cos(th), np.sin(th)

    def to_en(fx, fy):
        px = xmin + fx * (xmax - xmin)
        py = ymin + fy * (ymax - ymin)
        return (float(ct2 * px - st2 * py + c0.x), float(st2 * px + ct2 * py + c0.y))

    # 3 cols x 4 rows (approximate fractional centers matching INDEX sheet grid!)
    priors = {}
    for s, (row, col) in C.GRID_POS.items():
        priors[s] = to_en((col + 0.5) / 3.0, (row + 0.5) / 4.0)
    return priors


def _sheet_outer_points(parcels: list[dict], step_px: float = 70.0) -> np.ndarray:
    geoms = []
    for p in parcels:
        try:
            g = Polygon(p["rings"][0], p["rings"][1:])
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty and g.area > 0:
                geoms.append(g)
        except Exception:
            continue
    if not geoms:
        return np.zeros((0, 2), dtype=np.float64)
    u = unary_union([g.buffer(50.0) for g in geoms]).buffer(-50.0)
    polys = list(u.geoms) if isinstance(u, MultiPolygon) else ([u] if isinstance(u, Polygon) else [])
    pts = []
    for poly in polys:
        ring = poly.exterior
        L = ring.length
        n = max(20, int(L / step_px))
        for d in np.linspace(0, L, n, endpoint=False):
            pt = ring.interpolate(d)
            pts.append((pt.x, pt.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 8000) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23025 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    fx = x0 + (xs.astype(np.float64) + 0.5) * 4.0
    fy = y0 + (ys.astype(np.float64) + 0.5) * 4.0
    return np.column_stack([fx, fy])


def _parcel_centroids_px(parcels: list[dict]):
    pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    return pts, wts


def _refine_sheet(sheet: str, poly_data: dict, prior_en: tuple[float, float], theta0: float, ref_grid):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask = ref_grid
    dt_rh = np.minimum(dt_roads, dt_hydro)
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_nom = (500.0 / 300.0) * C.M_PER_FT  # 0.508001 m/px
    prior_e, prior_n = prior_en
    is_interior = sheet in ("6", "7")

    c_pts, c_wts = _parcel_centroids_px(parcels)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    line_pts = _sheet_line_points(sheet, neatline, max_pts=8000)
    outer_pts = _sheet_outer_points(parcels, step_px=75.0)

    if is_interior:
        w_road, w_bdy, w_in = 0.85, 0.0, 0.15
    else:
        w_road, w_bdy, w_in = 0.45, 0.42, 0.13

    def score_pose(sc_m, th, e0, n0, sr, sb):
        le, ln = transform_pts(line_pts, cx, cy, sc_m, th, e0, n0)
        dr = _sample_dt(dt_rh, origin_e, origin_n, res, le, ln)
        road_sc = float(np.mean(np.exp(-((dr / sr) ** 2))))

        bdy_sc = 0.0
        if w_bdy > 0 and len(outer_pts) > 0:
            oe, on = transform_pts(outer_pts, cx, cy, sc_m, th, e0, n0)
            db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
            bdy_sc = float(np.mean(np.exp(-((db / sb) ** 2))))

        ce, cn = transform_pts(c_pts, cx, cy, sc_m, th, e0, n0)
        H, W = bdy_mask.shape
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_f = float(c_wts[inside].sum() / c_wts.sum())
        return w_road * road_sc + w_bdy * bdy_sc + w_in * in_f, road_sc, bdy_sc, in_f

    # Stage 1: coarse grid around prior (+/- 1100 m, step 100 m; theta +/- 4 deg, step 1.0 deg)
    best = (score_pose(scale_nom, theta0, prior_e, prior_n, 70.0, 55.0), scale_nom, theta0, prior_e, prior_n)
    for dth in np.arange(-4.0, 4.01, 1.0):
        th = theta0 + float(dth)
        for de in range(-1100, 1101, 110):
            for dn in range(-1100, 1101, 110):
                sc_tuple = score_pose(scale_nom, th, prior_e + de, prior_n + dn, 65.0, 50.0)
                if sc_tuple[0] > best[0][0]:
                    best = (sc_tuple, scale_nom, th, prior_e + float(de), prior_n + float(dn))

    # Stage 2: medium grid with scale_mul sweep
    _, s_m, t_m, e_m, n_m = best
    best2 = (score_pose(s_m, t_m, e_m, n_m, 30.0, 25.0), s_m, t_m, e_m, n_m)
    for smul in (0.97, 0.985, 1.00, 1.015, 1.03):
        sm = scale_nom * smul
        for dth in np.arange(-1.0, 1.01, 0.25):
            th = t_m + float(dth)
            for de in range(-150, 151, 30):
                for dn in range(-150, 151, 30):
                    sc_tuple = score_pose(sm, th, e_m + de, n_m + dn, 30.0, 25.0)
                    if sc_tuple[0] > best2[0][0]:
                        best2 = (sc_tuple, sm, th, e_m + float(de), n_m + float(dn))

    # Stage 3: fine polish
    _, s_f, t_f, e_f, n_f = best2
    best3 = (score_pose(s_f, t_f, e_f, n_f, 14.0, 12.0), s_f, t_f, e_f, n_f)
    for smul in np.linspace(-0.012, 0.012, 5):
        sm = s_f * (1.0 + float(smul))
        for dth in np.arange(-0.30, 0.31, 0.06):
            th = t_f + float(dth)
            for de in range(-32, 33, 4):
                for dn in range(-32, 33, 4):
                    sc_tuple = score_pose(sm, th, e_f + de, n_f + dn, 14.0, 12.0)
                    if sc_tuple[0] > best3[0][0]:
                        best3 = (sc_tuple, sm, th, e_f + float(de), n_f + float(dn))

    (bsc, rs, bs, itf), s_opt, t_opt, e_opt, n_opt = best3
    le, ln = transform_pts(line_pts, cx, cy, s_opt, t_opt, e_opt, n_opt)
    dr = _sample_dt(dt_rh, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 40.0]
    bdy_med = None
    if len(outer_pts) > 0:
        oe, on = transform_pts(outer_pts, cx, cy, s_opt, t_opt, e_opt, n_opt)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        db_in = db[db < 40.0]
        if len(db_in):
            bdy_med = round(float(np.median(db_in)), 2)

    m2u = make_m2u_3x3(cx, cy, s_opt, t_opt, e_opt, n_opt)
    rec = {
        "sheet": sheet,
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": round(s_opt, 6),
        "scale_mul": round(s_opt / scale_nom, 5),
        "eff_ft_per_px": round(s_opt / C.M_PER_FT, 5),
        "theta_ccw_deg": round(t_opt, 4),
        "e0": round(e_opt, 2),
        "n0": round(n_opt, 2),
        "map_to_utm_3x3": m2u.tolist(),
        "shift_from_prior_m": [round(e_opt - prior_e, 1), round(n_opt - prior_n, 1)],
        "score": round(bsc, 4),
        "road_score": round(rs, 4),
        "bdy_score": round(bs, 4),
        "in_town_frac": round(itf, 4),
        "rh_inlier_med_m": round(float(np.median(dr_in)), 2) if len(dr_in) else None,
        "bdy_inlier_med_m": bdy_med,
    }
    print(
        f"map_{sheet:>2s}: mul={rec['scale_mul']:.4f} ({rec['eff_ft_per_px']:.3f} ft/px) "
        f"th={t_opt:+.2f}° shift=({e_opt-prior_e:+.0f},{n_opt-prior_n:+.0f})m "
        f"sc={bsc:.3f} (rh={rs:.3f} bdy={bs:.3f} in={itf:.3f}) "
        f"med_rh={rec['rh_inlier_med_m']}m med_bdy={rec['bdy_inlier_med_m']}m",
        flush=True,
    )
    return rec


def render_qa_overlay(georef: dict):
    cousub = G.load_cousub_utm()
    roads = G.load_edges_utm("road")
    hydro = G.load_edges_utm("hydro")
    minx, miny, maxx, maxy = cousub.bounds
    pad = 450.0
    minx, miny, maxx, maxy = minx - pad, miny - pad, maxx + pad, maxy + pad
    width = 2400
    sc = width / (maxx - minx)
    height = int(round((maxy - miny) * sc))
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    def to_px(xy):
        arr = np.asarray(xy, dtype=np.float64)
        px = np.round((arr[:, 0] - minx) * sc).astype(np.int32)
        py = np.round((maxy - arr[:, 1]) * sc).astype(np.int32)
        return np.column_stack([px, py])

    palette = [
        (215, 180, 180), (180, 220, 180), (180, 200, 235), (240, 220, 170),
        (225, 185, 230), (170, 225, 225), (240, 200, 170), (195, 230, 200),
        (210, 195, 235), (175, 235, 245), (185, 205, 250), (245, 210, 195),
    ]
    for s in C.ALL_SHEETS:
        if s not in georef:
            continue
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        col = palette[(int(s) - 1) % len(palette)]
        for p in data["parcels"]:
            e, n = transform_pts(np.asarray(p["rings"][0], float), tr["cx_px"], tr["cy_px"],
                                 tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            pts = to_px(np.column_stack([e, n]))
            cv2.fillPoly(canvas, [pts], col)
            for hr in p["rings"][1:]:
                he, hn = transform_pts(np.asarray(hr, float), tr["cx_px"], tr["cy_px"],
                                       tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                cv2.fillPoly(canvas, [to_px(np.column_stack([he, hn]))], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, (60, 60, 60), 1)

    for _, ln in roads:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (220, 50, 20), 2)
    for _, ln in hydro:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (200, 150, 0), 2)
    cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)

    for s in C.ALL_SHEETS:
        if s not in georef:
            continue
        tr = georef[s]
        p = to_px([[tr["e0"], tr["n0"]]])[0]
        cv2.putText(canvas, f"M{s}", (int(p[0]) - 24, int(p[1]) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
        cv2.putText(canvas, f"M{s}", (int(p[0]) - 24, int(p[1]) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

    out_path = os.path.join(C.QA_DIR, "georef_full.png")
    os.makedirs(C.QA_DIR, exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({width}x{height})")


def main():
    idx_geo = json.load(open(os.path.join(C.WORK_DIR, "index_georef.json")))
    theta0 = float(idx_geo["theta_deg"])
    cousub = G.load_cousub_utm()
    priors = _oriented_grid_priors(cousub, tilt_deg=theta0)
    print(f"Building TIGER reference chamfer grid (3.0 m/px), theta0={theta0:.2f}°...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=3.0, pad_m=1500.0)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    georef = json.load(open(out_path)) if (args and os.path.exists(out_path)) else {}
    for s in sheets:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, poly_data, priors[s], theta0, ref_grid)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlay(georef)


if __name__ == "__main__":
    main()
