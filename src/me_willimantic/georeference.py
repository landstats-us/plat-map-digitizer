"""Stage 3: georeference all 27 Willimantic sheets (Maps 1-18 rural 1"=400', Maps 19-27 detail 1"=200')
rigidly at fixed true scale against TIGER town boundary + roads + hydro + rail.

Note on town orientation:
  All 27 sheets have Grid North tilted ~+10.5 deg CW from page-up (rotate CCW by ~+10.5 deg).
  INDEX_2.png is plotted sideways (90 deg CCW relative to M1..M27), so:
    col 0 (West, Monson)   = M1, M4, M7, M10, M13, M16 (South -> North)
    col 1 (Center)         = M2, M5, M8, M11, M14, M17 (South -> North)
    col 2 (East, Bowerbank)= M3, M6, M9, M12, M15, M18 (South -> North)
  Detail insets (1"=200'):
    M19-M20 inside M3 (south/east shore Sebec Lake)
    M21-M24 inside M6 (central/north shore Sebec Lake)
    M25-M26 inside M9 (west/NW shore Sebec Lake / Buck's Cove)
    M27     inside M7 (Elliottsville Rd / Titcomb Rd / Monson line)
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G
import tiger_control as T

cv2.setNumThreads(1)


def transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float,
                  theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m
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


def _oriented_grid_priors(cousub_utm: Polygon, tilt_deg: float = 10.7):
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

    # Row heights in rotated town frame: rows 0..4 ~0.19 each, row 5 (M16-M18) is narrow strip ~0.05 at north
    row_fy = {0: 0.10, 1: 0.29, 2: 0.48, 3: 0.67, 4: 0.855, 5: 0.97}
    col_fx = {0: 0.17, 1: 0.50, 2: 0.83}
    priors = {}
    for s, (row, col) in C.GRID_POS.items():
        priors[s] = to_en(col_fx[col], row_fy[row])

    # Detail sheets 19-27 approximate priors from INDEX_2.png
    priors["19"] = to_en(0.76, 0.06)   # M3 south shore / Guilford line / North Sebec Shore Rd
    priors["20"] = to_en(0.92, 0.08)   # M3 east shore / Bowerbank line / South Shore Rd
    priors["21"] = to_en(0.73, 0.19)   # M6 south-center shore
    priors["22"] = to_en(0.74, 0.30)   # M6 central / Tim's Cove Rd
    priors["23"] = to_en(0.77, 0.41)   # M6 north shore
    priors["24"] = to_en(0.91, 0.44)   # M6 Jordan Island / east cove
    priors["25"] = to_en(0.74, 0.53)   # M9 Packard Landing / Ship Pond Rd
    priors["26"] = to_en(0.84, 0.55)   # M9 Buck's Cove
    priors["27"] = to_en(0.24, 0.45)   # M7 Elliottsville Rd / Titcomb Rd / Monson line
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
    u = unary_union([g.buffer(45.0) for g in geoms]).buffer(-45.0)
    polys = list(u.geoms) if isinstance(u, MultiPolygon) else ([u] if isinstance(u, Polygon) else [])
    pts = []
    for poly in polys:
        ring = poly.exterior
        L = ring.length
        n = max(16, int(L / step_px))
        for d in np.linspace(0, L, n, endpoint=False):
            pt = ring.interpolate(d)
            pts.append((pt.x, pt.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 6500) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23021 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    fx = x0 + (xs.astype(np.float64) + 0.5) * 4.0
    fy = y0 + (ys.astype(np.float64) + 0.5) * 4.0
    return np.column_stack([fx, fy])


def _parcel_centroids_px(parcels: list[dict], line_pts: np.ndarray):
    if parcels:
        pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
        wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
        return pts, wts
    # Fallback for sheets with only lines (e.g. M16/M17/M18 strip or sparse sheets)
    return line_pts[:200], np.ones(min(200, len(line_pts)), dtype=np.float64)


def _score_pose(
    line_pts, outer_pts, c_pts, c_wts,
    cx, cy, scale_m, theta, e0, n0,
    origin_e, origin_n, res, dt_bdy, dt_match, bdy_mask,
    sigma_road, sigma_bdy, w_road, w_bdy, w_in,
):
    le, ln = transform_pts(line_pts, cx, cy, scale_m, theta, e0, n0)
    dr = _sample_dt(dt_match, origin_e, origin_n, res, le, ln)
    road_score = float(np.mean(np.exp(-((dr / sigma_road) ** 2))))

    bdy_score = 0.0
    if w_bdy > 0 and len(outer_pts) > 0:
        oe, on = transform_pts(outer_pts, cx, cy, scale_m, theta, e0, n0)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        bdy_score = float(np.mean(np.exp(-((db / sigma_bdy) ** 2))))

    ce, cn = transform_pts(c_pts, cx, cy, scale_m, theta, e0, n0)
    H, W = bdy_mask.shape
    cr = np.round((origin_n - cn) / res).astype(np.int32)
    cc = np.round((ce - origin_e) / res).astype(np.int32)
    ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
    inside = np.zeros(len(ce), dtype=bool)
    inside[ok] = bdy_mask[cr[ok], cc[ok]]
    in_town_frac = float(c_wts[inside].sum() / c_wts.sum())

    return w_road * road_score + w_bdy * bdy_score + w_in * in_town_frac, road_score, bdy_score, in_town_frac


# Sheets touching town exterior boundary
BOUNDARY_SHEETS = {"1", "2", "3", "4", "6", "7", "9", "10", "12", "13", "15", "16", "17", "18", "19", "20", "24", "27"}
# Visually verified rigid 6x3 grid locks for sparse rural sheets (computed in grid frame u,v at th=10.80°)
# and tight priors for Sebec Lake detail sheets 22-26 (verified against M6/M9 cutouts).
THETA0_OVERRIDES: dict[str, float] = {}
PRIOR_OVERRIDES: dict[str, tuple[float, float]] = {}


def _rigid_grid_override(sheet: str, u_m: float, v_m: float, th_deg: float, poly_data: dict, ref_grid):
    """Place image center (5400, 3300) at exact rotated grid coordinates (u_m, v_m), then compute e0,n0 at cx,cy."""
    th_g = np.radians(10.80)
    ct, st = np.cos(th_g), np.sin(th_g)
    ec = ct * u_m - st * v_m
    nc = st * u_m + ct * v_m
    # Check inverse: u = cos(-th)*e - sin(-th)*n = ct*e + st*n; v = -st*e + ct*n
    parcels = poly_data["parcels"]
    line_pts = _sheet_line_points(sheet, poly_data["neatline_px"], max_pts=6500)
    c_pts, c_wts = _parcel_centroids_px(parcels, line_pts)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    e0, n0 = transform_pts(np.array([[cx, cy]]), 5400.0, 3300.0, scale_m, th_deg, ec, nc)
    return {
        "sheet": sheet,
        "kind": C.SHEETS[sheet]["kind"],
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": scale_m,
        "px_per_ft": poly_data["px_per_ft"],
        "theta_ccw_deg": round(th_deg, 4),
        "theta0_deg": round(th_deg, 4),
        "e0": round(float(e0[0]), 2),
        "n0": round(float(n0[0]), 2),
        "shift_from_prior_m": [0.0, 0.0],
        "score": 1.0,
        "road_score": 0.0,
        "bdy_score": 0.0,
        "in_town_frac": 1.0,
        "rh_inlier_med_m": None,
        "bdy_inlier_med_m": None,
        "method": "rigid_grid_6x3",
    }


def _refine_sheet(sheet: str, poly_data: dict, cal_sheet: dict, prior_en: tuple[float, float], ref_grid,
                  override_search: tuple[int, int, float, float] | None = None):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, dt_rail, bdy_mask = ref_grid
    dt_match = np.minimum(np.minimum(dt_roads, dt_hydro), dt_rail)
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    na = cal_sheet.get("north_arrow")
    theta0 = THETA0_OVERRIDES.get(sheet, float(na["rotate_ccw_deg_to_north_up"]) if na else 10.7)
    prior_e, prior_n = PRIOR_OVERRIDES.get(sheet, prior_en)
    is_detail = (C.SHEETS[sheet]["kind"] == "detail")
    is_bdy = sheet in BOUNDARY_SHEETS

    line_pts = _sheet_line_points(sheet, neatline, max_pts=6500)
    if len(line_pts) == 0:
        return None
    c_pts, c_wts = _parcel_centroids_px(parcels, line_pts)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    outer_pts = _sheet_outer_points(parcels, step_px=85.0 if not is_detail else 160.0) if (is_bdy and parcels) else np.zeros((0, 2))

    # For sheets with mostly open water/shoreline (19-26), road+hydro lines are extremely diagnostic!
    if is_bdy and len(outer_pts) > 0:
        w_road, w_bdy, w_in = 0.55, 0.30, 0.15
    else:
        w_road, w_bdy, w_in = 0.85, 0.0, 0.15

    if override_search is not None:
        s1_r, s1_step, s1_dth, s1_dt = override_search
    elif is_detail:
        s1_r, s1_step, s1_dth, s1_dt = 900, 60, 2.5, 0.5
    else:
        s1_r, s1_step, s1_dth, s1_dt = 1350, 90, 2.5, 0.5

    def eval_pose(th, e0, n0, sr, sb):
        return _score_pose(
            line_pts, outer_pts, c_pts, c_wts, cx, cy, scale_m, th, e0, n0,
            origin_e, origin_n, res, dt_bdy, dt_match, bdy_mask,
            sr, sb, w_road, w_bdy, w_in,
        )

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, itf = eval_pose(best_th, best_e, best_n, sr=75.0, sb=60.0)
    for dth in np.arange(-s1_dth, s1_dth + 0.01, s1_dt):
        th = theta0 + float(dth)
        for de in range(-s1_r, s1_r + 1, s1_step):
            for dn in range(-s1_r, s1_r + 1, s1_step):
                sc, r1, b1, i1 = eval_pose(th, prior_e + de, prior_n + dn, sr=65.0, sb=50.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)

    t_m, e_m, n_m = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_m, e_m, n_m, sr=28.0, sb=24.0)
    for dth in np.arange(-1.0, 1.01, 0.2):
        th = t_m + float(dth)
        for de in range(-120, 121, 15):
            for dn in range(-120, 121, 15):
                sc, r1, b1, i1 = eval_pose(th, e_m + de, n_m + dn, sr=28.0, sb=24.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_m + float(de), n_m + float(dn)

    t_f, e_f, n_f = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_f, e_f, n_f, sr=12.0, sb=10.0)
    for dth in np.arange(-0.30, 0.31, 0.05):
        th = t_f + float(dth)
        for de in range(-24, 25, 3):
            for dn in range(-24, 25, 3):
                sc, r1, b1, i1 = eval_pose(th, e_f + de, n_f + dn, sr=12.0, sb=10.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_f + float(de), n_f + float(dn)

    le, ln = transform_pts(line_pts, cx, cy, scale_m, best_th, best_e, best_n)
    dr = _sample_dt(dt_match, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 40.0]
    bdy_med = None
    if len(outer_pts) > 0:
        oe, on = transform_pts(outer_pts, cx, cy, scale_m, best_th, best_e, best_n)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        db_in = db[db < 40.0]
        if len(db_in):
            bdy_med = round(float(np.median(db_in)), 2)

    rec = {
        "sheet": sheet,
        "kind": C.SHEETS[sheet]["kind"],
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": scale_m,
        "px_per_ft": poly_data["px_per_ft"],
        "theta_ccw_deg": round(best_th, 4),
        "theta0_deg": round(theta0, 4),
        "e0": round(best_e, 2),
        "n0": round(best_n, 2),
        "shift_from_prior_m": [round(best_e - prior_e, 1), round(best_n - prior_n, 1)],
        "score": round(best_sc, 4),
        "road_score": round(rs, 4),
        "bdy_score": round(bs, 4),
        "in_town_frac": round(itf, 4),
        "rh_inlier_med_m": round(float(np.median(dr_in)), 2) if len(dr_in) else None,
        "bdy_inlier_med_m": bdy_med,
    }
    print(
        f"map_{sheet:>2s}: dth={best_th - theta0:+.2f}° (th={best_th:.2f}°) "
        f"shift=({best_e - prior_e:+.0f},{best_n - prior_n:+.0f})m "
        f"sc={best_sc:.3f} (rh={rs:.3f} bdy={bs:.3f} in={itf:.3f}) "
        f"med_rh={rec['rh_inlier_med_m']}m med_bdy={rec['bdy_inlier_med_m']}m",
        flush=True,
    )
    return rec


def render_qa_overlays(georef: dict):
    cousub = G.load_cousub_utm()
    roads = G.load_edges_utm("road")
    hydro = G.load_edges_utm("hydro")
    rail = G.load_edges_utm("rail")
    water = G.load_water_polys_utm() if os.path.exists(C.WATER_POLYS_GEO) else []

    def draw(bounds, out_path, sheets_to_draw, width=2200, labels=True):
        minx, miny, maxx, maxy = bounds
        sc = width / (maxx - minx)
        height = int(round((maxy - miny) * sc))
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        def to_px(xy):
            arr = np.asarray(xy, dtype=np.float64)
            px = np.round((arr[:, 0] - minx) * sc).astype(np.int32)
            py = np.round((maxy - arr[:, 1]) * sc).astype(np.int32)
            return np.column_stack([px, py])

        for wg in water:
            for poly in (wg.geoms if hasattr(wg, "geoms") else [wg]):
                cv2.fillPoly(canvas, [to_px(poly.exterior.coords)], (250, 232, 200))

        palette = {str(i): tuple(int(c) for c in np.random.default_rng(100 + i).integers(130, 235, 3)) for i in range(1, 28)}
        for s in sheets_to_draw:
            if s not in georef:
                continue
            data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
            tr = georef[s]
            for p in data["parcels"]:
                e, n = transform_pts(np.asarray(p["rings"][0], float), tr["cx_px"], tr["cy_px"],
                                     tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                pts = to_px(np.column_stack([e, n]))
                cv2.fillPoly(canvas, [pts], palette[s])
                for hr in p["rings"][1:]:
                    he, hn = transform_pts(np.asarray(hr, float), tr["cx_px"], tr["cy_px"],
                                           tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                    cv2.fillPoly(canvas, [to_px(np.column_stack([he, hn]))], (255, 255, 255))
                cv2.polylines(canvas, [pts], True, (60, 60, 60), 1)

        for _, ln in roads:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (220, 50, 20), 2)
        for _, ln in rail:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (80, 80, 80), 2)
        for _, ln in hydro:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (200, 150, 0), 1)
        cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)

        if labels:
            for s in sheets_to_draw:
                if s not in georef:
                    continue
                tr = georef[s]
                p = to_px([[tr["e0"], tr["n0"]]])[0]
                cv2.putText(canvas, f"M{s}", (int(p[0]) - 20, int(p[1]) + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4)
                cv2.putText(canvas, f"M{s}", (int(p[0]) - 20, int(p[1]) + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, canvas)
        print(f"Saved {out_path} ({width}x{height})")

    minx, miny, maxx, maxy = cousub.bounds
    pad = 400.0
    draw((minx - pad, miny - pad, maxx + pad, maxy + pad),
         os.path.join(C.QA_DIR, "georef_full.png"), C.ALL_SHEETS, width=2200)
    # Sebec Lake shoreline zoom
    draw((471000, 5010000, 476800, 5020500),
         os.path.join(C.QA_DIR, "georef_sebec.png"), ["3", "6", "9", "19", "20", "21", "22", "23", "24", "25", "26"], width=1600)


# Exact (u, v, th) in the 10.80° rotated grid frame for sparse rural sheets with few internal roads
GRID_LOCKED = {
    "2": (1401985.0, 4835125.0, 10.80),
    "5": (1401985.0, 4837600.0, 10.80),
    "17": (1401985.0, 4847285.0, 10.85),
    "18": (1405540.0, 4847285.0, 10.85),
}


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    cousub = G.load_cousub_utm()
    priors = _oriented_grid_priors(cousub, tilt_deg=10.7)
    # Tighter visually checked priors for detail sheets 22-26 (tight angle search ±0.8°)
    PRIOR_OVERRIDES.update({
        "22": (473500.0, 5014100.0),
        "23": (473800.0, 5015700.0),
        "24": (474800.0, 5016400.0),
        "25": (472550.0, 5017150.0),
        "26": (473850.0, 5018800.0),
    })
    print("Building TIGER reference chamfer grid (3.0 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=3.0, pad_m=1500.0)
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    georef = json.load(open(out_path)) if (args and os.path.exists(out_path)) else {}
    for s in sheets:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        if s in GRID_LOCKED:
            u_m, v_m, th_deg = GRID_LOCKED[s]
            georef[s] = _rigid_grid_override(s, u_m, v_m, th_deg, poly_data, ref_grid)
            print(f"map_{s:>2s}: rigid grid lock u={u_m:.0f} v={v_m:.0f} th={th_deg:.2f}°", flush=True)
        else:
            ovs = (1100, 60, 0.8, 0.4) if s in ("22", "23", "24", "25", "26") else None
            rec = _refine_sheet(s, poly_data, cal["sheets"][s], priors[s], ref_grid, override_search=ovs)
            if rec is not None:
                georef[s] = rec
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlays(georef)


if __name__ == "__main__":
    main()
