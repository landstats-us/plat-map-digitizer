"""Stage 3: georeference all 20 Weston sheets (Maps 1-16 rural 1"=400', Maps 13A/17/18/19 detail 1"=200')
rigidly at fixed true scale against TIGER town boundary + roads + hydro (and parent sheets for rotated shore sheets).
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


def _oriented_grid_priors(cousub_utm: Polygon, tilt_deg: float = 12.8):
    minx, miny, maxx, maxy = cousub_utm.bounds
    W = maxx - minx
    H = maxy - miny

    # Weston TIGER bbox is roughly 12.2 km E-W x 12.9 km N-S.
    # Rural sheets are a ~6-row (south->north) x ~4-col (west->east) staggered grid.
    # Note: row 0 (south, Danforth): M1, M2
    #       row 1: M3, M4
    #       row 2: M5, M6, M7, M8
    #       row 3: M9, M10, M11
    #       row 4: M12, M13, M14
    #       row 5 (north, Haynesville/Orient): M15, M16
    def fx_fy(fx, fy):
        return (float(minx + fx * W), float(miny + fy * H))

    priors = {
        "1":  fx_fy(0.32, 0.14),
        "2":  fx_fy(0.62, 0.12),
        "3":  fx_fy(0.28, 0.30),
        "4":  fx_fy(0.57, 0.28),
        "5":  fx_fy(0.10, 0.45),
        "6":  fx_fy(0.33, 0.46),
        "7":  fx_fy(0.58, 0.45),
        "8":  fx_fy(0.84, 0.45),
        "9":  fx_fy(0.25, 0.62),
        "10": fx_fy(0.52, 0.61),
        "11": fx_fy(0.79, 0.62),
        "12": fx_fy(0.22, 0.77),
        "13": fx_fy(0.49, 0.78),
        "14": fx_fy(0.79, 0.79),
        "15": fx_fy(0.19, 0.92),
        "16": fx_fy(0.45, 0.90),
        # Detail sheets (refined against TIGER + parent sheets after rural pass)
        "13A": fx_fy(0.42, 0.85),  # Faulkner Lake (junction of M13/M15/M16)
        "17":  fx_fy(0.59, 0.37),  # Davenport Cove (Grand Lake, M4/M7)
        "18":  fx_fy(0.48, 0.60),  # Brackett Lake west shore (M10)
        "19":  fx_fy(0.61, 0.79),  # Longfellow/Deering Lake west shore (M13)
    }
    return priors


def _sheet_outer_points(parcels: list[dict], step_px: float = 75.0) -> np.ndarray:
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


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 8000) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23003 + hash(sheet) % 1000)
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    fx = x0 + (xs.astype(np.float64) + 0.5) * 4.0
    fy = y0 + (ys.astype(np.float64) + 0.5) * 4.0
    return np.column_stack([fx, fy])


def _parcel_centroids_px(parcels: list[dict]):
    if not parcels:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    return pts, wts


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

    in_town_frac = 1.0
    if len(c_pts) > 0:
        ce, cn = transform_pts(c_pts, cx, cy, scale_m, theta, e0, n0)
        H, W = bdy_mask.shape
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_town_frac = float(c_wts[inside].sum() / c_wts.sum())

    return w_road * road_score + w_bdy * bdy_score + w_in * in_town_frac, road_score, bdy_score, in_town_frac


def _refine_sheet(sheet: str, poly_data: dict, cal_sheet: dict, prior_en: tuple[float, float], ref_grid,
                  override_theta0: float | None = None, search_r: int = 1600, search_step: int = 100,
                  dth_max: float = 3.5, use_bdy: bool = True, dt_mode: str = "rh"):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask = ref_grid
    if dt_mode == "roads":
        dt_match = dt_roads
    elif dt_mode == "hydro":
        dt_match = dt_hydro
    else:
        dt_match = np.minimum(dt_roads, dt_hydro)

    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    na = cal_sheet.get("north_arrow")
    if override_theta0 is not None:
        theta0 = override_theta0
    elif na and 5.0 < abs(na["cw_tilt_deg"]) < 55.0:
        theta0 = float(na["rotate_ccw_deg_to_north_up"])
    else:
        theta0 = 12.8
    prior_e, prior_n = prior_en
    is_detail = (C.SHEETS[sheet]["kind"] == "detail")

    c_pts, c_wts = _parcel_centroids_px(parcels)
    if len(c_pts):
        cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
        cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    else:
        cx, cy = 0.5 * (neatline[0] + neatline[2]), 0.5 * (neatline[1] + neatline[3])
    line_pts = _sheet_line_points(sheet, neatline, max_pts=7500)
    outer_pts = _sheet_outer_points(parcels, step_px=80.0 if not is_detail else 160.0) if use_bdy else np.zeros((0, 2))

    if use_bdy and not is_detail:
        w_road, w_bdy, w_in = 0.45, 0.35, 0.20
    else:
        w_road, w_bdy, w_in = 0.85, 0.0, 0.15

    def eval_pose(th, e0, n0, sr, sb):
        return _score_pose(
            line_pts, outer_pts, c_pts, c_wts, cx, cy, scale_m, th, e0, n0,
            origin_e, origin_n, res, dt_bdy, dt_match, bdy_mask,
            sr, sb, w_road, w_bdy, w_in,
        )

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, itf = eval_pose(best_th, best_e, best_n, sr=70.0, sb=60.0)
    for dth in np.arange(-dth_max, dth_max + 0.01, 0.7):
        th = theta0 + float(dth)
        for de in range(-search_r, search_r + 1, search_step):
            for dn in range(-search_r, search_r + 1, search_step):
                sc, r1, b1, i1 = eval_pose(th, prior_e + de, prior_n + dn, sr=65.0, sb=55.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)

    t_m, e_m, n_m = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_m, e_m, n_m, sr=30.0, sb=24.0)
    for dth in np.arange(-1.2, 1.21, 0.2):
        th = t_m + float(dth)
        for de in range(-150, 151, 20):
            for dn in range(-150, 151, 20):
                sc, r1, b1, i1 = eval_pose(th, e_m + de, n_m + dn, sr=30.0, sb=24.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_m + float(de), n_m + float(dn)

    t_f, e_f, n_f = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_f, e_f, n_f, sr=14.0, sb=12.0)
    for dth in np.arange(-0.35, 0.36, 0.05):
        th = t_f + float(dth)
        for de in range(-30, 31, 3):
            for dn in range(-30, 31, 3):
                sc, r1, b1, i1 = eval_pose(th, e_f + de, n_f + dn, sr=14.0, sb=12.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_f + float(de), n_f + float(dn)

    le, ln = transform_pts(line_pts, cx, cy, scale_m, best_th, best_e, best_n)
    dr = _sample_dt(dt_match, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 50.0]
    bdy_med = None
    if len(outer_pts) > 0:
        oe, on = transform_pts(outer_pts, cx, cy, scale_m, best_th, best_e, best_n)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        db_in = db[db < 50.0]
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
        f"map_{sheet:>3s}: dth={best_th - theta0:+.2f}° (th={best_th:.2f}°) "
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
        (215, 165, 165), (165, 215, 165), (165, 185, 230), (230, 210, 150),
        (215, 170, 220), (155, 215, 215), (235, 185, 155), (185, 225, 190),
        (195, 185, 225), (230, 230, 160), (180, 210, 235), (225, 195, 195),
        (195, 235, 205), (235, 205, 215), (180, 215, 240), (225, 220, 180),
        (80, 235, 255), (80, 180, 255), (100, 250, 175), (250, 165, 255),
    ]
    sheet_idx = {s: i for i, s in enumerate(C.ALL_SHEETS)}
    for s in C.ALL_SHEETS:
        if s not in georef:
            continue
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        col = palette[sheet_idx[s] % len(palette)]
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
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(canvas, f"M{s}", (int(p[0]) - 24, int(p[1]) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    out_path = os.path.join(C.QA_DIR, "georef_full.png")
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({width}x{height})")


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    cousub = G.load_cousub_utm()
    priors = _oriented_grid_priors(cousub)
    print("Building TIGER reference chamfer grid (3.0 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=3.0, pad_m=1500.0)
    georef = {}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    if args and os.path.exists(out_path):
        georef = json.load(open(out_path))

    # Sheets touching the town boundary
    bdy_sheets = {"1", "2", "3", "5", "9", "12", "13", "14", "15", "16"}
    for s in sheets:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        ov_th = None
        sr = 1800
        step = 120
        dth = 3.5
        dt_mode = "rh"
        if s in ("2", "3", "6", "10", "12", "14", "15"):
            ov_th = 12.8
        elif s == "13A":
            ov_th = 0.0
            dth = 16.0
            sr = 1200
            step = 100
        elif s == "17":
            ov_th = 43.23
            sr = 1800
            step = 120
            dth = 5.0
            dt_mode = "hydro"
        elif s == "18":
            sr = 1500
            step = 100
            dt_mode = "hydro"
        elif s == "19":
            sr = 1600
            step = 100
            dt_mode = "rh"
        elif s in ("4", "7", "8", "11"):
            sr = 1800
            step = 120
            dt_mode = "rh"
        georef[s] = _refine_sheet(
            s, poly_data, cal["sheets"][s], priors[s], ref_grid,
            override_theta0=ov_th, search_r=sr, search_step=step, dth_max=dth,
            use_bdy=(s in bdy_sheets), dt_mode=dt_mode,
        )
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlays(georef)


if __name__ == "__main__":
    main()
