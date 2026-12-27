"""Stage 3: georeference all 10 Kenduskeag sheets (Maps 1-9 rural 1"=400', Map 10 village 1"=100')
rigidly at fixed true scale against TIGER town boundary + roads + Kenduskeag Stream.

Uses oriented 3x3 cell priors inside Kenduskeag's TIGER cousub boundary (for 1-9)
and town center (for 10), initialized from each sheet's measured north-arrow angle.

Outputs:
  * data/kenduskeag/work/georef.json
  * qa/kenduskeag/georef_full.png
  * qa/kenduskeag/georef_map10.png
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
    """Rotate image coords (x right, y down) CCW by theta_deg around (cx_px, cy_px),
    scale to meters, and translate to UTM (e0, n0)."""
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


def _oriented_grid_priors(cousub_utm: Polygon, tilt_deg: float = 10.33):
    """Compute initial prior (e, n) centroids for the 3x3 rural grid + Map 10 center."""
    th = np.radians(tilt_deg)  # rotate town CW by tilt_deg so borders are axis-aligned
    ct, st = np.cos(-th), np.sin(-th)
    c0 = cousub_utm.centroid
    coords = np.asarray(cousub_utm.exterior.coords, dtype=np.float64)
    dx, dy = coords[:, 0] - c0.x, coords[:, 1] - c0.y
    ux = ct * dx - st * dy
    uy = st * dx + ct * dy
    xmin, xmax = float(ux.min()), float(ux.max())
    ymin, ymax = float(uy.min()), float(uy.max())
    # Rotate back CCW by tilt_deg
    ct2, st2 = np.cos(th), np.sin(th)
    priors = {}
    for s, (row, col) in C.GRID_POS.items():
        # Fraction within town bounding box (row 0=South, 2=North; col 0=West, 2=East)
        fx = (col + 0.5) / 3.0
        fy = (row + 0.5) / 3.0
        px = xmin + fx * (xmax - xmin)
        py = ymin + fy * (ymax - ymin)
        e = ct2 * px - st2 * py + c0.x
        n = st2 * px + ct2 * py + c0.y
        priors[s] = (float(e), float(n))
    # Map 10 sits right at Kenduskeag village (just slightly N-W of geometric center of Map 5)
    priors["10"] = (priors["5"][0] - 100.0, priors["5"][1] + 400.0)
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


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 8000) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23019 + int(sheet))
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


def _score_pose(
    line_pts, outer_pts, c_pts, c_wts,
    cx, cy, scale_m, theta, e0, n0,
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask,
    sigma_road, sigma_bdy, w_road, w_bdy, w_in,
    dt_road_or_hydro,
):
    le, ln = transform_pts(line_pts, cx, cy, scale_m, theta, e0, n0)
    dr = _sample_dt(dt_road_or_hydro, origin_e, origin_n, res, le, ln)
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


def _refine_sheet(sheet: str, poly_data: dict, cal_sheet: dict, prior_en: tuple[float, float], ref_grid):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask = ref_grid
    dt_rh = np.minimum(dt_roads, dt_hydro)
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    theta0 = float(cal_sheet["north_arrow"]["rotate_ccw_deg_to_north_up"])
    # Map 5's drawn north arrow is pasted ~34 deg CW of true north; Stetson Rd & Southard Ave
    # run horizontal just like Maps 4, 7, 8, and 10 (~10.5 deg).
    if sheet == "5":
        theta0 = 10.5
    prior_e, prior_n = prior_en
    is_village = (C.SHEETS[sheet]["kind"] == "village")
    is_interior = (sheet in ("5", "10"))

    c_pts, c_wts = _parcel_centroids_px(parcels)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    line_pts = _sheet_line_points(sheet, neatline, max_pts=7500)
    outer_pts = _sheet_outer_points(parcels, step_px=75.0 if not is_village else 200.0)

    if is_interior:
        w_road, w_bdy, w_in = 0.88, 0.0, 0.12
    else:
        w_road, w_bdy, w_in = 0.45, 0.40, 0.15

    # Check if wide search needed (map 5 and 10 have no boundary constraint; outer sheets can shift ~500m from 3x3 cell centers)
    if is_village:
        s1_r, s1_step, s1_dth, s1_dt = 1000, 60, 3.0, 0.5
    elif sheet == "5":
        s1_r, s1_step, s1_dth, s1_dt = 900, 60, 4.0, 0.5
    else:
        s1_r, s1_step, s1_dth, s1_dt = 840, 70, 3.0, 0.5

    def eval_pose(th, e0, n0, sr, sb):
        return _score_pose(
            line_pts, outer_pts, c_pts, c_wts, cx, cy, scale_m, th, e0, n0,
            origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask,
            sr, sb, w_road, w_bdy, w_in, dt_rh,
        )

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, itf = eval_pose(best_th, best_e, best_n, sr=55.0, sb=45.0)
    # Stage 1: coarse
    for dth in np.arange(-s1_dth, s1_dth + 0.01, s1_dt):
        th = theta0 + float(dth)
        for de in range(-s1_r, s1_r + 1, s1_step):
            for dn in range(-s1_r, s1_r + 1, s1_step):
                sc, r1, b1, i1 = eval_pose(th, prior_e + de, prior_n + dn, sr=50.0, sb=40.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)

    # Stage 2: medium
    t_m, e_m, n_m = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_m, e_m, n_m, sr=24.0, sb=20.0)
    for dth in np.arange(-1.0, 1.01, 0.2):
        th = t_m + float(dth)
        for de in range(-120, 121, 15):
            for dn in range(-120, 121, 15):
                sc, r1, b1, i1 = eval_pose(th, e_m + de, n_m + dn, sr=24.0, sb=20.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_m + float(de), n_m + float(dn)

    # Stage 3: fine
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

    # Residual diagnostics
    le, ln = transform_pts(line_pts, cx, cy, scale_m, best_th, best_e, best_n)
    dr = _sample_dt(dt_rh, origin_e, origin_n, res, le, ln)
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

        palette = {
            "1": (215, 165, 165), "2": (165, 215, 165), "3": (165, 185, 230),
            "4": (230, 210, 150), "5": (215, 170, 220), "6": (155, 215, 215),
            "7": (235, 185, 155), "8": (185, 225, 190), "9": (195, 185, 225),
            "10": (120, 235, 255),
        }
        for s in sheets_to_draw:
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

        # Roads (blue), hydro (cyan-blue), town boundary (red)
        for _, ln in roads:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (220, 50, 20), 2)
        for _, ln in hydro:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (200, 150, 0), 2)
        cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)

        if labels:
            for s in sheets_to_draw:
                tr = georef[s]
                p = to_px([[tr["e0"], tr["n0"]]])[0]
                cv2.putText(canvas, f"M{s}", (int(p[0]) - 24, int(p[1]) + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
                cv2.putText(canvas, f"M{s}", (int(p[0]) - 24, int(p[1]) + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, canvas)
        print(f"Saved {out_path} ({width}x{height})")

    minx, miny, maxx, maxy = cousub.bounds
    pad = 400.0
    draw((minx - pad, miny - pad, maxx + pad, maxy + pad),
         os.path.join(C.QA_DIR, "georef_full.png"), C.ALL_SHEETS, width=2400)
    # Zoomed village overlay for Map 10 vs Map 5
    tr10 = georef["10"]
    draw((tr10["e0"] - 950, tr10["n0"] - 750, tr10["e0"] + 950, tr10["n0"] + 750),
         os.path.join(C.QA_DIR, "georef_map10.png"), ["5", "10"], width=1800)


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    cousub = G.load_cousub_utm()
    priors = _oriented_grid_priors(cousub, tilt_deg=float(cal["index"]["north_arrow"]["cw_tilt_deg"]))
    print("Building TIGER reference chamfer grid (2.5 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=2.5, pad_m=1500.0)
    georef = {}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    if args and os.path.exists(out_path):
        georef = json.load(open(out_path))
    for s in sheets:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, poly_data, cal["sheets"][s], priors[s], ref_grid)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlays(georef)


if __name__ == "__main__":
    main()
