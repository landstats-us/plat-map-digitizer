"""Stage 3: georeference all 23 Sangerville sheets (Maps 1-12 rural 1"=500', Maps 13-23 detail 1"=100')
rigidly at fixed true scale against TIGER town boundary + roads + hydro.

Maps 1-12: 4 rows x 3 cols rural grid covering the full town.
Maps 13-17: Center Pond shoreline blow-ups.
Map 18: Manhanock Pond east/north shore blow-up.
Map 19: NW corner (south of Sangerville village).
Maps 20-23: Sangerville village (McPheters Rd / Pleasant Ave / Maple St / Piscataquis River).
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


def _oriented_grid_priors(cousub_utm: Polygon, tilt_deg: float = 10.1):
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

    # 4 rows x 3 cols from index_preview.png
    priors = {}
    for s, (row, col) in C.GRID_POS.items():
        # Adjust slightly based on index.png irregular river/pond borders
        priors[s] = to_en((col + 0.5) / 3.0, (row + 0.5) / 4.0)
    # Refined grid centers estimated visually from index_preview.png (fx from W->E, fy from S->N)
    priors.update({
        "1": to_en(0.20, 0.13), "2": to_en(0.51, 0.12), "3": to_en(0.83, 0.12),
        "4": to_en(0.20, 0.34), "5": to_en(0.52, 0.34), "6": to_en(0.82, 0.34),
        "7": to_en(0.18, 0.60), "8": to_en(0.52, 0.57), "9": to_en(0.82, 0.57),
        "10": to_en(0.12, 0.85), "11": to_en(0.49, 0.84), "12": to_en(0.83, 0.82),
        # Center Pond shoreline insets (13-17) anchored on TIGER road/hydro positions
        "13": (475280.0, 4995800.0),  # SW shore (Silvers Mills Rd)
        "14": (476390.0, 4995820.0),  # S shore (Clukey Rd)
        "15": (476680.0, 4997360.0),  # NE shore (Hayman Rd / Bearce Rd)
        "16": (476120.0, 4996000.0),  # S-W bay (west of Clukey Rd)
        "17": (476150.0, 4997380.0),  # N/NW shore
        # Manhanock Pond west shore
        "18": (470619.0, 4999122.0),
        # South of Sangerville village (along North Dexter Rd / Rt 23)
        "19": (472050.0, 5000280.0),
        # Sangerville village along Piscataquis River / McPheters Rd / Pleasant Ave / Maple St
        "20": (471117.0, 5001066.0),
        "21": (471946.0, 5001068.0),
        "22": (471160.0, 5001420.0),
        "23": (471773.0, 5001537.0),
    })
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
        rng = np.random.default_rng(23021 + int(sheet))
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
    origin_e, origin_n, res, dt_bdy, dt_rh, bdy_mask,
    sigma_road, sigma_bdy, w_road, w_bdy, w_in,
):
    le, ln = transform_pts(line_pts, cx, cy, scale_m, theta, e0, n0)
    dr = _sample_dt(dt_rh, origin_e, origin_n, res, le, ln)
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


# Sheets whose drafted north arrow is absent or rotated oddly
OVERRIDE_THETA0: dict[str, float] = {
    "5": 10.1,
    "13": 10.1,
    "20": -0.4,
    "23": 10.1,
}

# Custom coarse search (radius_m, step_m, dtheta_deg, dtheta_step_deg)
OVERRIDE_SEARCH: dict[str, tuple[int, int, float, float]] = {
    "13": (550, 35, 1.5, 0.5),
    "14": (450, 30, 1.5, 0.5),
    "15": (650, 40, 1.5, 0.5),
    "16": (550, 35, 1.5, 0.5),
    "17": (450, 30, 1.5, 0.5),
    "18": (450, 30, 1.5, 0.5),
    "19": (650, 35, 1.5, 0.5),
    "20": (350, 25, 2.0, 0.5),
    "21": (450, 30, 1.5, 0.5),
    "22": (400, 25, 1.5, 0.5),
    "23": (400, 25, 1.5, 0.5),
}

# Interior rural sheets + detail sheets (no town outer boundary signal)
INTERIOR_SHEETS = {"5", "8", "13", "14", "15", "16", "17", "19", "20", "21"}


def _refine_sheet(sheet: str, poly_data: dict, cal_sheet: dict, prior_en: tuple[float, float], ref_grid,
                  override_theta0: float | None = None,
                  override_search: tuple[int, int, float, float] | None = None,
                  use_hydro_only: bool = False):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask = ref_grid
    dt_rh = np.minimum(dt_roads, dt_hydro)
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    if override_theta0 is not None:
        theta0 = override_theta0
    elif sheet in OVERRIDE_THETA0:
        theta0 = OVERRIDE_THETA0[sheet]
    elif cal_sheet.get("north_arrow"):
        theta0 = float(cal_sheet["north_arrow"]["rotate_ccw_deg_to_north_up"])
    else:
        theta0 = 10.1

    prior_e, prior_n = prior_en
    is_village = (C.SHEETS[sheet]["kind"] == "village")
    is_interior = sheet in INTERIOR_SHEETS

    c_pts, c_wts = _parcel_centroids_px(parcels)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    line_pts = _sheet_line_points(sheet, neatline, max_pts=7500)
    outer_pts = _sheet_outer_points(parcels, step_px=75.0 if not is_village else 200.0)

    if is_interior:
        w_road, w_bdy, w_in = 0.88, 0.0, 0.12
    else:
        w_road, w_bdy, w_in = 0.45, 0.40, 0.15

    dt_match = dt_hydro if use_hydro_only else dt_rh

    if override_search is not None:
        s1_r, s1_step, s1_dth, s1_dt = override_search
    elif sheet in OVERRIDE_SEARCH:
        s1_r, s1_step, s1_dth, s1_dt = OVERRIDE_SEARCH[sheet]
    elif is_village:
        s1_r, s1_step, s1_dth, s1_dt = 900, 45, 3.0, 0.5
    else:
        s1_r, s1_step, s1_dth, s1_dt = 1300, 80, 3.0, 0.5

    def eval_pose(th, e0, n0, sr, sb):
        return _score_pose(
            line_pts, outer_pts, c_pts, c_wts, cx, cy, scale_m, th, e0, n0,
            origin_e, origin_n, res, dt_bdy, dt_match, bdy_mask,
            sr, sb, w_road, w_bdy, w_in,
        )

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, itf = eval_pose(best_th, best_e, best_n, sr=60.0, sb=50.0)
    for dth in np.arange(-s1_dth, s1_dth + 0.01, s1_dt):
        th = theta0 + float(dth)
        for de in range(-s1_r, s1_r + 1, s1_step):
            for dn in range(-s1_r, s1_r + 1, s1_step):
                sc, r1, b1, i1 = eval_pose(th, prior_e + de, prior_n + dn, sr=55.0, sb=45.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)

    t_m, e_m, n_m = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_m, e_m, n_m, sr=26.0, sb=22.0)
    for dth in np.arange(-1.2, 1.21, 0.2):
        th = t_m + float(dth)
        for de in range(-120, 121, 15):
            for dn in range(-120, 121, 15):
                sc, r1, b1, i1 = eval_pose(th, e_m + de, n_m + dn, sr=26.0, sb=22.0)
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

    def draw(bounds, out_path, sheets_to_draw, width=2400, labels=True):
        minx, miny, maxx, maxy = bounds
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
            (195, 185, 225), (225, 190, 175), (175, 225, 210), (220, 220, 165),
            (100, 235, 255), (100, 180, 255), (255, 180, 120), (255, 140, 180),
            (180, 255, 140), (140, 220, 255), (220, 140, 255), (255, 220, 100),
            (140, 255, 200), (255, 165, 140), (165, 200, 255),
        ]
        for s in sheets_to_draw:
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

        if labels:
            for s in sheets_to_draw:
                if s not in georef:
                    continue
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
    # Village + NW detail zoom
    vx0, vx1 = minx - 100, minx + 3600
    vy0, vy1 = maxy - 3400, maxy + 200
    draw((vx0, vy0, vx1, vy1), os.path.join(C.QA_DIR, "georef_village.png"),
         ["7", "10", "18", "19", "20", "21", "22", "23"], width=1800)
    # Center Pond detail zoom
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    draw((cx - 2200, cy - 2200, cx + 2200, cy + 1600), os.path.join(C.QA_DIR, "georef_center_pond.png"),
         ["5", "8", "13", "14", "15", "16", "17"], width=1800)


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    cousub = G.load_cousub_utm()
    priors = _oriented_grid_priors(cousub, tilt_deg=10.1)
    print("Building TIGER reference chamfer grid (3.0 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=3.0, pad_m=1500.0)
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
