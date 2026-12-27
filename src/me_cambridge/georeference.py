"""Stage 3: georeference all 10 Cambridge sheets (Maps 1,3-10 rural 1"=660', Map 2 village 1"=330')
rigidly (with optional scale sweep check!) against TIGER town boundary + roads + hydro.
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


def _sheet_outer_points(parcels: list[dict], step_px: float = 65.0) -> np.ndarray:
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


def _refine_sheet(sheet: str, poly_data: dict, cal_sheet: dict, prior_en: tuple[float, float], ref_grid):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_hydro, bdy_mask = ref_grid
    dt_rh = np.minimum(dt_roads, dt_hydro)
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    nom_scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    na = cal_sheet.get("north_arrow")
    theta0 = float(na["rotate_ccw_deg_to_north_up"]) if na else 0.0
    prior_e, prior_n = prior_en
    is_village = (C.SHEETS[sheet]["kind"] == "village")
    is_interior = sheet in ("2", "7")

    c_pts, c_wts = _parcel_centroids_px(parcels)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    line_pts = _sheet_line_points(sheet, neatline, max_pts=7500)
    outer_pts = _sheet_outer_points(parcels, step_px=65.0 if not is_village else 120.0)

    if is_interior:
        w_road, w_bdy, w_in = 0.88, 0.0, 0.12
    else:
        w_road, w_bdy, w_in = 0.48, 0.37, 0.15

    # Stage A: coarse search over position, rotation, and scale multiplier (in case scan wasn't exact 1:1!)
    best_sc = -1.0
    best_th, best_e, best_n, best_sm = theta0, prior_e, prior_n, nom_scale_m
    rs = bs = itf = 0.0
    s1_r = 650 if is_village else 1100
    s1_step = 50 if is_village else 100
    for s_mul in (0.94, 0.97, 1.00, 1.03, 1.06):
        sm = nom_scale_m * s_mul
        for dth in np.arange(-3.0, 3.01, 1.0):
            th = theta0 + float(dth)
            for de in range(-s1_r, s1_r + 1, s1_step):
                for dn in range(-s1_r, s1_r + 1, s1_step):
                    sc, r1, b1, i1 = _score_pose(
                        line_pts, outer_pts, c_pts, c_wts, cx, cy, sm, th, prior_e + de, prior_n + dn,
                        origin_e, origin_n, res, dt_bdy, dt_rh, bdy_mask,
                        70.0, 60.0, w_road, w_bdy, w_in,
                    )
                    if sc > best_sc:
                        best_sc, rs, bs, itf = sc, r1, b1, i1
                        best_th, best_e, best_n, best_sm = th, prior_e + float(de), prior_n + float(dn), sm

    # Stage B: medium refinement
    t_m, e_m, n_m, sm_m = best_th, best_e, best_n, best_sm
    best_sc, rs, bs, itf = _score_pose(
        line_pts, outer_pts, c_pts, c_wts, cx, cy, sm_m, t_m, e_m, n_m,
        origin_e, origin_n, res, dt_bdy, dt_rh, bdy_mask,
        30.0, 26.0, w_road, w_bdy, w_in,
    )
    for s_mul in (0.98, 0.99, 1.00, 1.01, 1.02):
        sm = sm_m * s_mul
        for dth in np.arange(-1.0, 1.01, 0.25):
            th = t_m + float(dth)
            for de in range(-120, 121, 20):
                for dn in range(-120, 121, 20):
                    sc, r1, b1, i1 = _score_pose(
                        line_pts, outer_pts, c_pts, c_wts, cx, cy, sm, th, e_m + de, n_m + dn,
                        origin_e, origin_n, res, dt_bdy, dt_rh, bdy_mask,
                        30.0, 26.0, w_road, w_bdy, w_in,
                    )
                    if sc > best_sc:
                        best_sc, rs, bs, itf = sc, r1, b1, i1
                        best_th, best_e, best_n, best_sm = th, e_m + float(de), n_m + float(dn), sm

    # Stage C: fine refinement
    t_f, e_f, n_f, sm_f = best_th, best_e, best_n, best_sm
    best_sc, rs, bs, itf = _score_pose(
        line_pts, outer_pts, c_pts, c_wts, cx, cy, sm_f, t_f, e_f, n_f,
        origin_e, origin_n, res, dt_bdy, dt_rh, bdy_mask,
        14.0, 12.0, w_road, w_bdy, w_in,
    )
    for s_mul in (0.994, 0.997, 1.000, 1.003, 1.006):
        sm = sm_f * s_mul
        for dth in np.arange(-0.30, 0.31, 0.10):
            th = t_f + float(dth)
            for de in range(-24, 25, 4):
                for dn in range(-24, 25, 4):
                    sc, r1, b1, i1 = _score_pose(
                        line_pts, outer_pts, c_pts, c_wts, cx, cy, sm, th, e_f + de, n_f + dn,
                        origin_e, origin_n, res, dt_bdy, dt_rh, bdy_mask,
                        14.0, 12.0, w_road, w_bdy, w_in,
                    )
                    if sc > best_sc:
                        best_sc, rs, bs, itf = sc, r1, b1, i1
                        best_th, best_e, best_n, best_sm = th, e_f + float(de), n_f + float(dn), sm

    le, ln = transform_pts(line_pts, cx, cy, best_sm, best_th, best_e, best_n)
    dr = _sample_dt(dt_rh, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 40.0]
    bdy_med = None
    if len(outer_pts) > 0:
        oe, on = transform_pts(outer_pts, cx, cy, best_sm, best_th, best_e, best_n)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        db_in = db[db < 40.0]
        if len(db_in):
            bdy_med = round(float(np.median(db_in)), 2)

    rec = {
        "sheet": sheet,
        "kind": C.SHEETS[sheet]["kind"],
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": best_sm,
        "scale_ratio_vs_nominal": round(best_sm / nom_scale_m, 4),
        "px_per_ft": round(C.M_PER_FT / best_sm, 4),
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
        f"map_{sheet:>2s}: sm/nom={rec['scale_ratio_vs_nominal']:.4f} "
        f"dth={best_th - theta0:+.2f}° (th={best_th:.2f}°) "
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

        palette = {
            "1": (215, 165, 165), "2": (100, 235, 255), "3": (165, 185, 230),
            "4": (230, 210, 150), "5": (215, 170, 220), "6": (155, 215, 215),
            "7": (235, 185, 155), "8": (185, 225, 190), "9": (195, 185, 225),
            "10": (140, 255, 200),
        }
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
         os.path.join(C.QA_DIR, "georef_full.png"), sorted(C.ALL_SHEETS, key=int), width=2400)
    if "2" in georef:
        draw((461400, 4984400, 463900, 4986800),
             os.path.join(C.QA_DIR, "georef_village.png"), ["3", "4", "5", "2"], width=1800)


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    print("Building TIGER reference chamfer grid (3.0 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=3.0, pad_m=1500.0)
    georef = {}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or sorted(C.ALL_SHEETS, key=int)
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    if args and os.path.exists(out_path):
        georef = json.load(open(out_path))
    for s in sheets:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, poly_data, cal["sheets"][s], C.SHEET_PRIORS_UTM[s], ref_grid)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlays(georef)


if __name__ == "__main__":
    main()
