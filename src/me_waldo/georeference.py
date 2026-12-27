"""Stage 3: georeference each Waldo sheet (1-6) independently at fixed true scale
against TIGER town boundary + roads + B&M Railroad using chamfer / Gaussian inlier
matching, seeded by index_priors.json and exact north-arrow angles.

Output:
  * data/waldo/work/georef.json
  * qa/waldo/georef_full.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
import tiger_control as T


def _transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float, theta_deg: float, e0: float, n0: float):
    """Rotate image coords (x right, y down) CCW by theta_deg around (cx_px, cy_px),
    scale to meters, and translate to UTM (e0, n0)."""
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m  # y-up
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float, e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def _sheet_outer_points(parcels: list[dict], step_m_px: float = 25.0) -> np.ndarray:
    """Sample evenly spaced points along the outer boundary of the sheet's parcel union."""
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
    # Buffer slightly to fuse narrow double-line roads into one town-sheet silhouette
    u = unary_union([g.buffer(30.0) for g in geoms]).buffer(-30.0)
    polys = list(u.geoms) if isinstance(u, MultiPolygon) else ([u] if isinstance(u, Polygon) else [])
    pts = []
    for poly in polys:
        ring = poly.exterior
        L = ring.length
        n = max(16, int(L / step_m_px))
        for d in np.linspace(0, L, n, endpoint=False):
            pt = ring.interpolate(d)
            pts.append((pt.x, pt.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_wall_points(sheet: str, neatline: list[int], max_pts: int = 9000) -> np.ndarray:
    """Sample points from walls4x.png converted back to full-image pixel coordinates."""
    wpath = os.path.join(C.WORK_DIR, f"map_{sheet}.walls4x.png")
    img = cv2.imread(wpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 127)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(12345 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, x1, y1 = neatline
    fx = x0 + (xs.astype(np.float64) + 0.5) * 4.0
    fy = y0 + (ys.astype(np.float64) + 0.5) * 4.0
    return np.column_stack([fx, fy])


def _parcel_centroids_px(parcels: list[dict]):
    pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    return pts, wts


def _score_pose(
    wall_pts: np.ndarray,
    outer_pts: np.ndarray,
    c_pts: np.ndarray,
    c_wts: np.ndarray,
    cx: float,
    cy: float,
    scale_m: float,
    theta: float,
    e0: float,
    n0: float,
    origin_e: float,
    origin_n: float,
    res: float,
    dt_bdy: np.ndarray,
    dt_roads: np.ndarray,
    bdy_mask: np.ndarray,
    sheet_poly_utm: Polygon,
    sigma_road: float = 20.0,
    sigma_bdy: float = 16.0,
):
    # Transform all wall pixels (roads + rails + lot lines)
    we, wn = _transform_pts(wall_pts, cx, cy, scale_m, theta, e0, n0)
    dr = _sample_dt(dt_roads, origin_e, origin_n, res, we, wn)
    road_score = float(np.mean(np.exp(-((dr / sigma_road) ** 2))))

    # Outer sheet silhouette against TIGER town boundary
    oe, on = _transform_pts(outer_pts, cx, cy, scale_m, theta, e0, n0)
    db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
    bdy_score = float(np.mean(np.exp(-((db / sigma_bdy) ** 2))))

    # Fraction of parcel area strictly inside Waldo's TIGER town boundary
    ce, cn = _transform_pts(c_pts, cx, cy, scale_m, theta, e0, n0)
    H, W = bdy_mask.shape
    cr = np.round((origin_n - cn) / res).astype(np.int32)
    cc = np.round((ce - origin_e) / res).astype(np.int32)
    ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
    inside = np.zeros(len(ce), dtype=bool)
    inside[ok] = bdy_mask[cr[ok], cc[ok]]
    in_town_frac = float(c_wts[inside].sum() / c_wts.sum())

    # Combined score: roads + town boundary dominate; keep sheet inside town!
    return 0.55 * road_score + 0.35 * bdy_score + 0.10 * in_town_frac, road_score, bdy_score, in_town_frac


def _refine_sheet(
    sheet: str,
    poly_data: dict,
    prior: dict,
    ref_grid,
):
    origin_e, origin_n, res, dt_bdy, dt_roads, _dt_comb, bdy_mask = ref_grid
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    theta0 = float(prior["north_arrow"]["rotate_ccw_deg_to_north_up"])
    sheet_poly_utm = Polygon(prior["polygon_epsg26919"])
    prior_e, prior_n = sheet_poly_utm.centroid.x, sheet_poly_utm.centroid.y

    c_pts, c_wts = _parcel_centroids_px(parcels)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    wall_pts = _sheet_wall_points(sheet, neatline, max_pts=7500)
    outer_pts = _sheet_outer_points(parcels, step_m_px=35.0)

    def eval_pose(th, e0, n0, sr=20.0, sb=16.0):
        return _score_pose(
            wall_pts, outer_pts, c_pts, c_wts, cx, cy, scale_m, th, e0, n0,
            origin_e, origin_n, res, dt_bdy, dt_roads, bdy_mask, sheet_poly_utm, sr, sb
        )

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, itf = eval_pose(best_th, best_e, best_n, sr=40.0, sb=35.0)
    init_info = {"theta": theta0, "e0": prior_e, "n0": prior_n, "score": round(best_sc, 4)}

    # Stage 1: coarse grid search (wide enough for index centroid mismatch)
    for dth in np.arange(-2.5, 2.51, 0.5):
        th = theta0 + float(dth)
        for de in np.arange(-360, 361, 45):
            for dn in np.arange(-360, 361, 45):
                sc, r1, b1, i1 = eval_pose(th, prior_e + de, prior_n + dn, sr=42.0, sb=35.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)

    # Stage 2: medium search
    t_mid, e_mid, n_mid = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_mid, e_mid, n_mid, sr=20.0, sb=16.0)
    for dth in np.arange(-0.8, 0.81, 0.2):
        th = t_mid + float(dth)
        for de in np.arange(-72, 73, 12):
            for dn in np.arange(-72, 73, 12):
                sc, r1, b1, i1 = eval_pose(th, e_mid + de, n_mid + dn, sr=20.0, sb=16.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_mid + float(de), n_mid + float(dn)

    # Stage 3: fine search
    t_f, e_f, n_f = best_th, best_e, best_n
    best_sc, rs, bs, itf = eval_pose(t_f, e_f, n_f, sr=12.0, sb=10.0)
    for dth in np.arange(-0.25, 0.251, 0.05):
        th = t_f + float(dth)
        for de in np.arange(-16, 17, 2):
            for dn in np.arange(-16, 17, 2):
                sc, r1, b1, i1 = eval_pose(th, e_f + de, n_f + dn, sr=12.0, sb=10.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_f + float(de), n_f + float(dn)

    # Compute residual stats (median distance to road or boundary for inliers < 50 m)
    we, wn = _transform_pts(wall_pts, cx, cy, scale_m, best_th, best_e, best_n)
    dr = _sample_dt(dt_roads, origin_e, origin_n, res, we, wn)
    dr_in = dr[dr < 40.0]
    oe, on = _transform_pts(outer_pts, cx, cy, scale_m, best_th, best_e, best_n)
    db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
    db_in = db[db < 40.0]

    result = {
        "sheet": sheet,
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
        "road_inlier_med_m": round(float(np.median(dr_in)), 2) if len(dr_in) else None,
        "bdy_inlier_med_m": round(float(np.median(db_in)), 2) if len(db_in) else None,
        "init": init_info,
    }
    print(
        f"map_{sheet}: dth={best_th - theta0:+.2f}° (th={best_th:.2f}°) "
        f"shift=({best_e - prior_e:+.1f},{best_n - prior_n:+.1f})m "
        f"score={best_sc:.3f} (road={rs:.3f} bdy={bs:.3f} in={itf:.3f}) "
        f"med_rd={result['road_inlier_med_m']}m med_bdy={result['bdy_inlier_med_m']}m",
        flush=True,
    )
    return result


def render_qa_overlay(georef: dict, out_path: str):
    """Render all 6 georeferenced sheets + TIGER boundary + roads + rail + addresses."""
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    pad = 400.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 2400
    scale = W / (maxx - minx)
    H = int(round((maxy - miny) * scale))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_px(xy):
        arr = np.asarray(xy, dtype=np.float64)
        px = np.round((arr[:, 0] - minx) * scale).astype(np.int32)
        py = np.round((maxy - arr[:, 1]) * scale).astype(np.int32)
        return np.column_stack([px, py])

    colors = {
        "1": (210, 140, 140),
        "2": (140, 205, 140),
        "3": (140, 170, 225),
        "4": (225, 200, 130),
        "5": (210, 150, 215),
        "6": (130, 210, 210),
    }

    for s in C.ALL_SHEETS:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        for p in data["parcels"]:
            ext_px = np.asarray(p["rings"][0], dtype=np.float64)
            e, n = _transform_pts(ext_px, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            pts = to_px(np.column_stack([e, n]))
            cv2.fillPoly(canvas, [pts], colors[s])
            for hr in p["rings"][1:]:
                hp = np.asarray(hr, dtype=np.float64)
                he, hn = _transform_pts(hp, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                cv2.fillPoly(canvas, [to_px(np.column_stack([he, hn]))], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, (60, 60, 60), 1)

    # Draw TIGER roads (blue) and rail (dark orange)
    for _, line in G.load_edges_utm("road"):
        parts = line.geoms if hasattr(line, "geoms") else [line]
        for part in parts:
            cv2.polylines(canvas, [to_px(part.coords)], False, (220, 60, 20), 2)
    for _, line in G.load_edges_utm("rail"):
        parts = line.geoms if hasattr(line, "geoms") else [line]
        for part in parts:
            cv2.polylines(canvas, [to_px(part.coords)], False, (0, 90, 200), 3)

    # Draw TIGER addresses (tiny black dots with white halo)
    for _, pt in G.load_addresses_utm():
        p = to_px([[pt.x, pt.y]])[0]
        cv2.circle(canvas, (int(p[0]), int(p[1])), 3, (255, 255, 255), -1)
        cv2.circle(canvas, (int(p[0]), int(p[1])), 2, (0, 0, 0), -1)

    # Draw TIGER town boundary (thick red)
    cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)

    # Label sheet centers
    for s in C.ALL_SHEETS:
        tr = georef[s]
        p = to_px([[tr["e0"], tr["n0"]]])[0]
        cv2.putText(canvas, f"M{s}", (int(p[0]) - 22, int(p[1]) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4)
        cv2.putText(canvas, f"M{s}", (int(p[0]) - 22, int(p[1]) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Saved QA overlay: {out_path} ({W}x{H})", flush=True)


def main():
    priors = json.load(open(os.path.join(C.WORK_DIR, "index_priors.json")))
    print("Building TIGER reference chamfer grid (2.0 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=2.0, pad_m=1500.0)
    georef = {}
    for s in C.ALL_SHEETS:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, poly_data, priors["sheets"][s], ref_grid)
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlay(georef, os.path.join(C.QA_DIR, "georef_full.png"))


if __name__ == "__main__":
    main()
