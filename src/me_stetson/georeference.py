"""Stage 3: georeference all 17 Stetson sheets (12 rural at 1"=500' + 5 urban at 1"=100')
independently at fixed calibrated scale against TIGER town boundary + roads + rail +
Overture water shorelines (Pleasant Lake, Etna Pond, Mud Pond, Lost Pond).

Outputs:
  * data/stetson/work/georef.json
  * qa/stetson/georef_full.png
  * qa/stetson/georef_lake_zoom.png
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

# Measured O'Donnell north-arrow angles (CW from image up).
# Rural sheets share ~11.3° CCW to TIGER north (arrow ~13° CW minus ~1.7° meridian).
# Urban sheets each have an individual rotated frame around Pleasant Lake / village!
URBAN_THETA0_CCW = {
    "51": 11.6,   # measured arrow +13.34° CW
    "52": 8.6,    # measured arrow +10.31° CW
    "53": -0.6,   # measured arrow +1.07° CW
    "54": 3.3,    # measured arrow +5.04° CW
    "55": 12.9,   # measured arrow +14.59° CW
}


def _transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float, theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m
    return ct * xr - st * yr + e0, st * xr + ct * yr + n0


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float, e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def _clean_parcels_for_georef(sheet: str, parcels: list[dict]) -> list[dict]:
    """Exclude giant white sheet-margin background polygons trapped by the neatline frame."""
    max_ac = 100.0 if C.SHEETS[sheet]["kind"] == "urban" else 520.0
    out = []
    for p in parcels:
        if p["area_acres_scale"] > max_ac:
            continue
        out.append(p)
    return out or parcels


def _sheet_outer_points(parcels: list[dict], step_px: float = 35.0) -> np.ndarray:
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
    u = unary_union([g.buffer(30.0) for g in geoms]).buffer(-30.0)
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


def _sheet_wall_points(sheet: str, neatline: list[int], max_pts: int = 7500) -> np.ndarray:
    wpath = os.path.join(C.WORK_DIR, f"map_{sheet}.walls4x.png")
    img = cv2.imread(wpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 127)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    # Exclude the outermost 12 px of walls4x (the printed sheet neatline frame!)
    H, W = img.shape
    keep = (ys > 8) & (ys < H - 8) & (xs > 8) & (xs < W - 8)
    xs, ys = xs[keep], ys[keep]
    if len(xs) > max_pts:
        rng = np.random.default_rng(12345 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    return np.column_stack([x0 + (xs.astype(np.float64) + 0.5) * 4.0, y0 + (ys.astype(np.float64) + 0.5) * 4.0])


def _parcel_centroids_px(parcels: list[dict]):
    pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    return pts, wts


def _refine_sheet(sheet: str, poly_data: dict, prior: dict, ref_grid):
    origin_e, origin_n, res, dt_bdy, dt_roads, dt_water, bdy_mask = ref_grid
    is_urban = C.SHEETS[sheet]["kind"] == "urban"
    parcels = _clean_parcels_for_georef(sheet, poly_data["parcels"])
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    theta0 = URBAN_THETA0_CCW.get(sheet, float(prior["north_arrow"]["rotate_ccw_deg_to_north_up"]))
    sheet_poly_utm = Polygon(prior["polygon_epsg26919"])
    prior_e, prior_n = sheet_poly_utm.centroid.x, sheet_poly_utm.centroid.y

    # Override prior centroid for 53/54 directly to their exact Pleasant Lake shoreline coves
    # (verified from georef_lake_zoom.png where M8/M7 cutouts sit).
    if sheet == "53":
        prior_e, prior_n = 491950.0, 4970740.0
    elif sheet == "54":
        prior_e, prior_n = 494150.0, 4970500.0
    c_pts, c_wts = _parcel_centroids_px(parcels)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    wall_pts = _sheet_wall_points(sheet, neatline, max_pts=7500)
    outer_pts = _sheet_outer_points(parcels, step_px=80.0 if is_urban else 35.0)

    def eval_pose(th, e0, n0, sr=20.0, sb=16.0, sw=20.0):
        we, wn = _transform_pts(wall_pts, cx, cy, scale_m, th, e0, n0)
        dr = _sample_dt(dt_roads, origin_e, origin_n, res, we, wn)
        road_sc = float(np.mean(np.exp(-((dr / sr) ** 2))))

        if is_urban:
            dw = _sample_dt(dt_water, origin_e, origin_n, res, we, wn)
            water_sc = float(np.mean(np.exp(-((dw / sw) ** 2))))
            # Sheets 53/54/55 are lakefront-dominated; 51/52 are road-dominated
            if sheet in ("53", "54", "55"):
                return 0.45 * road_sc + 0.55 * water_sc, road_sc, 0.0, water_sc
            return 0.78 * road_sc + 0.22 * water_sc, road_sc, 0.0, water_sc

        oe, on = _transform_pts(outer_pts, cx, cy, scale_m, th, e0, n0)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        bdy_sc = float(np.mean(np.exp(-((db / sb) ** 2))))

        ce, cn = _transform_pts(c_pts, cx, cy, scale_m, th, e0, n0)
        H, W = bdy_mask.shape
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(c_wts[inside].sum() / c_wts.sum())

        dw = _sample_dt(dt_water, origin_e, origin_n, res, we, wn)
        water_sc = float(np.mean(np.exp(-((dw / sw) ** 2))))
        return 0.50 * road_sc + 0.30 * bdy_sc + 0.10 * water_sc + 0.10 * in_frac, road_sc, bdy_sc, water_sc

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, ws = eval_pose(best_th, best_e, best_n, sr=40.0, sb=35.0, sw=40.0)

    if is_urban:
        th_range = np.arange(-1.8, 1.81, 0.45) if sheet in ("53", "54") else np.arange(-3.5, 3.51, 0.7)
        s_span, s_step = (260, 20) if sheet in ("53", "54") else ((420, 40) if sheet in ("51", "55") else (260, 25))
        for dth in th_range:
            th = theta0 + float(dth)
            for de in np.arange(-s_span, s_span + 1, s_step):
                for dn in np.arange(-s_span, s_span + 1, s_step):
                    sc, r1, b1, w1 = eval_pose(th, prior_e + de, prior_n + dn, sr=32.0, sw=30.0)
                    if sc > best_sc:
                        best_sc, rs, bs, ws = sc, r1, b1, w1
                        best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)
        t_mid, e_mid, n_mid = best_th, best_e, best_n
        best_sc, rs, bs, ws = eval_pose(t_mid, e_mid, n_mid, sr=14.0, sw=14.0)
        for dth in np.arange(-1.2, 1.21, 0.2):
            th = t_mid + float(dth)
            for de in np.arange(-50, 51, 6):
                for dn in np.arange(-50, 51, 6):
                    sc, r1, b1, w1 = eval_pose(th, e_mid + de, n_mid + dn, sr=14.0, sw=14.0)
                    if sc > best_sc:
                        best_sc, rs, bs, ws = sc, r1, b1, w1
                        best_th, best_e, best_n = th, e_mid + float(de), n_mid + float(dn)
        t_f, e_f, n_f = best_th, best_e, best_n
        best_sc, rs, bs, ws = eval_pose(t_f, e_f, n_f, sr=7.0, sw=7.0)
        for dth in np.arange(-0.3, 0.31, 0.05):
            th = t_f + float(dth)
            for de in np.arange(-10, 11, 1.5):
                for dn in np.arange(-10, 11, 1.5):
                    sc, r1, b1, w1 = eval_pose(th, e_f + de, n_f + dn, sr=7.0, sw=7.0)
                    if sc > best_sc:
                        best_sc, rs, bs, ws = sc, r1, b1, w1
                        best_th, best_e, best_n = th, e_f + float(de), n_f + float(dn)
    else:
        for dth in np.arange(-2.5, 2.51, 0.5):
            th = theta0 + float(dth)
            for de in np.arange(-380, 381, 45):
                for dn in np.arange(-380, 381, 45):
                    sc, r1, b1, w1 = eval_pose(th, prior_e + de, prior_n + dn, sr=42.0, sb=35.0, sw=42.0)
                    if sc > best_sc:
                        best_sc, rs, bs, ws = sc, r1, b1, w1
                        best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)
        t_mid, e_mid, n_mid = best_th, best_e, best_n
        best_sc, rs, bs, ws = eval_pose(t_mid, e_mid, n_mid, sr=20.0, sb=16.0, sw=20.0)
        for dth in np.arange(-0.8, 0.81, 0.2):
            th = t_mid + float(dth)
            for de in np.arange(-72, 73, 12):
                for dn in np.arange(-72, 73, 12):
                    sc, r1, b1, w1 = eval_pose(th, e_mid + de, n_mid + dn, sr=20.0, sb=16.0, sw=20.0)
                    if sc > best_sc:
                        best_sc, rs, bs, ws = sc, r1, b1, w1
                        best_th, best_e, best_n = th, e_mid + float(de), n_mid + float(dn)
        t_f, e_f, n_f = best_th, best_e, best_n
        best_sc, rs, bs, ws = eval_pose(t_f, e_f, n_f, sr=12.0, sb=10.0, sw=12.0)
        for dth in np.arange(-0.25, 0.251, 0.05):
            th = t_f + float(dth)
            for de in np.arange(-16, 17, 2):
                for dn in np.arange(-16, 17, 2):
                    sc, r1, b1, w1 = eval_pose(th, e_f + de, n_f + dn, sr=12.0, sb=10.0, sw=12.0)
                    if sc > best_sc:
                        best_sc, rs, bs, ws = sc, r1, b1, w1
                        best_th, best_e, best_n = th, e_f + float(de), n_f + float(dn)

    we, wn = _transform_pts(wall_pts, cx, cy, scale_m, best_th, best_e, best_n)
    dr = _sample_dt(dt_roads, origin_e, origin_n, res, we, wn)
    dr_in = dr[dr < 35.0]
    dw = _sample_dt(dt_water, origin_e, origin_n, res, we, wn)
    dw_in = dw[dw < 35.0]

    result = {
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
        "water_score": round(ws, 4),
        "road_inlier_med_m": round(float(np.median(dr_in)), 2) if len(dr_in) else None,
        "water_inlier_med_m": round(float(np.median(dw_in)), 2) if len(dw_in) else None,
    }
    print(
        f"map_{sheet:2s} ({result['kind']:5s}): dth={best_th - theta0:+5.2f}° (th={best_th:6.2f}°) "
        f"shift=({best_e - prior_e:+6.1f},{best_n - prior_n:+6.1f})m "
        f"sc={best_sc:.3f} (rd={rs:.3f} bd={bs:.3f} wa={ws:.3f}) "
        f"med_rd={result['road_inlier_med_m']}m med_wa={result['water_inlier_med_m']}m",
        flush=True,
    )
    return result


def _render_box(georef: dict, bounds_utm, width: int, out_path: str, label_urban: bool = True):
    minx, miny, maxx, maxy = bounds_utm
    scale = width / (maxx - minx)
    H = int(round((maxy - miny) * scale))
    canvas = np.full((H, width, 3), 255, dtype=np.uint8)

    def to_px(xy):
        arr = np.asarray(xy, dtype=np.float64)
        px = np.round((arr[:, 0] - minx) * scale).astype(np.int32)
        py = np.round((maxy - arr[:, 1]) * scale).astype(np.int32)
        return np.column_stack([px, py])

    # Draw water polygons first (light cyan)
    water = G.load_water_utm()
    if water is not None:
        wparts = water.geoms if hasattr(water, "geoms") else [water]
        for wp in wparts:
            cv2.fillPoly(canvas, [to_px(wp.exterior.coords)], (245, 225, 195))
            for h in wp.interiors:
                cv2.fillPoly(canvas, [to_px(h.coords)], (255, 255, 255))

    rng = np.random.default_rng(17)
    colors = {s: tuple(int(c) for c in rng.integers(120, 225, size=3)) for s in C.RURAL_SHEETS}
    for s, col in [("51", (110, 90, 240)), ("52", (90, 180, 250)), ("53", (60, 210, 120)),
                   ("54", (245, 140, 70)), ("55", (215, 90, 220))]:
        colors[s] = col

    for s in C.ALL_SHEETS:
        if s not in georef:
            continue
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        for p in _clean_parcels_for_georef(s, data["parcels"]):
            e, n = _transform_pts(np.asarray(p["rings"][0], np.float64), tr["cx_px"], tr["cy_px"],
                                  tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            pts = to_px(np.column_stack([e, n]))
            cv2.fillPoly(canvas, [pts], colors[s])
            cv2.polylines(canvas, [pts], True, (50, 50, 50), 1)

    for _, line in G.load_edges_utm("road"):
        for part in (line.geoms if hasattr(line, "geoms") else [line]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (220, 50, 10), 2)
    for _, line in G.load_edges_utm("rail"):
        for part in (line.geoms if hasattr(line, "geoms") else [line]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (0, 90, 200), 3)
    for _, pt in G.load_addresses_utm():
        p = to_px([[pt.x, pt.y]])[0]
        if 0 <= p[0] < width and 0 <= p[1] < H:
            cv2.circle(canvas, (int(p[0]), int(p[1])), 2, (0, 0, 0), -1)

    cousub = G.load_cousub_utm()
    cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)

    for s in C.ALL_SHEETS:
        if s not in georef:
            continue
        if not label_urban and C.SHEETS[s]["kind"] == "urban":
            continue
        tr = georef[s]
        p = to_px([[tr["e0"], tr["n0"]]])[0]
        if 0 <= p[0] < width and 0 <= p[1] < H:
            cv2.putText(canvas, f"M{s}", (int(p[0]) - 20, int(p[1]) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(canvas, f"M{s}", (int(p[0]) - 20, int(p[1]) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({width}x{H})", flush=True)


def main():
    priors = json.load(open(os.path.join(C.WORK_DIR, "index_priors.json")))
    print("Building TIGER + Overture water reference grid (2.5 m/px)...", flush=True)
    ref_grid = T.build_reference_grid(resolution_m=2.5, pad_m=1500.0)
    target = sys.argv[1:] or C.ALL_SHEETS
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    georef = json.load(open(out_path)) if (sys.argv[1:] and os.path.exists(out_path)) else {}
    for s in target:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, poly_data, priors["sheets"][s], ref_grid)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)

    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    _render_box(georef, (minx - 300, miny - 300, maxx + 300, maxy + 300), 2200,
                os.path.join(C.QA_DIR, "georef_full.png"))
    _render_box(georef, (487800, 4968600, 495200, 4972200), 2200,
                os.path.join(C.QA_DIR, "georef_lake_zoom.png"))


if __name__ == "__main__":
    main()
