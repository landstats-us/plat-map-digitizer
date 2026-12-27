"""Georeference all 17 Athens, ME tax-map sheets into EPSG:26919 (NAD83 / UTM 19N).

Uses coarse-to-fine Gaussian chamfer matching of long linework ink pixels (parcel walls,
roads, streams, town borders — tiny digits/symbols removed via connected-component size filter)
against TIGER 2024 roads + linear streams + pond shorelines + town boundary.

Outputs:
  * data/athens/work/sheet_georef.json
  * qa/athens/georef_full.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import MultiLineString, MultiPolygon, shape
import config as C
import geo_utils as G

# Initial seeds: (theta_ccw_deg_to_north_up, approx_e, approx_n, search_radius_m, dtheta_range_deg)
# Athens town rectangle is tilted ~10.5 deg clockwise from true north; paper borders are drawn vertical.
SEEDS: dict[str, tuple[float, float, float, float, float]] = {
    "1":  (10.5, 451800.0, 4972000.0, 1400.0, 4.0),
    "2":  (10.5, 444700.0, 4974100.0, 1400.0, 4.0),
    "3":  (10.5, 448100.0, 4974650.0, 1400.0, 4.0),
    "4":  (10.5, 451400.0, 4975200.0, 1400.0, 4.0),
    "5":  (10.5, 454800.0, 4973500.0, 1400.0, 4.0),
    "6":  (10.5, 444150.0, 4976750.0, 1400.0, 4.0),
    "7":  (10.5, 447600.0, 4977300.0, 1400.0, 4.0),
    "8":  (10.5, 450900.0, 4977850.0, 1400.0, 4.0),
    "9":  (10.5, 443650.0, 4979400.0, 1400.0, 4.0),
    "10": (10.5, 447100.0, 4979950.0, 1400.0, 4.0),
    "11": (10.5, 450400.0, 4980500.0, 1400.0, 4.0),
    "12": (10.5, 443150.0, 4982100.0, 1400.0, 4.0),
    "13": (10.5, 446600.0, 4982600.0, 1400.0, 4.0),
    "14": (10.5, 449900.0, 4983150.0, 1400.0, 4.0),
    "15": (10.5, 447100.0, 4974900.0, 1100.0, 5.0),
    "16": (10.5, 444500.0, 4977600.0, 1100.0, 5.0),
    "17": (10.5, 441800.0, 4980750.0, 1000.0, 5.0),
}


def build_reference_grid(res: float = 8.0):
    bdy = G.load_cousub_utm()
    minx, miny, maxx, maxy = bdy.bounds
    pad = 1500.0
    origin_e = float(np.floor((minx - pad) / res) * res)
    origin_n = float(np.ceil((maxy + pad) / res) * res)
    W = int(np.ceil((maxx + pad - origin_e) / res))
    H = int(np.ceil((origin_n - (miny - pad)) / res))

    def to_rc(coords):
        a = np.asarray(coords, dtype=np.float64)[:, :2]
        c = np.round((a[:, 0] - origin_e) / res).astype(np.int32)
        r = np.round((origin_n - a[:, 1]) / res).astype(np.int32)
        return np.column_stack([c, r])

    bdy_line = np.zeros((H, W), dtype=np.uint8)
    bdy_mask = np.zeros((H, W), dtype=np.uint8)
    polys = list(bdy.geoms) if isinstance(bdy, MultiPolygon) else [bdy]
    for p in polys:
        pts = to_rc(p.exterior.coords)
        cv2.fillPoly(bdy_mask, [pts], 1)
        cv2.polylines(bdy_line, [pts], True, 1, thickness=2)

    road_line = np.zeros((H, W), dtype=np.uint8)
    for ft in json.load(open(C.ROADS_GEO))["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if g.geom_type == "LineString" else [])
        for l in ls:
            cv2.polylines(road_line, [to_rc(l.coords)], False, 1, thickness=2)

    water_line = np.zeros((H, W), dtype=np.uint8)
    water_polys = []
    for ft in json.load(open(C.WATER_GEO))["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ps = list(g.geoms) if isinstance(g, MultiPolygon) else ([g] if g.geom_type == "Polygon" else [])
        for p in ps:
            if p.area >= 2000.0:
                water_polys.append(p)
                cv2.polylines(water_line, [to_rc(p.exterior.coords)], True, 1, thickness=2)
    for ft in json.load(open(C.STREAMS_GEO))["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if g.geom_type == "LineString" else [])
        for l in ls:
            cv2.polylines(water_line, [to_rc(l.coords)], False, 1, thickness=1)

    comb = (road_line | water_line | bdy_line).astype(np.uint8)
    dt_bdy = cv2.distanceTransform((bdy_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_road = cv2.distanceTransform((road_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_water = cv2.distanceTransform((water_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_comb = cv2.distanceTransform((comb == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    return origin_e, origin_n, res, dt_bdy, dt_road, dt_water, dt_comb, bdy_mask.astype(bool), bdy, water_polys


def extract_linework_points(map_id: str, neat: dict, max_pts: int = 7000) -> tuple[np.ndarray, float, float]:
    """Extract long linework ink points (roads, borders, parcel edges, streams), dropping text & frame."""
    img = cv2.imread(C.sheet_work_path(map_id), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    ink = (img < 200).astype(np.uint8)

    # Mask out outer neatline border margin (+ small inset inside frame)
    pad = 25
    x0 = min(max(0, neat["x0"] + pad), W // 4)
    y0 = min(max(0, neat["y0"] + pad), H // 4)
    x1 = max(min(W, neat["x1"] - pad), W * 3 // 4)
    y1 = max(min(H, neat["y1"] - pad), H * 3 // 4)
    mask = np.zeros_like(ink)
    mask[y0:y1, x0:x1] = 1
    # Mask out bottom-left legend, bottom-right title block, and top-left north arrow
    mask[int(H * 0.87):, :int(W * 0.30)] = 0
    mask[int(H * 0.84):, int(W * 0.72):] = 0
    mask[:int(H * 0.35), :int(W * 0.13)] = 0
    ink &= mask

    # Keep connected components spanning >= 45 px (drops digits, letters, wetland tufts)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    long_ink = np.zeros_like(ink)
    for i in range(1, n_cc):
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if max(bw, bh) >= 45 and stats[i, cv2.CC_STAT_AREA] >= 50:
            long_ink[cc == i] = 1

    # Estimate sheet ink centroid (of map content bbox, weighted by ink)
    ys, xs = np.where(long_ink > 0)
    if len(xs) == 0:
        raise RuntimeError(f"No linework found on map {map_id}")
    cx = float(0.5 * (np.percentile(xs, 2) + np.percentile(xs, 98)))
    cy = float(0.5 * (np.percentile(ys, 2) + np.percentile(ys, 98)))

    if len(xs) > max_pts:
        rng = np.random.default_rng(100 + int(map_id))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    return np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]), cx, cy


def _transform_pts(xy_px: np.ndarray, cx: float, cy: float, sc: float, th_deg: float, e0: float, n0: float):
    th = np.radians(th_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx) * sc
    yr = (cy - xy_px[:, 1]) * sc
    return ct * xr - st * yr + e0, st * xr + ct * yr + n0


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float, e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def fit_sheet(map_id: str, meta: dict, grid, custom_seed=None):
    origin_e, origin_n, res, dt_bdy, dt_road, dt_water, dt_comb, bdy_mask, _, _ = grid
    m_info = meta[map_id]
    scale0 = float(m_info["nominal_work_m_per_px"])
    if custom_seed is not None:
        th0, se, sn, rad, dth_max = custom_seed
    else:
        th0, se, sn, rad, dth_max = SEEDS[map_id]

    pts, cx, cy = extract_linework_points(map_id, m_info["neatline_work"], max_pts=7000)
    is_rural = C.MAP_KIND[map_id] == "rural"
    H, W = bdy_mask.shape

    # Sample coarse grid interior mask check on subsampled linework points
    pts_sub = pts[::4]
    pts_med = pts[::2]

    def eval_coarse(th, sc, e0, n0):
        we, wn = _transform_pts(pts_sub, cx, cy, sc, th, e0, n0)
        dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
        comb_sc = float(np.mean(np.exp(-((dc / 55.0) ** 2))))
        dr = _sample_dt(dt_road, origin_e, origin_n, res, we, wn)
        road_sc = float(np.mean(np.exp(-((dr / 55.0) ** 2))))
        cr = np.round((origin_n - wn) / res).astype(np.int32)
        cc = np.round((we - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(we), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(np.mean(inside))
        return 0.50 * comb_sc + 0.22 * road_sc + 0.28 * in_frac

    def eval_fine(th, sc, e0, n0, sig=20.0):
        we, wn = _transform_pts(pts_med, cx, cy, sc, th, e0, n0)
        dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
        comb_sc = float(np.mean(np.exp(-((dc / sig) ** 2))))
        dr = _sample_dt(dt_road, origin_e, origin_n, res, we, wn)
        road_sc = float(np.mean(np.exp(-((dr / sig) ** 2))))
        dw = _sample_dt(dt_water, origin_e, origin_n, res, we, wn)
        wat_sc = float(np.mean(np.exp(-((dw / (sig + 4.0)) ** 2))))
        cr = np.round((origin_n - wn) / res).astype(np.int32)
        cc = np.round((we - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(we), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(np.mean(inside))
        # Penalize heavily if sheet spills outside town boundary
        tot = 0.45 * comb_sc + 0.28 * road_sc + 0.07 * wat_sc + 0.20 * in_frac
        return tot, comb_sc, road_sc, wat_sc, in_frac

    # Stage 1: coarse grid search
    step_xy = 90.0 if is_rural else 60.0
    step_th = 1.0
    best_c = -1.0
    b_th, b_e, b_n = th0, se, sn
    for dth in np.arange(-dth_max, dth_max + 0.01, step_th):
        th = th0 + float(dth)
        for de in np.arange(-rad, rad + 1, step_xy):
            for dn in np.arange(-rad, rad + 1, step_xy):
                v = eval_coarse(th, scale0, se + float(de), sn + float(dn))
                if v > best_c:
                    best_c = v
                    b_th, b_e, b_n = th, se + float(de), sn + float(dn)

    # Stage 2: medium sweep (±180 m, ±1.5 deg)
    b_s = scale0
    best_v = eval_fine(b_th, b_s, b_e, b_n, sig=30.0)
    c_th, c_e, c_n = b_th, b_e, b_n
    for dth in np.arange(-1.5, 1.51, 0.3):
        for de in np.arange(-180, 181, 36):
            for dn in np.arange(-180, 181, 36):
                v = eval_fine(b_th + float(dth), b_s, b_e + float(de), b_n + float(dn), sig=30.0)
                if v[0] > best_v[0]:
                    best_v = v
                    c_th, c_e, c_n = b_th + float(dth), b_e + float(de), b_n + float(dn)
    b_th, b_e, b_n = c_th, c_e, c_n

    # Stage 3: coordinate polish including scale (±7% allowed for scanner zoom)
    for step_d, step_th, step_s, sig in [
        (16.0, 0.25, 0.010, 22.0),
        (8.0,  0.12, 0.005, 16.0),
        (3.0,  0.05, 0.002, 12.0),
    ]:
        best_v = eval_fine(b_th, b_s, b_e, b_n, sig=sig)
        improved = True
        iters = 0
        while improved and iters < 14:
            improved = False
            iters += 1
            for dth, ds, de, dn in [
                (step_th, 0, 0, 0), (-step_th, 0, 0, 0),
                (0, step_s, 0, 0), (0, -step_s, 0, 0),
                (0, 0, step_d, 0), (0, 0, -step_d, 0),
                (0, 0, 0, step_d), (0, 0, 0, -step_d),
            ]:
                ns = b_s * (1.0 + ds)
                if abs(ns / scale0 - 1.0) > 0.07:
                    continue
                v = eval_fine(b_th + dth, ns, b_e + de, b_n + dn, sig=sig)
                if v[0] > best_v[0] + 1e-6:
                    best_v = v
                    b_th += dth
                    b_s = ns
                    b_e += de
                    b_n += dn
                    improved = True

    th = np.radians(b_th)
    ct, st = np.cos(th), np.sin(th)
    # 6-param affine: E = a*x + b*y + e_off ; N = c*x + d*y + n_off
    a = float(ct * b_s)
    b = float(st * b_s)
    c = float(st * b_s)
    d = float(-ct * b_s)
    e_off = float(b_e - a * cx - b * cy)
    n_off = float(b_n - c * cx - d * cy)

    we, wn = _transform_pts(pts, cx, cy, b_s, b_th, b_e, b_n)
    dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
    p25 = float(np.percentile(dc, 25))
    med = float(np.median(dc))

    rec = {
        "map": map_id,
        "kind": C.MAP_KIND[map_id],
        "cx_px": round(cx, 1),
        "cy_px": round(cy, 1),
        "theta_deg": round(b_th, 4),
        "m_per_px": round(b_s, 6),
        "s_px_per_m": round(1.0 / b_s, 5),
        "px_per_ft": round(0.3048 / b_s, 5),
        "scale_ratio_vs_nom": round(b_s / scale0, 4),
        "e0": round(b_e, 1),
        "n0": round(b_n, 1),
        "score": round(best_v[0], 4),
        "comb_score": round(best_v[1], 4),
        "road_score": round(best_v[2], 4),
        "water_score": round(best_v[3], 4),
        "in_town_frac": round(best_v[4], 4),
        "ink_p25_m": round(p25, 1),
        "ink_med_m": round(med, 1),
        "px_to_utm": [a, b, c, d, e_off, n_off],
    }
    print(
        f"Map {int(map_id):2d} ({C.MAP_KIND[map_id]:9s}): th={b_th:+6.2f}° sc={b_s/scale0:.4f}x "
        f"e={b_e:.0f} n={b_n:.0f} score={best_v[0]:.3f} (comb={best_v[1]:.3f} road={best_v[2]:.3f} in={best_v[4]:.3f}) "
        f"p25={p25:.1f}m med={med:.1f}m",
        flush=True,
    )
    return rec


def plot_qa(georef: dict, meta: dict, grid):
    _, _, _, _, _, _, _, _, bdy, water_polys = grid
    minx, miny, maxx, maxy = bdy.bounds
    pad = 500.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 1800
    sc = W / (maxx - minx)
    H = int(round((maxy - miny) * sc))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_img(coords):
        a = np.asarray(coords, dtype=np.float64)[:, :2]
        return np.column_stack([(a[:, 0] - minx) * sc, H - (a[:, 1] - miny) * sc]).astype(np.int32)

    for wp in water_polys:
        cv2.fillPoly(canvas, [to_img(wp.exterior.coords)], (245, 225, 195))

    rng = np.random.default_rng(42)
    colors = {m: tuple(int(x) for x in rng.integers(30, 190, size=3)) for m in C.ALL_MAPS}
    for m in C.ALL_MAPS:
        if m not in georef:
            continue
        pts, _, _ = extract_linework_points(m, meta[m]["neatline_work"], max_pts=4000)
        a, b, c, d, e_off, n_off = georef[m]["px_to_utm"]
        utm = np.column_stack([a * pts[:, 0] + b * pts[:, 1] + e_off, c * pts[:, 0] + d * pts[:, 1] + n_off])
        ip = to_img(utm)
        ok = (ip[:, 0] >= 0) & (ip[:, 0] < W) & (ip[:, 1] >= 0) & (ip[:, 1] < H)
        col = colors[m]
        for x, y in ip[ok]:
            cv2.circle(canvas, (int(x), int(y)), 1, col, -1)
        ic = to_img(np.array([[georef[m]["e0"], georef[m]["n0"]]]))[0]
        cv2.putText(canvas, m, (int(ic[0]) - 15, int(ic[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 4)
        cv2.putText(canvas, m, (int(ic[0]) - 15, int(ic[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)

    for ft in json.load(open(C.STREAMS_GEO))["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if isinstance(g, MultiLineString) else [g]
        for l in ls:
            cv2.polylines(canvas, [to_img(l.coords)], False, (220, 160, 60), 1)

    for ft in json.load(open(C.ROADS_GEO))["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if isinstance(g, MultiLineString) else [g]
        for l in ls:
            cv2.polylines(canvas, [to_img(l.coords)], False, (180, 40, 20), 1)

    bpolys = list(bdy.geoms) if isinstance(bdy, MultiPolygon) else [bdy]
    for bp in bpolys:
        cv2.polylines(canvas, [to_img(bp.exterior.coords)], True, (0, 0, 220), 2)

    out = os.path.join(C.QA_DIR, "georef_full.png")
    cv2.imwrite(out, canvas)
    print(f"Wrote QA overlay: {out}")


def main():
    C.ensure_dirs()
    meta = json.load(open(os.path.join(C.WORK_DIR, "sheet_meta.json")))
    grid = build_reference_grid(res=8.0)
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    georef = json.load(open(C.GEOREF_JSON)) if (len(sys.argv) > 1 and os.path.exists(C.GEOREF_JSON)) else {}
    for m in targets:
        georef[m] = fit_sheet(m, meta, grid)
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(georef, f, indent=2)
    plot_qa(georef, meta, grid)


if __name__ == "__main__":
    main()
