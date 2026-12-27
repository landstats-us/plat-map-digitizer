"""Georeference all 24 New Portland, ME tax-map sheets into EPSG:26919 (NAD83 / UTM 19N).

Uses coarse-to-fine Gaussian chamfer matching of long linework ink pixels (parcel walls,
roads, streams, town borders — tiny digits/symbols removed via connected-component size filter)
against TIGER 2024 roads + NHD flowlines + TIGER water polygons + TIGER town boundary.

Initial seeds read directly from the georeferenced index map (qa/newportland/index_georef.png).
Outputs:
  * data/newportland/work/sheet_georef.json
  * qa/newportland/georef_full.png
  * qa/newportland/georef_insets.png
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

# Initial seeds: (theta_center_deg, approx_e, approx_n, search_radius_m, dtheta_range_deg)
# All 21 rural sheets share the single township rotation (+9.75 deg) and scale (1.002x nominal).
# Coordinates anchored directly to index_georef.json + verified TIGER road intersections.
SEEDS: dict[str, tuple[float, float, float, float, float]] = {
    "1":  (20.0, 419250.0, 4975300.0, 500.0, 35.0),
    "2":  (20.0, 419100.0, 4972400.0, 500.0, 45.0),
    "3":  (20.0, 413200.0, 4970800.0, 500.0, 35.0),
    "4":  (9.75, 418268.0, 4977444.0, 700.0, 0.8),
    "5":  (9.75, 415500.0, 4976993.0, 700.0, 0.8),
    "6":  (9.75, 412327.0, 4976466.0, 700.0, 0.8),
    "7":  (9.75, 410064.0, 4976066.0, 700.0, 0.8),
    "8":  (9.75, 410856.0, 4973984.0, 700.0, 0.8),
    "9":  (9.75, 413350.0, 4974650.0, 800.0, 0.8),
    "10": (9.75, 416050.0, 4974900.0, 800.0, 0.8),
    "11": (9.75, 418800.0, 4975450.0, 800.0, 0.8),
    "12": (9.75, 418900.0, 4973200.0, 800.0, 0.8),
    "13": (9.75, 416300.0, 4973100.0, 800.0, 0.8),
    "14": (9.75, 413802.0, 4972893.0, 700.0, 0.8),
    "15": (9.75, 411025.0, 4972353.0, 700.0, 0.8),
    "16": (9.75, 411650.0, 4970450.0, 800.0, 0.8),
    "17": (9.75, 414250.0, 4970500.0, 800.0, 0.8),
    "18": (9.75, 416750.0, 4971000.0, 800.0, 0.8),
    "19": (9.75, 419250.0, 4971500.0, 800.0, 0.8),
    "20": (9.75, 419750.0, 4969750.0, 800.0, 0.8),
    "21": (9.75, 419800.0, 4968400.0, 800.0, 0.8),
    "22": (9.75, 417200.0, 4968650.0, 800.0, 0.8),
    "23": (9.75, 414500.0, 4968900.0, 900.0, 0.8),
    "24": (9.75, 411550.0, 4968300.0, 900.0, 0.8),
}


def build_reference_grid(res: float = 6.0):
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


def extract_linework_points(map_id: str, neat: dict, max_pts: int = 8000) -> tuple[np.ndarray, float, float]:
    """Extract long linework ink points, dropping digits/text/title/north arrow/frame."""
    img = cv2.imread(C.sheet_work_path(map_id), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    ink = (img < 128).astype(np.uint8)

    pad = 16
    x0 = max(0, neat["x0"] + pad)
    y0 = max(0, neat["y0"] + pad)
    x1 = min(W, neat["x1"] - pad)
    y1 = min(H, neat["y1"] - pad)
    mask = np.zeros_like(ink)
    mask[y0:y1, x0:x1] = 1
    ink &= mask

    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    long_ink = np.zeros_like(ink)
    min_span = 55 if map_id in C.INSET_MAPS else 40
    for i in range(1, n_cc):
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if max(bw, bh) >= min_span and stats[i, cv2.CC_STAT_AREA] >= 45:
            long_ink[cc == i] = 1

    ys, xs = np.where(long_ink > 0)
    if len(xs) == 0:
        raise RuntimeError(f"No linework found on map {map_id}")
    cx = float(0.5 * (np.percentile(xs, 2) + np.percentile(xs, 98)))
    cy = float(0.5 * (np.percentile(ys, 2) + np.percentile(ys, 98)))

    if len(xs) > max_pts:
        rng = np.random.default_rng(200 + int(map_id))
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
    th0, se, sn, rad, dth_max = custom_seed if custom_seed is not None else SEEDS[map_id]

    pts, cx, cy = extract_linework_points(map_id, m_info["neatline_work"], max_pts=8000)
    is_rural = C.MAP_KIND[map_id] == "rural"
    H, W = bdy_mask.shape
    pts_sub = pts[::6]
    pts_med = pts[::2]

    def eval_coarse(th, sc, e0, n0):
        we, wn = _transform_pts(pts_sub, cx, cy, sc, th, e0, n0)
        sig = 55.0 if is_rural else 35.0
        dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
        dr = _sample_dt(dt_road, origin_e, origin_n, res, we, wn)
        comb_sc = float(np.mean(np.exp(-((dc / sig) ** 2))))
        road_sc = float(np.mean(np.exp(-((dr / sig) ** 2))))
        cr = np.round((origin_n - wn) / res).astype(np.int32)
        cc = np.round((we - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(we), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(np.mean(inside))
        if is_rural:
            return 0.45 * comb_sc + 0.30 * road_sc + 0.25 * in_frac
        return 0.45 * comb_sc + 0.45 * road_sc + 0.10 * in_frac

    def eval_fine(th, sc, e0, n0, sig=18.0):
        we, wn = _transform_pts(pts_med, cx, cy, sc, th, e0, n0)
        dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
        dr = _sample_dt(dt_road, origin_e, origin_n, res, we, wn)
        dw = _sample_dt(dt_water, origin_e, origin_n, res, we, wn)
        comb_sc = float(np.mean(np.exp(-((dc / sig) ** 2))))
        road_sc = float(np.mean(np.exp(-((dr / sig) ** 2))))
        wat_sc = float(np.mean(np.exp(-((dw / (sig + 4.0)) ** 2))))
        cr = np.round((origin_n - wn) / res).astype(np.int32)
        cc = np.round((we - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(we), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(np.mean(inside))
        if is_rural:
            tot = 0.42 * comb_sc + 0.28 * road_sc + 0.10 * wat_sc + 0.20 * in_frac
        else:
            tot = 0.38 * comb_sc + 0.44 * road_sc + 0.10 * wat_sc + 0.08 * in_frac
        return tot, comb_sc, road_sc, wat_sc, in_frac

    # Stage 1: coarse grid search
    step_xy = 80.0 if is_rural else 35.0
    step_th = 0.4 if is_rural else 2.0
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

    # Stage 2: medium sweep
    b_s = scale0
    best_v = eval_fine(b_th, b_s, b_e, b_n, sig=28.0 if is_rural else 20.0)
    c_th, c_e, c_n = b_th, b_e, b_n
    dth_rng = 0.6 if is_rural else 3.5
    dth_stp = 0.2 if is_rural else 0.5
    dxy_rng = 120 if is_rural else 80
    dxy_stp = 24 if is_rural else 16
    for dth in np.arange(-dth_rng, dth_rng + 0.01, dth_stp):
        for de in np.arange(-dxy_rng, dxy_rng + 1, dxy_stp):
            for dn in np.arange(-dxy_rng, dxy_rng + 1, dxy_stp):
                v = eval_fine(b_th + float(dth), b_s, b_e + float(de), b_n + float(dn), sig=28.0 if is_rural else 20.0)
                if v[0] > best_v[0]:
                    best_v = v
                    c_th, c_e, c_n = b_th + float(dth), b_e + float(de), b_n + float(dn)
    b_th, b_e, b_n = c_th, c_e, c_n

    # Stage 3: coordinate polish including scale (tight ±1.5% rural, wider ±12% village insets)
    max_s_dev = 0.015 if is_rural else 0.12
    max_th_dev = 1.0 if is_rural else 60.0
    for step_d, step_th, step_s, sig in [
        (16.0, 0.15 if is_rural else 0.3, 0.004 if is_rural else 0.012, 20.0 if is_rural else 16.0),
        (7.0,  0.08 if is_rural else 0.15, 0.002 if is_rural else 0.006, 14.0 if is_rural else 12.0),
        (2.5,  0.04 if is_rural else 0.05, 0.001 if is_rural else 0.003, 10.0 if is_rural else 8.0),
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
                nt = b_th + dth
                if abs(ns / scale0 - 1.0) > max_s_dev:
                    continue
                if abs(nt - th0) > max_th_dev:
                    continue
                v = eval_fine(nt, ns, b_e + de, b_n + dn, sig=sig)
                if v[0] > best_v[0] + 1e-6:
                    best_v = v
                    b_th = nt
                    b_s = ns
                    b_e += de
                    b_n += dn
                    improved = True

    th = np.radians(b_th)
    ct, st = np.cos(th), np.sin(th)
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
        f"Map {int(map_id):2d} ({C.MAP_KIND[map_id]:7s}): th={b_th:+6.2f}° sc={b_s/scale0:.4f}x "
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
    W = 1900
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
        pts, _, _ = extract_linework_points(m, meta[m]["neatline_work"], max_pts=4500)
        a, b, c, d, e_off, n_off = georef[m]["px_to_utm"]
        utm = np.column_stack([a * pts[:, 0] + b * pts[:, 1] + e_off, c * pts[:, 0] + d * pts[:, 1] + n_off])
        ip = to_img(utm)
        ok = (ip[:, 0] >= 0) & (ip[:, 0] < W) & (ip[:, 1] >= 0) & (ip[:, 1] < H)
        col = colors[m]
        for x, y in ip[ok]:
            cv2.circle(canvas, (int(x), int(y)), 1, col, -1)
        ic = to_img(np.array([[georef[m]["e0"], georef[m]["n0"]]]))[0]
        cv2.putText(canvas, m, (int(ic[0]) - 15, int(ic[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 4)
        cv2.putText(canvas, m, (int(ic[0]) - 15, int(ic[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)

    for ft in json.load(open(C.STREAMS_GEO))["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if isinstance(g, MultiLineString) else [g]
        for l in ls:
            cv2.polylines(canvas, [to_img(l.coords)], False, (220, 150, 50), 1)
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

    # Zoom panels for village insets 1, 2, 3
    panels = []
    for m in C.INSET_MAPS:
        if m not in georef:
            continue
        info = georef[m]
        rad_m = 650.0
        bx0, bx1 = info["e0"] - rad_m, info["e0"] + rad_m
        by0, by1 = info["n0"] - rad_m, info["n0"] + rad_m
        pw = 700
        psc = pw / (bx1 - bx0)
        ph = int(round((by1 - by0) * psc))
        pc = np.full((ph, pw, 3), 255, dtype=np.uint8)
        def pimg(coords):
            a = np.asarray(coords, dtype=np.float64)[:, :2]
            return np.column_stack([(a[:, 0] - bx0) * psc, ph - (a[:, 1] - by0) * psc]).astype(np.int32)
        pts, _, _ = extract_linework_points(m, meta[m]["neatline_work"], max_pts=6000)
        a, b, c, d, e_off, n_off = info["px_to_utm"]
        utm = np.column_stack([a * pts[:, 0] + b * pts[:, 1] + e_off, c * pts[:, 0] + d * pts[:, 1] + n_off])
        ip = pimg(utm)
        ok = (ip[:, 0] >= 0) & (ip[:, 0] < pw) & (ip[:, 1] >= 0) & (ip[:, 1] < ph)
        for x, y in ip[ok]:
            pc[int(y), int(x)] = (80, 80, 80)
        for ft in json.load(open(C.STREAMS_GEO))["features"]:
            g = G.to_utm(shape(ft["geometry"]))
            for l in (g.geoms if isinstance(g, MultiLineString) else [g]):
                cv2.polylines(pc, [pimg(l.coords)], False, (220, 140, 20), 2)
        for ft in json.load(open(C.ROADS_GEO))["features"]:
            g = G.to_utm(shape(ft["geometry"]))
            for l in (g.geoms if isinstance(g, MultiLineString) else [g]):
                cv2.polylines(pc, [pimg(l.coords)], False, (0, 0, 220), 2)
        cv2.putText(pc, f"M{m} th={info['theta_deg']:+.1f} sc={info['scale_ratio_vs_nom']:.3f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 120, 0), 2)
        panels.append(pc)
    if panels:
        cv2.imwrite(os.path.join(C.QA_DIR, "georef_insets.png"), np.hstack(panels))
        print(f"Wrote inset QA: {os.path.join(C.QA_DIR, 'georef_insets.png')}")


def main():
    C.ensure_dirs()
    meta = json.load(open(C.META_JSON))
    grid = build_reference_grid(res=6.0)
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    georef = json.load(open(C.GEOREF_JSON)) if (len(sys.argv) > 1 and os.path.exists(C.GEOREF_JSON)) else {}
    for m in targets:
        georef[m] = fit_sheet(m, meta, grid)
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(georef, f, indent=2)
    plot_qa(georef, meta, grid)


if __name__ == "__main__":
    main()
