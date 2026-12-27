"""Stage 2: georeference all 12 Vienna, ME tax-map panels independently into
EPSG:26919 (NAD83 / UTM 19N) via coarse-to-fine Gaussian chamfer matching
against Overture roads + Overture pond/stream shorelines + TIGER 2024 town
boundary, seeded by measured north-arrow bearings and scale-bar widths.

Outputs:
  * data/vienna/work/georef.json
  * qa/vienna/georef_full.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G

# Initial seeds: (theta_ccw_deg_to_north_up, rough_utm_e, rough_utm_n)
# theta verified visually from north arrows on each page; centroids from index Map 1.
SEEDS: dict[str, tuple[float, float, float]] = {
    "2":  (-13.58, 418800.0, 4935400.0),
    "3":  (-13.28, 421800.0, 4935200.0),
    "4":  (77.63,  424350.0, 4935550.0),
    "5A": (75.72,  416900.0, 4933000.0),
    "5B": (-36.02, 418180.0, 4932010.0),
    "6":  (-13.36, 419600.0, 4933600.0),
    "7":  (65.00,  422050.0, 4933550.0),
    "8":  (72.87,  423500.0, 4931400.0),
    "9":  (83.38,  416700.0, 4930700.0),
    "9I": (26.05,  415500.0, 4932200.0),
    "10": (-11.90, 420400.0, 4931500.0),
    "11": (-18.61, 419500.0, 4929500.0),
}

SEED_RAD: dict[str, float] = {
    "4":  550.0,
    "5B": 600.0,
    "7":  550.0,
    "8":  800.0,
    "9":  700.0,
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

    # 1. Town boundary line + interior mask
    bdy_line = np.zeros((H, W), dtype=np.uint8)
    bdy_mask = np.zeros((H, W), dtype=np.uint8)
    polys = list(bdy.geoms) if isinstance(bdy, MultiPolygon) else [bdy]
    for p in polys:
        pts = to_rc(p.exterior.coords)
        cv2.fillPoly(bdy_mask, [pts], 1)
        cv2.polylines(bdy_line, [pts], True, 1, thickness=2)

    # 2. Overture roads
    road_line = np.zeros((H, W), dtype=np.uint8)
    roads_fc = json.load(open(C.ROADS_GEO))
    for ft in roads_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if g.geom_type == "MultiLineString" else ([g] if g.geom_type == "LineString" else [])
        for l in ls:
            cv2.polylines(road_line, [to_rc(l.coords)], False, 1, thickness=2)

    # 3. Overture water shorelines (ponds + major streams — huge anchor!)
    water_line = np.zeros((H, W), dtype=np.uint8)
    water_polys_utm = []
    water_fc = json.load(open(C.WATER_GEO))
    for ft in water_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        if g.geom_type in ("Polygon", "MultiPolygon"):
            ps = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
            for p in ps:
                if p.area >= 3000.0:  # >= ~0.7 ac pond
                    water_polys_utm.append(p)
                    cv2.polylines(water_line, [to_rc(p.exterior.coords)], True, 1, thickness=2)
        elif g.geom_type in ("LineString", "MultiLineString"):
            nm = (ft["properties"].get("name") or "").lower()
            if "mcgurdy" in nm or "lane brook" in nm or "stream" in nm:
                ls = list(g.geoms) if g.geom_type == "MultiLineString" else [g]
                for l in ls:
                    cv2.polylines(water_line, [to_rc(l.coords)], False, 1, thickness=2)

    # Combined linear features (roads + pond shorelines + town boundary)
    comb = (road_line | water_line | bdy_line).astype(np.uint8)
    dt_bdy = cv2.distanceTransform((bdy_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_road = cv2.distanceTransform((road_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_comb = cv2.distanceTransform((comb == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_water = cv2.distanceTransform((water_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    return origin_e, origin_n, res, dt_bdy, dt_road, dt_water, dt_comb, bdy_mask.astype(bool), bdy, water_polys_utm


def _transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float, theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m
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


def _load_wall_points(panel: str, crop_xyxy: list[int], max_pts: int = 5500) -> np.ndarray:
    wpath = os.path.join(C.WORK_DIR, f"panel_{panel}.walls4x.png")
    img = cv2.imread(wpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 127)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(100 + abs(hash(panel)) % 1000)
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = crop_xyxy
    return np.column_stack([x0 + (xs + 0.5) * 4.0, y0 + (ys + 0.5) * 4.0])


def _load_outer_points(parcels: list[dict], step_px: float = 35.0) -> np.ndarray:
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
    u = unary_union([g.buffer(18.0) for g in geoms]).buffer(-18.0)
    polys = list(u.geoms) if isinstance(u, MultiPolygon) else ([u] if isinstance(u, Polygon) else [])
    pts = []
    for poly in polys:
        L = poly.exterior.length
        n = max(16, int(L / step_px))
        for d in np.linspace(0, L, n, endpoint=False):
            pt = poly.exterior.interpolate(d)
            pts.append((pt.x, pt.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _fit_panel(panel: str, grid):
    origin_e, origin_n, res, dt_bdy, dt_road, dt_water, dt_comb, bdy_mask, _, _ = grid
    pdata = json.load(open(os.path.join(C.WORK_DIR, f"panel_{panel}.polys.json")))
    parcels = pdata["parcels"]
    if not parcels:
        raise RuntimeError(f"panel_{panel} has 0 parcels!")
    px_per_ft = float(pdata["px_per_ft"])
    scale0 = (1.0 / px_per_ft) * C.M_PER_FT
    theta0, seed_e, seed_n = SEEDS[panel]

    c_pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    c_wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
    cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())

    wall_pts = _load_wall_points(panel, pdata["crop_xyxy"], max_pts=4500)
    outer_pts = _load_outer_points(parcels, step_px=40.0)
    H, W = bdy_mask.shape

    def eval_pose(th, sc, e0, n0, sigma_c=24.0, sigma_b=22.0):
        we, wn = _transform_pts(wall_pts, cx, cy, sc, th, e0, n0)
        dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
        comb_sc = float(np.mean(np.exp(-((dc / sigma_c) ** 2))))
        dr = _sample_dt(dt_road, origin_e, origin_n, res, we, wn)
        road_sc = float(np.mean(np.exp(-((dr / sigma_c) ** 2))))

        oe, on = _transform_pts(outer_pts, cx, cy, sc, th, e0, n0)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        bdy_sc = float(np.mean(np.exp(-((db / sigma_b) ** 2))))

        ce, cn = _transform_pts(c_pts, cx, cy, sc, th, e0, n0)
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(c_wts[inside].sum() / c_wts.sum())

        # Strong penalty if panel drifts outside Vienna boundary
        tot = 0.55 * comb_sc + 0.15 * road_sc + 0.12 * bdy_sc + 0.18 * in_frac
        return tot, comb_sc, road_sc, bdy_sc, in_frac

    best = (-1.0, theta0, scale0, seed_e, seed_n, 0.0, 0.0, 0.0, 0.0)

    # Subsample walls for fast coarse sweep
    wall_sub = wall_pts[::3]
    def eval_coarse(th, sc, e0, n0):
        we, wn = _transform_pts(wall_sub, cx, cy, sc, th, e0, n0)
        dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
        comb_sc = float(np.mean(np.exp(-((dc / 55.0) ** 2))))
        ce, cn = _transform_pts(c_pts, cx, cy, sc, th, e0, n0)
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_frac = float(c_wts[inside].sum() / c_wts.sum())
        return 0.72 * comb_sc + 0.28 * in_frac

    # Stage 1: wide coarse grid search (tighter radius where neighboring panels share similar roads)
    rad = SEED_RAD.get(panel, 1400.0)
    step_xy = 70.0 if rad <= 850.0 else 120.0
    best_c = -1.0
    b_th, b_e, b_n = theta0, seed_e, seed_n
    for dth in np.arange(-4.0, 4.01, 1.0):
        th = theta0 + float(dth)
        for de in np.arange(-rad, rad + 1, step_xy):
            for dn in np.arange(-rad, rad + 1, step_xy):
                sc_v = eval_coarse(th, scale0, seed_e + de, seed_n + dn)
                if sc_v > best_c:
                    best_c = sc_v
                    b_th, b_e, b_n = th, seed_e + float(de), seed_n + float(dn)

    # Stage 2: medium search (±160 m, ±1.5 deg)
    best_sc, cs, rs, bs, itf = eval_pose(b_th, scale0, b_e, b_n, sigma_c=32.0, sigma_b=28.0)
    b_s = scale0
    c_th, c_e, c_n = b_th, b_e, b_n
    for dth in np.arange(-1.5, 1.51, 0.3):
        for de in np.arange(-160, 161, 32):
            for dn in np.arange(-160, 161, 32):
                v = eval_pose(b_th + float(dth), b_s, b_e + float(de), b_n + float(dn), sigma_c=32.0, sigma_b=28.0)
                if v[0] > best_sc:
                    best_sc, cs, rs, bs, itf = v
                    c_th, c_e, c_n = b_th + float(dth), b_e + float(de), b_n + float(dn)
    b_th, b_e, b_n = c_th, c_e, c_n

    # Stage 3: iterative coordinate polish including scale (±3%)
    for step_d, step_th, step_s, sig in [
        (16.0, 0.25, 0.008, 22.0),
        (8.0,  0.12, 0.004, 16.0),
        (3.0,  0.05, 0.002, 12.0),
    ]:
        best_sc, cs, rs, bs, itf = eval_pose(b_th, b_s, b_e, b_n, sigma_c=sig, sigma_b=sig + 4.0)
        improved = True
        iters = 0
        while improved and iters < 12:
            improved = False
            iters += 1
            for dth, ds, de, dn in [
                (step_th, 0, 0, 0), (-step_th, 0, 0, 0),
                (0, step_s, 0, 0), (0, -step_s, 0, 0),
                (0, 0, step_d, 0), (0, 0, -step_d, 0),
                (0, 0, 0, step_d), (0, 0, 0, -step_d),
            ]:
                ns = b_s * (1.0 + ds)
                if abs(ns / scale0 - 1.0) > 0.045:
                    continue
                v = eval_pose(b_th + dth, ns, b_e + de, b_n + dn, sigma_c=sig, sigma_b=sig + 4.0)
                if v[0] > best_sc + 1e-6:
                    best_sc, cs, rs, bs, itf = v
                    b_th += dth
                    b_s = ns
                    b_e += de
                    b_n += dn
                    improved = True

    # Build 3x2 px_to_utm affine matrix: [x_px, y_px, 1] @ M -> [e, n]
    th = np.radians(b_th)
    ct, st = np.cos(th), np.sin(th)
    # e = ct*s*(x-cx) - st*s*(cy-y) + e0 = (ct*s)*x + (st*s)*y + (e0 - ct*s*cx - st*s*cy)
    # n = st*s*(x-cx) + ct*s*(cy-y) + n0 = (st*s)*x + (-ct*s)*y + (n0 - st*s*cx + ct*s*cy)
    px_to_utm = [
        [float(ct * b_s), float(st * b_s)],
        [float(st * b_s), float(-ct * b_s)],
        [float(b_e - ct * b_s * cx - st * b_s * cy), float(b_n - st * b_s * cx + ct * b_s * cy)],
    ]
    final_px_per_ft = C.M_PER_FT / b_s
    # Median wall-to-reference distance (just diagnostic!)
    we, wn = _transform_pts(wall_pts, cx, cy, b_s, b_th, b_e, b_n)
    dc = _sample_dt(dt_comb, origin_e, origin_n, res, we, wn)
    p25_m = float(np.percentile(dc, 25))
    med_m = float(np.median(dc))
    rec = {
        "panel": panel,
        "map": C.PANELS[panel]["map"],
        "cx_px": cx,
        "cy_px": cy,
        "theta_deg": round(b_th, 4),
        "theta_seed_deg": theta0,
        "m_per_px": round(b_s, 6),
        "px_per_ft": round(final_px_per_ft, 5),
        "scale_ratio_vs_bar": round(b_s / scale0, 4),
        "e0": round(b_e, 2),
        "n0": round(b_n, 2),
        "score": round(best_sc, 4),
        "comb_score": round(cs, 4),
        "road_score": round(rs, 4),
        "bdy_score": round(bs, 4),
        "in_town_frac": round(itf, 4),
        "wall_p25_m": round(p25_m, 1),
        "wall_med_m": round(med_m, 1),
        "px_to_utm": px_to_utm,
    }
    print(
        f"panel_{panel:3s}: th={b_th:+6.2f}° (seed {theta0:+6.2f}°)  scale={b_s/scale0:.4f}x  "
        f"e={b_e:.0f} n={b_n:.0f}  score={best_sc:.3f} (comb={cs:.3f} road={rs:.3f} bdy={bs:.3f} in={itf:.3f})  "
        f"p25={p25_m:.1f}m",
        flush=True,
    )
    return rec


def plot_qa(georef: dict, grid):
    _, _, _, _, _, _, _, _, bdy, water_polys = grid
    minx, miny, maxx, maxy = bdy.bounds
    pad = 500.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 1600
    sc = W / (maxx - minx)
    H = int(round((maxy - miny) * sc))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_img(coords):
        a = np.asarray(coords, dtype=np.float64)[:, :2]
        return np.column_stack([(a[:, 0] - minx) * sc, H - (a[:, 1] - miny) * sc]).astype(np.int32)

    # Water polygons light blue
    for wp in water_polys:
        cv2.fillPoly(canvas, [to_img(wp.exterior.coords)], (245, 220, 190))

    # Each panel's parcels in distinct pastel tint
    rng = np.random.default_rng(7)
    colors = {p: tuple(int(x) for x in rng.integers(90, 225, size=3)) for p in C.ALL_PANELS}
    for panel in C.ALL_PANELS:
        if panel not in georef:
            continue
        M = np.array(georef[panel]["px_to_utm"], dtype=np.float64)
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"panel_{panel}.polys.json")))
        col = colors[panel]
        for poly in pdata["parcels"]:
            arr = np.asarray(poly["rings"][0], dtype=np.float64)
            utm = np.column_stack([arr, np.ones(len(arr))]) @ M
            pts = to_img(utm)
            cv2.polylines(canvas, [pts], True, col, 1)
        # Label panel centroid
        pc = np.array([[georef[panel]["e0"], georef[panel]["n0"]]])
        ic = to_img(pc)[0]
        cv2.putText(canvas, panel, (int(ic[0]) - 15, int(ic[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 3)
        cv2.putText(canvas, panel, (int(ic[0]) - 15, int(ic[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 1)

    # Overture roads in dark blue
    roads_fc = json.load(open(C.ROADS_GEO))
    for ft in roads_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        ls = list(g.geoms) if g.geom_type == "MultiLineString" else ([g] if g.geom_type == "LineString" else [])
        for l in ls:
            cv2.polylines(canvas, [to_img(l.coords)], False, (160, 40, 20), 1)

    # TIGER town boundary in red
    bpolys = list(bdy.geoms) if isinstance(bdy, MultiPolygon) else [bdy]
    for bp in bpolys:
        cv2.polylines(canvas, [to_img(bp.exterior.coords)], True, (0, 0, 220), 2)

    out = os.path.join(C.QA_DIR, "georef_full.png")
    cv2.imwrite(out, canvas)
    print(f"Wrote QA overlay: {out}", flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    panels = args or C.ALL_PANELS
    grid = build_reference_grid(res=8.0)
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    georef = json.load(open(out_path)) if (args and os.path.exists(out_path)) else {}
    for p in panels:
        georef[p] = _fit_panel(p, grid)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    plot_qa(georef, grid)


if __name__ == "__main__":
    main()
