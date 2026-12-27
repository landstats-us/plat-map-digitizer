"""Refine georeferencing for weak sheets (2,3,5,15,17,19,25,27) using Mexico-only roads/hydro
and render a unified North-up UTM mosaic of all 27 sheets vs TIGER 2024.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Polygon, box
import config as C
import geo_utils as G
from georef_sheets import INDEX_CENTERS_PX, sample_geom_pts, px_to_utm_arr, build_sheet_M_px_to_utm


def refine_one(sheet: str, bdy, edges_mex, tf_idx, na_dict, cur_info: dict):
    info = C.SHEETS[sheet]
    scale_ft = info["scale_ft_per_in"]
    dpi = C.RENDER_DPI_RURAL if int(sheet) <= 9 else C.RENDER_DPI_URBAN
    nom_m_per_px = (scale_ft * C.M_PER_FT) / dpi
    nom_px_per_m = 1.0 / nom_m_per_px

    im_full = cv2.imread(os.path.join(C.RENDERS_DIR, f"s{int(sheet):02d}.png"), cv2.IMREAD_GRAYSCALE)
    Hf, Wf = im_full.shape
    ds = 4 if int(sheet) <= 9 else 5
    im = cv2.resize(im_full, (Wf // ds, Hf // ds), interpolation=cv2.INTER_AREA)
    H, W = im.shape
    px_per_m_nom = nom_px_per_m / ds
    m_per_px_nom = 1.0 / px_per_m_nom

    mask = np.ones((H, W), dtype=np.uint8)
    mask[:int(H * 0.04), :] = 0
    mask[-int(H * 0.04):, :] = 0
    mask[:, :int(W * 0.04)] = 0
    mask[:, -int(W * 0.04):] = 0
    mask[int(H * 0.88):, :] = 0
    mask[:int(H * 0.28), :int(W * 0.14)] = 0

    ink = ((im < 200) & (mask > 0)).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(ink)
    ink_clean = np.zeros_like(ink)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 6:
            ink_clean[lbls == i] = 1
    dist = np.minimum(cv2.distanceTransform(1 - ink_clean, cv2.DIST_L2, 3), 120.0).astype(np.float32)

    M_idx = tf_idx["affine"]["M_px_to_utm"]
    ref_x, ref_y = px_to_utm_arr(*INDEX_CENTERS_PX[sheet], M_idx)
    ref_utm = np.array([ref_x, ref_y])

    half_w_m = W * m_per_px_nom * 0.5
    half_h_m = H * m_per_px_nom * 0.5
    # Generous clip around index center, BUT STRICTLY inside Mexico boundary (+ 20m)!
    bdy_pad = bdy.buffer(25.0)
    clip_box = box(ref_x - half_w_m * 1.9, ref_y - half_h_m * 1.9,
                   ref_x + half_w_m * 1.9, ref_y + half_h_m * 1.9)
    step_m = 20.0 if scale_ft == 500 else (6.0 if scale_ft == 100 else 10.0)

    bdy_pts = sample_geom_pts(bdy.intersection(clip_box), step_m=step_m)
    road_pts = []
    hydro_pts = []
    for props, g in edges_mex:
        if not g.intersects(clip_box):
            continue
        gc = g.intersection(clip_box).intersection(bdy_pad)
        if gc.is_empty:
            continue
        if props.get("roadflg") == "Y":
            road_pts.extend(sample_geom_pts(gc, step_m=step_m))
        if props.get("hydroflg") == "Y":
            hydro_pts.extend(sample_geom_pts(gc, step_m=step_m))

    bdy_arr = np.array(bdy_pts, dtype=np.float64) if bdy_pts else np.zeros((0, 2))
    road_arr = np.array(road_pts, dtype=np.float64) if road_pts else np.zeros((0, 2))
    hydro_arr = np.array(hydro_pts, dtype=np.float64) if hydro_pts else np.zeros((0, 2))

    # Build weighted point set
    pts_l, w_l = [], []
    if len(bdy_arr):
        pts_l.append(bdy_arr); w_l.append(np.full(len(bdy_arr), 3.0))
    if len(road_arr):
        pts_l.append(road_arr); w_l.append(np.full(len(road_arr), 2.0))
    if len(hydro_arr):
        pts_l.append(hydro_arr); w_l.append(np.full(len(hydro_arr), 1.5))
    all_pts = np.vstack(pts_l)
    all_w = np.concatenate(w_l)

    na = na_dict.get(sheet)
    if na is not None and 27.0 <= na <= 40.0:
        deg_lo, deg_hi = na - 2.0, na + 2.0
    else:
        deg_lo, deg_hi = 29.0, 38.0

    # Key trick: use **Huber/truncated Chamfer** with **density of inliers inside ink**:
    # Maximize sum_i w_i * exp(-d_i^2 / (2*sigma^2)) over points that land in-frame!
    # That COMPLETELY eliminates the bug where unmapped side streets drag a sheet off the main road/river!
    def utm_to_px(pts, sc, deg, cx, cy):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        dx = (pts[:, 0] - ref_x) * sc
        dy = (pts[:, 1] - ref_y) * sc
        return c * dx + s * dy + cx, s * dx - c * dy + cy

    stride = max(1, len(all_pts) // 450)
    sw_pts = all_pts[::stride]
    sw_w = all_w[::stride]
    dx0 = (sw_pts[:, 0] - ref_x) * px_per_m_nom
    dy0 = (sw_pts[:, 1] - ref_y) * px_per_m_nom
    sigma1 = 10.0 if scale_ft == 500 else 12.0
    inv2s2_1 = 0.5 / (sigma1 * sigma1)

    best = (-1.0, (px_per_m_nom, cur_info["deg"], cur_info["cx_full"] / ds, cur_info["cy_full"] / ds))
    xs_grid = np.linspace(W * 0.12, W * 0.88, 17)
    ys_grid = np.linspace(H * 0.10, H * 0.80, 15)
    for deg in np.linspace(deg_lo, deg_hi, 7):
        rad = math.radians(float(deg))
        c, s = math.cos(rad), math.sin(rad)
        ru = c * dx0 + s * dy0
        rv = s * dx0 - c * dy0
        for cx in xs_grid:
            ui = np.rint(ru + cx).astype(np.int32)
            vx = (ui >= int(W * 0.04)) & (ui < int(W * 0.96))
            for cy in ys_grid:
                vi = np.rint(rv + cy).astype(np.int32)
                ok = vx & (vi >= int(H * 0.04)) & (vi < int(H * 0.88))
                if ok.sum() < 20:
                    continue
                d = dist[vi[ok], ui[ok]]
                sc_val = float(np.sum(sw_w[ok] * np.exp(-d * d * inv2s2_1)))
                if sc_val > best[0]:
                    best = (sc_val, (px_per_m_nom, float(deg), float(cx), float(cy)))

    # Refine with tighter sigma (4.0 ds px!) via Nelder-Mead
    def neg_gauss(params, sigma):
        sc, deg, cx, cy = params
        if not (0.98 * px_per_m_nom <= sc <= 1.02 * px_per_m_nom):
            return 0.0
        if not (deg_lo <= deg <= deg_hi):
            return 0.0
        u, v = utm_to_px(all_pts, sc, deg, cx, cy)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        ok = (ui >= int(W * 0.04)) & (ui < int(W * 0.96)) & (vi >= int(H * 0.04)) & (vi < int(H * 0.88))
        if ok.sum() < 20:
            return 0.0
        d = dist[vi[ok], ui[ok]]
        return -float(np.sum(all_w[ok] * np.exp(-d * d / (2.0 * sigma * sigma))))

    r1 = minimize(lambda p: neg_gauss(p, 8.0), best[1], method="Nelder-Mead", options={"maxiter": 600})
    r2 = minimize(lambda p: neg_gauss(p, 3.5), r1.x, method="Nelder-Mead", options={"maxiter": 600})
    sc_f, deg_f, cx_f, cy_f = [float(v) for v in r2.x]
    sc_full, cx_full, cy_full = sc_f * ds, cx_f * ds, cy_f * ds
    m_per_px_full = 1.0 / sc_full
    M_full = build_sheet_M_px_to_utm(sc_full, deg_f, cx_full, cy_full, ref_utm)

    stats_cls = {}
    for cls_name, arr in [("boundary", bdy_arr), ("roads", road_arr), ("hydro", hydro_arr)]:
        if len(arr):
            u, v = utm_to_px(arr, sc_f, deg_f, cx_f, cy_f)
            ui = np.rint(u).astype(np.int32)
            vi = np.rint(v).astype(np.int32)
            ok = (ui >= int(W * 0.04)) & (ui < int(W * 0.96)) & (vi >= int(H * 0.04)) & (vi < int(H * 0.88))
            if ok.any():
                dm = dist[vi[ok], ui[ok]] * (m_per_px_full * ds)
                stats_cls[cls_name] = {
                    "n": int(ok.sum()),
                    "med_m": round(float(np.median(dm)), 1),
                    "p90_m": round(float(np.percentile(dm, 90)), 1),
                }

    out = dict(cur_info)
    out.update({
        "m_per_px": round(m_per_px_full, 6),
        "px_per_m": round(sc_full, 6),
        "scale_ratio_vs_nom": round(sc_full / nom_px_per_m, 4),
        "deg": round(deg_f, 3),
        "cx_full": round(cx_full, 2),
        "cy_full": round(cy_full, 2),
        "M_px_to_utm": M_full,
        "score_gauss": round(float(-r2.fun), 1),
        "residuals": stats_cls,
    })
    print(f"REFINED s{int(sheet):02d} ({scale_ft:3d}'/in): deg={deg_f:6.2f} (na={na}) sc_mul={sc_full/nom_px_per_m:.4f}  {stats_cls}")
    return out


def render_qa_and_mosaic(results: dict, bdy, edges):
    # 1. Re-render 6x5 per-sheet TIGER overlay grid
    tw, th = 420, 356
    cols, rows = 6, 5
    grid = np.full((rows * th, cols * tw, 3), 240, dtype=np.uint8)

    bdy_pts = np.array(sample_geom_pts(bdy, step_m=10.0), dtype=np.float64)
    road_pts = np.array([p for pr, g in edges if pr.get("roadflg") == "Y" for p in sample_geom_pts(g, 8.0)], dtype=np.float64)
    hydro_pts = np.array([p for pr, g in edges if pr.get("hydroflg") == "Y" for p in sample_geom_pts(g, 10.0)], dtype=np.float64)

    for i, s in enumerate(C.ALL_SHEETS):
        info = results[s]
        M = np.array(info["M_px_to_utm"], dtype=np.float64)
        A_inv = np.linalg.inv(M[:, :2])
        t = M[:, 2]
        im_full = cv2.imread(os.path.join(C.RENDERS_DIR, f"s{int(s):02d}.png"), cv2.IMREAD_GRAYSCALE)
        Hf, Wf = im_full.shape
        ds = 4 if int(s) <= 9 else 5
        im = cv2.resize(im_full, (Wf // ds, Hf // ds), interpolation=cv2.INTER_AREA)
        H, W = im.shape
        vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        for arr, col, rad in [(bdy_pts, (0, 0, 255), 3), (road_pts, (255, 80, 0), 2), (hydro_pts, (0, 170, 0), 2)]:
            uv = ((arr - t) @ A_inv.T) / ds
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            for x, y in np.rint(uv[ok]).astype(np.int32):
                cv2.circle(vis, (int(x), int(y)), rad, col, -1)
        thumb = cv2.resize(vis, (420, 336), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        grid[r * th + 20:r * th + 20 + 336, c * tw:c * tw + 420] = thumb
        mr = info["residuals"].get("roads", {}).get("med_m", "-")
        mb = info["residuals"].get("boundary", {}).get("med_m", "-")
        cv2.putText(grid, f"s{int(s):02d} {info['scale_ft_per_in']}' deg={info['deg']:.1f} r={mr}m b={mb}m",
                    (c * tw + 4, r * th + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_mosaic_check.png"), grid)

    # 2. North-up UTM footprints of all 27 sheets' ink!
    bx0, by0, bx1, by1 = bdy.bounds
    pad = 400.0
    res = 8.0  # m/px
    MW = int(math.ceil((bx1 - bx0 + 2 * pad) / res))
    MH = int(math.ceil((by1 - by0 + 2 * pad) / res))
    canvas = np.full((MH, MW, 3), 255, dtype=np.uint8)

    def to_mpx(xy):
        return (int(round((xy[0] - (bx0 - pad)) / res)), int(round(((by1 + pad) - xy[1]) / res)))

    # Stamp ink from rural sheets (1..9) in light gray, urban (10..27) in darker blue-gray
    for s in C.ALL_SHEETS:
        info = results[s]
        M = np.array(info["M_px_to_utm"], dtype=np.float64)
        im_full = cv2.imread(os.path.join(C.RENDERS_DIR, f"s{int(s):02d}.png"), cv2.IMREAD_GRAYSCALE)
        Hf, Wf = im_full.shape
        ds = 6 if int(s) <= 9 else 10
        im = cv2.resize(im_full, (Wf // ds, Hf // ds), interpolation=cv2.INTER_AREA)
        H, W = im.shape
        mask = np.ones((H, W), dtype=np.uint8)
        mask[:int(H * 0.03), :] = 0; mask[-int(H * 0.03):, :] = 0
        mask[:, :int(W * 0.03)] = 0; mask[:, -int(W * 0.03):] = 0
        mask[int(H * 0.89):, :] = 0; mask[:int(H * 0.27), :int(W * 0.13)] = 0
        ys, xs = np.where((im < 180) & (mask > 0))
        if len(xs) == 0:
            continue
        uf, vf = xs * ds, ys * ds
        X = M[0, 0] * uf + M[0, 1] * vf + M[0, 2]
        Y = M[1, 0] * uf + M[1, 1] * vf + M[1, 2]
        mx = np.rint((X - (bx0 - pad)) / res).astype(np.int32)
        my = np.rint(((by1 + pad) - Y) / res).astype(np.int32)
        ok = (mx >= 0) & (mx < MW) & (my >= 0) & (my < MH)
        col = (60, 60, 60) if int(s) <= 9 else (180, 70, 0)
        canvas[my[ok], mx[ok]] = col
        # Sheet label at centroid
        cx_m, cy_m = int(np.median(mx[ok])), int(np.median(my[ok]))
        cv2.putText(canvas, s, (cx_m - 8, cy_m + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 0), 2)

    # Draw TIGER boundary in red
    pts_b = np.array([to_mpx(xy) for xy in bdy.exterior.coords], dtype=np.int32)
    cv2.polylines(canvas, [pts_b], True, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "mosaic_utm_all27.png"), canvas)
    print("Saved qa/mexico/georef_mosaic_check.png and qa/mexico/mosaic_utm_all27.png")


def main():
    results = json.load(open(C.GEOREF_JSON))
    tf_idx = json.load(open(os.path.join(C.WORK_DIR, "basemap_transform.json")))
    na_dict = json.load(open(os.path.join(C.WORK_DIR, "north_arrows.json")))
    bdy = G.load_cousub_utm()
    edges = G.load_geojson_geoms_utm(os.path.join(C.REF_DIR, "mexico_edges.geojson"))
    edges_mex = [(p, g) for p, g in edges if g.intersects(bdy.buffer(25.0))]

    to_refine = ["2", "3", "5", "15", "17", "19", "25", "27"]
    for s in to_refine:
        results[s] = refine_one(s, bdy, edges_mex, tf_idx, na_dict, results[s])
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(results, f, indent=2)
    render_qa_and_mosaic(results, bdy, edges)


if __name__ == "__main__":
    main()
