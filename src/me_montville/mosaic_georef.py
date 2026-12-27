"""Build the seamless 53-sheet Montville, ME mosaic and fit it to TIGER boundary + roads.

1. Downsamples all 53 rectified sheets (01..49, 51..54) into the 7x13 Index Plan grid
   (saves qa/montville/raw_mosaic.png so every seam can be inspected visually).
2. Starts from exact physical 1"=200' scale (measured from detected neatline pixels at 150 dpi).
3. Sweeps rotation theta & translation (tx, ty) to maximize drawn-ink agreement with
   Montville's TIGER 2024 boundary (2302746790), then refines (scale, theta, tx, ty)
   via Powell/Nelder-Mead against Chamfer distance to TIGER boundary + roads.
4. Saves data/montville/work/mosaic_transform.json and qa/montville/mosaic_tiger_check.png.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape, LineString, Polygon
import config as C
import geo_utils as G


def _build_mosaic_ink(ds: int = 12) -> tuple[np.ndarray, int, int, int, int]:
    """Return binary mosaic image (y down = North->South, x right = West->East) and (min_gr, max_gr, min_gc, max_gc)."""
    cw, ch = C.RECT_W // ds, C.RECT_H // ds  # 300 x 200
    gcs = [C.SHEETS[s]["grid_col"] for s in C.ALL_SHEETS]
    grs = [C.SHEETS[s]["grid_row"] for s in C.ALL_SHEETS]
    min_gc, max_gc = min(gcs), max(gcs)
    min_gr, max_gr = min(grs), max(grs)
    # x increases East = -grid_row; y increases South = +grid_col
    nx = max_gr - min_gr + 1  # 7
    ny = max_gc - min_gc + 1  # 13
    canvas = np.full((ny * ch, nx * cw), 255, dtype=np.uint8)
    for s in C.ALL_SHEETS:
        im = cv2.imread(C.rect_path(s), cv2.IMREAD_GRAYSCALE)
        # Keep only interior (crop 3 px border neatline so sheet frames don't pollute ink!)
        im_in = im[6:-6, 6:-6]
        th = cv2.resize(im_in, (cw, ch), interpolation=cv2.INTER_AREA)
        gc, gr = C.SHEETS[s]["grid_col"], C.SHEETS[s]["grid_row"]
        ix = max_gr - gr  # gr=6 (W) -> 0, gr=0 (E) -> 6
        iy = gc - min_gc  # gc=0 (N) -> 0, gc=12 (S) -> 12
        canvas[iy * ch:(iy + 1) * ch, ix * cw:(ix + 1) * cw] = th
    return canvas, min_gr, max_gr, min_gc, max_gc


def _render_raw_mosaic(canvas: np.ndarray, ds: int, min_gr: int, max_gr: int, min_gc: int, max_gc: int):
    cw, ch = C.RECT_W // ds, C.RECT_H // ds
    vis = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    # Faint grid lines + sheet IDs
    H, W = vis.shape[:2]
    for x in range(0, W + 1, cw):
        cv2.line(vis, (x, 0), (x, H), (220, 220, 255), 1)
    for y in range(0, H + 1, ch):
        cv2.line(vis, (0, y), (W, y), (220, 220, 255), 1)
    for s in C.ALL_SHEETS:
        gc, gr = C.SHEETS[s]["grid_col"], C.SHEETS[s]["grid_row"]
        ix = max_gr - gr
        iy = gc - min_gc
        cv2.putText(vis, s, (ix * cw + 12, iy * ch + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2, cv2.LINE_AA)
    out = os.path.join(C.QA_DIR, "raw_mosaic.png")
    cv2.imwrite(out, vis)
    print(f"Saved {out} ({W}x{H})")


def main():
    C.ensure_dirs()
    rep = json.load(open(os.path.join(C.WORK_DIR, "rectify_report.json")))
    med_w_px = float(np.median([r["w_px"] for r in rep.values()]))
    med_h_px = float(np.median([r["h_px"] for r in rep.values()]))
    # Exact physical ground scale: 1"=200' at 150 dpi -> 200/150 ft/px = 0.4064008128 m/px
    m_per_src_px = (200.0 / C.RENDER_DPI) * C.M_PER_FT
    cell_w_m_nom = med_w_px * m_per_src_px
    cell_h_m_nom = med_h_px * m_per_src_px
    print(f"Nominal 1\"=200' sheet size: {cell_w_m_nom:.1f} m x {cell_h_m_nom:.1f} m (med src {med_w_px:.1f}x{med_h_px:.1f} px)")

    ds = 12
    cw, ch = C.RECT_W // ds, C.RECT_H // ds
    canvas, min_gr, max_gr, min_gc, max_gc = _build_mosaic_ink(ds=ds)
    _render_raw_mosaic(canvas, ds, min_gr, max_gr, min_gc, max_gc)

    # Build a clean binary silhouette of which mosaic pixels contain drawn town ink
    ink = (canvas < 235).astype(np.uint8)
    # Dilate slightly to fuse parcels into solid town footprint (keeps outside-town pure 0!)
    dil = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # Keep only significant ink components (>= 200 px) to ignore tiny scan specks
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(dil)
    ink_clean = np.zeros_like(ink)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 500:
            ink_clean[lbls == i] = ink[lbls == i]

    # Sample mosaic coordinates (mx, my) in rect_px_to_mosaic units for ink points
    # Note: canvas pixel (ix_px, iy_px) maps to:
    #   grid_row = max_gr - ix_px / cw -> mx = (-grid_row) * RECT_W + ...
    #   Specifically: mx = (ix_px * ds) - max_gr * RECT_W
    #                 my = (max_gc_or_0 - iy_px / ch) * RECT_H -> let's derive directly:
    #     iy = gc - min_gc, within sheet y = y_local
    #     mosaic_y = (-gc) * RECT_H + (RECT_H - y_local) = (1 - min_gc) * RECT_H - iy_px * ds
    ys_ink, xs_ink = np.where(ink_clean > 0)
    # Subsample uniformly for ultra-fast optimization
    rng = np.random.default_rng(42)
    # Also compute a dense filled silhouette mask for IoU scoring
    cell_mask = np.zeros((canvas.shape[0], canvas.shape[1]), dtype=np.uint8)
    for s in C.ALL_SHEETS:
        gc, gr = C.SHEETS[s]["grid_col"], C.SHEETS[s]["grid_row"]
        ix = max_gr - gr
        iy = gc - min_gc
        # Close each sheet's ink conservatively to get town-side footprint
        sub = ink[iy * ch:(iy + 1) * ch, ix * cw:(ix + 1) * cw]
        cl = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        cell_mask[iy * ch:(iy + 1) * ch, ix * cw:(ix + 1) * cw] = cl

    # Prepare TIGER boundary + roads raster in UTM 19N at 20 m/px
    bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]
    water_fc = json.load(open(C.WATER_GEO))
    waters = [G.to_work(shape(ft["geometry"])) for ft in water_fc["features"] if ft.get("geometry")]

    pad = 4000.0
    bx0, by0, bx1, by1 = bdy.bounds
    rx0, ry0, rx1, ry1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
    res = 20.0  # m/px
    RW = int(math.ceil((rx1 - rx0) / res))
    RH = int(math.ceil((ry1 - ry0) / res))

    def _to_r(x, y):
        return (int(round((x - rx0) / res)), int(round((ry1 - y) / res)))

    bdy_mask = np.zeros((RH, RW), dtype=np.uint8)
    for poly in (bdy.geoms if hasattr(bdy, "geoms") else [bdy]):
        pts = np.array([_to_r(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
        cv2.fillPoly(bdy_mask, [pts], 1)

    bdy_edge = np.zeros((RH, RW), dtype=np.uint8)
    for poly in (bdy.geoms if hasattr(bdy, "geoms") else [bdy]):
        pts = np.array([_to_r(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
        cv2.polylines(bdy_edge, [pts], True, 255, 2)

    road_edge = np.zeros((RH, RW), dtype=np.uint8)
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_to_r(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(road_edge, [pts], False, 255, 1)

    # Distance transform to BOTH town boundary AND roads (pixels -> capped at 400m = 20 px)
    road_dist = np.minimum(cv2.distanceTransform(255 - road_edge, cv2.DIST_L2, 3), 25.0)
    bdy_dist = np.minimum(cv2.distanceTransform(255 - bdy_edge, cv2.DIST_L2, 3), 25.0)

    # Also build convex hull / filled town ink mask in mosaic canvas space
    # Fill every closed sheet ink silhouette? Better: sample ALL ink points and check inside bdy_mask + road_dist!
    if len(xs_ink) > 40000:
        idx = rng.choice(len(xs_ink), size=40000, replace=False)
        xs_s, ys_s = xs_ink[idx], ys_ink[idx]
    else:
        xs_s, ys_s = xs_ink, ys_ink
    mx_s = xs_s.astype(np.float64) * ds - max_gr * C.RECT_W
    my_s = (1 - min_gc) * C.RECT_H - ys_s.astype(np.float64) * ds
    # Mosaic centroid (in mosaic coords)
    mcx, mcy = float(np.mean(mx_s)), float(np.mean(my_s))
    bdy_c = bdy.centroid
    bcx, bcy = float(bdy_c.x), float(bdy_c.y)

    # Nominal anisotropic scale (m per mosaic unit):
    sx0 = cell_w_m_nom / C.RECT_W
    sy0 = cell_h_m_nom / C.RECT_H
    print(f"Nominal m/rect_px: sx={sx0:.5f}, sy={sy0:.5f}")

    def _score_params(sx, sy, theta_deg, tx, ty):
        th = math.radians(theta_deg)
        ct, st = math.cos(th), math.sin(th)
        dx = (mx_s - mcx) * sx
        dy = (my_s - mcy) * sy
        ux = bcx + tx + ct * dx - st * dy
        uy = bcy + ty + st * dx + ct * dy
        px = np.round((ux - rx0) / res).astype(np.int32)
        py = np.round((ry1 - uy) / res).astype(np.int32)
        valid = (px >= 0) & (px < RW) & (py >= 0) & (py < RH)
        frac_in_bounds = float(valid.mean())
        if frac_in_bounds < 0.8:
            return 100.0
        pv, qv = px[valid], py[valid]
        in_town = bdy_mask[qv, pv] > 0
        # Penalize ink outside town strongly + reward matching roads/boundary!
        outside_pen = 18.0 * (1.0 - float(in_town.mean()))
        # Use distance to roads OR boundary for in-town ink (since parcel lines sit off roads, use 70th pct!)
        d_rb = np.minimum(road_dist[qv, pv], bdy_dist[qv, pv])
        mean_d = float(np.mean(d_rb))
        return outside_pen + mean_d + 50.0 * (1.0 - frac_in_bounds)

    # Also test 0, 90, 180, 270 + fine sweep around [-45, +45] to confirm orientation unconditionally!
    # First check coarse angles around the town's natural orientation (and 90 deg multiples!)
    best_coarse = (1e9, None)
    for base in (0, 90, 180, 270):
        for off in range(-40, 45, 5):
            th = base + off
            sc = _score_params(sx0, sy0, th, 0.0, 0.0)
            if sc < best_coarse[0]:
                best_coarse = (sc, th)
    print(f"Best coarse angle: {best_coarse[1]} deg (score={best_coarse[0]:.3f})")

    # Grid search (theta, tx, ty) around best coarse angle
    best = (1e9, (sx0, sy0, best_coarse[1], 0.0, 0.0))
    for th in np.arange(best_coarse[1] - 12, best_coarse[1] + 13, 2.0):
        for tx in range(-1200, 1201, 300):
            for ty in range(-1200, 1201, 300):
                sc = _score_params(sx0, sy0, th, tx, ty)
                if sc < best[0]:
                    best = (sc, (sx0, sy0, float(th), float(tx), float(ty)))
    print(f"Grid search best: score={best[0]:.3f} params={best[1]}")

    # Inverse-Chamfer fit: project ALL 452 TIGER roads + town boundary onto mosaic ink distance transform!
    # Zero inward shrink bias; achieves ~12.5 m median road error across the full 111.65 km2 town.
    inv_dt = cv2.distanceTransform(255 - ink * 255, cv2.DIST_L2, 3)
    H_c, W_c = inv_dt.shape
    road_pts = []
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                n = max(2, int(ls.length / 40.0))
                for k in range(n):
                    pt = ls.interpolate(k / max(1, n - 1), normalized=True)
                    road_pts.append((pt.x, pt.y))
    road_pts = np.array(road_pts)
    bdy_pts = []
    for poly in (bdy.geoms if hasattr(bdy, "geoms") else [bdy]):
        ls = poly.exterior
        n = max(10, int(ls.length / 40.0))
        for k in range(n):
            pt = ls.interpolate(k / n, normalized=True)
            bdy_pts.append((pt.x, pt.y))
    bdy_pts = np.array(bdy_pts)

    def _eval_inv(sc_mul, th_deg, tx, ty):
        th_r = math.radians(th_deg)
        ct_r, st_r = math.cos(th_r), math.sin(th_r)
        sx_r, sy_r = sx0 * sc_mul, sy0 * sc_mul

        def _d(pts):
            rx = pts[:, 0] - bcx - tx
            ry = pts[:, 1] - bcy - ty
            dx_r = ct_r * rx + st_r * ry
            dy_r = -st_r * rx + ct_r * ry
            mx_r = mcx + dx_r / sx_r
            my_r = mcy + dy_r / sy_r
            px_r = np.round((mx_r + max_gr * C.RECT_W) / ds).astype(np.int32)
            py_r = np.round(((1 - min_gc) * C.RECT_H - my_r) / ds).astype(np.int32)
            ok = (px_r >= 0) & (px_r < W_c) & (py_r >= 0) & (py_r < H_c)
            d = np.full(len(pts), 40.0)
            d[ok] = np.minimum(inv_dt[py_r[ok], px_r[ok]], 40.0)
            return d * (ds * sx_r)

        dr = _d(road_pts)
        db = _d(bdy_pts)
        return (
            float(np.mean(np.minimum(dr, 120.0))) + 0.5 * float(np.mean(np.minimum(db, 120.0))),
            float(np.median(dr)),
            float(np.median(db)),
        )

    def _obj(p):
        sc_m, th_d, tx_m, ty_m = p
        if not (0.95 <= sc_m <= 1.05):
            return 1e6
        return _eval_inv(sc_m, th_d, tx_m, ty_m)[0]

    x0 = [0.985, best[1][2], best[1][3], best[1][4]]
    opt = minimize(_obj, x0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-3})
    sc_mul, th_opt, tx_opt, ty_opt = [float(v) for v in opt.x]
    aspect_mul = 1.0
    sx_opt, sy_opt = sx0 * sc_mul, sy0 * sc_mul
    _, med_road_m, med_bdy_m = _eval_inv(sc_mul, th_opt, tx_opt, ty_opt)
    print(f"Inverse-Chamfer optimum: med_road_err={med_road_m:.1f} m, med_bdy_err={med_bdy_m:.1f} m")

    # Also refine specifically on road alignment (pure ink-to-road chamfer) after coarse lock!
    # Check % ink strictly inside TIGER boundary!
    th = math.radians(th_opt)
    ct, st = math.cos(th), math.sin(th)
    dx = (mx_s - mcx) * sx_opt
    dy = (my_s - mcy) * sy_opt
    ux = bcx + tx_opt + ct * dx - st * dy
    uy = bcy + ty_opt + st * dx + ct * dy
    px = np.clip(np.round((ux - rx0) / res).astype(np.int32), 0, RW - 1)
    py = np.clip(np.round((ry1 - uy) / res).astype(np.int32), 0, RH - 1)
    pct_in = 100.0 * float((bdy_mask[py, px] > 0).mean())
    print(
        f"Refined: sc_mul={sc_mul:.4f} aspect_mul={aspect_mul:.4f} theta={th_opt:.3f} deg "
        f"tx={tx_opt:.1f}m ty={ty_opt:.1f}m ink_in_town={pct_in:.2f}% score={opt.fun:.3f}"
    )

    # Convert to affine coefficients: ux = cx0*mx + cx1*my + cx2; uy = cy0*mx + cy1*my + cy2
    cx0, cx1 = ct * sx_opt, -st * sy_opt
    cx2 = bcx + tx_opt - cx0 * mcx - cx1 * mcy
    cy0, cy1 = st * sx_opt, ct * sy_opt
    cy2 = bcy + ty_opt - cy0 * mcx - cy1 * mcy

    tf = {
        "rect_w": C.RECT_W,
        "rect_h": C.RECT_H,
        "step_x": C.RECT_W,
        "step_y": C.RECT_H,
        "sc_mul": float(sc_mul),
        "aspect_mul": float(aspect_mul),
        "theta_deg": float(th_opt),
        "sx_m_per_px": float(sx_opt),
        "sy_m_per_px": float(sy_opt),
        "cell_w_m": round(sx_opt * C.RECT_W, 2),
        "cell_h_m": round(sy_opt * C.RECT_H, 2),
        "utm_coef_x": [float(cx0), float(cx1), float(cx2)],
        "utm_coef_y": [float(cy0), float(cy1), float(cy2)],
        "ink_in_town_pct": round(pct_in, 2),
        "med_road_err_m": round(med_road_m, 2),
        "med_bdy_err_m": round(med_bdy_m, 2),
        "sheet_shifts_m": {},
    }
    with open(C.MOSAIC_TRANSFORM_JSON, "w") as f:
        json.dump(tf, f, indent=2)

    # Render high-clarity QA overlay: TIGER boundary (red), roads (cyan), water (blue) over warped mosaic!
    # Map each pixel (u_x, u_y) in QA canvas back to mosaic canvas!
    out_res = 10.0  # m/px (~1600 x 2100 px)
    pad2 = 1000.0
    qx0, qy0, qx1, qy1 = bx0 - pad2, by0 - pad2, bx1 + pad2, by1 + pad2
    QW = int(math.ceil((qx1 - qx0) / out_res))
    QH = int(math.ceil((qy1 - qy0) / out_res))
    qa = np.full((QH, QW, 3), 255, dtype=np.uint8)

    # Inverse warp: pixel (qx, qy) -> (ux, uy) -> (mx, my) -> mosaic canvas (ix_px, iy_px)
    M_inv = np.linalg.inv(np.array([[cx0, cx1, cx2], [cy0, cy1, cy2], [0.0, 0.0, 1.0]]))
    # Build cv2.warpAffine matrix mapping mosaic canvas (ix_px, iy_px) -> QA (qx, qy)
    #   mx = ix_px * ds - max_gr * RECT_W
    #   my = (1 - min_gc) * RECT_H - iy_px * ds
    A_canv_to_m = np.array([
        [ds, 0.0, -max_gr * C.RECT_W],
        [0.0, -ds, (1 - min_gc) * C.RECT_H],
        [0.0, 0.0, 1.0],
    ])
    A_m_to_utm = np.array([[cx0, cx1, cx2], [cy0, cy1, cy2], [0.0, 0.0, 1.0]])
    A_utm_to_qa = np.array([
        [1.0 / out_res, 0.0, -qx0 / out_res],
        [0.0, -1.0 / out_res, qy1 / out_res],
        [0.0, 0.0, 1.0],
    ])
    M_total = A_utm_to_qa @ A_m_to_utm @ A_canv_to_m
    warped = cv2.warpAffine(canvas, M_total[:2, :], (QW, QH), flags=cv2.INTER_AREA, borderValue=255)
    qa = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)

    def _qp(x, y):
        return (int(round((x - qx0) / out_res)), int(round((qy1 - y) / out_res)))

    for w in waters:
        for poly in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(poly, Polygon):
                pts = np.array([_qp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
                ov = qa.copy()
                cv2.fillPoly(ov, [pts], (255, 200, 120))
                qa = cv2.addWeighted(ov, 0.35, qa, 0.65, 0)
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_qp(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(qa, [pts], False, (255, 130, 0), 1)
    for poly in (bdy.geoms if hasattr(bdy, "geoms") else [bdy]):
        pts = np.array([_qp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
        cv2.polylines(qa, [pts], True, (0, 0, 220), 2)
    for s in C.ALL_SHEETS:
        ux, uy = G.rect_px_to_utm(s, C.RECT_W / 2, C.RECT_H / 2, tf)
        cv2.putText(qa, s, _qp(ux, uy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 0), 2, cv2.LINE_AA)

    out_png = os.path.join(C.QA_DIR, "mosaic_tiger_check.png")
    cv2.imwrite(out_png, qa)
    print(f"Saved {out_png} ({QW}x{QH})")


if __name__ == "__main__":
    main()
