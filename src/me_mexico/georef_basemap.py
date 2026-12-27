"""Georeference Mexico, ME basemap.png (and identical-frame index.png) to TIGER 2024.

Fits a 4-DOF similarity (and checks 6-DOF affine residual) mapping index/basemap pixel
coords (x, y) to NAD83 / UTM 19N (EPSG:26919) via inverse-Chamfer alignment of TIGER
town boundary + roads + hydro onto the basemap ink distance transform.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, MultiPolygon
import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    bm_path = os.path.join(C.RENDERS_DIR, "basemap.png")
    idx_path = os.path.join(C.RENDERS_DIR, "index.png")
    bm = cv2.imread(bm_path, cv2.IMREAD_GRAYSCALE)
    H, W = bm.shape
    print(f"Basemap shape: {W}x{H}")

    # Mask out title block (bottom-right), north arrow (top-left), and legend/outer frame
    mask = np.ones((H, W), dtype=np.uint8)
    mask[:30, :] = 0
    mask[-30:, :] = 0
    mask[:, :30] = 0
    mask[:, -30:] = 0
    mask[int(H * 0.72):, int(W * 0.70):] = 0   # title / scale bar / CAI logo
    mask[:int(H * 0.25), :int(W * 0.22)] = 0   # north arrow

    ink = ((bm < 180) & (mask > 0)).astype(np.uint8)
    # Remove tiny specks/text by keeping only components >= 80 px? No, keep >= 15 so roads stay intact
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(ink)
    ink_clean = np.zeros_like(ink)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            ink_clean[lbls == i] = 1
    # Also compute a thicker map-region mask from largest component (town boundary + river network)
    ys_i, xs_i = np.where(ink_clean > 0)
    # Estimate map centroid in pixels
    img_cx, img_cy = float(np.median(xs_i)), float(np.median(ys_i))
    img_span_x = float(np.percentile(xs_i, 99) - np.percentile(xs_i, 1))
    img_span_y = float(np.percentile(ys_i, 99) - np.percentile(ys_i, 1))
    print(f"Ink pixels: {len(xs_i)}, median=({img_cx:.1f},{img_cy:.1f}), span=({img_span_x:.0f}x{img_span_y:.0f})")

    # Build distance transform in basemap pixel space (capped at 120 px)
    dist_bm = np.minimum(cv2.distanceTransform(1 - ink_clean, cv2.DIST_L2, 3), 120.0).astype(np.float32)

    # Load TIGER town boundary + roads + hydro in UTM 19N
    bdy = G.load_cousub_utm()
    edges = G.load_geojson_geoms_utm(C.ROADS_GEO if os.path.exists(C.ROADS_GEO) else os.path.join(C.REF_DIR, "mexico_edges.geojson"))

    def sample_geom_pts(geom, step_m=40.0):
        pts = []
        if isinstance(geom, LineString):
            L = geom.length
            n = max(2, int(L / step_m) + 1)
            for d in np.linspace(0, L, n):
                p = geom.interpolate(d)
                pts.append((p.x, p.y))
        elif isinstance(geom, Polygon):
            for ring in [geom.exterior] + list(geom.interiors):
                pts.extend(sample_geom_pts(LineString(ring.coords), step_m))
        elif hasattr(geom, "geoms"):
            for g in geom.geoms:
                pts.extend(sample_geom_pts(g, step_m))
        return pts

    bdy_pts = np.array(sample_geom_pts(bdy, step_m=30.0), dtype=np.float64)
    road_pts = []
    hydro_pts = []
    for props, g in edges:
        if props.get("roadflg") == "Y":
            road_pts.extend(sample_geom_pts(g, step_m=35.0))
        if props.get("hydroflg") == "Y":
            hydro_pts.extend(sample_geom_pts(g, step_m=35.0))
    road_pts = np.array(road_pts, dtype=np.float64)
    hydro_pts = np.array(hydro_pts, dtype=np.float64)
    # Center UTM coords around town centroid
    bdy_c = np.array([bdy.centroid.x, bdy.centroid.y])
    bx0, by0, bx1, by1 = bdy.bounds
    utm_diag = math.hypot(bx1 - bx0, by1 - by0)
    print(f"TIGER bdy_pts={len(bdy_pts)}, road_pts={len(road_pts)}, hydro_pts={len(hydro_pts)}, diag={utm_diag:.0f} m")

    # Combine weighted sample (boundary heavy, roads/hydro balanced)
    all_pts = np.vstack([bdy_pts, road_pts, hydro_pts])
    all_w = np.concatenate([
        np.full(len(bdy_pts), 2.0),
        np.full(len(road_pts), 1.0),
        np.full(len(hydro_pts), 1.0),
    ])
    # Downsample for coarse sweep
    sub_b = bdy_pts[::4]
    sub_r = road_pts[::6]
    sub_h = hydro_pts[::6]
    sweep_pts = np.vstack([sub_b, sub_r, sub_h])
    sweep_w = np.concatenate([
        np.full(len(sub_b), 2.0),
        np.full(len(sub_r), 1.0),
        np.full(len(sub_h), 1.0),
    ])

    def utm_to_px_sim(pts, px_per_m, deg, cx, cy):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        dx = (pts[:, 0] - bdy_c[0]) * px_per_m
        dy = (pts[:, 1] - bdy_c[1]) * px_per_m
        # y points DOWN in image coords, so invert dy first
        u = c * dx - s * (-dy) + cx
        v = s * dx + c * (-dy) + cy
        return u, v

    def score_sim(params, pts, w, clip_val=60.0):
        px_per_m, deg, cx, cy = params
        if not (0.05 < px_per_m < 1.0):
            return 1e9
        u, v = utm_to_px_sim(pts, px_per_m, deg, cx, cy)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        oob = (ui < 0) | (ui >= W) | (vi < 0) | (vi >= H)
        ui_c = np.clip(ui, 0, W - 1)
        vi_c = np.clip(vi, 0, H - 1)
        d = np.minimum(dist_bm[vi_c, ui_c], clip_val)
        d[oob] = clip_val * 2.0
        return float(np.average(d, weights=w))

    # Seed directly from measured north-arrow bearing (-61.8 deg CCW) and scale bar (0.237 px/m),
    # sweeping a wide (cx, cy) grid since village/river ink skews the raw median centroid.
    # Also sweep angle +/- 8 deg and scale +/- 12% around the measured priors.
    best = (1e9, None)
    for sc in np.linspace(0.21, 0.27, 7):
        for deg in np.linspace(-68, -56, 13):
            for cx in np.linspace(1550, 2150, 7):
                for cy in np.linspace(900, 1350, 6):
                    val = score_sim((sc, float(deg), float(cx), float(cy)), sweep_pts, sweep_w, clip_val=80.0)
                    if val < best[0]:
                        best = (val, (float(sc), float(deg), float(cx), float(cy)))
    print(f"Coarse sweep best: score={best[0]:.2f} px, params={best[1]}")

    sc0, deg0, cx0, cy0 = best[1]
    best2 = (1e9, best[1])
    for ddeg in np.linspace(-3, 3, 7):
        for dx in np.linspace(-150, 150, 7):
            for dy in np.linspace(-150, 150, 7):
                val = score_sim((sc0, deg0 + ddeg, cx0 + dx, cy0 + dy), sweep_pts, sweep_w, clip_val=40.0)
                if val < best2[0]:
                    best2 = (val, (sc0, deg0 + ddeg, cx0 + dx, cy0 + dy))
    print(f"Shift grid best: score={best2[0]:.2f} px, params={best2[1]}")

    res1 = minimize(lambda p: score_sim(p, all_pts, all_w, clip_val=40.0), best2[1], method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 600})
    res2 = minimize(lambda p: score_sim(p, all_pts, all_w, clip_val=15.0), res1.x, method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 800})
    sc, deg, cx, cy = [float(v) for v in res2.x]
    m_per_px = 1.0 / sc
    print(f"Refined similarity: score={res2.fun:.2f} px ({res2.fun*m_per_px:.1f} m), scale={sc:.6f} px/m ({m_per_px:.3f} m/px), deg={deg:.3f}, c=({cx:.1f},{cy:.1f})")

    # Report median/p90 residuals per feature class
    for name, pts in [("boundary", bdy_pts), ("roads", road_pts), ("hydro", hydro_pts)]:
        u, v = utm_to_px_sim(pts, sc, deg, cx, cy)
        ui = np.clip(np.rint(u).astype(np.int32), 0, W - 1)
        vi = np.clip(np.rint(v).astype(np.int32), 0, H - 1)
        dm = dist_bm[vi, ui] * m_per_px
        print(f"  {name:10s}: med={np.median(dm):.1f} m, p90={np.percentile(dm,90):.1f} m, mean={np.mean(dm):.1f} m")

    # Forward matrix: px (u, v, 1) -> UTM (X, Y)
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    # Forward from UTM->px:
    #   [u-cx] = sc * [ c  s ] [X-bx]
    #   [v-cy]        [ s -c ] [Y-by]
    # Wait: u = c*sc*dx + s*sc*dy + cx ; v = s*sc*dx - c*sc*dy + cy
    A_u2p = sc * np.array([[c, s], [s, -c]], dtype=np.float64)
    A_p2u = np.linalg.inv(A_u2p)
    # X = A_p2u[0,0]*(u-cx) + A_p2u[0,1]*(v-cy) + bdy_c[0]
    tx = bdy_c[0] - (A_p2u[0, 0] * cx + A_p2u[0, 1] * cy)
    ty = bdy_c[1] - (A_p2u[1, 0] * cx + A_p2u[1, 1] * cy)
    M_p2u = [[float(A_p2u[0, 0]), float(A_p2u[0, 1]), float(tx)],
             [float(A_p2u[1, 0]), float(A_p2u[1, 1]), float(ty)]]

    # Also test 6-DOF affine refinement!
    def score_aff(p, pts, w, clip_val=15.0):
        a, b, e, d, cx_, cy_ = p
        dx = pts[:, 0] - bdy_c[0]
        dy = pts[:, 1] - bdy_c[1]
        u = a * dx + b * dy + cx_
        v = e * dx + d * dy + cy_
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        oob = (ui < 0) | (ui >= W) | (vi < 0) | (vi >= H)
        d_ = np.minimum(dist_bm[np.clip(vi, 0, H - 1), np.clip(ui, 0, W - 1)], clip_val)
        d_[oob] = clip_val * 2.0
        return float(np.average(d_, weights=w))

    p_init = [A_u2p[0, 0], A_u2p[0, 1], A_u2p[1, 0], A_u2p[1, 1], cx, cy]
    res_aff = minimize(lambda p: score_aff(p, all_pts, all_w, clip_val=15.0), p_init, method="Nelder-Mead",
                       options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 1000})
    a, b, e, d, cxa, cya = [float(v) for v in res_aff.x]
    A_aff_u2p = np.array([[a, b], [e, d]], dtype=np.float64)
    A_aff_p2u = np.linalg.inv(A_aff_u2p)
    txa = bdy_c[0] - (A_aff_p2u[0, 0] * cxa + A_aff_p2u[0, 1] * cya)
    tya = bdy_c[1] - (A_aff_p2u[1, 0] * cxa + A_aff_p2u[1, 1] * cya)
    M_aff_p2u = [[float(A_aff_p2u[0, 0]), float(A_aff_p2u[0, 1]), float(txa)],
                 [float(A_aff_p2u[1, 0]), float(A_aff_p2u[1, 1]), float(tya)]]
    print(f"Affine refined: score={res_aff.fun:.2f} px ({res_aff.fun*m_per_px:.1f} m)")
    for name, pts in [("boundary", bdy_pts), ("roads", road_pts), ("hydro", hydro_pts)]:
        dx = pts[:, 0] - bdy_c[0]
        dy = pts[:, 1] - bdy_c[1]
        u = a * dx + b * dy + cxa
        v = e * dx + d * dy + cya
        dm = dist_bm[np.clip(np.rint(v).astype(np.int32), 0, H - 1), np.clip(np.rint(u).astype(np.int32), 0, W - 1)] * m_per_px
        print(f"  AFF {name:6s}: med={np.median(dm):.1f} m, p90={np.percentile(dm,90):.1f} m, mean={np.mean(dm):.1f} m")

    # Save affine (if better and close to isotropic) or similarity
    sx_aff = math.hypot(a, e)
    sy_aff = math.hypot(b, d)
    aspect = sx_aff / sy_aff
    print(f"Affine scale ratio sx/sy = {aspect:.5f} (m/px: {1/sx_aff:.4f}, {1/sy_aff:.4f})")

    out_json = os.path.join(C.WORK_DIR, "basemap_transform.json")
    with open(out_json, "w") as f:
        json.dump({
            "width": W, "height": H,
            "bdy_centroid_utm": [float(bdy_c[0]), float(bdy_c[1])],
            "similarity": {"px_per_m": sc, "m_per_px": m_per_px, "deg": deg, "cx": cx, "cy": cy, "M_px_to_utm": M_p2u, "score_px": float(res2.fun)},
            "affine": {"A_utm_to_px": [a, b, e, d, cxa, cya], "M_px_to_utm": M_aff_p2u, "aspect": aspect, "score_px": float(res_aff.fun)},
        }, f, indent=2)

    # Render QA overlay on INDEX map (so we also confirm basemap == index pixel registration!)
    idx_im = cv2.imread(idx_path, cv2.IMREAD_GRAYSCALE)
    vis = cv2.cvtColor(idx_im, cv2.COLOR_GRAY2BGR)
    def draw_pts(pts, color, thick=2):
        dx = pts[:, 0] - bdy_c[0]
        dy = pts[:, 1] - bdy_c[1]
        u = np.rint(a * dx + b * dy + cxa).astype(np.int32)
        v = np.rint(e * dx + d * dy + cya).astype(np.int32)
        for x, y in zip(u, v):
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(vis, (int(x), int(y)), thick, color, -1)
    draw_pts(bdy_pts, (0, 0, 255), 3)
    draw_pts(road_pts, (255, 100, 0), 2)
    draw_pts(hydro_pts, (0, 180, 0), 2)
    vis_small = cv2.resize(vis, (1809, 1062), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.QA_DIR, "index_tiger_check.png"), vis_small)
    print("Saved qa/mexico/index_tiger_check.png")


if __name__ == "__main__":
    main()
