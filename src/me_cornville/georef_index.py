"""Stage 1a: Georeference INDEX.pdf (9000x7234) against Cornville's TIGER 2024
boundary (2302514555), roads, and hydro in EPSG:26919.

Outputs:
  * data/cornville/work/index_georef.json
  * qa/cornville/index_georef_check.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, MultiLineString
import config as C
import geo_utils as G


def _sample_pts(geom_list, step_m=50.0):
    pts = []
    for g in geom_list:
        parts = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if isinstance(g, LineString) else [])
        for p in parts:
            L = p.length
            if L < 10.0:
                continue
            n = max(2, int(L / step_m) + 1)
            for t in np.linspace(0.0, L, n):
                pt = p.interpolate(t)
                pts.append((pt.x, pt.y))
    return np.asarray(pts, dtype=np.float64)


def main():
    C.ensure_dirs()
    idx_img = cv2.imread(C.image_path("index"), cv2.IMREAD_GRAYSCALE)
    H, W = idx_img.shape
    print(f"Loaded INDEX: {W}x{H}")

    ds = 4
    w_s, h_s = W // ds, H // ds
    small = cv2.resize(idx_img, (w_s, h_s), interpolation=cv2.INTER_AREA)
    ink = (small < 220).astype(np.uint8)

    # Mask out outer frame border & bottom legend bar (rows > 6700, outer frame lines)
    mask_ok = np.ones_like(ink)
    mask_ok[:int(310 / ds), :] = 0
    mask_ok[int(6690 / ds):, :] = 0
    mask_ok[:, :int(1050 / ds)] = 0
    mask_ok[:, int(8800 / ds):] = 0
    ink_clean = ink & mask_ok

    # Estimate nominal m/px from the town rectangle drawn inside INDEX
    # Horizontal town lines are dashed; find bounding box of dense interior ink
    ys_k, xs_k = np.where(ink_clean > 0)
    # Use thick vertical/horizontal dashed segments: rough town box is x~1800..8000, y~350..6650
    cousub = G.load_cousub_utm()
    bdy_line = LineString(cousub.exterior.coords)
    roads = [g for _, g in G.load_edges_utm("road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")]
    cb = cousub.buffer(250.0)
    bdy_pts = _sample_pts([bdy_line], step_m=60.0)
    road_pts = _sample_pts([g.intersection(cb) for g in roads if g.intersects(cb)], step_m=50.0)
    hydro_pts = _sample_pts([g.intersection(cb) for g in hydro if g.intersects(cb)], step_m=60.0)
    print(f"TIGER sample pts: bdy={len(bdy_pts)}, roads={len(road_pts)}, hydro={len(hydro_pts)}")

    minx, miny, maxx, maxy = cousub.bounds
    tw, th = maxx - minx, maxy - miny
    cx_t, cy_t = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    # Rough nominal scale from 1"=1670' at 300 dpi (1.6967 m/px) and town bbox ~12000 m -> ~7000 px?
    # Note vertical height between top border (y~350) and bottom border (y~6650) is ~6300 px -> ~1.91 m/px!
    # Search scale broadly across 1.65..2.15 m/px!
    dt_ink = cv2.distanceTransform((ink_clean == 0).astype(np.uint8), cv2.DIST_L2, 3) * ds  # in full-res px

    def utm_to_idx(pts_utm, s, theta_deg, ox, oy):
        rad = math.radians(theta_deg)
        ct, st = math.cos(rad), math.sin(rad)
        dx = (pts_utm[:, 0] - cx_t) / s
        dy = (cy_t - pts_utm[:, 1]) / s
        return ct * dx - st * dy + ox, st * dx + ct * dy + oy

    def score_inverse(params, cap_m=220.0):
        s, theta_deg, ox, oy = params
        total = 0.0
        for pts, w in [(bdy_pts, 2.0), (road_pts, 1.8), (hydro_pts, 0.5)]:
            ix, iy = utm_to_idx(pts, s, theta_deg, ox, oy)
            sx = np.round(ix / ds).astype(np.int32)
            sy = np.round(iy / ds).astype(np.int32)
            ok = (sx >= 0) & (sx < w_s) & (sy >= 0) & (sy < h_s)
            d = np.full(len(pts), cap_m * 2.0, dtype=np.float64)
            # Distance in meters = dt_ink (px) * s (m/px)
            d[ok] = np.minimum(dt_ink[sy[ok], sx[ok]] * s, cap_m)
            total += w * float(np.mean(d))
        return total

    # Coarse grid search (town center around x=4950, y=3500, scale ~1.80-2.05 m/px)
    best = (1e9, None)
    for s in np.linspace(1.68, 2.08, 9):
        for theta in np.linspace(-8.0, 8.0, 17):
            for ox in range(4400, 5601, 200):
                for oy in range(3000, 4001, 200):
                    val = score_inverse((float(s), float(theta), float(ox), float(oy)), cap_m=260.0)
                    if val < best[0]:
                        best = (val, (float(s), float(theta), float(ox), float(oy)))
    print(f"Coarse best: score={best[0]:.2f} params={best[1]}")

    s0, th0, ox0, oy0 = best[1]
    best2 = best
    for s in np.linspace(s0 - 0.10, s0 + 0.10, 9):
        for theta in np.linspace(th0 - 1.2, th0 + 1.2, 9):
            for ox in np.linspace(ox0 - 180, ox0 + 180, 7):
                for oy in np.linspace(oy0 - 180, oy0 + 180, 7):
                    val = score_inverse((float(s), float(theta), float(ox), float(oy)), cap_m=150.0)
                    if val < best2[0]:
                        best2 = (val, (float(s), float(theta), float(ox), float(oy)))
    print(f"Finer best:  score={best2[0]:.2f} params={best2[1]}")

    res = minimize(
        lambda p: score_inverse(p, cap_m=90.0),
        x0=np.array(best2[1], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 800},
    )
    s_opt, th_opt, ox_opt, oy_opt = [float(x) for x in res.x]
    print(f"Opt similarity: m/px={s_opt:.5f} ({s_opt/C.M_PER_FT:.4f} ft/px, 1\"={s_opt/C.M_PER_FT*300:.1f}') "
          f"theta={th_opt:.4f} deg  ox={ox_opt:.2f}  oy={oy_opt:.2f}")

    def eval_resids(pts):
        ix, iy = utm_to_idx(pts, s_opt, th_opt, ox_opt, oy_opt)
        sx = np.round(ix / ds).astype(np.int32)
        sy = np.round(iy / ds).astype(np.int32)
        ok = (sx >= 0) & (sx < w_s) & (sy >= 0) & (sy < h_s)
        d = np.full(len(pts), 999.0)
        d[ok] = dt_ink[sy[ok], sx[ok]] * s_opt
        return float(np.median(d)), float(np.percentile(d, 75)), float(np.percentile(d, 90))

    b_m, b_75, b_90 = eval_resids(bdy_pts)
    r_m, r_75, r_90 = eval_resids(road_pts)
    h_m, h_75, h_90 = eval_resids(hydro_pts)
    print(f"Residuals (med/p75/p90 m): bdy={b_m:.1f}/{b_75:.1f}/{b_90:.1f}  "
          f"roads={r_m:.1f}/{r_75:.1f}/{r_90:.1f}  hydro={h_m:.1f}/{h_75:.1f}/{h_90:.1f}")

    rad = math.radians(th_opt)
    ct, st = math.cos(rad), math.sin(rad)
    M_u2p = np.eye(3, dtype=np.float64)
    A_u2p = np.array([[ct / s_opt, st / s_opt], [st / s_opt, -ct / s_opt]], dtype=np.float64)
    t_u2p = np.array([ox_opt, oy_opt]) - A_u2p @ np.array([cx_t, cy_t])
    M_u2p[:2, :2] = A_u2p
    M_u2p[:2, 2] = t_u2p
    M_p2u = np.linalg.inv(M_u2p)

    # Also test anisotropic affine refinement (scanner X vs Y scale difference)?
    def score_affine(params, cap_m=80.0):
        sx_m, sy_m, th_x, th_y, ox, oy = params
        rx, ry = math.radians(th_x), math.radians(th_y)
        A = np.array([
            [math.cos(rx) / sx_m, math.sin(rx) / sx_m],
            [math.sin(ry) / sy_m, -math.cos(ry) / sy_m],
        ])
        t = np.array([ox, oy]) - A @ np.array([cx_t, cy_t])
        total = 0.0
        for pts, w in [(bdy_pts, 2.0), (road_pts, 1.8), (hydro_pts, 0.5)]:
            p = pts @ A.T + t
            px = np.round(p[:, 0] / ds).astype(np.int32)
            py = np.round(p[:, 1] / ds).astype(np.int32)
            ok = (px >= 0) & (px < w_s) & (py >= 0) & (py < h_s)
            d = np.full(len(pts), cap_m * 2.0, dtype=np.float64)
            d[ok] = np.minimum(dt_ink[py[ok], px[ok]] * 0.5 * (sx_m + sy_m), cap_m)
            total += w * float(np.mean(d))
        return total

    res_a = minimize(
        lambda p: score_affine(p, cap_m=80.0),
        x0=np.array([s_opt, s_opt, th_opt, th_opt, ox_opt, oy_opt], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 800},
    )
    sx_m, sy_m, th_x, th_y, ox_a, oy_a = [float(x) for x in res_a.x]
    print(f"Opt affine: sx={sx_m:.5f} sy={sy_m:.5f} (aniso={sx_m/sy_m:.5f}) "
          f"th_x={th_x:.3f} th_y={th_y:.3f} ox={ox_a:.1f} oy={oy_a:.1f}")
    rx, ry = math.radians(th_x), math.radians(th_y)
    A_a = np.array([
        [math.cos(rx) / sx_m, math.sin(rx) / sx_m],
        [math.sin(ry) / sy_m, -math.cos(ry) / sy_m],
    ])
    t_a = np.array([ox_a, oy_a]) - A_a @ np.array([cx_t, cy_t])
    M_u2p_a = np.eye(3, dtype=np.float64)
    M_u2p_a[:2, :2] = A_a
    M_u2p_a[:2, 2] = t_a
    M_p2u_a = np.linalg.inv(M_u2p_a)

    def eval_aff(pts):
        p = pts @ A_a.T + t_a
        px = np.round(p[:, 0] / ds).astype(np.int32)
        py = np.round(p[:, 1] / ds).astype(np.int32)
        ok = (px >= 0) & (px < w_s) & (py >= 0) & (py < h_s)
        d = np.full(len(pts), 999.0)
        d[ok] = dt_ink[py[ok], px[ok]] * 0.5 * (sx_m + sy_m)
        return float(np.median(d)), float(np.percentile(d, 75)), float(np.percentile(d, 90))

    ab = eval_aff(bdy_pts); ar = eval_aff(road_pts); ah = eval_aff(hydro_pts)
    print(f"Affine residuals (m): bdy={ab[0]:.1f}/{ab[1]:.1f}/{ab[2]:.1f}  "
          f"roads={ar[0]:.1f}/{ar[1]:.1f}/{ar[2]:.1f}  hydro={ah[0]:.1f}/{ah[1]:.1f}/{ah[2]:.1f}")

    # Pick affine if it meaningfully improves roads/boundary
    use_aff = (ab[0] + ar[0]) < (b_m + r_m)
    chosen_u2p = M_u2p_a if use_aff else M_u2p
    chosen_p2u = M_p2u_a if use_aff else M_p2u
    print("Using:", "AFFINE" if use_aff else "SIMILARITY")

    vis = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    def draw_geo(glist, color, thick=1):
        for g in glist:
            parts = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if isinstance(g, LineString) else [])
            for p in parts:
                c = np.asarray(p.coords, dtype=np.float64)
                if len(c) < 2: continue
                px = (np.column_stack([c, np.ones(len(c))]) @ chosen_u2p.T)[:, :2] / ds
                cv2.polylines(vis, [np.round(px).astype(np.int32)], False, color, thick)

    draw_geo(hydro, (255, 200, 0), 1)
    draw_geo(roads, (255, 80, 0), 2)
    draw_geo([bdy_line], (0, 0, 230), 2)
    out_qa = os.path.join(C.QA_DIR, "index_georef_check.png")
    cv2.imwrite(out_qa, vis)
    print(f"Saved {out_qa}")

    out = {
        "image_wh": [W, H],
        "sx_m_per_px": sx_m if use_aff else s_opt,
        "sy_m_per_px": sy_m if use_aff else s_opt,
        "theta_deg": th_opt,
        "model": "affine" if use_aff else "similarity",
        "utm_to_idx_3x3": chosen_u2p.tolist(),
        "idx_to_utm_3x3": chosen_p2u.tolist(),
        "resids_m": {
            "bdy_med": ab[0] if use_aff else b_m,
            "bdy_p90": ab[2] if use_aff else b_90,
            "road_med": ar[0] if use_aff else r_m,
            "road_p90": ar[2] if use_aff else r_90,
            "hydro_med": ah[0] if use_aff else h_m,
            "hydro_p90": ah[2] if use_aff else h_90,
        },
    }
    with open(os.path.join(C.WORK_DIR, "index_georef.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
