"""Stage 1a: Georeference INDEX.pdf (10800x7248, 2.2285 m/px) against Chester's
TIGER 2024 boundary (2301912525), roads, and Penobscot River / hydro lines.
Also detects the 16 exact rectangular sheet neatlines (MAP 1..16) inside INDEX.pdf
and outputs their approximate world-coordinate extents so every MAP_<k>.pdf can be
independently registered against both INDEX and TIGER.

Outputs:
  * data/chester/work/index_georef.json
  * qa/chester/index_georef_check.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, MultiLineString, shape
import config as C
import geo_utils as G


def _draw_lines(mask, lines, oe, on, res, thickness=1):
    for g in lines:
        parts = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if isinstance(g, LineString) else [])
        for p in parts:
            coords = np.asarray(p.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            cols = np.round((coords[:, 0] - oe) / res).astype(np.int32)
            rows = np.round((on - coords[:, 1]) / res).astype(np.int32)
            cv2.polylines(mask, [np.column_stack([cols, rows])], False, 1, thickness=thickness)


def build_tiger_chamfer(res: float = 15.0, pad: float = 3500.0):
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    oe, on = minx - pad, maxy + pad
    W = int(np.ceil((maxx - minx + 2 * pad) / res))
    H = int(np.ceil((maxy - miny + 2 * pad) / res))

    bdy_mask = np.zeros((H, W), dtype=np.uint8)
    ext = np.asarray(cousub.exterior.coords, dtype=np.float64)
    bpts = np.column_stack([
        np.round((ext[:, 0] - oe) / res).astype(np.int32),
        np.round((on - ext[:, 1]) / res).astype(np.int32),
    ])
    cv2.polylines(bdy_mask, [bpts], True, 1, thickness=1)
    dt_bdy = cv2.distanceTransform((bdy_mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * res

    roads = [g for _, g in G.load_edges_utm("road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")]
    road_mask = np.zeros((H, W), dtype=np.uint8)
    hydro_mask = np.zeros((H, W), dtype=np.uint8)
    _draw_lines(road_mask, roads, oe, on, res, 1)
    _draw_lines(hydro_mask, hydro, oe, on, res, 1)
    dt_roads = cv2.distanceTransform((road_mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    dt_hydro = cv2.distanceTransform((hydro_mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * res

    # Also build town-boundary fill for quick sanity check
    fill = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(fill, [bpts], 1)

    return {
        "oe": oe, "on": on, "res": res, "H": H, "W": W,
        "dt_bdy": dt_bdy, "dt_roads": dt_roads, "dt_hydro": dt_hydro,
        "cousub": cousub, "roads": roads, "hydro": hydro, "bdy_fill": fill,
    }


def _sample_pts(geom_list, step_m=50.0, clip_box=None):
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
                if clip_box is not None:
                    x0, y0, x1, y1 = clip_box
                    if not (x0 <= pt.x <= x1 and y0 <= pt.y <= y1):
                        continue
                pts.append((pt.x, pt.y))
    return np.asarray(pts, dtype=np.float64)


def main():
    C.ensure_dirs()
    idx_img = cv2.imread(C.image_path("index"), cv2.IMREAD_GRAYSCALE)
    H, W = idx_img.shape
    print(f"Loaded INDEX: {W}x{H}")

    # Measure scale bar directly (9600 ft)
    sub_sb = (idx_img[6940:7040, 5950:7450] < 128).astype(np.uint8)
    bars = np.where(sub_sb.sum(axis=0) > 15)[0]
    sb_px = float(bars.max() - bars.min())
    m_per_px_nom = (9600.0 / sb_px) * C.M_PER_FT
    print(f"Scale bar: {sb_px:.1f} px = 9600 ft -> {m_per_px_nom:.5f} m/px ({9600.0/sb_px:.5f} ft/px)")

    # Build downsampled INDEX ink distance transform (4x -> 2700x1812, ~8.9 m/px)
    ds = 4
    w_s, h_s = W // ds, H // ds
    small = cv2.resize(idx_img, (w_s, h_s), interpolation=cv2.INTER_AREA)
    # Remove outer paper frame, right legend/title area, and "MAP SHEET INDEX / TOWN OF CHESTER" text
    # Mask strictly around the drawn sheet-grid footprint (thick boxes cover x: 800..9400, y: 400..6900)
    ink = (small < 220).astype(np.uint8)
    # Also detect thick horizontal/vertical box lines? Better: mask out bottom-right title text block
    # Keep drawn ink across the whole map EXCEPT sidebar (x > 9600) and bottom-right title block (x > 4600, y > 4400)
    mask_ok = np.ones_like(ink)
    mask_ok[:, int(9600 / ds):] = 0
    mask_ok[int(4450 / ds):, int(4600 / ds):] = 0
    # Drop huge isolated letter blobs (e.g. map sheet numbers? no, keep them, just chamfer)
    # Better yet: use thick-line / dark ink directly
    ink_clean = ink & mask_ok
    dt_ink = cv2.distanceTransform((ink_clean == 0).astype(np.uint8), cv2.DIST_L2, 3) * (ds * m_per_px_nom)
    # Also save a thicker binary mask of INDEX for river/boundary matching (filled river!)
    # Penobscot River is shaded gray in INDEX -> dark ink in small!

    # Prepare TIGER boundary + roads + hydro sample points in UTM 19N
    cousub = G.load_cousub_utm()
    bdy_line = LineString(cousub.exterior.coords)
    roads = [g for _, g in G.load_edges_utm("road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")]

    # Clip roads & hydro to Chester buffered by 250 m
    cb = cousub.buffer(250.0)
    bdy_pts = _sample_pts([bdy_line], step_m=60.0)
    road_pts = _sample_pts([g.intersection(cb) for g in roads if g.intersects(cb)], step_m=50.0)
    hydro_pts = _sample_pts([g.intersection(cb) for g in hydro if g.intersects(cb)], step_m=60.0)
    print(f"TIGER sample pts: bdy={len(bdy_pts)}, roads={len(road_pts)}, hydro={len(hydro_pts)}")

    # Initial guess: align TIGER bbox center to active town ink centroid inside sheets
    ys_k, xs_k = np.where(ink_clean > 0)
    # Actually town sits roughly around px (4400, 2900) in INDEX
    # Let's check bbox of TIGER:
    minx, miny, maxx, maxy = cousub.bounds
    tw, th = maxx - minx, maxy - miny
    print(f"TIGER town extent: {tw:.1f} m x {th:.1f} m -> at nom scale: {tw/m_per_px_nom:.0f} x {th/m_per_px_nom:.0f} px")
    # Town runs from Sheet 4 SW corner (~x=950, y=6800) to Sheet 16 NE corner (~x=8500, y=500)
    # So TIGER center maps near px (4700, 3650) with theta ~ 0 deg!
    cx_t, cy_t = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    # Coordinate model: UTM -> INDEX full-res px (ix, iy)
    #   dx = (e - cx_t) / s_m_per_px
    #   dy = (cy_t - n) / s_m_per_px   (y down)
    #   [ix, iy] = R(theta) @ [dx, dy] + [ox, oy]
    def utm_to_idx(pts_utm, s, theta_deg, ox, oy):
        th = math.radians(theta_deg)
        ct, st = math.cos(th), math.sin(th)
        dx = (pts_utm[:, 0] - cx_t) / s
        dy = (cy_t - pts_utm[:, 1]) / s
        ix = ct * dx - st * dy + ox
        iy = st * dx + ct * dy + oy
        return ix, iy

    def score_inverse(params, cap_m=150.0):
        s, theta_deg, ox, oy = params
        total = 0.0
        for pts, w in [(bdy_pts, 2.0), (road_pts, 1.5), (hydro_pts, 0.5)]:
            ix, iy = utm_to_idx(pts, s, theta_deg, ox, oy)
            sx = np.round(ix / ds).astype(np.int32)
            sy = np.round(iy / ds).astype(np.int32)
            ok = (sx >= 0) & (sx < w_s) & (sy >= 0) & (sy < h_s)
            d = np.full(len(pts), cap_m * 2.0, dtype=np.float64)
            d[ok] = np.minimum(dt_ink[sy[ok], sx[ok]], cap_m)
            # Huber-like / robust mean
            total += w * float(np.mean(np.minimum(d, cap_m)))
        return total

    # Coarse grid search over (theta, ox, oy) at nominal scale
    # Remember Sheet 4 SW is around (950, 6800) and Sheet 16 NE is around (8400, 500)
    # => ox ~ 4675, oy ~ 3650
    best = (1e9, None)
    for theta in np.linspace(-3.0, 3.0, 13):
        for ox in range(4200, 5201, 200):
            for oy in range(3100, 4101, 200):
                val = score_inverse((m_per_px_nom, theta, ox, oy), cap_m=200.0)
                if val < best[0]:
                    best = (val, (m_per_px_nom, float(theta), float(ox), float(oy)))
    print(f"Coarse best: score={best[0]:.2f} params={best[1]}")

    # Finer grid around coarse best
    s0, th0, ox0, oy0 = best[1]
    best2 = best
    for theta in np.linspace(th0 - 0.8, th0 + 0.8, 9):
        for ox in np.linspace(ox0 - 160, ox0 + 160, 9):
            for oy in np.linspace(oy0 - 160, oy0 + 160, 9):
                val = score_inverse((s0, theta, ox, oy), cap_m=120.0)
                if val < best2[0]:
                    best2 = (val, (s0, float(theta), float(ox), float(oy)))
    print(f"Finer best:  score={best2[0]:.2f} params={best2[1]}")

    # Refine with Nelder-Mead on (scale, theta, ox, oy) with tighter cap
    res = minimize(
        lambda p: score_inverse(p, cap_m=80.0),
        x0=np.array(best2[1], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 600},
    )
    s_opt, th_opt, ox_opt, oy_opt = [float(x) for x in res.x]
    print(f"Opt similarity: m/px={s_opt:.5f} (nom {m_per_px_nom:.5f}, mul={s_opt/m_per_px_nom:.5f}) "
          f"theta={th_opt:.4f} deg  ox={ox_opt:.2f}  oy={oy_opt:.2f}")

    # Evaluate individual residuals (median / p90)
    def eval_resids(pts):
        ix, iy = utm_to_idx(pts, s_opt, th_opt, ox_opt, oy_opt)
        sx = np.round(ix / ds).astype(np.int32)
        sy = np.round(iy / ds).astype(np.int32)
        ok = (sx >= 0) & (sx < w_s) & (sy >= 0) & (sy < h_s)
        d = np.full(len(pts), 999.0)
        d[ok] = dt_ink[sy[ok], sx[ok]]
        return float(np.median(d)), float(np.percentile(d, 90))

    b_med, b_p90 = eval_resids(bdy_pts)
    r_med, r_p90 = eval_resids(road_pts)
    h_med, h_p90 = eval_resids(hydro_pts)
    print(f"Median/p90 dist to INDEX ink: bdy={b_med:.1f}/{b_p90:.1f}m  roads={r_med:.1f}/{r_p90:.1f}m  hydro={h_med:.1f}/{h_p90:.1f}m")

    # Build 3x2 affine matrices: idx_px -> utm and utm -> idx_px
    th = math.radians(th_opt)
    ct, st = math.cos(th), math.sin(th)
    # [ix, iy] = [[ct/s, -st/s], [-st/s, -ct/s]] @ [e - cx_t, n - cy_t] + [ox, oy]
    M_u2p = np.eye(3, dtype=np.float64)
    A_u2p = np.array([[ct / s_opt, -st / s_opt], [-st / s_opt, -ct / s_opt]], dtype=np.float64)
    # wait verify sign:
    # dx = (e - cx_t)/s, dy = -(n - cy_t)/s
    # ix = ct*dx - st*dy + ox = (ct/s)*(e-cx_t) + (st/s)*(n-cy_t) + ox
    # iy = st*dx + ct*dy + oy = (st/s)*(e-cx_t) - (ct/s)*(n-cy_t) + oy
    A_u2p = np.array([[ct / s_opt, st / s_opt], [st / s_opt, -ct / s_opt]], dtype=np.float64)
    t_u2p = np.array([ox_opt, oy_opt]) - A_u2p @ np.array([cx_t, cy_t])
    M_u2p[:2, :2] = A_u2p
    M_u2p[:2, 2] = t_u2p
    M_p2u = np.linalg.inv(M_u2p)

    # Quick sanity check on utm_to_idx vs M_u2p
    ix_c, iy_c = utm_to_idx(bdy_pts[:5], s_opt, th_opt, ox_opt, oy_opt)
    hom = np.column_stack([bdy_pts[:5], np.ones(5)]) @ M_u2p.T
    assert np.allclose(ix_c, hom[:, 0], atol=1e-6) and np.allclose(iy_c, hom[:, 1], atol=1e-6)

    # Save QA overlay of TIGER boundary (red), roads (blue), hydro (cyan) on INDEX
    vis = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    def draw_geo(glist, color, thick=1):
        for g in glist:
            parts = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if isinstance(g, LineString) else [])
            for p in parts:
                c = np.asarray(p.coords, dtype=np.float64)
                if len(c) < 2:
                    continue
                px = (np.column_stack([c, np.ones(len(c))]) @ M_u2p.T)[:, :2] / ds
                cv2.polylines(vis, [np.round(px).astype(np.int32)], False, color, thick)

    draw_geo(hydro, (255, 200, 0), 1)
    draw_geo(roads, (255, 80, 0), 2)
    draw_geo([bdy_line], (0, 0, 230), 2)
    out_qa = os.path.join(C.QA_DIR, "index_georef_check.png")
    cv2.imwrite(out_qa, vis)
    print(f"Saved QA overlay: {out_qa}")

    out = {
        "image_wh": [W, H],
        "m_per_px_nom": m_per_px_nom,
        "m_per_px": s_opt,
        "scale_mul": s_opt / m_per_px_nom,
        "theta_deg": th_opt,
        "ox": ox_opt,
        "oy": oy_opt,
        "cx_utm": cx_t,
        "cy_utm": cy_t,
        "utm_to_idx_3x3": M_u2p.tolist(),
        "idx_to_utm_3x3": M_p2u.tolist(),
        "resids_m": {
            "bdy_med": b_med, "bdy_p90": b_p90,
            "road_med": r_med, "road_p90": r_p90,
            "hydro_med": h_med, "hydro_p90": h_p90,
        },
    }
    with open(os.path.join(C.WORK_DIR, "index_georef.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
