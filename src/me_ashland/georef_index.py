"""Georeference Ashland, ME Property Map Index (index.png) onto EPSG:26919.

Uses inverse-Chamfer alignment against TIGER boundary + roads + rail + hydro/water.
Also saves qa/ashland/index_georef_check.png for visual verification.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape
import config as C
import geo_utils as G


def _sample_lines(geom, step_m: float = 25.0) -> np.ndarray:
    if geom is None or geom.is_empty:
        return np.zeros((0, 2), dtype=np.float64)
    gt = geom.geom_type
    if gt == "LineString":
        lines = [geom]
    elif gt == "MultiLineString":
        lines = list(geom.geoms)
    elif gt == "Polygon":
        lines = [geom.exterior] + list(geom.interiors)
    elif gt in ("MultiPolygon", "GeometryCollection"):
        parts = [_sample_lines(g, step_m) for g in geom.geoms]
        parts = [p for p in parts if len(p)]
        return np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)
    else:
        return np.zeros((0, 2), dtype=np.float64)
    pts = []
    for ln in lines:
        L = ln.length
        if L < 1.0:
            continue
        n = max(2, int(L / step_m) + 1)
        for d in np.linspace(0.0, L, n):
            p = ln.interpolate(d)
            pts.append((p.x, p.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def main():
    C.ensure_dirs()
    im = cv2.imread(C.sheet_img_path("INDEX"), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    # Downsample 4x -> 2250 x 1800 for fast, accurate index fit
    ds = 4
    sm = cv2.resize(im, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    Hs, Ws = sm.shape
    ink = (sm < 200).astype(np.uint8)
    # Mask border, legend bottom-left, title block bottom-right, north arrow left
    ink[:int(Hs * 0.03), :] = 0
    ink[int(Hs * 0.96):, :] = 0
    ink[:, :int(Ws * 0.30)] = 0
    ink[:, int(Ws * 0.76):] = 0

    # Find the town outline bbox (thickest connected component after light dilate)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((5, 5), np.uint8)))
    best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx0, by0, bw, bh, _ = stats[best_cc]
    px_cx = (bx0 + 0.5 * bw) * ds
    px_cy = (by0 + 0.5 * bh) * ds
    print(f"Index town bbox (full px): x=[{bx0*ds}, {(bx0+bw)*ds}] w={bw*ds}, y=[{by0*ds}, {(by0+bh)*ds}] h={bh*ds}")

    ref = json.load(open(C.TIGER_REF_JSON))
    bnd = shape(ref["boundary"])
    bminx, bminy, bmaxx, bmaxy = bnd.bounds
    utm_w, utm_h = bmaxx - bminx, bmaxy - bminy
    utm_cx, utm_cy = 0.5 * (bminx + bmaxx), 0.5 * (bminy + bmaxy)
    est_mpp_x = utm_w / (bw * ds)
    est_mpp_y = utm_h / (bh * ds)
    est_mpp = 0.5 * (est_mpp_x + est_mpp_y)
    print(f"UTM span: w={utm_w:.1f}m, h={utm_h:.1f}m; est_mpp_x={est_mpp_x:.4f}, est_mpp_y={est_mpp_y:.4f}, avg={est_mpp:.4f}")

    # Distance transform in downsampled coords
    dt = np.minimum(cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5), 100.0)

    bnd_pts = _sample_lines(bnd.boundary, step_m=40.0)
    road_pts = np.vstack([_sample_lines(shape(r["geom"]).intersection(bnd), step_m=60.0)
                          for r in ref["roads"] if shape(r["geom"]).intersects(bnd)])
    rail_pts = np.vstack([_sample_lines(shape(r["geom"]).intersection(bnd), step_m=50.0)
                          for r in ref["rails"] if shape(r["geom"]).intersects(bnd)])
    # Include all TIGER hydro inside town
    hydro_list = [_sample_lines(shape(r["geom"]).intersection(bnd), step_m=60.0)
                  for r in ref["hydro"] if shape(r["geom"]).intersects(bnd)]
    river_pts = np.vstack([p for p in hydro_list if len(p)]) if hydro_list else np.zeros((0, 2), dtype=np.float64)
    print(f"Sampled pts: bnd={len(bnd_pts)}, roads={len(road_pts)}, rail={len(rail_pts)}, hydro={len(river_pts)}")
    groups = [(bnd_pts, 4.0), (rail_pts, 1.5), (river_pts, 1.0), (road_pts, 1.0)]

    def loss(params, cap=60.0):
        tx, ty, th, mpp = params
        if not (est_mpp * 0.90 <= mpp <= est_mpp * 1.12) or abs(th) > 6.0:
            return 1e6
        tf = {"cx": px_cx, "cy": px_cy, "tx": tx, "ty": ty, "theta_deg": th, "m_per_px": mpp}
        tot, wt = 0.0, 0.0
        for pts, w in groups:
            if len(pts) == 0:
                continue
            ppx = G.utm_pts_to_px(pts, tf) / ds
            xi = np.clip(np.rint(ppx[:, 0]).astype(np.int32), 0, Ws - 1)
            yi = np.clip(np.rint(ppx[:, 1]).astype(np.int32), 0, Hs - 1)
            oob = (ppx[:, 0] < 0) | (ppx[:, 0] >= Ws) | (ppx[:, 1] < 0) | (ppx[:, 1] >= Hs)
            d = np.where(oob, cap, np.minimum(dt[yi, xi], cap))
            tot += w * float(np.mean(np.sqrt(d + 1.0)))
            wt += w
        return tot / wt

    # Coarse grid search over theta and mpp
    best = (1e9, (utm_cx, utm_cy, 0.0, est_mpp))
    for th in np.linspace(-3.0, 3.0, 13):
        for mpp in np.linspace(est_mpp * 0.96, est_mpp * 1.05, 10):
            v = loss((utm_cx, utm_cy, th, mpp), cap=80.0)
            if v < best[0]:
                best = (v, (utm_cx, utm_cy, th, mpp))
    print(f"Stage 1: loss={best[0]:.4f} params={best[1]}")

    res = minimize(lambda p: loss(p, cap=25.0), best[1], method="Nelder-Mead",
                   options={"maxiter": 800, "xatol": 0.1, "fatol": 1e-4})
    tx, ty, th, mpp = [float(v) for v in res.x]
    tf = {"cx": float(px_cx), "cy": float(px_cy), "tx": tx, "ty": ty, "theta_deg": th, "m_per_px": mpp}
    # Compute median pixel residual for boundary, rail, river, roads
    stats_out = {}
    for name, (pts, _) in zip(["boundary", "rail", "river", "roads"], groups):
        if len(pts) == 0:
            continue
        ppx = G.utm_pts_to_px(pts, tf) / ds
        xi = np.clip(np.rint(ppx[:, 0]).astype(np.int32), 0, Ws - 1)
        yi = np.clip(np.rint(ppx[:, 1]).astype(np.int32), 0, Hs - 1)
        d_m = dt[yi, xi] * ds * mpp
        stats_out[name] = {"med_m": round(float(np.median(d_m)), 1), "p90_m": round(float(np.percentile(d_m, 90)), 1)}
    tf["residuals"] = stats_out
    tf["loss"] = round(float(res.fun), 4)
    print("INDEX transform:", json.dumps(tf, indent=2))

    # Save into transforms.json
    tfs = G.load_transforms() if os.path.exists(C.TRANSFORMS_JSON) else {}
    tfs["INDEX"] = tf
    G.save_transforms(tfs)

    # Render QA overlay
    vis = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
    for name, pts, col in [
        ("roads", road_pts, (255, 160, 0)),
        ("river", river_pts, (255, 0, 0)),
        ("rail", rail_pts, (0, 160, 0)),
        ("boundary", bnd_pts, (0, 0, 255)),
    ]:
        ppx = G.utm_pts_to_px(pts, tf) / ds
        for x, y in ppx:
            if 0 <= x < Ws and 0 <= y < Hs:
                cv2.circle(vis, (int(x), int(y)), 1, col, -1)
    cv2.imwrite(os.path.join(C.QA_DIR, "index_georef_check.png"), vis)
    print("Saved qa/ashland/index_georef_check.png")


if __name__ == "__main__":
    main()
