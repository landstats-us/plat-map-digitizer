"""Georeference Tax-Map-Index.pdf (1"=1500') onto EPSG:26919 using TIGER inverse-Chamfer."""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape
import config as C
import geo_utils as G


def _sample_lines(geom, step_m: float = 20.0) -> np.ndarray:
    pts = []
    gtype = geom.geom_type
    lines = []
    if gtype == "LineString":
        lines = [geom]
    elif gtype == "MultiLineString":
        lines = list(geom.geoms)
    elif gtype == "Polygon":
        lines = [geom.exterior] + list(geom.interiors)
    elif gtype == "MultiPolygon":
        for p in geom.geoms:
            lines.append(p.exterior)
            lines.extend(p.interiors)
    for ln in lines:
        L = ln.length
        if L < 1.0:
            continue
        n = max(2, int(L / step_m) + 1)
        for d in np.linspace(0.0, L, n):
            p = ln.interpolate(d)
            pts.append((p.x, p.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _crop_title_and_border(im: np.ndarray) -> np.ndarray:
    """Keep only map ink inside inner frame, excluding title block/compass/margins."""
    H, W = im.shape
    ink = (im < 185).astype(np.uint8)
    # Zero outer border margins
    ink[:int(H * 0.14), :] = 0
    ink[int(H * 0.94):, :] = 0
    ink[:, :int(W * 0.08)] = 0
    ink[:, int(W * 0.81):] = 0
    # Zero Coolong logo bottom-left
    ink[int(H * 0.78):, :int(W * 0.22)] = 0
    # Zero bottom-right title block inside map frame
    ink[int(H * 0.78):, int(W * 0.65):] = 0
    return ink


def main():
    C.ensure_dirs()
    im = cv2.imread(C.sheet_png_path("INDEX"), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    ink = _crop_title_and_border(im)

    # Distance transform from map ink pixels (capped at 120 px for robustness)
    dt = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    dt = np.minimum(dt, 120.0)

    # Load TIGER features
    ref = json.load(open(C.TIGER_REF_JSON))
    bnd = shape(ref["boundary"])
    bnd_pts = _sample_lines(bnd, step_m=25.0)
    road_pts = np.vstack([_sample_lines(shape(r["geom"]), step_m=25.0) for r in ref["roads"] if shape(r["geom"]).intersects(bnd)])
    rail_pts = np.vstack([_sample_lines(shape(r["geom"]), step_m=25.0) for r in ref["rails"] if shape(r["geom"]).intersects(bnd)])
    water_pts = _sample_lines(shape(ref["water"]).intersection(bnd.buffer(200.0)), step_m=30.0)

    # Subsample slightly for speed
    bnd_pts = bnd_pts[::1]
    road_pts = road_pts[::1]
    rail_pts = rail_pts[::2]
    water_pts = water_pts[::2]
    all_pts = [
        (bnd_pts, 2.5),
        (road_pts, 1.0),
        (rail_pts, 1.0),
        (water_pts, 0.8),
    ]
    print(f"TIGER sample pts: bnd={len(bnd_pts)}, roads={len(road_pts)}, rail={len(rail_pts)}, water={len(water_pts)}")

    # Compute ink bbox centroid & dimensions (tight inside the actual town drawing!)
    # Mask off AUG 08 1995 stamp top-right and stray text outside town outline
    ys, xs = np.nonzero(ink)
    # Find largest connected blob? No, just use percentiles tightly around the town ink (exclude AUG stamp & borders)
    ink_town = ink.copy()
    ink_town[:int(H * 0.16), :] = 0
    ink_town[:, int(W * 0.78):] = 0
    ink_town[int(H * 0.88):, :] = 0
    ink_town[:, :int(W * 0.12)] = 0
    ink_town[int(H * 0.16):int(H * 0.30), int(W * 0.55):] = 0  # AUG 08 1995
    # Keep thick town outline bbox via morphological close or connected components
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink_town, np.ones((7, 7), np.uint8)))
    best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx0, by0, bw, bh, _ = stats[best_cc]
    px_cx = bx0 + 0.5 * bw
    px_cy = by0 + 0.5 * bh
    bminx, bminy, bmaxx, bmaxy = bnd.bounds
    utm_cx = 0.5 * (bminx + bmaxx)
    utm_cy = 0.5 * (bminy + bmaxy)
    nom_mpp = G.nominal_m_per_px("INDEX")
    est_mpp = 0.5 * ((bmaxx - bminx) / max(bw, 1) + (bmaxy - bminy) / max(bh, 1))
    est_sm = est_mpp / nom_mpp
    print(f"Town ink bbox=({bx0},{by0},{bw},{bh}) ctr=({px_cx:.1f},{px_cy:.1f}), UTM ctr=({utm_cx:.1f},{utm_cy:.1f}), est_sm={est_sm:.3f} (nom_mpp={nom_mpp:.4f}, est_mpp={est_mpp:.4f})")

    def loss(params, cap=60.0):
        tx, ty, theta_deg, scale_mul = params
        tf = {"cx": px_cx, "cy": px_cy, "tx": tx, "ty": ty, "theta_deg": theta_deg, "m_per_px": nom_mpp * scale_mul}
        tot = 0.0
        wt = 0.0
        for pts, w in all_pts:
            if len(pts) == 0:
                continue
            ppx = G.utm_pts_to_px(pts, tf)
            xi = np.clip(np.rint(ppx[:, 0]).astype(np.int32), 0, W - 1)
            yi = np.clip(np.rint(ppx[:, 1]).astype(np.int32), 0, H - 1)
            oob = (ppx[:, 0] < 0) | (ppx[:, 0] >= W) | (ppx[:, 1] < 0) | (ppx[:, 1] >= H)
            d = dt[yi, xi]
            d = np.where(oob, cap, np.minimum(d, cap))
            tot += w * float(np.mean(np.sqrt(d + 1.0)))
            wt += w
        return tot / wt

    # Coarse grid search around analytical scale (expect ~2.0-2.3x reduction of 36x24 to 17x11)
    best = (1e9, None)
    for sm in np.linspace(1.85, 2.35, 11):
        for th in np.linspace(4.0, 14.0, 11):
            val = loss((utm_cx, utm_cy, th, sm), cap=90.0)
            if val < best[0]:
                best = (val, (utm_cx, utm_cy, th, sm))
    print(f"Stage 1 (scale/theta): loss={best[0]:.4f} params={best[1]}")

    # Wider translation + scale + theta refine
    _, (bx, by, bth, bsm) = best
    for dx in np.linspace(-1000.0, 1000.0, 9):
        for dy in np.linspace(-1000.0, 1000.0, 9):
            val = loss((bx + dx, by + dy, bth, bsm), cap=60.0)
            if val < best[0]:
                best = (val, (bx + dx, by + dy, bth, bsm))
    print(f"Stage 2 (dx/dy): loss={best[0]:.4f} params={best[1]}")

    # Nelder-Mead polish (tight cap so outliers/missing roads don't pull scale)
    def loss_bounded(params):
        tx, ty, th, sm = params
        if not (1.75 <= sm <= 2.40) or not (0.0 <= th <= 20.0):
            return 1e6
        return loss((tx, ty, th, sm), cap=25.0)

    res = minimize(loss_bounded, best[1], method="Nelder-Mead", options={"maxiter": 1000, "xatol": 0.2, "fatol": 1e-4})
    tx, ty, th, sm = [float(v) for v in res.x]
    tf = {
        "cx": float(px_cx),
        "cy": float(px_cy),
        "tx": tx,
        "ty": ty,
        "theta_deg": th,
        "m_per_px": float(nom_mpp * sm),
        "scale_mul": sm,
        "ft_per_in_eff": float(1500.0 * sm),
    }

    # Compute median errors in meters
    metrics = {}
    for label, (pts, _) in zip(["boundary", "roads", "rail", "water"], all_pts):
        ppx = G.utm_pts_to_px(pts, tf)
        xi = np.clip(np.rint(ppx[:, 0]).astype(np.int32), 0, W - 1)
        yi = np.clip(np.rint(ppx[:, 1]).astype(np.int32), 0, H - 1)
        dm = dt[yi, xi] * tf["m_per_px"]
        metrics[f"{label}_med_m"] = round(float(np.median(dm)), 2)
        metrics[f"{label}_p90_m"] = round(float(np.percentile(dm, 90)), 2)
    tf["metrics"] = metrics
    with open(C.INDEX_TF_JSON, "w") as f:
        json.dump(tf, f, indent=2)
    print("INDEX transform:", json.dumps(tf, indent=2))

    # Render QA overlay
    vis = cv2.cvtColor(cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    def draw_geom(g, col, thick=1):
        gt = g.geom_type
        parts = [g] if gt in ("LineString", "Polygon") else list(g.geoms)
        for p in parts:
            if p.geom_type == "Polygon":
                rings = [p.exterior] + list(p.interiors)
            else:
                rings = [p]
            for r in rings:
                arr = np.array(r.coords, dtype=np.float64)
                ppx = G.utm_pts_to_px(arr, tf) * 0.5
                cv2.polylines(vis, [np.rint(ppx).astype(np.int32)], p.geom_type == "Polygon", col, thick, cv2.LINE_AA)
    draw_geom(shape(ref["water"]), (235, 160, 40), 1)
    for r in ref["roads"]:
        draw_geom(shape(r["geom"]), (40, 170, 40), 1)
    for r in ref["rails"]:
        draw_geom(shape(r["geom"]), (180, 50, 180), 1)
    draw_geom(bnd, (0, 0, 230), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "index_georef_check.png"), vis)


if __name__ == "__main__":
    main()
