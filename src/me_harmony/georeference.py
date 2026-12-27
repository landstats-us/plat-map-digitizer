"""Georeference Harmony, ME INDEX.pdf and all 16 map sheets (+ 2 shoreline insets) to EPSG:26919.

Stage 1: Register INDEX.pdf outer town boundary to TIGER 2024 Harmony boundary.
Stage 2: Register each main sheet (map_1..map_18) using coarse-to-fine distance-transform
         chamfer matching against TIGER boundary + roads + streams + water shorelines,
         initialized from INDEX.pdf's rough sheet centroids (plus full town fallback).
Outputs:
  * data/harmony/georef/transforms.json
  * qa/harmony/index_georef_check.png
  * qa/harmony/georef_mosaic.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, shape
from shapely.ops import unary_union
import config as C
from geo_utils import load_cousub_utm, to_utm


def _load_lines_utm(path: str):
    fc = json.load(open(path))
    lines = []
    for ft in fc.get("features", []):
        g = ft.get("geometry")
        if not g:
            continue
        gu = to_utm(shape(g))
        if isinstance(gu, LineString):
            lines.append(gu)
        elif isinstance(gu, MultiLineString):
            lines.extend(gu.geoms)
        elif isinstance(gu, Polygon):
            lines.append(gu.exterior)
            lines.extend(gu.interiors)
        elif isinstance(gu, MultiPolygon):
            for p in gu.geoms:
                lines.append(p.exterior)
                lines.extend(p.interiors)
    return lines


def _rasterize_geoms(lines, x0, y1, res_m, w, h, thickness=1):
    canvas = np.zeros((h, w), dtype=np.uint8)
    for ls in lines:
        coords = np.asarray(ls.coords, dtype=np.float64)
        px = np.round((coords[:, 0] - x0) / res_m).astype(np.int32)
        py = np.round((y1 - coords[:, 1]) / res_m).astype(np.int32)
        pts = np.column_stack([px, py]).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, 255, thickness=thickness)
    return canvas


def _make_dt_score(mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """Smooth Gaussian chamfer reward map (1.0 on target line, decaying with distance)."""
    inv = np.where(mask > 0, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    return np.exp(-0.5 * (dist / sigma_px) ** 2).astype(np.float32)


def _pix_to_utm(px: np.ndarray, py: np.ndarray, tr: dict):
    """Apply similarity transform: [X, Y] = s * R(theta) * [px, -py] + [tx, ty].
    Wait: use image coords directly with theta_ccw (positive rotates image CCW in map coords):
      u = px * cos(t) + py * sin(t)
      v = px * sin(t) - py * cos(t)
      X = tx + s * u
      Y = ty + s * v
    Note: when theta=0, +px -> +X (East), +py -> -Y (South).
    """
    s = tr["scale_m_per_px"]
    th = math.radians(tr["theta_ccw_deg"])
    c, sn = math.cos(th), math.sin(th)
    X = tr["tx"] + s * (px * c + py * sn)
    Y = tr["ty"] + s * (px * sn - py * c)
    return X, Y


def _extract_index_outer_contour(idx_clean: np.ndarray) -> np.ndarray:
    """Find the town boundary contour on INDEX.pdf."""
    ink = (idx_clean < 128).astype(np.uint8) * 255
    # Bridge tiny gaps in the town boundary line
    ink_closed = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(ink_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    return cnt[:, 0, :].astype(np.float64)


def _fit_index(b_utm: Polygon, roads, streams, water) -> dict:
    idx_clean = cv2.imread(os.path.join(C.SHEETS_DIR, "index_clean.png"), cv2.IMREAD_GRAYSCALE)
    cnt = _extract_index_outer_contour(idx_clean)
    # Bounding box of TIGER boundary vs contour
    xmin, ymin, xmax, ymax = b_utm.bounds
    tw, th_m = xmax - xmin, ymax - ymin
    px0, py0 = cnt[:, 0].min(), cnt[:, 1].min()
    px1, py1 = cnt[:, 0].max(), cnt[:, 1].max()
    pw, ph = px1 - px0, py1 - py0
    # Unrotated town is ~10,308 x 10,166 m tilted ~+10.8 deg CCW
    s0 = 0.5 * (10308.0 / pw + 10166.0 / ph)
    print(f"INDEX rough contour: px=({px0:.0f},{py0:.0f})-({px1:.0f},{py1:.0f}) {pw:.0f}x{ph:.0f}, "
          f"TIGER={tw:.0f}x{th_m:.0f}m, s0={s0:.4f} m/px ({s0/0.3048*300:.0f} ft/in @300dpi)")

    # Build coarse-to-fine DT on TIGER boundary
    pad = 1000.0
    gx0, gy1 = xmin - pad, ymax + pad
    gw_m, gh_m = tw + 2 * pad, th_m + 2 * pad
    # Subsample contour points for fast optimization
    pts = cnt[::max(1, len(cnt) // 1400)]
    cx_p, cy_p = pts[:, 0].mean(), pts[:, 1].mean()
    cx_m, cy_m = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    # Search theta in [+7, +17] CCW (Harmony township borders are ~+10.8° CCW)
    best = (-1.0, None)
    for res, sig, th_rng, s_rng, shift_rng, step_shift in [
        (25.0, 2.5, np.arange(7.0, 17.5, 0.5), np.linspace(0.88, 1.12, 19), 500.0, 75.0),
        (10.0, 2.0, None, None, None, None),
        (5.0,  2.0, None, None, None, None),
    ]:
        cw, ch = int(math.ceil(gw_m / res)), int(math.ceil(gh_m / res))
        b_mask = _rasterize_geoms([b_utm.exterior], gx0, gy1, res, cw, ch, thickness=1)
        score_map = _make_dt_score(b_mask, sig)

        if best[1] is None:
            # Global grid search over theta and scale centered on bbox center
            for th_deg in th_rng:
                th = math.radians(th_deg)
                c, sn = math.cos(th), math.sin(th)
                ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
                vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
                for sf in s_rng:
                    s = s0 * sf
                    bx = (cx_m + s * ux - gx0) / res
                    by = (gy1 - (cy_m + s * vy)) / res
                    ix = np.rint(bx).astype(np.int32)
                    iy = np.rint(by).astype(np.int32)
                    ok = (ix >= 0) & (ix < cw) & (iy >= 0) & (iy < ch)
                    sc = float(score_map[iy[ok], ix[ok]].sum()) / len(pts)
                    if sc > best[0]:
                        best = (sc, (s, th_deg, cx_m, cy_m))
            # Refine shift
            s, th_deg, mx, my = best[1]
            th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
            ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
            vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
            for dx in np.arange(-shift_rng, shift_rng + 1, step_shift):
                for dy in np.arange(-shift_rng, shift_rng + 1, step_shift):
                    ix = np.rint((mx + dx + s * ux - gx0) / res).astype(np.int32)
                    iy = np.rint((gy1 - (my + dy + s * vy)) / res).astype(np.int32)
                    ok = (ix >= 0) & (ix < cw) & (iy >= 0) & (iy < ch)
                    sc = float(score_map[iy[ok], ix[ok]].sum()) / len(pts)
                    if sc > best[0]:
                        best = (sc, (s, th_deg, mx + dx, my + dy))
        else:
            s_cur, th_cur, mx_cur, my_cur = best[1]
            dth = 1.5 if res == 10.0 else 0.5
            sth = 0.2 if res == 10.0 else 0.05
            ds = 0.04 if res == 10.0 else 0.015
            nss = 9
            sh = 120.0 if res == 10.0 else 40.0
            st = 30.0 if res == 10.0 else 10.0
            for th_deg in np.arange(th_cur - dth, th_cur + dth + 1e-6, sth):
                th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
                ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
                vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
                for sf in np.linspace(1 - ds, 1 + ds, nss):
                    s = s_cur * sf
                    ix = np.rint((mx_cur + s * ux - gx0) / res).astype(np.int32)
                    iy = np.rint((gy1 - (my_cur + s * vy)) / res).astype(np.int32)
                    ok = (ix >= 0) & (ix < cw) & (iy >= 0) & (iy < ch)
                    sc = float(score_map[iy[ok], ix[ok]].sum()) / len(pts)
                    if sc > best[0]:
                        best = (sc, (s, th_deg, mx_cur, my_cur))
            s, th_deg, mx, my = best[1]
            th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
            ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
            vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
            for dx in np.arange(-sh, sh + 1e-6, st):
                for dy in np.arange(-sh, sh + 1e-6, st):
                    ix = np.rint((mx + dx + s * ux - gx0) / res).astype(np.int32)
                    iy = np.rint((gy1 - (my + dy + s * vy)) / res).astype(np.int32)
                    ok = (ix >= 0) & (ix < cw) & (iy >= 0) & (iy < ch)
                    sc = float(score_map[iy[ok], ix[ok]].sum()) / len(pts)
                    if sc > best[0]:
                        best = (sc, (s, th_deg, mx + dx, my + dy))

    s, th_deg, mx, my = best[1]
    th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
    # Compute tx, ty for origin (0, 0)
    tx = mx - s * (cx_p * c + cy_p * sn)
    ty = my - s * (cx_p * sn - cy_p * c)
    tr = {
        "scale_m_per_px": float(s),
        "ft_per_in_300dpi": round(float(s / 0.3048 * 300), 1),
        "theta_ccw_deg": round(float(th_deg), 4),
        "tx": float(tx),
        "ty": float(ty),
        "score": round(float(best[0]), 4),
    }
    # Compute residual distances from INDEX outer contour to TIGER boundary
    bx, by = _pix_to_utm(pts[:, 0], pts[:, 1], tr)
    from shapely.geometry import Point
    dists = [b_utm.exterior.distance(Point(x, y)) for x, y in zip(bx, by)]
    tr["bdy_med_m"] = round(float(np.median(dists)), 2)
    tr["bdy_p90_m"] = round(float(np.percentile(dists, 90)), 2)
    print(f"INDEX fitted: score={tr['score']:.4f}, scale={tr['scale_m_per_px']:.4f} m/px ({tr['ft_per_in_300dpi']} ft/in), "
          f"theta={tr['theta_ccw_deg']}°, bdy med={tr['bdy_med_m']} m, p90={tr['bdy_p90_m']} m")

    # Save QA plot
    fig, ax = plt.subplots(figsize=(10, 10), dpi=140)
    # Draw index ink subsampled
    small = cv2.resize(idx_clean, (1200, int(1200 * idx_clean.shape[0] / idx_clean.shape[1])), interpolation=cv2.INTER_AREA)
    sc_r = idx_clean.shape[1] / small.shape[1]
    ys, xs = np.where(small < 200)
    ix, iy = _pix_to_utm(xs * sc_r, ys * sc_r, tr)
    ax.scatter(ix, iy, s=0.15, c="#333333", alpha=0.6, label="INDEX.pdf")
    bx_t, by_t = b_utm.exterior.xy
    ax.plot(bx_t, by_t, color="#d62728", linewidth=1.6, label="TIGER boundary")
    for ls in roads:
        rx, ry = ls.xy
        ax.plot(rx, ry, color="#1f77b4", linewidth=0.5, alpha=0.5)
    for ls in water:
        wx, wy = ls.xy
        ax.plot(wx, wy, color="#17becf", linewidth=0.7, alpha=0.7)
    ax.set_aspect("equal")
    ax.set_xlim(xmin - 500, xmax + 500)
    ax.set_ylim(ymin - 500, ymax + 500)
    ax.legend(loc="lower left")
    ax.set_title(f"INDEX.pdf georef: theta={tr['theta_ccw_deg']}°, scale={tr['ft_per_in_300dpi']} ft/in, bdy med={tr['bdy_med_m']} m")
    fig.tight_layout()
    fig.savefig(os.path.join(C.QA_DIR, "index_georef_check.png"))
    plt.close(fig)
    return tr


def _extract_sheet_ink_pts(clean_path: str, max_pts: int = 2500, downsample: int = 4):
    """Extract ink pixels (and outer silhouette contour) for fast chamfer matching."""
    gray = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    small = cv2.resize(gray, (w // downsample, h // downsample), interpolation=cv2.INTER_AREA)
    # Remove tiny text specks by keeping components >= 40 px on downsampled image
    bw = (small < 215).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros_like(bw)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            keep[labels == i] = 1
    # Also compute outer silhouette contour of the main ink mass (closed heavily)
    closed = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    ys, xs = np.where(keep > 0)
    if len(xs) > max_pts:
        idx = np.linspace(0, len(xs) - 1, max_pts, dtype=int)
        xs, ys = xs[idx], ys[idx]
    pts_line = np.column_stack([xs * downsample, ys * downsample]).astype(np.float64)
    # Centroid of active drawing
    ys_c, xs_c = np.where(closed > 0)
    cx, cy = float(xs_c.mean() * downsample), float(ys_c.mean() * downsample)
    bbox = (float(xs_c.min() * downsample), float(ys_c.min() * downsample),
            float(xs_c.max() * downsample), float(ys_c.max() * downsample))
    return pts_line, (cx, cy), bbox


# Approximate sheet center fractions (fx from W->E, fy from N->S) inside Harmony town bbox,
# measured from georef_mosaic + INDEX.pdf!
SHEET_INDEX_FRAC = {
    "1":  (0.11, 0.23),
    "2":  (0.24, 0.18),
    "3":  (0.26, 0.30),
    "4":  (0.24, 0.49),
    "5":  (0.19, 0.72),
    "6":  (0.16, 0.90),
    "8":  (0.47, 0.22),
    "9":  (0.46, 0.56),
    "10": (0.51, 0.79),
    "11": (0.78, 0.14),
    "12": (0.76, 0.36),
    "13": (0.69, 0.58),
    "14": (0.74, 0.80),
    "16": (0.91, 0.58),
    "17": (0.87, 0.78),
    "18": (0.46, 0.47),
}


def _build_target_lines(b_utm, roads, streams, water, sheet_id: str):
    """Compose target reference linework for chamfer matching.
    Town-edge sheets strongly benefit from boundary + roads + streams + water.
    Interior sheets use roads + streams + water (plus town boundary weighted lightly).
    """
    all_lines = [b_utm.exterior] + roads + streams + water
    # Weight via thickness: roads & boundary & water are crispest
    return all_lines


def _fit_sheet(sheet_id: str, meta: dict, b_utm: Polygon, roads, streams, water,
               index_theta: float) -> dict:
    clean_path = meta["clean_path"]
    s_nom = meta["scale_m_per_px"]
    is_village = meta["role"] == "village"
    pts, (cx_p, cy_p), pb = _extract_sheet_ink_pts(clean_path, max_pts=3000 if not is_village else 3500, downsample=4)

    xmin, ymin, xmax, ymax = b_utm.bounds
    tw, th_m = xmax - xmin, ymax - ymin

    # Prior center from INDEX.pdf fraction
    fx, fy = SHEET_INDEX_FRAC[sheet_id]
    mx0 = xmin + fx * tw
    my0 = ymax - fy * th_m

    # Sheet physical size at nominal scale
    sw_m = (pb[2] - pb[0]) * s_nom
    sh_m = (pb[3] - pb[1]) * s_nom

    # Build a single reusable score map for the town + buffer at coarse, med, fine
    pad = 1200.0
    gx0, gy1 = xmin - pad, ymax + pad
    gw_m, gh_m = tw + 2 * pad, th_m + 2 * pad

    # Target geometries: roads + streams + water + town boundary
    all_lines = [b_utm.exterior] + roads + streams + water
    # For village map 18, emphasize roads & streams (no town boundary on Map 18!)
    if is_village:
        primary_lines = roads + streams
    else:
        primary_lines = [b_utm.exterior] + roads + streams + water

    # Use weighted score map: roads/boundary/water=1.0, streams=0.8
    def make_map(res, sig):
        cw, ch = int(math.ceil(gw_m / res)), int(math.ceil(gh_m / res))
        m_bdy = _rasterize_geoms([b_utm.exterior], gx0, gy1, res, cw, ch, 1)
        m_rd = _rasterize_geoms(roads, gx0, gy1, res, cw, ch, 1)
        m_st = _rasterize_geoms(streams, gx0, gy1, res, cw, ch, 1)
        m_wt = _rasterize_geoms(water, gx0, gy1, res, cw, ch, 1)
        sc_bdy = _make_dt_score(m_bdy, sig)
        sc_rd = _make_dt_score(m_rd, sig)
        sc_st = _make_dt_score(m_st, sig)
        sc_wt = _make_dt_score(m_wt, sig)
        if is_village:
            # Village roads are dense and unmistakable!
            return np.maximum(sc_rd, 0.8 * sc_st), cw, ch
        return np.maximum.reduce([sc_bdy, sc_rd, 0.85 * sc_st, 0.95 * sc_wt]), cw, ch

    # Stage A: coarse search using template-matching-style vectorization over (dx, dy)
    # Wait: even cleaner & MUCH faster: use cv2.matchTemplate on rasterized sheet ink vs score_map!
    def search_stage(res, sig, thetas, scales, cx_center, cy_center, half_win_m):
        smap, cw, ch = make_map(res, sig)
        # Crop score map to search window around expected sheet extent
        wx0 = max(gx0, cx_center - sw_m * 0.65 - half_win_m)
        wx1 = min(gx0 + cw * res, cx_center + sw_m * 0.65 + half_win_m)
        wy0 = max(gy1 - ch * res, cy_center - sh_m * 0.65 - half_win_m)
        wy1 = min(gy1, cy_center + sh_m * 0.65 + half_win_m)
        c0 = max(0, int((wx0 - gx0) / res))
        c1 = min(cw, int(math.ceil((wx1 - gx0) / res)))
        r0 = max(0, int((gy1 - wy1) / res))
        r1 = min(ch, int(math.ceil((gy1 - wy0) / res)))
        sub_map = smap[r0:r1, c0:c1]
        sub_x0 = gx0 + c0 * res
        sub_y1 = gy1 - r0 * res
        best_sc = -1.0
        best_p = None
        for th_deg in thetas:
            th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
            ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
            vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
            for s in scales:
                # Build tight binary template of rotated & scaled ink points
                rx = s * ux / res
                ry = -s * vy / res
                ix0, iy0 = int(math.floor(rx.min())), int(math.floor(ry.min()))
                ix1, iy1 = int(math.ceil(rx.max())), int(math.ceil(ry.max()))
                tw_p = ix1 - ix0 + 1
                th_p = iy1 - iy0 + 1
                if tw_p >= sub_map.shape[1] or th_p >= sub_map.shape[0] or tw_p < 5 or th_p < 5:
                    continue
                tmpl = np.zeros((th_p, tw_p), dtype=np.float32)
                tx_i = np.clip(np.rint(rx - ix0).astype(np.int32), 0, tw_p - 1)
                ty_i = np.clip(np.rint(ry - iy0).astype(np.int32), 0, th_p - 1)
                tmpl[ty_i, tx_i] = 1.0
                n_on = float(tmpl.sum())
                if n_on < 10:
                    continue
                corr = cv2.matchTemplate(sub_map, tmpl, cv2.TM_CCORR)
                _, max_v, _, max_loc = cv2.minMaxLoc(corr)
                sc = max_v / n_on
                if sc > best_sc:
                    best_sc = sc
                    # Template pixel (0,0) corresponds to (sub_x0 + max_loc[0]*res, sub_y1 - max_loc[1]*res)
                    # Origin (cx_p, cy_p) sits at (-ix0, -iy0) inside template
                    mx = sub_x0 + (max_loc[0] - ix0) * res
                    my = sub_y1 - (max_loc[1] - iy0) * res
                    best_p = (s, float(th_deg), float(mx), float(my))
        return best_sc, best_p

    # Approximate sheet center fractions (fx from W->E, fy from N->S) inside Harmony town bbox,
    # tighter bounds so edge sheets (1, 2, 17) never wander onto neighbors!
    # Also enforce physical scale tightly near 1"=660' (rural) / 1"=220' (village)
    if is_village:
        sc1, p1 = search_stage(
            res=8.0, sig=2.5,
            thetas=np.arange(6.0, 14.1, 0.5),
            scales=s_nom * np.linspace(0.96, 1.04, 9),
            cx_center=mx0, cy_center=my0, half_win_m=700.0,
        )
        sc2, p2 = search_stage(
            res=4.0, sig=2.0,
            thetas=np.arange(p1[1] - 1.0, p1[1] + 1.05, 0.2),
            scales=p1[0] * np.linspace(0.97, 1.03, 7),
            cx_center=p1[2], cy_center=p1[3], half_win_m=150.0,
        )
        sc3, p3 = search_stage(
            res=2.0, sig=2.0,
            thetas=np.arange(p2[1] - 0.4, p2[1] + 0.45, 0.1),
            scales=p2[0] * np.linspace(0.985, 1.015, 7),
            cx_center=p2[2], cy_center=p2[3], half_win_m=50.0,
        )
    else:
        win1 = 700.0 if sheet_id in ("1", "2", "6", "11", "16", "17") else 900.0
        sc1, p1 = search_stage(
            res=20.0, sig=2.5,
            thetas=np.arange(9.5, 13.0, 0.25),
            scales=s_nom * np.linspace(0.96, 1.04, 9),
            cx_center=mx0, cy_center=my0, half_win_m=win1,
        )
        sc2, p2 = search_stage(
            res=8.0, sig=2.2,
            thetas=np.arange(p1[1] - 0.8, p1[1] + 0.85, 0.15),
            scales=p1[0] * np.linspace(0.975, 1.025, 11),
            cx_center=p1[2], cy_center=p1[3], half_win_m=240.0,
        )
        sc3, p3 = search_stage(
            res=4.0, sig=2.0,
            thetas=np.arange(p2[1] - 0.35, p2[1] + 0.40, 0.05),
            scales=p2[0] * np.linspace(0.988, 1.012, 9),
            cx_center=p2[2], cy_center=p2[3], half_win_m=70.0,
        )

    s, th_deg, mx, my = p3
    th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
    tx = mx - s * (cx_p * c + cy_p * sn)
    ty = my - s * (cx_p * sn - cy_p * c)
    tr = {
        "scale_m_per_px": float(s),
        "scale_ratio_to_nom": round(float(s / s_nom), 4),
        "ft_per_in_300dpi": round(float(s / 0.3048 * 300), 1),
        "theta_ccw_deg": round(float(th_deg), 4),
        "tx": float(tx),
        "ty": float(ty),
        "score": round(float(sc3), 4),
    }

    # Measure residual: fraction of TIGER road/boundary points inside sheet extent close to ink
    gray = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    ink_dt = cv2.distanceTransform(np.where(gray < 200, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    # Sample TIGER points that map inside [0..w, 0..h]
    inv_c, inv_sn = math.cos(-th), math.sin(-th)
    rd_dists = []
    for ls in roads:
        coords = np.asarray(ls.coords)
        for i in range(0, len(coords), 1):
            dx = (coords[i, 0] - tx) / s
            dy = (coords[i, 1] - ty) / s
            px = dx * c + dy * sn
            py = dx * sn - dy * c
            if 50 <= px < w - 50 and 50 <= py < h - 50:
                rd_dists.append(float(ink_dt[int(py), int(px)]) * s)
    if rd_dists:
        tr["tiger_road_med_m"] = round(float(np.median(rd_dists)), 2)
        tr["tiger_road_p75_m"] = round(float(np.percentile(rd_dists, 75)), 2)
    print(f"map_{sheet_id:3s}: score={tr['score']:.4f}  scale={tr['ft_per_in_300dpi']:5.1f} ft/in (x{tr['scale_ratio_to_nom']:.3f})  "
          f"theta={tr['theta_ccw_deg']:+6.2f}°  rd_med={tr.get('tiger_road_med_m', 'n/a')} m  rd_p75={tr.get('tiger_road_p75_m', 'n/a')} m")
    return tr


def _fit_inset(inset_id: str, parent_id: str, meta: dict, parent_meta: dict, parent_tr: dict,
               roi_on_parent: tuple[int, int, int, int], b_utm, roads, streams, water) -> dict:
    """Register a detail inset (map_10_inset, map_17_inset) directly to the shoreline/roads
    of its already-georeferenced parent sheet (and TIGER water/roads)."""
    x0, y0, x1, y1 = roi_on_parent
    s_p = parent_tr["scale_m_per_px"]
    # Compute UTM center of the parent ROI
    cx_m, cy_m = _pix_to_utm(np.array([0.5 * (x0 + x1)]), np.array([0.5 * (y0 + y1)]), parent_tr)
    cx_m, cy_m = float(cx_m[0]), float(cy_m[0])

    # Build a crisp target score map from parent ROI ink + TIGER water/roads
    parent_gray = cv2.imread(parent_meta["raw_path"], cv2.IMREAD_GRAYSCALE)
    sub = parent_gray[y0:y1, x0:x1]
    res = 2.0
    pad_m = 250.0
    half_w = 0.5 * (x1 - x0) * s_p + pad_m
    half_h = 0.5 * (y1 - y0) * s_p + pad_m
    gx0, gy1 = cx_m - half_w, cy_m + half_h
    cw, ch = int(math.ceil(2 * half_w / res)), int(math.ceil(2 * half_h / res))
    target = np.zeros((ch, cw), dtype=np.uint8)
    ys, xs = np.where(sub < 180)
    if len(xs):
        X_p, Y_p = _pix_to_utm(xs + x0, ys + y0, parent_tr)
        ix = np.clip(np.rint((X_p - gx0) / res).astype(np.int32), 0, cw - 1)
        iy = np.clip(np.rint((gy1 - Y_p) / res).astype(np.int32), 0, ch - 1)
        target[iy, ix] = 255
    # Also add TIGER roads & water shoreline
    rd_m = _rasterize_geoms(roads + water, gx0, gy1, res, cw, ch, 1)
    smap = np.maximum(_make_dt_score(target, 2.5), 0.7 * _make_dt_score(rd_m, 3.0))

    pts, (cx_p, cy_p), _ = _extract_sheet_ink_pts(meta["clean_path"], max_pts=2500, downsample=3)
    s_nom = meta["scale_m_per_px"]
    th0 = parent_tr["theta_ccw_deg"]

    # Map_10_inset has printed SCALE: 1"=220'; Map_17_inset has unprinted scale (~1"=220' to 330')
    scales = (
        s_nom * np.linspace(0.92, 1.08, 9)
        if inset_id == "10_inset"
        else s_nom * np.linspace(0.75, 1.65, 19)
    )
    best = (-1.0, None)
    for th_deg in np.arange(th0 - 4.0, th0 + 4.1, 0.5):
        th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
        ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
        vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
        for s in scales:
            rx = s * ux / res
            ry = -s * vy / res
            ix0, iy0 = int(math.floor(rx.min())), int(math.floor(ry.min()))
            ix1, iy1 = int(math.ceil(rx.max())), int(math.ceil(ry.max()))
            tw_p, th_p = ix1 - ix0 + 1, iy1 - iy0 + 1
            if tw_p >= cw or th_p >= ch or tw_p < 5 or th_p < 5:
                continue
            tmpl = np.zeros((th_p, tw_p), dtype=np.float32)
            tx_i = np.clip(np.rint(rx - ix0).astype(np.int32), 0, tw_p - 1)
            ty_i = np.clip(np.rint(ry - iy0).astype(np.int32), 0, th_p - 1)
            tmpl[ty_i, tx_i] = 1.0
            n_on = float(tmpl.sum())
            if n_on < 10:
                continue
            corr = cv2.matchTemplate(smap, tmpl, cv2.TM_CCORR)
            _, max_v, _, max_loc = cv2.minMaxLoc(corr)
            sc = max_v / n_on
            if sc > best[0]:
                mx = gx0 + (max_loc[0] - ix0) * res
                my = gy1 - (max_loc[1] - iy0) * res
                best = (sc, (s, float(th_deg), float(mx), float(my)))
    # Refine around best
    s0, th_c, mx0, my0 = best[1]
    best2 = best
    for th_deg in np.arange(th_c - 0.8, th_c + 0.85, 0.1):
        th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
        ux = (pts[:, 0] - cx_p) * c + (pts[:, 1] - cy_p) * sn
        vy = (pts[:, 0] - cx_p) * sn - (pts[:, 1] - cy_p) * c
        for s in s0 * np.linspace(0.95, 1.05, 11):
            rx = s * ux / res
            ry = -s * vy / res
            ix0, iy0 = int(math.floor(rx.min())), int(math.floor(ry.min()))
            ix1, iy1 = int(math.ceil(rx.max())), int(math.ceil(ry.max()))
            tw_p, th_p = ix1 - ix0 + 1, iy1 - iy0 + 1
            if tw_p >= cw or th_p >= ch or tw_p < 5 or th_p < 5:
                continue
            tmpl = np.zeros((th_p, tw_p), dtype=np.float32)
            tx_i = np.clip(np.rint(rx - ix0).astype(np.int32), 0, tw_p - 1)
            ty_i = np.clip(np.rint(ry - iy0).astype(np.int32), 0, th_p - 1)
            tmpl[ty_i, tx_i] = 1.0
            n_on = float(tmpl.sum())
            if n_on < 10:
                continue
            corr = cv2.matchTemplate(smap, tmpl, cv2.TM_CCORR)
            _, max_v, _, max_loc = cv2.minMaxLoc(corr)
            sc = max_v / n_on
            if sc > best2[0]:
                mx = gx0 + (max_loc[0] - ix0) * res
                my = gy1 - (max_loc[1] - iy0) * res
                best2 = (sc, (s, float(th_deg), float(mx), float(my)))

    s, th_deg, mx, my = best2[1]
    th = math.radians(th_deg); c, sn = math.cos(th), math.sin(th)
    tx = mx - s * (cx_p * c + cy_p * sn)
    ty = my - s * (cx_p * sn - cy_p * c)
    tr = {
        "scale_m_per_px": float(s),
        "scale_ratio_to_nom": round(float(s / s_nom), 4),
        "ft_per_in_300dpi": round(float(s / 0.3048 * 300), 1),
        "theta_ccw_deg": round(float(th_deg), 4),
        "tx": float(tx),
        "ty": float(ty),
        "score": round(float(best2[0]), 4),
    }
    print(f"map_{inset_id:8s}: score={tr['score']:.4f}  scale={tr['ft_per_in_300dpi']:5.1f} ft/in (x{tr['scale_ratio_to_nom']:.3f})  theta={tr['theta_ccw_deg']:+6.2f}°")
    return tr


def main():
    C.ensure_dirs()
    manifest = json.load(open(C.MANIFEST_JSON))
    b_utm = load_cousub_utm()
    roads = _load_lines_utm(C.ROADS_GEO)
    streams = _load_lines_utm(C.STREAMS_GEO)
    water = _load_lines_utm(C.WATER_GEO)

    idx_tr = _fit_index(b_utm, roads, streams, water)
    transforms = {"index": idx_tr, "sheets": {}}

    main_ids = [s["id"] for s in C.SHEET_DEFS if s["role"] != "inset"]
    for sid in main_ids:
        tr = _fit_sheet(sid, manifest["sheets"][sid], b_utm, roads, streams, water, idx_tr["theta_ccw_deg"])
        transforms["sheets"][sid] = tr

    # Fit the 2 shoreline detail insets directly to their parent sheet geometry
    inset_specs = [
        ("10_inset", "10", (3350, 4450, 4150, 5200)),
        ("17_inset", "17", (450, 4700, 3100, 5500)),
    ]
    for iid, pid, roi in inset_specs:
        tr = _fit_inset(iid, pid, manifest["sheets"][iid], manifest["sheets"][pid], transforms["sheets"][pid], roi, b_utm, roads, streams, water)
        transforms["sheets"][iid] = tr

    with open(C.GEOREF_JSON, "w") as f:
        json.dump(transforms, f, indent=2)

    # Render full mosaic QA plot
    fig, ax = plt.subplots(figsize=(16, 16), dpi=150)
    cmap = plt.cm.tab20
    for k, sid in enumerate(main_ids):
        tr = transforms["sheets"][sid]
        gray = cv2.imread(manifest["sheets"][sid]["clean_path"], cv2.IMREAD_GRAYSCALE)
        ds = 10 if sid != "18" else 16
        small = cv2.resize(gray, (gray.shape[1] // ds, gray.shape[0] // ds), interpolation=cv2.INTER_AREA)
        ys, xs = np.where(small < 190)
        if len(xs) > 15000:
            sel = np.linspace(0, len(xs) - 1, 15000, dtype=int)
            xs, ys = xs[sel], ys[sel]
        px, py = xs * ds, ys * ds
        X, Y = _pix_to_utm(px, py, tr)
        ax.scatter(X, Y, s=0.12, color=cmap(k % 20), alpha=0.55)
        ax.text(float(np.median(X)), float(np.median(Y)), sid, fontsize=11, fontweight="bold",
                color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, ec="none"))

    bx, by = b_utm.exterior.xy
    ax.plot(bx, by, color="#d62728", linewidth=1.8, label="TIGER boundary")
    for ls in roads:
        rx, ry = ls.xy
        ax.plot(rx, ry, color="#000000", linewidth=0.45, alpha=0.6)
    for ls in water:
        wx, wy = ls.xy
        ax.plot(wx, wy, color="#17becf", linewidth=0.7, alpha=0.8)

    xmin, ymin, xmax, ymax = b_utm.bounds
    ax.set_xlim(xmin - 500, xmax + 500)
    ax.set_ylim(ymin - 500, ymax + 500)
    ax.set_aspect("equal")
    ax.set_title("Harmony, ME — Georeferenced 16-sheet mosaic vs TIGER boundary/roads/water", fontsize=12)
    fig.tight_layout()
    out_png = os.path.join(C.QA_DIR, "georef_mosaic.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved {out_png} and {C.GEOREF_JSON}")


if __name__ == "__main__":
    main()
