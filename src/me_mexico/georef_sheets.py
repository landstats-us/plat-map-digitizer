"""Georeference all 27 Mexico, ME tax-map sheets directly to TIGER 2024 UTM 19N.

Seeds each sheet's position from its pixel center on the georeferenced index map
(basemap_transform.json), its scale from the printed sheet scale (1"=500'/100'/200'),
and its rotation from the printed north arrow (~+34 deg CW from image UP).
Refines (px_per_m, deg, cx, cy) via staged inverse-Chamfer alignment of TIGER
roads + hydro + town boundary onto the sheet's ink distance transform.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, box
import config as C
import geo_utils as G

# Sheet label centers read from qa/mexico/index_grid.png (3618 x 2124 px)
INDEX_CENTERS_PX = {
    "1":  (2780, 1340),
    "2":  (2760, 960),
    "3":  (2300, 1280),
    "4":  (2260, 660),
    "5":  (1580, 1480),
    "6":  (1520, 650),
    "7":  (1000, 1480),
    "8":  (1030, 910),
    "9":  (480, 1740),
    "10": (3060, 840),
    "11": (2740, 1595),
    "12": (2620, 1625),
    "13": (2470, 1685),
    "14": (2320, 1690),
    "15": (2270, 1575),
    "16": (2150, 1675),
    "17": (2130, 1575),
    "18": (2040, 1730),
    "19": (2050, 1615),
    "20": (1895, 1795),
    "21": (1900, 1680),
    "22": (1760, 1805),
    "23": (1640, 1795),
    "24": (1500, 1880),
    "25": (1325, 1875),
    "26": (1125, 1790),
    "27": (800, 1685),
}


def sample_geom_pts(geom, step_m=15.0):
    pts = []
    if geom.is_empty:
        return pts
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


def px_to_utm_arr(u, v, M):
    return (
        M[0][0] * u + M[0][1] * v + M[0][2],
        M[1][0] * u + M[1][1] * v + M[1][2],
    )


def build_sheet_M_px_to_utm(px_per_m, deg, cx, cy, ref_utm):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    # utm -> px: u = sc*(c*dx + s*dy) + cx, v = sc*(s*dx - c*dy) + cy
    A_u2p = px_per_m * np.array([[c, s], [s, -c]], dtype=np.float64)
    A_p2u = np.linalg.inv(A_u2p)
    tx = ref_utm[0] - (A_p2u[0, 0] * cx + A_p2u[0, 1] * cy)
    ty = ref_utm[1] - (A_p2u[1, 0] * cx + A_p2u[1, 1] * cy)
    return [[float(A_p2u[0, 0]), float(A_p2u[0, 1]), float(tx)],
            [float(A_p2u[1, 0]), float(A_p2u[1, 1]), float(ty)]]


def georef_one(sheet: str, bdy, edges, tf_idx, na_dict):
    info = C.SHEETS[sheet]
    scale_ft = info["scale_ft_per_in"]
    dpi = C.RENDER_DPI_RURAL if int(sheet) <= 9 else C.RENDER_DPI_URBAN
    nom_m_per_px = (scale_ft * C.M_PER_FT) / dpi
    nom_px_per_m = 1.0 / nom_m_per_px

    im_full = cv2.imread(os.path.join(C.RENDERS_DIR, f"s{int(sheet):02d}.png"), cv2.IMREAD_GRAYSCALE)
    Hf, Wf = im_full.shape

    # Downsample for blazing fast chamfer fitting
    ds = 4 if int(sheet) <= 9 else 5
    im = cv2.resize(im_full, (Wf // ds, Hf // ds), interpolation=cv2.INTER_AREA)
    H, W = im.shape
    px_per_m_nom = nom_px_per_m / ds
    m_per_px_nom = 1.0 / px_per_m_nom

    # Mask out borders, legend, CAI logo, title block, and top-left north arrow
    mask = np.ones((H, W), dtype=np.uint8)
    mask[:int(H * 0.04), :] = 0
    mask[-int(H * 0.04):, :] = 0
    mask[:, :int(W * 0.04)] = 0
    mask[:, -int(W * 0.04):] = 0
    mask[int(H * 0.88):, :] = 0  # legend + CAI logo + title block along bottom strip!
    mask[:int(H * 0.28), :int(W * 0.14)] = 0  # north arrow

    ink = ((im < 200) & (mask > 0)).astype(np.uint8)
    # Remove isolated specks / very small components (keep >= 8 px)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(ink)
    ink_clean = np.zeros_like(ink)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 6:
            ink_clean[lbls == i] = 1

    # Ink centroid in downsampled image (rough anchor where drawn parcels lie)
    ys_i, xs_i = np.where(ink_clean > 0)
    # Bounding box of ink helps compute reasonable (cx, cy) search window
    ink_cx = float(np.median(xs_i))
    ink_cy = float(np.median(ys_i))

    max_dist_px = int(min(H, W) * 0.35)
    dist = np.minimum(cv2.distanceTransform(1 - ink_clean, cv2.DIST_L2, 3), float(max_dist_px)).astype(np.float32)

    # Approximate sheet center in UTM from index map
    M_idx = tf_idx["affine"]["M_px_to_utm"]
    iu, iv = INDEX_CENTERS_PX[sheet]
    ref_x, ref_y = px_to_utm_arr(iu, iv, M_idx)
    ref_utm = np.array([ref_x, ref_y])

    # Search radius around index center (generous because index labels aren't exact ink centroids)
    half_w_m = (W * m_per_px_nom) * 0.5
    half_h_m = (H * m_per_px_nom) * 0.5
    pad_m = max(half_w_m, half_h_m) * (1.1 if scale_ft == 500 else 1.5)
    clip_box = box(ref_x - half_w_m - pad_m, ref_y - half_h_m - pad_m,
                   ref_x + half_w_m + pad_m, ref_y + half_h_m + pad_m)

    step_m = 25.0 if scale_ft == 500 else (8.0 if scale_ft == 100 else 12.0)
    bdy_pts = sample_geom_pts(bdy.intersection(clip_box), step_m=step_m)
    road_pts = []
    hydro_pts = []
    for props, g in edges:
        if not g.intersects(clip_box):
            continue
        gc = g.intersection(clip_box)
        if props.get("roadflg") == "Y":
            road_pts.extend(sample_geom_pts(gc, step_m=step_m))
        if props.get("hydroflg") == "Y":
            hydro_pts.extend(sample_geom_pts(gc, step_m=step_m))

    bdy_arr = np.array(bdy_pts, dtype=np.float64) if bdy_pts else np.zeros((0, 2))
    road_arr = np.array(road_pts, dtype=np.float64) if road_pts else np.zeros((0, 2))
    hydro_arr = np.array(hydro_pts, dtype=np.float64) if hydro_pts else np.zeros((0, 2))

    # Build weighted point set focused on features inside a tighter expected window
    # Wait: for urban 1"=100' sheets, we want BOTH roads+hydro+bdy to sit inside the ink,
    # and we penalize out-of-bounds lightly so shifting ref_utm inside sheet works seamlessly!
    pts_list = []
    w_list = []
    if len(bdy_arr):
        pts_list.append(bdy_arr)
        w_list.append(np.full(len(bdy_arr), 2.5))
    if len(road_arr):
        pts_list.append(road_arr)
        w_list.append(np.full(len(road_arr), 1.5))
    if len(hydro_arr):
        pts_list.append(hydro_arr)
        w_list.append(np.full(len(hydro_arr), 1.0))
    all_pts = np.vstack(pts_list)
    all_w = np.concatenate(w_list)

    # IMPORTANT: for a small urban sheet clipped to a big pad_m, many points lie OUTSIDE the sheet!
    # So instead of uniform Chamfer over pad_m, only score points that fall inside the drawn
    # ink's convex/bounding region? No — use a smooth clipped distance AND reward in-frame hits,
    # i.e. evaluate on a tight box centered on ref_utm first, OR compute Chamfer on points falling
    # inside the masked image!Wait: if you let all points leave the frame, score gets fake low,
    # so enforce at least min_inlier fraction!
    tight_pad = max(half_w_m, half_h_m) * (0.85 if scale_ft == 500 else 0.75)
    tight_box = box(ref_x - tight_pad, ref_y - tight_pad, ref_x + tight_pad, ref_y + tight_pad)
    in_tight = np.array([tight_box.contains(Polygon()) or (
        ref_x - tight_pad <= p[0] <= ref_x + tight_pad and
        ref_y - tight_pad <= p[1] <= ref_y + tight_pad
    ) for p in all_pts], dtype=bool)
    core_pts = all_pts[in_tight] if in_tight.sum() >= 25 else all_pts
    core_w = all_w[in_tight] if in_tight.sum() >= 25 else all_w

    # Subsample for fast coarse grid
    stride = max(1, len(core_pts) // 250)
    sw_pts = core_pts[::stride]
    sw_w = core_w[::stride]

    # North arrow prior (tightly constrained because all Sewall sheets are ~29-37 deg and ~1.00x scale)
    na = na_dict.get(sheet)
    if na is not None and 27.0 <= na <= 40.0:
        deg_lo, deg_hi = na - 2.5, na + 2.5
        deg_cands = np.linspace(deg_lo, deg_hi, 6)
        deg0 = na
    else:
        deg_lo, deg_hi = 29.0, 38.0
        deg_cands = np.linspace(deg_lo, deg_hi, 10)
        deg0 = 33.5

    def utm_to_px(pts, sc, deg, cx, cy):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        dx = (pts[:, 0] - ref_x) * sc
        dy = (pts[:, 1] - ref_y) * sc
        u = c * dx + s * dy + cx
        v = s * dx - c * dy + cy
        return u, v

    # Note: in our sheet frame, `ref_utm` (the index label) maps somewhere near (W/2, H/2) or ink centroid
    # Let's check both (W/2, H/2) and a wide grid covering the whole sheet!
    def score(params, pts, w, clip_px=60.0):
        sc, deg, cx, cy = params
        if not (0.90 * px_per_m_nom <= sc <= 1.10 * px_per_m_nom):
            return 1e9
        u, v = utm_to_px(pts, sc, deg, cx, cy)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        valid = (ui >= int(W * 0.04)) & (ui < int(W * 0.96)) & (vi >= int(H * 0.04)) & (vi < int(H * 0.88))
        n_val = valid.sum()
        if n_val < max(15, int(0.15 * len(pts))):
            return clip_px * 2.0 + (len(pts) - n_val) * 0.5
        d = np.minimum(dist[vi[valid], ui[valid]], clip_px)
        # Prefer matches covering more of the core road/boundary points, while keeping Chamfer primary
        oob_pen = clip_px * 1.15
        return float((np.sum(d * w[valid]) + oob_pen * np.sum(w[~valid])) / np.sum(w))

    # Stage 1: coarse (cx, cy, deg) at nominal scale using sw_pts
    # Note: for urban sheets, some index labels sit near edge of sheet, so sweep a broad grid!
    xs_grid = np.linspace(W * 0.18, W * 0.82, 11)
    ys_grid = np.linspace(H * 0.15, H * 0.78, 10)
    best = (1e9, (px_per_m_nom, deg0, W * 0.5, H * 0.45))
    # Precompute rotated offsets for each deg candidate -> vectorized!
    dx0 = (sw_pts[:, 0] - ref_x) * px_per_m_nom
    dy0 = (sw_pts[:, 1] - ref_y) * px_per_m_nom
    w_sum = float(np.sum(sw_w))
    clip1 = 50.0 if scale_ft == 500 else 70.0
    oob1 = clip1 * 1.15
    for deg in deg_cands:
        rad = math.radians(float(deg))
        c, s = math.cos(rad), math.sin(rad)
        ru = c * dx0 + s * dy0
        rv = s * dx0 - c * dy0
        for cx in xs_grid:
            ui = np.rint(ru + cx).astype(np.int32)
            vx_ok = (ui >= int(W * 0.04)) & (ui < int(W * 0.96))
            for cy in ys_grid:
                vi = np.rint(rv + cy).astype(np.int32)
                ok = vx_ok & (vi >= int(H * 0.04)) & (vi < int(H * 0.88))
                n_ok = int(ok.sum())
                if n_ok < max(12, int(0.15 * len(sw_pts))):
                    continue
                d = np.minimum(dist[vi[ok], ui[ok]], clip1)
                val = (float(np.sum(d * sw_w[ok])) + oob1 * float(np.sum(sw_w[~ok]))) / w_sum
                if val < best[0]:
                    best = (val, (px_per_m_nom, float(deg), float(cx), float(cy)))

    # Stage 2: tighter grid around best using FULL core_pts (and also slightly wider ref_pts if sheet clipped)
    # Re-center clip points around the Stage 1 UTM center of the image!
    sc1, deg1, cx1, cy1 = best[1]
    M1 = build_sheet_M_px_to_utm(sc1, deg1, cx1, cy1, ref_utm)
    # Use a denser set of points inside the Stage 1 sheet footprint (shrunk slightly? no, exact sheet)
    ux_min, uy_min = px_to_utm_arr(W * 0.04, H * 0.04, M1)
    ux_max, uy_max = px_to_utm_arr(W * 0.96, H * 0.88, M1)
    c_u = [px_to_utm_arr(u, v, M1) for u, v in [(W*0.04, H*0.04), (W*0.96, H*0.04), (W*0.96, H*0.88), (W*0.04, H*0.88)]]
    s1_poly = Polygon(c_u).buffer(half_w_m * 0.35)
    stage2_pts = []
    stage2_w = []
    for cls, wt in [(bdy_arr, 3.0), (road_arr, 1.5), (hydro_arr, 1.0)]:
        if len(cls):
            keep = np.array([
                s1_poly.bounds[0] <= p[0] <= s1_poly.bounds[2] and
                s1_poly.bounds[1] <= p[1] <= s1_poly.bounds[3]
                for p in cls
            ], dtype=bool)
            if keep.any():
                stage2_pts.append(cls[keep])
                stage2_w.append(np.full(int(keep.sum()), wt))
    if stage2_pts:
        fine_pts = np.vstack(stage2_pts)
        fine_w = np.concatenate(stage2_w)
    else:
        fine_pts, fine_w = core_pts, core_w

    # Stage 2: local refinement over tight clip (in-frame points only for final precision!)
    def score_inframe(params, pts, w, clip_px=25.0):
        sc, deg, cx, cy = params
        if not (0.97 * px_per_m_nom <= sc <= 1.03 * px_per_m_nom):
            return 1e9
        if not (deg_lo <= deg <= deg_hi):
            return 1e9
        u, v = utm_to_px(pts, sc, deg, cx, cy)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        ok = (ui >= int(W * 0.04)) & (ui < int(W * 0.96)) & (vi >= int(H * 0.04)) & (vi < int(H * 0.88))
        if ok.sum() < max(12, int(0.20 * len(pts))):
            return 1e9
        d = np.minimum(dist[vi[ok], ui[ok]], clip_px)
        return float(np.average(d, weights=w[ok])) + 0.08 * clip_px * (1.0 - float(np.sum(w[ok]) / np.sum(w)))

    res1 = minimize(lambda p: score_inframe(p, fine_pts, fine_w, clip_px=35.0), best[1],
                    method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 600})
    res2 = minimize(lambda p: score_inframe(p, fine_pts, fine_w, clip_px=15.0), res1.x,
                    method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 600})

    sc_f, deg_f, cx_f, cy_f = [float(v) for v in res2.x]
    # Convert back to FULL-resolution pixel coords (multiply px coords by ds, divide sc by ds)
    sc_full = sc_f * ds
    cx_full = cx_f * ds
    cy_full = cy_f * ds
    M_full = build_sheet_M_px_to_utm(sc_full, deg_f, cx_full, cy_full, ref_utm)

    # Compute diagnostics
    m_per_px_full = 1.0 / sc_full
    scale_ratio = sc_full / nom_px_per_m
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

    # Build QA thumbnail
    vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    for arr, col, r in [(bdy_arr, (0, 0, 255), 3), (road_arr, (255, 80, 0), 2), (hydro_arr, (0, 170, 0), 2)]:
        if len(arr):
            u, v = utm_to_px(arr, sc_f, deg_f, cx_f, cy_f)
            for x, y in zip(np.rint(u).astype(np.int32), np.rint(v).astype(np.int32)):
                if 0 <= x < W and 0 <= y < H:
                    cv2.circle(vis, (int(x), int(y)), r, col, -1)
    thumb = cv2.resize(vis, (420, 336), interpolation=cv2.INTER_AREA)

    res_info = {
        "sheet": sheet,
        "scale_ft_per_in": scale_ft,
        "dpi": dpi,
        "width": Wf,
        "height": Hf,
        "m_per_px": round(m_per_px_full, 6),
        "px_per_m": round(sc_full, 6),
        "scale_ratio_vs_nom": round(scale_ratio, 4),
        "deg": round(deg_f, 3),
        "north_arrow_prior": na,
        "ref_utm": [round(float(ref_x), 2), round(float(ref_y), 2)],
        "cx_full": round(cx_full, 2),
        "cy_full": round(cy_full, 2),
        "M_px_to_utm": M_full,
        "score_ds_px": round(float(res2.fun), 2),
        "residuals": stats_cls,
    }
    print(f"s{int(sheet):02d} ({scale_ft:3d}'/in): deg={deg_f:6.2f} (na={na}) sc_mul={scale_ratio:.4f} score={res2.fun:.2f}px  {stats_cls}")
    return res_info, thumb


def main():
    C.ensure_dirs()
    tf_idx = json.load(open(os.path.join(C.WORK_DIR, "basemap_transform.json")))
    na_dict = json.load(open(os.path.join(C.WORK_DIR, "north_arrows.json")))
    bdy = G.load_cousub_utm()
    edges = G.load_geojson_geoms_utm(os.path.join(C.REF_DIR, "mexico_edges.geojson"))

    results = {}
    thumbs = []
    for s in C.ALL_SHEETS:
        info, thumb = georef_one(s, bdy, edges, tf_idx, na_dict)
        results[s] = info
        thumbs.append((s, thumb, info))

    with open(C.GEOREF_JSON, "w") as f:
        json.dump(results, f, indent=2)

    # Save 6x5 QA grid
    tw, th = 420, 356
    cols, rows = 6, 5
    grid = np.full((rows * th, cols * tw, 3), 240, dtype=np.uint8)
    for i, (s, thumb, info) in enumerate(thumbs):
        r, c = divmod(i, cols)
        grid[r * th + 20:r * th + 20 + thumb.shape[0], c * tw:c * tw + thumb.shape[1]] = thumb
        med_r = info["residuals"].get("roads", {}).get("med_m", "-")
        med_b = info["residuals"].get("boundary", {}).get("med_m", "-")
        txt = f"s{int(s):02d} {info['scale_ft_per_in']}' deg={info['deg']:.1f} r={med_r}m b={med_b}m"
        cv2.putText(grid, txt, (c * tw + 4, r * th + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_mosaic_check.png"), grid)
    print(f"Saved {C.GEOREF_JSON} and qa/mexico/georef_mosaic_check.png")


if __name__ == "__main__":
    main()
