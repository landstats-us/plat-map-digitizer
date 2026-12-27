"""Stage 2: Georeference TOWN-OF-MERCER-INDEX.pdf to EPSG:26919 (NAD83 / UTM 19N)
and register every SHEET-1..15 PDF into the INDEX coordinate frame (hence UTM 19N).

Step 2a: INDEX -> UTM 19N
  - Match dense samples of the INDEX `town` boundary (black w=2.04) against the TIGER
    `mercer_boundary.geojson` (EPSG:26919) using a 4-DOF similarity transform seeded by
    the known scale (`vp_X * 0.3048006096 m/pt`) and centroid, followed by trimmed ICP.
  - Note: also compare fitted similarity scale to the PDF /VP scale (should agree within <0.5%)
    and test an optional affine / mild TPS refinement if residual warrants it.

Step 2b: SHEET-i -> INDEX
  - Known scale ratio: `s_i = vp_scale_i / INDEX_SCALE_FT_PER_PT`.
  - Match each sheet's `water` + `road` + `town` + `parcel` points against the corresponding
    INDEX layers using coarse rotation sweep (or exact north-arrow angle check!) + 2D
    translation cross-correlation on a rasterized chamfer/binary grid, refined with trimmed ICP.

Outputs:
  * data/mercer/intermediate/georef_index.json
  * data/mercer/intermediate/georef_sheets.json
  * qa/mercer/georef_check.png
"""
from __future__ import annotations
import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
import config as C
import geo_utils as G


def sample_segments(segs: list[list[float]], step: float) -> np.ndarray:
    pts = []
    for x1, y1, x2, y2 in segs:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        n = max(1, int(math.ceil(L / step)))
        ts = np.linspace(0.0, 1.0, n + 1)
        xs = x1 + ts * dx
        ys = y1 + ts * dy
        pts.append(np.column_stack([xs, ys]))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.vstack(pts)


def sample_ring(geom, step: float) -> np.ndarray:
    pts = []
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for p in polys:
        ls = LineString(p.exterior.coords)
        L = ls.length
        n = max(10, int(math.ceil(L / step)))
        for d in np.linspace(0.0, L, n, endpoint=False):
            pt = ls.interpolate(d)
            pts.append((pt.x, pt.y))
    return np.asarray(pts, dtype=float)


def apply_sim(pts: np.ndarray, params: dict) -> np.ndarray:
    s = params["scale"]
    th = math.radians(params["theta_deg"])
    c, sn = math.cos(th), math.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    t = np.array([params["tx"], params["ty"]])
    return s * (pts @ R.T) + t


def fit_similarity_icp(src_pts: np.ndarray, dst_pts: np.ndarray, s0: float, th0_deg: float = 0.0, max_iter: int = 40):
    dst_tree = cKDTree(dst_pts)
    # Initial translation aligns centroids
    th = math.radians(th0_deg)
    c, sn = math.cos(th), math.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    t = dst_pts.mean(axis=0) - s0 * (src_pts.mean(axis=0) @ R.T)
    s = s0

    # Progressive trim distances (in dst units)
    for it in range(max_iter):
        cur = s * (src_pts @ R.T) + t
        dists, idxs = dst_tree.query(cur)
        # Keep closest 85% initially, tighten to 90% trimmed by 3*MAD
        med = np.median(dists)
        if it < 8:
            thresh = max(np.percentile(dists, 82), 5.0 * s)
        else:
            thresh = max(np.percentile(dists, 85), med * 2.5)
        mask = dists <= thresh
        if mask.sum() < 20:
            break
        P = src_pts[mask]
        Q = dst_pts[idxs[mask]]
        # Umeyama 2D similarity (no reflection)
        pm = P.mean(axis=0)
        qm = Q.mean(axis=0)
        Pc = P - pm
        Qc = Q - qm
        cov = (Qc.T @ Pc) / len(P)
        U, S_vals, Vt = np.linalg.svd(cov)
        D = np.eye(2)
        if np.linalg.det(U @ Vt) < 0:
            D[1, 1] = -1.0
        R_new = U @ D @ Vt
        var_p = np.sum(Pc**2) / len(P)
        s_new = float(np.trace(np.diag(S_vals) @ D) / max(var_p, 1e-12))
        t_new = qm - s_new * (pm @ R_new.T)
        if abs(s_new - s) / s < 1e-6 and np.linalg.norm(t_new - t) < 1e-4 * s:
            R, s, t = R_new, s_new, t_new
            break
        R, s, t = R_new, s_new, t_new

    cur = s * (src_pts @ R.T) + t
    dists, _ = dst_tree.query(cur)
    th_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return {
        "scale": float(s),
        "theta_deg": float(th_deg),
        "tx": float(t[0]),
        "ty": float(t[1]),
        "rmse": float(np.sqrt(np.mean(dists**2))),
        "median_err": float(np.median(dists)),
        "p90_err": float(np.percentile(dists, 90)),
        "p95_err": float(np.percentile(dists, 95)),
    }


def fit_affine_icp(src_pts: np.ndarray, dst_pts: np.ndarray, sim_init: dict, max_iter: int = 30):
    dst_tree = cKDTree(dst_pts)
    s = sim_init["scale"]
    th = math.radians(sim_init["theta_deg"])
    c, sn = math.cos(th), math.sin(th)
    M = np.array([[s * c, -s * sn], [s * sn, s * c]])
    t = np.array([sim_init["tx"], sim_init["ty"]])

    for it in range(max_iter):
        cur = src_pts @ M.T + t
        dists, idxs = dst_tree.query(cur)
        med = np.median(dists)
        thresh = max(np.percentile(dists, 88), med * 2.5)
        mask = dists <= thresh
        if mask.sum() < 20:
            break
        P = src_pts[mask]
        Q = dst_pts[idxs[mask]]
        X = np.column_stack([P, np.ones(len(P))])
        coef, _, _, _ = np.linalg.lstsq(X, Q, rcond=None)
        M_new = coef[:2, :].T
        t_new = coef[2, :]
        if np.linalg.norm(M_new - M) < 1e-6 and np.linalg.norm(t_new - t) < 1e-3:
            M, t = M_new, t_new
            break
        M, t = M_new, t_new

    cur = src_pts @ M.T + t
    dists, _ = dst_tree.query(cur)
    return {
        "M": M.tolist(),
        "t": t.tolist(),
        "rmse": float(np.sqrt(np.mean(dists**2))),
        "median_err": float(np.median(dists)),
        "p90_err": float(np.percentile(dists, 90)),
        "p95_err": float(np.percentile(dists, 95)),
    }


def apply_affine(pts: np.ndarray, params: dict) -> np.ndarray:
    M = np.asarray(params["M"], dtype=float)
    t = np.asarray(params["t"], dtype=float)
    return pts @ M.T + t


def georef_index(cad_idx: dict) -> dict:
    cousub_utm = G.load_cousub_utm()
    dst_pts = sample_ring(cousub_utm, step=20.0)

    # Filter stray INDEX town lines outside the town loop (e.g. neighbor stub lines extending far out)
    town_segs = cad_idx["groups"]["town"]
    # Keep only town segments whose midpoint is reasonably near the main cluster
    mids = np.array([[0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])] for s in town_segs])
    med = np.median(mids, axis=0)
    # Use water + town extent to isolate Mercer's outer boundary (roughly x in 900..1800, y in 200..1550)
    kept_town = [
        s for s, m in zip(town_segs, mids)
        if np.linalg.norm(m - med) < 800.0
    ]
    src_pts = sample_segments(kept_town, step=2.5)
    # Also subsample Sandy River / boundary water? No, town line is exact enough first!
    s0 = C.INDEX_SCALE_FT_PER_PT * C.M_PER_FT
    print(f"INDEX expected scale from /VP: {s0:.5f} m/pt; town pts={len(src_pts)}, TIGER pts={len(dst_pts)}")

    best = None
    for th0 in (-3.0, -1.5, 0.0, 1.5, 3.0):
        fit = fit_similarity_icp(src_pts, dst_pts, s0=s0, th0_deg=th0, max_iter=50)
        if best is None or fit["median_err"] < best["median_err"]:
            best = fit
    # Compare with exact /VP scale held free vs affine
    print(f"INDEX similarity fit: scale={best['scale']:.5f} m/pt (ratio to /VP={best['scale']/s0:.5f}), "
          f"theta={best['theta_deg']:.3f} deg, med={best['median_err']:.2f} m, p90={best['p90_err']:.2f} m, rmse={best['rmse']:.2f} m")

    # Wait: check reverse distance too (TIGER -> transformed town) to make sure town covers full TIGER perimeter
    trans_town = apply_sim(src_pts, best)
    rev_d, _ = cKDTree(trans_town).query(dst_pts)
    print(f"  reverse TIGER->INDEX town dist: med={np.median(rev_d):.2f} m, p90={np.percentile(rev_d, 90):.2f} m, max={np.max(rev_d):.2f} m")

    aff = fit_affine_icp(src_pts, dst_pts, best, max_iter=40)
    print(f"INDEX affine fit:     med={aff['median_err']:.2f} m, p90={aff['p90_err']:.2f} m, rmse={aff['rmse']:.2f} m")

    out = {
        "method": "similarity",
        "vp_scale_m_per_pt": s0,
        "similarity": best,
        "affine": aff,
        "src_bbox_cad": [float(src_pts[:, 0].min()), float(src_pts[:, 1].min()),
                         float(src_pts[:, 0].max()), float(src_pts[:, 1].max())],
    }
    # Use similarity if affine doesn't significantly improve median error
    if aff["median_err"] < best["median_err"] - 2.0:
        out["method"] = "affine"
    with open(C.GEOREF_INDEX_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


def _estimate_north_angle_from_index(sheet: str, s_pts: np.ndarray, i_tree: cKDTree, i_pts: np.ndarray,
                                     s_ratio: float, angle_candidates_deg: list[float],
                                     bbox_hint: tuple[float, float, float, float] | None = None):
    """Coarse-to-fine rigid match (known scale s_ratio) via FFT-free grid/centroid + ICP."""
    # Downsample sheet points for fast coarse matching
    step = max(1, len(s_pts) // 350)
    sp_sub = s_pts[::step]
    s_mean = sp_sub.mean(axis=0)
    sp_c = sp_sub - s_mean

    if bbox_hint is not None:
        x0, y0, x1, y1 = bbox_hint
        cx_grid = np.linspace(x0, x1, max(3, int((x1 - x0) / 18.0) + 1))
        cy_grid = np.linspace(y0, y1, max(3, int((y1 - y0) / 18.0) + 1))
    else:
        bx0, by0 = i_pts.min(axis=0)
        bx1, by1 = i_pts.max(axis=0)
        cx_grid = np.linspace(bx0 + 60, bx1 - 60, 14)
        cy_grid = np.linspace(by0 + 60, by1 - 60, 16)

    best_score = 1e9
    best_cfg = None
    for th_deg in angle_candidates_deg:
        th = math.radians(th_deg)
        c, sn = math.cos(th), math.sin(th)
        R = np.array([[c, -sn], [sn, c]])
        rot = s_ratio * (sp_c @ R.T)
        # Vectorized score over grid centers using small stride subset for speed
        sub2 = rot[::max(1, len(rot) // 80)]
        for cx in cx_grid:
            for cy in cy_grid:
                q = sub2 + np.array([cx, cy])
                d, _ = i_tree.query(q)
                sc = float(np.median(d))
                if sc < best_score:
                    best_score = sc
                    t = np.array([cx, cy]) - s_ratio * (s_mean @ R.T)
                    best_cfg = (th_deg, t)

    th0_deg, t0 = best_cfg
    # Refine with fixed-scale rigid ICP!
    return refine_rigid_icp(s_pts, i_tree, s_ratio, th0_deg, t0, max_iter=50)


def refine_rigid_icp(src_pts: np.ndarray, dst_tree: cKDTree, scale: float,
                     th0_deg: float, t0: np.ndarray, max_iter: int = 50) -> dict:
    th = math.radians(th0_deg)
    c, sn = math.cos(th), math.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    t = t0.astype(float).copy()
    for it in range(max_iter):
        cur = scale * (src_pts @ R.T) + t
        dists, idxs = dst_tree.query(cur)
        med = np.median(dists)
        if it < 8:
            thresh = max(np.percentile(dists, 75), med * 2.5, 4.0)
        else:
            thresh = max(np.percentile(dists, 82), med * 2.2, 1.0)
        mask = dists <= thresh
        if mask.sum() < 15:
            break
        P = scale * src_pts[mask]
        Q = dst_tree.data[idxs[mask]]
        pm = P.mean(axis=0)
        qm = Q.mean(axis=0)
        Pc = P - pm
        Qc = Q - qm
        cov = Qc.T @ Pc
        U, _, Vt = np.linalg.svd(cov)
        D = np.eye(2)
        if np.linalg.det(U @ Vt) < 0:
            D[1, 1] = -1.0
        R_new = U @ D @ Vt
        t_new = qm - pm @ R_new.T
        if np.linalg.norm(R_new - R) < 1e-6 and np.linalg.norm(t_new - t) < 1e-3:
            R, t = R_new, t_new
            break
        R, t = R_new, t_new

    cur = scale * (src_pts @ R.T) + t
    dists, _ = dst_tree.query(cur)
    th_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return {
        "scale": float(scale),
        "theta_deg": float(th_deg),
        "tx": float(t[0]),
        "ty": float(t[1]),
        "median_err_idx_pt": float(np.median(dists)),
        "p90_err_idx_pt": float(np.percentile(dists, 90)),
        "rmse_idx_pt": float(np.sqrt(np.mean(dists**2))),
        "frac_lt_1pt": float(np.mean(dists < 1.0)),
    }


def _sheet_rough_hint_in_index(sheet: str, idx_pts: np.ndarray) -> tuple[float, float, float, float]:
    """Generous search window in INDEX coords (y-flipped, rotated 180)."""
    bx0, by0 = idx_pts.min(axis=0)
    bx1, by1 = idx_pts.max(axis=0)
    W, H = bx1 - bx0, by1 - by0
    # Approximate relative positions of Maps 1..15 across Mercer (north-up)
    # 1=SW/S, 2=SE/S, 3=S-mid, 4=SE-mid, 5=mid-W/S, 6=mid-E, 7=mid-W, 8=mid-NE, 9=NW, 10=NE
    # 11=village N (W-mid), 12=village S (W-mid), 13=North Pond NW, 14=North Pond mid, 15=North Pond SE
    hints = {
        "1":  (0.15, 0.55, 0.00, 0.35),
        "2":  (0.50, 0.98, 0.00, 0.40),
        "3":  (0.15, 0.65, 0.15, 0.55),
        "4":  (0.45, 0.98, 0.15, 0.60),
        "5":  (0.10, 0.60, 0.25, 0.68),
        "6":  (0.40, 0.98, 0.25, 0.72),
        "7":  (0.00, 0.58, 0.38, 0.80),
        "8":  (0.35, 0.98, 0.45, 0.88),
        "9":  (0.00, 0.55, 0.55, 1.00),
        "10": (0.30, 0.95, 0.62, 1.00),
        "11": (0.20, 0.45, 0.54, 0.74),
        "12": (0.22, 0.48, 0.50, 0.70),
        "13": (0.72, 0.99, 0.14, 0.45),
        "14": (0.75, 1.02, 0.08, 0.36),
        "15": (0.78, 1.05, 0.00, 0.28),
    }
    fx0, fx1, fy0, fy1 = hints[sheet]
    return (bx0 + fx0 * W, by0 + fy0 * H, bx0 + fx1 * W, by0 + fy1 * H)


def _rasterize_segs(segs: list[list[float]], x0: float, y0: float, w: int, h: int, px_per_pt: float = 1.0,
                    thickness: int = 2) -> np.ndarray:
    import cv2
    img = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in segs:
        p1 = (int(round((x1 - x0) * px_per_pt)), int(round((y1 - y0) * px_per_pt)))
        p2 = (int(round((x2 - x0) * px_per_pt)), int(round((y2 - y0) * px_per_pt)))
        cv2.line(img, p1, p2, 255, thickness=thickness, lineType=cv2.LINE_AA)
    return img


def _rotate_segs(segs: np.ndarray, scale: float, th_deg: float) -> np.ndarray:
    th = math.radians(th_deg)
    c, sn = math.cos(th), math.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    p1 = scale * (segs[:, :2] @ R.T)
    p2 = scale * (segs[:, 2:] @ R.T)
    return np.hstack([p1, p2])


def _match_sheet_template(
    s_segs: np.ndarray,
    idx_img: np.ndarray,
    idx_x0: float,
    idx_y0: float,
    scale: float,
    angles_deg: list[float],
    px_per_pt: float = 1.0,
    search_box: tuple[float, float, float, float] | None = None,
) -> tuple[float, np.ndarray, float]:
    """Global rigid registration using cv2.matchTemplate over blurred linework."""
    import cv2
    H_ref, W_ref = idx_img.shape
    if search_box is not None:
        sx0 = max(0, int((search_box[0] - idx_x0) * px_per_pt))
        sy0 = max(0, int((search_box[1] - idx_y0) * px_per_pt))
        sx1 = min(W_ref, int((search_box[2] - idx_x0) * px_per_pt))
        sy1 = min(H_ref, int((search_box[3] - idx_y0) * px_per_pt))
        ref_crop = idx_img[sy0:sy1, sx0:sx1]
        cx0 = idx_x0 + sx0 / px_per_pt
        cy0 = idx_y0 + sy0 / px_per_pt
    else:
        ref_crop = idx_img
        cx0, cy0 = idx_x0, idx_y0

    best_val = -1.0
    best_th = 0.0
    best_t = np.zeros(2)
    ref_f = ref_crop.astype(np.float32)

    for th_deg in angles_deg:
        rsegs = _rotate_segs(s_segs, scale, th_deg)
        xs = np.concatenate([rsegs[:, 0], rsegs[:, 2]])
        ys = np.concatenate([rsegs[:, 1], rsegs[:, 3]])
        minx, maxx = float(xs.min()) - 4.0, float(xs.max()) + 4.0
        miny, maxy = float(ys.min()) - 4.0, float(ys.max()) + 4.0
        tw = int(math.ceil((maxx - minx) * px_per_pt)) + 1
        th_px = int(math.ceil((maxy - miny) * px_per_pt)) + 1
        if tw >= ref_crop.shape[1] or th_px >= ref_crop.shape[0] or tw < 8 or th_px < 8:
            continue
        tpl = _rasterize_segs(rsegs.tolist(), minx, miny, tw, th_px, px_per_pt=px_per_pt, thickness=2)
        tpl = cv2.GaussianBlur(tpl, (5, 5), 1.0).astype(np.float32)
        res = cv2.matchTemplate(ref_f, tpl, cv2.TM_CCORR_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_val:
            best_val = float(max_val)
            best_th = float(th_deg)
            tx = cx0 + max_loc[0] / px_per_pt - minx
            ty = cy0 + max_loc[1] / px_per_pt - miny
            best_t = np.array([tx, ty], dtype=float)
    return best_th, best_t, best_val


def georef_sheets(cad_idx: dict, cad_sheets: dict) -> dict:
    import cv2
    idx_water_segs = cad_idx["groups"]["water"]
    idx_road_segs = cad_idx["groups"]["road"]
    idx_parcel_segs = cad_idx["groups"]["parcel"]
    idx_water = sample_segments(idx_water_segs, step=1.5)
    idx_road = sample_segments(idx_road_segs, step=1.5)
    idx_parcel = sample_segments(idx_parcel_segs, step=2.0)
    idx_all = np.vstack([idx_water, idx_road, idx_parcel])
    tree_rw = cKDTree(np.vstack([idx_water, idx_road]))
    tree_all = cKDTree(idx_all)

    idx_segs_all = idx_water_segs + idx_road_segs + idx_parcel_segs
    arr_i = np.array(idx_segs_all, dtype=float)
    ix0 = float(min(arr_i[:, 0].min(), arr_i[:, 2].min())) - 60.0
    iy0 = float(min(arr_i[:, 1].min(), arr_i[:, 3].min())) - 60.0
    ix1 = float(max(arr_i[:, 0].max(), arr_i[:, 2].max())) + 60.0
    iy1 = float(max(arr_i[:, 1].max(), arr_i[:, 3].max())) + 60.0
    w1, h1 = int(math.ceil(ix1 - ix0)), int(math.ceil(iy1 - iy0))

    # Layer-specific rasters (NO border/match lines, NO straight town-border traps!)
    idx_w1 = cv2.GaussianBlur(_rasterize_segs(idx_water_segs, ix0, iy0, w1, h1, 1.0, 2), (7, 7), 1.6).astype(np.float32)
    idx_r1 = cv2.GaussianBlur(_rasterize_segs(idx_road_segs, ix0, iy0, w1, h1, 1.0, 2), (7, 7), 1.6).astype(np.float32)
    idx_p1 = cv2.GaussianBlur(_rasterize_segs(idx_parcel_segs, ix0, iy0, w1, h1, 1.0, 2), (7, 7), 1.6).astype(np.float32)
    idx_img_2 = cv2.GaussianBlur(
        _rasterize_segs(idx_segs_all, ix0, iy0, int(math.ceil((ix1 - ix0) * 2.0)), int(math.ceil((iy1 - iy0) * 2.0)), px_per_pt=2.0, thickness=2),
        (5, 5), 1.0,
    )

    def _drop_long(segs, max_len=320.0):
        return [sg for sg in segs if math.hypot(sg[2] - sg[0], sg[3] - sg[1]) <= max_len]

    results = {}
    for s in C.ALL_SHEETS:
        info = cad_sheets[s]
        g = info["groups"]
        s_ratio = info["vp_scale_ft_per_pt"] / C.INDEX_SCALE_FT_PER_PT
        s_water_segs = _drop_long(g["water"])
        s_road_segs = _drop_long(g["road"])
        s_parcel_segs = _drop_long(g["parcel"])
        s_segs_list = s_water_segs + s_road_segs + s_parcel_segs
        s_segs = np.array(s_segs_list, dtype=float)

        s_water = sample_segments(s_water_segs, step=3.0 if int(s) <= 10 else 12.0)
        s_road = sample_segments(s_road_segs, step=3.0 if int(s) <= 10 else 12.0)
        s_parcel = sample_segments(s_parcel_segs, step=5.0 if int(s) <= 10 else 18.0)
        s_rw = np.vstack([p for p in (s_water, s_road) if len(p) > 0])
        s_all = np.vstack([p for p in (s_water, s_road, s_parcel) if len(p) > 0])

        if int(s) <= 10:
            # Combined water+road+parcel raster (max of normalized blurred layer channels)
            # Sweeps -50..+50 deg (Wait: Mercer Sheets 6-10 are rotated 19-35 deg relative to INDEX!)
            ref_1 = np.maximum(np.maximum(idx_w1, idx_r1), idx_p1)
            th_c, _, _ = _match_sheet_template(
                s_segs, ref_1, ix0, iy0, s_ratio, list(np.arange(-45.0, 50.1, 2.5)), px_per_pt=1.0
            )
            th0, t0, score = _match_sheet_template(
                s_segs, ref_1, ix0, iy0, s_ratio, list(np.arange(th_c - 3.0, th_c + 3.1, 0.5)), px_per_pt=1.0
            )
            res_rw = refine_rigid_icp(s_rw, tree_rw, s_ratio, th0, t0, max_iter=50)
            res = refine_rigid_icp(s_all, tree_all, s_ratio, res_rw["theta_deg"], np.array([res_rw["tx"], res_rw["ty"]]), max_iter=80)
        elif s in ("11", "12"):
            sbox = (920.0, 820.0, 1340.0, 1240.0)
            th0, t0, score = _match_sheet_template(
                s_segs, idx_img_2, ix0, iy0, s_ratio, list(np.arange(-12.0, 12.1, 1.0)), px_per_pt=2.0, search_box=sbox
            )
            res = refine_rigid_icp(s_all, tree_all, s_ratio, th0, t0, max_iter=60)
        else:
            sbox = (1580.0, 240.0, 1920.0, 740.0)
            angles_coarse = list(np.arange(-65.0, 66.0, 2.0))
            th_c, _, _ = _match_sheet_template(
                s_segs, idx_img_2, ix0, iy0, s_ratio, angles_coarse, px_per_pt=2.0, search_box=sbox
            )
            angles_fine = list(np.arange(th_c - 2.5, th_c + 2.6, 0.5))
            th0, t0, score = _match_sheet_template(
                s_segs, idx_img_2, ix0, iy0, s_ratio, angles_fine, px_per_pt=2.0, search_box=sbox
            )
            res = refine_rigid_icp(s_all, tree_all, s_ratio, th0, t0, max_iter=80)

        results[s] = res
        print(
            f"SHEET-{s:>2s} -> INDEX: s={res['scale']:.5f} th={res['theta_deg']:6.2f} deg "
            f"ncc={score:.3f} med={res['median_err_idx_pt']:.3f} pt p90={res['p90_err_idx_pt']:.3f} pt <1pt={100*res['frac_lt_1pt']:.1f}%"
        )

    with open(C.GEOREF_SHEETS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    return results


def render_georef_check(cad_idx: dict, cad_sheets: dict, g_idx: dict, g_sheets: dict):
    cousub_utm = G.load_cousub_utm()
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=150)

    # Panel 1: INDEX transformed to UTM vs TIGER
    ax = axes[0]
    fn = apply_affine if g_idx["method"] == "affine" else apply_sim
    params = g_idx[g_idx["method"]]
    for grp, col, lw in (("parcel", "#666666", 0.3), ("road", "#000000", 0.5), ("water", "#1f78b4", 0.5), ("town", "#2ca02c", 1.1)):
        segs = cad_idx["groups"][grp]
        if not segs:
            continue
        arr = np.array(segs, dtype=float)
        p1 = fn(arr[:, :2], params)
        p2 = fn(arr[:, 2:], params)
        xs = np.vstack([p1[:, 0], p2[:, 0], np.full(len(p1), np.nan)]).T.ravel()
        ys = np.vstack([p1[:, 1], p2[:, 1], np.full(len(p1), np.nan)]).T.ravel()
        ax.plot(xs, ys, color=col, lw=lw, label=grp)
    polys = [cousub_utm] if cousub_utm.geom_type == "Polygon" else list(cousub_utm.geoms)
    for p in polys:
        x, y = p.exterior.xy
        ax.plot(x, y, color="#d73027", lw=1.4, ls="--", label="TIGER")
    ax.set_aspect("equal")
    ax.set_title(f"INDEX -> UTM19N ({g_idx['method']}, med={params['median_err']:.1f} m)")
    ax.legend(loc="lower left", fontsize=8)

    # Panel 2: All 15 sheets aligned onto INDEX (check overlap of road+parcel!)
    ax2 = axes[1]
    for grp, col, lw in (("parcel", "#bbbbbb", 0.4), ("road", "#999999", 0.6), ("water", "#9ecae1", 0.6)):
        segs = cad_idx["groups"][grp]
        arr = np.array(segs, dtype=float)
        xs = np.vstack([arr[:, 0], arr[:, 2], np.full(len(arr), np.nan)]).T.ravel()
        ys = np.vstack([arr[:, 1], arr[:, 3], np.full(len(arr), np.nan)]).T.ravel()
        ax2.plot(xs, ys, color=col, lw=lw)
    cmap = plt.get_cmap("tab20")
    for idx_i, s in enumerate(C.ALL_SHEETS):
        segs = cad_sheets[s]["groups"]["road"] + cad_sheets[s]["groups"]["parcel"]
        if not segs:
            continue
        arr = np.array(segs, dtype=float)
        p1 = apply_sim(arr[:, :2], g_sheets[s])
        p2 = apply_sim(arr[:, 2:], g_sheets[s])
        xs = np.vstack([p1[:, 0], p2[:, 0], np.full(len(p1), np.nan)]).T.ravel()
        ys = np.vstack([p1[:, 1], p2[:, 1], np.full(len(p1), np.nan)]).T.ravel()
        ax2.plot(xs, ys, color=cmap(idx_i % 20), lw=0.45, alpha=0.85, label=f"S{s}")
    ax2.set_aspect("equal")
    ax2.set_title("SHEET-1..15 aligned onto INDEX frame")
    ax2.legend(loc="lower left", fontsize=6.5, ncol=3)

    fig.tight_layout()
    out = os.path.join(C.QA_DIR, "georef_check.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    C.ensure_dirs()
    cad_idx = json.load(open(C.CAD_INDEX_JSON))
    cad_sheets = json.load(open(C.CAD_SHEETS_JSON))
    g_idx = georef_index(cad_idx)
    g_sheets = georef_sheets(cad_idx, cad_sheets)
    render_georef_check(cad_idx, cad_sheets, g_idx, g_sheets)


if __name__ == "__main__":
    main()
