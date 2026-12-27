"""Distance-transform (chamfer) refinement of sheet transforms against reference GIS layers."""
from __future__ import annotations
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, box, shape
import config as C
import geo_utils as G


def sample_lines(lines: List[LineString], step_m: float = 15.0) -> np.ndarray:
    pts = []
    for ln in lines:
        L = ln.length
        if L <= 0:
            continue
        n = max(2, int(np.ceil(L / step_m)) + 1)
        for d in np.linspace(0.0, L, n):
            p = ln.interpolate(d)
            pts.append((p.x, p.y))
    return np.asarray(pts, dtype=float) if pts else np.zeros((0, 2), dtype=float)


def load_reference_layers() -> Dict[str, List[LineString]]:
    bnd = G.load_boundary_work()
    bnd_lines = []
    for p in G.only_polys(bnd):
        bnd_lines.append(LineString(p.exterior.coords))
        for r in p.interiors:
            bnd_lines.append(LineString(r.coords))

    nhd_wb_fc = G.load_geojson(C.NHD_WATERBODY_GEO)
    shore_lines = []
    for ft in nhd_wb_fc.get("features", []):
        for p in G.only_polys(G.to_work(shape(ft["geometry"]))):
            shore_lines.append(LineString(p.exterior.coords))
            for r in p.interiors:
                shore_lines.append(LineString(r.coords))

    sec_roads = G.load_lines_work([C.SEC_ROADS_GEO])
    local_roads = G.load_lines_work([C.LOCAL_ROADS_GEO])
    streams = G.load_lines_work([C.NHD_FLOWLINES_GEO, C.HYDRO_LINEAR_GEO])
    return {
        "boundary": bnd_lines,
        "shore": shore_lines,
        "sec_roads": sec_roads,
        "local_roads": local_roads,
        "streams": streams,
    }


def make_clean_ink_mask(bin_img: np.ndarray, exclude_boxes: Optional[List[Tuple[int, int, int, int]]] = None) -> np.ndarray:
    """Return binary mask (255 = non-ink, 0 = ink) suitable for cv2.distanceTransform."""
    mask = bin_img.copy()
    h, w = mask.shape
    # Always zero out a small margin around the outer border / neatline
    if exclude_boxes:
        for (x0, y0, x1, y1) in exclude_boxes:
            mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
    # Remove tiny isolated specks (< 25 px area) so stippling/noise doesn't attract chamfer
    ink = (mask == 0).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            keep[lbl == i] = 1
    out = np.where(keep > 0, 0, 255).astype(np.uint8)
    return out


def params_to_matrix(cx: float, cy: float, m_per_px: float, rot_deg: float, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build pixel->UTM similarity matrix.
    Image pixel coords have x right, y down. UTM has X east, Y north (up).
    rot_deg = angle (clockwise degrees from image-up to geographic north).
    Specifically, if north arrow points rot_deg CW from up:
      north_img = (sin(rot), -cos(rot))
      east_img  = (cos(rot), sin(rot))
    Equivalently, rotating vector (px - cx_img, -(py - cy_img)) by -rot_deg gives (E, N).
    Let's write cleanly:
      dx = px - w/2, dy = py - h/2
      u = dx, v = -dy   (image-up coords)
      theta = +rot_deg (CW rotation of north relative to up => image-up is rotated -theta from north)
      So to rotate image vector (u, v) to (E, N): rotate by +theta?
      Check: north arrow at rot_deg=+45 (pointing NE in image: dx=+0.7, dy=-0.7 => u=+0.7, v=+0.7)
      must map to (E=0, N=1)!
      Rotating (+0.7, +0.7) by +45 deg CCW gives (0, +1)! YES!
      E = s * (u*cos(t) - v*sin(t)) + cx = s * (dx*cos(t) + dy*sin(t)) + cx
      N = s * (u*sin(t) + v*cos(t)) + cy = s * (dx*sin(t) - dy*cos(t)) + cy
    Wait let's verify: dx=0.7, dy=-0.7, t=+45:
      E = 0.7*0.7 + (-0.7)*0.7 = 0!
      N = 0.7*0.7 - (-0.7)*0.7 = 1!
    Exact!
    """
    th = np.deg2rad(rot_deg)
    c, s = np.cos(th), np.sin(th)
    A = m_per_px * np.array([[c, s], [s, -c]], dtype=float)
    center_px = np.array([w * 0.5, h * 0.5], dtype=float)
    t = np.array([cx, cy], dtype=float) - center_px @ A
    return A, t


def matrix_to_params(A: np.ndarray, t: np.ndarray, w: int, h: int) -> Tuple[float, float, float, float]:
    center_px = np.array([w * 0.5, h * 0.5], dtype=float)
    c_utm = center_px @ A + t
    s = float(np.hypot(A[0, 0], A[0, 1]))
    rot_deg = float(np.rad2deg(np.arctan2(A[0, 1], A[0, 0])))
    return float(c_utm[0]), float(c_utm[1]), s, rot_deg


def utm_to_px(pts_utm: np.ndarray, A: np.ndarray, t: np.ndarray) -> np.ndarray:
    A_inv = np.linalg.inv(A)
    return (pts_utm - t) @ A_inv


def refine_chamfer(
    bin_img: np.ndarray,
    A_init: np.ndarray,
    t_init: np.ndarray,
    ref_layers: Dict[str, List[LineString]],
    weights: Optional[Dict[str, float]] = None,
    cap_px: float = 40.0,
    step_m: float = 10.0,
    exclude_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    max_shift_m: float = 120.0,
    max_rot_deg: float = 4.0,
    max_scale_frac: float = 0.06,
    allow_affine: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    h, w = bin_img.shape
    if weights is None:
        weights = {"boundary": 3.0, "shore": 2.0, "sec_roads": 2.5, "local_roads": 1.5, "streams": 0.4}

    clean = make_clean_ink_mask(bin_img, exclude_boxes=exclude_boxes)
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)

    # Pre-sample reference points inside generous bbox around initial footprint
    corners_px = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    corners_utm = corners_px @ A_init + t_init
    minx, miny = corners_utm.min(axis=0) - max_shift_m * 1.5
    maxx, maxy = corners_utm.max(axis=0) + max_shift_m * 1.5
    clip_box = box(minx, miny, maxx, maxy)

    # Exclude mask in px coordinates
    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[:40, :] = False
    valid_mask[-40:, :] = False
    valid_mask[:, :40] = False
    valid_mask[:, -40:] = False
    if exclude_boxes:
        for (x0, y0, x1, y1) in exclude_boxes:
            valid_mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = False

    pts_list = []
    wts_list = []
    layer_counts = {}
    for k, wt in weights.items():
        if wt <= 0 or k not in ref_layers:
            continue
        clipped = []
        for ln in ref_layers[k]:
            if not clip_box.intersects(ln):
                continue
            g = ln.intersection(clip_box)
            if g.geom_type == "LineString":
                clipped.append(g)
            elif g.geom_type == "MultiLineString":
                clipped.extend(list(g.geoms))
        p = sample_lines(clipped, step_m=step_m)
        if len(p):
            pts_list.append(p)
            wts_list.append(np.full(len(p), wt, dtype=float))
            layer_counts[k] = len(p)

    if not pts_list:
        return A_init, t_init, {"error": "no reference points in bbox"}

    ref_pts = np.vstack(pts_list)
    ref_wts = np.concatenate(wts_list)

    cx0, cy0, s0, r0 = matrix_to_params(A_init, t_init, w, h)

    def loss(x):
        dcx, dcy, ds_frac, drot = x
        if abs(dcx) > max_shift_m or abs(dcy) > max_shift_m or abs(ds_frac) > max_scale_frac or abs(drot) > max_rot_deg:
            return 1e9
        A, t = params_to_matrix(cx0 + dcx, cy0 + dcy, s0 * (1.0 + ds_frac), r0 + drot, w, h)
        pxs = utm_to_px(ref_pts, A, t)
        xi = np.rint(pxs[:, 0]).astype(int)
        yi = np.rint(pxs[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if ok.sum() < 20:
            return 1e9
        ok[ok] = valid_mask[yi[ok], xi[ok]]
        if ok.sum() < 20:
            return 1e9
        d = np.minimum(dist[yi[ok], xi[ok]], cap_px)
        wt = ref_wts[ok]
        # Normalized Huber-ish weighted mean squared pixel distance
        return float(np.sum(wt * (d ** 2)) / np.sum(wt)) + 0.0005 * (drot ** 2)

    # Multi-start Powell/Nelder-Mead in coarse-to-fine caps
    best_x = np.zeros(4)
    best_val = loss(best_x)
    # Small grid search on rotation/scale first? No, just optimize across shrinking caps
    for cap in (cap_px, cap_px * 0.5, cap_px * 0.25):
        def loss_c(x):
            dcx, dcy, ds_frac, drot = x
            if abs(dcx) > max_shift_m or abs(dcy) > max_shift_m or abs(ds_frac) > max_scale_frac or abs(drot) > max_rot_deg:
                return 1e9
            A, t = params_to_matrix(cx0 + dcx, cy0 + dcy, s0 * (1.0 + ds_frac), r0 + drot, w, h)
            pxs = utm_to_px(ref_pts, A, t)
            xi = np.rint(pxs[:, 0]).astype(int)
            yi = np.rint(pxs[:, 1]).astype(int)
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            if ok.sum() < 20:
                return 1e9
            ok[ok] = valid_mask[yi[ok], xi[ok]]
            if ok.sum() < 20:
                return 1e9
            d = np.minimum(dist[yi[ok], xi[ok]], cap)
            wt = ref_wts[ok]
            return float(np.sum(wt * (d ** 2)) / np.sum(wt))

        res = minimize(loss_c, best_x, method="Powell", options={"maxiter": 300, "xtol": 0.05, "ftol": 0.05})
        best_x = res.x
        best_val = float(res.fun)

    A_out, t_out = params_to_matrix(cx0 + best_x[0], cy0 + best_x[1], s0 * (1.0 + best_x[2]), r0 + best_x[3], w, h)
    # Compute final median/p75 distance in px and meters
    pxs = utm_to_px(ref_pts, A_out, t_out)
    xi = np.rint(pxs[:, 0]).astype(int)
    yi = np.rint(pxs[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    ok[ok] = valid_mask[yi[ok], xi[ok]]
    ds = dist[yi[ok], xi[ok]]
    s_final = float(np.hypot(A_out[0, 0], A_out[0, 1]))
    stats = {
        "n_pts_in_frame": int(ok.sum()),
        "layer_counts": layer_counts,
        "median_px": round(float(np.median(ds)), 2) if len(ds) else None,
        "p75_px": round(float(np.percentile(ds, 75)), 2) if len(ds) else None,
        "median_m": round(float(np.median(ds)) * s_final, 2) if len(ds) else None,
        "shift_m": [round(float(best_x[0]), 2), round(float(best_x[1]), 2)],
        "scale_frac": round(float(best_x[2]), 5),
        "drot_deg": round(float(best_x[3]), 3),
        "m_per_px": round(s_final, 5),
        "rot_deg": round(float(r0 + best_x[3]), 3),
    }
    return A_out, t_out, stats


def render_overlay(img_gray: np.ndarray, A: np.ndarray, t: np.ndarray, ref_layers: Dict[str, List[LineString]], out_path: str, title: str = "") -> None:
    h, w = img_gray.shape
    rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    # Thicken faint ink slightly on dark lines for visibility
    colors = {
        "streams": (255, 200, 120),      # light cyan-blue (BGR)
        "shore": (255, 110, 0),          # deep blue
        "local_roads": (0, 140, 255),    # orange
        "sec_roads": (0, 0, 255),        # red
        "boundary": (0, 190, 0),         # green
    }
    thickness = {"streams": 1, "shore": 2, "local_roads": 2, "sec_roads": 3, "boundary": 3}
    for k in ("streams", "shore", "local_roads", "sec_roads", "boundary"):
        for ln in ref_layers.get(k, []):
            coords = np.asarray(ln.coords, dtype=float)
            pxs = utm_to_px(coords, A, t)
            if pxs[:, 0].max() < -100 or pxs[:, 0].min() > w + 100 or pxs[:, 1].max() < -100 or pxs[:, 1].min() > h + 100:
                continue
            pts = np.rint(pxs).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(rgb, [pts], False, colors[k], thickness[k], cv2.LINE_AA)
    if title:
        cv2.putText(rgb, title, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 180), 3, cv2.LINE_AA)
    # Downscale to 1600px wide for fast visual review
    scale = min(1.0, 1600.0 / w)
    out_img = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, out_img)
