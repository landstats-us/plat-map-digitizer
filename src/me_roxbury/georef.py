"""Stage 1: Georeference all 13 Roxbury, ME tax map sheets to EPSG:26919 (NAD83 / UTM 19N).

Base sheets (1-4, nominal 1"=1000') are seeded from exact town triple-points,
OSM road intersections, and TIGER waterbody centroids, then refined by fitting
a similarity transform + verifying residuals against TIGER boundary and OSM roads.

Inset sheets (5-13, 1"=100' except Map 12 at 1"=400') are seeded from exact
OSM road intersections / shoreline corners / parent-sheet cutout vertices and
saved with full affine/similarity parameters + RMS diagnostics.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union
import config as C
import geo_utils as G


def fit_similarity(px_pts: np.ndarray, utm_pts: np.ndarray) -> np.ndarray:
    """Fit 2D similarity (no shear, uniform scale, rotation, translation).
    Returns 2x3 matrix M such that [E, N]^T = M @ [x, y, 1]^T.
    Note: image y increases downward while UTM N increases upward, so we flip y internally.
    """
    n = len(px_pts)
    X = np.zeros((2 * n, 4))
    b = np.zeros(2 * n)
    for i in range(n):
        x, y = px_pts[i]
        E, N = utm_pts[i]
        # E = a*x + b*y + tx
        # N = b*x - a*y + ty   (orientation-preserving map: +x east, -y north)
        X[2 * i] = [x, y, 1.0, 0.0]
        b[2 * i] = E
        X[2 * i + 1] = [-y, x, 0.0, 1.0]
        b[2 * i + 1] = N
    params, _, _, _ = np.linalg.lstsq(X, b, rcond=None)
    a, b_, tx, ty = params
    return np.array([[a, b_, tx], [b_, -a, ty]], dtype=np.float64)


def fit_affine(px_pts: np.ndarray, utm_pts: np.ndarray) -> np.ndarray:
    """Fit full 2D affine: [E, N]^T = M @ [x, y, 1]^T."""
    n = len(px_pts)
    A = np.hstack([px_pts, np.ones((n, 1))])
    mx, _, _, _ = np.linalg.lstsq(A, utm_pts[:, 0], rcond=None)
    my, _, _, _ = np.linalg.lstsq(A, utm_pts[:, 1], rcond=None)
    return np.vstack([mx, my])


def apply_M(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def invert_M(M: np.ndarray) -> np.ndarray:
    A = M[:, :2]
    t = M[:, 2]
    Ai = np.linalg.inv(A)
    return np.hstack([Ai, (-Ai @ t).reshape(2, 1)])


def M_stats(M: np.ndarray) -> dict:
    # For orientation-preserving image->UTM, det(A) < 0 because y points down
    sx = float(np.hypot(M[0, 0], M[1, 0]))
    sy = float(np.hypot(M[0, 1], M[1, 1]))
    scale_m_per_px = 0.5 * (sx + sy)
    px_per_ft = C.M_PER_FT / scale_m_per_px
    # Angle of image +x axis relative to UTM East (CCW positive)
    rot_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return {
        "m_per_px": round(scale_m_per_px, 5),
        "ft_per_px": round(scale_m_per_px / C.M_PER_FT, 5),
        "px_per_ft": round(px_per_ft, 6),
        "rot_deg": round(rot_deg, 4),
        "anisotropy": round(max(sx, sy) / min(sx, sy), 5),
    }


def _rasterize_ref(bounds, res_m: float, geoms_with_weights: list[tuple[object, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Build Euclidean distance transform (in meters) to reference linework."""
    xmin, ymin, xmax, ymax = bounds
    W = int(np.ceil((xmax - xmin) / res_m))
    H = int(np.ceil((ymax - ymin) / res_m))
    mask = np.zeros((H, W), dtype=np.uint8)

    def to_rc(coords):
        arr = np.asarray(coords, dtype=np.float64)
        c = (arr[:, 0] - xmin) / res_m
        r = (ymax - arr[:, 1]) / res_m
        return np.round(np.column_stack([c, r])).astype(np.int32)

    for g, _w in geoms_with_weights:
        parts = [g] if g.geom_type in ("LineString", "Polygon") else list(getattr(g, "geoms", []))
        for p in parts:
            if p.geom_type == "LineString":
                cv2.polylines(mask, [to_rc(p.coords)], False, 255, thickness=2)
            elif p.geom_type == "Polygon":
                cv2.polylines(mask, [to_rc(p.exterior.coords)], True, 255, thickness=2)
                for h in p.interiors:
                    cv2.polylines(mask, [to_rc(h.coords)], True, 255, thickness=2)
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5) * res_m
    return dist, np.array([xmin, ymin, xmax, ymax, res_m])


def _extract_sheet_edges_pts(sheet: str, crop_bbox: tuple[int, int, int, int], step: int = 3) -> np.ndarray:
    """Return dark-ink pixel coordinates inside crop_bbox (x0,y0,x1,y1), subsampled."""
    gray = cv2.imread(C.sheet_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = crop_bbox
    sub = gray[y0:y1, x0:x1]
    ink = (sub < 160).astype(np.uint8)
    # Remove tiny specks/text by keeping only components with max_dim >= 40
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= 45
    keep[0] = False
    clean = keep[lbl]
    ys, xs = np.where(clean)
    pts = np.column_stack([xs + x0, ys + y0]).astype(np.float64)
    if len(pts) > 40000:
        idx = np.linspace(0, len(pts) - 1, 40000, dtype=int)
        pts = pts[idx]
    return pts


def _chamfer_refine(M_init: np.ndarray, pts_px: np.ndarray, dist: np.ndarray, meta: np.ndarray,
                    d_clip: float = 80.0, allow_affine: bool = False) -> np.ndarray:
    """Refine M so reference lines (town line, roads, water) lie on dark ink.
    Actually we evaluate distance FROM sampled reference points TO sheet ink DT!
    That way internal lot lines (which aren't in OSM) NEVER pull the transform!
    """
    raise NotImplementedError


def refine_ref_to_ink(
    M_init: np.ndarray,
    sheet: str,
    crop_bbox: tuple[int, int, int, int],
    ref_pts_utm: np.ndarray,
    d_clip_px: float = 35.0,
    min_comp_dim: int = 45,
    max_shift_m: float = 250.0,
    max_rot_deg: float = 2.5,
    max_scale_frac: float = 0.04,
) -> tuple[np.ndarray, dict]:
    """Optimize similarity transform M so that known reference feature points
    (town boundary, major roads, pond shorelines) fall directly on dark linework
    of the scanned sheet! Because distance is measured from ref -> ink DT,
    unmatched lot lines never distort the alignment.
    """
    gray = cv2.imread(C.sheet_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    x0, y0, x1, y1 = crop_bbox
    sub = gray[y0:y1, x0:x1]
    ink = (sub < 165).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= min_comp_dim
    keep[0] = False
    clean = keep[lbl].astype(np.uint8) * 255
    # Distance transform in pixel space inside crop_bbox
    dt = cv2.distanceTransform(255 - clean, cv2.DIST_L2, 5)

    # Parameterize delta around M_init as [dx_m, dy_m, drot_rad, dlog_s]
    center_utm = ref_pts_utm.mean(axis=0)
    Minv0 = invert_M(M_init)

    def make_M(params):
        dx, dy, drot, dls = params
        s = np.exp(dls)
        c, sn = np.cos(drot), np.sin(drot)
        R = s * np.array([[c, -sn], [sn, c]])
        # UTM' = R @ (UTM - center) + center + [dx, dy]
        # So to map px -> UTM': apply M_init -> UTM, then apply inverse?
        # Easier: map ref_utm -> px using Minv_delta:
        #   first undo delta on ref_utm: u0 = R^T/s^2 @ (ref_utm - center - [dx,dy]) + center
        #   then px = Minv0 @ u0
        A = R @ M_init[:, :2]
        t = R @ (M_init[:, 2] - center_utm) + center_utm + np.array([dx, dy])
        return np.hstack([A, t.reshape(2, 1)])

    def score(params, clip):
        dx, dy, drot, dls = params
        if abs(dx) > max_shift_m or abs(dy) > max_shift_m:
            return 1e9
        if abs(np.degrees(drot)) > max_rot_deg or abs(dls) > max_scale_frac:
            return 1e9
        M = make_M(params)
        Mi = invert_M(M)
        px = apply_M(Mi, ref_pts_utm)
        cx = px[:, 0] - x0
        cy = px[:, 1] - y0
        ok = (cx >= 0) & (cx < (x1 - x0 - 1)) & (cy >= 0) & (cy < (y1 - y0 - 1))
        if ok.sum() < max(20, int(0.4 * len(ref_pts_utm))):
            return 1e9
        ix = np.clip(np.round(cx[ok]).astype(int), 0, x1 - x0 - 1)
        iy = np.clip(np.round(cy[ok]).astype(int), 0, y1 - y0 - 1)
        d = dt[iy, ix]
        # Robust Huber-like clipped mean distance
        return float(np.mean(np.minimum(d, clip)))

    # Coarse-to-fine optimization with explicit initial_simplex (zero-origin bug fix)
    p = np.zeros(4)
    steps = [
        np.array([120.0, 120.0, np.radians(1.2), 0.025]),
        np.array([35.0, 35.0, np.radians(0.4), 0.008]),
        np.array([10.0, 10.0, np.radians(0.15), 0.003]),
    ]
    for clip, step in zip((d_clip_px, d_clip_px * 0.45, d_clip_px * 0.2), steps):
        simplex = np.vstack([p] + [p + np.eye(4)[i] * step[i] for i in range(4)])
        res = minimize(
            lambda x: score(x, clip), p, method="Nelder-Mead",
            options={"initial_simplex": simplex, "maxiter": 800, "xatol": 1e-3, "fatol": 1e-4},
        )
        p = res.x

    M_final = make_M(p)
    Mi = invert_M(M_final)
    px = apply_M(Mi, ref_pts_utm)
    cx = px[:, 0] - x0
    cy = px[:, 1] - y0
    ok = (cx >= 0) & (cx < (x1 - x0 - 1)) & (cy >= 0) & (cy < (y1 - y0 - 1))
    d = dt[np.round(cy[ok]).astype(int), np.round(cx[ok]).astype(int)]
    m_per_px = M_stats(M_final)["m_per_px"]
    diag = {
        "n_ref_pts": int(len(ref_pts_utm)),
        "n_in_crop": int(ok.sum()),
        "median_err_px": round(float(np.median(d)), 2),
        "p90_err_px": round(float(np.percentile(d, 90)), 2),
        "median_err_m": round(float(np.median(d)) * m_per_px, 2),
        "p90_err_m": round(float(np.percentile(d, 90)) * m_per_px, 2),
        "shift_m": [round(float(p[0]), 1), round(float(p[1]), 1)],
        "drot_deg": round(float(np.degrees(p[2])), 3),
        "dscale_pct": round(float((np.exp(p[3]) - 1.0) * 100), 3),
    }
    return M_final, diag


def sample_lines(geoms, spacing_m: float = 40.0) -> np.ndarray:
    pts = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type == "Polygon":
            parts = [g.exterior] + list(g.interiors)
        elif g.geom_type == "MultiPolygon":
            parts = []
            for p in g.geoms:
                parts.append(p.exterior)
                parts.extend(p.interiors)
        elif g.geom_type == "LineString":
            parts = [g]
        elif hasattr(g, "geoms"):
            pts.extend(sample_lines(list(g.geoms), spacing_m).tolist())
            continue
        else:
            continue
        for ls in parts:
            L = ls.length
            if L <= 0:
                continue
            n = max(2, int(np.ceil(L / spacing_m)))
            for s in np.linspace(0, L, n):
                pt = ls.interpolate(s)
                pts.append([pt.x, pt.y])
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 2))


def build_base_sheets():
    rox = G.load_cousub_utm()
    roads = G.load_osm_roads_utm()
    ww = G.load_osm_waterways_utm()
    water = G.load_tiger_water_utm()

    # Exact neighbor triple-points
    v0 = (364697.9, 4945870.3)  # Andover-Byron-Roxbury (NW)
    v1 = (376135.3, 4952279.8)  # Byron-Weld-Roxbury (NE)
    v2 = (380172.1, 4942649.8)  # Weld-Carthage-Roxbury (SE)
    v3 = (377012.9, 4940876.8)  # Mexico-Carthage-Roxbury (S)
    v4 = (373664.4, 4941528.8)  # Mexico-Rumford-Roxbury (S-mid)
    v5 = (368608.8, 4938827.8)  # Andover-Rumford-Roxbury (SW)

    # Known ponds & intersections
    birch_pond = (376557.5, 4944437.6)
    bunker_pond = (372001.1, 4946905.6)
    muskrat_pond = (375800.0, 4951986.8)
    ellis_island = (367616.6, 4946658.0)
    rt17_rt120_frye_xover_17 = (374621.9, 4942163.1)
    rt120_frye_xover_120 = (374169.2, 4941878.5)
    rt120_moore = (374214.4, 4941820.0)
    rt120_horseshoe = (370714.9, 4942594.0)
    horseshoe_swain = (369988.4, 4940374.8)
    rt120_main = (366928.9, 4944796.5)
    rt17_walker = (374227.8, 4946531.1)

    # Initial visually read pixel GCPs from qa/roxbury/grids/map_{1..4}_grid.jpg
    base_gcps = {
        "1": {
            "crop": (150, 200, 3150, 2300),
            "px": [
                [2820, 2145],  # v2 Weld-Carthage-Roxbury
                [1560, 2160],  # v3 Mexico-Carthage-Roxbury
                [1990, 960],   # Birch Pond
                [902, 1348],   # Rt 120 x Frye Crossover Rd
                [995, 1320],   # Rt 17 x Frye Crossover Rd
            ],
            "utm": [v2, v3, birch_pond, rt120_frye_xover_120, rt17_rt120_frye_xover_17],
        },
        "2": {
            "crop": (420, 350, 3000, 2050),
            "px": [
                [540, 1898],   # v5 Andover-Rumford-Roxbury
                [2558, 1902],  # v4 Mexico-Rumford-Roxbury
                [1435, 1385],  # Rt 120 x Horseshoe Valley? Wait let's use Swain Farm & v4/v5 + road line
                [1128, 1685],  # Horseshoe Valley x Swain Farm? Let's seed with 2 exact corners + rotation
            ],
            "utm": [v5, v4, rt120_horseshoe, horseshoe_swain],
        },
        "3": {
            "crop": (100, 420, 3300, 2250),
            "px": [
                [182, 635],    # v0 Andover-Byron-Roxbury
                [1220, 880],   # Ellis Pond Island 27
                [2590, 1465],  # Bunker Pond
                [790, 1345],   # Main St x Rt 120
            ],
            "utm": [v0, ellis_island, bunker_pond, rt120_main],
        },
        "4": {
            "crop": (350, 180, 3050, 2250),
            "px": [
                [2920, 265],   # v1 Byron-Weld-Roxbury
                [2775, 290],   # Muskrat Pond
                [1370, 1525],  # Rt 17 x Walker Brook Rd (approx)
            ],
            "utm": [v1, muskrat_pond, rt17_walker],
        },
    }

    # Build reference geometry list for base sheets (town boundary + major roads + named waterbodies)
    major_roads = [ls for nm, hwy, ls in roads if hwy in ("primary", "secondary", "tertiary") or any(k in nm.lower() for k in ("roxbury", "horseshoe", "swain", "bunker pond", "walker brook", "frye", "moore", "main street", "east shore", "south shore", "byron", "west shore", "green acres", "mine notch", "canwell"))]
    water_polys = [g for nm, g in water if g.intersects(rox.buffer(200))]
    ref_geoms = [rox.boundary] + major_roads + water_polys
    ref_pts_all = sample_lines(ref_geoms, spacing_m=45.0)

    # Solve Map 1 & Map 3 first (exact 3+ crisp GCPs) and double-check Map 2 & Map 4
    # Actually Map 2's v5 and v4 alone define exact similarity (2 points!), zero guesswork!
    base_gcps["2"]["px"] = [[540, 1898], [2558, 1902]]
    base_gcps["2"]["utm"] = [v5, v4]
    # Wait: Map 4's v1 & Muskrat Pond are close together, so use Map 1's rotation+scale to seed Map 4!

    results = {}
    for s in ["1", "2", "3"]:
        info = base_gcps[s]
        M0 = fit_similarity(np.array(info["px"], float), np.array(info["utm"], float))
        print(f"Sheet {s} init:", M_stats(M0))
        # Filter reference pts to within sheet footprint in UTM
        cb = info["crop"]
        corners_px = np.array([[cb[0], cb[1]], [cb[2], cb[1]], [cb[2], cb[3]], [cb[0], cb[3]]], float)
        corners_utm = apply_M(M0, corners_px)
        poly_utm = Polygon(corners_utm).buffer(400.0)
        pts_in = ref_pts_all[[poly_utm.contains(Point(p)) for p in ref_pts_all]]
        # For clean town-boundary + road refinement, keep scale tightly anchored to measured scale bar (~2.82 m/px)
        M1, diag = refine_ref_to_ink(M0, s, cb, pts_in, d_clip_px=45.0, min_comp_dim=45, max_shift_m=400.0, max_rot_deg=3.0, max_scale_frac=0.02)
        print(f"Sheet {s} refined:", M_stats(M1), diag)
        results[s] = {"M": M1.tolist(), "Minv": invert_M(M1).tolist(), "stats": M_stats(M1), "diag": diag, "crop": list(cb)}

    # Seed Map 4 from exact v1 triple point + measured scale bar (2.8222 m/px) and mean rot of Sheets 1-3!
    mean_rot = np.mean([results[s]["stats"]["rot_deg"] for s in ("1", "2", "3")])
    mean_m_px = 2.8222
    rad = np.radians(mean_rot)
    a = mean_m_px * np.cos(rad)
    b_ = mean_m_px * np.sin(rad)
    # Map pixel (2920, 265) -> v1
    px_v1 = np.array([2920.0, 265.0])
    tx = v1[0] - (a * px_v1[0] + b_ * px_v1[1])
    ty = v1[1] - (b_ * px_v1[0] - a * px_v1[1])
    M4_0 = np.array([[a, b_, tx], [b_, -a, ty]], float)
    print(f"Sheet 4 init (seeded from mean rot={mean_rot:.3f}, m/px={mean_m_px:.4f}):", M_stats(M4_0))
    cb4 = base_gcps["4"]["crop"]
    corners4 = apply_M(M4_0, np.array([[cb4[0], cb4[1]], [cb4[2], cb4[1]], [cb4[2], cb4[3]], [cb4[0], cb4[3]]], float))
    poly4 = Polygon(corners4).buffer(400.0)
    pts4 = ref_pts_all[[poly4.contains(Point(p)) for p in ref_pts_all]]
    M4_1, diag4 = refine_ref_to_ink(M4_0, "4", cb4, pts4, d_clip_px=45.0, min_comp_dim=45, max_shift_m=400.0, max_rot_deg=3.0, max_scale_frac=0.015)
    print(f"Sheet 4 refined:", M_stats(M4_1), diag4)
    results["4"] = {"M": M4_1.tolist(), "Minv": invert_M(M4_1).tolist(), "stats": M_stats(M4_1), "diag": diag4, "crop": list(cb4)}

    return results


def plot_base_mosaic(results: dict):
    rox = G.load_cousub_utm()
    roads = G.load_osm_roads_utm()
    water = G.load_tiger_water_utm()

    os.makedirs(os.path.join(C.QA_DIR, "georef"), exist_ok=True)
    # Render a composite mosaic covering Roxbury at 10 m/px
    xmin, ymin, xmax, ymax = rox.bounds
    pad = 800.0
    xmin, ymin, xmax, ymax = xmin - pad, ymin - pad, xmax + pad, ymax + pad
    res = 8.0
    W = int(np.ceil((xmax - xmin) / res))
    H = int(np.ceil((ymax - ymin) / res))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    colors = {
        "1": (200, 80, 0),
        "2": (0, 140, 0),
        "3": (150, 0, 150),
        "4": (0, 120, 180),
    }

    for s in ["1", "2", "3", "4"]:
        M = np.array(results[s]["M"], float)
        Mi = np.array(results[s]["Minv"], float)
        cb = results[s]["crop"]
        gray = cv2.imread(C.sheet_image_path(s), cv2.IMREAD_GRAYSCALE)
        # Mask outside crop
        mask = np.zeros_like(gray, dtype=np.uint8)
        mask[cb[1]:cb[3], cb[0]:cb[2]] = 1
        ink = ((gray < 175) & (mask == 1)).astype(np.uint8) * 255
        # Compose transform: image(px) -> UTM -> canvas(c,r)
        # c = (E - xmin)/res, r = (ymax - N)/res
        M_to_c = np.array([
            [M[0, 0] / res, M[0, 1] / res, (M[0, 2] - xmin) / res],
            [-M[1, 0] / res, -M[1, 1] / res, (ymax - M[1, 2]) / res],
        ], dtype=np.float64)
        warped = cv2.warpAffine(ink, M_to_c, (W, H), flags=cv2.INTER_AREA)
        col = colors[s]
        sel = warped > 30
        canvas[sel] = col

    def to_cr(coords):
        arr = np.asarray(coords, float)
        c = (arr[:, 0] - xmin) / res
        r = (ymax - arr[:, 1]) / res
        return np.round(np.column_stack([c, r])).astype(np.int32)

    # Overlay TIGER water (light blue)
    for nm, g in water:
        if g.intersects(rox.buffer(300)):
            polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for p in polys:
                cv2.polylines(canvas, [to_cr(p.exterior.coords)], True, (255, 160, 0), 2)
                for h in p.interiors:
                    cv2.polylines(canvas, [to_cr(h.coords)], True, (255, 160, 0), 2)

    # Overlay OSM roads (green/orange)
    for nm, hwy, ls in roads:
        if ls.intersects(rox.buffer(300)):
            if hwy in ("primary", "secondary", "tertiary"):
                cv2.polylines(canvas, [to_cr(ls.coords)], False, (0, 180, 255), 3)
            else:
                cv2.polylines(canvas, [to_cr(ls.coords)], False, (100, 210, 100), 1)

    # Overlay TIGER boundary (red)
    cv2.polylines(canvas, [to_cr(rox.exterior.coords)], True, (0, 0, 255), 3)

    out_path = os.path.join(C.QA_DIR, "georef", "base_mosaic_vs_ref.png")
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({W}x{H})")


def main():
    C.ensure_dirs()
    results = build_base_sheets()
    with open(os.path.join(C.WORK_DIR, "georef_base.json"), "w") as f:
        json.dump(results, f, indent=2)
    plot_base_mosaic(results)


if __name__ == "__main__":
    main()
