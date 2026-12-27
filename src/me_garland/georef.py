"""Stage 1: Georeference Garland's town index map (legend_north.png) to TIGER
cousub 2301927190 + roads + water, extract all 13 official sheet polygons,
then lock each individual 300 DPI map sheet (1..13) onto the georeferenced
index parcel fabric + TIGER roads via multi-scale inverse-Chamfer alignment.

Outputs:
  * data/garland/work/legend_north.png (if missing)
  * data/garland/work/georef.json
  * data/garland/work/sheet_polys.json
  * qa/garland/georef_sheets_vs_tiger.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def ensure_legend_north() -> str:
    p = os.path.join(C.WORK_DIR, "legend_north.png")
    if not os.path.exists(p):
        leg = cv2.imread(C.sheet_image_path("legend"), cv2.IMREAD_COLOR)
        leg_n = cv2.rotate(leg, cv2.ROTATE_90_COUNTERCLOCKWISE)
        cv2.imwrite(p, leg_n)
    return p


def extract_legend_sheets(leg_gray: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Extract the 13 bold-bordered sheet polygons and overall town polygon from legend_north."""
    H, W = leg_gray.shape
    # Work at 0.5x for speed & robustness (still 1650x2550!)
    s = 0.5
    small = cv2.resize(leg_gray, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    # Restrict roughly inside outer page frame (exclude top/bottom text banners)
    roi = np.zeros_like(small, dtype=np.uint8)
    roi[int(sh * 0.19):int(sh * 0.80), int(sw * 0.05):int(sw * 0.94)] = 1

    # Bold Map index boundary lines are much darker/thicker than thin gray parcel lines
    dark = ((small < 130) & (roi == 1)).astype(np.uint8)
    # Remove thin isolated text/parcel lines with a small close then check?
    # Actually at 0.5x, thick sheet borders are 2-4 px solid black; thin parcel lines are <130? Wait check via opening OR component size!
    n, lbl, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    # Thick borders form one giant connected network covering the whole town!
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 400:
            keep[i] = True
    borders = keep[lbl].astype(np.uint8)
    # Close tiny 1-3 px anti-aliasing breaks along borders (keep sheet 13 intact!)
    borders = cv2.morphologyEx(borders, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Flood-fill white background inside the ROI to separate exterior from 13 sheet interiors
    bg = (borders == 0).astype(np.uint8)
    nb, lb, sb, cb = cv2.connectedComponentsWithStats(bg, 4)
    # Border-touching bg ids are exterior
    ext_ids = set(np.unique(np.concatenate([lb[0, :], lb[-1, :], lb[:, 0], lb[:, -1]])))
    ext_ids.discard(0)

    # Interior sheet basins have large area (> 10,000 px at 0.5x; Garland Pond is ~3,000 px at 0.5x!)
    cands = []
    for i in range(1, nb):
        if i in ext_ids:
            continue
        a = int(sb[i, cv2.CC_STAT_AREA])
        if a > 12000:
            cands.append((a, i, float(cb[i][0]) / s, float(cb[i][1]) / s))
    # Sort descending and take largest 13 (wait: check Garland Pond isn't included!)
    cands.sort(reverse=True)
    print(f"Found {len(cands)} candidate sheet basins in legend_north:")
    for a, i, cx, cy in cands[:16]:
        print(f"  cid={i:3d} area_0.5={a:7d} centroid_px=({cx:6.1f}, {cy:6.1f})")

    if len(cands) < 13:
        raise RuntimeError(f"Expected 13 sheet basins, got {len(cands)}")
    # Keep only the 13 sheets; if Garland Pond splits sheet 1/4/13 or creates a tiny basin, filter > 18000 or keep top 13
    # Actually Garland Pond is ~3,000 px at 0.5x, West Garland Pond is ~500 px. Top 13 are the 13 sheets!
    sheets_raw = cands[:13]

    # Map sheet numbers by centroid layout:
    # Garland has 4 rows (south->north = decreasing y):
    #   bottom row (largest y): 1, 2, 3 (left->right)
    #   inset 13: between rows 1-2 & cols 1-2 (smallest area!)
    #   row 2: 4, 5, 6
    #   row 3: 7, 8, 9
    #   top row (smallest y): 10, 11, 12
    inset = min(sheets_raw, key=lambda t: t[0])
    main12 = [t for t in sheets_raw if t != inset]
    # Sort main12 by y descending (south to north) -> 4 groups of 3
    main12.sort(key=lambda t: -t[3])
    named: dict[str, tuple] = {"13": inset}
    for r in range(4):
        row_items = sorted(main12[r * 3:(r + 1) * 3], key=lambda t: t[2])  # west->east
        for c_idx, item in enumerate(row_items):
            sheet_num = str(r * 3 + c_idx + 1)
            named[sheet_num] = item

    # Extract clean polygon contours in full-res pixel coords
    sheet_px: dict[str, np.ndarray] = {}
    for sn, (a, cid, cx, cy) in named.items():
        mask = (lb == cid).astype(np.uint8)
        # Slightly dilate by 1 px at 0.5x so adjacent sheets meet without gaps!
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        eps = max(1.0, 0.0012 * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64) / s
        sheet_px[sn] = approx
        print(f"  Sheet {sn:2s}: centroid=({cx:6.1f}, {cy:6.1f}) area_0.5={a:7d} verts={len(approx)}")

    # Also build overall town polygon (union of all 13 sheet polygons, bridging 1-4px seam gaps)
    town_poly = unary_union([Polygon(v).buffer(6.0) for v in sheet_px.values()]).buffer(-6.0).buffer(0)
    if isinstance(town_poly, MultiPolygon):
        town_poly = max(town_poly.geoms, key=lambda g: g.area)
    # Remove any small interior hole (like Garland Pond) for boundary IoU comparison
    town_ext = np.array(town_poly.exterior.coords, dtype=np.float64)
    print(f"Combined town_poly: area_px={town_poly.area:.0f} (sum sheets={sum(Polygon(v).area for v in sheet_px.values()):.0f})")
    return sheet_px, town_ext


def fit_legend_to_tiger(
    town_px: np.ndarray,
    leg_gray: np.ndarray,
    leg_bgr: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit 6-DOF affine mapping legend_north pixel (x, y) -> UTM 19N (E, N).
    Initialize from bbox + slight north-arrow rotation, optimize town IoU,
    then refine with Garland Pond + TIGER roads Chamfer distance."""
    cousub_u = G.load_cousub_utm()
    c_minx, c_miny, c_maxx, c_maxy = cousub_u.bounds
    cx_u, cy_u = 0.5 * (c_minx + c_maxx), 0.5 * (c_miny + c_maxy)

    px_min = town_px.min(axis=0)
    px_max = town_px.max(axis=0)
    cx_p, cy_p = 0.5 * (px_min + px_max)
    # Note: image y goes DOWN, UTM N goes UP!
    # Stage A: initialize scale from minAreaRect widths (immune to 10.7 deg rotation!)
    mr_u = cv2.minAreaRect(np.array(cousub_u.exterior.coords, dtype=np.float32))
    mr_l = cv2.minAreaRect(town_px.astype(np.float32))
    s0 = min(mr_u[1]) / min(mr_l[1])
    print(f"Initial legend scale (minAreaRect): {s0:.4f} m/px ({s0/0.3048:.3f} ft/px)")

    def make_affine(params):
        # params: (sc, theta_deg, tx, ty) mapping centered px -> UTM
        sc, th, tx, ty = params
        rad = math.radians(th)
        ca, sa = math.cos(rad), math.sin(rad)
        # x_u = tx + sc*(ca*dx + sa*dy_up) where dy_up = -(y - cy_p)
        # y_u = ty + sc*(-sa*dx + ca*dy_up)
        # So in terms of (x, y):
        a = sc * ca
        b = -sc * sa
        d = -sc * sa
        e = -sc * ca
        c = tx - a * cx_p - b * cy_p
        f = ty - d * cx_p - e * cy_p
        return np.array([[a, b, c], [d, e, f]], dtype=np.float64)

    def apply_M(pts, M):
        return pts @ M[:, :2].T + M[:, 2]

    def iou_loss(params):
        M = make_affine(params)
        u_pts = apply_M(town_px, M)
        p = Polygon(u_pts).buffer(0)
        if p.is_empty or p.area <= 0:
            return 1.0
        inter = p.intersection(cousub_u).area
        uni = p.union(cousub_u).area
        return 1.0 - inter / max(1.0, uni)

    # Coarse grid search over theta (Garland is rotated ~10.7 deg relative to UTM north)
    best_th, best_loss = 0.0, 1.0
    for th in np.linspace(-15.0, 15.0, 61):
        l = iou_loss([s0, th, cx_u, cy_u])
        if l < best_loss:
            best_loss, best_th = l, float(th)
    res1 = minimize(iou_loss, [s0, best_th, cx_u, cy_u], method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 400})
    iou1 = 1.0 - res1.fun
    print(f"Stage A (town IoU similarity): theta={res1.x[1]:.3f} deg, sc={res1.x[0]:.4f} m/px, IoU={iou1:.5f}")

    # Stage B: Refine with TIGER roads + Garland Pond water polygon vs legend_north dark parcel/road ink!
    # Rasterize legend_north dark ink (including roads & thin parcel lines < 220) at 0.5x into DT
    M_init = make_affine(res1.x)
    # Use distance transform on legend_north dark ink (gray < 215) in ROI
    sh_f = 0.5
    leg_s = cv2.resize(leg_gray, (int(leg_gray.shape[1] * sh_f), int(leg_gray.shape[0] * sh_f)), interpolation=cv2.INTER_AREA)
    # Exclude bottom legend banner & outer border
    leg_ink = (leg_s < 215).astype(np.uint8)
    dt_leg = cv2.distanceTransform(1 - leg_ink, cv2.DIST_L2, 3)

    # Blue ponds in legend_north
    b, gg, r = cv2.split(leg_bgr)
    pond_px_mask = ((b.astype(np.int16) - r.astype(np.int16)) > 15).astype(np.uint8)
    # Remove bottom Welcome logo (y > 4100)
    pond_px_mask[4100:, :] = 0
    pond_s = cv2.resize(pond_px_mask, (leg_s.shape[1], leg_s.shape[0]), interpolation=cv2.INTER_NEAREST)
    dt_pond = cv2.distanceTransform(1 - pond_s, cv2.DIST_L2, 3)

    # Sample TIGER road points (every ~50 m) inside Garland
    roads_fc = json.load(open(os.path.join(C.REF_DIR, "garland_roads.geojson")))
    road_pts = []
    for ft in roads_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        lines = list(g.geoms) if hasattr(g, "geoms") else [g]
        for ln in lines:
            L = ln.length
            n_s = max(2, int(L / 45.0))
            for d in np.linspace(0, L, n_s):
                pt = ln.interpolate(d)
                if cousub_u.buffer(20.0).contains(pt):
                    road_pts.append((pt.x, pt.y))
    road_pts = np.array(road_pts, dtype=np.float64)

    # Sample TIGER water boundary points (Garland Pond + West Garland Pond = top 2 > 20 ac)
    water_fc = json.load(open(os.path.join(C.REF_DIR, "garland_water.geojson")))
    water_pts = []
    for ft in water_fc["features"]:
        gg_w = shape(ft["geometry"])
        if G.geodesic_area_acres(gg_w) >= 20.0:
            gu = G.to_utm(gg_w)
            bdy = gu.boundary
            L = bdy.length
            for d in np.linspace(0, L, max(20, int(L / 30.0))):
                pt = bdy.interpolate(d)
                water_pts.append((pt.x, pt.y))
    water_pts = np.array(water_pts, dtype=np.float64)
    print(f"Sampled {len(road_pts)} TIGER road pts, {len(water_pts)} TIGER pond boundary pts")

    # Town boundary sample points
    bdy = cousub_u.boundary
    bdy_pts = np.array([(bdy.interpolate(d).x, bdy.interpolate(d).y)
                        for d in np.linspace(0, bdy.length, 400)], dtype=np.float64)

    def chamfer_cost_M(M_2x3):
        # Invert M_2x3: UTM -> full-res legend px
        A = M_2x3[:, :2]
        t = M_2x3[:, 2]
        A_inv = np.linalg.inv(A)
        def to_dt(pts_u):
            p = (pts_u - t) @ A_inv.T * sh_f
            ix = np.clip(np.round(p[:, 0]).astype(np.int32), 0, dt_leg.shape[1] - 1)
            iy = np.clip(np.round(p[:, 1]).astype(np.int32), 0, dt_leg.shape[0] - 1)
            return ix, iy
        ix_r, iy_r = to_dt(road_pts)
        dr = np.minimum(dt_leg[iy_r, ix_r], 30.0).mean()
        ix_b, iy_b = to_dt(bdy_pts)
        db = np.minimum(dt_leg[iy_b, ix_b], 30.0).mean()
        dw = 0.0
        if len(water_pts):
            ix_w, iy_w = to_dt(water_pts)
            dw = np.minimum(dt_pond[iy_w, ix_w], 30.0).mean()
        return 0.50 * dr + 0.30 * db + 0.20 * dw

    # Optimize 6-DOF affine perturbation starting from M_init!
    def loss6(dp):
        # dp = (da, db, dc, dd, de, df) in relative units
        dM = np.array([
            [res1.x[0] * dp[0], res1.x[0] * dp[1], dp[2]],
            [res1.x[0] * dp[3], res1.x[0] * dp[4], dp[5]],
        ])
        M = M_init + dM
        return chamfer_cost_M(M)

    c0 = chamfer_cost_M(M_init)
    res2 = minimize(loss6, np.zeros(6), method="Powell",
                    options={"xtol": 1e-4, "ftol": 1e-4, "maxiter": 300})
    dp = res2.x
    M_final = M_init + np.array([
        [res1.x[0] * dp[0], res1.x[0] * dp[1], dp[2]],
        [res1.x[0] * dp[3], res1.x[0] * dp[4], dp[5]],
    ])

    # Evaluate final errors in meters
    A_inv = np.linalg.inv(M_final[:, :2])
    def px_err_m(pts_u, dt_arr):
        p = (pts_u - M_final[:, 2]) @ A_inv.T * sh_f
        ix = np.clip(np.round(p[:, 0]).astype(np.int32), 0, dt_arr.shape[1] - 1)
        iy = np.clip(np.round(p[:, 1]).astype(np.int32), 0, dt_arr.shape[0] - 1)
        return dt_arr[iy, ix] / sh_f * res1.x[0]

    u_pts = apply_M(town_px, M_final)
    tp = Polygon(u_pts).buffer(0)
    iou2 = tp.intersection(cousub_u).area / max(1.0, tp.union(cousub_u).area)
    road_err = px_err_m(road_pts, dt_leg)
    bdy_err = px_err_m(bdy_pts, dt_leg)
    wat_err = px_err_m(water_pts, dt_pond) if len(water_pts) else np.array([0.0])

    # Also compute exact town polygon area
    stats = {
        "M_px_to_utm": M_final.tolist(),
        "theta_deg": round(float(res1.x[1]), 4),
        "iou_tiger": round(float(iou2), 5),
        "town_acres_legend": round(float(tp.area * G.ACRES_PER_M2), 2),
        "town_acres_tiger": round(float(cousub_u.area * G.ACRES_PER_M2), 2),
        "chamfer_before_px05": round(float(c0), 3),
        "chamfer_after_px05": round(float(res2.fun), 3),
        "road_err_med_m": round(float(np.median(road_err)), 2),
        "bdy_err_med_m": round(float(np.median(bdy_err)), 2),
        "water_err_med_m": round(float(np.median(wat_err)), 2),
    }
    print(f"Stage B (6-DOF Chamfer): IoU={iou2:.5f} road_med={stats['road_err_med_m']}m "
          f"bdy_med={stats['bdy_err_med_m']}m water_med={stats['water_err_med_m']}m "
          f"legend_ac={stats['town_acres_legend']} tiger_ac={stats['town_acres_tiger']}")
    return M_final, stats


def find_sheet_frame_mask(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Return conservative inner map-frame rectangle (x0, y0, x1, y1) excluding
    the right-hand title/legend sidebar and outer page border."""
    H, W = gray.shape
    # Look at the vertical divider separating map frame from sidebar (around x=4380..4480)
    dark = (gray < 180).astype(np.uint8)
    col_sub = dark[:, 4300:4520].mean(axis=0)
    # Wait: if slightly rotated, divider x varies +/- 20 px; use conservative margin inside it!
    # Find peak column density in [4300, 4520], subtract 25 px
    x_div = 4300 + int(np.argmax(col_sub))
    # Left border in [150, 320]
    col_l = dark[:, 150:320].mean(axis=0)
    x_left = 150 + int(np.argmax(col_l))
    # Top/bottom borders
    row_t = dark[40:220, :x_div].mean(axis=1)
    y_top = 40 + int(np.argmax(row_t))
    row_b = dark[3100:3280, :x_div].mean(axis=1)
    y_bot = 3100 + int(np.argmax(row_b))
    # Slightly inset to avoid picking up the frame border itself during matching
    return x_left + 12, y_top + 12, x_div - 12, y_bot - 12


def georef_sheet(
    sheet: str,
    sheet_poly_utm: Polygon,
    M_leg: np.ndarray,
    dt_utm: np.ndarray,
    dt_meta: dict,
    road_pts: np.ndarray,
    water_pts: np.ndarray,
    leg_theta_deg: float = -10.7,
) -> dict:
    """Lock sheet map_s.png onto the georeferenced legend ink DT (dt_utm) + TIGER roads."""
    bgr = cv2.imread(C.sheet_image_path(sheet), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    fx0, fy0, fx1, fy1 = find_sheet_frame_mask(gray)

    # Approximate scale from printed scale bar:
    # Maps 1..12: 270.5 px = 1000 ft -> 1.1268 m/px
    # Map 13:     293.0 px = 400 ft  -> 0.4161 m/px
    m_per_px_0 = 0.4161 if sheet == "13" else 1.1268

    # Extract clean sample points of sheet's black linework (exclude blue, text clutter filtered by thinness/length?
    # Actually keeping ink pixels inside the map frame works great, prefer darker < 150 = parcel & road lines!)
    sub_bgr = bgr[fy0:fy1, fx0:fx1]
    sub_gray = gray[fy0:fy1, fx0:fx1]
    b, gg, r = cv2.split(sub_bgr)
    is_blue = ((b.astype(np.int16) - r.astype(np.int16)) > 15)
    # Exclude pure small interior text by using slightly higher threshold + checking line connectivity
    ink = ((sub_gray < 140) & (~is_blue)).astype(np.uint8)
    # Keep long linework components (>= 80 px max dim) so lot-number digits don't dilute Chamfer!
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    maxd = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    keep = (maxd >= 80)
    keep[0] = False
    line_ink = keep[lbl].astype(np.uint8)

    ys, xs = np.where(line_ink > 0)
    # Subsample up to 4500 evenly spread points for fast accurate Chamfer
    if len(xs) > 4500:
        idx = np.linspace(0, len(xs) - 1, 4500, dtype=np.int32)
        xs, ys = xs[idx], ys[idx]
    ink_pts = np.column_stack([xs + fx0, ys + fy0]).astype(np.float64)

    # Also locate sheet's blue pond contour if significant (helps anchor 1, 2, 4, 5, 13!)
    pond_mask = (is_blue).astype(np.uint8)
    pond_ys, pond_xs = np.where(pond_mask > 0)

    # Sheet center pixel & target UTM centroid (from legend sheet_poly_utm)
    cx_p, cy_p = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
    pc_u = sheet_poly_utm.centroid
    tx0, ty0 = pc_u.x, pc_u.y

    # Unpack dt_utm metadata
    ux0, uy1, res_m = dt_meta["x0"], dt_meta["y_max"], dt_meta["res_m"]
    dh, dw = dt_utm.shape

    def make_M(sc, th_deg, tx, ty):
        rad = math.radians(th_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        a = sc * ca
        b_ = -sc * sa
        d = -sc * sa
        e = -sc * ca
        c = tx - a * cx_p - b_ * cy_p
        f = ty - d * cx_p - e * cy_p
        return np.array([[a, b_, c], [d, e, f]], dtype=np.float64)

    def score_M(M):
        # Transform ink_pts -> UTM -> dt_utm pixel
        u = ink_pts @ M[:, :2].T + M[:, 2]
        ix = np.round((u[:, 0] - ux0) / res_m).astype(np.int32)
        iy = np.round((uy1 - u[:, 1]) / res_m).astype(np.int32)
        inb = (ix >= 0) & (ix < dw) & (iy >= 0) & (iy < dh)
        if inb.sum() < 200:
            return 1e6
        d = np.minimum(dt_utm[iy[inb], ix[inb]], 80.0)
        # Penalize points falling outside legend grid mildly
        oob = (~inb).mean() * 40.0
        return float(d.mean() + oob)

    # Multi-scale coarse grid search for (tx, ty) around sheet_poly_utm centroid!
    # Wait: the sheet frame may be centered slightly off from the sheet polygon centroid
    # because P/O neighboring sheets pad asymmetrically on 1..12 (e.g. map 1 has wide top/right padding!)
    # Search half-extent around sheet_poly_utm centroid
    s_minx, s_miny, s_maxx, s_maxy = sheet_poly_utm.bounds
    if sheet == "13":
        dx_rng = np.linspace(-500, 500, 21)
        dy_rng = np.linspace(-500, 500, 21)
        th_rng = [leg_theta_deg - 1.2, leg_theta_deg, leg_theta_deg + 1.2]
        tx_init, ty_init = 0.5 * (s_minx + s_maxx), 0.5 * (s_miny + s_maxy)
    else:
        dx_rng = np.linspace(-900, 900, 25)
        dy_rng = np.linspace(-900, 900, 25)
        th_rng = [leg_theta_deg - 1.2, leg_theta_deg, leg_theta_deg + 1.2]
        tx_init, ty_init = 0.5 * (s_minx + s_maxx), 0.5 * (s_miny + s_maxy)

    # Fast coarse pass using 1000 subsample
    ink_sub = ink_pts[::max(1, len(ink_pts) // 1000)]
    best = (1e9, m_per_px_0, 0.0, tx_init, ty_init)
    for th in th_rng:
        rad = math.radians(th)
        ca, sa = math.cos(rad), math.sin(rad)
        rx = m_per_px_0 * (ca * (ink_sub[:, 0] - cx_p) - sa * (ink_sub[:, 1] - cy_p))
        ry = m_per_px_0 * (-sa * (ink_sub[:, 0] - cx_p) - ca * (ink_sub[:, 1] - cy_p))
        for ddx in dx_rng:
            ix = np.round((rx + tx_init + ddx - ux0) / res_m).astype(np.int32)
            for ddy in dy_rng:
                iy = np.round((uy1 - (ry + ty_init + ddy)) / res_m).astype(np.int32)
                inb = (ix >= 0) & (ix < dw) & (iy >= 0) & (iy < dh)
                if inb.sum() < 150:
                    continue
                val = float(np.minimum(dt_utm[iy[inb], ix[inb]], 80.0).mean()) + (~inb).mean() * 40.0
                if val < best[0]:
                    best = (val, m_per_px_0, th, tx_init + float(ddx), ty_init + float(ddy))

    # Fine Powell refinement on full 4500-point ink_pts (4-DOF similarity)
    _, sc_b, th_b, tx_b, ty_b = best
    # Also do a local 2nd-stage grid around best (+/- 120 m) on full points to escape any grid notch
    best2 = (score_M(make_M(sc_b, th_b, tx_b, ty_b)), sc_b, th_b, tx_b, ty_b)
    for ddx in np.linspace(-100, 100, 9):
        for ddy in np.linspace(-100, 100, 9):
            v = score_M(make_M(sc_b, th_b, tx_b + ddx, ty_b + ddy))
            if v < best2[0]:
                best2 = (v, sc_b, th_b, tx_b + float(ddx), ty_b + float(ddy))

    res = minimize(lambda p: score_M(make_M(*p)), list(best2[1:]), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})
    sc_f, th_f, tx_f, ty_f = res.x
    M_sim = make_M(sc_f, th_f, tx_f, ty_f)

    # Final 6-DOF affine refinement (captures minor scanner aspect/shear!)
    def loss_aff(dp):
        dM = np.array([
            [sc_f * dp[0], sc_f * dp[1], dp[2]],
            [sc_f * dp[3], sc_f * dp[4], dp[5]],
        ])
        return score_M(M_sim + dM)

    res_a = minimize(loss_aff, np.zeros(6), method="Powell",
                     options={"xtol": 1e-4, "ftol": 1e-3, "maxiter": 250})
    dp = res_a.x
    M_f = M_sim + np.array([
        [sc_f * dp[0], sc_f * dp[1], dp[2]],
        [sc_f * dp[3], sc_f * dp[4], dp[5]],
    ])

    # Compute final residual error in meters (median & p90)
    u = ink_pts @ M_f[:, :2].T + M_f[:, 2]
    ix = np.clip(np.round((u[:, 0] - ux0) / res_m).astype(np.int32), 0, dw - 1)
    iy = np.clip(np.round((uy1 - u[:, 1]) / res_m).astype(np.int32), 0, dh - 1)
    errs = dt_utm[iy, ix]
    med_m = float(np.median(errs))
    p90_m = float(np.percentile(errs, 90))
    # Actual scale in ft/px & px/ft
    sx = float(np.linalg.norm(M_f[:, 0]))
    sy = float(np.linalg.norm(M_f[:, 1]))
    m_per_px = 0.5 * (sx + sy)
    ft_per_px = m_per_px / 0.3048
    px_per_ft = 1.0 / ft_per_px

    print(f"map_{sheet:2s}: sc={m_per_px:.4f} m/px ({px_per_ft:.4f} px/ft) th={th_f:+.3f} deg "
          f"tx={tx_f:.0f} ty={ty_f:.0f} err_med={med_m:.1f}m p90={p90_m:.1f}m "
          f"frame=({fx0},{fy0})-({fx1},{fy1}) n_ink={len(ink_pts)}", flush=True)

    return {
        "sheet": sheet,
        "image_wh": [W, H],
        "frame_xyxy": [fx0, fy0, fx1, fy1],
        "M_px_to_utm": M_f.tolist(),
        "m_per_px": round(m_per_px, 6),
        "ft_per_px": round(ft_per_px, 6),
        "px_per_ft": round(px_per_ft, 6),
        "theta_deg": round(float(th_f), 4),
        "err_med_m": round(med_m, 2),
        "err_p90_m": round(p90_m, 2),
        "n_ink_pts": int(len(ink_pts)),
    }


def build_legend_utm_dt(leg_gray: np.ndarray, M_leg: np.ndarray, cousub_u: Polygon) -> tuple[np.ndarray, dict]:
    """Warp legend_north ink (gray < 215) into a clean 4 m/px UTM grid and compute Euclidean DT in meters."""
    minx, miny, maxx, maxy = cousub_u.bounds
    pad = 800.0
    x0, y0, x1, y1 = minx - pad, miny - pad, maxx + pad, maxy + pad
    res_m = 4.0
    dw = int(math.ceil((x1 - x0) / res_m))
    dh = int(math.ceil((y1 - y0) / res_m))

    # Build inverse affine mapping UTM grid pixel (gx, gy) -> legend_north full-res pixel (lx, ly)
    # UTM: X = x0 + gx*res_m, Y = y1 - gy*res_m
    T_grid_to_utm = np.array([[res_m, 0.0, x0], [0.0, -res_m, y1], [0.0, 0.0, 1.0]])
    T_leg_to_utm = np.vstack([M_leg, [0.0, 0.0, 1.0]])
    T_utm_to_leg = np.linalg.inv(T_leg_to_utm)
    # Warp legend ink (mask out legend banner y > 4050 and outer text margins)
    ink = (leg_gray < 215).astype(np.uint8) * 255
    ink[:900, :] = 0
    ink[4050:, :] = 0
    ink[:, :150] = 0
    ink[:, 3100:] = 0
    T_leg_to_grid = np.linalg.inv(T_grid_to_utm) @ T_leg_to_utm
    warped = cv2.warpAffine(ink, T_leg_to_grid[:2, :], (dw, dh), flags=cv2.INTER_NEAREST)
    # Also burn in TIGER roads (faintly? no, keep pure legend ink for pixel-exact sheet matching!)
    dt_px = cv2.distanceTransform((warped == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dt_m = dt_px * res_m
    return dt_m, {"x0": x0, "y_max": y1, "res_m": res_m, "shape": [dh, dw]}


def save_qa_plot(sheet_polys_utm: dict[str, Polygon], cousub_u: Polygon, georef: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 10), dpi=140)
    # TIGER boundary
    bx, by = cousub_u.exterior.xy
    ax.plot(bx, by, color="black", lw=2.2, label="TIGER 2024 Garland")
    # TIGER roads
    roads_fc = json.load(open(os.path.join(C.REF_DIR, "garland_roads.geojson")))
    for ft in roads_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        lines = list(g.geoms) if hasattr(g, "geoms") else [g]
        for ln in lines:
            rx, ry = ln.xy
            ax.plot(rx, ry, color="#cccccc", lw=0.6, zorder=1)
    # Sheet polygons from legend_north
    cmap = plt.get_cmap("tab20")
    for idx, s in enumerate(C.ALL_SHEETS):
        p = sheet_polys_utm[s]
        sx, sy = p.exterior.xy
        ax.fill(sx, sy, color=cmap(idx % 20), alpha=0.22, zorder=2)
        ax.plot(sx, sy, color=cmap(idx % 20), lw=1.4, zorder=3)
        c = p.centroid
        info = georef[s]
        ax.text(c.x, c.y, f"{s}\n({info['err_med_m']:.1f}m)", ha="center", va="center",
                fontsize=8, fontweight="bold", color="#111111", zorder=5)
        # Also plot warped sheet frame box (dashed gray)
        fx0, fy0, fx1, fy1 = info["frame_xyxy"]
        M = np.array(info["M_px_to_utm"])
        corners = np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1], [fx0, fy0]])
        cu = corners @ M[:, :2].T + M[:, 2]
        ax.plot(cu[:, 0], cu[:, 1], ls="--", lw=0.6, color="#555555", alpha=0.5, zorder=2)

    ax.set_aspect("equal")
    ax.set_title("Garland, ME — Georeferenced Index Sheet Polygons & Sheet Frames vs TIGER 2024")
    ax.legend(loc="upper right")
    fig.tight_layout()
    out = os.path.join(C.QA_DIR, "georef_sheets_vs_tiger.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    C.ensure_dirs()
    leg_path = ensure_legend_north()
    leg_bgr = cv2.imread(leg_path, cv2.IMREAD_COLOR)
    leg_gray = cv2.cvtColor(leg_bgr, cv2.COLOR_BGR2GRAY)

    sheet_px, town_px = extract_legend_sheets(leg_gray)
    M_leg, leg_stats = fit_legend_to_tiger(town_px, leg_gray, leg_bgr)

    cousub_u = G.load_cousub_utm()
    # Save sheet_polys.json (both UTM and WGS84)
    sheet_polys_out = {}
    sheet_polys_utm: dict[str, Polygon] = {}
    for s in C.ALL_SHEETS:
        pts_px = sheet_px[s]
        pts_u = pts_px @ M_leg[:, :2].T + M_leg[:, 2]
        pu = Polygon(pts_u).buffer(0)
        sheet_polys_utm[s] = pu
        pg = G.to_geo(pu)
        sheet_polys_out[s] = {
            "sheet": s,
            "area_acres": round(float(G.geodesic_area_acres(pg)), 2),
            "exterior_legend_px": pts_px.tolist(),
            "exterior_utm": [list(c) for c in pu.exterior.coords],
            "exterior_geo": [list(c) for c in pg.exterior.coords],
        }
    with open(os.path.join(C.WORK_DIR, "sheet_polys.json"), "w") as f:
        json.dump(sheet_polys_out, f, indent=2)

    dt_utm, dt_meta = build_legend_utm_dt(leg_gray, M_leg, cousub_u)

    georef: dict[str, dict] = {"_legend": leg_stats}
    for s in C.ALL_SHEETS:
        georef[s] = georef_sheet(
            s, sheet_polys_utm[s], M_leg, dt_utm, dt_meta,
            np.empty((0, 2)), np.empty((0, 2)),
            leg_theta_deg=float(leg_stats["theta_deg"]),
        )

    # Also compute exact sheet polygon exterior in each sheet's OWN pixel coordinates!
    for s in C.ALL_SHEETS:
        M = np.array(georef[s]["M_px_to_utm"])
        A_inv = np.linalg.inv(M[:, :2])
        pts_u = np.array(sheet_polys_out[s]["exterior_utm"], dtype=np.float64)
        pts_px = (pts_u - M[:, 2]) @ A_inv.T
        sheet_polys_out[s]["exterior_px"] = pts_px.tolist()
    with open(os.path.join(C.WORK_DIR, "sheet_polys.json"), "w") as f:
        json.dump(sheet_polys_out, f, indent=2)
    with open(os.path.join(C.WORK_DIR, "georef.json"), "w") as f:
        json.dump(georef, f, indent=2)

    save_qa_plot(sheet_polys_utm, cousub_u, georef)


if __name__ == "__main__":
    main()
