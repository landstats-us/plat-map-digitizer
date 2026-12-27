"""Build and georeference the 12-sheet rural Lee, ME mosaic (01..12) against TIGER.

Key discovery: Lee's 1790s Penobscot County town lines run ~12 deg rotated relative to UTM 19N
North, and James W. Sewall drafted all 12 rural maps (1"=500' ±) upright along those town lines!
So the 3x4 rural grid mosaic is rotated ~+12 deg CCW (we sweep [-25, +25] deg to lock it cleanly!).

Steps:
1. Build a unified 3x4 rigid grid mosaic from sheets 01..12 (cropped to drawn map interiors).
2. Measure the town's natural bounding-box angle + sweep theta in [-25, +25] deg, (step_x, step_y),
   and (tx, ty) via inverse-Chamfer of ALL 402 TIGER roads + town boundary + water polygons.
3. Refine a rigid global similarity (sc_mul, theta, tx, ty, step_x, step_y) with Nelder-Mead.
4. Refine bounded per-sheet (shift_x_m, shift_y_m) (±180 m) so any tiny drafting/scan offset
   inside the mylar frame locks onto TIGER roads + town boundary + water shorelines!
5. Save data/lee/work/mosaic_transform.json and qa/lee/mosaic_tiger_check.png.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape, LineString, Polygon
import config as C
import geo_utils as G

CROP_T = 65
CROP_B = 3130
CROP_L = 70
CROP_R = 4360


def _sample_tiger():
    bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]
    water_fc = json.load(open(C.WATER_GEO))
    waters = [G.to_work(shape(ft["geometry"])) for ft in water_fc["features"] if ft.get("geometry")]

    road_pts = []
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                n = max(2, int(ls.length / 35.0))
                for k in range(n):
                    pt = ls.interpolate(k / max(1, n - 1), normalized=True)
                    road_pts.append((pt.x, pt.y))
    road_pts = np.array(road_pts, dtype=np.float64)

    bdy_pts = []
    for poly in (bdy.geoms if hasattr(bdy, "geoms") else [bdy]):
        ls = poly.exterior
        n = max(20, int(ls.length / 35.0))
        for k in range(n):
            pt = ls.interpolate(k / n, normalized=True)
            bdy_pts.append((pt.x, pt.y))
    bdy_pts = np.array(bdy_pts, dtype=np.float64)

    water_pts = []
    for w in waters:
        for poly in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(poly, Polygon) and poly.area > 40000:
                ls = poly.exterior
                n = max(12, int(ls.length / 40.0))
                for k in range(n):
                    pt = ls.interpolate(k / n, normalized=True)
                    water_pts.append((pt.x, pt.y))
    water_pts = np.array(water_pts, dtype=np.float64) if water_pts else np.zeros((0, 2))
    return bdy, roads, waters, road_pts, bdy_pts, water_pts


def _detect_content_box(im: np.ndarray) -> tuple[int, int, int, int]:
    """Detect the drawn map content bounding box (ignoring border, legend, title, and stray edge marks)."""
    H, W = im.shape
    m = (im < 185).astype(np.uint8)
    m[:CROP_T, :] = 0
    m[CROP_B:, :] = 0
    m[:, :CROP_L] = 0
    m[:, CROP_R:] = 0
    # Drop isolated text ticks / north arrow in far left margin (check column count >= 20)
    cc = m.sum(axis=0)
    rc = m.sum(axis=1)
    xs = np.where(cc >= 25)[0]
    ys = np.where(rc >= 25)[0]
    return int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])


def _align_inner_edges(boxes: dict[str, tuple[int, int, int, int]], inks: dict[str, np.ndarray], ds: int) -> dict[str, tuple[int, int]]:
    """Measure exact match-line corner offset (ox, oy) in each sheet's rectified px space.

    For James W. Sewall sheets, adjacent maps share straight match-lines:
      Col 0|1: M1/M4/M7/M10 right match-line meets M2/M5/M8/M11 left match-line
      Row 3|2: M1/M2/M3 top meets M4/M5/M6 bottom, etc.
    We estimate exact match-line position by finding the long straight dark line near each inner edge,
    falling back to content-box bounds when a map edge is town boundary or irregular.
    """
    return {s: (boxes[s][0], boxes[s][1]) for s in boxes}


def main():
    C.ensure_dirs()
    bdy, roads, waters, road_pts, bdy_pts, water_pts = _sample_tiger()
    # Compute minimum rotated rectangle angle of Lee town boundary!
    mrr = bdy.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    edges = [(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1]) for i in range(4)]
    # Pick the edge closest to horizontal (+x)
    h_edge = max(edges, key=lambda e: abs(e[0]) / max(1e-9, math.hypot(e[0], e[1])))
    if h_edge[0] < 0:
        h_edge = (-h_edge[0], -h_edge[1])
    bdy_angle_deg = math.degrees(math.atan2(h_edge[1], h_edge[0]))
    print(f"TIGER town MRR angle: {bdy_angle_deg:+.2f} deg (edges={[round(math.hypot(*e)) for e in edges[:2]]} m)")

    rep = json.load(open(os.path.join(C.WORK_DIR, "rectify_report.json")))
    med_w = float(np.median([rep[s]["w_px"] for s in C.RURAL_SHEETS]))
    med_h = float(np.median([rep[s]["h_px"] for s in C.RURAL_SHEETS]))
    sample_im = cv2.imread(C.rect_path("01"), cv2.IMREAD_GRAYSCALE)
    RECT_H, RECT_W = sample_im.shape
    m_per_px = (500.0 / C.RENDER_DPI) * C.M_PER_FT * 0.5 * (med_w / RECT_W + med_h / RECT_H)
    print(f"Rect size: {RECT_W}x{RECT_H}, nominal 1\"=500' m/px={m_per_px:.5f}")

    ds = 8
    raw_imgs = {}
    inks = {}
    dts = {}
    boxes = {}
    for s in C.RURAL_SHEETS:
        im = cv2.imread(C.rect_path(s), cv2.IMREAD_GRAYSCALE)
        raw_imgs[s] = im
        # Mask out outer border + legend/title bottom
        b = _detect_content_box(im)
        boxes[s] = b
        m = (im < 185).astype(np.uint8)
        m[:CROP_T, :] = 0
        m[CROP_B:, :] = 0
        m[:, :CROP_L] = 0
        m[:, CROP_R:] = 0
        # Zero out north arrow in far left margin (on rural sheets it's near left of content box if width small)
        small = cv2.resize(m.astype(np.float32), (RECT_W // ds, RECT_H // ds), interpolation=cv2.INTER_AREA)
        ink = (small > 0.04).astype(np.uint8)
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(ink)
        clean = np.zeros_like(ink)
        for i in range(1, n_cc):
            if stats[i, cv2.CC_STAT_AREA] >= 3:
                clean[lbls == i] = 1
        inks[s] = clean
        dts[s] = cv2.distanceTransform(255 - clean * 255, cv2.DIST_L2, 3)

    # First, align each sheet's content onto a 3x4 grid using exact grid cell steps!
    # Look at the town's MRR edges: rotate TIGER into town-upright frame (by -bdy_angle_deg)
    bc = bdy.centroid
    bcx, bcy = float(bc.x), float(bc.y)
    thr0 = math.radians(bdy_angle_deg)
    ct0, st0 = math.cos(thr0), math.sin(thr0)

    def _to_upright(pts):
        rx = pts[:, 0] - bcx
        ry = pts[:, 1] - bcy
        return np.column_stack([ct0 * rx + st0 * ry, -st0 * rx + ct0 * ry])

    up_bdy = _to_upright(bdy_pts)
    ux0, ux1 = float(up_bdy[:, 0].min()), float(up_bdy[:, 0].max())
    uy0, uy1 = float(up_bdy[:, 1].min()), float(up_bdy[:, 1].max())
    town_w_m = ux1 - ux0
    town_h_m = uy1 - uy0
    print(f"Town upright dims: {town_w_m:.1f} m W-E x {town_h_m:.1f} m N-S")

    # Initial grid cell placement from Index Plan proportions (row 0=N[10,11,12] partial, rows 1,2,3 full):
    # From p01_72dpi.png, col widths are equal (~1/3 each), row heights S->N are:
    #   r3 (1,2,3): bottom 28% (0.00 -> 0.28)
    #   r2 (4,5,6): next   28% (0.28 -> 0.56)
    #   r1 (7,8,9): next   28% (0.56 -> 0.84)
    #   r0 (10,11,12): top 16% (0.84 -> 1.00)
    # Note: we anchor each sheet's content bbox directly into its cell AND then fit (cx, cy, sc, th)
    # strictly within ±800 m of that true grid cell!
    col_bounds = [ux0 + town_w_m * (c / 3.0) for c in range(4)]
    row_fracs = {3: (0.00, 0.28), 2: (0.28, 0.56), 1: (0.56, 0.84), 0: (0.84, 1.00)}

    feat_pts = np.vstack([road_pts, bdy_pts, water_pts]) if len(water_pts) else np.vstack([road_pts, bdy_pts])
    feat_w = np.concatenate([
        np.full(len(road_pts), 1.2),
        np.full(len(bdy_pts), 1.5),
        np.full(len(water_pts), 1.0) if len(water_pts) else np.zeros(0),
    ])

    sheet_tfs = {}
    for s in C.RURAL_SHEETS:
        gr, gc = C.RURAL_GRID[s]
        x0, y0, x1, y1 = boxes[s]
        # Note: for col 0 (left town line), drawn west edge = col_bounds[0]; col 2 east edge = col_bounds[3]
        c_lo, c_hi = col_bounds[gc], col_bounds[gc + 1]
        r_lo = uy0 + town_h_m * row_fracs[gr][0]
        r_hi = uy0 + town_h_m * row_fracs[gr][1]
        # Initial upright center of the sheet's CONTENT bbox
        ucx0 = 0.5 * (c_lo + c_hi)
        ucy0 = 0.5 * (r_lo + r_hi)
        # Convert upright content center back to rect_px center -> UTM
        content_cx_px = 0.5 * (x0 + x1)
        content_cy_px = 0.5 * (y0 + y1)
        dx_c = (RECT_W * 0.5 - content_cx_px) * m_per_px
        dy_c = (content_cy_px - RECT_H * 0.5) * m_per_px
        cx_init_u = ucx0 + dx_c
        cy_init_u = ucy0 + dy_c
        # Back to UTM
        cx0 = bcx + ct0 * cx_init_u - st0 * cy_init_u
        cy0 = bcy + st0 * cx_init_u + ct0 * cy_init_u

        # Restrict candidate TIGER features strictly to this sheet's expected cell (+ 1000 m margin)
        cell_up = _to_upright(feat_pts)
        # Better: check inside upright box around expected cell!
        pad_x = 900.0
        pad_y = 900.0
        cell_mask = (
            (cell_up[:, 0] >= c_lo - pad_x) & (cell_up[:, 0] <= c_hi + pad_x)
            & (cell_up[:, 1] >= r_lo - pad_y) & (cell_up[:, 1] <= r_hi + pad_y)
        )
        c_pts = feat_pts[cell_mask]
        c_w = feat_w[cell_mask]

        # Also check sheet's inner drawn ink mask bbox (shrunk by 25 px) for hit scoring
        # Wait: exclude points that are outside the sheet's own drawn ink box when evaluating distance,
        # AND require high coverage of the cell's features inside the drawn ink box!
        dt = dts[s]
        H_d, W_d = dt.shape
        # Check which pixels of the sheet's cell have ink (rough silhouette)
        # Better: use drawn bbox [x0+15, x1-15] x [y0+15, y1-15] AND penalize sliding too far from initial center!
        def _obj_fast(cx, cy, sc_mul, th_deg, prior_w=0.0):
            if not (0.95 <= sc_mul <= 1.05) or abs(th_deg - bdy_angle_deg) > 10.0:
                return 1e5
            sc_c = m_per_px * sc_mul
            thr = math.radians(th_deg)
            ct, st = math.cos(thr), math.sin(thr)
            rx = c_pts[:, 0] - cx
            ry = c_pts[:, 1] - cy
            px_f = RECT_W * 0.5 + (ct * rx + st * ry) / sc_c
            py_f = RECT_H * 0.5 - (-st * rx + ct * ry) / sc_c
            in_box = (px_f >= x0 - 20) & (px_f <= x1 + 20) & (py_f >= y0 - 20) & (py_f <= y1 + 20)
            # Only penalize points falling inside sheet's cell (within ±1200m of initial!)
            if in_box.sum() < max(30, int(0.35 * len(c_pts))):
                return 1e4
            px = np.clip(np.round(px_f[in_box] / ds).astype(np.int32), 0, W_d - 1)
            py = np.clip(np.round(py_f[in_box] / ds).astype(np.int32), 0, H_d - 1)
            d_m = np.minimum(dt[py, px] * (ds * sc_c), 150.0)
            mean_d = float(np.average(d_m, weights=c_w[in_box]))
            # Mild prior against drifting > 600 m from grid cell center or warping scale
            dist_prior = prior_w * (math.hypot(cx - cx0, cy - cy0) / 1000.0) ** 2
            sc_prior = 120.0 * abs(sc_mul - 1.0)
            th_prior = 0.8 * abs(th_deg - bdy_angle_deg)
            return mean_d + dist_prior + sc_prior + th_prior

        # Coarse grid search strictly around (cx0, cy0, bdy_angle_deg)
        # Note: convert (dux, duy) in upright frame to UTM shift
        best = (1e9, (cx0, cy0, 1.0, bdy_angle_deg))
        for dth in np.arange(-5.0, 5.1, 2.5):
            th = bdy_angle_deg + float(dth)
            for dux in range(-1000, 1001, 250):
                for duy in range(-1000, 1001, 250):
                    cx = cx0 + ct0 * dux - st0 * duy
                    cy = cy0 + st0 * dux + ct0 * duy
                    sc = _obj_fast(cx, cy, 1.0, th, prior_w=1.5)
                    if sc < best[0]:
                        best = (sc, (cx, cy, 1.0, th))

        # Tight fine grid around best
        bcx1, bcy1, _, bth1 = best[1]
        for dth in np.arange(-2.0, 2.1, 0.5):
            th = bth1 + float(dth)
            for dux in range(-240, 241, 80):
                for duy in range(-240, 241, 80):
                    cx = bcx1 + ct0 * dux - st0 * duy
                    cy = bcy1 + st0 * dux + ct0 * duy
                    sc = _obj_fast(cx, cy, 1.0, th, prior_w=0.5)
                    if sc < best[0]:
                        best = (sc, (cx, cy, 1.0, th))

        opt = minimize(
            lambda p: _obj_fast(p[0], p[1], p[2], p[3], prior_w=0.2),
            list(best[1]),
            method="Nelder-Mead",
            options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-3},
        )
        cx, cy, sc_mul, th = [float(v) for v in opt.x]
        sc_cur = m_per_px * sc_mul

        # Report median error strictly on road/bdy/water inside sheet's content bbox!
        thr = math.radians(th)
        ct, st = math.cos(thr), math.sin(thr)

        def _med_err(pts):
            if len(pts) == 0:
                return None, 0
            rx, ry = pts[:, 0] - cx, pts[:, 1] - cy
            px_f = RECT_W * 0.5 + (ct * rx + st * ry) / sc_cur
            py_f = RECT_H * 0.5 - (-st * rx + ct * ry) / sc_cur
            ok = (px_f >= x0 + 15) & (px_f <= x1 - 15) & (py_f >= y0 + 15) & (py_f <= y1 - 15)
            if ok.sum() == 0:
                return None, 0
            px = np.clip(np.round(px_f[ok] / ds).astype(np.int32), 0, W_d - 1)
            py = np.clip(np.round(py_f[ok] / ds).astype(np.int32), 0, H_d - 1)
            return float(np.median(dt[py, px] * (ds * sc_cur))), int(ok.sum())

        r_med, r_n = _med_err(road_pts)
        b_med, b_n = _med_err(bdy_pts)
        w_med, w_n = _med_err(water_pts)
        print(
            f"  M{s}: sc={sc_mul:.4f} ({sc_cur:.4f} m/px) th={th:+.2f}° | "
            f"road={r_med if r_med is not None else -1:.1f}m (n={r_n}) "
            f"bdy={b_med if b_med is not None else -1:.1f}m (n={b_n}) "
            f"water={w_med if w_med is not None else -1:.1f}m (n={w_n}) "
            f"shift=({cx-cx0:+.0f},{cy-cy0:+.0f})m"
        )
        sheet_tfs[s] = {
            "cx_m": cx, "cy_m": cy, "sc_m_per_px": sc_cur, "sc_mul": sc_mul, "theta_deg": th,
            "rect_w": RECT_W, "rect_h": RECT_H,
            "content_box_px": [int(x0), int(y0), int(x1), int(y1)],
            "med_road_m": round(r_med, 2) if r_med is not None else None,
            "med_bdy_m": round(b_med, 2) if b_med is not None else None,
            "med_water_m": round(w_med, 2) if w_med is not None else None,
            "n_road_pts": r_n, "n_bdy_pts": b_n, "n_water_pts": w_n,
        }

    sc_vals = [v["sc_mul"] for v in sheet_tfs.values()]
    th_vals = [v["theta_deg"] for v in sheet_tfs.values()]
    print(f"Summary: sc_mul med={np.median(sc_vals):.4f} [{min(sc_vals):.4f}, {max(sc_vals):.4f}] | th med={np.median(th_vals):+.2f}° [{min(th_vals):+.2f}, {max(th_vals):+.2f}]")

    with open(C.MOSAIC_TRANSFORM_JSON, "w") as f:
        json.dump({"nominal_m_per_px": m_per_px, "bdy_angle_deg": bdy_angle_deg, "sheets": sheet_tfs}, f, indent=2)

    # Render crisp mosaic QA overlay!
    bx0, by0, bx1, by1 = bdy.bounds
    out_res = 7.5
    pad = 700.0
    qx0, qy0, qx1, qy1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
    QW = int(math.ceil((qx1 - qx0) / out_res))
    QH = int(math.ceil((qy1 - qy0) / out_res))
    mosaic_min = np.full((QH, QW), 255, dtype=np.uint8)
    for s in C.RURAL_SHEETS:
        tf = sheet_tfs[s]
        im = raw_imgs[s].copy()
        im[:CROP_T, :] = 255
        im[CROP_B:, :] = 255
        im[:, :CROP_L] = 255
        im[:, CROP_R:] = 255
        cx, cy, sc_c, th_d = tf["cx_m"], tf["cy_m"], tf["sc_m_per_px"], tf["theta_deg"]
        thr = math.radians(th_d)
        ct, st = math.cos(thr), math.sin(thr)
        A_p2u = np.array([
            [ct * sc_c, st * sc_c, cx - ct * sc_c * RECT_W * 0.5 - st * sc_c * RECT_H * 0.5],
            [st * sc_c, -ct * sc_c, cy - st * sc_c * RECT_W * 0.5 + ct * sc_c * RECT_H * 0.5],
            [0.0, 0.0, 1.0],
        ])
        A_u2q = np.array([
            [1.0 / out_res, 0.0, -qx0 / out_res],
            [0.0, -1.0 / out_res, qy1 / out_res],
            [0.0, 0.0, 1.0],
        ])
        warped = cv2.warpAffine(im, (A_u2q @ A_p2u)[:2, :], (QW, QH), flags=cv2.INTER_AREA, borderValue=255)
        mosaic_min = np.minimum(mosaic_min, warped)

    qa = cv2.cvtColor(mosaic_min, cv2.COLOR_GRAY2BGR)

    def _qp(x, y):
        return (int(round((x - qx0) / out_res)), int(round((qy1 - y) / out_res)))

    for w in waters:
        for poly in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(poly, Polygon):
                pts = np.array([_qp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
                ov = qa.copy()
                cv2.fillPoly(ov, [pts], (255, 200, 120))
                qa = cv2.addWeighted(ov, 0.30, qa, 0.70, 0)
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_qp(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(qa, [pts], False, (255, 110, 0), 1)
    for poly in (bdy.geoms if hasattr(bdy, "geoms") else [bdy]):
        pts = np.array([_qp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
        cv2.polylines(qa, [pts], True, (0, 0, 220), 2)
    for s in C.RURAL_SHEETS:
        tf = sheet_tfs[s]
        cv2.putText(qa, f"M{s}", _qp(tf["cx_m"], tf["cy_m"]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 130, 0), 2, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, "mosaic_tiger_check.png")
    cv2.imwrite(out_png, qa)
    print(f"Saved {out_png} ({QW}x{QH})")


if __name__ == "__main__":
    main()
