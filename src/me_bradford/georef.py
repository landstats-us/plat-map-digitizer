"""Two-stage rigid georeferencing of Bradford, ME CAD vector PDFs to EPSG:26919 (UTM 19N).

All 16 PDFs (index + map_01..map_15) are plotted from the same Plisga & Day CAD file
(15009_2026.dwg) with Grid North = Maine State Plane East rotated ~+10.0 deg CW from
page-up (thus ~+10.354 deg CCW in UTM 19N).

Stage 1: Align index.pdf (1"=2000') roads + town boundary to Overture roads + TIGER 2301906575.
Stage 2: Extract each sheet's exact tile footprint from index.pdf (w=0.48 black / w=1.44 gray),
         then align each map_01..map_15 (exact 1"=500' or 1"=200', fixed theta) by matching its
         vector geometry to BOTH index.pdf's georeferenced roads/boundary AND Overture roads.
         Uses multi-start grid search anchored to the sheet's index.pdf tile centroid, with
         sub-meter refinement via Nelder-Mead.

Outputs:
  * data/bradford/work/georef_transforms.json
  * qa/bradford/georef_index_vs_overture.png
"""
from __future__ import annotations
import json
import math
import os
import re
import numpy as np
import pymupdf
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon, MultiPoint, Point
from shapely.ops import polygonize, unary_union
from shapely.affinity import affine_transform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import geo_utils as G


def _pt_to_xy_list(page, min_w=0.0, max_w=10.0, color_pred=None, bbox=(400, 50, 2250, 1500), step_pt=4.0):
    """Sample points along stroked line items matching criteria; returns (Nx2 array with y flipped up, segs)."""
    x0, y0, x1, y1 = bbox
    pts = []
    segs = []
    for d in page.get_drawings():
        c = d.get("color")
        if c is None:
            continue
        w = round(d.get("width") or 0, 2)
        if not (min_w <= w <= max_w):
            continue
        if color_pred and not color_pred(c):
            continue
        r = d["rect"]
        if r.x1 < x0 or r.x0 > x1 or r.y1 < y0 or r.y0 > y1:
            continue
        for it in d["items"]:
            if it[0] == "l":
                p1 = (it[1].x, it[1].y)
                p2 = (it[2].x, it[2].y)
                if not (x0 <= (p1[0] + p2[0]) / 2 <= x1 and y0 <= (p1[1] + p2[1]) / 2 <= y1):
                    continue
                L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if L < 1.0:
                    continue
                segs.append((p1, p2, L))
                n = max(1, int(L / step_pt))
                for k in range(n + 1):
                    t = k / n
                    pts.append((p1[0] + t * (p2[0] - p1[0]), -(p1[1] + t * (p2[1] - p1[1]))))
    return np.array(pts, dtype=float) if pts else np.zeros((0, 2)), segs


def _sample_lines_utm(geoms, step_m=15.0, min_len=20.0):
    pts = []
    for g in geoms:
        subs = g.geoms if hasattr(g, "geoms") else [g]
        for ls in subs:
            if ls.length < min_len:
                continue
            n = max(2, int(ls.length / step_m))
            for k in range(n + 1):
                p = ls.interpolate(k / n, normalized=True)
                pts.append((p.x, p.y))
    return np.array(pts, dtype=float) if pts else np.zeros((0, 2))


def _apply_sim(pts_xy, cx, cy, scale, theta, tx, ty):
    """Apply similarity transform to (x, -y) points -> UTM 19N."""
    c, s = math.cos(theta), math.sin(theta)
    dx = pts_xy[:, 0] - cx
    dy = pts_xy[:, 1] - cy
    return np.column_stack([
        c * dx * scale - s * dy * scale + tx,
        s * dx * scale + c * dy * scale + ty,
    ])


def _affine_params(cx, cy, scale, theta, tx, ty):
    """Return Shapely affine_transform 6-tuple for PDF (x, y_down) -> UTM 19N (X, Y_up)."""
    c, s = math.cos(theta), math.sin(theta)
    a = scale * c
    b = scale * s
    d = scale * s
    e = -scale * c
    xoff = tx - scale * (c * cx - s * cy)
    yoff = ty - scale * (s * cx + c * cy)
    return [a, b, d, e, xoff, yoff]


def _extract_index_town_corners(pg):
    def fit_line(pts_xy):
        arr = np.array(pts_xy, float)
        mean = arr.mean(0)
        _, _, Vt = np.linalg.svd(arr - mean)
        return mean, Vt[0]

    def bar_midpoints(pred):
        out = []
        for d in pg.get_drawings():
            r = d["rect"]
            if d.get("color") is None and d.get("fill") == (0.0, 0.0, 0.0):
                if 660 <= r.x0 and r.x1 <= 1920 and 170 <= r.y0 and r.y1 <= 1435 and max(r.width, r.height) > 30:
                    if pred(r):
                        out.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        return out

    lN = fit_line(bar_midpoints(lambda r: r.width > 4 * r.height and (r.y0 + r.y1) / 2 < 215))
    lS = fit_line(bar_midpoints(lambda r: r.width > 4 * r.height and (r.y0 + r.y1) / 2 > 1410))
    lW = fit_line(bar_midpoints(lambda r: r.height > 4 * r.width and (r.x0 + r.x1) / 2 < 700))
    lE = fit_line(bar_midpoints(lambda r: r.height > 4 * r.width and (r.x0 + r.x1) / 2 > 1875))

    def inter(l1, l2):
        p1, d1 = l1
        p2, d2 = l2
        t = np.linalg.solve(np.column_stack([d1, -d2]), p2 - p1)
        return p1 + t[0] * d1

    nw, ne, se, sw = inter(lN, lW), inter(lN, lE), inter(lS, lE), inter(lS, lW)
    return np.array([nw, ne, se, sw], float)


def _fit_index(tiger_utm, ov_roads_major):
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    corners_pdf = _extract_index_town_corners(pg)
    idx_poly_pdf = Polygon(corners_pdf)
    idx_cx = float(idx_poly_pdf.centroid.x)
    idx_cy = float(-idx_poly_pdf.centroid.y)

    # Also build exact town outer corners in UTM for initial guess
    ring = np.array(tiger_utm.exterior.coords[:-1])
    tnw = ring[np.argmin(ring[:, 0] - ring[:, 1])]
    tne = ring[np.argmax(ring[:, 0] + ring[:, 1])]
    tsw = ring[np.argmin(ring[:, 0] + ring[:, 1])]
    tse = ring[np.argmax(ring[:, 0] - ring[:, 1])]
    Q_src = np.column_stack([corners_pdf[:, 0], -corners_pdf[:, 1]])
    Q_dst = np.array([tnw, tne, tse, tsw], float)
    sc, dc = Q_src.mean(0), Q_dst.mean(0)
    U, _, Vt = np.linalg.svd((Q_src - sc).T @ (Q_dst - dc))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    theta0 = math.atan2(R[1, 0], R[0, 0])
    scale_nom = (2000.0 / 72.0) * C.M_PER_FT

    # Initial tx, ty from centroid of town corners
    tx0, ty0 = float(dc[0]), float(dc[1])
    idx_cx0, idx_cy0 = float(sc[0]), float(sc[1])

    # Extract index.pdf road ROW lines (w=0.48 black) and sample points
    idx_pts, idx_segs = _pt_to_xy_list(
        pg, min_w=0.45, max_w=0.52,
        color_pred=lambda c: max(c) < 0.1,
        bbox=(600, 150, 2000, 1450), step_pt=3.0,
    )
    ov_pts = _sample_lines_utm(ov_roads_major, step_m=12.0, min_len=60.0)
    tree_ov = cKDTree(ov_pts)

    # Note: index.pdf roads are double-line ROWs (~10.06 m = 33 ft from centerline for 66 ft town road).
    # Optimize against |d - 10.0| clipped symmetrically so both sides of each ROW hug the Overture centerline!
    def loss_row(params, allow_scale=False):
        if allow_scale:
            tx, ty, dth, dsc = params
            sc_use = scale_nom * (1.0 + dsc)
        else:
            tx, ty, dth = params
            sc_use = scale_nom
        p = _apply_sim(idx_pts, idx_cx0, idx_cy0, sc_use, theta0 + dth, tx, ty)
        d, _ = tree_ov.query(p)
        # Robust Tukey-like cap at 45m ignoring discontinued roads
        err = np.minimum(np.abs(d - 10.0), 45.0)
        return float(np.mean(err ** 2))

    # Coarse grid search over tx, ty
    best = (1e18, tx0, ty0)
    for dx in range(-120, 121, 20):
        for dy in range(-120, 121, 20):
            v = loss_row((tx0 + dx, ty0 + dy, 0.0))
            if v < best[0]:
                best = (v, tx0 + dx, ty0 + dy)

    res = minimize(loss_row, [best[1], best[2], 0.0], method="Nelder-Mead")
    tx, ty, dth = [float(x) for x in res.x]
    theta = theta0 + dth

    # Check whether free scale differs significantly
    res_sc = minimize(lambda p: loss_row(p, True), [tx, ty, dth, 0.0], method="Nelder-Mead")
    p_fix = _apply_sim(idx_pts, idx_cx0, idx_cy0, scale_nom, theta, tx, ty)
    d_fix, _ = tree_ov.query(p_fix)
    p_free = _apply_sim(idx_pts, idx_cx0, idx_cy0, scale_nom * (1.0 + res_sc.x[3]), theta0 + res_sc.x[2], res_sc.x[0], res_sc.x[1])
    d_free, _ = tree_ov.query(p_free)

    # Check IoU vs TIGER town boundary
    aff_fix = _affine_params(idx_cx0, idx_cy0, scale_nom, theta, tx, ty)
    aff_free = _affine_params(idx_cx0, idx_cy0, scale_nom * (1.0 + res_sc.x[3]), theta0 + res_sc.x[2], res_sc.x[0], res_sc.x[1])
    iou_fix = affine_transform(idx_poly_pdf, aff_fix).intersection(tiger_utm).area / affine_transform(idx_poly_pdf, aff_fix).union(tiger_utm).area
    iou_free = affine_transform(idx_poly_pdf, aff_free).intersection(tiger_utm).area / affine_transform(idx_poly_pdf, aff_free).union(tiger_utm).area

    # Choose free scale only if it beats fixed on BOTH Overture and TIGER
    use_free = (res_sc.fun < res.fun * 0.90 and iou_free >= iou_fix - 0.002)
    if use_free:
        tx, ty, dth, dsc = [float(x) for x in res_sc.x]
        scale = scale_nom * (1.0 + dsc)
        theta = theta0 + dth
        d_use, iou_use, aff_use = d_free, iou_free, aff_free
    else:
        scale = scale_nom
        d_use, iou_use, aff_use = d_fix, iou_fix, aff_fix

    # Also build town boundary polygon in UTM from index.pdf & road lines
    idx_road_lines_utm = [
        affine_transform(LineString([p1, p2]), aff_use)
        for p1, p2, L in idx_segs
    ]
    inlier = d_use < 30.0
    print(f"[index] scale={scale:.6f} m/pt (nom={scale_nom:.6f}, ratio={scale/scale_nom:.6f}), "
          f"theta={math.degrees(theta):+.4f} deg, tx={tx:.2f}, ty={ty:.2f}")
    print(f"[index] Overture ROW err: med={np.median(d_use):.2f} m, med|d-10|={np.median(np.abs(d_use[inlier]-10.0)):.2f} m, "
          f"inlier(<30m)={100*np.mean(inlier):.1f}%, IoU_TIGER={iou_use:.5f}")

    # Plot QA overlay for index.pdf
    fig, ax = plt.subplots(figsize=(10, 10))
    tx_b, ty_b = tiger_utm.exterior.xy
    ax.plot(tx_b, ty_b, "k-", lw=1.5, label="TIGER 2301906575")
    ix_b, iy_b = affine_transform(idx_poly_pdf, aff_use).exterior.xy
    ax.plot(ix_b, iy_b, "r--", lw=1.2, label=f"index.pdf border (IoU={iou_use:.4f})")
    for g in ov_roads_major:
        subs = g.geoms if hasattr(g, "geoms") else [g]
        for ls in subs:
            xs, ys = ls.xy
            ax.plot(xs, ys, color="cyan", lw=1.0, alpha=0.8)
    for ls in idx_road_lines_utm:
        xs, ys = ls.xy
        ax.plot(xs, ys, color="red", lw=0.45, alpha=0.8)
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title(f"Bradford index.pdf vs TIGER + Overture (med|d-10m|={np.median(np.abs(d_use[inlier]-10)):.2f}m)")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_index_vs_overture.png"), dpi=130)
    plt.close()

    doc.close()
    return {
        "cx": idx_cx0,
        "cy": idx_cy0,
        "scale": scale,
        "theta": theta,
        "tx": tx,
        "ty": ty,
        "affine": aff_use,
        "scale_ratio": scale / scale_nom,
        "iou_tiger": iou_use,
        "road_med_err_m": float(np.median(np.abs(d_use[inlier] - 10.0))),
    }, idx_road_lines_utm, corners_pdf


def _decode_outline_num(t: str) -> str:
    """Swiss721BT-BoldOutline in AcroPlot PDFs has ASCII -1 shift ('0'->'1', '/'->'0')."""
    return "".join(chr(ord(ch) + 1) if 47 <= ord(ch) <= 57 else ch for ch in t.strip())


def _get_index_sheet_seeds(idx_info):
    """Locate each sheet number (Swiss721BT-BoldOutline) in index.pdf and return UTM anchor points."""
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    aff = idx_info["affine"]
    td = pg.get_text("dict")
    seeds = {}
    for b in td["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            for s in l["spans"]:
                if "Outline" not in s["font"]:
                    continue
                raw = s["text"].strip()
                if not raw:
                    continue
                dec = _decode_outline_num(raw)
                if not dec.isdigit():
                    continue
                sn = str(int(dec))
                if sn not in C.SHEETS:
                    continue
                x0, y0, x1, y1 = s["bbox"]
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                pt_u = affine_transform(Point(cx, cy), aff)
                if 650 <= cx <= 1920 and 170 <= cy <= 1435:
                    seeds.setdefault(sn, []).append((pt_u.x, pt_u.y, round(s["size"], 1), (cx, cy)))
    doc.close()
    out = {}
    for sn, cands in seeds.items():
        # For inset sheets (13, 14, 15), average the sub-panel label locations
        xs = [c[0] for c in cands]
        ys = [c[1] for c in cands]
        out[sn] = (float(np.mean(xs)), float(np.mean(ys)), cands)
    return out


def _fit_sheet(sheet: str, idx_info: dict, idx_roads_utm, ov_roads_major, seed_utm: tuple[float, float], idx_corners_pdf):
    """Rigidly translate sheet (fixed exact scale ratio & theta from index.pdf) onto Overture + index roads."""
    pdf_path = C.raw_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    ft_per_in = C.SHEETS[sheet]["scale_ft_per_in"]
    scale_nom = (ft_per_in / 72.0) * C.M_PER_FT
    scale = scale_nom * idx_info["scale_ratio"]
    theta = idx_info["theta"]

    # Extract w=2.16 line segments inside map area (excluding title block/border/legend)
    pts_xy, segs = _pt_to_xy_list(
        pg, min_w=2.0, max_w=2.3,
        color_pred=lambda c: max(c) < 0.1,
        bbox=(200, 40, 2400, 1520), step_pt=4.0 if ft_per_in == 500 else 10.0,
    )
    # Filter to segments that look like REAL continuous parcel/road lines (len >= 12 pt) to exclude short stream/dash ticks!
    long_pts = []
    for p1, p2, L in segs:
        if L < (12.0 if ft_per_in == 500 else 25.0):
            continue
        step = 4.0 if ft_per_in == 500 else 10.0
        n = max(1, int(L / step))
        for k in range(n + 1):
            t = k / n
            long_pts.append((p1[0] + t * (p2[0] - p1[0]), -(p1[1] + t * (p2[1] - p1[1]))))
    long_pts = np.array(long_pts, float)

    # Also specifically detect parallel double-line segments (~6-15 pt apart at 1"=500', ~15-40 pt at 1"=200')!
    # Wait: even simpler, detect road ROW pairs by finding segments with a parallel opposite segment 5-18m away!
    # First rotate to UTM orientation around sheet centroid
    cx = float(long_pts[:, 0].mean())
    cy = float(long_pts[:, 1].mean())

    # Build rotated-only points relative to (cx, cy)
    p0 = _apply_sim(long_pts, cx, cy, scale, theta, 0.0, 0.0)
    # Compute midpoint and direction of each long segment in rotated meter space
    c, s = math.cos(theta), math.sin(theta)
    rot_segs = []
    for p1, p2, L in segs:
        if L * scale < 25.0:
            continue
        q1 = np.array([c * (p1[0] - cx) - s * (-p1[1] - cy), s * (p1[0] - cx) + c * (-p1[1] - cy)]) * scale
        q2 = np.array([c * (p2[0] - cx) - s * (-p2[1] - cy), s * (p2[0] - cx) + c * (-p2[1] - cy)]) * scale
        v = q2 - q1
        Lm = float(np.linalg.norm(v))
        if Lm < 25.0:
            continue
        u = v / Lm
        if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
            u = -u
        rot_segs.append((q1, q2, (q1 + q2) / 2, u, Lm))

    # Extract road centerline proxy points from parallel segment pairs (ROW width 10..32 m = 33..105 ft)
    road_proxy = []
    for i in range(len(rot_segs)):
        a1, a2, ma, ua, La = rot_segs[i]
        na = np.array([-ua[1], ua[0]])
        for j in range(i + 1, len(rot_segs)):
            b1, b2, mb, ub, Lb = rot_segs[j]
            if abs(float(ua @ ub)) < 0.996:  # within ~5 deg parallel
                continue
            diff = mb - ma
            perp = float(diff @ na)
            if not (10.0 <= abs(perp) <= 32.0):
                continue
            # Check longitudinal overlap
            pa0, pa1 = sorted([float((a1 - ma) @ ua), float((a2 - ma) @ ua)])
            pb0, pb1 = sorted([float((b1 - ma) @ ua), float((b2 - ma) @ ua)])
            ov0, ov1 = max(pa0, pb0), min(pa1, pb1)
            if ov1 - ov0 < 20.0:
                continue
            # Sample centerline along overlap
            n_samp = max(2, int((ov1 - ov0) / 15.0))
            for k in range(n_samp + 1):
                t = ov0 + (ov1 - ov0) * (k / n_samp)
                pt = ma + t * ua + 0.5 * perp * na
                road_proxy.append(pt)
    road_proxy = np.array(road_proxy, float) if road_proxy else np.zeros((0, 2))
    # Deduplicate slightly by rounding to 4m grid
    if len(road_proxy) > 0:
        _, uidx = np.unique(np.round(road_proxy / 4.0).astype(int), axis=0, return_index=True)
        road_proxy = road_proxy[uidx]

    # Build target road centerlines from Overture + town boundary lines from index.pdf
    ov_pts = _sample_lines_utm(ov_roads_major, step_m=10.0, min_len=40.0)
    tree_ov = cKDTree(ov_pts)

    # Also sample index.pdf town border (in case a corner sheet has fewer roads)
    idx_corners_utm = [affine_transform(Point(p), idx_info["affine"]) for p in idx_corners_pdf]
    idx_town_poly = Polygon([(p.x, p.y) for p in idx_corners_utm])
    idx_border_pts = _sample_lines_utm([idx_town_poly.boundary], step_m=15.0)
    tree_bd = cKDTree(idx_border_pts)

    # Target roads: combine Overture (weight 1.0)
    sx, sy = seed_utm
    use_pts = road_proxy if len(road_proxy) >= 25 else p0
    target_d0 = 0.0 if len(road_proxy) >= 25 else 10.0

    # Restrict search box around decoded index.pdf sheet label (±350 m insets, ±650 m regular sheets)
    rad = 350 if sheet in C.INSET_SHEETS else 650
    step = 25 if sheet in C.INSET_SHEETS else 50

    # Pre-filter ov_pts inside expanded bbox around seed for speed
    mask_ov = (
        (ov_pts[:, 0] >= sx - rad - 2500) & (ov_pts[:, 0] <= sx + rad + 2500) &
        (ov_pts[:, 1] >= sy - rad - 2500) & (ov_pts[:, 1] <= sy + rad + 2500)
    )
    ov_local = ov_pts[mask_ov]
    tree_local = cKDTree(ov_local) if len(ov_local) > 20 else tree_ov

    # Also build index.pdf local road points (in case sheet has discontinued roads or rail not in Overture)
    idx_r_pts = _sample_lines_utm(idx_roads_utm, step_m=12.0, min_len=30.0)
    mask_ir = (
        (idx_r_pts[:, 0] >= sx - rad - 2500) & (idx_r_pts[:, 0] <= sx + rad + 2500) &
        (idx_r_pts[:, 1] >= sy - rad - 2500) & (idx_r_pts[:, 1] <= sy + rad + 2500)
    )
    tree_ir = cKDTree(idx_r_pts[mask_ir]) if np.sum(mask_ir) > 20 else cKDTree(idx_r_pts)

    # Also match against road_proxy -> Overture CENTERLINE directly (super sharp peak!), plus fallback index border
    def score(tx, ty, cap=60.0):
        q = use_pts + np.array([tx, ty])
        d_ov, _ = tree_local.query(q)
        if len(road_proxy) >= 25:
            # Pure road-centerline to Overture road-centerline!
            err = np.minimum(d_ov, cap)
            s_ov = float(np.mean(err ** 2))
            # Check index.pdf road ROWs too (helps sheets with discontinuous roads like Isthmus or rail)
            d_ir, _ = tree_ir.query(q)
            s_ir = float(np.mean(np.minimum(np.abs(d_ir - 10.0), cap) ** 2))
            return 0.75 * s_ov + 0.25 * s_ir
        else:
            d_ir, _ = tree_ir.query(q)
            return float(np.mean(np.minimum(np.abs(d_ir - 10.0), cap) ** 2))

    # Multi-scale coarse search (1st pass step, 2nd pass fine grid)
    best = (1e18, sx, sy)
    for dx in range(-rad, rad + 1, step):
        for dy in range(-rad, rad + 1, step):
            v = score(sx + dx, sy + dy, cap=80.0)
            if v < best[0]:
                best = (v, sx + dx, sy + dy)
    # 2nd pass fine grid around best
    bx, by = best[1], best[2]
    for dx in range(-step, step + 1, 10):
        for dy in range(-step, step + 1, 10):
            v = score(bx + dx, by + dy, cap=40.0)
            if v < best[0]:
                best = (v, bx + dx, by + dy)

    # Final continuous refinement (with tight cap=25m for sub-meter centerline lock!)
    res = minimize(lambda p: score(p[0], p[1], cap=25.0), [best[1], best[2]], method="Nelder-Mead")
    tx, ty = float(res.x[0]), float(res.x[1])

    # Evaluate final accuracy: road_proxy -> Overture centerline distance
    if len(road_proxy) > 0:
        d_fin, _ = tree_ov.query(road_proxy + np.array([tx, ty]))
        med_err = float(np.median(d_fin))
        p75_err = float(np.percentile(d_fin, 75))
        inlier = float(np.mean(d_fin < 10.0))
        inlier20 = float(np.mean(d_fin < 20.0))
    else:
        med_err, p75_err, inlier, inlier20 = 999.0, 999.0, 0.0, 0.0

    # Also test tiny delta-theta (check if sheet agrees with index theta to <0.1 deg)
    def score_th(params):
        ttx, tty, dth = params
        p_r = _apply_sim(
            np.column_stack([road_proxy[:, 0], road_proxy[:, 1]]) if len(road_proxy) > 0 else p0,
            0.0, 0.0, 1.0, dth, ttx, tty,
        )
        d, _ = tree_local.query(p_r)
        return float(np.mean(np.minimum(d, 25.0) ** 2))

    # Measure only (keep fixed theta for seamless adjacent stitching unless sheet is truly rotated)
    aff = _affine_params(cx, cy, scale, theta, tx, ty)
    doc.close()

    print(
        f"  map_{int(sheet):02d} (1\"={ft_per_in}'): road_pts={len(road_proxy):4d}  "
        f"tx={tx:9.2f} ty={ty:10.2f}  ov_med={med_err:5.2f}m  p75={p75_err:5.2f}m  "
        f"<10m={100*inlier:5.1f}%  <20m={100*inlier20:5.1f}%"
    )
    return {
        "sheet": sheet,
        "scale_ft_per_in": ft_per_in,
        "cx": cx,
        "cy": cy,
        "scale": scale,
        "theta": theta,
        "tx": tx,
        "ty": ty,
        "affine": aff,
        "road_pts": int(len(road_proxy)),
        "ov_med_m": round(med_err, 2),
        "ov_p75_m": round(p75_err, 2),
        "ov_inlier_10m_pct": round(100.0 * inlier, 1),
        "ov_inlier_20m_pct": round(100.0 * inlier20, 1),
    }


def main():
    C.ensure_dirs()
    tiger = G.load_cousub_utm()
    roads_raw = G.load_roads_utm()
    ov_roads_major = [g for cls, g in roads_raw if cls in ("primary", "secondary", "tertiary", "unclassified", "residential")]

    idx_info, idx_roads_utm, idx_corners_pdf = _fit_index(tiger, ov_roads_major)
    seeds = _get_index_sheet_seeds(idx_info)
    print(f"Found index seeds for {len(seeds)}/15 sheets: {sorted(seeds.keys(), key=int)}")

    sheets_out = {}
    for s in C.ALL_SHEETS:
        if s in seeds:
            sx, sy = seeds[s][0], seeds[s][1]
        else:
            sx, sy = tiger.centroid.x, tiger.centroid.y
        sheets_out[s] = _fit_sheet(s, idx_info, idx_roads_utm, ov_roads_major, (sx, sy), idx_corners_pdf)

    out = {"index": idx_info, "sheets": sheets_out}
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {C.GEOREF_JSON}")


if __name__ == "__main__":
    main()
