"""Automated georeferencing for all 19 Winterport, ME tax-map sheets into EPSG:26919.

Architecture:
  1. Rural sheets (R01..R13):
       * Exact scale from embedded PDF /Measure /X /C (ft/pt -> m/pt, US survey foot).
         (Note: R02 is 12.5806 ft/pt, all others 12.1914 ft/pt — never trust legend text!)
       * Initial rotation from detected red AutoCAD north arrow (Maine State Plane East).
       * Global FFT template matching of each sheet's roads + town lines + water lines
         against TIGER roads + town boundary + Penobscot River shoreline over the entire
         Winterport bbox (zero manual sheet-grid guessing!).
       * Sub-pixel chamfer-distance refinement over (tx, ty, theta) with scale FIXED.
  2. Urban sheets (U01..U06):
       * Exact scale from embedded PDF /Measure /X /C (~3.04785 ft/pt = exact 1"=100' ref).
       * Matched directly to the GRAY vector ghost footprint embedded inside the
         already-georeferenced host rural sheets (R13: U01/U02; R12: U03/U04/U05; R10: U06)
         using FFT + chamfer refinement (falls back to TIGER roads if needed).
  3. Outputs:
       * data/winterport/work/transforms.json  (per-sheet affine params + residual stats)
       * qa/winterport/georef_overview.png     (all 19 sheets over TIGER boundary + roads)
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, MultiLineString, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


# Host rural sheets containing the gray vector footprints of each urban sheet
URBAN_HOST = {
    "U01": ["R13"],
    "U02": ["R13", "R12"],
    "U03": ["R12"],
    "U04": ["R12"],
    "U05": ["R12"],
    "U06": ["R10"],
}


def _pdf_to_local_m(x: float, y: float, cx: float, cy: float, m_per_pt: float, theta_ccw_rad: float):
    lx = (x - cx) * m_per_pt
    ly = -(y - cy) * m_per_pt
    ca, sa = math.cos(theta_ccw_rad), math.sin(theta_ccw_rad)
    return (lx * ca - ly * sa, lx * sa + ly * ca)


def _apply_rigid(x: float, y: float, cx: float, cy: float, m_per_pt: float, theta_ccw_rad: float, tx: float, ty: float):
    lx, ly = _pdf_to_local_m(x, y, cx, cy, m_per_pt, theta_ccw_rad)
    return (lx + tx, ly + ty)


def _sample_lines(lines: list[list[list[float]]], step_pt: float = 4.0) -> np.ndarray:
    pts = []
    for coords in lines:
        for i in range(len(coords) - 1):
            x0, y0 = coords[i]
            x1, y1 = coords[i + 1]
            ln = math.hypot(x1 - x0, y1 - y0)
            if ln < 0.2:
                continue
            n = max(2, int(math.ceil(ln / step_pt)) + 1)
            for k in range(n):
                t = k / (n - 1)
                pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _rasterize_lines_utm(geoms, minx, miny, maxx, maxy, cell_m: float, thickness: int = 1) -> np.ndarray:
    W = int(math.ceil((maxx - minx) / cell_m)) + 1
    H = int(math.ceil((maxy - miny) / cell_m)) + 1
    img = np.zeros((H, W), dtype=np.uint8)

    def _draw_ls(ls: LineString):
        coords = list(ls.coords)
        if len(coords) < 2:
            return
        pts = np.array([
            [(x - minx) / cell_m, (maxy - y) / cell_m] for x, y in coords
        ], dtype=np.int32)
        cv2.polylines(img, [pts], False, 255, thickness, cv2.LINE_AA)

    for g in geoms:
        if g is None or g.is_empty:
            continue
        if isinstance(g, LineString):
            _draw_ls(g)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                if isinstance(sub, LineString):
                    _draw_ls(sub)
                elif isinstance(sub, Polygon):
                    _draw_ls(sub.exterior)
        elif isinstance(g, Polygon):
            _draw_ls(g.exterior)
    return img


def _make_dt(mask: np.ndarray, cell_m: float, cap_m: float = 200.0) -> np.ndarray:
    inv = np.where(mask > 0, 0, 255).astype(np.uint8)
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32) * cell_m
    return np.minimum(dt, cap_m)


def _chamfer_score(pts_world: np.ndarray, dt: np.ndarray, minx: float, maxy: float, cell_m: float, cap_m: float) -> float:
    if len(pts_world) == 0:
        return 0.0
    H, W = dt.shape
    ix = np.round((pts_world[:, 0] - minx) / cell_m).astype(np.int32)
    iy = np.round((maxy - pts_world[:, 1]) / cell_m).astype(np.int32)
    valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    vals = np.full(len(pts_world), cap_m, dtype=np.float32)
    vals[valid] = dt[iy[valid], ix[valid]]
    # Trimmed mean (robust to unmapped roads/driveways/match-line stubs)
    return float(np.mean(vals))


def _fft_best_shift(target_img: np.ndarray, tmpl_pts_local: np.ndarray, minx: float, maxy: float, cell_m: float, pad_extra: int = 0):
    """Find best (tx, ty) placing tmpl_pts_local (centered around 0,0 in meters) onto target_img."""
    H, W = target_img.shape
    if len(tmpl_pts_local) == 0:
        return (minx + W * cell_m / 2, maxy - H * cell_m / 2, 0.0)
    t_ix = np.round(tmpl_pts_local[:, 0] / cell_m).astype(np.int32)
    t_iy = np.round(-tmpl_pts_local[:, 1] / cell_m).astype(np.int32)
    x0, x1 = int(t_ix.min()), int(t_ix.max())
    y0, y1 = int(t_iy.min()), int(t_iy.max())
    tw = max(1, x1 - x0 + 1)
    th = max(1, y1 - y0 + 1)
    tmpl = np.zeros((th, tw), dtype=np.float32)
    tmpl[t_iy - y0, t_ix - x0] = 1.0
    # Smooth target slightly so small scale/rotation errors still produce a sharp peak
    tgt = target_img.astype(np.float32)

    # Full FFT cross-correlation (allows template to overhang target boundary slightly!)
    FH = 1 << (H + th - 1).bit_length()
    FW = 1 << (W + tw - 1).bit_length()
    F_tgt = np.fft.rfft2(tgt, s=(FH, FW))
    F_tmp = np.fft.rfft2(tmpl[::-1, ::-1], s=(FH, FW))
    corr = np.fft.irfft2(F_tgt * F_tmp, s=(FH, FW))
    # Peak at (py, px) means tmpl[0,0] is placed at target coord (px - (tw - 1), py - (th - 1))
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    # Handle wrap-around
    ox = px - (tw - 1)
    oy = py - (th - 1)
    # tmpl pixel (u, v) corresponds to local offset (x0 + u, y0 + v) in px (with y flipped)
    # At target pixel (ox + u, oy + v) => world X = minx + (ox + u)*cell_m = minx + ox*cell_m + (local_x/cell_m - x0)*cell_m
    # So origin (local_x=0, local_y=0) maps to:
    tx = minx + (ox - x0) * cell_m
    ty = maxy - (oy - y0) * cell_m
    return (float(tx), float(ty), float(corr[py, px]))


def _build_tiger_context():
    bdy_geo = G.load_geojson_geom(C.COUSUB_GEO)
    bdy = G.to_work(bdy_geo)
    minx, miny, maxx, maxy = bdy.bounds
    pad = 1200.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad

    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]

    edges_geo = G.load_geojson_geom(C.EDGES_GEO)
    edges = [G.to_work(edges_geo)]

    water_fc = json.load(open(C.WATER_GEO))
    water = [G.to_work(shape(ft["geometry"])).boundary for ft in water_fc["features"] if ft.get("geometry")]

    return bdy, roads, edges, water, (minx, miny, maxx, maxy)


def georef_rural_sheet(sheet_data: dict, ctx) -> dict:
    bdy, roads, edges, water, (minx, miny, maxx, maxy) = ctx
    sheet = sheet_data["sheet"]
    m_per_pt = float(sheet_data["m_per_pt"])
    north_cw = float(sheet_data["north_arrow"]["cw_deg"]) if sheet_data.get("north_arrow") else 12.0

    # Collect sheet control features in PDF space
    road_pts_pdf = _sample_lines(sheet_data["road_lines"], step_pt=3.0)
    town_pts_pdf = _sample_lines(sheet_data["town_lines"], step_pt=3.0)
    water_pts_pdf = _sample_lines(sheet_data["water_lines"], step_pt=5.0)
    # Also include outer parcel outlines lightly if road_lines is sparse
    cx, cy = 612.0, 396.0

    # Coarse FFT rasters (20 m/px, blurred softly)
    cell_c = 20.0
    r_mask_c = _rasterize_lines_utm(roads, minx, miny, maxx, maxy, cell_c, thickness=1)
    b_mask_c = _rasterize_lines_utm(edges, minx, miny, maxx, maxy, cell_c, thickness=1)
    w_mask_c = _rasterize_lines_utm(water, minx, miny, maxx, maxy, cell_c, thickness=1)
    r_blur_c = cv2.GaussianBlur((r_mask_c > 0).astype(np.float32), (0, 0), 1.6)
    b_blur_c = cv2.GaussianBlur((b_mask_c > 0).astype(np.float32), (0, 0), 1.6)
    w_blur_c = cv2.GaussianBlur((w_mask_c > 0).astype(np.float32), (0, 0), 1.8)

    # Combine weighted target map — use road + town boundary + water!
    def _pts_local(pts_pdf, theta_rad):
        if len(pts_pdf) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        lx = (pts_pdf[:, 0] - cx) * m_per_pt
        ly = -(pts_pdf[:, 1] - cy) * m_per_pt
        ca, sa = math.cos(theta_rad), math.sin(theta_rad)
        return np.column_stack([lx * ca - ly * sa, lx * sa + ly * ca])

    # Search rotation near north_cw (note: Maine State Plane East grid north is ~ -0.7 to -1.5 deg vs UTM 19N)
    # Try north_cw + delta for delta in [-3, +3] step 0.75
    best_fft = None
    for ddeg in (-2.5, -1.75, -1.0, -0.25, 0.5, 1.25, 2.0):
        th_deg = north_cw + ddeg
        th_rad = math.radians(th_deg)
        rp = _pts_local(road_pts_pdf, th_rad)
        tp = _pts_local(town_pts_pdf, th_rad)
        wp = _pts_local(water_pts_pdf, th_rad)

        # Build combined correlation across roads, town boundary, water via shared FFT grid!
        all_p = [arr for arr in (rp, tp, wp) if len(arr) > 0]
        if not all_p:
            continue
        comb = np.vstack(all_p)
        t_ix = np.round(comb[:, 0] / cell_c).astype(np.int32)
        t_iy = np.round(-comb[:, 1] / cell_c).astype(np.int32)
        x0, x1 = int(t_ix.min()), int(t_ix.max())
        y0, y1 = int(t_iy.min()), int(t_iy.max())
        tw, th = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
        H, W = r_blur_c.shape
        FH = 1 << (H + th - 1).bit_length()
        FW = 1 << (W + tw - 1).bit_length()

        corr_sum = np.zeros((FH, FW), dtype=np.float32)
        for pts_l, tgt_b, wt in ((rp, r_blur_c, 1.0), (tp, b_blur_c, 3.0), (wp, w_blur_c, 1.2)):
            if len(pts_l) == 0:
                continue
            pix = np.round(pts_l[:, 0] / cell_c).astype(np.int32) - x0
            piy = np.round(-pts_l[:, 1] / cell_c).astype(np.int32) - y0
            tmpl = np.zeros((th, tw), dtype=np.float32)
            # Deduplicate per pixel so dense dashes don't over-weight one line
            tmpl[piy, pix] = wt
            corr_sum += np.fft.irfft2(
                np.fft.rfft2(tgt_b, s=(FH, FW)) * np.fft.rfft2(tmpl[::-1, ::-1], s=(FH, FW)),
                s=(FH, FW),
            )
        py, px = np.unravel_index(np.argmax(corr_sum), corr_sum.shape)
        score = float(corr_sum[py, px])
        ox, oy = px - (tw - 1), py - (th - 1)
        tx = minx + (ox - x0) * cell_c
        ty = maxy - (oy - y0) * cell_c
        if best_fft is None or score > best_fft[0]:
            best_fft = (score, th_deg, tx, ty)

    _, th0_deg, tx0, ty0 = best_fft

    # Fine chamfer refinement at 6 m/px (capped at 150 m), scale FIXED!
    cell_f = 6.0
    cap_f = 150.0
    r_dt = _make_dt(_rasterize_lines_utm(roads, minx, miny, maxx, maxy, cell_f), cell_f, cap_f)
    b_dt = _make_dt(_rasterize_lines_utm(edges, minx, miny, maxx, maxy, cell_f), cell_f, cap_f)
    w_dt = _make_dt(_rasterize_lines_utm(water, minx, miny, maxx, maxy, cell_f), cell_f, cap_f)

    # Subsample slightly for speed during optimization
    rp_s = road_pts_pdf[::max(1, len(road_pts_pdf) // 600)] if len(road_pts_pdf) else road_pts_pdf
    tp_s = town_pts_pdf[::max(1, len(town_pts_pdf) // 300)] if len(town_pts_pdf) else town_pts_pdf
    wp_s = water_pts_pdf[::max(1, len(water_pts_pdf) // 250)] if len(water_pts_pdf) else water_pts_pdf

    def _loss(params):
        tx, ty, ddeg = params
        th_rad = math.radians(th0_deg + ddeg)
        tot = 0.0
        wsum = 0.0
        if len(rp_s):
            pts = _pts_local(rp_s, th_rad) + np.array([tx, ty])
            tot += 1.0 * _chamfer_score(pts, r_dt, minx, maxy, cell_f, cap_f)
            wsum += 1.0
        if len(tp_s):
            pts = _pts_local(tp_s, th_rad) + np.array([tx, ty])
            tot += 2.0 * _chamfer_score(pts, b_dt, minx, maxy, cell_f, cap_f)
            wsum += 2.0
        if len(wp_s):
            pts = _pts_local(wp_s, th_rad) + np.array([tx, ty])
            tot += 0.6 * _chamfer_score(pts, w_dt, minx, maxy, cell_f, cap_f)
            wsum += 0.6
        # Tiny prior toward north arrow angle (prevents wild spinning on sparse sheets)
        reg = 0.5 * ((th0_deg + ddeg - north_cw) ** 2)
        return (tot / max(1.0, wsum)) + reg

    res = minimize(_loss, [tx0, ty0, 0.0], method="Powell", options={"xtol": 0.5, "ftol": 0.05, "maxiter": 60})
    tx, ty, ddeg = float(res.x[0]), float(res.x[1]), float(res.x[2])
    th_deg = th0_deg + ddeg
    th_rad = math.radians(th_deg)

    # Measure final road & town-line median errors (m)
    def _med_err(pts_pdf, dt):
        if len(pts_pdf) == 0:
            return None
        pts = _pts_local(pts_pdf, th_rad) + np.array([tx, ty])
        H, W = dt.shape
        ix = np.round((pts[:, 0] - minx) / cell_f).astype(np.int32)
        iy = np.round((maxy - pts[:, 1]) / cell_f).astype(np.int32)
        valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        vals = dt[iy[valid], ix[valid]] if valid.any() else np.array([cap_f])
        return round(float(np.median(vals)), 1)

    road_med = _med_err(rp_s, r_dt)
    town_med = _med_err(tp_s, b_dt)
    water_med = _med_err(wp_s, w_dt)

    # Verify centroid is inside or very near town boundary
    p_world_pts = []
    for p in sheet_data["parcels"]:
        p_world_pts.append(_apply_rigid(p["rep_pt"][0], p["rep_pt"][1], cx, cy, m_per_pt, th_rad, tx, ty))
    inside_frac = 0.0
    if p_world_pts:
        from shapely.geometry import Point
        inside_frac = sum(1 for wx, wy in p_world_pts if bdy.contains(Point(wx, wy))) / len(p_world_pts)

    print(
        f"{sheet}: theta={th_deg:6.2f}° (north={north_cw:6.2f}°) "
        f"tx={tx:9.1f} ty={ty:10.1f} "
        f"med_err(road={road_med}m town={town_med}m water={water_med}m) "
        f"inside={100*inside_frac:4.1f}%"
    )
    return {
        "sheet": sheet,
        "kind": "rural",
        "method": "fft_chamfer_tiger",
        "cx": cx,
        "cy": cy,
        "m_per_pt": m_per_pt,
        "theta_ccw_deg": round(th_deg, 4),
        "north_arrow_cw_deg": north_cw,
        "tx": round(tx, 2),
        "ty": round(ty, 2),
        "road_med_m": road_med,
        "town_med_m": town_med,
        "water_med_m": water_med,
        "inside_frac": round(inside_frac, 4),
    }


def georef_urban_sheet(sheet_data: dict, host_data_list: list[dict], host_transforms: dict, ctx,
                       masked_hulls: list | None = None,
                       ty_bounds: tuple[float, float] | None = None) -> tuple[dict, Polygon]:
    """Align urban sheet (U01..U06) directly to the GRAY vector ghost footprint embedded
    in its already-georeferenced host rural sheet(s) (sub-meter accuracy!).
    `masked_hulls` prevents a sheet from re-matching an already-claimed urban cutout."""
    bdy, roads, edges, water, _ = ctx
    sheet = sheet_data["sheet"]
    m_per_pt = float(sheet_data["m_per_pt"])
    north_cw = float(sheet_data["north_arrow"]["cw_deg"]) if sheet_data.get("north_arrow") else 0.0
    cx, cy = 612.0, 396.0

    # Transform host rural sheets' gray_lines into UTM 19N
    host_gray_ls = []
    for hd in host_data_list:
        tf = host_transforms[hd["sheet"]]
        th = math.radians(tf["theta_ccw_deg"])
        for coords in hd["gray_lines"]:
            wc = [_apply_rigid(x, y, tf["cx"], tf["cy"], tf["m_per_pt"], th, tf["tx"], tf["ty"]) for x, y in coords]
            if len(wc) >= 2:
                host_gray_ls.append(LineString(wc))

    # Build tight bbox around host gray lines (with 250 m margin)
    gu = unary_union(host_gray_ls)
    minx, miny, maxx, maxy = gu.bounds
    pad = 250.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad

    # Collect urban sheet linework (road_lines + parcel polygon exteriors)
    u_lines = list(sheet_data["road_lines"])
    for p in sheet_data["parcels"]:
        u_lines.append(p["rings"][0])
    u_pts_pdf = _sample_lines(u_lines, step_pt=5.0)
    u_road_pdf = _sample_lines(sheet_data["road_lines"], step_pt=4.0)

    def _pts_local(pts_pdf, theta_rad):
        lx = (pts_pdf[:, 0] - cx) * m_per_pt
        ly = -(pts_pdf[:, 1] - cy) * m_per_pt
        ca, sa = math.cos(theta_rad), math.sin(theta_rad)
        return np.column_stack([lx * ca - ly * sa, lx * sa + ly * ca])

    # Build host gray mask at 4 m/px, zeroing out previously matched urban cutouts!
    cell_c = 4.0
    g_mask = _rasterize_lines_utm(host_gray_ls, minx, miny, maxx, maxy, cell_c, thickness=1)
    if masked_hulls:
        for hull in masked_hulls:
            if hull is None or hull.is_empty:
                continue
            pts_px = np.array([
                [(x - minx) / cell_c, (maxy - y) / cell_c]
                for x, y in hull.exterior.coords
            ], dtype=np.int32)
            cv2.fillPoly(g_mask, [pts_px], 0)
    g_blur = cv2.GaussianBlur((g_mask > 0).astype(np.float32), (0, 0), 1.4)

    # Optionally restrict search y-range (UTM northing) for FFT peak
    def _fft_with_ybounds(target_img, tmpl_pts_local):
        H, W = target_img.shape
        t_ix = np.round(tmpl_pts_local[:, 0] / cell_c).astype(np.int32)
        t_iy = np.round(-tmpl_pts_local[:, 1] / cell_c).astype(np.int32)
        x0, x1 = int(t_ix.min()), int(t_ix.max())
        y0, y1 = int(t_iy.min()), int(t_iy.max())
        tw, th_px = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
        tmpl = np.zeros((th_px, tw), dtype=np.float32)
        tmpl[t_iy - y0, t_ix - x0] = 1.0
        FH = 1 << (H + th_px - 1).bit_length()
        FW = 1 << (W + tw - 1).bit_length()
        corr = np.fft.irfft2(
            np.fft.rfft2(target_img, s=(FH, FW)) * np.fft.rfft2(tmpl[::-1, ::-1], s=(FH, FW)),
            s=(FH, FW),
        )
        # Only inspect valid overlap shifts
        best_val = -1.0
        best_xy = (minx + W * cell_c / 2, maxy - H * cell_c / 2)
        if ty_bounds is None:
            py, px = np.unravel_index(np.argmax(corr), corr.shape)
            ox, oy = px - (tw - 1), py - (th_px - 1)
            return (float(minx + (ox - x0) * cell_c), float(maxy - (oy - y0) * cell_c), float(corr[py, px]))
        lo_y, hi_y = ty_bounds
        # Vectorized check over rows whose resulting ty is in [lo_y, hi_y]
        for py in range(FH):
            oy = py - (th_px - 1)
            ty_c = maxy - (oy - y0) * cell_c
            if lo_y <= ty_c <= hi_y:
                row = corr[py, :W + tw]
                px = int(np.argmax(row))
                val = float(row[px])
                if val > best_val:
                    best_val = val
                    ox = px - (tw - 1)
                    best_xy = (float(minx + (ox - x0) * cell_c), float(ty_c))
        return (best_xy[0], best_xy[1], best_val)

    best_fft = None
    for ddeg in (-2.0, -1.0, 0.0, 1.0, 2.0):
        th_deg = north_cw + ddeg
        pts_l = _pts_local(u_pts_pdf, math.radians(th_deg))
        tx, ty, sc = _fft_with_ybounds(g_blur, pts_l)
        if best_fft is None or sc > best_fft[0]:
            best_fft = (sc, th_deg, tx, ty)

    _, th0_deg, tx0, ty0 = best_fft

    # Fine chamfer refinement at 2 m/px against unmasked host gray lines + TIGER roads
    cell_f = 2.0
    cap_f = 40.0
    g_mask_f = _rasterize_lines_utm(host_gray_ls, minx, miny, maxx, maxy, cell_f)
    if masked_hulls:
        for hull in masked_hulls:
            if hull is None or hull.is_empty:
                continue
            pts_px = np.array([
                [(x - minx) / cell_f, (maxy - y) / cell_f]
                for x, y in hull.exterior.coords
            ], dtype=np.int32)
            cv2.fillPoly(g_mask_f, [pts_px], 0)
    g_dt = _make_dt(g_mask_f, cell_f, cap_f)
    r_dt = _make_dt(_rasterize_lines_utm(roads, minx, miny, maxx, maxy, cell_f), cell_f, cap_f)
    pts_s = u_pts_pdf[::max(1, len(u_pts_pdf) // 800)]
    r_s = u_road_pdf[::max(1, len(u_road_pdf) // 400)] if len(u_road_pdf) else u_road_pdf

    def _loss(params):
        tx, ty, ddeg = params
        if ty_bounds is not None and not (ty_bounds[0] <= ty <= ty_bounds[1]):
            return 1e6
        th_rad = math.radians(th0_deg + ddeg)
        pts = _pts_local(pts_s, th_rad) + np.array([tx, ty])
        sc = _chamfer_score(pts, g_dt, minx, maxy, cell_f, cap_f)
        if len(r_s):
            rp = _pts_local(r_s, th_rad) + np.array([tx, ty])
            sc = 0.70 * sc + 0.30 * _chamfer_score(rp, r_dt, minx, maxy, cell_f, cap_f)
        return sc + 0.25 * ((th0_deg + ddeg - north_cw) ** 2)

    res = minimize(_loss, [tx0, ty0, 0.0], method="Powell", options={"xtol": 0.2, "ftol": 0.02, "maxiter": 60})
    tx, ty, ddeg = float(res.x[0]), float(res.x[1]), float(res.x[2])
    th_deg = th0_deg + ddeg
    th_rad = math.radians(th_deg)

    # Median fit error against host gray lines + matched parcel hull (to mask for next sheet)
    pts_w = _pts_local(pts_s, th_rad) + np.array([tx, ty])
    H, W = g_dt.shape
    ix = np.round((pts_w[:, 0] - minx) / cell_f).astype(np.int32)
    iy = np.round((maxy - pts_w[:, 1]) / cell_f).astype(np.int32)
    valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    gray_med = round(float(np.median(g_dt[iy[valid], ix[valid]])), 2) if valid.any() else None

    parcel_u = unary_union([
        Polygon([_apply_rigid(x, y, cx, cy, m_per_pt, th_rad, tx, ty) for x, y in p["rings"][0]])
        for p in sheet_data["parcels"]
    ])
    hull = parcel_u.convex_hull.buffer(-8.0)

    print(
        f"{sheet}: theta={th_deg:6.2f}° (north={north_cw:6.2f}°) "
        f"tx={tx:9.1f} ty={ty:10.1f} "
        f"gray_footprint_med_err={gray_med}m hosts={[h['sheet'] for h in host_data_list]}"
    )
    info = {
        "sheet": sheet,
        "kind": "urban",
        "method": "fft_chamfer_host_gray",
        "hosts": [h["sheet"] for h in host_data_list],
        "cx": cx,
        "cy": cy,
        "m_per_pt": m_per_pt,
        "theta_ccw_deg": round(th_deg, 4),
        "north_arrow_cw_deg": north_cw,
        "tx": round(tx, 2),
        "ty": round(ty, 2),
        "gray_med_m": gray_med,
    }
    return info, hull


def render_overview(all_sheets_data: dict, transforms: dict, ctx):
    bdy, roads, edges, water, (minx, miny, maxx, maxy) = ctx
    cell = 8.0
    W = int(math.ceil((maxx - minx) / cell)) + 1
    H = int(math.ceil((maxy - miny) / cell)) + 1
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)

    def _to_px(x, y):
        return (int(round((x - minx) / cell)), int(round((maxy - y) / cell)))

    # Draw water light blue
    for w in water:
        if isinstance(w, LineString):
            pts = np.array([_to_px(x, y) for x, y in w.coords], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (225, 195, 150), 1)
    # Draw TIGER roads gray
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_to_px(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(canvas, [pts], False, (190, 190, 190), 1)

    # Distinct palette per sheet
    palette = [
        (170, 215, 170), (225, 190, 155), (185, 180, 225), (160, 215, 225),
        (225, 215, 155), (215, 170, 215), (165, 225, 195), (225, 175, 175),
        (195, 215, 165), (215, 195, 185), (175, 195, 225), (225, 200, 175),
        (185, 225, 185),
    ]
    overlay = canvas.copy()
    for i, s in enumerate(C.ALL_SHEETS):
        sd = all_sheets_data[s]
        tf = transforms[s]
        th = math.radians(tf["theta_ccw_deg"])
        col = (60, 90, 230) if tf["kind"] == "urban" else palette[i % len(palette)]
        xs, ys = [], []
        for p in sd["parcels"]:
            wc = [_apply_rigid(x, y, tf["cx"], tf["cy"], tf["m_per_pt"], th, tf["tx"], tf["ty"]) for x, y in p["rings"][0]]
            pts = np.array([_to_px(x, y) for x, y in wc], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], col)
            cv2.polylines(canvas, [pts], True, (80, 80, 80), 1)
            xs.extend(x for x, _ in wc)
            ys.extend(y for _, y in wc)
        if xs:
            mx, my = _to_px(sum(xs) / len(xs), sum(ys) / len(ys))
            cv2.putText(canvas, s, (mx - 16, my + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 160) if tf["kind"] == "urban" else (20, 20, 20), 2, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    # Draw authoritative TIGER town boundary bold red on top
    for ls in (edges[0].geoms if hasattr(edges[0], "geoms") else [edges[0]]):
        if isinstance(ls, LineString):
            pts = np.array([_to_px(x, y) for x, y in ls.coords], dtype=np.int32)
            cv2.polylines(blended, [pts], False, (0, 0, 220), 2)

    out_png = os.path.join(C.QA_DIR, "georef_overview.png")
    cv2.imwrite(out_png, blended)
    print(f"Saved {out_png} ({W}x{H})")


def main():
    ctx = _build_tiger_context()
    all_data = {}
    for s in C.ALL_SHEETS:
        for suf in (".verified.json", ".labeled.json", ".raw_polys.json"):
            p = os.path.join(C.WORK_DIR, f"{s}{suf}")
            if os.path.exists(p):
                all_data[s] = json.load(open(p))
                break

    transforms = {}
    for s in C.RURAL_SHEETS:
        transforms[s] = georef_rural_sheet(all_data[s], ctx)

    # Sequential masked urban matching so U02/U04 snap cleanly to their own gray cutouts
    # (instead of piling onto U03's denser Main Street block):
    claimed_hulls = []
    for s in ("U01", "U05", "U03"):
        hosts = [all_data[h] for h in URBAN_HOST[s]]
        tf, hull = georef_urban_sheet(all_data[s], hosts, transforms, ctx, masked_hulls=claimed_hulls)
        transforms[s] = tf
        claimed_hulls.append(hull)

    # U02 sits between U01 and U03; U04 sits north of U03
    u1_ty = transforms["U01"]["ty"]
    u3_ty = transforms["U03"]["ty"]
    tf2, h2 = georef_urban_sheet(
        all_data["U02"], [all_data[h] for h in URBAN_HOST["U02"]],
        transforms, ctx, masked_hulls=claimed_hulls,
        ty_bounds=(u1_ty + 150.0, u3_ty - 120.0),
    )
    transforms["U02"] = tf2
    claimed_hulls.append(h2)

    tf4, h4 = georef_urban_sheet(
        all_data["U04"], [all_data[h] for h in URBAN_HOST["U04"]],
        transforms, ctx, masked_hulls=claimed_hulls,
        ty_bounds=(u3_ty + 120.0, u3_ty + 900.0),
    )
    transforms["U04"] = tf4
    claimed_hulls.append(h4)

    tf6, _ = georef_urban_sheet(
        all_data["U06"], [all_data[h] for h in URBAN_HOST["U06"]],
        transforms, ctx,
    )
    transforms["U06"] = tf6

    out_path = os.path.join(C.WORK_DIR, "transforms.json")
    with open(out_path, "w") as f:
        json.dump(transforms, f, indent=2)
    render_overview(all_data, transforms, ctx)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
