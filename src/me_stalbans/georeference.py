"""Automated georeferencing for St. Albans, ME index + 32 logical sheets into EPSG:26919.

Uses exact embedded AutoCAD /VP /Measure scales (12.15882 ft/pt rural, 6.07611 ft/pt insets),
FFT cross-correlation over (theta, tx, ty) against TIGER roads, town boundary, and permanent
water shorelines (Big Indian Lake, Little Indian Pond, Great Moose Lake, Halfmoon/Weymouth),
followed by Nelder-Mead chamfer refinement.

For rotated lakefront & village insets (21..29, 30A..30C), uses wide angle sweeps plus
zone-specific target masks (Big Indian Lake for 23..27, Great Moose Lake / west border for
28..30C, village center for 21..22) so sheets lock cleanly without ambiguity.
"""
from __future__ import annotations
import json
import math
import os
import subprocess
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, box, shape
import config as C
import geo_utils as G


def _fetch_tiger_layer(sql: str, out_path: str):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
        return
    cmd = [
        "psql",
        f"host={os.environ.get('PGHOST','graybase')} dbname={os.environ.get('PGDATABASE','landstats')} user={os.environ.get('PGUSER','claude')}",
        "-t", "-A", "-c", sql,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    with open(out_path, "w") as f:
        f.write(res.stdout.strip())


def load_tiger_context():
    os.makedirs(C.REF_DIR, exist_ok=True)
    roads_path = os.path.join(C.REF_DIR, "tiger_roads.geojson")
    hydro_path = os.path.join(C.REF_DIR, "tiger_hydro.geojson")
    water_path = os.path.join(C.REF_DIR, "tiger_water.geojson")

    _fetch_tiger_layer(
        "SELECT json_build_object('type','FeatureCollection','features',COALESCE(json_agg(json_build_object('type','Feature','properties',json_build_object('fullname',e.fullname,'mtfcc',e.mtfcc),'geometry',ST_AsGeoJSON(ST_Transform(e.the_geom,4326))::json)),'[]'::json)) "
        "FROM tiger_data.me_edges e, public.scratch_me_cousub b "
        f"WHERE b.cosbidfp='{C.COSUBFP}' AND e.roadflg='Y' AND ST_Intersects(e.the_geom, ST_Buffer(ST_Transform(b.geom,4269)::geography, 400)::geometry);",
        roads_path,
    )
    _fetch_tiger_layer(
        "SELECT json_build_object('type','FeatureCollection','features',COALESCE(json_agg(json_build_object('type','Feature','properties',json_build_object('fullname',e.fullname),'geometry',ST_AsGeoJSON(ST_Transform(e.the_geom,4326))::json)),'[]'::json)) "
        "FROM tiger_data.me_edges e, public.scratch_me_cousub b "
        f"WHERE b.cosbidfp='{C.COSUBFP}' AND e.hydroflg='Y' AND ST_Intersects(e.the_geom, ST_Buffer(ST_Transform(b.geom,4269)::geography, 400)::geometry);",
        hydro_path,
    )
    _fetch_tiger_layer(
        "SELECT json_build_object('type','FeatureCollection','features',COALESCE(json_agg(json_build_object('type','Feature','properties',json_build_object('gid',f.gid),'geometry',ST_AsGeoJSON(ST_Transform(f.the_geom,4326))::json)),'[]'::json)) "
        "FROM tiger_data.me_faces f, public.scratch_me_cousub b "
        f"WHERE b.cosbidfp='{C.COSUBFP}' AND f.lwflag='P' AND ST_Intersects(f.the_geom, ST_Buffer(ST_Transform(b.geom,4269)::geography, 300)::geometry);",
        water_path,
    )

    bdy_utm = G.to_work(G.load_cousub_geo())
    roads_utm = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(roads_path))["features"]]
    hydro_utm = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(hydro_path))["features"]]
    water_utm = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(water_path))["features"]]
    water_bdy = [g.boundary for g in water_utm if not g.is_empty]

    return {
        "bdy": bdy_utm,
        "bdy_line": bdy_utm.boundary,
        "roads": roads_utm,
        "hydro": hydro_utm,
        "water": water_utm,
        "water_bdy": water_bdy,
    }


def _sample_lines(lines: list, step_pt: float = 4.0) -> np.ndarray:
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


def _transform_pts(pts_pdf: np.ndarray, cx: float, cy: float, m_per_pt: float, theta_rad: float, tx: float, ty: float) -> np.ndarray:
    if len(pts_pdf) == 0:
        return pts_pdf
    lx = (pts_pdf[:, 0] - cx) * m_per_pt
    ly = -(pts_pdf[:, 1] - cy) * m_per_pt
    ca, sa = math.cos(theta_rad), math.sin(theta_rad)
    return np.column_stack([lx * ca - ly * sa + tx, lx * sa + ly * ca + ty])


def _rasterize_geoms(geoms, minx, miny, maxx, maxy, cell_m: float, thickness: int = 1) -> np.ndarray:
    W = int(math.ceil((maxx - minx) / cell_m)) + 1
    H = int(math.ceil((maxy - miny) / cell_m)) + 1
    img = np.zeros((H, W), dtype=np.uint8)

    def _draw_ls(ls):
        coords = list(ls.coords)
        if len(coords) < 2:
            return
        pts = np.array([[(x - minx) / cell_m, (maxy - y) / cell_m] for x, y in coords], dtype=np.int32)
        cv2.polylines(img, [pts], False, 255, thickness, cv2.LINE_AA)

    for g in geoms:
        if g is None or g.is_empty:
            continue
        if isinstance(g, LineString):
            _draw_ls(g)
        elif isinstance(g, Polygon):
            _draw_ls(g.exterior)
            for r in g.interiors:
                _draw_ls(r)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                if isinstance(sub, LineString):
                    _draw_ls(sub)
                elif isinstance(sub, Polygon):
                    _draw_ls(sub.exterior)
                    for r in sub.interiors:
                        _draw_ls(r)
    return img


def _make_dt(mask: np.ndarray, cell_m: float, cap_m: float = 250.0) -> np.ndarray:
    inv = np.where(mask > 0, 0, 255).astype(np.uint8)
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32) * cell_m
    return np.minimum(dt, cap_m)


def _chamfer(pts_w: np.ndarray, dt: np.ndarray, minx: float, maxy: float, cell_m: float, cap_m: float) -> float:
    if len(pts_w) == 0:
        return 0.0
    H, W = dt.shape
    ix = np.round((pts_w[:, 0] - minx) / cell_m).astype(np.int32)
    iy = np.round((maxy - pts_w[:, 1]) / cell_m).astype(np.int32)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    vals = np.full(len(pts_w), cap_m, dtype=np.float32)
    vals[ok] = dt[iy[ok], ix[ok]]
    return float(np.mean(vals))


def _chamfer_median(pts_w: np.ndarray, dt: np.ndarray, minx: float, maxy: float, cell_m: float, cap_m: float) -> float:
    if len(pts_w) == 0:
        return float("nan")
    H, W = dt.shape
    ix = np.round((pts_w[:, 0] - minx) / cell_m).astype(np.int32)
    iy = np.round((maxy - pts_w[:, 1]) / cell_m).astype(np.int32)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    vals = np.full(len(pts_w), cap_m, dtype=np.float32)
    vals[ok] = dt[iy[ok], ix[ok]]
    return float(np.median(vals))


def _fft_shift(F_tgt: np.ndarray, FH: int, FW: int, tgt_shape: tuple[int, int], pts_local: np.ndarray, minx: float, maxy: float, cell_m: float):
    H, W = tgt_shape
    if len(pts_local) == 0:
        return (minx + W * cell_m / 2, maxy - H * cell_m / 2, 0.0)
    t_ix = np.round(pts_local[:, 0] / cell_m).astype(np.int32)
    t_iy = np.round(-pts_local[:, 1] / cell_m).astype(np.int32)
    x0, x1 = int(t_ix.min()), int(t_ix.max())
    y0, y1 = int(t_iy.min()), int(t_iy.max())
    tw = max(1, x1 - x0 + 1)
    th = max(1, y1 - y0 + 1)
    if th >= FH or tw >= FW:
        return (minx + W * cell_m / 2, maxy - H * cell_m / 2, -1.0)
    tmpl = np.zeros((th, tw), dtype=np.float32)
    # Use binary coverage so dense point clusters don't dominate correlation
    tmpl[t_iy - y0, t_ix - x0] = 1.0
    corr = np.fft.irfft2(
        F_tgt * np.fft.rfft2(tmpl[::-1, ::-1], s=(FH, FW)),
        s=(FH, FW),
    )
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    ox = px - (tw - 1)
    oy = py - (th - 1)
    tx = minx + (ox - x0) * cell_m
    ty = maxy - (oy - y0) * cell_m
    return (float(tx), float(ty), float(corr[py, px]))


def _align_index(idx_raw: dict, ctx: dict) -> dict:
    minx, miny, maxx, maxy = ctx["bdy"].buffer(1500.0).bounds
    cell = 40.0
    bdy_mask = _rasterize_geoms([ctx["bdy_line"]], minx, miny, maxx, maxy, cell, thickness=3)
    rd_mask = _rasterize_geoms(ctx["roads"] + ctx["water_bdy"], minx, miny, maxx, maxy, cell, thickness=2)
    tgt = cv2.GaussianBlur(bdy_mask.astype(np.float32) * 3.0 + rd_mask.astype(np.float32) * 1.2, (0, 0), 1.5)
    FH = 1 << int(tgt.shape[0] * 2).bit_length()
    FW = 1 << int(tgt.shape[1] * 2).bit_length()
    F_tgt = np.fft.rfft2(tgt, s=(FH, FW))

    cx, cy = idx_raw["width_pt"] / 2.0, idx_raw["height_pt"] / 2.0
    pts_rd = _sample_lines(idx_raw["roads"], step_pt=3.0)
    pts_w = _sample_lines(idx_raw["water"], step_pt=3.0)
    m_per_pt = idx_raw["m_per_pt"]

    best = None
    for deg in np.arange(-18.0, 18.5, 1.0):
        th = math.radians(deg)
        pr = _transform_pts(pts_rd, cx, cy, m_per_pt, th, 0.0, 0.0)
        pw = _transform_pts(pts_w, cx, cy, m_per_pt, th, 0.0, 0.0)
        all_p = np.vstack([pr, pw]) if len(pw) else pr
        tx, ty, score = _fft_shift(F_tgt, FH, FW, tgt.shape, all_p, minx, maxy, cell)
        if best is None or score > best[0]:
            best = (score, float(tx), float(ty), float(th))

    _, tx0, ty0, th0 = best
    cell_f = 10.0
    dt_r = _make_dt(_rasterize_geoms(ctx["roads"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 400.0)
    dt_w = _make_dt(_rasterize_geoms(ctx["water_bdy"] + ctx["hydro"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 400.0)

    def obj(params):
        tx, ty, th, s = params
        if abs(s - 1.0) > 0.05:
            return 1e9
        pr = _transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty)
        pw = _transform_pts(pts_w, cx, cy, m_per_pt * s, th, tx, ty)
        return 2.0 * _chamfer(pr, dt_r, minx, maxy, cell_f, 400.0) + 1.0 * _chamfer(pw, dt_w, minx, maxy, cell_f, 400.0)

    res = minimize(obj, [tx0, ty0, th0, 1.0], method="Nelder-Mead", options={"xatol": 0.5, "maxiter": 600})
    tx, ty, th, s = [float(v) for v in res.x]
    pr = _transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty)
    pw = _transform_pts(pts_w, cx, cy, m_per_pt * s, th, tx, ty)
    med_r = _chamfer_median(pr, dt_r, minx, maxy, cell_f, 400.0)
    med_w = _chamfer_median(pw, dt_w, minx, maxy, cell_f, 400.0)
    print(
        f"INDEX georef: theta={math.degrees(th):+.3f} deg  scale_mult={s:.5f} "
        f"(eff_ft_per_pt={idx_raw['scale_ft_per_pt']*s:.5f})  rd_med={med_r:.1f}m  w_med={med_w:.1f}m",
        flush=True,
    )
    return {"cx": cx, "cy": cy, "m_per_pt": m_per_pt * s, "theta_rad": th, "theta_deg": math.degrees(th), "tx": tx, "ty": ty, "scale_mult": s, "road_med_m": round(med_r, 2), "water_med_m": round(med_w, 2)}


def _sheet_angle_grid_and_target(sheet: str, idx_deg: float, rasters: dict):
    """Angle search grid & target FFT/DT zone.

    Remember from visual inspection of north arrows:
      - Rural 01..20: same orientation as index (~idx_deg, ~+12 deg? verify!)
      - Insets 21..27: tilted noticeably (north arrow rotated CCW/CW ~30-45 deg!)
      - Inset 28: near index angle (~+12 deg)
      - Inset 29: north arrow points straight LEFT (~-90 deg or +90 deg!)
      - Insets 30A/30B/30C: near upright (+0..+15 deg), west shoreline of Great Moose Lake!
    Use wide sweeps so we never depend on fragile arrow heuristics.
    """
    if sheet == "14":
        return list(np.arange(idx_deg - 1.8, idx_deg + 1.9, 0.5)), "m14_zone"
    if sheet in C.RURAL_SHEETS:
        return list(np.arange(idx_deg - 1.8, idx_deg + 1.9, 0.5)), "town"
    if sheet == "21":
        return list(np.arange(-60.0, 60.0, 2.5)), "village_s"
    if sheet == "22":
        return list(np.arange(-65.0, 65.0, 2.5)), "village"
    if sheet in ("23", "24", "25", "26", "27"):
        return list(np.arange(-70.0, 70.0, 2.5)), "big_indian"
    if sheet == "28":
        return list(np.arange(-45.0, 45.0, 2.5)), "moose_s"
    if sheet == "29":
        return list(np.arange(-120.0, 120.0, 3.0)), "moose_w"
    if sheet in ("30A", "30B", "30C"):
        return list(np.arange(idx_deg - 16.0, idx_deg + 16.5, 1.5)), f"moose_{sheet}"
    return list(np.arange(-60.0, 60.0, 2.5)), "town"


def _align_sheet(sheet: str, raw: dict, idx_tf: dict, ctx: dict, rasters: dict) -> dict:
    minx, miny, maxx, maxy = rasters["bounds"]
    cell_c = rasters["cell_c"]
    cell_f = rasters["cell_f"]
    cx, cy = raw["center_pt"]
    m_per_pt = raw["m_per_pt"]

    pts_rd = _sample_lines(raw["roads"], step_pt=3.0)
    pts_sh = _sample_lines(raw.get("shoreline", []), step_pt=3.0)
    pts_bdy = _sample_lines(raw.get("town_bdy", []), step_pt=4.0)
    # Also sample curved streams/water from raw['boundary_048'] if roads are sparse (e.g. 29/30)
    pts_str = _sample_lines(raw.get("streams_048", []), step_pt=4.0)

    angles, zone = _sheet_angle_grid_and_target(sheet, idx_tf["theta_deg"], rasters)
    F_tgt = rasters["F_map"][zone]
    FH, FW, tshape = rasters["FH"], rasters["FW"], rasters["tshape"]

    # Build local template points weighted sensibly (roads + shoreline + town boundary)
    def _build_local_pts(th_rad: float):
        parts = []
        if len(pts_rd):
            pr = _transform_pts(pts_rd, cx, cy, m_per_pt, th_rad, 0.0, 0.0)
            parts.append(pr)
        if len(pts_sh):
            ps = _transform_pts(pts_sh, cx, cy, m_per_pt, th_rad, 0.0, 0.0)
            parts.append(ps)
        if len(pts_bdy) >= 20:
            pb = _transform_pts(pts_bdy, cx, cy, m_per_pt, th_rad, 0.0, 0.0)
            parts.append(pb)
        if not parts and len(pts_str):
            parts.append(_transform_pts(pts_str, cx, cy, m_per_pt, th_rad, 0.0, 0.0))
        return np.vstack(parts) if parts else np.zeros((0, 2))

    # For lakefront sheets (23..27, 29, 30A..C), match road+shoreline separately via summed FFT if desired;
    # here single merged template works great with Gaussian-smoothed target roads + shoreline!
    cands = []
    for deg in angles:
        th = math.radians(deg)
        lp = _build_local_pts(th)
        if len(lp) == 0:
            continue
        tx, ty, score = _fft_shift(F_tgt, FH, FW, tshape, lp, minx, maxy, cell_c)
        cands.append((score, float(tx), float(ty), float(th)))
    cands.sort(reverse=True)

    # Keep top distinct candidates (different location or angle)
    kept = []
    for sc, tx, ty, th in cands:
        if all(math.hypot(tx - k[1], ty - k[2]) > 180.0 or abs(th - k[3]) > math.radians(2.5) for k in kept):
            kept.append((sc, tx, ty, th))
        if len(kept) >= 10:
            break

    dt_r = rasters["dt_r"]
    dt_w = rasters["dt_w"]
    dt_b = rasters["dt_b"]
    has_shore = len(pts_sh) >= 25
    has_bdy = len(pts_bdy) >= 30
    ty_bounds = rasters.get("ty_bounds", {}).get(zone)
    tx_bounds = rasters.get("tx_bounds", {}).get(zone)

    def chamfer_loss(params, fixed_scale=True):
        tx, ty, th = params[0], params[1], params[2]
        s = 1.0 if fixed_scale else params[3]
        if abs(s - 1.0) > 0.04:
            return 1e9
        if sheet in C.RURAL_SHEETS and abs(math.degrees(th) - idx_tf["theta_deg"]) > 2.2:
            return 1e9
        pen = 0.0
        if ty_bounds is not None:
            ylo, yhi = ty_bounds
            if ty < ylo:
                pen += 5.0 * (ylo - ty)
            elif ty > yhi:
                pen += 5.0 * (ty - yhi)
        if tx_bounds is not None:
            xlo, xhi = tx_bounds
            if tx < xlo:
                pen += 5.0 * (xlo - tx)
            elif tx > xhi:
                pen += 5.0 * (tx - xhi)
        tot = 0.0
        wsum = 0.0
        if len(pts_rd):
            pr = _transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty)
            wr = 2.5 if not has_shore else 2.2
            tot += wr * _chamfer(pr, dt_r, minx, maxy, cell_f, 220.0)
            wsum += wr
        if has_shore:
            ps = _transform_pts(pts_sh, cx, cy, m_per_pt * s, th, tx, ty)
            tot += 1.6 * _chamfer(ps, dt_w, minx, maxy, cell_f, 220.0)
            wsum += 1.6
        if has_bdy:
            pb = _transform_pts(pts_bdy, cx, cy, m_per_pt * s, th, tx, ty)
            tot += 2.0 * _chamfer(pb, dt_b, minx, maxy, cell_f, 220.0)
            wsum += 2.0
        return tot / max(1e-9, wsum) + pen

    best_ref = None
    for _, tx0, ty0, th0 in kept:
        res = minimize(lambda p: chamfer_loss(p, True), [tx0, ty0, th0], method="Nelder-Mead", options={"xatol": 0.25, "maxiter": 450})
        if best_ref is None or res.fun < best_ref[0]:
            best_ref = (float(res.fun), [float(v) for v in res.x], 1.0)

    loss_fixed, (tx, ty, th), s = best_ref
    if loss_fixed > 12.0:
        res_s = minimize(lambda p: chamfer_loss(p, False), [tx, ty, th, 1.0], method="Nelder-Mead", options={"xatol": 0.25, "maxiter": 500})
        if res_s.fun < loss_fixed * 0.88:
            tx, ty, th, s = [float(v) for v in res_s.x]
            loss_fixed = float(res_s.fun)

    med_r = _chamfer_median(_transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty), dt_r, minx, maxy, cell_f, 220.0) if len(pts_rd) else None
    med_w = _chamfer_median(_transform_pts(pts_sh, cx, cy, m_per_pt * s, th, tx, ty), dt_w, minx, maxy, cell_f, 220.0) if has_shore else None
    med_b = _chamfer_median(_transform_pts(pts_bdy, cx, cy, m_per_pt * s, th, tx, ty), dt_b, minx, maxy, cell_f, 220.0) if has_bdy else None

    return {
        "sheet": sheet,
        "cx": cx,
        "cy": cy,
        "scale_ft_per_pt": raw["scale_ft_per_pt"],
        "scale_mult": round(s, 6),
        "m_per_pt": m_per_pt * s,
        "theta_rad": th,
        "theta_deg": round(math.degrees(th), 4),
        "tx": round(tx, 3),
        "ty": round(ty, 3),
        "loss_m": round(loss_fixed, 2),
        "road_med_m": round(med_r, 2) if med_r is not None else None,
        "shore_med_m": round(med_w, 2) if med_w is not None else None,
        "bdy_med_m": round(med_b, 2) if med_b is not None else None,
        "zone": zone,
    }


def render_overview(transforms: dict, ctx: dict, out_png: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(15, 15), dpi=130)
    bdy = ctx["bdy"]
    geoms = list(bdy.geoms) if hasattr(bdy, "geoms") else [bdy]
    for g in geoms:
        x, y = g.exterior.xy
        ax.plot(x, y, color="black", linewidth=2.2, zorder=2)
    for w in ctx["water"]:
        if isinstance(w, Polygon):
            x, y = w.exterior.xy
            ax.fill(x, y, color="#cfe8ff", edgecolor="#4a90d9", linewidth=0.6, zorder=1)
    for r in ctx["roads"]:
        if isinstance(r, LineString):
            x, y = r.xy
            ax.plot(x, y, color="#00cccc", linewidth=2.2, alpha=0.55, zorder=1)

    cmap = plt.get_cmap("tab20")
    for idx, s in enumerate(C.ALL_SHEETS):
        tf = transforms["sheets"][s]
        raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_raw.json")))
        col = cmap(idx % 20)
        xs_all, ys_all = [], []
        for poly in raw["roads"]:
            wp = _transform_pts(np.asarray(poly, dtype=np.float64), tf["cx"], tf["cy"], tf["m_per_pt"], tf["theta_rad"], tf["tx"], tf["ty"])
            ax.plot(wp[:, 0], wp[:, 1], color=col, linewidth=1.2, zorder=4)
            xs_all.extend(wp[:, 0])
            ys_all.extend(wp[:, 1])
        for poly in raw["boundary_048"][::2]:
            wp = _transform_pts(np.asarray(poly, dtype=np.float64), tf["cx"], tf["cy"], tf["m_per_pt"], tf["theta_rad"], tf["tx"], tf["ty"])
            ax.plot(wp[:, 0], wp[:, 1], color=col, linewidth=0.35, alpha=0.72, zorder=3)
            xs_all.extend(wp[:, 0])
            ys_all.extend(wp[:, 1])
        if xs_all:
            ax.text(
                float(np.mean(xs_all)), float(np.mean(ys_all)),
                f"M{s}\n({tf['road_med_m']}m)",
                ha="center", va="center", fontsize=6.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, alpha=0.80),
                zorder=6,
            )

    ax.set_aspect("equal")
    minx, miny, maxx, maxy = ctx["bdy"].buffer(400).bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_title("St. Albans, ME — All 32 Vector Sheets Georeferenced vs TIGER (EPSG:26919)", fontsize=13)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main():
    C.ensure_dirs()
    ctx = load_tiger_context()
    idx_raw = json.load(open(os.path.join(C.WORK_DIR, "index_raw.json")))
    idx_tf = _align_index(idx_raw, ctx)

    bounds = ctx["bdy"].buffer(800.0).bounds
    minx, miny, maxx, maxy = bounds
    cell_c = 28.0
    cell_f = 5.0

    # Target masks by zone so insets never jump across the town
    bx0, by0, bx1, by1 = ctx["bdy"].bounds
    W, H = bx1 - bx0, by1 - by0

    def _make_fft(zone_poly, w_rd=2.5, w_bd=2.0, w_wa=1.8):
        rds = [r for r in ctx["roads"] if r.intersects(zone_poly)]
        wbs = [w for w in ctx["water_bdy"] if w.intersects(zone_poly)]
        bds = [ctx["bdy_line"].intersection(zone_poly)]
        m_r = _rasterize_geoms(rds, minx, miny, maxx, maxy, cell_c, 2).astype(np.float32)
        m_w = _rasterize_geoms(wbs, minx, miny, maxx, maxy, cell_c, 2).astype(np.float32)
        m_b = _rasterize_geoms(bds, minx, miny, maxx, maxy, cell_c, 3).astype(np.float32)
        tgt = cv2.GaussianBlur(m_r * w_rd + m_w * w_wa + m_b * w_bd, (0, 0), 1.4)
        return tgt

    t_town = _make_fft(ctx["bdy"].buffer(400), 2.5, 2.5, 1.4)
    FH = 1 << int(t_town.shape[0] * 1.5).bit_length()
    FW = 1 << int(t_town.shape[1] * 1.5).bit_length()

    zones = {
        "town": t_town,
        "village_s": _make_fft(box(bx0 + 0.18 * W, by0 + 0.15 * H, bx0 + 0.52 * W, by0 + 0.45 * H), 3.0, 0.0, 1.5),
        "village": _make_fft(box(bx0 + 0.25 * W, by0 + 0.25 * H, bx0 + 0.58 * W, by0 + 0.52 * H), 3.0, 0.0, 2.2),
        "big_indian": _make_fft(box(bx0 + 0.30 * W, by0 + 0.32 * H, bx0 + 0.80 * W, by0 + 0.80 * H), 2.5, 0.0, 2.5),
        "moose_s": _make_fft(box(bx0 - 300, by0 + 0.15 * H, bx0 + 0.25 * W, by0 + 0.45 * H), 3.0, 2.0, 2.0),
        "moose_w": _make_fft(box(bx0 - 300, by0 + 0.25 * H, bx0 + 0.18 * W, by0 + 0.55 * H), 2.5, 0.5, 3.0),
        "moose_30A": _make_fft(box(bx0 - 300, 4972900, bx0 + 0.14 * W, 4974250), 2.5, 0.0, 3.0),
        "moose_30B": _make_fft(box(bx0 - 300, 4973950, bx0 + 0.14 * W, 4975300), 2.5, 0.0, 3.0),
        "moose_30C": _make_fft(box(bx0 - 300, 4975050, bx0 + 0.14 * W, 4976500), 2.5, 2.0, 3.0),
        "m14_zone": _make_fft(box(465400, 4975800, 469400, 4979400), 3.0, 0.0, 0.0),
    }
    ty_bounds = {
        "moose_30A": (4973150, 4974000),
        "moose_30B": (4974150, 4975050),
        "moose_30C": (4975150, 4976250),
        "m14_zone": (4976800, 4978400),
    }
    tx_bounds = {
        "m14_zone": (466400, 468400),
    }
    F_map = {k: np.fft.rfft2(v, s=(FH, FW)) for k, v in zones.items()}

    dt_r = _make_dt(_rasterize_geoms(ctx["roads"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 220.0)
    dt_w = _make_dt(_rasterize_geoms(ctx["water_bdy"] + ctx["hydro"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 220.0)
    dt_b = _make_dt(_rasterize_geoms([ctx["bdy_line"]], minx, miny, maxx, maxy, cell_f, 1), cell_f, 220.0)

    rasters = {
        "bounds": bounds,
        "cell_c": cell_c,
        "cell_f": cell_f,
        "FH": FH,
        "FW": FW,
        "tshape": t_town.shape,
        "F_map": F_map,
        "ty_bounds": ty_bounds,
        "tx_bounds": tx_bounds,
        "dt_r": dt_r,
        "dt_w": dt_w,
        "dt_b": dt_b,
    }

    sheet_tfs = {}
    for s in C.ALL_SHEETS:
        raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_raw.json")))
        tf = _align_sheet(s, raw, idx_tf, ctx, rasters)
        sheet_tfs[s] = tf
        print(
            f"MAP-{s:3s}: th={tf['theta_deg']:+7.3f}°  s={tf['scale_mult']:.4f}  "
            f"loss={tf['loss_m']:5.2f}m  rd={tf['road_med_m']}m  sh={tf['shore_med_m']}m  bd={tf['bdy_med_m']}m",
            flush=True,
        )

    out = {"index": idx_tf, "sheets": sheet_tfs}
    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    render_overview(out, ctx, os.path.join(C.QA_DIR, "georef_overview.png"))
    print(f"Wrote {C.TRANSFORMS_JSON} and {os.path.join(C.QA_DIR, 'georef_overview.png')}")


if __name__ == "__main__":
    main()
