"""Automated georeferencing for Albion, ME MAP-INDEX and MAP-01..17 into EPSG:26919.

Strategy:
  1. Load TIGER Albion town boundary (public.scratch_me_cousub), roads + hydro
     (tiger_data.me_edges), and permanent water bodies (tiger_data.me_faces).
     Cache reference GeoJSONs in data/albion/reference/.
  2. Align MAP-INDEX.pdf (lw=0.96 town boundary + lw=0.72 roads) to TIGER using
     /Measure scale (checked with small scale factor search!), coarse angle sweep
     [-20..+5 deg] FFT cross-correlation, then Nelder-Mead chamfer refinement.
  3. Extract all 17 sheet outlines (lw=1.56 + text labels) from MAP-INDEX? Actually
     we align EVERY sheet MAP-01..17 independently against TIGER roads + town boundary
     + hydro/pond shorelines using fixed /Measure scale + FFT sweep over theta in
     [idx_theta - 8, idx_theta + 8] (note: Aerial Survey Maine maps rotate ~10-15 deg
     across grid north, wait — let's search wide [-22, +22] deg so north-arrow misses
     never hurt!) and Nelder-Mead chamfer refinement over (tx, ty, theta) (plus check
     optional tiny scale refinement if residual > 12 m).
  4. For MAP-16 (Lovejoy Pond inset) and MAP-17 (Village inset), verify against
     both TIGER roads/pond shoreline AND host-sheet cutout geometry (MAP-06 / MAP-10).
  5. Save data/albion/work/transforms.json and qa/albion/georef_overview.png.
"""
from __future__ import annotations
import json
import math
import os
import subprocess
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union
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
        "WHERE b.cosbidfp='2301100590' AND e.roadflg='Y' AND ST_Intersects(e.the_geom, ST_Buffer(ST_Transform(b.geom,4269)::geography, 300)::geometry);",
        roads_path,
    )
    _fetch_tiger_layer(
        "SELECT json_build_object('type','FeatureCollection','features',COALESCE(json_agg(json_build_object('type','Feature','properties',json_build_object('fullname',e.fullname),'geometry',ST_AsGeoJSON(ST_Transform(e.the_geom,4326))::json)),'[]'::json)) "
        "FROM tiger_data.me_edges e, public.scratch_me_cousub b "
        "WHERE b.cosbidfp='2301100590' AND e.hydroflg='Y' AND ST_Intersects(e.the_geom, ST_Buffer(ST_Transform(b.geom,4269)::geography, 300)::geometry);",
        hydro_path,
    )
    _fetch_tiger_layer(
        "SELECT json_build_object('type','FeatureCollection','features',COALESCE(json_agg(json_build_object('type','Feature','properties',json_build_object('gid',f.gid),'geometry',ST_AsGeoJSON(ST_Transform(f.the_geom,4326))::json)),'[]'::json)) "
        "FROM tiger_data.me_faces f, public.scratch_me_cousub b "
        "WHERE b.cosbidfp='2301100590' AND f.lwflag='P' AND ST_Intersects(f.the_geom, ST_Transform(b.geom,4269));",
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


def apply_rigid(x: float, y: float, cx: float, cy: float, m_per_pt: float, theta_rad: float, tx: float, ty: float):
    lx = (x - cx) * m_per_pt
    ly = -(y - cy) * m_per_pt
    ca, sa = math.cos(theta_rad), math.sin(theta_rad)
    return (lx * ca - ly * sa + tx, lx * sa + ly * ca + ty)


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
    rd_mask = _rasterize_geoms(ctx["roads"] + ctx["hydro"], minx, miny, maxx, maxy, cell, thickness=2)
    tgt = cv2.GaussianBlur((bdy_mask.astype(np.float32) * 3.0 + rd_mask.astype(np.float32) * 1.0), (0, 0), 1.5)
    FH = 1 << int(tgt.shape[0] * 2).bit_length()
    FW = 1 << int(tgt.shape[1] * 2).bit_length()
    F_tgt = np.fft.rfft2(tgt, s=(FH, FW))

    cx, cy = idx_raw["width_pt"] / 2.0, idx_raw["height_pt"] / 2.0
    pts_bdy = _sample_lines(idx_raw["town_bdy"], step_pt=3.0)
    pts_rd = _sample_lines(idx_raw["roads"], step_pt=3.0)
    m_per_pt = idx_raw["m_per_pt"]

    best = None
    for deg in np.arange(-18.0, 2.5, 1.0):
        th = math.radians(deg)
        pb = _transform_pts(pts_bdy, cx, cy, m_per_pt, th, 0.0, 0.0)
        pr = _transform_pts(pts_rd, cx, cy, m_per_pt, th, 0.0, 0.0)
        all_p = np.vstack([pb, pb, pb, pr]) if len(pr) else pb
        tx, ty, score = _fft_shift(F_tgt, FH, FW, tgt.shape, all_p, minx, maxy, cell)
        if best is None or score > best[0]:
            best = (score, float(tx), float(ty), float(th))

    _, tx0, ty0, th0 = best
    cell_f = 10.0
    dt_b = _make_dt(_rasterize_geoms([ctx["bdy_line"]], minx, miny, maxx, maxy, cell_f, 1), cell_f, 400.0)
    dt_r = _make_dt(_rasterize_geoms(ctx["roads"] + ctx["hydro"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 400.0)

    def obj(params):
        tx, ty, th, s = params
        pb = _transform_pts(pts_bdy, cx, cy, m_per_pt * s, th, tx, ty)
        pr = _transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty)
        return 3.0 * _chamfer(pb, dt_b, minx, maxy, cell_f, 400.0) + 1.0 * _chamfer(pr, dt_r, minx, maxy, cell_f, 400.0)

    res = minimize(obj, [tx0, ty0, th0, 1.0], method="Nelder-Mead", options={"xatol": 0.5, "maxiter": 600})
    tx, ty, th, s = [float(v) for v in res.x]
    pb = _transform_pts(pts_bdy, cx, cy, m_per_pt * s, th, tx, ty)
    pr = _transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty)
    med_b = _chamfer_median(pb, dt_b, minx, maxy, cell_f, 400.0)
    med_r = _chamfer_median(pr, dt_r, minx, maxy, cell_f, 400.0)
    print(
        f"INDEX georef: theta={math.degrees(th):.3f} deg  scale_mult={s:.5f} "
        f"(eff_ft_per_pt={idx_raw['scale_ft_per_pt']*s:.5f})  bdy_med={med_b:.1f}m  rd+hy_med={med_r:.1f}m",
        flush=True,
    )
    return {"cx": cx, "cy": cy, "m_per_pt": m_per_pt * s, "theta_rad": th, "theta_deg": math.degrees(th), "tx": tx, "ty": ty, "scale_mult": s, "bdy_med_m": round(med_b, 2), "road_med_m": round(med_r, 2)}


def _filter_real_town_bdy(lines: list, min_len_pt: float = 30.0) -> list:
    """Keep only genuine long town-boundary segments (drop adjacent-map 'M' letters)."""
    out = []
    for p in lines:
        ln = sum(math.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]) for i in range(len(p) - 1))
        if ln >= min_len_pt:
            out.append(p)
    return out


def _align_sheet(sheet: str, raw: dict, idx_tf: dict, ctx: dict, rasters: dict) -> dict:
    minx, miny, maxx, maxy = rasters["bounds"]
    cell_c = rasters["cell_c"]
    cell_f = rasters["cell_f"]
    cx, cy = raw["width_pt"] / 2.0, raw["height_pt"] / 2.0
    m_per_pt = raw["m_per_pt"]

    pts_rd = _sample_lines(raw["roads"], step_pt=3.0)
    real_bdy = _filter_real_town_bdy(raw["town_bdy"], min_len_pt=30.0)
    pts_bdy = _sample_lines(real_bdy, step_pt=3.0) if sheet not in ("04", "07", "10", "16", "17") else np.zeros((0, 2))
    pts_str = _sample_lines(raw["streams_048"], step_pt=4.0)

    is_pond_inset = (sheet == "16")
    use_water = sheet in ("06", "07", "16")
    base_deg = idx_tf["theta_deg"]
    angles = list(np.arange(base_deg - 3.0, base_deg + 3.1, 0.5))

    if is_pond_inset:
        F_tgt, FH, FW, tshape = rasters["F_pond"], rasters["FH"], rasters["FW"], rasters["tshape"]
    elif use_water:
        F_tgt, FH, FW, tshape = rasters["F_rd_bdy_w"], rasters["FH"], rasters["FW"], rasters["tshape"]
    else:
        F_tgt, FH, FW, tshape = rasters["F_rd_bdy"], rasters["FH"], rasters["FW"], rasters["tshape"]

    def _build_local_pts(th_rad: float):
        parts = []
        if len(pts_rd):
            pr = _transform_pts(pts_rd, cx, cy, m_per_pt, th_rad, 0.0, 0.0)
            parts.extend([pr, pr, pr] if is_pond_inset else [pr, pr])
        if len(pts_bdy) >= 40:
            pb = _transform_pts(pts_bdy, cx, cy, m_per_pt, th_rad, 0.0, 0.0)
            parts.extend([pb, pb, pb])
        if use_water and len(pts_str):
            ps = _transform_pts(pts_str, cx, cy, m_per_pt, th_rad, 0.0, 0.0)
            parts.extend([ps, ps, ps] if is_pond_inset else [ps])
        return np.vstack(parts) if parts else np.zeros((0, 2))

    # Keep top candidates by FFT score, then evaluate fine chamfer on all
    cands = []
    for deg in angles:
        th = math.radians(deg)
        lp = _build_local_pts(th)
        if len(lp) == 0:
            continue
        tx, ty, score = _fft_shift(F_tgt, FH, FW, tshape, lp, minx, maxy, cell_c)
        cands.append((score, float(tx), float(ty), float(th)))
    cands.sort(reverse=True)

    kept = []
    for sc, tx, ty, th in cands:
        if all(math.hypot(tx - k[1], ty - k[2]) > 150 or abs(th - k[3]) > math.radians(1.5) for k in kept):
            kept.append((sc, tx, ty, th))
        if len(kept) >= 8:
            break

    dt_r = rasters["dt_r"]
    dt_b = rasters["dt_b"]
    dt_w = rasters["dt_w"]

    def chamfer_loss(params, fixed_scale=True):
        tx, ty, th = params[0], params[1], params[2]
        s = 1.0 if fixed_scale else params[3]
        if abs(s - 1.0) > 0.05:
            return 1e9
        tot = 0.0
        wsum = 0.0
        if len(pts_rd):
            pr = _transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty)
            w = 2.5 if is_pond_inset else 2.5
            tot += w * _chamfer(pr, dt_r, minx, maxy, cell_f, 220.0)
            wsum += w
        if len(pts_bdy) >= 40:
            pb = _transform_pts(pts_bdy, cx, cy, m_per_pt * s, th, tx, ty)
            tot += 3.5 * _chamfer(pb, dt_b, minx, maxy, cell_f, 220.0)
            wsum += 3.5
        if use_water and len(pts_str):
            ps = _transform_pts(pts_str, cx, cy, m_per_pt * s, th, tx, ty)
            w = 3.0 if is_pond_inset else 0.8
            tot += w * _chamfer(ps, dt_w, minx, maxy, cell_f, 220.0)
            wsum += w
        return tot / max(1e-9, wsum)

    best_ref = None
    for _, tx0, ty0, th0 in kept:
        res = minimize(lambda p: chamfer_loss(p, True), [tx0, ty0, th0], method="Nelder-Mead", options={"xatol": 0.25, "maxiter": 400})
        if best_ref is None or res.fun < best_ref[0]:
            best_ref = (float(res.fun), [float(v) for v in res.x], 1.0)

    loss_fixed, (tx, ty, th), s = best_ref
    # Allow tiny scale refinement if loss > 10 m
    if loss_fixed > 10.0:
        res_s = minimize(lambda p: chamfer_loss(p, False), [tx, ty, th, 1.0], method="Nelder-Mead", options={"xatol": 0.25, "maxiter": 500})
        if res_s.fun < loss_fixed * 0.90:
            tx, ty, th, s = [float(v) for v in res_s.x]
            loss_fixed = float(res_s.fun)

    # Also test exact INDEX theta in case a sheet drifted slightly from flat angle
    res_idx = minimize(lambda p: chamfer_loss([p[0], p[1], idx_tf["theta_rad"]], True), [tx, ty], method="Nelder-Mead", options={"xatol": 0.25, "maxiter": 250})
    if res_idx.fun < loss_fixed * 1.02 and abs(math.degrees(th) - idx_tf["theta_deg"]) > 1.8:
        tx, ty = float(res_idx.x[0]), float(res_idx.x[1])
        th = idx_tf["theta_rad"]
        s = 1.0
        loss_fixed = float(res_idx.fun)

    med_r = _chamfer_median(_transform_pts(pts_rd, cx, cy, m_per_pt * s, th, tx, ty), dt_r, minx, maxy, cell_f, 220.0) if len(pts_rd) else None
    med_b = _chamfer_median(_transform_pts(pts_bdy, cx, cy, m_per_pt * s, th, tx, ty), dt_b, minx, maxy, cell_f, 220.0) if len(pts_bdy) >= 40 else None
    med_w = _chamfer_median(_transform_pts(pts_str, cx, cy, m_per_pt * s, th, tx, ty), dt_w, minx, maxy, cell_f, 220.0) if len(pts_str) else None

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
        "bdy_med_m": round(med_b, 2) if med_b is not None else None,
        "water_med_m": round(med_w, 2) if med_w is not None else None,
    }


def render_overview(transforms: dict, ctx: dict, out_png: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 15), dpi=130)
    # TIGER boundary
    bdy = ctx["bdy"]
    geoms = list(bdy.geoms) if hasattr(bdy, "geoms") else [bdy]
    for g in geoms:
        x, y = g.exterior.xy
        ax.plot(x, y, color="black", linewidth=2.2, label="TIGER boundary" if g is geoms[0] else None, zorder=2)
    # TIGER water
    for w in ctx["water"]:
        if isinstance(w, Polygon):
            x, y = w.exterior.xy
            ax.fill(x, y, color="#cfe8ff", edgecolor="#4a90d9", linewidth=0.6, zorder=1)
    # TIGER roads in thick cyan so sheet road offsets are obvious
    for r in ctx["roads"]:
        if isinstance(r, LineString):
            x, y = r.xy
            ax.plot(x, y, color="#00cccc", linewidth=2.4, alpha=0.55, zorder=1)

    cmap = plt.get_cmap("tab20")
    for idx, s in enumerate(C.ALL_SHEETS):
        tf = transforms["sheets"][s]
        raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_raw.json")))
        col = cmap(idx % 20)
        xs_all, ys_all = [], []
        for poly in raw["roads"]:
            pts = np.asarray(poly, dtype=np.float64)
            wp = _transform_pts(pts, tf["cx"], tf["cy"], tf["m_per_pt"], tf["theta_rad"], tf["tx"], tf["ty"])
            ax.plot(wp[:, 0], wp[:, 1], color=col, linewidth=1.2, zorder=4)
            xs_all.extend(wp[:, 0])
            ys_all.extend(wp[:, 1])
        for poly in raw["boundary_048"][::2]:
            pts = np.asarray(poly, dtype=np.float64)
            wp = _transform_pts(pts, tf["cx"], tf["cy"], tf["m_per_pt"], tf["theta_rad"], tf["tx"], tf["ty"])
            ax.plot(wp[:, 0], wp[:, 1], color=col, linewidth=0.35, alpha=0.75, zorder=3)
            xs_all.extend(wp[:, 0])
            ys_all.extend(wp[:, 1])
        for poly in raw["town_bdy"]:
            pts = np.asarray(poly, dtype=np.float64)
            wp = _transform_pts(pts, tf["cx"], tf["cy"], tf["m_per_pt"], tf["theta_rad"], tf["tx"], tf["ty"])
            ax.plot(wp[:, 0], wp[:, 1], color="red", linewidth=0.7, alpha=0.6, zorder=5)
        if xs_all:
            cx_w, cy_w = float(np.mean(xs_all)), float(np.mean(ys_all))
            ax.text(
                cx_w, cy_w, f"M{s}\n(r={tf['road_med_m']}m)",
                ha="center", va="center", fontsize=8, fontweight="bold",
                color="black", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.82),
                zorder=6,
            )

    ax.set_aspect("equal")
    ax.set_title("Albion, ME — All 17 Vector Sheets Georeferenced vs TIGER (EPSG:26919)", fontsize=13)
    minx, miny, maxx, maxy = ctx["bdy"].buffer(400).bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main():
    C.ensure_dirs()
    ctx = load_tiger_context()
    idx_raw = json.load(open(os.path.join(C.WORK_DIR, "index_raw.json")))
    idx_tf = _align_index(idx_raw, ctx)

    # Precompute coarse & fine rasters once
    bounds = ctx["bdy"].buffer(600.0).bounds
    minx, miny, maxx, maxy = bounds
    cell_c = 25.0
    cell_f = 5.0

    m_rd_c = _rasterize_geoms(ctx["roads"], minx, miny, maxx, maxy, cell_c, 2).astype(np.float32)
    m_bd_c = _rasterize_geoms([ctx["bdy_line"]], minx, miny, maxx, maxy, cell_c, 3).astype(np.float32)
    m_w_c = _rasterize_geoms(ctx["hydro"] + ctx["water_bdy"], minx, miny, maxx, maxy, cell_c, 2).astype(np.float32)

    tgt_rd_bdy = cv2.GaussianBlur(m_rd_c * 2.0 + m_bd_c * 3.0, (0, 0), 1.4)
    tgt_rd_bdy_w = cv2.GaussianBlur(m_rd_c * 2.0 + m_bd_c * 3.0 + m_w_c * 1.2, (0, 0), 1.4)
    # Dedicated Lovejoy Pond mask: biggest TIGER water body + local roads!
    pond = max(ctx["water"], key=lambda g: g.area)
    pond_zone = pond.buffer(1600.0)
    pond_roads = [r for r in ctx["roads"] if r.intersects(pond_zone)]
    m_p_w = _rasterize_geoms([pond.boundary], minx, miny, maxx, maxy, cell_c, 3).astype(np.float32)
    m_p_r = _rasterize_geoms(pond_roads, minx, miny, maxx, maxy, cell_c, 2).astype(np.float32)
    tgt_pond = cv2.GaussianBlur(m_p_w * 4.0 + m_p_r * 2.5, (0, 0), 1.5)
    FH = 1 << int(tgt_rd_bdy.shape[0] * 1.6).bit_length()
    FW = 1 << int(tgt_rd_bdy.shape[1] * 1.6).bit_length()
    F_rd_bdy = np.fft.rfft2(tgt_rd_bdy, s=(FH, FW))
    F_rd_bdy_w = np.fft.rfft2(tgt_rd_bdy_w, s=(FH, FW))
    F_pond = np.fft.rfft2(tgt_pond, s=(FH, FW))

    dt_r = _make_dt(_rasterize_geoms(ctx["roads"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 220.0)
    dt_b = _make_dt(_rasterize_geoms([ctx["bdy_line"]], minx, miny, maxx, maxy, cell_f, 1), cell_f, 220.0)
    dt_w = _make_dt(_rasterize_geoms(ctx["hydro"] + ctx["water_bdy"], minx, miny, maxx, maxy, cell_f, 1), cell_f, 220.0)

    rasters = {
        "bounds": bounds,
        "cell_c": cell_c,
        "cell_f": cell_f,
        "FH": FH,
        "FW": FW,
        "tshape": tgt_rd_bdy.shape,
        "F_rd_bdy": F_rd_bdy,
        "F_rd_bdy_w": F_rd_bdy_w,
        "F_pond": F_pond,
        "dt_r": dt_r,
        "dt_b": dt_b,
        "dt_w": dt_w,
    }

    sheet_tfs = {}
    for s in C.ALL_SHEETS:
        raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_raw.json")))
        tf = _align_sheet(s, raw, idx_tf, ctx, rasters)
        sheet_tfs[s] = tf
        print(
            f"MAP-{s}: th={tf['theta_deg']:+7.3f}°  s={tf['scale_mult']:.4f}  "
            f"loss={tf['loss_m']:5.2f}m  rd_med={tf['road_med_m']}m  "
            f"bdy_med={tf['bdy_med_m']}m  w_med={tf['water_med_m']}m",
            flush=True,
        )

    out = {"index": idx_tf, "sheets": sheet_tfs}
    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    render_overview(out, ctx, os.path.join(C.QA_DIR, "georef_overview.png"))
    print(f"Wrote {C.TRANSFORMS_JSON} and {os.path.join(C.QA_DIR, 'georef_overview.png')}")


if __name__ == "__main__":
    main()
