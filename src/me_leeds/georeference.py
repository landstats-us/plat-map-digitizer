"""Stage 5: TIGER-anchored georeferencing for all 15 Leeds, ME tax maps.

Replaces the old boundary-only grid fit (which placed theta=-8.5 deg, hundreds of
meters off, and mistakenly placed Map 15 in Wayne!).

Instead:
  1. Build a 12 m/px TIGER linear reference (roads S1200/S1400, Maine Central RR
     R1011, town boundaries P0001/P0002 + cousub ring, water shorelines from
     TIGER AREAWATER).
  2. Solve a GLOBAL 14-sheet grid similarity (Maps 1-14, 1"=500' nominal) over
     theta in [-4, +2] deg, scale in [0.95, 1.05], minimizing TIGER->sheet ink
     chamfer distance (TIGER features have zero clutter from interior lot lines!).
  3. Refine EACH base sheet 1-14 with a bounded per-sheet similarity fit
     (dx/dy, scale, theta) against TIGER->sheet chamfer distance (with a gentle
     prior pulling sparse sheets toward the global theta/scale).
  4. Register MAP 15 (1"=200' inset of Map 12's Androscoggin Lake north shore)
     DIRECTLY onto Map 12's UTM frame using template/edge matching + TIGER
     Lakeshore Drive & Androscoggin Lake shoreline chamfer refinement.

Outputs:
  data/leeds/georef/fit.json      per-sheet exact similarity transforms
  qa/leeds/georef_fit.png         all 15 sheets ink vs TIGER roads/RR/water/boundary
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
cv2.setNumThreads(1)
from pyproj import Transformer
from shapely.geometry import shape
import config as C
import geo_utils as G
import sheet_layout as L
sys.path.insert(0, os.path.dirname(C.PKG_DIR))
from shared.plat_cleanup import strip_bold_zoning_lines

RES = 8.0  # meters/pixel for chamfer matching (upgraded from 12.0 m/px)


def _load_tiger_ref():
    cou = G.load_cousub_utm()
    wat = G.load_water_utm()
    edges = json.load(open(C.EDGES_UTM))["features"]

    minx, miny, maxx, maxy = cou.bounds
    pad = 2600.0
    x0, y0, x1, y1 = minx - pad, miny - pad, maxx + pad, maxy + pad
    W = int((x1 - x0) / RES) + 1
    H = int((y1 - y0) / RES) + 1

    def topx(coords):
        a = np.asarray(coords, float)[:, :2]
        return np.column_stack([(a[:, 0] - x0) / RES, (y1 - a[:, 1]) / RES]).astype(np.int32)

    ref_road = np.zeros((H, W), np.uint8)
    ref_rr = np.zeros((H, W), np.uint8)
    ref_bnd = np.zeros((H, W), np.uint8)
    ref_wat = np.zeros((H, W), np.uint8)

    e911_roads_path = os.path.join(C.REF_DIR, "e911_roads_leeds.geojson")
    used_e911 = False
    if os.path.exists(e911_roads_path):
        tf_4326_utm = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
        for f in json.load(open(e911_roads_path)).get("features", []):
            g = f.get("geometry")
            if not g:
                continue
            sg = shape(g)
            lns = [sg] if sg.geom_type == "LineString" else list(getattr(sg, "geoms", []))
            for ln in lns:
                cs = [tf_4326_utm.transform(x, y) for x, y in ln.coords]
                cv2.polylines(ref_road, [topx(cs).reshape(-1, 1, 2)], False, 1, 1)
        used_e911 = True

    for f in edges:
        mt = f["properties"]["mtfcc"]
        g = shape(f["geometry"])
        lns = [g] if g.geom_type == "LineString" else list(g.geoms)
        for ln in lns:
            pts = topx(ln.coords).reshape(-1, 1, 2)
            if mt in ("S1200", "S1400") and not used_e911:
                cv2.polylines(ref_road, [pts], False, 1, 1)
            elif mt == "R1011":
                cv2.polylines(ref_rr, [pts], False, 1, 1)
            elif mt in ("P0001", "P0002"):
                cv2.polylines(ref_bnd, [pts], False, 1, 1)

    for pg in ([cou] if cou.geom_type == "Polygon" else cou.geoms):
        cv2.polylines(ref_bnd, [topx(pg.exterior.coords).reshape(-1, 1, 2)], True, 1, 1)
    if not wat.is_empty:
        for pg in ([wat] if wat.geom_type == "Polygon" else wat.geoms):
            if pg.area > 12000:
                cv2.polylines(ref_wat, [topx(pg.exterior.coords).reshape(-1, 1, 2)], True, 1, 1)
                for r in pg.interiors:
                    cv2.polylines(ref_wat, [topx(r.coords).reshape(-1, 1, 2)], True, 1, 1)

    # Weight RR & highways & town boundaries slightly higher by duplicating samples?
    # Better: build weighted point cloud (wx, wy, weight)
    pts_wx, pts_wy, pts_wt = [], [], []
    for mask, wt in [(ref_road, 1.0), (ref_rr, 2.5), (ref_bnd, 1.8), (ref_wat, 1.2)]:
        ys, xs = np.where(mask > 0)
        pts_wx.append(x0 + xs * RES)
        pts_wy.append(y1 - ys * RES)
        pts_wt.append(np.full(len(xs), wt, np.float32))
    wx_all = np.concatenate(pts_wx)
    wy_all = np.concatenate(pts_wy)
    wt_all = np.concatenate(pts_wt)
    tiger = {
        "wx": wx_all, "wy": wy_all, "wt": wt_all,
        "wx_c": wx_all[::6], "wy_c": wy_all[::6], "wt_c": wt_all[::6],
        "wx_m": wx_all[::3], "wy_m": wy_all[::3], "wt_m": wt_all[::3],
        "ref_road": ref_road, "ref_rr": ref_rr, "ref_bnd": ref_bnd, "ref_wat": ref_wat,
        "grid": (x0, y0, x1, y1, RES, W, H),
        "cou": cou, "wat": wat,
    }
    return tiger


def _sheet_ink_dt(sheet: str, res=RES, cap_m=150.0, mask_corners=True):
    """Downsampled ink image and distance transform (in meters) inside the neatline."""
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    nx0, ny0, nx1, ny1 = [int(v) for v in meta["neatline_px"]]
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    pad = max(4, int(meta["dpi"] / 90))
    ox, oy = nx0 + pad, ny0 + pad
    face = gray[oy:ny1 - pad, ox:nx1 - pad]
    Hf, Wf = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)
    if mask_corners:
        ink[int(0.86 * Hf):, int(0.72 * Wf):] = 0
        ink[int(0.89 * Hf):, :int(0.46 * Wf)] = 0
    # Strip bold Sewall zoning-overlay curves BEFORE chamfer matching so zoning ink
    # never pulls sheets off real roads, Maine Central RR, or lake shorelines!
    ink, _ = strip_bold_zoning_lines(
        ink, dpi=meta["dpi"], core_dt_at_400dpi=6.0,
        dilate_pad_px=2, min_core_len_at_400dpi=40, bridge_crossings=False,
    )
    m_per_px = meta["ft_per_px"] * C.M_PER_FT
    sc = m_per_px / res
    dw, dh = max(10, int(round(Wf * sc))), max(10, int(round(Hf * sc)))
    small = (cv2.resize(ink.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA) > 0.04).astype(np.uint8)
    dt_m = np.clip(cv2.distanceTransform(1 - small, cv2.DIST_L2, 3) * res, 0.0, cap_m)
    return {
        "sheet": sheet, "ox": ox, "oy": oy, "Wf": Wf, "Hf": Hf,
        "m_per_px": m_per_px, "dw": dw, "dh": dh, "res": res,
        "small": small, "dt_m": dt_m,
        "face_w_m": Wf * m_per_px, "face_h_m": Hf * m_per_px,
    }


def _eval_sheet(sh_data, tiger, cx, cy, s, th_deg, tier="full"):
    """Evaluate TIGER->sheet chamfer distance (meters) for sheet centered at (cx,cy)."""
    c, sn = np.cos(np.radians(-th_deg)), np.sin(np.radians(-th_deg))
    hw = sh_data["face_w_m"] * s * 0.52
    hh = sh_data["face_h_m"] * s * 0.52
    rad = np.hypot(hw, hh)
    twx = tiger["wx_c"] if tier == "coarse" else (tiger["wx_m"] if tier == "mid" else tiger["wx"])
    twy = tiger["wy_c"] if tier == "coarse" else (tiger["wy_m"] if tier == "mid" else tiger["wy"])
    twt = tiger["wt_c"] if tier == "coarse" else (tiger["wt_m"] if tier == "mid" else tiger["wt"])
    dx = twx - cx
    dy = twy - cy
    inb = (np.abs(dx) <= rad) & (np.abs(dy) <= rad)
    if inb.sum() < 20:
        return 150.0, 0.0, 0, 0.0
    lx = (c * dx[inb] - sn * dy[inb]) / s
    ly = (sn * dx[inb] + c * dy[inb]) / s
    # small image coords (y-down!)
    res = sh_data["res"]
    dw, dh = sh_data["dw"], sh_data["dh"]
    px = (lx / res + dw * 0.5).astype(np.int32)
    py = (-ly / res + dh * 0.5).astype(np.int32)
    ok = (px >= 0) & (px < dw) & (py >= 0) & (py < dh)
    n_ok = int(ok.sum())
    if n_ok < 20:
        return 150.0, 0.0, n_ok, 0.0
    d = sh_data["dt_m"][py[ok], px[ok]]
    wt = twt[inb][ok]
    wt_sum = float(np.sum(wt))
    mean_d = float(np.sum(d * wt) / wt_sum)
    hit = float(np.sum((d <= 30.0) * wt) / wt_sum)
    # Maximize weighted Gaussian inlier SUM (cannot cheat by sliding off town edge to drop n!)
    # Returned as negative pseudo-distance via global normalization in callers (return mean_d, hit, n, gsum).
    gsum = float(np.sum(wt * np.exp(-0.5 * (d / 25.0) ** 2)))
    return mean_d, hit, n_ok, gsum


def _make_transform(sh_data, cx, cy, s, th_deg):
    """Return exact 2D similarity mapping full-image (px, py) -> UTM (x, y)."""
    c, sn = np.cos(np.radians(th_deg)), np.sin(np.radians(th_deg))
    R = np.array([[c, -sn], [sn, c]])
    ox, oy = sh_data["ox"], sh_data["oy"]
    Wf, Hf = sh_data["Wf"], sh_data["Hf"]
    mpp = sh_data["m_per_px"]
    # center in full-image px: (ox + Wf/2, oy + Hf/2) -> (cx, cy)
    # local y-up meters relative to center: ((px - ox) - Wf/2)*mpp*s, (Hf/2 - (py - oy))*mpp*s
    return {
        "center_utm": [round(float(cx), 2), round(float(cy), 2)],
        "scale": round(float(s), 5),
        "theta_deg": round(float(th_deg), 3),
        "R": R.tolist(),
        "ox": ox, "oy": oy, "Wf": Wf, "Hf": Hf,
        "m_per_px": mpp,
        "scale_ft_per_in": round(float(C.scale_ft_per_in(sh_data["sheet"]) * s), 1),
    }


def _px_to_utm(pts_px, tr):
    a = np.asarray(pts_px, float).reshape(-1, 2)
    mpp = tr["m_per_px"] * tr["scale"]
    lx = ((a[:, 0] - tr["ox"]) - tr["Wf"] * 0.5) * mpp
    ly = (tr["Hf"] * 0.5 - (a[:, 1] - tr["oy"])) * mpp
    R = np.asarray(tr["R"])
    return (R @ np.column_stack([lx, ly]).T).T + np.asarray(tr["center_utm"])


def fit_global_grid(sheets_data, tiger):
    """Coarse global similarity for the 14-sheet grid (1"=500' nominal) over TIGER."""
    cou = tiger["cou"]
    cou_c = np.array(cou.centroid.coords[0])
    cw = float(np.median([sheets_data[s]["face_w_m"] for s in C.BASE_SHEETS]))
    ch = float(np.median([sheets_data[s]["face_h_m"] for s in C.BASE_SHEETS]))
    # Compute grid nominal centers relative to geometric center
    raw_c = {}
    for s in C.BASE_SHEETS:
        col, row = L.col_row(s)
        raw_c[s] = np.array([col * cw, row * ch])
    g0 = np.mean(list(raw_c.values()), axis=0)
    # Center vertically using rows 0..5 midpoint (south tip to north edge)
    ymin = min(v[1] for v in raw_c.values())
    ymax = max(v[1] for v in raw_c.values())
    xmin = min(v[0] for v in raw_c.values())
    xmax = max(v[0] for v in raw_c.values())
    g0 = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5])

    # Evaluate using 4 well-distributed anchor sheets for speed
    anchors = ["1", "6", "9", "12"]

    def grid_score(cx0, cy0, sl, sp, th, tier="coarse"):
        c, sn = np.cos(np.radians(th)), np.sin(np.radians(th))
        R = np.array([[c, -sn], [sn, c]])
        tot = 0.0
        for s in anchors:
            sc = R @ ((raw_c[s] - g0) * sl) + np.array([cx0, cy0])
            _, _, n, gsum = _eval_sheet(sheets_data[s], tiger, sc[0], sc[1], sp, th, tier=tier)
            if n > 20:
                tot += gsum
        return -tot  # minimize negative Gaussian hit sum!

    best = (0.0,)
    # Sweep global rotation across [-2.5, +1.0] deg and keep parcel scale centered at nominal 1.000
    for th in np.arange(-2.5, 1.1, 0.5):
        for sl in [0.88, 0.94, 1.00]:
            for dx in range(-1000, 1001, 500):
                for dy in range(-1000, 1001, 500):
                    sc = grid_score(cou_c[0] + dx, cou_c[1] + dy, sl, 1.0, th, tier="coarse")
                    if sc < best[0]:
                        best = (sc, cou_c[0] + dx, cou_c[1] + dy, sl, 1.0, th)

    _, bcx, bcy, bsl, bsp, bth = best
    print(f"  coarse grid: -gsum={best[0]:.1f} sl={bsl:.3f} th={bth:.1f}deg center=({bcx:.0f},{bcy:.0f})", flush=True)
    # Fine grid refine
    best = (0.0,)
    for th in np.arange(bth - 1.0, bth + 1.1, 0.5):
        for sl in np.arange(max(0.82, bsl - 0.04), min(1.05, bsl + 0.041), 0.02):
            for sp in [0.985, 1.00, 1.015]:
                for dx in range(-300, 301, 150):
                    for dy in range(-300, 301, 150):
                        sc = grid_score(bcx + dx, bcy + dy, sl, sp, th, tier="mid")
                        if sc < best[0]:
                            best = (sc, bcx + dx, bcy + dy, sl, sp, th)

    _, gcx, gcy, gsl, gsp, gth = best
    c, sn = np.cos(np.radians(gth)), np.sin(np.radians(gth))
    R = np.array([[c, -sn], [sn, c]])
    priors = {s: (R @ ((raw_c[s] - g0) * gsl) + np.array([gcx, gcy])) for s in C.BASE_SHEETS}
    print(f"GLOBAL GRID FIT: -gsum={best[0]:.1f}  sl={gsl:.3f}  sp={gsp:.3f}  th={gth:.1f}deg  "
          f"center=({gcx:.0f},{gcy:.0f})", flush=True)
    return priors, gsl, gsp, gth, cw, ch


def refine_sheet(sh_data, tiger, prior_xy, g_sp, g_th):
    """Coarse-to-fine bounded per-sheet similarity fit maximizing Gaussian inlier
    SUM (cannot cheat by sliding off the edge of town to shed TIGER points!)."""
    px0, py0 = float(prior_xy[0]), float(prior_xy[1])
    best = (-1e12, 999.0, px0, py0, g_sp, g_th, 0.0, 0)

    def obj(cx, cy, s, th, tier="coarse"):
        md, hr, n, gsum = _eval_sheet(sh_data, tiger, cx, cy, s, th, tier=tier)
        # Gentle prior toward global grid (prevents sparse sheets drifting off-grid!)
        pen = 0.03 * abs(th - g_th) + 1.5 * abs(s - g_sp) + 0.00015 * np.hypot(cx - px0, cy - py0)
        return gsum * (1.0 - min(0.25, pen)), md, hr, n

    # Coarse search (+-900m, step 150m)
    for th in np.arange(g_th - 2.0, g_th + 2.1, 1.0):
        for s in [max(0.975, g_sp - 0.02), g_sp, min(1.025, g_sp + 0.02)]:
            for dx in range(-900, 901, 150):
                for dy in range(-900, 901, 150):
                    val, md, hr, n = obj(px0 + dx, py0 + dy, s, th, tier="coarse")
                    if val > best[0]:
                        best = (val, md, px0 + dx, py0 + dy, s, th, hr, n)

    # Medium search (+-160m, step 40m)
    _, _, bcx, bcy, bs, bth, _, _ = best
    best = (-1e12, 999.0, bcx, bcy, bs, bth, 0.0, 0)
    for th in np.arange(bth - 1.2, bth + 1.3, 0.4):
        for s in np.arange(max(0.97, bs - 0.02), min(1.03, bs + 0.021), 0.01):
            for dx in range(-160, 161, 40):
                for dy in range(-160, 161, 40):
                    val, md, hr, n = obj(bcx + dx, bcy + dy, s, th, tier="mid")
                    if val > best[0]:
                        best = (val, md, bcx + dx, bcy + dy, s, th, hr, n)

    # Fine search (+-40m, step 10m) — full in-town road/rail/water cloud
    _, _, bcx, bcy, bs, bth, _, _ = best
    best = (-1e12, 999.0, bcx, bcy, bs, bth, 0.0, 0)
    for th in np.arange(bth - 0.4, bth + 0.41, 0.2):
        for s in np.arange(max(0.97, bs - 0.01), min(1.03, bs + 0.011), 0.005):
            for dx in range(-40, 41, 10):
                for dy in range(-40, 41, 10):
                    val, md, hr, n = obj(bcx + dx, bcy + dy, s, th, tier="full")
                    if val > best[0]:
                        best = (val, md, bcx + dx, bcy + dy, s, th, hr, n)

    _, md, cx, cy, s, th, hr, n = best
    tr = _make_transform(sh_data, cx, cy, s, th)
    tr["mean_d_m"] = round(md, 2)
    tr["hit_30m_pct"] = round(hr * 100, 1)
    tr["n_tiger_pts"] = int(n)
    print(f"  Sheet {sh_data['sheet']:>2}: mean_d={md:5.1f}m  hit@30m={hr*100:4.1f}%  "
          f"shift=({cx-px0:+5.0f},{cy-py0:+5.0f})m  scale={s:.3f}  th={th:+.2f}deg  n={n}", flush=True)
    return tr


def fit_map15_inset(sh12_data, tr12, sh15_data, tiger):
    """Register Map 15 (1"=200' inset) directly onto Map 12's UTM frame via
    blurred-ink template matching at 0.4x nominal ratio, then refine against
    Map 12 + TIGER (Lakeshore Dr & Androscoggin Lake shoreline)."""
    # Render Map 12 ink at 6 m/px (higher precision for lakeshore!)
    res_in = 6.0
    m12 = _sheet_ink_dt("12", res=res_in, cap_m=100.0)
    m15 = _sheet_ink_dt("15", res=res_in, cap_m=100.0)
    # Note: m15['m_per_px'] is already 200/300*0.3048 (0.4x of Map 12!)
    # Match m15's central ink onto m12 at several rotations relative to Map 12!
    h15, w15 = m15["small"].shape
    src_b = cv2.GaussianBlur(m12["small"].astype(np.float32), (7, 7), 1.8)
    best_tm = (-1.0, 0, 0, 0.0, 1.0)
    # Crop inner region of m15 (avoiding title block & legend & margins)
    y_a, y_b = int(0.14 * h15), int(0.84 * h15)
    x_a, x_b = int(0.12 * w15), int(0.88 * w15)
    tpl_raw = m15["small"][y_a:y_b, x_a:x_b].astype(np.float32)
    th_c, tw_c = tpl_raw.shape
    # M15 true scale vs nominal 1"=200' can reach ~+5.9% and rotation ~-3.9 deg!
    # Note: getRotationMatrix2D uses CCW positive angle matching UTM math coordinates
    # when mapping image (y-down) -> template rotated by +dth => pass +dth!
    for dth in np.arange(-6.0, 4.1, 1.0):
        for ds in [0.97, 1.00, 1.03, 1.06, 1.09]:
            M = cv2.getRotationMatrix2D((tw_c / 2, th_c / 2), dth, ds)
            tpl_r = cv2.warpAffine(tpl_raw, M, (tw_c, th_c))
            tpl_b = cv2.GaussianBlur(tpl_r, (7, 7), 1.8)
            if tpl_b.shape[0] >= src_b.shape[0] or tpl_b.shape[1] >= src_b.shape[1]:
                continue
            res_m = cv2.matchTemplate(src_b, tpl_b, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res_m)
            if mv > best_tm[0]:
                # center of template in m12 pixel coords
                cx_12 = ml[0] + tw_c / 2.0
                cy_12 = ml[1] + th_c / 2.0
                # offset of m15 center from template center
                ox_t = (w15 / 2.0) - (x_a + tw_c / 2.0)
                oy_t = (h15 / 2.0) - (y_a + th_c / 2.0)
                c, sn = np.cos(np.radians(dth)), np.sin(np.radians(dth))
                # note y-down image coords: rotate vector (ox_t, oy_t)
                m15_cx_12 = cx_12 + ds * (c * ox_t + sn * oy_t)
                m15_cy_12 = cy_12 + ds * (-sn * ox_t + c * oy_t)
                best_tm = (mv, m15_cx_12, m15_cy_12, dth, ds)

    corr, m15_cx_12, m15_cy_12, dth, ds = best_tm
    # Convert m15 center from m12 small-px to full m12 px -> UTM
    px12_full = m12["ox"] + (m15_cx_12 / m12["dw"]) * m12["Wf"]
    py12_full = m12["oy"] + (m15_cy_12 / m12["dh"]) * m12["Hf"]
    c15_utm = _px_to_utm([[px12_full, py12_full]], tr12)[0]
    s15_init = tr12["scale"] * ds
    th15_init = tr12["theta_deg"] + dth
    print(f"  Map 15 template->Map 12: corr={corr:.3f}  init UTM=({c15_utm[0]:.0f},{c15_utm[1]:.0f})  "
          f"s={s15_init:.3f}  th={th15_init:+.2f}deg", flush=True)

    # Fine-refine Map 15 directly against TIGER Lakeshore Dr + Androscoggin Lake shoreline (within 200m)!
    # Use high-res 6 m/px dt_m for Map 15!
    best = (999.0, c15_utm[0], c15_utm[1], s15_init, th15_init, 0.0, 0)
    for th in np.arange(th15_init - 4.0, th15_init + 4.1, 0.5):
        for s in np.arange(s15_init - 0.05, s15_init + 0.061, 0.015):
            for dx in range(-120, 121, 30):
                for dy in range(-120, 121, 30):
                    md, hr, n, gsum = _eval_sheet(m15, tiger, c15_utm[0] + dx, c15_utm[1] + dy, s, th)
                    val = md + 0.01 * np.hypot(dx, dy) + 3.0 * abs(th - th15_init)
                    if val < best[0]:
                        best = (val, c15_utm[0] + dx, c15_utm[1] + dy, s, th, hr, n)
    _, cx, cy, s, th, hr, n = best
    # Evaluate pure md
    md, hr, n, _ = _eval_sheet(m15, tiger, cx, cy, s, th)
    # Fine 10m pass
    best2 = (md, cx, cy, s, th, hr, n)
    for th2 in np.arange(th - 0.6, th + 0.61, 0.2):
        for s2 in np.arange(s - 0.012, s + 0.013, 0.006):
            for dx in range(-30, 31, 10):
                for dy in range(-30, 31, 10):
                    md2, hr2, n2, _ = _eval_sheet(m15, tiger, cx + dx, cy + dy, s2, th2)
                    if md2 < best2[0]:
                        best2 = (md2, cx + dx, cy + dy, s2, th2, hr2, n2)
    md, cx, cy, s, th, hr, n = best2
    tr15 = _make_transform(sh15_data, cx, cy, s, th)
    tr15["mean_d_m"] = round(md, 2)
    tr15["hit_30m_pct"] = round(hr * 100, 1)
    tr15["n_tiger_pts"] = int(n)
    tr15["is_inset_of"] = "12"
    tr15["template_corr"] = round(float(corr), 3)
    print(f"  Sheet 15 (INSET->12): mean_d={md:5.1f}m  hit@30m={hr*100:4.1f}%  "
          f"center=({cx:.0f},{cy:.0f})  scale={s:.3f} (1\"={tr15['scale_ft_per_in']}ft)  th={th:+.2f}deg  n={n}", flush=True)
    return tr15


def render_qa(sheets_data, transforms, tiger):
    """Draw all 15 sheets' ink overlaid on TIGER roads (red), RR (purple), water (blue), boundary (green)."""
    x0, y0, x1, y1, res, W, H = tiger["grid"]
    im = np.full((H, W, 3), 255, np.uint8)
    # Paint water fill lightly
    wat = tiger["wat"]
    if not wat.is_empty:
        for pg in ([wat] if wat.geom_type == "Polygon" else wat.geoms):
            a = np.asarray(pg.exterior.coords, float)[:, :2]
            pts = np.column_stack([(a[:, 0] - x0) / res, (y1 - a[:, 1]) / res]).astype(np.int32)
            cv2.fillPoly(im, [pts], (242, 226, 200))

    # Paint sheet ink in dark gray (Map 15 in dark teal!)
    for s, tr in transforms.items():
        sd = sheets_data[s]
        ys, xs = np.where(sd["small"] > 0)
        # Convert small px -> full px -> UTM -> TIGER grid px
        fx = sd["ox"] + (xs / sd["dw"]) * sd["Wf"]
        fy = sd["oy"] + (ys / sd["dh"]) * sd["Hf"]
        utm = _px_to_utm(np.column_stack([fx, fy]), tr)
        gx = ((utm[:, 0] - x0) / res).astype(np.int32)
        gy = ((y1 - utm[:, 1]) / res).astype(np.int32)
        ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        if s == "15":
            im[gy[ok], gx[ok]] = (160, 110, 0)
        else:
            im[gy[ok], gx[ok]] = (165, 165, 165)

    # Overlay TIGER linear features crisply on top
    im[tiger["ref_road"] > 0] = (0, 0, 220)   # red roads
    im[tiger["ref_rr"] > 0] = (180, 0, 160)   # purple RR
    im[tiger["ref_bnd"] > 0] = (0, 150, 0)    # green boundary
    im[tiger["ref_wat"] > 0] = (200, 100, 0)  # blue water edge

    # Label sheet centers
    for s, tr in transforms.items():
        cx, cy = tr["center_utm"]
        gx = int((cx - x0) / res)
        gy = int((y1 - cy) / res)
        col = (140, 80, 0) if s == "15" else (20, 20, 20)
        cv2.putText(im, s, (gx - 15, gy + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 5)
        cv2.putText(im, s, (gx - 15, gy + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 2)

    cv2.imwrite(os.path.join(C.QA_DIR, "georef_fit.png"), im)
    print(f"Wrote {os.path.join(C.QA_DIR, 'georef_fit.png')}", flush=True)


def main():
    print("Loading TIGER reference (roads, RR, boundary, water)...", flush=True)
    tiger = _load_tiger_ref()
    print("Loading downsampled ink maps for sheets 1..15...", flush=True)
    sheets_data = {s: _sheet_ink_dt(s) for s in C.SHEETS}

    priors, gsl, gsp, gth, cw, ch = fit_global_grid(sheets_data, tiger)

    # Fine-refine: restrict TIGER features to cousub+150m AND keep scale near 1.000
    # (prevents outer-town roads from pulling west-column sheets M02/M05/M08/M11 off the river!).
    from shapely.prepared import prep
    from shapely.geometry import Point as ShpPoint
    pc = prep(tiger["cou"].buffer(150.0))
    keep = np.array([pc.contains(ShpPoint(x, y)) for x, y in zip(tiger["wx"], tiger["wy"])], dtype=bool)
    tiger_in = dict(tiger)
    tiger_in["wx"], tiger_in["wy"], tiger_in["wt"] = tiger["wx"][keep], tiger["wy"][keep], tiger["wt"][keep]
    tiger_in["wx_c"], tiger_in["wy_c"], tiger_in["wt_c"] = tiger_in["wx"][::5], tiger_in["wy"][::5], tiger_in["wt"][::5]
    tiger_in["wx_m"], tiger_in["wy_m"], tiger_in["wt_m"] = tiger_in["wx"][::2], tiger_in["wy"][::2], tiger_in["wt"][::2]
    gsp_use = 1.000 if abs(gsp - 1.0) > 0.015 else gsp

    transforms = {}
    for s in C.BASE_SHEETS:
        transforms[s] = refine_sheet(sheets_data[s], tiger_in, priors[s], gsp_use, gth)

    # Pass 2 (ZERO hardcoding!): fit the affine sheet grid (col, row) -> (cx, cy) from
    # the top high-confidence locked sheets (hit@30m >= 68% & mean_d <= 36m), then
    # re-refine every remaining sheet tightly (±350 m) around its true grid prediction
    # so edge sheets (M01..M05, M07, M08, M10, M14) never jump to neighboring roads!
    locked = [s for s in C.BASE_SHEETS if transforms[s]["hit_30m_pct"] >= 68.0 and transforms[s]["mean_d_m"] <= 36.0]
    if len(locked) >= 4:
        A_g = np.array([[L.col_row(s)[0], L.col_row(s)[1], 1.0] for s in locked])
        B_g = np.array([transforms[s]["center_utm"] for s in locked])
        coef, _, _, _ = np.linalg.lstsq(A_g, B_g, rcond=None)
        med_th = float(np.median([transforms[s]["theta_deg"] for s in locked]))
        med_s = float(np.median([transforms[s]["scale"] for s in locked]))
        print(f"Pass 2 grid lock from {locked}: med_th={med_th:+.2f}deg med_s={med_s:.3f}", flush=True)
        for s in C.BASE_SHEETS:
            c_s, r_s = L.col_row(s)
            pred = np.array([c_s, r_s, 1.0]) @ coef
            cur_d = float(np.hypot(*(np.array(transforms[s]["center_utm"]) - pred)))
            if s not in locked or cur_d > 150.0:
                px0, py0 = float(pred[0]), float(pred[1])
                best = (-1e12, 999.0, px0, py0, med_s, med_th, 0.0, 0)
                for th in np.arange(med_th - 1.2, med_th + 1.21, 0.4):
                    for sc_ in [max(0.98, med_s - 0.015), med_s, min(1.02, med_s + 0.015)]:
                        for dx in range(-360, 361, 60):
                            for dy in range(-360, 361, 60):
                                md, hr, n, gsum = _eval_sheet(sheets_data[s], tiger_in, px0 + dx, py0 + dy, sc_, th, tier="mid")
                                val = gsum * (1.0 - min(0.2, 0.03 * abs(th - med_th) + 1.5 * abs(sc_ - med_s) + 0.0002 * np.hypot(dx, dy)))
                                if val > best[0]:
                                    best = (val, md, px0 + dx, py0 + dy, sc_, th, hr, n)
                _, _, bcx, bcy, bs, bth, _, _ = best
                best = (-1e12, 999.0, bcx, bcy, bs, bth, 0.0, 0)
                for th in np.arange(bth - 0.4, bth + 0.41, 0.2):
                    for sc_ in np.arange(max(0.975, bs - 0.01), min(1.025, bs + 0.011), 0.005):
                        for dx in range(-60, 61, 15):
                            for dy in range(-60, 61, 15):
                                md, hr, n, gsum = _eval_sheet(sheets_data[s], tiger_in, bcx + dx, bcy + dy, sc_, th, tier="full")
                                val = gsum * (1.0 - min(0.2, 0.03 * abs(th - med_th) + 1.5 * abs(sc_ - med_s)))
                                if val > best[0]:
                                    best = (val, md, bcx + dx, bcy + dy, sc_, th, hr, n)
                _, md, cx, cy, sc_, th, hr, n = best
                tr = _make_transform(sheets_data[s], cx, cy, sc_, th)
                tr["mean_d_m"] = round(md, 2)
                tr["hit_30m_pct"] = round(hr * 100, 1)
                tr["n_tiger_pts"] = int(n)
                transforms[s] = tr
                print(f"  PASS2 Sheet {s:>2}: mean_d={md:5.1f}m  hit@30m={hr*100:4.1f}%  d_pred=({cx-px0:+5.0f},{cy-py0:+5.0f})m  s={sc_:.3f}  th={th:+.2f}deg", flush=True)

    transforms["15"] = fit_map15_inset(sheets_data["12"], transforms["12"], sheets_data["15"], tiger_in)

    # Summary stats
    ds = [tr["mean_d_m"] for tr in transforms.values()]
    hrs = [tr["hit_30m_pct"] for tr in transforms.values()]
    out = {
        "method": "tiger_chamfer_per_sheet_plus_map15_inset",
        "global_scale_layout": round(float(gsl), 5),
        "global_scale_parcel": round(float(gsp), 5),
        "global_theta_deg": round(float(gth), 3),
        "scale_parcel": round(float(np.median([transforms[s]["scale"] for s in C.BASE_SHEETS])), 5),
        "scale_layout": round(float(gsl), 5),
        "scale_ft_per_in": round(float(np.median([transforms[s]["scale_ft_per_in"] for s in C.BASE_SHEETS])), 1),
        "theta_deg": round(float(np.median([transforms[s]["theta_deg"] for s in C.BASE_SHEETS])), 2),
        "cell_w_m": round(cw, 2),
        "cell_h_m": round(ch, 2),
        "mean_chamfer_m": round(float(np.mean(ds)), 1),
        "median_chamfer_m": round(float(np.median(ds)), 1),
        "mean_hit_30m_pct": round(float(np.mean(hrs)), 1),
        "centers_utm": {s: transforms[s]["center_utm"] for s in C.SHEETS},
        "sheets": transforms,
    }
    json.dump(out, open(os.path.join(C.GEOREF_DIR, "fit.json"), "w"), indent=2)
    render_qa(sheets_data, transforms, tiger)
    print(f"DONE georef: median chamfer={out['median_chamfer_m']}m, mean hit@30m={out['mean_hit_30m_pct']}%", flush=True)


if __name__ == "__main__":
    main()
