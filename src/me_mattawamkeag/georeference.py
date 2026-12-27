"""Stage 3: georeference all 27 Mattawamkeag sheets (Maps 1-17 urban 1"=100',
Maps 18-27 rural 1"=500') rigidly at fixed true scale against TIGER town boundary,
roads, railroads, and rivers/brooks in EPSG:26919.

Outputs:
  * data/mattawamkeag/work/georef.json
  * qa/mattawamkeag/georef_full.png
  * qa/mattawamkeag/georef_urban.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G
import tiger_control as T


def transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float,
                  theta_deg: float, e0: float, n0: float):
    """Rotate image coords (x right, y down) CCW by theta_deg around (cx_px, cy_px),
    scale to meters, and translate to UTM (e0, n0)."""
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float,
               e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


# Exact initial sheet centers in UTM 19N (EPSG:26919) derived from TIGER named streets,
# rivers, railroads, and town corners (north=5049647, east=560296, south=5038199, west=545992).
# North arrows constrain theta within ±1.5 deg (all 27 measured).
PRIOR_UTM: dict[str, tuple[float, float]] = {
    # Urban sheets (U-1 .. U-17, 1"=100', frame ~833 m x 652 m)
    "1":  (549900, 5038520),  # U-1: SW corner, Winn, US-2 + Maine Central RR
    "2":  (550150, 5039150),  # U-2: US-2 + MCRR
    "3":  (550250, 5039780),  # U-3: US-2 + Military Rd south of CP
    "4":  (550330, 5040320),  # U-4: Military Rd / Main St / Sunrise Village
    "5":  (550660, 5040340),  # U-5: Green Rd (550659,5040273) / Graham Rd / River Rd
    "6":  (550410, 5040680),  # U-6: Boyd St (550335,5040725) / Willow St / Depot St
    "7":  (550780, 5040880),  # U-7: Rt 157 / Old Medway Rd / River Rd jct east of village
    "8":  (551020, 5041450),  # U-8: Military Rd / US-2 NE of village
    "9":  (551350, 5042350),  # U-9: US-2 / Back Settlement Rd jct (551243,5042558)
    "10": (550090, 5041020),  # U-10: Indian Ave (550068,5040975) / Scott St / Nadeauville St
    "11": (549800, 5041550),  # U-11: Old Medway Rd / south of Hathaway
    "12": (549580, 5042150),  # U-12: Hathaway Rd (549702,5041923)
    "13": (549350, 5042780),  # U-13: Penobscot R + Rt 157
    "14": (549050, 5043380),  # U-14: Penobscot R islands + Rt 157
    "15": (548650, 5043950),  # U-15: Medway Rd + Penobscot R
    "16": (548370, 5044585),  # U-16: Jordan Mills Rd (548370,5044587)
    "17": (548020, 5045060),  # U-17: Memory Ln (548185,5045085) + Mattaseunk Strm
    # Rural sheets (R-1 .. R-10, 1"=500', frame ~4169 m x 3261 m)
    "18": (551450, 5040300),  # R-1: SW corner, Winn, Penobscot R, Mattawamkeag R
    "19": (554650, 5040750),  # R-2: S-center, Winn, CP RR, Mattawamkeag R
    "20": (558300, 5041600),  # R-3: SE corner, Webster/Kingman, Wilderness Park
    "21": (557550, 5044900),  # R-4: mid-E, Kingman, Whitten/Carlisle Brk, CP RR
    "22": (553650, 5043900),  # R-5: mid-center, Back Settlement Pond & Rd
    "23": (550650, 5043300),  # R-6: mid-W, Oak Rd (551201,5043569), Penobscot R
    "24": (548550, 5046350),  # R-7: NW corner, Lake Rd, Molunkus, Mattaseunk Strm
    "25": (550150, 5047000),  # R-8: N-center-W, Mattaseunk Strm + Bog Brook + Molunkus (adjoins R-7!)
    "26": (553200, 5047400),  # R-9: N-center-E, US-2, Pine Rd (553127,5048116)
    "27": (556700, 5048050),  # R-10: NE corner, Snake Brk (556295,5049139), Molunkus Strm
}

# Measured north-arrow angles for M4 and M10 (which sit slightly below the 42% search band in calibrate.py)
THETA_OVERRIDES: dict[str, float] = {
    "4": -8.35,
    "10": 1.51,
}


def _sheet_outer_points(parcels: list[dict], step_px: float = 90.0) -> np.ndarray:
    geoms = []
    for p in parcels:
        try:
            g = Polygon(p["rings"][0], p["rings"][1:])
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty and g.area > 0:
                geoms.append(g)
        except Exception:
            continue
    if not geoms:
        return np.zeros((0, 2), dtype=np.float64)
    u = unary_union([g.buffer(40.0) for g in geoms]).buffer(-40.0)
    polys = list(u.geoms) if isinstance(u, MultiPolygon) else ([u] if isinstance(u, Polygon) else [])
    pts = []
    for poly in polys:
        ring = poly.exterior
        L = ring.length
        n = max(16, int(L / step_px))
        for d in np.linspace(0, L, n, endpoint=False):
            pt = ring.interpolate(d)
            pts.append((pt.x, pt.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 8000) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((0, 2), dtype=np.float64)
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23019 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    return np.column_stack([
        x0 + (xs.astype(np.float64) + 0.5) * 4.0,
        y0 + (ys.astype(np.float64) + 0.5) * 4.0,
    ])


def _parcel_centroids_px(parcels: list[dict], fallback_cx: float, fallback_cy: float):
    if not parcels:
        return np.array([[fallback_cx, fallback_cy]]), np.array([1.0])
    pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    return pts, wts


def _refine_sheet(sheet: str, poly_data: dict, cal_sheet: dict, median_theta: float,
                  prior_en: tuple[float, float], ref: dict):
    origin_e, origin_n, res = ref["origin_e"], ref["origin_n"], ref["res"]
    dt_bdy, dt_rrh, bdy_mask = ref["dt_bdy"], ref["dt_rrh"], ref["bdy_mask"]
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    x0, y0, x1, y1 = neatline
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    na = cal_sheet.get("north_arrow")
    theta0 = THETA_OVERRIDES.get(
        sheet, float(na["rotate_ccw_deg_to_north_up"]) if na else median_theta
    )
    prior_e, prior_n = prior_en
    is_urban = (C.SHEETS[sheet]["kind"] == "urban")

    fcx, fcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    c_pts, c_wts = _parcel_centroids_px(parcels, fcx, fcy)
    cx, cy = float(fcx), float(fcy)
    line_pts = _sheet_line_points(sheet, neatline, max_pts=7000)
    outer_pts = _sheet_outer_points(parcels, step_px=120.0 if is_urban else 70.0)

    # Outer rural sheets rely on TIGER town boundary + rivers/rail/roads; urban locked tightly around street/river anchors
    if sheet in ("4", "5", "6", "7", "10", "16"):
        w_rrh, w_bdy, w_in = 0.85, 0.0, 0.15
        s1_r, s1_step, s1_dth, s1_dt = 100, 20, 0.8, 0.2
    elif is_urban:
        w_rrh, w_bdy, w_in = 0.85, 0.0, 0.15
        s1_r, s1_step, s1_dth, s1_dt = 240, 30, 1.0, 0.25
    elif sheet == "25":
        w_rrh, w_bdy, w_in = 0.55, 0.30, 0.15
        s1_r, s1_step, s1_dth, s1_dt = 450, 45, 1.0, 0.25
    else:
        w_rrh, w_bdy, w_in = 0.55, 0.30, 0.15
        s1_r, s1_step, s1_dth, s1_dt = 650, 65, 1.5, 0.5

    def score_pose(th, e0, n0, sr, sb):
        le, ln = transform_pts(line_pts, cx, cy, scale_m, th, e0, n0)
        dr = _sample_dt(dt_rrh, origin_e, origin_n, res, le, ln)
        rs = float(np.mean(np.exp(-((dr / sr) ** 2)))) if len(dr) else 0.0
        bs = 0.0
        if w_bdy > 0 and len(outer_pts) > 0:
            oe, on = transform_pts(outer_pts, cx, cy, scale_m, th, e0, n0)
            db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
            bs = float(np.mean(np.exp(-((db / sb) ** 2))))
        ce, cn = transform_pts(c_pts, cx, cy, scale_m, th, e0, n0)
        H, W = bdy_mask.shape
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        itf = float(c_wts[inside].sum() / c_wts.sum())
        return w_rrh * rs + w_bdy * bs + w_in * itf, rs, bs, itf

    best_th, best_e, best_n = theta0, prior_e, prior_n
    best_sc, rs, bs, itf = score_pose(best_th, best_e, best_n, 70.0, 60.0)
    for dth in np.arange(-s1_dth, s1_dth + 0.01, s1_dt):
        th = theta0 + float(dth)
        for de in range(-s1_r, s1_r + 1, s1_step):
            for dn in range(-s1_r, s1_r + 1, s1_step):
                sc, r1, b1, i1 = score_pose(th, prior_e + de, prior_n + dn, 70.0, 60.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, prior_e + float(de), prior_n + float(dn)

    # Stage 2: medium
    t_m, e_m, n_m = best_th, best_e, best_n
    best_sc, rs, bs, itf = score_pose(t_m, e_m, n_m, 28.0, 24.0)
    for dth in np.arange(-1.2, 1.21, 0.3):
        th = t_m + float(dth)
        for de in range(-180, 181, 20):
            for dn in range(-180, 181, 20):
                sc, r1, b1, i1 = score_pose(th, e_m + de, n_m + dn, 28.0, 24.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_m + float(de), n_m + float(dn)

    # Stage 3: fine
    t_f, e_f, n_f = best_th, best_e, best_n
    best_sc, rs, bs, itf = score_pose(t_f, e_f, n_f, 12.0, 10.0)
    for dth in np.arange(-0.4, 0.41, 0.08):
        th = t_f + float(dth)
        for de in range(-30, 31, 4):
            for dn in range(-30, 31, 4):
                sc, r1, b1, i1 = score_pose(th, e_f + de, n_f + dn, 12.0, 10.0)
                if sc > best_sc:
                    best_sc, rs, bs, itf = sc, r1, b1, i1
                    best_th, best_e, best_n = th, e_f + float(de), n_f + float(dn)

    le, ln = transform_pts(line_pts, cx, cy, scale_m, best_th, best_e, best_n)
    dr = _sample_dt(dt_rrh, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 40.0]
    bdy_med = None
    if len(outer_pts) > 0:
        oe, on = transform_pts(outer_pts, cx, cy, scale_m, best_th, best_e, best_n)
        db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
        db_in = db[db < 40.0]
        if len(db_in):
            bdy_med = round(float(np.median(db_in)), 2)

    rec = {
        "sheet": sheet,
        "code": C.SHEETS[sheet]["code"],
        "kind": C.SHEETS[sheet]["kind"],
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": scale_m,
        "px_per_ft": poly_data["px_per_ft"],
        "theta_ccw_deg": round(best_th, 4),
        "theta0_deg": round(theta0, 4),
        "e0": round(best_e, 2),
        "n0": round(best_n, 2),
        "shift_from_prior_m": [round(best_e - prior_e, 1), round(best_n - prior_n, 1)],
        "score": round(best_sc, 4),
        "rrh_score": round(rs, 4),
        "bdy_score": round(bs, 4),
        "in_town_frac": round(itf, 4),
        "rrh_inlier_med_m": round(float(np.median(dr_in)), 2) if len(dr_in) else None,
        "bdy_inlier_med_m": bdy_med,
    }
    print(
        f"map_{sheet:>2s} ({rec['code']:>4s}): dth={best_th - theta0:+.2f}° (th={best_th:.2f}°) "
        f"shift=({best_e - prior_e:+.0f},{best_n - prior_n:+.0f})m "
        f"sc={best_sc:.3f} (rrh={rs:.3f} bdy={bs:.3f} in={itf:.3f}) "
        f"med_rrh={rec['rrh_inlier_med_m']}m med_bdy={rec['bdy_inlier_med_m']}m",
        flush=True,
    )
    return rec


def render_qa_overlays(georef: dict):
    cousub = G.load_cousub_utm()
    roads = G.load_edges_utm("road")
    rails = G.load_edges_utm("rail")
    hydro = G.load_edges_utm("hydro")

    def draw(bounds, out_path, sheets_to_draw, width=2200):
        minx, miny, maxx, maxy = bounds
        sc = width / (maxx - minx)
        height = int(round((maxy - miny) * sc))
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        def to_px(xy):
            arr = np.asarray(xy, dtype=np.float64)
            px = np.round((arr[:, 0] - minx) * sc).astype(np.int32)
            py = np.round((maxy - arr[:, 1]) * sc).astype(np.int32)
            return np.column_stack([px, py])

        rng = np.random.default_rng(7)
        for s in sheets_to_draw:
            if s not in georef:
                continue
            data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
            tr = georef[s]
            color = tuple(int(c) for c in rng.integers(140, 235, size=3))
            if C.SHEETS[s]["kind"] == "urban":
                color = (120, 220, 250)
            for p in data["parcels"]:
                e, n = transform_pts(np.asarray(p["rings"][0], float), tr["cx_px"], tr["cy_px"],
                                     tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                pts = to_px(np.column_stack([e, n]))
                cv2.fillPoly(canvas, [pts], color)
                for hr in p["rings"][1:]:
                    he, hn = transform_pts(np.asarray(hr, float), tr["cx_px"], tr["cy_px"],
                                           tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                    cv2.fillPoly(canvas, [to_px(np.column_stack([he, hn]))], (255, 255, 255))
                cv2.polylines(canvas, [pts], True, (60, 60, 60), 1)

        for _, ln in roads:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (220, 40, 20), 2)
        for _, ln in rails:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (40, 40, 40), 2)
        for _, ln in hydro:
            for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                cv2.polylines(canvas, [to_px(part.coords)], False, (200, 140, 0), 2)
        cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)

        for s in sheets_to_draw:
            if s not in georef:
                continue
            tr = georef[s]
            p = to_px([[tr["e0"], tr["n0"]]])[0]
            lbl = C.SHEETS[s]["code"]
            cv2.putText(canvas, lbl, (int(p[0]) - 22, int(p[1]) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
            cv2.putText(canvas, lbl, (int(p[0]) - 22, int(p[1]) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, canvas)
        print(f"Saved {out_path} ({width}x{height})")

    minx, miny, maxx, maxy = cousub.bounds
    pad = 400.0
    draw((minx - pad, miny - pad, maxx + pad, maxy + pad),
         os.path.join(C.QA_DIR, "georef_full.png"), C.RURAL_SHEETS + C.URBAN_SHEETS, width=2200)
    # Urban strip zoom
    from pyproj import Transformer
    tf = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
    ue0, un0 = tf.transform(-68.387, 45.490)
    ue1, un1 = tf.transform(-68.330, 45.563)
    draw((ue0, un0, ue1, un1),
         os.path.join(C.QA_DIR, "georef_urban.png"), C.RURAL_SHEETS + C.URBAN_SHEETS, width=1800)


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    thetas = [v["north_arrow"]["rotate_ccw_deg_to_north_up"] for v in cal["sheets"].values() if v.get("north_arrow")]
    median_theta = float(np.median(thetas)) if thetas else 15.0
    print(f"Median north-arrow tilt: {median_theta:.2f}° ({len(thetas)}/{len(cal['sheets'])} detected)", flush=True)

    priors = dict(PRIOR_UTM)

    print("Building TIGER reference chamfer grid (2.5 m/px)...", flush=True)
    ref = T.build_reference_grid(resolution_m=2.5, pad_m=1500.0)
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or (C.RURAL_SHEETS + C.URBAN_SHEETS)
    georef = json.load(open(out_path)) if (args and os.path.exists(out_path)) else {}

    for s in sheets:
        poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, poly_data, cal["sheets"][s], median_theta, priors[s], ref)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa_overlays(georef)


if __name__ == "__main__":
    main()
