"""Georeference all 12 digitized Knox, ME tax maps into EPSG:26919 (UTM 19N).

All 12 Knox 2026 PDFs are Eastern Mapping Services QGIS/ArcGIS exports at exact
1 in = 400 ft (scale_pt_per_ft ~= 0.17999, north_arrow_cw_deg = 0.0).

Two-stage alignment per sheet:
  1. Address-matched rigid / constrained-similarity fit:
     Matches each sheet's 2026 commitment-book `situs_addr` values to Knox's 381
     Overture address points (`knox_addresses.geojson`) via normalized house-number
     + street-name keys. Initial rotation = 0.0 deg, initial scale = M_PER_FT / scale_pt_per_ft.
  2. Town-line + TIGER road/hydro chamfer matching:
     For sparse sheets (e.g. Map 01 with only 4 roll lots and few/no address matches),
     matches the sheet's purple town-line vectors (`purple_lines` in raw_polys.json)
     and parcel edges against TIGER boundary/road/hydro distance transforms, constrained
     to the expected map-index region and exact calibrated scale & rotation.

Outputs:
  * data/knox/work/georef.json
  * qa/knox/georef_full.png
"""
from __future__ import annotations
import json
import math
import os
import re
import cv2
import numpy as np
from shapely.geometry import LineString
import config as C
import geo_utils as G
from parse_tax_roll import canonical_map_lot, loose_lot_key


_STREET_TYPES = {
    "ROAD": "RD", "RD": "RD", "STREET": "ST", "ST": "ST", "LANE": "LN", "LN": "LN",
    "AVENUE": "AVE", "AVE": "AVE", "DRIVE": "DR", "DR": "DR", "WAY": "WAY",
    "COURT": "CT", "CT": "CT", "PLACE": "PL", "PL": "PL", "TRAIL": "TRL", "TRL": "TRL",
    "CIRCLE": "CIR", "CIR": "CIR", "EXT": "EXT", "EXTENSION": "EXT",
    "RDG": "RIDGE", "RIDGE": "RIDGE",
}
_DIRS = {
    "NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W",
    "NO": "N", "SO": "S", "N": "N", "S": "S", "E": "E", "W": "W",
}

# Approximate fractional (e, n) region per sheet from Map-Index.pdf (0=west/south, 1=east/north)
SHEET_REGION_FRAC = {
    "01": (0.45, 0.80, 0.00, 0.30),
    "02": (0.55, 0.98, 0.00, 0.35),
    "03": (0.35, 0.75, 0.05, 0.45),
    "04": (0.55, 0.98, 0.25, 0.60),
    "05": (0.20, 0.70, 0.20, 0.65),
    "06": (0.45, 0.95, 0.40, 0.75),
    "07": (0.00, 0.40, 0.40, 0.78),
    "08": (0.25, 0.70, 0.55, 0.95),
    "09": (0.50, 0.95, 0.55, 0.90),
    "10": (0.00, 0.45, 0.60, 1.00),
    "11": (0.25, 0.68, 0.70, 1.00),
    "12": (0.45, 0.95, 0.70, 1.00),
}


def norm_addr(s: str | None) -> tuple[str, str] | None:
    """Return (house_num, normalized_street_core) or None."""
    if not s:
        return None
    u = s.upper().replace(".", " ").replace(",", " ").replace("#", " ")
    u = re.sub(r"\s+", " ", u).strip()
    m = re.match(r"^(\d+)[A-Z]?\s+(.+)$", u)
    if not m:
        return None
    num = str(int(m.group(1)))
    toks = [t for t in m.group(2).split() if t not in ("APT", "UNIT", "LOT")]
    out = []
    for t in toks:
        t = _DIRS.get(t, t)
        t = _STREET_TYPES.get(t, t)
        out.append(t)
    while out and out[-1] in ("ME", "KNOX", "THORNDIKE", "BROOKS", "MORRILL", "MONTVILLE", "04986", "04921", "04915"):
        out.pop()
    if not out:
        return None
    return num, " ".join(out)


def addr_stem(street: str) -> str:
    toks = street.split()
    while len(toks) > 1 and toks[-1] in ("RD", "ST", "LN", "AVE", "DR", "WAY", "CT", "PL", "TRL", "CIR", "EXT", "N", "S", "E", "W"):
        toks.pop()
    return " ".join(toks)


def transform_pts(xy_pt: np.ndarray, cx: float, cy: float, scale_m: float, theta_ccw_deg: float, e0: float, n0: float):
    """Map PDF visual pt coords (x right, y down) -> UTM (e, n) meters."""
    th = math.radians(theta_ccw_deg)
    ct, st = math.cos(th), math.sin(th)
    xr = (xy_pt[:, 0] - cx) * scale_m
    yr = (cy - xy_pt[:, 1]) * scale_m
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def build_address_index():
    exact = {}
    stem = {}
    for props, geom in G.load_addresses_utm():
        raw = props.get("synthetic_parceladdr") or f"{props.get('house_number') or ''} {props.get('road') or ''}".strip()
        na = norm_addr(raw)
        if not na:
            continue
        num, st = na
        pt = (geom.x, geom.y)
        exact.setdefault((num, st), []).append(pt)
        stem.setdefault((num, addr_stem(st)), []).append(pt)
    exact_u = {k: (float(np.mean([p[0] for p in v])), float(np.mean([p[1] for p in v]))) for k, v in exact.items() if len(v) <= 2}
    stem_u = {k: (float(np.mean([p[0] for p in v])), float(np.mean([p[1] for p in v]))) for k, v in stem.items() if len(v) == 1}
    return exact_u, stem_u


def build_roll_index():
    roll = json.load(open(C.TAX_ROLL_JSON))
    exact = {}
    loose = {}
    for r in roll["records"]:
        for ml in r.get("map_lots", []):
            entry = {**r, "_unit": ml.get("unit")}
            exact.setdefault(ml["canonical_key"], []).append(entry)
            loose.setdefault(ml["loose_key"], []).append(entry)

    def sk(rec):
        return (1 if rec.get("_unit") else 0, 0 if (rec.get("land_value") or 0) > 0 else 1, -(rec.get("total_value") or 0), rec["account"])

    for d in (exact, loose):
        for k in d:
            d[k].sort(key=sk)
    return exact, loose


def match_sheet_gcps(sheet: str, data: dict, roll_ex: dict, roll_lo: dict, addr_ex: dict, addr_st: dict):
    """Collect (src_pt_xy, dst_utm_en, label, situs, poly_est_m2) GCP candidates."""
    mnum = data["map_num"]
    gcps = []
    by_lot = {}
    for p in data["parcels"]:
        lot = p.get("lot")
        if not lot or p.get("extra"):
            continue
        rm = str(p["ref_map"]) if p.get("ref_map") else mnum
        if p.get("part_of"):
            continue
        by_lot.setdefault((rm, lot), []).append(p)

    for (rm, lot), plist in by_lot.items():
        p = max(plist, key=lambda x: x["pt_area"]) if len(plist) > 1 else plist[0]
        ck = canonical_map_lot(rm, lot)
        lk = loose_lot_key(rm, lot)
        recs = roll_ex.get(ck) or roll_lo.get(lk) or []
        if not recs:
            continue
        hit_pt = None
        hit_situs = None
        for rec in recs:
            situs = rec.get("situs_addr")
            na = norm_addr(situs)
            if not na:
                continue
            num, st = na
            pt = addr_ex.get((num, st)) or addr_st.get((num, addr_stem(st)))
            if pt is not None:
                hit_pt = pt
                hit_situs = situs
                break
        if hit_pt is not None:
            gcps.append((p["rep_pt"], hit_pt, f"{rm}-{lot}", hit_situs, p["pt_area"]))
    return gcps


def fit_rigid_ransac(gcps: list, cx: float, cy: float, init_scale_m: float, init_theta_deg: float,
                     allow_theta_delta: float = 4.0, allow_scale_frac: float = 0.02,
                     theta_search: tuple[float, float, float] | None = None):
    src = np.array([g[0] for g in gcps], dtype=np.float64)
    dst = np.array([g[1] for g in gcps], dtype=np.float64)
    areas = np.array([g[4] for g in gcps], dtype=np.float64)
    radii_m = np.sqrt(areas / math.pi) * init_scale_m
    wts = 1.0 / np.maximum(20.0, radii_m)
    med_rad = float(np.median(radii_m))
    tol = max(22.0, min(140.0, med_rad * 1.1))

    xr = (src[:, 0] - cx) * init_scale_m
    yr = (cy - src[:, 1]) * init_scale_m
    theta_candidates = [init_theta_deg]
    if theta_search is not None:
        lo, hi, step = theta_search
        theta_candidates = list(np.arange(lo, hi + 1e-6, step))
    best_cnt = -1.0
    best_th = init_theta_deg
    best_t = (0.0, 0.0)
    for th_try in theta_candidates:
        thr = math.radians(th_try)
        ct, st = math.cos(thr), math.sin(thr)
        de = dst[:, 0] - (ct * xr - st * yr)
        dn = dst[:, 1] - (st * xr + ct * yr)
        for i in range(len(gcps)):
            te, tn = de[i], dn[i]
            d = np.hypot(de - te, dn - tn)
            sc_v = float(np.sum(wts * np.exp(-((d / tol) ** 2))))
            if sc_v > best_cnt:
                best_cnt = sc_v
                best_th = float(th_try)
                best_t = (float(te), float(tn))
    init_theta_deg_fit = best_th

    def solve_sim(mask, weights, fix_scale=False, fix_theta=False):
        s_pt = src[mask]
        d_pt = dst[mask]
        w = weights[mask]
        w = w / np.sum(w)
        sx = s_pt[:, 0] - cx
        sy = cy - s_pt[:, 1]
        smx, smy = np.sum(w * sx), np.sum(w * sy)
        dmx, dmy = np.sum(w * d_pt[:, 0]), np.sum(w * d_pt[:, 1])
        xs, ys = sx - smx, sy - smy
        xd, yd = d_pt[:, 0] - dmx, d_pt[:, 1] - dmy
        denom = np.sum(w * (xs * xs + ys * ys))
        if denom < 1e-6:
            return init_scale_m, init_theta_deg, best_t[0], best_t[1]
        a = np.sum(w * (xs * xd + ys * yd)) / denom
        b = np.sum(w * (xs * yd - ys * xd)) / denom
        sc = math.hypot(a, b)
        th = math.degrees(math.atan2(b, a))
        dth = (th - init_theta_deg + 180) % 360 - 180
        th = init_theta_deg if fix_theta else init_theta_deg + max(-allow_theta_delta, min(allow_theta_delta, dth))
        sc = init_scale_m if fix_scale else max(init_scale_m * (1 - allow_scale_frac), min(init_scale_m * (1 + allow_scale_frac), sc))
        tr = math.radians(th)
        ct2, st2 = math.cos(tr), math.sin(tr)
        e_bar = np.sum(w * (ct2 * sx * sc - st2 * sy * sc))
        n_bar = np.sum(w * (st2 * sx * sc + ct2 * sy * sc))
        return sc, th, dmx - e_bar, dmy - n_bar

    sc, th, e0, n0 = init_scale_m, init_theta_deg_fit, best_t[0], best_t[1]
    for _ in range(6):
        pe, pn = transform_pts(src, cx, cy, sc, th, e0, n0)
        res = np.hypot(dst[:, 0] - pe, dst[:, 1] - pn)
        eff_res = np.maximum(0.0, res - np.minimum(150.0, radii_m * 0.65))
        huber_k = max(25.0, float(np.median(res)) * 1.2)
        hw = wts * np.where(eff_res <= huber_k, 1.0, huber_k / np.maximum(1e-3, eff_res))
        mask = res <= max(250.0, np.percentile(res, 85) * 1.4)
        if mask.sum() < 4:
            mask = np.ones(len(gcps), dtype=bool)
        sc, th, e0, n0 = solve_sim(mask, hw, fix_scale=(len(gcps) < 8), fix_theta=(len(gcps) < 6))

    pe, pn = transform_pts(src, cx, cy, sc, th, e0, n0)
    res = np.hypot(dst[:, 0] - pe, dst[:, 1] - pn)
    tight_tol = np.maximum(60.0, radii_m * 1.2)
    return {
        "scale_m_per_pt": float(sc),
        "theta_ccw_deg": float(th),
        "e0": float(e0),
        "n0": float(n0),
        "cx_pt": float(cx),
        "cy_pt": float(cy),
        "n_gcps": len(gcps),
        "n_tight_inliers": int(np.sum(res <= tight_tol)),
        "median_res_m": round(float(np.median(res)), 1),
        "p75_res_m": round(float(np.percentile(res, 75)), 1),
        "max_res_m": round(float(np.max(res)), 1),
        "scale_ratio_vs_calib": round(float(sc / init_scale_m), 4),
        "theta_delta_deg": round(float((th - init_theta_deg + 180) % 360 - 180), 3),
        "method": "address_gcp_irls",
    }


def make_distance_transforms(res: float = 8.0, pad_m: float = 600.0):
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    ox, oy = minx - pad_m, maxy + pad_m
    W = int(math.ceil((maxx - minx + 2 * pad_m) / res))
    H = int(math.ceil((maxy - miny + 2 * pad_m) / res))

    def to_px(g):
        arr = np.asarray(g.coords, dtype=np.float64)
        c = np.round((arr[:, 0] - ox) / res).astype(np.int32)
        r = np.round((oy - arr[:, 1]) / res).astype(np.int32)
        return np.column_stack([c, r])

    road_img = np.zeros((H, W), dtype=np.uint8)
    for props, geom in G.load_edges_utm(None):
        if props.get("roadflg") == "Y" or props.get("railflg") == "Y" or props.get("hydroflg") == "Y":
            geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
            for ls in geoms:
                if isinstance(ls, LineString):
                    cv2.polylines(road_img, [to_px(ls)], False, 255, 1)

    bdy_img = np.zeros((H, W), dtype=np.uint8)
    cv2.polylines(bdy_img, [np.column_stack([
        np.round((np.asarray(cousub.exterior.coords)[:, 0] - ox) / res).astype(np.int32),
        np.round((oy - np.asarray(cousub.exterior.coords)[:, 1]) / res).astype(np.int32),
    ])], True, 255, 1)

    dt_road = cv2.distanceTransform(255 - road_img, cv2.DIST_L2, 3) * res
    dt_bdy = cv2.distanceTransform(255 - bdy_img, cv2.DIST_L2, 3) * res
    return ox, oy, res, dt_road, dt_bdy, cousub


def _sample_segs(segs, step_pt=12.0):
    pts = []
    for seg in segs:
        for i in range(len(seg) - 1):
            a, b = seg[i], seg[i + 1]
            ln = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(ln / step_pt))
            for k in range(n):
                t = k / n
                pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return np.array(pts, dtype=np.float64) if pts else None


def fit_chamfer_sheet(sheet: str, data: dict, ox: float, oy: float, res: float, dt_road, dt_bdy, cousub):
    """Place a sparse sheet (e.g., Map 01) by chamfer-matching purple town lines and parcel edges."""
    cx, cy = 1296.0, 864.0
    sc = C.M_PER_FT / float(data["scale_pt_per_ft"])
    th = float(data["north_arrow_cw_deg"])

    rp = os.path.join(C.WORK_DIR, f"map_{sheet}.raw_polys.json")
    purple_pts = None
    blue_pts = None
    if os.path.exists(rp):
        rd = json.load(open(rp))
        purple_pts = _sample_segs(rd.get("purple_lines", []), step_pt=16.0)
        blue_pts = _sample_segs(rd.get("blue_lines", []), step_pt=16.0)
    edge_segs = [p["rings"][0] for p in data["parcels"]]
    edge_pts = _sample_segs(edge_segs, step_pt=18.0)

    minx, miny, maxx, maxy = cousub.bounds
    fx0, fx1, fy0, fy1 = SHEET_REGION_FRAC.get(sheet, (0.0, 1.0, 0.0, 1.0))
    H, W = dt_road.shape

    def score_pose(e0, n0, theta_try):
        tot = 0.0
        wt = 0.0
        if purple_pts is not None and len(purple_pts) >= 5:
            pe, pn = transform_pts(purple_pts, cx, cy, sc, theta_try, e0, n0)
            c = np.round((pe - ox) / res).astype(np.int32)
            r = np.round((oy - pn) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() < 0.7:
                return -1.0
            db = dt_bdy[r[ok], c[ok]]
            tot += 3.0 * float(np.mean(np.exp(-((db / 24.0) ** 2))))
            wt += 3.0
        if blue_pts is not None and len(blue_pts) >= 5:
            be, bn = transform_pts(blue_pts, cx, cy, sc, theta_try, e0, n0)
            c = np.round((be - ox) / res).astype(np.int32)
            r = np.round((oy - bn) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() >= 0.5:
                dr = dt_road[r[ok], c[ok]]
                tot += 1.0 * float(np.mean(np.exp(-((dr / 32.0) ** 2))))
                wt += 1.0
        if edge_pts is not None and len(edge_pts) >= 5:
            ee, en = transform_pts(edge_pts, cx, cy, sc, theta_try, e0, n0)
            c = np.round((ee - ox) / res).astype(np.int32)
            r = np.round((oy - en) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() < 0.6:
                return -1.0
            dmin = np.minimum(dt_road[r[ok], c[ok]], dt_bdy[r[ok], c[ok]])
            tot += 1.0 * float(np.mean(np.exp(-((dmin / 28.0) ** 2))))
            wt += 1.0
        return tot / wt if wt > 0 else -1.0

    best = (-1.0, (minx + maxx) / 2, (miny + maxy) / 2, th)
    e_lo, e_hi = minx + (maxx - minx) * fx0, minx + (maxx - minx) * fx1
    n_lo, n_hi = miny + (maxy - miny) * fy0, miny + (maxy - miny) * fy1
    # Check both ~0 deg and ~12.3 deg if sheet header wasn't rotated
    th_seeds = [th] if abs(th) > 2.0 else [0.0, 12.3]
    for th_seed in th_seeds:
        for e0 in np.linspace(e_lo, e_hi, 30):
            for n0 in np.linspace(n_lo, n_hi, 30):
                s = score_pose(e0, n0, th_seed)
                if s > best[0]:
                    best = (s, e0, n0, th_seed)
    _, be0, bn0, bth = best
    for de in np.linspace(-200, 200, 21):
        for dn in np.linspace(-200, 200, 21):
            for dth in (-1.5, -0.75, 0.0, 0.75, 1.5):
                s = score_pose(be0 + de, bn0 + dn, bth + dth)
                if s > best[0]:
                    best = (s, be0 + de, bn0 + dn, bth + dth)
    _, be0, bn0, bth = best
    for de in np.linspace(-30, 30, 19):
        for dn in np.linspace(-30, 30, 19):
            s = score_pose(be0 + de, bn0 + dn, bth)
            if s > best[0]:
                best = (s, be0 + de, bn0 + dn, bth)

    return {
        "scale_m_per_pt": float(sc),
        "theta_ccw_deg": float(best[3]),
        "e0": float(best[1]),
        "n0": float(best[2]),
        "cx_pt": cx,
        "cy_pt": cy,
        "chamfer_score": round(float(best[0]), 4),
        "method": "chamfer_townline_tiger",
    }


def render_overlay(georef: dict, all_data: dict, cousub, out_path: str, title="Knox ME - All 12 Maps vs TIGER + Addresses"):
    minx, miny, maxx, maxy = cousub.bounds
    pad = 350
    x0, y0, x1, y1 = minx - pad, miny - pad, maxx + pad, maxy + pad
    span = max(x1 - x0, y1 - y0)
    res = span / 1900.0
    W = int(math.ceil((x1 - x0) / res))
    H = int(math.ceil((y1 - y0) / res))
    canvas = np.full((H, W, 3), 250, dtype=np.uint8)

    def to_px_arr(arr_en):
        c = np.round((arr_en[:, 0] - x0) / res).astype(np.int32)
        r = np.round((y1 - arr_en[:, 1]) / res).astype(np.int32)
        return np.column_stack([c, r])

    cv2.polylines(canvas, [to_px_arr(np.asarray(cousub.exterior.coords))], True, (0, 0, 0), 3)
    for props, geom in G.load_edges_utm(None):
        geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
        col = (230, 170, 90) if props.get("hydroflg") == "Y" else ((90, 90, 90) if props.get("railflg") == "Y" else (180, 180, 220))
        thick = 2 if props.get("hydroflg") == "Y" else 1
        for ls in geoms:
            if isinstance(ls, LineString):
                cv2.polylines(canvas, [to_px_arr(np.asarray(ls.coords))], False, col, thick)

    palette = [
        (220, 100, 100), (100, 180, 100), (100, 120, 220),
        (220, 180, 80), (180, 100, 200), (80, 190, 190),
        (200, 130, 90), (120, 160, 80), (160, 120, 180),
        (0, 60, 230), (0, 140, 230), (0, 200, 230),
    ]
    overlay = canvas.copy()
    for idx, s in enumerate(C.ALL_SHEETS):
        tr = georef[s]
        col = palette[idx % len(palette)]
        for p in all_data[s]["parcels"]:
            arr = np.asarray(p["rings"][0], dtype=np.float64)
            e, n = transform_pts(arr, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            px = to_px_arr(np.column_stack([e, n]))
            cv2.fillPoly(overlay, [px], col)
            cv2.polylines(canvas, [px], True, tuple(max(0, c - 60) for c in col), 1)
    blended = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)

    for s in C.ALL_SHEETS:
        tr = georef[s]
        pts = np.array([p["rep_pt"] for p in all_data[s]["parcels"]], dtype=np.float64)
        e, n = transform_pts(pts, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        me, mn = float(np.median(e)), float(np.median(n))
        c, r = int(round((me - x0) / res)), int(round((y1 - mn) / res))
        if 0 <= c < W and 0 <= r < H:
            cv2.putText(blended, f"M{s}", (c - 16, r + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(blended, f"M{s}", (c - 16, r + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    for _, pt in G.load_addresses_utm():
        if x0 <= pt.x <= x1 and y0 <= pt.y <= y1:
            c, r = int(round((pt.x - x0) / res)), int(round((y1 - pt.y) / res))
            cv2.circle(blended, (c, r), 2, (0, 0, 180), -1)

    cv2.putText(blended, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)
    print(f"Wrote {out_path} ({W}x{H})")


def _clean_purple(segs):
    return [
        s for s in segs
        if not (min(s[0][0], s[1][0]) > 2280 and min(s[0][1], s[1][1]) > 1250)
        and math.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]) < 1500
    ]


def _make_feature_dts(res: float = 4.0, pad_m: float = 600.0):
    """Build separate town-boundary, hydro, and road+rail distance transforms in UTM 19N."""
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    ox, oy = minx - pad_m, maxy + pad_m
    W = int(math.ceil((maxx - minx + 2 * pad_m) / res))
    H = int(math.ceil((maxy - miny + 2 * pad_m) / res))

    def to_px(coords):
        arr = np.asarray(coords, dtype=np.float64)
        return np.column_stack([
            np.round((arr[:, 0] - ox) / res).astype(np.int32),
            np.round((oy - arr[:, 1]) / res).astype(np.int32),
        ])

    bdy_img = np.zeros((H, W), dtype=np.uint8)
    hydro_img = np.zeros((H, W), dtype=np.uint8)
    road_img = np.zeros((H, W), dtype=np.uint8)
    cv2.polylines(bdy_img, [to_px(cousub.exterior.coords)], True, 255, 1)
    for props, geom in G.load_edges_utm(None):
        geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
        for ls in geoms:
            if not isinstance(ls, LineString):
                continue
            if props.get("hydroflg") == "Y":
                cv2.polylines(hydro_img, [to_px(ls.coords)], False, 255, 1)
            if props.get("roadflg") == "Y" or props.get("railflg") == "Y":
                cv2.polylines(road_img, [to_px(ls.coords)], False, 255, 1)

    dt_bdy = cv2.distanceTransform(255 - bdy_img, cv2.DIST_L2, 3) * res
    dt_hydro = cv2.distanceTransform(255 - hydro_img, cv2.DIST_L2, 3) * res
    dt_road = cv2.distanceTransform(255 - road_img, cv2.DIST_L2, 3) * res
    return ox, oy, res, dt_bdy, dt_hydro, dt_road, cousub


def _polish_joint_dt(sheet: str, data: dict, tr: dict, ox: float, oy: float, res: float,
                     dt_bdy, dt_hydro, dt_road, search_range_m: float = 220.0):
    """Align translation (e0, n0) at locked (scale, theta) using clean purple townline,
    blue hydro streams/ponds, and parcel-edge-to-road proximity."""
    rp = os.path.join(C.WORK_DIR, f"map_{sheet}.raw_polys.json")
    rd = json.load(open(rp)) if os.path.exists(rp) else {}
    ppts = _sample_segs(_clean_purple(rd.get("purple_lines", [])), step_pt=14.0)
    bpts = _sample_segs(rd.get("blue_lines", []), step_pt=18.0)
    epts = _sample_segs([p["rings"][0] for p in data["parcels"]], step_pt=24.0)

    H, W = dt_bdy.shape
    cx, cy, sc, th = tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"]
    e0b, n0b = tr["e0"], tr["n0"]

    def score(e0, n0):
        tot = wt = 0.0
        if ppts is not None and len(ppts) >= 20:
            pe, pn = transform_pts(ppts, cx, cy, sc, th, e0, n0)
            c = np.round((pe - ox) / res).astype(np.int32)
            r = np.round((oy - pn) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() > 0.6:
                tot += 4.0 * float(np.mean(np.exp(-((dt_bdy[r[ok], c[ok]] / 16.0) ** 2))))
                wt += 4.0
        if bpts is not None and len(bpts) >= 20:
            be, bn = transform_pts(bpts, cx, cy, sc, th, e0, n0)
            c = np.round((be - ox) / res).astype(np.int32)
            r = np.round((oy - bn) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() > 0.5:
                tot += 1.5 * float(np.mean(np.exp(-((dt_hydro[r[ok], c[ok]] / 24.0) ** 2))))
                wt += 1.5
        if epts is not None and len(epts) >= 20:
            ee, en = transform_pts(epts, cx, cy, sc, th, e0, n0)
            c = np.round((ee - ox) / res).astype(np.int32)
            r = np.round((oy - en) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() > 0.5:
                tot += 1.0 * float(np.mean(np.exp(-((dt_road[r[ok], c[ok]] / 22.0) ** 2))))
                wt += 1.0
        return tot / wt if wt > 0 else -1.0

    step_n = 21 if search_range_m > 300 else 19
    best = (-1.0, 0.0, 0.0)
    for de in np.linspace(-search_range_m, search_range_m, step_n):
        for dn in np.linspace(-search_range_m, search_range_m, step_n):
            sv = score(e0b + de, n0b + dn)
            if sv > best[0]:
                best = (sv, float(de), float(dn))
    _, bde, bdn = best
    for de in np.linspace(bde - 30, bde + 30, 21):
        for dn in np.linspace(bdn - 30, bdn + 30, 21):
            sv = score(e0b + de, n0b + dn)
            if sv > best[0]:
                best = (sv, float(de), float(dn))

    e0f, n0f = e0b + best[1], n0b + best[2]
    bmed = hmed = None
    if ppts is not None and len(ppts) >= 20:
        pe, pn = transform_pts(ppts, cx, cy, sc, th, e0f, n0f)
        c = np.round((pe - ox) / res).astype(np.int32)
        r = np.round((oy - pn) / res).astype(np.int32)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        if ok.any():
            bmed = round(float(np.median(dt_bdy[r[ok], c[ok]])), 1)
    if bpts is not None and len(bpts) >= 20:
        be, bn = transform_pts(bpts, cx, cy, sc, th, e0f, n0f)
        c = np.round((be - ox) / res).astype(np.int32)
        r = np.round((oy - bn) / res).astype(np.int32)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        if ok.any():
            hmed = round(float(np.median(dt_hydro[r[ok], c[ok]])), 1)

    tr = dict(tr)
    tr["e0"] = float(e0f)
    tr["n0"] = float(n0f)
    tr["dt_score"] = round(float(best[0]), 4)
    tr["dt_shift_m"] = [round(best[1], 1), round(best[2], 1)]
    tr["bdy_med_dist_m"] = bmed
    tr["hydro_med_dist_m"] = hmed
    return tr


def _stitch_exact_mosaic(all_data: dict) -> dict[str, tuple[float, float]]:
    """Compute exact (dx_pt, dy_pt) mapping each sheet's local PDF pt coords into
    Map 06's frame using exact shared blue-hydro / purple-townline vector segments.
    All 12 Eastern Mapping Services sheets share a single QGIS canvas at 0.17999 pt/ft."""
    from collections import defaultdict, deque

    def seg_sigs(s):
        rd = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.raw_polys.json")))
        out = []
        for key in ("blue_lines", "purple_lines"):
            for a, b in rd.get(key, []):
                if min(a[0], b[0]) >= 2280:
                    continue
                dx, dy = b[0] - a[0], b[1] - a[1]
                L = math.hypot(dx, dy)
                if L > 12.0:
                    out.append((key, dx, dy, a[0], a[1]))
        return out

    sigs = {s: seg_sigs(s) for s in C.ALL_SHEETS}
    adj_edges = [
        ("06", "08"), ("06", "04"), ("06", "03"), ("06", "09"),
        ("08", "05"), ("08", "07"), ("08", "09"), ("08", "11"),
        ("05", "03"), ("07", "10"), ("11", "12"), ("09", "12"),
        ("02", "04"), ("01", "02"), ("01", "03"),
    ]

    def match_pair(a, b):
        ha = defaultdict(list)
        for k, dxa, dya, xa, ya in sigs[a]:
            ha[(k, round(dxa, 0), round(dya, 0))].append((xa, ya, dxa, dya))
        votes = defaultdict(int)
        for k, dxb, dyb, xb, yb in sigs[b]:
            kd = (k, round(dxb, 0), round(dyb, 0))
            for dxo in (-1, 0, 1):
                for dyo in (-1, 0, 1):
                    for xa, ya, dxa, dya in ha.get((kd[0], kd[1] + dxo, kd[2] + dyo), []):
                        if abs(dxa - dxb) < 0.25 and abs(dya - dyb) < 0.25:
                            votes[(round(xa - xb, 2), round(ya - yb, 2))] += 1
        if not votes:
            return None
        (dx, dy), v = max(votes.items(), key=lambda kv: kv[1])
        return (dx, dy, v) if v >= 5 else None

    graph = defaultdict(list)
    for a, b in adj_edges:
        res = match_pair(a, b)
        if res is not None:
            dx, dy, v = res
            # p_in_a = p_in_b + (dx, dy)
            graph[a].append((b, dx, dy, v))
            graph[b].append((a, -dx, -dy, v))

    # Pick highest-vote BFS spanning tree rooted at "06"
    offsets = {"06": (0.0, 0.0)}
    q = deque(["06"])
    while q:
        u = q.popleft()
        ux, uy = offsets[u]
        for v, dx, dy, cnt in sorted(graph[u], key=lambda x: -x[3]):
            if v not in offsets:
                offsets[v] = (ux + dx, uy + dy)
                q.append(v)

    if len(offsets) != len(C.ALL_SHEETS):
        missing = sorted(set(C.ALL_SHEETS) - set(offsets))
        raise RuntimeError(f"Mosaic graph disconnected; missing sheets: {missing}")

    # Verify loop closure across ALL matched edges!
    max_err_pt = 0.0
    for a, b in adj_edges:
        res = match_pair(a, b)
        if res is None:
            continue
        dx, dy, cnt = res
        ex = abs((offsets[b][0] - offsets[a][0]) - dx)
        ey = abs((offsets[b][1] - offsets[a][1]) - dy)
        max_err_pt = max(max_err_pt, math.hypot(ex, ey))
    print(f"Exact 12-sheet rigid mosaic stitched! Closed-loop max seam error: {max_err_pt:.3f} pt ({max_err_pt*1.693:.3f} m)")
    return offsets


def main():
    C.ensure_dirs()
    roll_ex, roll_lo = build_roll_index()
    addr_ex, addr_st = build_address_index()
    print(f"Address index: exact={len(addr_ex)} stem={len(addr_st)}")

    ox, oy, res, dt_bdy, dt_hydro, dt_road, cousub = _make_feature_dts(res=4.0, pad_m=600.0)
    all_data = {s: json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json"))) for s in C.ALL_SHEETS}

    # Stage 1: Exact 0.0-seam rigid mosaic in Map 06 coordinates!
    offsets = _stitch_exact_mosaic(all_data)

    # Stage 2: Gather ALL address GCPs & clean purple/blue/road vectors across ALL 12 sheets in mosaic coords!
    all_gcps = []
    mosaic_purple = []
    mosaic_blue = []
    mosaic_edges = []
    for s in C.ALL_SHEETS:
        ox_s, oy_s = offsets[s]
        for pt, dst, lbl, situs, area in match_sheet_gcps(s, all_data[s], roll_ex, roll_lo, addr_ex, addr_st):
            all_gcps.append(([pt[0] + ox_s, pt[1] + oy_s], dst, lbl, situs, area))
        rd = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.raw_polys.json")))
        for seg in _clean_purple(rd.get("purple_lines", [])):
            mosaic_purple.append([[seg[0][0] + ox_s, seg[0][1] + oy_s], [seg[1][0] + ox_s, seg[1][1] + oy_s]])
        for seg in rd.get("blue_lines", []):
            if min(seg[0][0], seg[1][0]) < 2280:
                mosaic_blue.append([[seg[0][0] + ox_s, seg[0][1] + oy_s], [seg[1][0] + ox_s, seg[1][1] + oy_s]])
        for p in all_data[s]["parcels"]:
            mosaic_edges.append([[x + ox_s, y + oy_s] for x, y in p["rings"][0]])

    # Deduplicate sampled mosaic vectors lightly via coarse stride
    ppts = _sample_segs(mosaic_purple, step_pt=18.0)[::2]
    bpts = _sample_segs(mosaic_blue, step_pt=24.0)[::3]
    epts = _sample_segs(mosaic_edges, step_pt=36.0)[::2]
    H, W = dt_bdy.shape

    init_sc = C.M_PER_FT / float(np.median([float(all_data[s]["scale_pt_per_ft"]) for s in C.ALL_SHEETS]))
    pts_m = np.array([g[0] for g in all_gcps], dtype=np.float64)
    cx_m, cy_m = float(np.mean(pts_m[:, 0])), float(np.mean(pts_m[:, 1]))

    # Seed from global address-GCP IRLS fit over all 333+ addresses!
    tr_seed = fit_rigid_ransac(all_gcps, cx_m, cy_m, init_sc, 14.00, allow_theta_delta=2.0, allow_scale_frac=0.01,
                               theta_search=(13.2, 14.8, 0.1))
    print(f"Global mosaic address seed ({len(all_gcps)} GCPs): sc={tr_seed['scale_m_per_pt']:.6f} (ratio={tr_seed['scale_ratio_vs_calib']:.4f}) theta={tr_seed['theta_ccw_deg']:+.3f} deg med={tr_seed['median_res_m']:.1f}m")

    # Stage 3: Joint 4-DOF polish (theta, scale, e0, n0) against town boundary + hydro + roads!
    def mosaic_score(sc, th, e0, n0):
        pe, pn = transform_pts(ppts, cx_m, cy_m, sc, th, e0, n0)
        c = np.round((pe - ox) / res).astype(np.int32)
        r = np.round((oy - pn) / res).astype(np.int32)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        sb = float(np.mean(np.exp(-((dt_bdy[r[ok], c[ok]] / 16.0) ** 2)))) if ok.any() else 0.0

        be, bn = transform_pts(bpts, cx_m, cy_m, sc, th, e0, n0)
        c = np.round((be - ox) / res).astype(np.int32)
        r = np.round((oy - bn) / res).astype(np.int32)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        sh = float(np.mean(np.exp(-((dt_hydro[r[ok], c[ok]] / 20.0) ** 2)))) if ok.any() else 0.0

        ee, en = transform_pts(epts, cx_m, cy_m, sc, th, e0, n0)
        c = np.round((ee - ox) / res).astype(np.int32)
        r = np.round((oy - en) / res).astype(np.int32)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        sr = float(np.mean(np.exp(-((dt_road[r[ok], c[ok]] / 18.0) ** 2)))) if ok.any() else 0.0
        return (4.0 * sb + 1.5 * sh + 1.0 * sr) / 6.5

    best = (mosaic_score(tr_seed["scale_m_per_pt"], tr_seed["theta_ccw_deg"], tr_seed["e0"], tr_seed["n0"]),
            tr_seed["scale_m_per_pt"], tr_seed["theta_ccw_deg"], tr_seed["e0"], tr_seed["n0"])
    # Coarse search on theta & translation
    for th in np.arange(13.7, 14.35, 0.05):
        for de in np.linspace(-80, 80, 9):
            for dn in np.linspace(-80, 80, 9):
                sv = mosaic_score(best[1], float(th), tr_seed["e0"] + de, tr_seed["n0"] + dn)
                if sv > best[0]:
                    best = (sv, best[1], float(th), tr_seed["e0"] + de, tr_seed["n0"] + dn)
    # Fine search on scale, theta, translation
    _, bsc, bth, be0, bn0 = best
    for sr in np.linspace(0.994, 1.006, 7):
        sc_try = init_sc * float(sr)
        for dth in np.linspace(-0.12, 0.12, 7):
            sv = mosaic_score(sc_try, bth + float(dth), be0, bn0)
            if sv > best[0]:
                best = (sv, sc_try, bth + float(dth), be0, bn0)
    _, bsc, bth, be0, bn0 = best
    for de in np.linspace(-24, 24, 17):
        for dn in np.linspace(-24, 24, 17):
            sv = mosaic_score(bsc, bth, be0 + de, bn0 + dn)
            if sv > best[0]:
                best = (sv, bsc, bth, be0 + de, bn0 + dn)

    _, bsc, bth, be0, bn0 = best
    # Report final accuracy across all 333+ addresses & townline & hydro!
    src_a = np.array([g[0] for g in all_gcps], dtype=np.float64)
    dst_a = np.array([g[1] for g in all_gcps], dtype=np.float64)
    radii_a = np.sqrt(np.array([g[4] for g in all_gcps]) / math.pi) * bsc
    pe, pn = transform_pts(src_a, cx_m, cy_m, bsc, bth, be0, bn0)
    rv = np.hypot(dst_a[:, 0] - pe, dst_a[:, 1] - pn)
    pe_b, pn_b = transform_pts(ppts, cx_m, cy_m, bsc, bth, be0, bn0)
    cb = np.round((pe_b - ox) / res).astype(np.int32); rb = np.round((oy - pn_b) / res).astype(np.int32)
    okb = (rb >= 0) & (rb < H) & (cb >= 0) & (cb < W)
    bdy_med = float(np.median(dt_bdy[rb[okb], cb[okb]]))
    pe_h, pn_h = transform_pts(bpts, cx_m, cy_m, bsc, bth, be0, bn0)
    ch = np.round((pe_h - ox) / res).astype(np.int32); rh = np.round((oy - pn_h) / res).astype(np.int32)
    okh = (rh >= 0) & (rh < H) & (ch >= 0) & (ch < W)
    hyd_med = float(np.median(dt_hydro[rh[okh], ch[okh]]))
    print(f"Final 4-DOF mosaic fit: score={best[0]:.4f} sc={bsc:.6f} (ratio={bsc/init_sc:.5f}) theta={bth:+.3f} deg")
    print(f"  All {len(all_gcps)} address GCPs: tight_inliers={int(np.sum(rv <= np.maximum(60.0, radii_a*1.2)))}/{len(all_gcps)}, med={np.median(rv):.1f}m | bdy_med={bdy_med:.1f}m | hydro_med={hyd_med:.1f}m")

    # Stage 4: Derive exact per-sheet transform from the single rigid mosaic!
    georef = {}
    for s in C.ALL_SHEETS:
        ox_s, oy_s = offsets[s]
        # Transform local sheet origin (0, 0) = mosaic (ox_s, oy_s) -> (e_s0, n_s0)
        es0, ns0 = transform_pts(np.array([[ox_s, oy_s]], dtype=np.float64), cx_m, cy_m, bsc, bth, be0, bn0)
        georef[s] = {
            "scale_m_per_pt": float(bsc),
            "theta_ccw_deg": float(bth),
            "e0": float(es0[0]),
            "n0": float(ns0[0]),
            "cx_pt": 0.0,
            "cy_pt": 0.0,
            "mosaic_offset_pt": [round(ox_s, 3), round(oy_s, 3)],
            "global_bdy_med_m": round(bdy_med, 1),
            "global_hydro_med_m": round(hyd_med, 1),
            "method": "exact_12sheet_rigid_mosaic",
        }

    gp = os.path.join(C.WORK_DIR, "georef.json")
    with open(gp, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Saved {gp}")
    render_overlay(georef, all_data, cousub, os.path.join(C.QA_DIR, "georef_full.png"))


if __name__ == "__main__":
    main()
