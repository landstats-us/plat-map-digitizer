"""Georeference all 22 digitized Corinna, ME tax maps (12 rural + 10 village insets) into EPSG:26919.

Corinna's 22 300-dpi scanned maps (5100x3300 px):
  * Rural sheets (01-12):   1 in = 500 ft (~0.31133 px/ft => ~0.979 m/px)
  * Village sheets (13-22): 1 in = 100 ft (~1.56000 px/ft => ~0.195 m/px)

Two-stage alignment per sheet:
  1. Address-matched rigid / constrained-similarity RANSAC + Huber IRLS against 969
     Overture address points (`corinna_addresses.geojson`), searching rotation freely
     across [-20, +25] deg (Corinna's sheet north arrow is near 0 deg, while town
     boundary/grid tilts ~12-14 deg CCW on the index map).
  2. Purple town-limit + red road-ROW distance-transform chamfer fallback/polish for
     sparse village sheets (e.g., Map 14 with 9 roll lots, Map 16 with 7, Map 22 with 12).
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
}
_DIRS = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W", "N": "N", "S": "S", "E": "E", "W": "W"}

SHEET_REGION_FRAC = {
    "01": (0.00, 0.45, 0.00, 0.35), "02": (0.25, 0.70, 0.00, 0.35), "03": (0.50, 1.00, 0.00, 0.35),
    "04": (0.00, 0.45, 0.25, 0.62), "05": (0.25, 0.70, 0.25, 0.65), "06": (0.50, 1.00, 0.25, 0.62),
    "07": (0.00, 0.45, 0.48, 0.85), "08": (0.25, 0.72, 0.48, 0.85), "09": (0.50, 1.00, 0.48, 0.85),
    "10": (0.00, 0.45, 0.68, 1.00), "11": (0.25, 0.72, 0.68, 1.00), "12": (0.50, 1.00, 0.68, 1.00),
    # Village insets (13-22) cluster in lower-center of Corinna (around Map 02/05!)
    **{f"{i:02d}": (0.25, 0.65, 0.08, 0.42) for i in range(13, 23)},
}


def norm_addr(s: str | None) -> tuple[str, str] | None:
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
    while out and out[-1] in ("ME", "CORINNA", "04928", "DEXTER", "NEWPORT", "ST", "ALBANS", "EXETER"):
        if out[-1] == "ST" and len(out) >= 2 and out[-2] != "ALBANS":
            break
        out.pop()
    return (num, " ".join(out)) if out else None


def addr_stem(street: str) -> str:
    toks = street.split()
    while len(toks) > 1 and toks[-1] in ("RD", "ST", "LN", "AVE", "DR", "WAY", "CT", "PL", "TRL", "CIR", "EXT", "N", "S", "E", "W"):
        toks.pop()
    return " ".join(toks)


def transform_pts(xy_px: np.ndarray, cx: float, cy: float, scale_m: float, theta_ccw_deg: float, e0: float, n0: float):
    th = math.radians(theta_ccw_deg)
    ct, st = math.cos(th), math.sin(th)
    xr = (xy_px[:, 0] - cx) * scale_m
    yr = (cy - xy_px[:, 1]) * scale_m
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def build_address_index():
    exact, stem = {}, {}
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
    exact, loose = {}, {}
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
    mnum = data["map_num"]
    gcps = []
    by_lot = {}
    for p in data["parcels"]:
        lot = p.get("lot")
        if not lot or p.get("extra") or p.get("part_of"):
            continue
        rm = str(p["ref_map"]) if p.get("ref_map") else mnum
        by_lot.setdefault((rm, lot), []).append(p)
    for (rm, lot), plist in by_lot.items():
        p = max(plist, key=lambda x: x["px_area"]) if len(plist) > 1 else plist[0]
        ck = canonical_map_lot(rm, lot)
        lk = loose_lot_key(rm, lot)
        recs = roll_ex.get(ck) or roll_lo.get(lk) or []
        for rec in recs:
            na = norm_addr(rec.get("situs_addr"))
            if not na:
                continue
            pt = addr_ex.get(na) or addr_st.get((na[0], addr_stem(na[1])))
            if pt is not None:
                gcps.append((p["rep_pt"], pt, f"{rm}-{lot}", rec.get("situs_addr"), p["px_area"]))
                break
    return gcps


def fit_rigid_ransac(gcps: list, cx: float, cy: float, init_scale_m: float, init_theta_deg: float,
                     allow_theta_delta: float = 12.0, allow_scale_frac: float = 0.04,
                     theta_search: tuple[float, float, float] = (-10.0, 15.0, 0.5)):
    src = np.array([g[0] for g in gcps], dtype=np.float64)
    dst = np.array([g[1] for g in gcps], dtype=np.float64)
    areas = np.array([g[4] for g in gcps], dtype=np.float64)
    radii_m = np.sqrt(areas / math.pi) * init_scale_m
    wts = 1.0 / np.maximum(15.0, radii_m)
    tol = max(18.0, min(130.0, float(np.median(radii_m)) * 1.1))

    xr = (src[:, 0] - cx) * init_scale_m
    yr = (cy - src[:, 1]) * init_scale_m
    lo, hi, step = theta_search
    best_cnt = -1.0
    best_th = init_theta_deg
    best_t = (0.0, 0.0)
    for th_try in np.arange(lo, hi + 1e-6, step):
        thr = math.radians(th_try)
        ct, st = math.cos(thr), math.sin(thr)
        de = dst[:, 0] - (ct * xr - st * yr)
        dn = dst[:, 1] - (st * xr + ct * yr)
        for i in range(len(gcps)):
            d = np.hypot(de - de[i], dn - dn[i])
            sc_v = float(np.sum(wts * np.exp(-((d / tol) ** 2))))
            if sc_v > best_cnt:
                best_cnt = sc_v
                best_th = float(th_try)
                best_t = (float(de[i]), float(dn[i]))

    def solve_sim(mask, weights, fix_scale=False, fix_theta=False):
        s_pt, d_pt = src[mask], dst[mask]
        w = weights[mask] / np.sum(weights[mask])
        sx, sy = s_pt[:, 0] - cx, cy - s_pt[:, 1]
        smx, smy = np.sum(w * sx), np.sum(w * sy)
        dmx, dmy = np.sum(w * d_pt[:, 0]), np.sum(w * d_pt[:, 1])
        xs, ys = sx - smx, sy - smy
        xd, yd = d_pt[:, 0] - dmx, d_pt[:, 1] - dmy
        denom = np.sum(w * (xs * xs + ys * ys))
        if denom < 1e-6:
            return init_scale_m, best_th, best_t[0], best_t[1]
        a = np.sum(w * (xs * xd + ys * yd)) / denom
        b = np.sum(w * (xs * yd - ys * xd)) / denom
        sc = math.hypot(a, b)
        th = math.degrees(math.atan2(b, a))
        dth = (th - best_th + 180) % 360 - 180
        th = best_th if fix_theta else best_th + max(-allow_theta_delta, min(allow_theta_delta, dth))
        sc = init_scale_m if fix_scale else max(init_scale_m * (1 - allow_scale_frac), min(init_scale_m * (1 + allow_scale_frac), sc))
        tr = math.radians(th)
        ct2, st2 = math.cos(tr), math.sin(tr)
        e_bar = np.sum(w * (ct2 * sx * sc - st2 * sy * sc))
        n_bar = np.sum(w * (st2 * sx * sc + ct2 * sy * sc))
        return sc, th, dmx - e_bar, dmy - n_bar

    sc, th, e0, n0 = init_scale_m, best_th, best_t[0], best_t[1]
    for _ in range(6):
        pe, pn = transform_pts(src, cx, cy, sc, th, e0, n0)
        res = np.hypot(dst[:, 0] - pe, dst[:, 1] - pn)
        eff_res = np.maximum(0.0, res - np.minimum(140.0, radii_m * 0.65))
        hk = max(20.0, float(np.median(res)) * 1.2)
        hw = wts * np.where(eff_res <= hk, 1.0, hk / np.maximum(1e-3, eff_res))
        mask = res <= max(200.0, np.percentile(res, 85) * 1.4)
        if mask.sum() < 4:
            mask = np.ones(len(gcps), dtype=bool)
        sc, th, e0, n0 = solve_sim(mask, hw, fix_scale=(len(gcps) < 8), fix_theta=(len(gcps) < 6))

    pe, pn = transform_pts(src, cx, cy, sc, th, e0, n0)
    res = np.hypot(dst[:, 0] - pe, dst[:, 1] - pn)
    tight_tol = np.maximum(50.0, radii_m * 1.2)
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
        "method": "address_gcp_irls",
    }


def make_dts(res: float = 6.0, pad_m: float = 600.0):
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    ox, oy = minx - pad_m, maxy + pad_m
    W = int(math.ceil((maxx - minx + 2 * pad_m) / res))
    H = int(math.ceil((maxy - miny + 2 * pad_m) / res))

    def to_px(coords):
        arr = np.asarray(coords, dtype=np.float64)
        return np.column_stack([np.round((arr[:, 0] - ox) / res).astype(np.int32), np.round((oy - arr[:, 1]) / res).astype(np.int32)])

    road_img = np.zeros((H, W), dtype=np.uint8)
    bdy_img = np.zeros((H, W), dtype=np.uint8)
    cv2.polylines(bdy_img, [to_px(cousub.exterior.coords)], True, 255, 1)
    for props, geom in G.load_edges_utm(None):
        if props.get("roadflg") == "Y" or props.get("railflg") == "Y":
            for ls in (geom.geoms if hasattr(geom, "geoms") else [geom]):
                if isinstance(ls, LineString):
                    cv2.polylines(road_img, [to_px(ls.coords)], False, 255, 1)
    return ox, oy, res, cv2.distanceTransform(255 - road_img, cv2.DIST_L2, 3) * res, cv2.distanceTransform(255 - bdy_img, cv2.DIST_L2, 3) * res, cousub


def fit_chamfer(sheet: str, data: dict, init_sc: float, init_th: float, ox, oy, res, dt_road, dt_bdy, cousub):
    cx, cy = 2550.0, 1650.0
    rp = os.path.join(C.WORK_DIR, f"map_{sheet}.raw_polys.json")
    rd = json.load(open(rp)) if os.path.exists(rp) else {}
    red_pts = np.array(rd.get("red_pts", []), dtype=np.float64) if rd.get("red_pts") else None
    pur_pts = np.array(rd.get("purple_pts", []), dtype=np.float64) if rd.get("purple_pts") else None
    minx, miny, maxx, maxy = cousub.bounds
    fx0, fx1, fy0, fy1 = SHEET_REGION_FRAC[sheet]
    H, W = dt_road.shape

    def score(e0, n0, th):
        tot = wt = 0.0
        if pur_pts is not None and len(pur_pts) >= 20:
            pe, pn = transform_pts(pur_pts[::3], cx, cy, init_sc, th, e0, n0)
            c = np.round((pe - ox) / res).astype(np.int32); r = np.round((oy - pn) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() > 0.5:
                tot += 2.0 * float(np.mean(np.exp(-((dt_bdy[r[ok], c[ok]] / 24.0) ** 2)))); wt += 2.0
        if red_pts is not None and len(red_pts) >= 20:
            re_, rn = transform_pts(red_pts[::3], cx, cy, init_sc, th, e0, n0)
            c = np.round((re_ - ox) / res).astype(np.int32); r = np.round((oy - rn) / res).astype(np.int32)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            if ok.mean() > 0.5:
                tot += 2.0 * float(np.mean(np.exp(-((dt_road[r[ok], c[ok]] / 28.0) ** 2)))); wt += 2.0
        return tot / wt if wt > 0 else -1.0

    best = (-1.0, (minx + maxx) / 2, (miny + maxy) / 2, init_th)
    e_lo, e_hi = minx + (maxx - minx) * fx0, minx + (maxx - minx) * fx1
    n_lo, n_hi = miny + (maxy - miny) * fy0, miny + (maxy - miny) * fy1
    for e0 in np.linspace(e_lo, e_hi, 24):
        for n0 in np.linspace(n_lo, n_hi, 24):
            s = score(e0, n0, init_th)
            if s > best[0]:
                best = (s, float(e0), float(n0), init_th)
    _, be0, bn0, bth = best
    for de in np.linspace(-200, 200, 21):
        for dn in np.linspace(-200, 200, 21):
            for dth in (-1.5, -0.75, 0.0, 0.75, 1.5):
                s = score(be0 + de, bn0 + dn, init_th + dth)
                if s > best[0]:
                    best = (s, be0 + de, bn0 + dn, init_th + dth)
    return {
        "scale_m_per_pt": float(init_sc),
        "theta_ccw_deg": float(best[3]),
        "e0": float(best[1]),
        "n0": float(best[2]),
        "cx_pt": cx,
        "cy_pt": cy,
        "chamfer_score": round(float(best[0]), 4),
        "method": "chamfer_road_bdy",
    }


def render_overlay(georef: dict, all_data: dict, cousub, out_path: str, bounds=None, title="Corinna ME - All 22 Maps"):
    if bounds is None:
        minx, miny, maxx, maxy = cousub.bounds
        pad = 350
        bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)
    x0, y0, x1, y1 = bounds
    res = max(x1 - x0, y1 - y0) / 1900.0
    W, H = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    canvas = np.full((H, W, 3), 250, dtype=np.uint8)

    def to_px_arr(arr_en):
        return np.column_stack([np.round((arr_en[:, 0] - x0) / res).astype(np.int32), np.round((y1 - arr_en[:, 1]) / res).astype(np.int32)])

    cv2.polylines(canvas, [to_px_arr(np.asarray(cousub.exterior.coords))], True, (0, 0, 0), 3)
    for props, geom in G.load_edges_utm(None):
        col = (230, 170, 90) if props.get("hydroflg") == "Y" else ((90, 90, 90) if props.get("railflg") == "Y" else (180, 180, 220))
        for ls in (geom.geoms if hasattr(geom, "geoms") else [geom]):
            if isinstance(ls, LineString):
                cv2.polylines(canvas, [to_px_arr(np.asarray(ls.coords))], False, col, 2 if props.get("hydroflg") == "Y" else 1)

    pal = [
        (220, 100, 100), (100, 180, 100), (100, 120, 220), (220, 180, 80),
        (180, 100, 200), (80, 190, 190), (200, 130, 90), (120, 160, 80),
    ]
    ov = canvas.copy()
    for idx, s in enumerate(C.ALL_SHEETS):
        tr = georef[s]
        col = pal[idx % len(pal)] if int(s) <= 12 else (0, 120 + (idx * 13) % 120, 230)
        for p in all_data[s]["parcels"]:
            e, n = transform_pts(np.asarray(p["rings"][0], dtype=np.float64), tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            px = to_px_arr(np.column_stack([e, n]))
            cv2.fillPoly(ov, [px], col)
            cv2.polylines(canvas, [px], True, tuple(max(0, c - 60) for c in col), 1)
    blended = cv2.addWeighted(ov, 0.25, canvas, 0.75, 0)
    for s in C.ALL_SHEETS:
        tr = georef[s]
        pts = np.array([p["rep_pt"] for p in all_data[s]["parcels"]], dtype=np.float64)
        e, n = transform_pts(pts, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        c, r = int(round((float(np.median(e)) - x0) / res)), int(round((y1 - float(np.median(n))) / res))
        if 0 <= c < W and 0 <= r < H:
            cv2.putText(blended, f"M{s}", (c - 14, r + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(blended, f"M{s}", (c - 14, r + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for _, pt in G.load_addresses_utm():
        if x0 <= pt.x <= x1 and y0 <= pt.y <= y1:
            cv2.circle(blended, (int(round((pt.x - x0) / res)), int(round((y1 - pt.y) / res))), 2, (0, 0, 180), -1)
    cv2.putText(blended, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)
    print(f"Wrote {out_path} ({W}x{H})")


def main():
    C.ensure_dirs()
    roll_ex, roll_lo = build_roll_index()
    addr_ex, addr_st = build_address_index()
    print(f"Address index: exact={len(addr_ex)} stem={len(addr_st)}")
    ox, oy, res, dt_road, dt_bdy, cousub = make_dts()
    all_data = {s: json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json"))) for s in C.ALL_SHEETS}
    georef = {}
    for s in C.ALL_SHEETS:
        data = all_data[s]
        gcps = match_sheet_gcps(s, data, roll_ex, roll_lo, addr_ex, addr_st)
        pts = np.array([p["rep_pt"] for p in data["parcels"]], dtype=np.float64)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        # True 300-dpi scale bar is ~399 px (excluding right page border at x~4934):
        # rural 1500 ft -> ~0.266 px/ft, village 300 ft -> ~1.330 px/ft.
        true_px_per_ft = 0.266 if C.SHEETS[s]["kind"] == "rural" else 1.330
        init_sc = C.M_PER_FT / true_px_per_ft
        init_th = float(data.get("north_arrow_cw_deg") or 0.0)
        if len(gcps) >= 5:
            # Sparse village sheets (M15, M16, M19 with <16 GCPs) should stay tightly locked
            # to the townwide needle+0.7 deg consensus instead of twisting on 5 points.
            dth_lim = 2.0 if len(gcps) < 16 else 4.0
            sc_lim = 0.03 if len(gcps) < 16 else 0.05
            th_seed = init_th + 0.7 if init_th > 5.0 else 0.7
            tr = fit_rigid_ransac(
                gcps, cx, cy, init_sc, th_seed,
                allow_theta_delta=dth_lim, allow_scale_frac=sc_lim,
                theta_search=(th_seed - dth_lim, th_seed + dth_lim, 0.25),
            )
            print(f"map {s}: gcps={tr['n_gcps']:3d} inl={tr['n_tight_inliers']:3d} med={tr['median_res_m']:5.1f}m th={tr['theta_ccw_deg']:+6.2f} deg sc={tr['scale_ratio_vs_calib']:.4f}")
        else:
            print(f"map {s}: only {len(gcps)} GCPs -> chamfer matching!")
            tr = fit_chamfer(s, data, init_sc, init_th, ox, oy, res, dt_road, dt_bdy, cousub)
            print(f"   score={tr['chamfer_score']} th={tr['theta_ccw_deg']:+6.2f} deg")
        georef[s] = tr

    with open(os.path.join(C.WORK_DIR, "georef.json"), "w") as f:
        json.dump(georef, f, indent=2)
    render_overlay(georef, all_data, cousub, os.path.join(C.QA_DIR, "georef_full.png"))
    ve, vn = [], []
    for s in C.VILLAGE_SHEETS:
        tr = georef[s]
        pts = np.array([p["rep_pt"] for p in all_data[s]["parcels"]], dtype=np.float64)
        e, n = transform_pts(pts, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        ve.extend(e.tolist()); vn.extend(n.tolist())
    render_overlay(georef, all_data, cousub, os.path.join(C.QA_DIR, "georef_village.png"),
                   bounds=(min(ve) - 200, min(vn) - 200, max(ve) + 200, max(vn) + 200),
                   title="Corinna Village Insets (M13-M22)")


if __name__ == "__main__":
    main()
