"""Georeference all 13 digitized Frankfort, ME tax maps into EPSG:26919 (UTM 19N).

Two-stage alignment per sheet:
  1. Address-matched rigid (or constrained-similarity) anchor:
     Matches each sheet's commitment-book `situs_addr` values to Frankfort's 644
     Overture address points (`frankfort_addresses.geojson`) via normalized
     house-number + street-name keys. Initial rotation = exact measured
     `north_arrow_cw_deg` (rotated CCW to align to UTM north-up); initial scale
     = calibrated `M_PER_FT / scale_pt_per_ft`.
     A rough translation is found first by median pair offset (robust to outliers),
     followed by RANSAC + trimmed Huber refinement on (theta, tx, ty) at fixed
     calibrated scale (and checking a tiny +/-4% scale residual).
  2. Road + boundary Gaussian-inlier fallback/tie-break:
     For sparse sheets (e.g. Map 09 with only 6 roll lots and few address matches),
     uses TIGER road/hydro/rail + cousub boundary distance transforms (chamfer
     matching) seeded by the 3x3 rural sheet grid and its Map 6/8 neighbors!

Outputs:
  * data/frankfort/work/georef.json
  * qa/frankfort/georef_full.png
  * qa/frankfort/georef_village.png
  * qa/frankfort/georef_swan_lake.png
"""
from __future__ import annotations
import json
import math
import os
import re
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, Point, LineString, shape
from shapely.ops import unary_union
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
    # Normalize common Frankfort spelling variants
    out = []
    for t in toks:
        t = _DIRS.get(t, t)
        t = _STREET_TYPES.get(t, t)
        if t == "DWELLY":
            t = "DWELLEY"
        elif t == "SEARSP":
            t = "SEARSPORT"
        elif t == "LOGAN":
            t = "LOGGIN"
        out.append(t)
    # Strip trailing city/state if any leaked in
    while out and out[-1] in ("ME", "FRANKFORT", "04438"):
        out.pop()
    if not out:
        return None
    # Key ignores trailing street type for loose matching? Keep full + stem separately!
    return num, " ".join(out)


def addr_stem(street: str) -> str:
    toks = street.split()
    while len(toks) > 1 and toks[-1] in ("RD", "ST", "LN", "AVE", "DR", "WAY", "CT", "PL", "TRL", "CIR", "EXT", "N", "S", "E", "W"):
        toks.pop()
    return " ".join(toks)


def transform_pts(xy_pt: np.ndarray, cx: float, cy: float, scale_m: float, theta_ccw_deg: float, e0: float, n0: float):
    """Map PDF visual pt coords (x right, y down) -> UTM (e, n) meters.
    Rotates CCW by theta_ccw_deg around (cx, cy) so a north arrow tilted CW by
    north_arrow_cw_deg points straight up (UTM North)."""
    th = math.radians(theta_ccw_deg)
    ct, st = math.cos(th), math.sin(th)
    xr = (xy_pt[:, 0] - cx) * scale_m
    yr = (cy - xy_pt[:, 1]) * scale_m  # y-up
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
    # Keep only unique (<= 2 close) targets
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
    # Group polygons by (ref_map or mnum, lot) to avoid matching split parts inconsistently
    by_lot = {}
    for p in data["parcels"]:
        lot = p.get("lot")
        if not lot or p.get("extra"):
            continue
        rm = str(p["ref_map"]) if p.get("ref_map") else mnum
        if p.get("part_of"):
            # Skip cross-sheet P/O for initial anchor unless needed
            continue
        by_lot.setdefault((rm, lot), []).append(p)

    for (rm, lot), plist in by_lot.items():
        if len(plist) > 1:
            # Prefer largest polygon for situs point matching
            p = max(plist, key=lambda x: x["pt_area"])
        else:
            p = plist[0]
        ck = canonical_map_lot(rm, lot)
        lk = loose_lot_key(rm, lot)
        recs = roll_ex.get(ck) or roll_lo.get(lk) or []
        if not recs:
            continue
        # Try situs addresses of matched accounts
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
            # Use rep_pt / centroid_pt; weight smaller lots higher (address point sits closer to lot centroid!)
            gcps.append((p["rep_pt"], hit_pt, f"{rm}-{lot}", hit_situs, p["pt_area"]))
    return gcps


def fit_rigid_ransac(gcps: list, cx: float, cy: float, init_scale_m: float, init_theta_deg: float,
                     allow_theta_delta: float = 3.0, allow_scale_frac: float = 0.03,
                     theta_search: tuple[float, float, float] | None = None):
    """Robustly fit (scale_m, theta_ccw_deg, e0, n0) from parcel-to-address GCPs.
    Because addresses sit INSIDE large parcels (offset up to ~half lot width), we
    use a generous inlier threshold and verify with IRLS/median."""
    src = np.array([g[0] for g in gcps], dtype=np.float64)
    dst = np.array([g[1] for g in gcps], dtype=np.float64)
    areas = np.array([g[4] for g in gcps], dtype=np.float64)
    # Smaller parcels give tighter house-to-centroid constraints!
    radii_m = np.sqrt(areas / math.pi) * init_scale_m
    wts = 1.0 / np.maximum(20.0, radii_m) ** 1.0

    med_rad = float(np.median(radii_m))
    tol = max(22.0, min(140.0, med_rad * 1.1))

    # Step 1: search initial (theta, translation) maximizing Gaussian inlier score
    theta_candidates = [init_theta_deg]
    if theta_search is not None:
        lo, hi, step = theta_search
        theta_candidates = list(np.arange(lo, hi + 1e-6, step))
    best_cnt = -1.0
    best_th = init_theta_deg
    best_t = (0.0, 0.0)
    xr = (src[:, 0] - cx) * init_scale_m
    yr = (cy - src[:, 1]) * init_scale_m
    for th_try in theta_candidates:
        thr = math.radians(th_try)
        ct, st = math.cos(thr), math.sin(thr)
        re0 = ct * xr - st * yr
        rn0 = st * xr + ct * yr
        de = dst[:, 0] - re0
        dn = dst[:, 1] - rn0
        for i in range(len(gcps)):
            te, tn = de[i], dn[i]
            d = np.hypot(de - te, dn - tn)
            sc_v = float(np.sum(wts * np.exp(-((d / tol) ** 2))))
            if sc_v > best_cnt:
                best_cnt = sc_v
                best_th = float(th_try)
                best_t = (float(te), float(tn))
    init_theta_deg_fit = best_th

    # Step 2: IRLS similarity fit (constrained to +/-allow_theta_delta and +/-allow_scale_frac)
    def solve_sim(mask, weights, fix_scale=False, fix_theta=False):
        s_pt = src[mask]
        d_pt = dst[mask]
        w = weights[mask]
        w = w / np.sum(w)
        sx = (s_pt[:, 0] - cx)
        sy = (cy - s_pt[:, 1])
        smx, smy = np.sum(w * sx), np.sum(w * sy)
        dmx, dmy = np.sum(w * d_pt[:, 0]), np.sum(w * d_pt[:, 1])
        xs, ys = sx - smx, sy - smy
        xd, yd = d_pt[:, 0] - dmx, d_pt[:, 1] - dmy
        # Complex linear fit: (xd + i*yd) = (a + i*b) * (xs + i*ys)
        denom = np.sum(w * (xs * xs + ys * ys))
        if denom < 1e-6:
            return init_scale_m, init_theta_deg, best_t[0], best_t[1]
        a = np.sum(w * (xs * xd + ys * yd)) / denom
        b = np.sum(w * (xs * yd - ys * xd)) / denom
        sc = math.hypot(a, b)
        th = math.degrees(math.atan2(b, a))
        # Clamp delta angle/scale
        dth = (th - init_theta_deg + 180) % 360 - 180
        if fix_theta:
            th = init_theta_deg
        else:
            th = init_theta_deg + max(-allow_theta_delta, min(allow_theta_delta, dth))
        if fix_scale:
            sc = init_scale_m
        else:
            sc = max(init_scale_m * (1 - allow_scale_frac), min(init_scale_m * (1 + allow_scale_frac), sc))
        # Recompute exact weighted translation at clamped (sc, th)
        tr = math.radians(th)
        ct, st = math.cos(tr), math.sin(tr)
        e_bar = np.sum(w * (ct * sx * sc - st * sy * sc))
        n_bar = np.sum(w * (st * sx * sc + ct * sy * sc))
        return sc, th, dmx - e_bar, dmy - n_bar

    sc, th, e0, n0 = init_scale_m, init_theta_deg_fit, best_t[0], best_t[1]
    # Huber IRLS with tight cutoff proportional to lot radius
    for _ in range(6):
        pe, pn = transform_pts(src, cx, cy, sc, th, e0, n0)
        res = np.hypot(dst[:, 0] - pe, dst[:, 1] - pn)
        # Subtract lot radius allowance when computing Huber weight so large lots don't pull
        eff_res = np.maximum(0.0, res - np.minimum(150.0, radii_m * 0.65))
        huber_k = max(25.0, float(np.median(res)) * 1.2)
        hw = wts * np.where(eff_res <= huber_k, 1.0, huber_k / np.maximum(1e-3, eff_res))
        mask = res <= max(250.0, np.percentile(res, 85) * 1.4)
        if mask.sum() < 4:
            mask = np.ones(len(gcps), dtype=bool)
        sc, th, e0, n0 = solve_sim(mask, hw, fix_scale=(len(gcps) < 8), fix_theta=(len(gcps) < 6))

    pe, pn = transform_pts(src, cx, cy, sc, th, e0, n0)
    res = np.hypot(dst[:, 0] - pe, dst[:, 1] - pn)
    # Count tight inliers (<= max(60m, 1.2 * lot radius))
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
    """Build TIGER road+rail+hydro & town-boundary distance transforms in UTM 19N."""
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


def fit_chamfer_map09(data: dict, georef_neighbors: dict, ox: float, oy: float, res: float, dt_road, dt_bdy, cousub):
    """Place Map 09 (NE corner, bordering Winterport along Marsh Stream, E of Map 08, N of Map 06)
    by chamfer-matching its parcel edges & Marsh Stream shoreline to TIGER at calibrated scale & north angle."""
    cx, cy = 1296.0, 864.0
    sc = C.M_PER_FT / float(data["scale_pt_per_ft"])
    th = float(data["north_arrow_cw_deg"])

    # Sample points along Map 09 parcel edges (especially outer/NE shoreline)
    pts = []
    for p in data["parcels"]:
        if p.get("extra") and str(p.get("lot")) in ("2", "5", "9"):
            # Include only edges for outer shape
            pass
        ring = p["rings"][0]
        for i in range(len(ring) - 1):
            a, b = ring[i], ring[i + 1]
            ln = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(ln / 12.0))
            for k in range(n):
                t = k / n
                pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    pts = np.array(pts, dtype=np.float64)

    # Also take raw boundary/hydro lines from map_09.raw_polys.json if available
    rp = os.path.join(C.WORK_DIR, "map_09.raw_polys.json")
    bdy_pts = []
    if os.path.exists(rp):
        rd = json.load(open(rp))
        for seg in rd.get("bdy_lines", []) + rd.get("road_lines", []):
            for i in range(len(seg) - 1):
                a, b = seg[i], seg[i + 1]
                ln = math.hypot(b[0] - a[0], b[1] - a[1])
                n = max(1, int(ln / 10.0))
                for k in range(n):
                    t = k / n
                    bdy_pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    bdy_pts = np.array(bdy_pts, dtype=np.float64) if bdy_pts else pts

    # Search NE quadrant of Frankfort cousub (north half, east half)
    minx, miny, maxx, maxy = cousub.bounds
    H, W = dt_road.shape

    def score_pose(e0, n0, theta_try, sc_try):
        be, bn = transform_pts(bdy_pts, cx, cy, sc_try, theta_try, e0, n0)
        c = np.round((be - ox) / res).astype(np.int32)
        r = np.round((oy - bn) / res).astype(np.int32)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        if ok.mean() < 0.7:
            return -1.0
        db = dt_bdy[r[ok], c[ok]]
        dr = dt_road[r[ok], c[ok]]
        # Score best of road/hydro/bdy match
        dmin = np.minimum(dr, db)
        return float(np.mean(np.exp(-((dmin / 28.0) ** 2))))

    # Coarse grid search over NE quadrant around expected position east of 08 & north of 06
    best = (-1.0, (minx + maxx) / 2 + 2000, (miny + maxy) / 2 + 2000, th, sc)
    for e0 in np.linspace(minx + (maxx - minx) * 0.55, maxx - 400, 26):
        for n0 in np.linspace(miny + (maxy - miny) * 0.55, maxy - 300, 22):
            s = score_pose(e0, n0, th, sc)
            if s > best[0]:
                best = (s, e0, n0, th, sc)

    # Fine search around best
    _, be0, bn0, bth, bsc = best
    for de in np.linspace(-250, 250, 21):
        for dn in np.linspace(-250, 250, 21):
            for dth in (-1.5, -0.75, 0.0, 0.75, 1.5):
                s = score_pose(be0 + de, bn0 + dn, bth + dth, bsc)
                if s > best[0]:
                    best = (s, be0 + de, bn0 + dn, bth + dth, bsc)
    # Super-fine
    _, be0, bn0, bth, bsc = best
    for de in np.linspace(-40, 40, 17):
        for dn in np.linspace(-40, 40, 17):
            s = score_pose(be0 + de, bn0 + dn, bth, bsc)
            if s > best[0]:
                best = (s, be0 + de, bn0 + dn, bth, bsc)

    return {
        "scale_m_per_pt": float(best[4]),
        "theta_ccw_deg": float(best[3]),
        "e0": float(best[1]),
        "n0": float(best[2]),
        "cx_pt": cx,
        "cy_pt": cy,
        "chamfer_score": round(float(best[0]), 4),
        "method": "chamfer_tiger_ne",
    }


def render_overlay(georef: dict, all_data: dict, cousub, out_path: str, bounds=None, title="Frankfort Georef"):
    if bounds is None:
        minx, miny, maxx, maxy = cousub.bounds
        pad = 350
        bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)
    x0, y0, x1, y1 = bounds
    span = max(x1 - x0, y1 - y0)
    res = span / 1800.0
    W = int(math.ceil((x1 - x0) / res))
    H = int(math.ceil((y1 - y0) / res))
    canvas = np.full((H, W, 3), 250, dtype=np.uint8)

    def to_px_arr(arr_en):
        c = np.round((arr_en[:, 0] - x0) / res).astype(np.int32)
        r = np.round((y1 - arr_en[:, 1]) / res).astype(np.int32)
        return np.column_stack([c, r])

    # Cousub boundary
    cv2.polylines(canvas, [to_px_arr(np.asarray(cousub.exterior.coords))], True, (0, 0, 0), 3)

    # TIGER roads/hydro/rail
    for props, geom in G.load_edges_utm(None):
        geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
        col = (230, 170, 90) if props.get("hydroflg") == "Y" else ((90, 90, 90) if props.get("railflg") == "Y" else (180, 180, 220))
        thick = 2 if props.get("hydroflg") == "Y" else 1
        for ls in geoms:
            if isinstance(ls, LineString):
                cv2.polylines(canvas, [to_px_arr(np.asarray(ls.coords))], False, col, thick)

    # Distinct colors per sheet
    palette = [
        (220, 100, 100), (100, 180, 100), (100, 120, 220),
        (220, 180, 80), (180, 100, 200), (80, 190, 190),
        (200, 130, 90), (120, 160, 80), (160, 120, 180),
        (0, 60, 230), (0, 140, 230), (0, 200, 230), (230, 0, 180),
    ]
    overlay = canvas.copy()
    order = [f"{i:02d}" for i in range(1, 14)]
    for idx, s in enumerate(order):
        tr = georef[s]
        col = palette[idx % len(palette)]
        for p in all_data[s]["parcels"]:
            arr = np.asarray(p["rings"][0], dtype=np.float64)
            e, n = transform_pts(arr, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            px = to_px_arr(np.column_stack([e, n]))
            cv2.fillPoly(overlay, [px], col)
            cv2.polylines(canvas, [px], True, tuple(max(0, c - 60) for c in col), 1)
    blended = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)

    # Draw sheet labels
    for idx, s in enumerate(order):
        tr = georef[s]
        pts = np.array([p["rep_pt"] for p in all_data[s]["parcels"]], dtype=np.float64)
        e, n = transform_pts(pts, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        me, mn = float(np.median(e)), float(np.median(n))
        c, r = int(round((me - x0) / res)), int(round((y1 - mn) / res))
        if 0 <= c < W and 0 <= r < H:
            cv2.putText(blended, f"M{s}", (c - 16, r + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(blended, f"M{s}", (c - 16, r + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw address points as tiny dark red dots
    for _, pt in G.load_addresses_utm():
        if x0 <= pt.x <= x1 and y0 <= pt.y <= y1:
            c, r = int(round((pt.x - x0) / res)), int(round((y1 - pt.y) / res))
            cv2.circle(blended, (c, r), 2, (0, 0, 180), -1)

    cv2.putText(blended, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)
    print(f"Wrote {out_path} ({W}x{H})")


def main():
    C.ensure_dirs()
    roll_ex, roll_lo = build_roll_index()
    addr_ex, addr_st = build_address_index()
    print(f"Address index: exact={len(addr_ex)} stem={len(addr_st)}")

    ox, oy, res, dt_road, dt_bdy, cousub = make_distance_transforms()
    all_data = {s: json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json"))) for s in C.ALL_SHEETS}
    georef = {}

    for s in C.ALL_SHEETS:
        data = all_data[s]
        gcps = match_sheet_gcps(s, data, roll_ex, roll_lo, addr_ex, addr_st)
        pts = np.array([p["rep_pt"] for p in data["parcels"]], dtype=np.float64)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        init_sc = C.M_PER_FT / float(data["scale_pt_per_ft"])
        init_th = float(data["north_arrow_cw_deg"])
        if len(gcps) >= 5:
            if s in ("10", "11", "12"):
                # Village insets have a ~49° drafted north arrow, verify exact rotation freely
                tr = fit_rigid_ransac(gcps, cx, cy, init_sc, init_th,
                                      allow_theta_delta=60.0, allow_scale_frac=0.10,
                                      theta_search=(-10.0, 70.0, 1.0))
            elif s == "13":
                tr = fit_rigid_ransac(gcps, cx, cy, init_sc, init_th,
                                      allow_theta_delta=12.0, allow_scale_frac=0.10,
                                      theta_search=(init_th - 10.0, init_th + 10.0, 1.0))
            else:
                tr = fit_rigid_ransac(gcps, cx, cy, init_sc, init_th,
                                      allow_theta_delta=3.0, allow_scale_frac=0.03)
            # Verify tight inlier fraction; print diagnostics
            print(f"map {s}: gcps={tr['n_gcps']:2d} inliers={tr['n_tight_inliers']:2d} med={tr['median_res_m']:5.1f}m p75={tr['p75_res_m']:5.1f}m dtheta={tr['theta_delta_deg']:+.2f}° sc_ratio={tr['scale_ratio_vs_calib']:.4f} ({tr['method']})")
        else:
            print(f"map {s}: only {len(gcps)} address GCPs -> chamfer matching against TIGER!")
            tr = fit_chamfer_map09(data, georef, ox, oy, res, dt_road, dt_bdy, cousub)
            # Refine with the few GCPs if any match tightly
            if gcps:
                pe, pn = transform_pts(np.array([g[0] for g in gcps]), tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                dists = [round(float(math.hypot(g[1][0]-pe[i], g[1][1]-pn[i])), 1) for i, g in enumerate(gcps)]
                print(f"   chamfer score={tr['chamfer_score']} | {len(gcps)} check GCP residuals (m): {dists}")
                good = [(gcps[i], dists[i]) for i in range(len(gcps)) if dists[i] < 400]
                if len(good) >= 2:
                    de = float(np.median([g[1][0]-pe[i] for i, g in enumerate(gcps) if dists[i] < 400]))
                    dn = float(np.median([g[1][1]-pn[i] for i, g in enumerate(gcps) if dists[i] < 400]))
                    tr["e0"] += de
                    tr["n0"] += dn
                    print(f"   applied GCP translation tweak: ({de:+.1f}, {dn:+.1f}) m")
        georef[s] = tr

    # Save georef.json
    gp = os.path.join(C.WORK_DIR, "georef.json")
    with open(gp, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Saved {gp}")

    # Render full town + zoomed village (10/11/12) + Swan Lake (13) QA overlays
    render_overlay(georef, all_data, cousub, os.path.join(C.QA_DIR, "georef_full.png"), title="Frankfort ME - All 13 Maps vs TIGER + Addresses")

    # Village zoom around Map 10/11/12 extents
    ve, vn = [], []
    for s in ("10", "11", "12"):
        tr = georef[s]
        pts = np.array([p["rep_pt"] for p in all_data[s]["parcels"]], dtype=np.float64)
        e, n = transform_pts(pts, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        ve.extend(e.tolist()); vn.extend(n.tolist())
    render_overlay(georef, all_data, cousub, os.path.join(C.QA_DIR, "georef_village.png"),
                   bounds=(min(ve)-250, min(vn)-250, max(ve)+250, max(vn)+250),
                   title="Frankfort Village Insets (M10/M11/M12 over M06)")

    # Swan Lake zoom around Map 13
    tr = georef["13"]
    pts = np.array([p["rep_pt"] for p in all_data["13"]["parcels"]], dtype=np.float64)
    le, ln = transform_pts(pts, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
    render_overlay(georef, all_data, cousub, os.path.join(C.QA_DIR, "georef_swan_lake.png"),
                   bounds=(min(le)-250, min(ln)-250, max(le)+250, max(ln)+250),
                   title="Swan Lake Inset (M13 over M01)")


if __name__ == "__main__":
    main()
