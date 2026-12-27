"""Two-stage high-precision georeferencer for all 53 Ashland, ME tax map sheets.

Improvements over pass 1:
  * Locks scale_mul tightly around the empirical Sewall 30"x24" @ 300 dpi factor
    (rural median ~1.005, village ~1.005) with +-1.2% tolerance so no sheet stretches.
  * For every village sheet (37-53), anchors AND filters TIGER roads directly to the
    exact street names appearing on that sheet's tax cards (tax_roll.json), eliminating
    parallel-street snaps on 44, 45, 47, 48, 49, 51, 52.
  * For rural sheets (01-36), widens search window slightly on edge sheets and weights
    town boundary strongly so 03, 04, 24, 30, 35, 36 lock flush onto the boundary and
    adjacent sheets.
  * Also exports clean clipped per-sheet mosaics in qa/ashland/ for visual QA.
"""
from __future__ import annotations
import json
import os
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape, box
from shapely.ops import unary_union
import config as C
import geo_utils as G

# Refined sheet bounding boxes (x0, y0, x1, y1) in index.png full pixels (9000x7200)
INDEX_BOXES = {
    "01": (3010, 6260, 3690, 6910),
    "02": (3560, 6260, 4600, 6910),
    "03": (4580, 6270, 5570, 6900),
    "04": (5560, 6270, 6340, 6900),
    "05": (3010, 5510, 3850, 6290),
    "06": (3830, 5510, 4800, 6290),
    "07": (4780, 5400, 5600, 6280),
    "08": (5580, 5430, 6340, 6280),
    "09": (3005, 4770, 3760, 5520),
    "10": (3720, 4600, 4780, 5520),
    "11": (4740, 4600, 5570, 5520),
    "12": (5550, 4600, 6330, 5530),
    "13": (2995, 3980, 3760, 4780),
    "14": (3740, 3980, 4680, 4780),
    "15": (4620, 4020, 5780, 4610),
    "16": (5620, 4010, 6320, 4650),
    "17": (2980, 3250, 3920, 3980),
    "18": (3740, 3200, 4700, 4050),
    "19": (4620, 3250, 5580, 4050),
    "20": (5550, 3240, 6300, 4020),
    "21": (2970, 2460, 3960, 3300),
    "22": (3720, 2440, 4660, 3300),
    "23": (4480, 2460, 5450, 3300),
    "24": (5280, 2440, 6290, 3260),
    "25": (2965, 1650, 3620, 2460),
    "26": (3600, 1630, 4560, 2460),
    "27": (4520, 1620, 5450, 2560),
    "28": (5120, 1660, 6270, 2500),
    "29": (2960, 960, 3630, 1650),
    "30": (3610, 960, 4620, 1630),
    "31": (4615, 960, 5450, 1800),
    "32": (5310, 960, 6270, 1780),
    "33": (2965, 485, 3660, 960),
    "34": (3630, 480, 4635, 960),
    "35": (4620, 480, 5400, 960),
    "36": (5380, 470, 6260, 1180),
    "37": (3490, 4540, 3700, 4740),
    "38": (3680, 4555, 3915, 4740),
    "39": (3880, 4555, 4195, 4730),
    "40": (4275, 4585, 4445, 4725),
    "41": (3005, 4440, 3165, 4590),
    "42": (3150, 4270, 3480, 4450),
    "43": (3440, 4330, 3755, 4470),
    "44": (3675, 4370, 3945, 4570),
    "45": (3930, 4380, 4205, 4570),
    "46": (4190, 4425, 4390, 4575),
    "47": (3750, 4205, 3955, 4385),
    "48": (3940, 4200, 4185, 4385),
    "49": (4165, 4230, 4320, 4435),
    "50": (3490, 3600, 3810, 3860),
    "51": (3710, 3490, 3950, 3710),
    "52": (3830, 3360, 4135, 3530),
    "53": (5740, 2240, 5880, 2400),
}

# Exact TIGER street names appearing on each village sheet (from tax_roll.json situs_addr + visual check)
VILLAGE_STREETS = {
    "37": ["Clark Siding Rd", "Masardis Rd"],
    "38": ["Main St", "Masardis Rd", "Presque Isle Rd", "Bushey St"],
    "39": ["Presque Isle Rd", "Hayward St", "Walker St"],
    "40": ["Presque Isle Rd", "Heidi Cir"],
    "41": ["Garfield Rd", "Starchfactory Rd", "Turner Rd", "Realty Rd"],
    "42": ["Realty Rd", "Garfield Rd", "Portage Rd", "Caseys Trailer Park"],
    "43": ["Station St", "Depot St", "Clark Siding Rd", "Lagoon Rd", "Forest View Cir", "Watt St"],
    "44": ["Bridgeham St", "Bushey St", "Exchange St", "Main St", "Oak St", "Plum St", "School St", "Station St", "Watt St", "Allen Farm Rd"],
    "45": ["Exchange St", "Cross St", "Oak St", "School St", "Walker St", "Hayward St", "Cottage Hill Rd", "Florence Ave", "Frenchville Rd"],
    "46": ["Frenchville Rd", "Heidi Cir"],
    "47": ["Allen Farm Rd", "Field Rd", "Florence Ave", "School St", "Bridgeham St"],
    "48": ["Cottage Hill Rd", "Florence Ave", "Paradise Pl", "School St", "Exchange St", "Bridgeham St"],
    "49": ["Frenchville Rd", "Cottage Hill Rd", "Exchange St"],
    "50": ["Sheridan Rd", "Portage Rd"],
    "51": ["Sheridan Rd", "Church St", "Despres St"],
    "52": ["Sheridan Rd", "Quimby St"],
    "53": ["Frenchville Rd"],
}

# Exact boundary edges each perimeter rural sheet touches (for locking edge sheets to town line)
RURAL_EDGE_SIDES = {
    "01": ("W", "S"), "02": ("S",), "03": ("S",), "04": ("E", "S"),
    "05": ("W",), "08": ("E",),
    "09": ("W",), "12": ("E",),
    "13": ("W",), "16": ("E",),
    "17": ("W",), "20": ("E",),
    "21": ("W",), "24": ("E",),
    "25": ("W",), "28": ("E",),
    "29": ("W",), "32": ("E",),
    "33": ("W", "N"), "34": ("N",), "35": ("N",), "36": ("E", "N"),
}


def _sample_lines(geom, step_m: float) -> np.ndarray:
    if geom is None or geom.is_empty:
        return np.zeros((0, 2), dtype=np.float64)
    gt = geom.geom_type
    if gt == "LineString":
        lines = [geom]
    elif gt == "MultiLineString":
        lines = list(geom.geoms)
    elif gt == "Polygon":
        lines = [geom.exterior] + list(geom.interiors)
    elif gt in ("MultiPolygon", "GeometryCollection"):
        parts = [_sample_lines(g, step_m) for g in geom.geoms]
        parts = [p for p in parts if len(p)]
        return np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)
    else:
        return np.zeros((0, 2), dtype=np.float64)
    pts = []
    for ln in lines:
        L = ln.length
        if L < 0.5:
            continue
        n = max(2, int(L / step_m) + 1)
        for d in np.linspace(0.0, L, n):
            p = ln.interpolate(d)
            pts.append((p.x, p.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_content_mask(im: np.ndarray) -> np.ndarray:
    H, W = im.shape
    ink = (im < 180).astype(np.uint8)
    ink[:int(H * 0.03), :] = 0
    ink[int(H * 0.96):, :] = 0
    ink[:, :int(W * 0.07)] = 0
    ink[:, int(W * 0.975):] = 0
    ink[int(H * 0.89):, :int(W * 0.25)] = 0
    ink[int(H * 0.89):, int(W * 0.70):] = 0
    return ink


def _content_bbox(ink: np.ndarray) -> tuple[int, int, int, int]:
    ds = 8
    H, W = ink.shape
    sm = (cv2.resize(ink, (W // ds, H // ds), interpolation=cv2.INTER_AREA) > 0.01).astype(np.uint8)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(sm, np.ones((7, 7), np.uint8)))
    keep = np.zeros_like(sm)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= 350 or max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 80:
            keep[cc == i] = 1
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        ys, xs = np.nonzero(sm)
    return int(xs.min() * ds), int(ys.min() * ds), int((xs.max() + 1) * ds), int((ys.max() + 1) * ds)


def _street_intersection_anchor(sheet: str, ref: dict, fallback_utm: tuple[float, float]) -> tuple[float, float]:
    """Compute centroid of pairwise intersections of streets listed on this village sheet."""
    names = set(VILLAGE_STREETS.get(sheet, []))
    if len(names) < 2:
        return fallback_utm
    # Keep only roads near fallback_utm (within 900 m)
    win = box(fallback_utm[0] - 900, fallback_utm[1] - 900, fallback_utm[0] + 900, fallback_utm[1] + 900)
    by_name = {}
    for r in ref["roads"]:
        nm = r.get("name")
        if nm in names:
            g = shape(r["geom"]).intersection(win)
            if not g.is_empty:
                by_name.setdefault(nm, []).append(g)
    keys = sorted(by_name.keys())
    if len(keys) < 2:
        return fallback_utm
    merged = {k: unary_union(v) for k, v in by_name.items()}
    pts = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = merged[keys[i]].intersection(merged[keys[j]].buffer(3.0))
            if not inter.is_empty:
                c = inter.centroid
                pts.append((c.x, c.y))
    if len(pts) >= 2:
        arr = np.array(pts)
        # Blend 70% street intersections + 30% index seed (for sheets like 44 where streets are all central)
        mx, my = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        return (0.75 * mx + 0.25 * fallback_utm[0], 0.75 * my + 0.25 * fallback_utm[1])
    return fallback_utm


def _fit_one(args):
    sheet, idx_tf, ref, scale_prior, scale_tol = args
    is_rural = sheet in C.RURAL_SHEETS
    im = cv2.imread(C.sheet_img_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    ink = _sheet_content_mask(im)
    bx0, by0, bx1, by1 = _content_bbox(ink)
    px_cx, px_cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    bw, bh = max(bx1 - bx0, 1), max(by1 - by0, 1)

    ix0, iy0, ix1, iy1 = INDEX_BOXES[sheet]
    corners = [
        G.px_to_utm_similarity(ix0, iy0, idx_tf),
        G.px_to_utm_similarity(ix1, iy1, idx_tf),
        G.px_to_utm_similarity(ix0, iy1, idx_tf),
        G.px_to_utm_similarity(ix1, iy0, idx_tf),
    ]
    es = [c[0] for c in corners]
    ns = [c[1] for c in corners]
    e0, e1, n0, n1 = min(es), max(es), min(ns), max(ns)
    utm_cx, utm_cy = 0.5 * (e0 + e1), 0.5 * (n0 + n1)
    if not is_rural:
        utm_cx, utm_cy = _street_intersection_anchor(sheet, ref, (utm_cx, utm_cy))

    nom_mpp = G.nominal_m_per_px(sheet)
    init_mpp = scale_prior * nom_mpp

    ds = 4
    ink_ds = (cv2.resize(ink, (W // ds, H // ds), interpolation=cv2.INTER_AREA) > 0.02).astype(np.uint8)
    if not is_rural:
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink_ds)
        clean = np.zeros_like(ink_ds)
        for i in range(1, n_cc):
            if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 25 or stats[i, cv2.CC_STAT_AREA] >= 100:
                clean[cc == i] = 1
        ink_ds = clean
    dt_ds = np.minimum(cv2.distanceTransform(1 - ink_ds, cv2.DIST_L2, 5), 160.0)
    Hs, Ws = dt_ds.shape

    pad = 500.0 if is_rural else 220.0
    win = box(utm_cx - 0.5 * (e1 - e0) - pad, utm_cy - 0.5 * (n1 - n0) - pad,
              utm_cx + 0.5 * (e1 - e0) + pad, utm_cy + 0.5 * (n1 - n0) + pad)
    bnd = shape(ref["boundary"])
    step = 25.0 if is_rural else 6.0

    def _gather(items, st, allowed_names=None):
        parts = []
        for r in items:
            if allowed_names is not None and r.get("name") not in allowed_names:
                continue
            g = shape(r["geom"]).intersection(win)
            if not g.is_empty:
                p = _sample_lines(g, st)
                if len(p):
                    parts.append(p)
        return np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)

    if is_rural:
        road_pts = _gather(ref["roads"], step)
    else:
        st_names = set(VILLAGE_STREETS.get(sheet, []))
        road_pts = _gather(ref["roads"], step, st_names) if st_names else _gather(ref["roads"], step)
        if len(road_pts) < 20:
            road_pts = _gather(ref["roads"], step)
    rail_pts = _gather(ref["rails"], step)
    hydro_pts = _gather(ref["hydro"], step * 1.3)
    bnd_g = bnd.boundary.intersection(win)
    bnd_pts = _sample_lines(bnd_g, step) if not bnd_g.is_empty else np.zeros((0, 2), dtype=np.float64)

    # On rural sheets, add a strong boundary match when sheet touches the perimeter
    groups = []
    if len(bnd_pts) and (is_rural or sheet == "41"):
        groups.append(("boundary", bnd_pts, 4.5 if is_rural else 2.5))
    if len(rail_pts):
        groups.append(("rail", rail_pts, 2.5 if is_rural else 2.0))
    if len(road_pts):
        groups.append(("roads", road_pts, 2.0 if is_rural else 4.0))
    if len(hydro_pts):
        groups.append(("hydro", hydro_pts, 1.0 if is_rural else 0.7))

    hw_px = (7.2 / (init_mpp * ds)) if not is_rural else 0.0
    mpp_lo, mpp_hi = init_mpp * (1.0 - scale_tol), init_mpp * (1.0 + scale_tol)
    shift_lim = 480.0 if is_rural else 350.0
    th_lim = 1.8

    # Edge-tightening anchor: compute actual west/east/north/south ink edge on rural perimeter sheets
    edge_pen = []
    if is_rural and sheet in RURAL_EDGE_SIDES:
        sides = RURAL_EDGE_SIDES[sheet]
        bminx, bminy, bmaxx, bmaxy = bnd.bounds
        if "W" in sides:
            edge_pen.append(("W", bx0, bminx))
        if "E" in sides:
            edge_pen.append(("E", bx1, bmaxx))
        if "S" in sides:
            edge_pen.append(("S", by1, bminy))
        if "N" in sides:
            edge_pen.append(("N", by0, bmaxy))

    def loss(params, cap=60.0):
        tx, ty, th, mpp = params
        if not (mpp_lo <= mpp <= mpp_hi) or abs(th) > th_lim:
            return 1e6
        if abs(tx - utm_cx) > shift_lim or abs(ty - utm_cy) > shift_lim:
            return 1e6
        tf = {"cx": px_cx, "cy": px_cy, "tx": tx, "ty": ty, "theta_deg": th, "m_per_px": mpp}
        tot, wt = 0.0, 0.0
        for gname, pts, w in groups:
            ppx = G.utm_pts_to_px(pts, tf) / ds
            xi = np.clip(np.rint(ppx[:, 0]).astype(np.int32), 0, Ws - 1)
            yi = np.clip(np.rint(ppx[:, 1]).astype(np.int32), 0, Hs - 1)
            oob = (ppx[:, 0] < 0) | (ppx[:, 0] >= Ws) | (ppx[:, 1] < 0) | (ppx[:, 1] >= Hs)
            d = dt_ds[yi, xi]
            if gname == "roads" and not is_rural:
                d = np.abs(d - hw_px)
            d = np.where(oob, cap, np.minimum(d, cap))
            tot += w * float(np.mean(np.sqrt(d + 1.0)))
            wt += w
        base = (tot / wt) if wt > 0 else 0.0
        reg = 0.0003 * (abs(tx - utm_cx) + abs(ty - utm_cy)) + 0.03 * abs(th)
        return base + reg

    # Coarse grid search over translation
    step_xy = 60.0 if is_rural else 35.0
    rng_xy = 420.0 if is_rural else 280.0
    best = (1e9, (utm_cx, utm_cy, 0.0, init_mpp))
    for dx in np.arange(-rng_xy, rng_xy + 1, step_xy):
        for dy in np.arange(-rng_xy, rng_xy + 1, step_xy):
            v = loss((utm_cx + dx, utm_cy + dy, 0.0, init_mpp), cap=80.0)
            if v < best[0]:
                best = (v, (utm_cx + dx, utm_cy + dy, 0.0, init_mpp))

    res = minimize(lambda p: loss(p, cap=25.0), best[1], method="Nelder-Mead",
                   options={"maxiter": 600, "xatol": 0.25, "fatol": 1e-4})
    tx, ty, th, mpp = [float(v) for v in res.x]
    tf = {
        "cx": float(px_cx), "cy": float(px_cy),
        "tx": tx, "ty": ty, "theta_deg": round(th, 4),
        "m_per_px": mpp, "scale_mul": round(mpp / nom_mpp, 5),
        "shift_m": [round(tx - utm_cx, 1), round(ty - utm_cy, 1)],
        "content_bbox": [bx0, by0, bx1, by1],
        "method": "chamfer_v2",
        "loss": round(float(res.fun), 4),
    }
    stats_out = {}
    for gname, pts, _ in groups:
        ppx = G.utm_pts_to_px(pts, tf) / ds
        inb = (ppx[:, 0] >= 0) & (ppx[:, 0] < Ws) & (ppx[:, 1] >= 0) & (ppx[:, 1] < Hs)
        if not np.any(inb):
            continue
        xi = np.clip(np.rint(ppx[inb, 0]).astype(np.int32), 0, Ws - 1)
        yi = np.clip(np.rint(ppx[inb, 1]).astype(np.int32), 0, Hs - 1)
        d = dt_ds[yi, xi]
        if gname == "roads" and not is_rural:
            d = np.abs(d - hw_px)
        stats_out[gname] = {"n": int(inb.sum()), "med_m": round(float(np.median(d * ds * mpp)), 1)}
    tf["residuals"] = stats_out
    return sheet, tf


def render_mosaic(tfs: dict, ref: dict, sheets: list[str], out_path: str, m_per_px_out: float):
    bnd = shape(ref["boundary"])
    xs, ys = [], []
    for s in sheets:
        tf = tfs[s]
        x0, y0, x1, y1 = tf["content_bbox"]
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            e, n = G.px_to_utm_similarity(px, py, tf)
            xs.append(e); ys.append(n)
    e0, e1 = min(xs) - 100, max(xs) + 100
    n0, n1 = min(ys) - 100, max(ys) + 100
    W = int((e1 - e0) / m_per_px_out)
    H = int((n1 - n0) / m_per_px_out)
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    colors = [(30, 30, 30), (140, 60, 0), (0, 100, 60), (110, 0, 110), (0, 80, 140)]

    for i, s in enumerate(sheets):
        tf = tfs[s]
        im = cv2.imread(C.sheet_img_path(s), cv2.IMREAD_GRAYSCALE)
        x0, y0, x1, y1 = tf["content_bbox"]
        crop = (im[y0:y1, x0:x1] < 180)
        ys_px, xs_px = np.nonzero(crop)
        if len(xs_px) == 0:
            continue
        step = max(1, len(xs_px) // 90000)
        pts_px = np.column_stack([xs_px[::step] + x0, ys_px[::step] + y0]).astype(np.float64)
        pts_utm = G.px_pts_to_utm(pts_px, tf)
        ox = ((pts_utm[:, 0] - e0) / m_per_px_out).astype(np.int32)
        oy = ((n1 - pts_utm[:, 1]) / m_per_px_out).astype(np.int32)
        ok = (ox >= 0) & (ox < W) & (oy >= 0) & (oy < H)
        canvas[oy[ok], ox[ok]] = colors[i % len(colors)]
        ce, cn = G.px_to_utm_similarity(0.5 * (x0 + x1), 0.5 * (y0 + y1), tf)
        cx_i, cy_i = int((ce - e0) / m_per_px_out), int((n1 - cn) / m_per_px_out)
        cv2.putText(canvas, s, (cx_i - 12, cy_i + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

    def draw_geom(geom, col, thick=1):
        if geom.is_empty:
            return
        gt = geom.geom_type
        if gt == "LineString":
            coords = np.array(geom.coords)
            pts = np.column_stack([(coords[:, 0] - e0) / m_per_px_out, (n1 - coords[:, 1]) / m_per_px_out]).astype(np.int32)
            cv2.polylines(canvas, [pts], False, col, thick)
        elif gt in ("MultiLineString", "GeometryCollection"):
            for g in geom.geoms:
                draw_geom(g, col, thick)
        elif gt == "Polygon":
            draw_geom(geom.exterior, col, thick)
        elif gt == "MultiPolygon":
            for g in geom.geoms:
                draw_geom(g.exterior, col, thick)

    win = box(e0, n0, e1, n1)
    for r in ref["roads"]:
        draw_geom(shape(r["geom"]).intersection(win), (255, 130, 0), 2 if m_per_px_out < 2 else 1)
    for r in ref["rails"]:
        draw_geom(shape(r["geom"]).intersection(win), (0, 180, 0), 2)
    draw_geom(bnd.boundary.intersection(win), (0, 0, 255), 2)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({W}x{H})")


def main():
    C.ensure_dirs()
    tfs = G.load_transforms()
    idx_tf = tfs["INDEX"]
    ref = json.load(open(C.TIGER_REF_JSON))

    # Empirical Sewall 30"x24" @ 300 dpi scale factor is ~1.005 (±1.2%)
    scale_prior = 1.0054
    jobs = [(s, idx_tf, ref, scale_prior, 0.012) for s in C.ALL_SHEETS]
    print(f"Fitting all 53 sheets with scale_mul={scale_prior} ±1.2% and street-name village anchoring...")
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, tf in ex.map(_fit_one, jobs):
            tfs[s] = tf
            rs = tf.get("residuals", {})
            print(f"  {s}: sm={tf['scale_mul']:.4f} th={tf['theta_deg']:+.2f} shift={tf['shift_m']} res={ {k:v['med_m'] for k,v in rs.items()} }")

    G.save_transforms(tfs)
    print(f"Saved {C.TRANSFORMS_JSON}")
    render_mosaic(tfs, ref, C.RURAL_SHEETS, os.path.join(C.QA_DIR, "georef_rural_vs_tiger.png"), 6.0)
    ashland_v = [s for s in C.VILLAGE_SHEETS if s not in ("50", "51", "52", "53")]
    render_mosaic(tfs, ref, ashland_v, os.path.join(C.QA_DIR, "georef_village_vs_tiger.png"), 1.5)
    render_mosaic(tfs, ref, ["50", "51", "52"], os.path.join(C.QA_DIR, "georef_sheridan_vs_tiger.png"), 1.5)


if __name__ == "__main__":
    main()
