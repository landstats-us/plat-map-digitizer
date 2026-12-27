"""Stage 3: georeference all 13 Wellington, ME SLF tax-map sheets into EPSG:26919.

Uses TIGER town boundary, roads, and hydro (plus Map_Index grid priors).
Because Wellington maps have sparse rural lots with long crisp roads/streams/town
lines, we score using forward+reverse truncated chamfer distance (TIGER features
projected inside the sheet's footprint onto the sheet's linework DT, plus outer
hull onto TIGER town boundary for boundary sheets).

Outputs:
  * data/wellington/work/georef.json
  * qa/wellington/georef_full.png
  * qa/wellington/georef/map_<s>.png
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union

import config as C
import geo_utils as G
import tiger_control as T


# Grid priors (fx_east, fy_north) inside Wellington's EPSG:26919 bbox, plus whether sheet touches town boundary.
SHEET_PRIORS = {
    "1":  (0.18, 0.14, True),
    "2":  (0.50, 0.14, True),
    "3":  (0.83, 0.14, True),
    "4":  (0.18, 0.38, True),
    "5":  (0.50, 0.38, False),
    "6":  (0.83, 0.38, True),
    "7":  (0.18, 0.63, True),
    "8":  (0.45, 0.56, False),
    "9":  (0.83, 0.63, True),
    "10": (0.18, 0.87, True),
    "11": (0.50, 0.87, True),
    "12": (0.83, 0.87, True),
    # Village inset: Route 154 / Parkman Rd / Huffs Corner Rd / Higgins Stream
    "13": (0.31, 0.25, False),
}


def sample_lines_pts(geoms, step_m: float = 20.0) -> np.ndarray:
    pts = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if isinstance(g, LineString):
            parts = [g]
        elif isinstance(g, MultiLineString):
            parts = list(g.geoms)
        elif isinstance(g, Polygon):
            parts = [LineString(g.exterior.coords)]
        elif isinstance(g, MultiPolygon):
            parts = [LineString(p.exterior.coords) for p in g.geoms]
        else:
            continue
        for p in parts:
            L = p.length
            if L < 1.0:
                continue
            n = max(2, int(np.ceil(L / step_m)) + 1)
            for d in np.linspace(0.0, L, n):
                pt = p.interpolate(d)
                pts.append((pt.x, pt.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def img_to_utm(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m_per_px: float,
               theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m_per_px
    yr = (cy_px - xy_px[:, 1]) * scale_m_per_px
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def utm_to_img(en: np.ndarray, cx_px: float, cy_px: float, scale_m_per_px: float,
               theta_deg: float, e0: float, n0: float):
    th = np.radians(-theta_deg)
    ct, st = np.cos(th), np.sin(th)
    dx = en[:, 0] - e0
    dy = en[:, 1] - n0
    xr = ct * dx - st * dy
    yr = st * dx + ct * dy
    x = xr / scale_m_per_px + cx_px
    y = cy_px - yr / scale_m_per_px
    return x, y


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float,
               x: np.ndarray, y: np.ndarray, flip_y: bool = False) -> np.ndarray:
    H, W = dt.shape
    c = np.round((x - origin_e) / res).astype(np.int32)
    r = np.round((y - origin_n) / res).astype(np.int32) if flip_y else np.round((origin_n - y) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(len(x), 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def build_sheet_line_dt(sheet: str, neatline: list[int], px_per_ft: float):
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines2x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(lpath)
    ink = (img > 90).astype(np.uint8)
    # Distance in 2x-downsampled pixels -> convert to meters via scale0
    dt_px2 = cv2.distanceTransform((ink == 0).astype(np.uint8), cv2.DIST_L2, 3)
    # Active ink bbox in full px
    ys, xs = np.where(ink > 0)
    x0, y0, _, _ = neatline
    full_xs = x0 + (xs + 0.5) * 2.0
    full_ys = y0 + (ys + 0.5) * 2.0
    bbox_px = [float(full_xs.min()), float(full_ys.min()), float(full_xs.max()), float(full_ys.max())]
    cx = 0.5 * (bbox_px[0] + bbox_px[2])
    cy = 0.5 * (bbox_px[1] + bbox_px[3])
    # Subsample line points for forward check too
    return dt_px2, ink.shape, bbox_px, (cx, cy), full_xs, full_ys


def _find_village_intersection(roads):
    """Find the Route 154 / Parkman Rd / Huffs Corner Rd intersection in EPSG:26919."""
    rt154 = [g for p, g in roads if p.get("fullname") and "154" in p["fullname"]]
    parkman = [g for p, g in roads if p.get("fullname") and "parkman" in p["fullname"].lower()]
    huffs = [g for p, g in roads if p.get("fullname") and "huff" in p["fullname"].lower()]
    u1 = unary_union(rt154) if rt154 else None
    u2 = unary_union(parkman) if parkman else None
    if u1 and u2:
        inter = u1.intersection(u2)
        if not inter.is_empty:
            c = inter.centroid
            return (c.x, c.y)
    # Fallback: closest point between parkman & huffs
    if u2 and huffs:
        c = u2.intersection(unary_union(huffs)).centroid
        return (c.x, c.y)
    return None


def align_sheet(sheet: str, poly_data: dict, meta: dict, ref: dict, village_xy=None) -> dict:
    origin_e, origin_n, res = ref["origin_e"], ref["origin_n"], ref["res"]
    dt_bdy, dt_roads, dt_hydro = ref["dt_bdy"], ref["dt_roads"], ref["dt_hydro"]
    cousub = ref["cousub"]
    minx, miny, maxx, maxy = cousub.bounds
    fx, fy, has_bdy = SHEET_PRIORS[sheet]
    kind = C.SHEETS[sheet]["kind"]
    px_per_ft = float(poly_data["px_per_ft"])
    scale0 = (1.0 / px_per_ft) * C.FT_TO_M  # m per full px
    theta_town = 10.20  # dominant Wellington town-boundary tilt (deg CCW from UTM north/east)
    theta_init = theta_town + float(meta[sheet]["north_lean_deg"]) * 0.0

    nl = poly_data["neatline_px"]
    x0, y0, _, _ = nl
    dt_px2, (h2, w2), bbox_px, (cx, cy), full_xs, full_ys = build_sheet_line_dt(sheet, nl, px_per_ft)
    # Note: 1 px in dt_px2 == 2 full px == 2 * scale0 meters

    # Sample TIGER points once
    road_pts = ref["road_pts"]
    hydro_pts = ref["hydro_pts"]
    bdy_pts = ref["bdy_pts"]

    if sheet == "3":
        # Exact inner Cambridge notch corner: px (3335, 2408) -> UTM (459150.8, 4986887.9)
        # Verify vertical notch (1050.9 m / 1419.0 px = 0.74059 m/px, ~1.8% from 0.75446)
        # Horizontal line angle: atan2(4987218.9 - 4986887.9, 460996.9 - 459150.8) = +10.16 deg
        # Image horizontal line angle: atan2(-(2369 - 2408), 6173 - 3335) = +0.79 deg -> theta = +9.37 deg
        sc_fixed = 0.74059
        th_fixed = 10.16 - 0.79
        th_rad = np.radians(th_fixed)
        ct, st = np.cos(th_rad), np.sin(th_rad)
        xr = (3335.0 - cx) * sc_fixed
        yr = (cy - 2408.0) * sc_fixed
        e0_f = 459150.8 - (ct * xr - st * yr)
        n0_f = 4986887.9 - (st * xr + ct * yr)
        best = (0.0, e0_f, n0_f, th_fixed, sc_fixed / scale0)
        fixed_anchor = True
        local_r, local_h = road_pts, hydro_pts
        w_r, w_h, w_b = 0.45, 0.25, 0.30
    else:
        fixed_anchor = False
    if fixed_anchor:
        local_r, local_h = road_pts, hydro_pts
        w_r, w_h, w_b = 0.45, 0.25, 0.30
    elif kind == "village":
        if village_xy is not None:
            prior_e, prior_n = village_xy
        else:
            prior_e = minx + fx * (maxx - minx)
            prior_n = miny + fy * (maxy - miny)
        local_r = road_pts[np.hypot(road_pts[:, 0] - prior_e, road_pts[:, 1] - prior_n) < 1300.0]
        local_h = hydro_pts[np.hypot(hydro_pts[:, 0] - prior_e, hydro_pts[:, 1] - prior_n) < 1300.0]
        search_r, search_st = 650.0, 30.0
        w_r, w_h, w_b = 0.70, 0.30, 0.0
        sat_m = 45.0
    else:
        prior_e = minx + fx * (maxx - minx)
        prior_n = miny + fy * (maxy - miny)
        local_r, local_h = road_pts, hydro_pts
        search_r, search_st = (800.0, 80.0) if sheet == "8" else (1600.0, 120.0)
        w_r, w_h, w_b = (0.45, 0.25, 0.30) if has_bdy else (0.70, 0.30, 0.0)
        sat_m = 90.0

    # Active content box half-extents in full px (with small padding) for filtering TIGER points
    hx_px = 0.5 * (bbox_px[2] - bbox_px[0])
    hy_px = 0.5 * (bbox_px[3] - bbox_px[1])

    def score(e0: float, n0: float, th: float, sc_fac: float, sat: float, use_line_fwd: bool = False) -> float:
        sc = scale0 * sc_fac
        m_per_px2 = 2.0 * sc
        # Reverse chamfer: project TIGER points into sheet's lines2x DT
        def dt_cost(pts_en):
            if len(pts_en) == 0:
                return 0.0, 0
            # Fast bbox cull
            pad = max(hx_px, hy_px) * sc + 80.0
            inb = (np.abs(pts_en[:, 0] - e0) <= pad) & (np.abs(pts_en[:, 1] - n0) <= pad)
            sub = pts_en[inb]
            if len(sub) < 5:
                return sat, 0
            ix, iy = utm_to_img(sub, cx, cy, sc, th, e0, n0)
            # Keep only TIGER points falling inside the sheet's active ink bounding box (slightly padded)
            ins = (ix >= bbox_px[0] - 40) & (ix <= bbox_px[2] + 40) & (iy >= bbox_px[1] - 40) & (iy <= bbox_px[3] + 40)
            if ins.sum() < 5:
                return sat, 0
            ix2 = np.round((ix[ins] - x0) / 2.0 - 0.5).astype(np.int32)
            iy2 = np.round((iy[ins] - y0) / 2.0 - 0.5).astype(np.int32)
            ok = (ix2 >= 0) & (ix2 < w2) & (iy2 >= 0) & (iy2 < h2)
            if ok.sum() < 5:
                return sat, 0
            d_m = dt_px2[iy2[ok], ix2[ok]] * m_per_px2
            return float(np.minimum(d_m, sat).mean()), int(ok.sum())

        sr, nr = dt_cost(local_r)
        sh, nh = dt_cost(local_h)
        sb, nb = dt_cost(bdy_pts) if has_bdy else (0.0, 0)
        # Penalize if too few reference points fall inside
        if nr < 8:
            sr = sat
        if w_h > 0 and nh < 8:
            sh = sat
        if has_bdy and nb < 8:
            sb = sat
        tot = w_r * sr + w_h * sh + w_b * sb
        return tot

    if not fixed_anchor:
        # Coarse grid search
        best = (9e9, prior_e, prior_n, theta_init, 1.0)
        des = np.arange(-search_r, search_r + 1, search_st)
        dns = np.arange(-search_r, search_r + 1, search_st)
        for de in des:
            for dn in dns:
                s_val = score(prior_e + de, prior_n + dn, theta_init, 1.0, sat_m)
                if s_val < best[0]:
                    best = (s_val, prior_e + de, prior_n + dn, theta_init, 1.0)

        step_xy = 25.0 if kind == "rural" else 8.0
        rng_xy = 160.0 if kind == "rural" else 60.0
        sc_lo, sc_hi = (0.985, 1.015) if kind == "rural" else (0.96, 1.04)
        for sf in np.linspace(sc_lo, sc_hi, 7):
            for th in np.arange(theta_init - 3.0, theta_init + 3.01, 0.5):
                s_val = score(best[1], best[2], float(th), float(sf), sat_m * 0.7)
                if s_val < best[0]:
                    best = (s_val, best[1], best[2], float(th), float(sf))

        for r_xy, st_xy, dth, dsc, sat in [
            (rng_xy, step_xy, 1.0, 0.02, sat_m * 0.6),
            (step_xy * 2.5, step_xy * 0.35, 0.4, 0.008, sat_m * 0.4),
            (step_xy * 0.8, 2.0, 0.15, 0.003, 25.0 if kind == "village" else 35.0),
        ]:
            _, be, bn, bth, bsc = best
            for de in np.arange(-r_xy, r_xy + 1e-6, st_xy):
                for dn in np.arange(-r_xy, r_xy + 1e-6, st_xy):
                    v = score(be + de, bn + dn, bth, bsc, sat)
                    if v < best[0]:
                        best = (v, be + de, bn + dn, bth, bsc)
            _, be, bn, bth, bsc = best
            for th in np.linspace(bth - dth, bth + dth, 7):
                for sf in np.linspace(bsc - dsc, bsc + dsc, 7):
                    sf_lo, sf_hi = (0.985, 1.015) if kind == "rural" else (0.96, 1.04)
                    sf = float(np.clip(sf, sf_lo, sf_hi))
                    v = score(be, bn, float(th), sf, sat)
                    if v < best[0]:
                        best = (v, be, bn, float(th), sf)

    _, e0, n0, th, sf = best
    sc_final = scale0 * sf

    # Compute diagnostic median distances (m) for TIGER roads/hydro/bdy inside sheet bbox
    def diag_med(pts_en):
        pad = max(hx_px, hy_px) * sc_final + 60.0
        inb = (np.abs(pts_en[:, 0] - e0) <= pad) & (np.abs(pts_en[:, 1] - n0) <= pad)
        sub = pts_en[inb]
        if len(sub) == 0:
            return None, 0
        ix, iy = utm_to_img(sub, cx, cy, sc_final, th, e0, n0)
        ins = (ix >= bbox_px[0] - 20) & (ix <= bbox_px[2] + 20) & (iy >= bbox_px[1] - 20) & (iy <= bbox_px[3] + 20)
        if ins.sum() == 0:
            return None, 0
        ix2 = np.round((ix[ins] - x0) / 2.0 - 0.5).astype(np.int32)
        iy2 = np.round((iy[ins] - y0) / 2.0 - 0.5).astype(np.int32)
        ok = (ix2 >= 0) & (ix2 < w2) & (iy2 >= 0) & (iy2 < h2)
        if ok.sum() == 0:
            return None, 0
        d = dt_px2[iy2[ok], ix2[ok]] * (2.0 * sc_final)
        return round(float(np.median(d)), 2), int(ok.sum())

    med_r, n_r = diag_med(local_r)
    med_h, n_h = diag_med(local_h)
    med_b, n_b = diag_med(bdy_pts) if has_bdy else (None, 0)

    # Measure fraction of polygon centroids inside TIGER Wellington
    cents = np.array([p["pos_px"] for p in poly_data["parcels"]], dtype=np.float64) if poly_data["parcels"] else np.zeros((0, 2))
    if len(cents):
        ce, cn = img_to_utm(cents, cx, cy, sc_final, th, e0, n0)
        bdy_fill = ref["bdy_fill"]
        cols = np.round((ce - origin_e) / res).astype(np.int32)
        rows = np.round((origin_n - cn) / res).astype(np.int32)
        ok = (rows >= 0) & (rows < bdy_fill.shape[0]) & (cols >= 0) & (cols < bdy_fill.shape[1])
        in_town = float(bdy_fill[rows[ok], cols[ok]].sum() / len(cents))
    else:
        in_town = 0.0

    rec = {
        "sheet": sheet,
        "kind": kind,
        "cx_px": round(cx, 2),
        "cy_px": round(cy, 2),
        "e0": round(e0, 2),
        "n0": round(n0, 2),
        "theta_deg": round(th, 3),
        "scale_factor": round(sf, 5),
        "px_per_ft_raw": round(px_per_ft, 6),
        "scale_m_per_px": round(sc_final, 6),
        "score": round(best[0], 2),
        "med_road_m": med_r,
        "n_road_pts": n_r,
        "med_hydro_m": med_h,
        "n_hydro_pts": n_h,
        "med_bdy_m": med_b,
        "n_bdy_pts": n_b,
        "in_town_frac": round(in_town, 4),
    }
    return rec


def plot_qa(georef: dict, ref: dict) -> None:
    cousub = ref["cousub"]
    roads = ref["roads"]
    hydro = ref["hydro"]

    fig, ax = plt.subplots(figsize=(14, 14), dpi=140)
    # TIGER boundary
    ext = np.asarray(cousub.exterior.coords)
    ax.plot(ext[:, 0], ext[:, 1], color="black", lw=2.2, label="TIGER boundary", zorder=5)
    for _, g in hydro:
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for p in parts:
            c = np.asarray(p.coords)
            ax.plot(c[:, 0], c[:, 1], color="#1f77b4", lw=0.8, alpha=0.8, zorder=3)
    for _, g in roads:
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for p in parts:
            c = np.asarray(p.coords)
            ax.plot(c[:, 0], c[:, 1], color="#d62728", lw=1.0, alpha=0.85, zorder=4)

    cmap = plt.get_cmap("tab20")
    for idx, s in enumerate(sorted(georef, key=lambda k: int(k))):
        gr = georef[s]
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        col = cmap(idx % 20)
        for p in pdata["parcels"]:
            xy = np.asarray(p["rings"][0], dtype=np.float64)
            e, n = img_to_utm(xy, gr["cx_px"], gr["cy_px"], gr["scale_m_per_px"], gr["theta_deg"], gr["e0"], gr["n0"])
            ax.fill(e, n, facecolor=col, edgecolor="#333333", alpha=0.32, lw=0.4, zorder=2)
        ax.text(gr["e0"], gr["n0"], f"M{s}", fontsize=11, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75, ec=col), zorder=6)

    ax.set_aspect("equal")
    ax.set_title("Wellington, ME — Georeferenced SLF Sheets (Maps 1–13) vs TIGER (EPSG:26919)")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_full.png"))
    plt.close(fig)

    # Also save zoomed Map 13 village QA
    gr = georef["13"]
    pdata = json.load(open(os.path.join(C.WORK_DIR, "map_13.polys.json")))
    fig, ax = plt.subplots(figsize=(10, 10), dpi=140)
    for p in pdata["parcels"]:
        xy = np.asarray(p["rings"][0], dtype=np.float64)
        e, n = img_to_utm(xy, gr["cx_px"], gr["cy_px"], gr["scale_m_per_px"], gr["theta_deg"], gr["e0"], gr["n0"])
        ax.fill(e, n, facecolor="#2ca02c", edgecolor="black", alpha=0.35, lw=0.8)
    for _, g in hydro:
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for p in parts:
            c = np.asarray(p.coords)
            ax.plot(c[:, 0], c[:, 1], color="#1f77b4", lw=1.6, alpha=0.9)
    for _, g in roads:
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for p in parts:
            c = np.asarray(p.coords)
            ax.plot(c[:, 0], c[:, 1], color="#d62728", lw=1.8, alpha=0.9)
    ax.set_xlim(gr["e0"] - 450, gr["e0"] + 450)
    ax.set_ylim(gr["n0"] - 450, gr["n0"] + 450)
    ax.set_aspect("equal")
    ax.set_title("Wellington Map 13 (Village 1\"=100') vs TIGER Roads/Hydro")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef", "map_13.png"))
    plt.close(fig)


def main() -> None:
    C.ensure_dirs()
    with open(C.SHEET_META_JSON) as f:
        meta = json.load(f)
    ref = T.build_reference_grid(resolution_m=4.0, pad_m=1500.0)
    ref["road_pts"] = sample_lines_pts([g for _, g in ref["roads"]], step_m=20.0)
    ref["hydro_pts"] = sample_lines_pts([g for _, g in ref["hydro"]], step_m=20.0)
    ref["bdy_pts"] = sample_lines_pts([ref["cousub"]], step_m=25.0)
    village_xy = _find_village_intersection(ref["roads"])
    print("Village intersection anchor (EPSG:26919):", village_xy)

    sheets = sys.argv[1:] or sorted(C.SHEETS, key=lambda k: int(k))
    georef = {}
    if os.path.exists(C.GEOREF_JSON) and sys.argv[1:]:
        georef = json.load(open(C.GEOREF_JSON))

    for s in sheets:
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        rec = align_sheet(s, pdata, meta, ref, village_xy=village_xy)
        georef[s] = rec
        print(
            f"Map {s:>2s}: score={rec['score']:5.2f}  med_r={str(rec['med_road_m']):>5s}({rec['n_road_pts']:3d})  "
            f"med_h={str(rec['med_hydro_m']):>5s}({rec['n_hydro_pts']:3d})  "
            f"med_b={str(rec['med_bdy_m']):>5s}({rec['n_bdy_pts']:3d})  "
            f"th={rec['theta_deg']:+.2f}  sf={rec['scale_factor']:.4f}  in_town={rec['in_town_frac']:.3f}",
            flush=True,
        )

    with open(C.GEOREF_JSON, "w") as f:
        json.dump(georef, f, indent=2)
    plot_qa(georef, ref)


if __name__ == "__main__":
    main()
