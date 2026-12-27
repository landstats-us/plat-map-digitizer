"""Stage 3: georeference all 19 Medway, ME tax-map sheets rigidly (with slight +/-4% scale refinement)
against TIGER town boundary + roads + Penobscot River / streams (EPSG:26919).

Outputs:
  * data/medway/work/georef.json
  * qa/medway/georef_full.png
  * qa/medway/georef_sheets/<S>.png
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


# Priors from Map 1 overview index: (fx_east, fy_north) in Medway UTM bbox, init theta_ccw_deg, has_bdy
SHEET_PRIORS = {
    "1":  (0.50, 0.50,  -0.2, True),
    "2":  (0.24, 0.16,   6.6, True),
    "3":  (0.49, 0.16,  11.2, True),
    "4":  (0.76, 0.21,  11.4, True),
    "5":  (0.22, 0.34,   0.7, True),
    "6":  (0.47, 0.39,  -3.5, False),
    "7":  (0.74, 0.34,  -3.0, False),
    "8":  (0.89, 0.33,   0.7, True),
    "9":  (0.20, 0.56,  -0.3, True),
    "10": (0.37, 0.60,  -0.6, False),
    "11": (0.14, 0.69,   0.9, True),
    "12": (0.09, 0.45,   0.2, True),
    "13": (0.24, 0.45,  -3.7, False),
    "14": (0.37, 0.38,  -8.5, False),
    "15": (0.08, 0.60,  69.6, True),
    "16": (0.20, 0.51,   0.3, False),
    "17": (0.58, 0.43,  -2.0, False),
    "18": (0.22, 0.68,   0.0, False),
    "19": (0.05, 0.90, -11.8, True),
}


def transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float,
                  theta_deg: float, e0: float, n0: float):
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


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 8000) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines2x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23019 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    return np.column_stack([x0 + (xs.astype(np.float64) + 0.5) * 2.0,
                            y0 + (ys.astype(np.float64) + 0.5) * 2.0])


def _sheet_outer_points(parcels: list[dict], step_px: float = 80.0) -> np.ndarray:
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
    u = unary_union([g.buffer(30.0) for g in geoms]).buffer(-30.0)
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


def _parcel_centroids(parcels: list[dict]):
    if not parcels:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    pts = np.array([p["pos_px"] for p in parcels], dtype=np.float64)
    wts = np.array([max(1.0, p["px_area"]) for p in parcels], dtype=np.float64)
    return pts, wts


def _refine_sheet(sheet: str, poly_data: dict, ref: dict, cousub_bounds):
    origin_e, origin_n, res = ref["origin_e"], ref["origin_n"], ref["res"]
    dt_bdy, dt_roads, dt_hydro, bdy_mask = ref["dt_bdy"], ref["dt_roads"], ref["dt_hydro"], ref["bdy_fill"]
    dt_rh = np.minimum(dt_roads, dt_hydro)
    dt_all = np.minimum(dt_rh, dt_bdy)

    minx, miny, maxx, maxy = cousub_bounds
    fx, fy, theta0, has_bdy = SHEET_PRIORS[sheet]
    prior_e = minx + fx * (maxx - minx)
    prior_n = miny + fy * (maxy - miny)

    kind = C.SHEETS[sheet]["kind"]
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale0 = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT

    line_pts = _sheet_line_points(sheet, neatline, max_pts=7500)
    c_pts, c_wts = _parcel_centroids(parcels)
    if len(c_pts) > 0:
        cx = float((c_pts[:, 0] * c_wts).sum() / c_wts.sum())
        cy = float((c_pts[:, 1] * c_wts).sum() / c_wts.sum())
    else:
        cx = float(line_pts[:, 0].mean())
        cy = float(line_pts[:, 1].mean())
        c_pts = line_pts[::20]
        c_wts = np.ones(len(c_pts))
    outer_pts = _sheet_outer_points(parcels, step_px=90.0 if kind == "village" else 60.0)

    if kind == "overview":
        w_rh, w_bdy, w_in = 0.25, 0.55, 0.20
        search_r, search_st = 900, 100
        dth_r, dth_st = 2.0, 0.5
        sc_factors = np.linspace(0.95, 1.08, 14)
        sr0, sb0 = 140.0, 120.0
    elif has_bdy:
        w_rh, w_bdy, w_in = 0.50, 0.30, 0.20
        search_r, search_st = 1400, 100
        dth_r, dth_st = 3.0, 1.0
        sc_factors = [1.0]
        sr0, sb0 = 80.0, 70.0
    else:
        w_rh, w_bdy, w_in = 0.80, 0.0, 0.20
        search_r, search_st = 1400, 100
        dth_r, dth_st = 3.0, 1.0
        sc_factors = [1.0]
        sr0, sb0 = 80.0, 70.0

    if sheet == "15":
        # Anchor directly on TIGER Sunset Ct / Sunrise Ct / Wilderness Dr / Hathaway Rd
        prior_e, prior_n = 534550.0, 5052500.0
        search_r, search_st = 450, 50
        dth_r, dth_st = 5.0, 1.0
    elif sheet == "18":
        dth_r, dth_st = 10.0, 2.0

    H, W = bdy_mask.shape

    def score(sc, th, e0, n0, sr, sb):
        le, ln = transform_pts(line_pts, cx, cy, sc, th, e0, n0)
        if kind == "overview":
            dr = _sample_dt(dt_all, origin_e, origin_n, res, le, ln)
            bdy_s = float(np.mean(np.exp(-((dr / sb) ** 2))))
            dr2 = _sample_dt(dt_rh, origin_e, origin_n, res, le, ln)
            rh_s = float(np.mean(np.exp(-((dr2 / sr) ** 2))))
        else:
            dr = _sample_dt(dt_rh if not has_bdy else dt_all, origin_e, origin_n, res, le, ln)
            rh_s = float(np.mean(np.exp(-((dr / sr) ** 2))))
            bdy_s = 0.0
            if w_bdy > 0 and len(outer_pts) > 0:
                oe, on = transform_pts(outer_pts, cx, cy, sc, th, e0, n0)
                db = _sample_dt(dt_bdy, origin_e, origin_n, res, oe, on)
                bdy_s = float(np.mean(np.exp(-((db / sb) ** 2))))
        ce, cn = transform_pts(c_pts, cx, cy, sc, th, e0, n0)
        cr = np.round((origin_n - cn) / res).astype(np.int32)
        cc = np.round((ce - origin_e) / res).astype(np.int32)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        inside = np.zeros(len(ce), dtype=bool)
        inside[ok] = bdy_mask[cr[ok], cc[ok]]
        in_f = float(c_wts[inside].sum() / max(1.0, c_wts.sum()))
        return w_rh * rh_s + w_bdy * bdy_s + w_in * in_f, rh_s, bdy_s, in_f

    best = (-1.0, scale0, theta0, prior_e, prior_n, 0.0, 0.0, 0.0)
    # Stage 1: coarse (fast subset of line_pts)
    lp_full = line_pts
    if len(lp_full) > 1800:
        line_pts = lp_full[::max(1, len(lp_full) // 1800)]
    for sf in sc_factors:
        sc = scale0 * float(sf)
        for dth in np.arange(-dth_r, dth_r + 0.01, dth_st):
            th = theta0 + float(dth)
            for de in range(-search_r, search_r + 1, search_st):
                for dn in range(-search_r, search_r + 1, search_st):
                    tot, r1, b1, i1 = score(sc, th, prior_e + de, prior_n + dn, sr0, sb0)
                    if tot > best[0]:
                        best = (tot, sc, th, prior_e + float(de), prior_n + float(dn), r1, b1, i1)

    line_pts = lp_full
    # Stage 2: medium + slight scale refinement
    _, b_sc, b_th, b_e, b_n, *_ = best
    best = (-1.0, b_sc, b_th, b_e, b_n, 0.0, 0.0, 0.0)
    s2_factors = [0.985, 1.0, 1.015] if kind != "overview" else np.linspace(0.97, 1.03, 7)
    for sf in s2_factors:
        sc = b_sc * float(sf)
        for dth in np.arange(-1.2, 1.21, 0.3):
            th = b_th + float(dth)
            for de in range(-200, 201, 40):
                for dn in range(-200, 201, 40):
                    tot, r1, b1, i1 = score(sc, th, b_e + de, b_n + dn, 36.0 if kind != "overview" else 60.0, 30.0 if kind != "overview" else 50.0)
                    if tot > best[0]:
                        best = (tot, sc, th, b_e + float(de), b_n + float(dn), r1, b1, i1)

    # Stage 3: fine (tight scale around true 1"=400'/200' reduced scale)
    _, b_sc, b_th, b_e, b_n, *_ = best
    best = (-1.0, b_sc, b_th, b_e, b_n, 0.0, 0.0, 0.0)
    s3_factors = np.linspace(0.99, 1.01, 5) if kind != "overview" else np.linspace(0.985, 1.015, 7)
    for sf in s3_factors:
        sc = b_sc * float(sf)
        for dth in np.arange(-0.4, 0.41, 0.1):
            th = b_th + float(dth)
            for de in range(-45, 46, 9):
                for dn in range(-45, 46, 9):
                    tot, r1, b1, i1 = score(sc, th, b_e + de, b_n + dn, 18.0 if kind != "overview" else 35.0, 16.0 if kind != "overview" else 28.0)
                    if tot > best[0]:
                        best = (tot, sc, th, b_e + float(de), b_n + float(dn), r1, b1, i1)

    tot, b_sc, b_th, b_e, b_n, rs, bs, itf = best
    le, ln = transform_pts(line_pts, cx, cy, b_sc, b_th, b_e, b_n)
    dr = _sample_dt(dt_all, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 45.0]
    med_m = round(float(np.median(dr_in)), 2) if len(dr_in) else None
    p_in_20 = round(float((dr < 20.0).mean()), 3)
    rec = {
        "sheet": sheet,
        "kind": kind,
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": b_sc,
        "scale_ratio_vs_init": round(b_sc / scale0, 4),
        "px_per_ft": round(C.M_PER_FT / b_sc, 5),
        "theta_ccw_deg": round(b_th, 4),
        "e0": round(b_e, 2),
        "n0": round(b_n, 2),
        "score": round(tot, 4),
        "rh_score": round(rs, 4),
        "bdy_score": round(bs, 4),
        "in_town_frac": round(itf, 4),
        "med_err_m": med_m,
        "frac_within_20m": p_in_20,
    }
    print(
        f"map_{sheet:>2s} ({kind:8s}): th={b_th:+6.2f}d sc_r={b_sc/scale0:.4f} (px/ft={C.M_PER_FT/b_sc:.4f}) "
        f"e0={b_e:.0f} n0={b_n:.0f} sc={tot:.3f} in={itf:.3f} med={med_m}m <20m={p_in_20:.2f}",
        flush=True,
    )
    return rec


def render_qa(georef: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cousub = G.load_cousub_utm()
    roads = [g for _, g in G.load_edges_utm("road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")]

    fig, ax = plt.subplots(figsize=(14, 15))
    parts = list(cousub.geoms) if isinstance(cousub, MultiPolygon) else [cousub]
    for p in parts:
        ext = np.asarray(p.exterior.coords)
        ax.plot(ext[:, 0], ext[:, 1], "k-", lw=2.0)
    for g in roads:
        sub_gs = list(g.geoms) if hasattr(g, "geoms") else [g]
        for sg in sub_gs:
            c = np.asarray(sg.coords)
            ax.plot(c[:, 0], c[:, 1], color="#666666", lw=0.6, alpha=0.7)
    for g in hydro:
        sub_gs = list(g.geoms) if hasattr(g, "geoms") else [g]
        for sg in sub_gs:
            c = np.asarray(sg.coords)
            ax.plot(c[:, 0], c[:, 1], color="#1f77b4", lw=1.0, alpha=0.8)

    cmap = plt.get_cmap("tab20")
    for idx, s in enumerate(C.ALL_SHEETS):
        if s not in georef:
            continue
        r = georef[s]
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        col = cmap(idx % 20)
        for p in pdata["parcels"]:
            pts = np.asarray(p["rings"][0], dtype=np.float64)
            e, n = transform_pts(pts, r["cx_px"], r["cy_px"], r["scale_m_per_px"], r["theta_ccw_deg"], r["e0"], r["n0"])
            ax.plot(e, n, color=col, lw=0.45, alpha=0.85)
        ax.text(r["e0"], r["n0"], f"M{s}", fontsize=10, fontweight="bold", color="darkred",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, ec="none"))

    ax.set_aspect("equal")
    ax.set_title("Medway, ME — All 19 Georeferenced Tax Maps vs TIGER Roads/Hydro/Boundary")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_full.png"), dpi=160)
    plt.close(fig)


def main():
    C.ensure_dirs()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    cousub = G.load_cousub_utm()
    ref = T.build_reference_grid(resolution_m=5.0, pad_m=2000.0)

    out_path = os.path.join(C.WORK_DIR, "georef.json")
    georef = json.load(open(out_path)) if os.path.exists(out_path) and args else {}
    for s in sheets:
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _refine_sheet(s, pdata, ref, cousub.bounds)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa(georef)
    print(f"Saved {out_path} and {os.path.join(C.QA_DIR, 'georef_full.png')}")


if __name__ == "__main__":
    main()
