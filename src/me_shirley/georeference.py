"""Stage 3: Georeference all 11 Shirley, ME tax-map sheets using exact visual GCPs
followed by tight rigid similarity chamfer refinement against TIGER in EPSG:26919.

Outputs:
  * data/shirley/work/georef.json
  * qa/shirley/georef_full.png
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import MultiPolygon
import config as C
import geo_utils as G
import tiger_control as T


# Exact visual GCPs read from 200-px coordinate grids on deskewed 3300x2550 sheets.
# Each entry: list of ((x_px, y_px), (utm_e, utm_n)) pairs, or single anchor + (px_per_ft, theta_ccw_deg).
GCPS = {
    "1": {
        "anchor": ((370.0, 2248.0), (445077.3, 5015678.5)),  # SW corner (T2R4 / Blanchard)
        "px_per_ft": 0.0800,
        "theta_deg": 11.8,
        "refine": True,
        "sc_range": (0.94, 1.06),
        "dth_range": 1.8,
        "rad_m": 250,
    },
    "2": {
        "pairs": [
            ((1164.0, 1222.0), (454354.5, 5020383.4)),  # Monson-inner NW corner
            ((1144.0, 1986.0), (454913.0, 5017503.9)),  # Monson-S / Blanchard corner
            ((2480.0, 1218.0), (459353.6, 5021355.4)),  # SE corner (Monson / Elliottsville)
            ((1562.0, 1218.0), (455927.6, 5020689.9)),  # Greenville Rd x Monson
        ],
        "refine": True,
        "sc_range": (0.97, 1.03),
        "dth_range": 1.2,
        "rad_m": 160,
    },
    "3": {
        "pairs": [
            ((750.0, 816.0), (442907.3, 5025332.3)),    # NW corner (T2R4 / T3R5)
            ((750.0, 1550.0), (443518.3, 5022608.0)),   # C C C Rd x T2R4
        ],
        "px_per_ft": 0.0800,
        "theta_deg": 11.8,
        "refine": True,
        "sc_range": (0.95, 1.05),
        "dth_range": 1.5,
        "rad_m": 220,
    },
    "4": {
        "pairs": [
            ((1196.0, 756.0), (452891.1, 5027625.5)),   # N-notch (T3R5 / Greenville)
            ((2558.0, 706.0), (457989.1, 5028634.4)),   # NE corner (Greenville / Elliottsville)
            ((1342.0, 746.0), (453520.8, 5027684.2)),   # Greenville Rd x Greenville
        ],
        "refine": True,
        "sc_range": (0.97, 1.03),
        "dth_range": 1.2,
        "rad_m": 160,
    },
    "5": {
        "pairs": [
            ((2448.0, 1916.0), (455927.6, 5020689.9)),  # Greenville Rd x Monson
            ((1666.0, 954.0), (453925.3, 5022149.3)),   # Lower Shirley Corner x Blanchard Rd
        ],
        "refine": True,
        "sc_range": (0.95, 1.08),
        "dth_range": 2.0,
        "rad_m": 240,
    },
    "6": {
        "anchor": ((1708.0, 1480.0), (450862.6, 5023606.2)),  # West Rd x North Rd (refined)
        "px_per_ft": 0.1590,
        "theta_deg": 11.8,
        "refine": True,
        "sc_range": (0.93, 1.07),
        "dth_range": 2.0,
        "rad_m": 450,
    },
    "7": {
        "anchor": ((1696.0, 1106.0), (453375.9, 5024804.7)),  # Upper Shirley Corner x Greenville Rd
        "px_per_ft": 0.1590,
        "theta_deg": 11.8,
        "refine": True,
        "sc_range": (0.93, 1.07),
        "dth_range": 2.0,
        "rad_m": 450,
    },
    "8": {
        "anchor": ((1836.0, 636.0), (450140.9, 5026979.7)),   # North Rd x T3R5
        "px_per_ft": 0.1590,
        "theta_deg": 11.8,
        "refine": True,
        "sc_range": (0.93, 1.07),
        "dth_range": 2.0,
        "rad_m": 300,
    },
    "9": {
        "pairs": [
            ((1492.0, 756.0), (452891.1, 5027625.5)),   # N-notch (T3R5 / Greenville)
            ((1808.0, 750.0), (453520.9, 5027684.3)),   # Greenville Rd x Moosehead Lake Rd
            ((812.0, 718.0), (451448.1, 5027285.2)),    # B&a RR N x T3R5
        ],
        "refine": True,
        "sc_range": (0.95, 1.08),
        "dth_range": 2.0,
        "rad_m": 200,
    },
    "10": {
        "pairs": [
            ((1140.0, 1272.0), (450862.6, 5023606.2)),  # West Rd x North Rd
            ((2274.0, 1184.0), (451300.5, 5023760.3)),  # West Rd x South St
        ],
        "refine": True,
        "sc_range": (0.96, 1.04),
        "dth_range": 2.0,
        "rad_m": 80,
    },
    "11": {
        "pairs": [
            ((298.0, 1196.0), (451300.5, 5023760.3)),   # West Rd x South St
            ((1096.0, 1266.0), (451630.7, 5023785.3)),  # West Rd x Lower/Upper Shirley Corner
        ],
        "refine": True,
        "sc_range": (0.96, 1.04),
        "dth_range": 2.0,
        "rad_m": 80,
    },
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


def _fit_similarity(pairs):
    """Exact least-squares 2D similarity (y-up image coords -> UTM EN)."""
    src = np.array([[p[0][0], -p[0][1]] for p in pairs], dtype=np.float64)
    dst = np.array([[p[1][0], p[1][1]] for p in pairs], dtype=np.float64)
    sc = src.mean(axis=0)
    dc = dst.mean(axis=0)
    S = src - sc
    D = dst - dc
    # Solve (a, b) for D_e = a*S_x - b*S_y, D_n = b*S_x + a*S_y
    A = np.zeros((2 * len(pairs), 2))
    y = np.zeros(2 * len(pairs))
    for i in range(len(pairs)):
        A[2 * i] = [S[i, 0], -S[i, 1]]
        A[2 * i + 1] = [S[i, 1], S[i, 0]]
        y[2 * i] = D[i, 0]
        y[2 * i + 1] = D[i, 1]
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    scale_m = float(np.hypot(a, b))
    theta_deg = float(np.degrees(np.arctan2(b, a)))
    cx_px = float(sc[0])
    cy_px = float(-sc[1])
    e0, n0 = float(dc[0]), float(dc[1])
    e_pred, n_pred = transform_pts(np.array([p[0] for p in pairs]), cx_px, cy_px, scale_m, theta_deg, e0, n0)
    errs = np.hypot(e_pred - dst[:, 0], n_pred - dst[:, 1])
    return cx_px, cy_px, scale_m, theta_deg, e0, n0, errs


def _sample_dt(dt: np.ndarray, origin_e: float, origin_n: float, res: float,
               e: np.ndarray, n: np.ndarray) -> np.ndarray:
    H, W = dt.shape
    c = np.round((e - origin_e) / res).astype(np.int32)
    r = np.round((origin_n - n) / res).astype(np.int32)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.full(e.shape, 9999.0, dtype=np.float32)
    out[ok] = dt[r[ok], c[ok]]
    return out


def _sheet_line_points(sheet: str, neatline: list[int], max_pts: int = 7500) -> np.ndarray:
    lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.lines2x.png")
    img = cv2.imread(lpath, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    # Mask out outer printed rectangular frame & title/legend blocks so chamfer ignores them!
    m = max(12, int(min(h, w) * 0.04))
    img[:m, :] = 0
    img[-m:, :] = 0
    img[:, :m] = 0
    img[:, -m:] = 0
    img[int(h * 0.85):, int(w * 0.65):] = 0
    img[int(h * 0.88):, :int(w * 0.25)] = 0
    ys, xs = np.where(img > 90)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(xs) > max_pts:
        rng = np.random.default_rng(23021 + int(sheet))
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    x0, y0, _, _ = neatline
    return np.column_stack([x0 + (xs.astype(np.float64) + 0.5) * 2.0,
                            y0 + (ys.astype(np.float64) + 0.5) * 2.0])


def _solve_sheet(sheet: str, poly_data: dict, ref: dict):
    spec = GCPS[sheet]
    if "pairs" in spec:
        cx, cy, sc0, th0, e0, n0, errs = _fit_similarity(spec["pairs"])
        gcp_info = f"GCP rms={np.sqrt(np.mean(errs**2)):.1f}m max={errs.max():.1f}m"
    else:
        (px, py), (e0, n0) = spec["anchor"]
        cx, cy = float(px), float(py)
        sc0 = (1.0 / spec["px_per_ft"]) * C.M_PER_FT
        th0 = float(spec["theta_deg"])
        gcp_info = "single-anchor"

    line_pts = _sheet_line_points(sheet, poly_data["neatline_px"], max_pts=7000)
    origin_e, origin_n, res = ref["origin_e"], ref["origin_n"], ref["res"]
    dt_all, dt_roads, dt_hydro, bdy_mask = ref["dt_all"], ref["dt_roads"], ref["dt_hydro"], ref["bdy_fill"]
    dt_rh = np.minimum(dt_roads, dt_hydro)
    kind = C.SHEETS[sheet]["kind"]
    target_dt = dt_all if kind == "base" or sheet in ("5", "8", "9") else dt_rh

    def eval_sc(pts, sc, th, ee, nn, sigma):
        le, ln = transform_pts(pts, cx, cy, sc, th, ee, nn)
        dr = _sample_dt(target_dt, origin_e, origin_n, res, le, ln)
        return float(np.mean(np.exp(-((dr / sigma) ** 2))))

    b_sc, b_th, b_e, b_n = sc0, th0, e0, n0
    if spec.get("refine", True):
        # Stage 1: medium chamfer search around GCP solution
        lp1 = line_pts[::max(1, len(line_pts) // 2500)]
        rad = spec["rad_m"]
        step = max(10, rad // 6)
        s0, s1 = spec["sc_range"]
        dth_r = spec["dth_range"]
        sigma1 = 45.0 if kind == "base" else (28.0 if kind == "inset" else 14.0)
        best = (-1.0, sc0, th0, e0, n0)
        for sf in np.linspace(s0, s1, 7):
            sc = sc0 * float(sf)
            for dth in np.linspace(-dth_r, dth_r, 5):
                th = th0 + float(dth)
                for de in range(-rad, rad + 1, step):
                    for dn in range(-rad, rad + 1, step):
                        v = eval_sc(lp1, sc, th, e0 + de, n0 + dn, sigma1)
                        if v > best[0]:
                            best = (v, sc, th, e0 + float(de), n0 + float(dn))
        _, b_sc, b_th, b_e, b_n = best

        # Stage 2: fine chamfer refinement
        rad2 = max(15, step * 2)
        step2 = max(3, rad2 // 5)
        sigma2 = 22.0 if kind == "base" else (14.0 if kind == "inset" else 8.0)
        best = (-1.0, b_sc, b_th, b_e, b_n)
        for sf in np.linspace(0.985, 1.015, 5):
            sc = b_sc * float(sf)
            for dth in np.linspace(-0.6, 0.6, 5):
                th = b_th + float(dth)
                for de in range(-rad2, rad2 + 1, step2):
                    for dn in range(-rad2, rad2 + 1, step2):
                        v = eval_sc(line_pts, sc, th, b_e + de, b_n + dn, sigma2)
                        if v > best[0]:
                            best = (v, sc, th, b_e + float(de), b_n + float(dn))
        _, b_sc, b_th, b_e, b_n = best

    le, ln = transform_pts(line_pts, cx, cy, b_sc, b_th, b_e, b_n)
    dr = _sample_dt(dt_all, origin_e, origin_n, res, le, ln)
    dr_in = dr[dr < 50.0]
    med_m = round(float(np.median(dr_in)), 2) if len(dr_in) else None
    p25 = round(float((dr < 25.0).mean()), 3)
    H, W = bdy_mask.shape
    cr = np.round((origin_n - ln) / res).astype(np.int32)
    cc = np.round((le - origin_e) / res).astype(np.int32)
    ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
    in_f = float(bdy_mask[cr[ok], cc[ok]].mean()) if ok.any() else 0.0

    rec = {
        "sheet": sheet,
        "kind": kind,
        "cx_px": round(cx, 2),
        "cy_px": round(cy, 2),
        "scale_m_per_px": b_sc,
        "px_per_ft": round(C.M_PER_FT / b_sc, 5),
        "theta_ccw_deg": round(b_th, 4),
        "e0": round(b_e, 2),
        "n0": round(b_n, 2),
        "in_town_frac": round(in_f, 4),
        "med_err_m": med_m,
        "frac_within_25m": p25,
    }
    print(
        f"map_{sheet:>2s} ({kind:7s}): {gcp_info:22s} -> th={b_th:+6.2f}d "
        f"px/ft={C.M_PER_FT/b_sc:.4f} e0={b_e:.0f} n0={b_n:.0f} in={in_f:.3f} med={med_m}m <25m={p25:.2f}",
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

    fig, axes = plt.subplots(1, 2, figsize=(22, 11))
    cmap = plt.get_cmap("tab20")
    for ax in axes:
        parts = list(cousub.geoms) if isinstance(cousub, MultiPolygon) else [cousub]
        for p in parts:
            ext = np.asarray(p.exterior.coords)
            ax.plot(ext[:, 0], ext[:, 1], "k-", lw=2.0)
        for g in roads:
            for sg in (g.geoms if hasattr(g, "geoms") else [g]):
                c = np.asarray(sg.coords)
                ax.plot(c[:, 0], c[:, 1], color="#555555", lw=0.7, alpha=0.75)
        for g in hydro:
            for sg in (g.geoms if hasattr(g, "geoms") else [g]):
                c = np.asarray(sg.coords)
                ax.plot(c[:, 0], c[:, 1], color="#1f77b4", lw=0.9, alpha=0.75)

        for idx, s in enumerate(C.ALL_SHEETS):
            if s not in georef:
                continue
            r = georef[s]
            pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
            lpts = _sheet_line_points(s, pdata["neatline_px"], max_pts=2500)
            col = cmap(idx % 20)
            e, n = transform_pts(lpts, r["cx_px"], r["cy_px"], r["scale_m_per_px"], r["theta_ccw_deg"], r["e0"], r["n0"])
            ax.scatter(e, n, s=0.45, color=col, alpha=0.65)
            ax.text(float(np.median(e)), float(np.median(n)), f"M{s}", fontsize=10, fontweight="bold", color="darkred",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.82, ec="none"))
        ax.set_aspect("equal")

    minx, miny, maxx, maxy = cousub.bounds
    axes[0].set_xlim(minx - 800, maxx + 800)
    axes[0].set_ylim(miny - 800, maxy + 800)
    axes[0].set_title("Shirley, ME — All 11 Georeferenced Sheets (GCP + chamfer vs TIGER)")
    axes[1].set_xlim(450000, 455500)
    axes[1].set_ylim(5021500, 5027500)
    axes[1].set_title("Zoom: Central / North Shirley (Maps 6, 7, 9, 10, 11)")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_full.png"), dpi=160)
    plt.close(fig)


def main():
    C.ensure_dirs()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    ref = T.build_reference_grid(resolution_m=5.0, pad_m=2000.0)
    out_path = os.path.join(C.WORK_DIR, "georef.json")
    georef = json.load(open(out_path)) if os.path.exists(out_path) and args else {}
    for s in sheets:
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        georef[s] = _solve_sheet(s, pdata, ref)
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    render_qa(georef)
    print(f"Saved {out_path} and {os.path.join(C.QA_DIR, 'georef_full.png')}")


if __name__ == "__main__":
    main()
