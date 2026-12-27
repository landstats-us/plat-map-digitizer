"""Per-sheet constrained chamfer georeferencing for Guilford inset Maps 10-20
(Village 10-16, First/Second Davis Pond 17-19, Salmon Stream Pond 20).
Rural Maps 1-9 are already locked in georef.json.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
import config as C
import geo_utils as G
import georeference as GR

GEOREF_JSON = GR.GEOREF_JSON
CAL_JSON = GR.CAL_JSON

# Visually anchored tight search windows from ref_insets_labeled.png + rural_cutouts.png + insets_10_20.png:
# (e_center, n_center, half_e, half_n, th_min, th_max, mode)
INSET_PRIORS = {
    "10": (468680.0, 5001380.0, 320.0, 260.0, -10.0, 22.0, "village"),   # SW Elm St + Abbot/Parkman + Lawn Cem
    "11": (469260.0, 5001420.0, 260.0, 240.0, -10.0, 20.0, "village"),   # S-center Elm/Ellis/S Main/Spring/Grove
    "12": (470040.0, 5001460.0, 280.0, 260.0, -12.0, 20.0, "village"),   # SE Oak/Riverside/Hudson + River
    "13": (470760.0, 5001680.0, 300.0, 260.0, -10.0, 24.0, "village"),   # Far E River U-bend + Rt 15
    "14": (468620.0, 5001880.0, 280.0, 260.0, -10.0, 22.0, "village"),   # NW High/Winter/Pine/School + River
    "15": (469360.0, 5001920.0, 260.0, 240.0, -10.0, 20.0, "village"),   # N-center downtown grid
    "16": (470000.0, 5001940.0, 280.0, 260.0, -10.0, 22.0, "village"),   # NE Blaine Ave + Water St + River
    "17": (468060.0, 5009120.0, 350.0, 320.0, -8.0,  22.0, "pond"),      # SE shore of First Davis Pond
    "18": (467380.0, 5009560.0, 320.0, 320.0, -8.0,  22.0, "pond"),      # W shore of First Davis Pond (Abbot)
    "19": (467340.0, 5010060.0, 320.0, 320.0, -8.0,  22.0, "pond"),      # NW tip Willimantic/Abbot + 1st/2nd Davis
    "20": (474440.0, 5007200.0, 350.0, 350.0,  2.0,  20.0, "salmon"),    # S of Salmon Stream Pond inside M5 cutout
}


def _extract_pts(sheet: str, info: dict, max_pts: int = 7000):
    p4 = os.path.join(GR.LINES4X_DIR, f"map_{int(sheet):02d}.png")
    if not os.path.exists(p4):
        pts, _ = GR._extract_feature_points(sheet, info, max_pts=max_pts)
        return pts
    s4 = cv2.imread(p4, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(s4 > 40)
    if len(xs) == 0:
        return np.zeros((0, 2))
    rng = np.random.default_rng(2302100 + int(sheet))
    if len(xs) > max_pts:
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    return np.column_stack([(xs + 0.5) * 4.0, (ys + 0.5) * 4.0])


def _grid_match(pts, cx, cy, sm, th_list, e_list, n_list, dt, oe, on, res, sigma=24.0):
    H, W = dt.shape
    inv_res = 1.0 / res
    inv_2s2 = -0.5 / (sigma * sigma)
    best = (-1.0, th_list[0], e_list[0], n_list[0])
    dx = (pts[:, 0] - cx) * sm
    dy = (cy - pts[:, 1]) * sm
    for th in th_list:
        rad = np.radians(th)
        ct, st = np.cos(rad), np.sin(rad)
        xr = ct * dx - st * dy
        yr = st * dx + ct * dy
        c_base = (xr - oe) * inv_res
        r_base = (on - yr) * inv_res
        for e0 in e_list:
            cb = np.round(c_base + e0 * inv_res).astype(np.int32)
            ok_c = (cb >= 0) & (cb < W)
            if not ok_c.any():
                continue
            cb_ok = cb[ok_c]
            rb_ok = r_base[ok_c]
            for n0 in n_list:
                rb = np.round(rb_ok - n0 * inv_res).astype(np.int32)
                ok_r = (rb >= 0) & (rb < H)
                if ok_r.sum() < len(pts) * 0.3:
                    continue
                d = dt[rb[ok_r], cb_ok[ok_r]]
                sc = float(np.sum(np.exp(d * d * inv_2s2))) / len(pts)
                if sc > best[0]:
                    best = (sc, th, e0, n0)
    return best


def main():
    targets = sys.argv[1:] or C.INSET_SHEETS
    cal = json.load(open(CAL_JSON))
    georef = json.load(open(GEOREF_JSON))
    cousub_utm = G.load_boundary_utm()
    roads = [g for p, g in G.load_edges_utm("road") if p.get("class") not in ("footway", "path", "steps", "track")]
    hydro_shore = [g for _, g in G.load_edges_utm("hydro")]
    hydro_all = hydro_shore + [g for _, g in G.load_edges_utm("hydro_stream")]

    ref_in = GR._build_dt_raster(cousub_utm, roads, hydro_shore, res=3.0, pad=800.0)
    oe, on, res = ref_in["origin_e"], ref_in["origin_n"], ref_in["res"]
    dt_all = ref_in["dt_all"]
    dt_road = ref_in["dt_road"]
    dt_hy = ref_in["dt_hydro"]
    dt_bdy = ref_in["dt_bdy"]

    for s in targets:
        ec, nc, he, hn, th_min, th_max, mode = INSET_PRIORS[s]
        info = cal[s]
        pts = _extract_pts(s, info, max_pts=6500)
        cx, cy = info["width"] / 2.0, info["height"] / 2.0
        scale_nom = C.M_PER_FT / info["nominal_px_per_ft"]

        if mode == "village":
            dt_use = np.minimum.reduce([dt_road, dt_hy * 1.15, dt_bdy * 1.3])
        elif mode == "pond":
            dt_use = np.minimum.reduce([dt_hy, dt_bdy * 1.05, dt_road * 1.25])
        else:
            dt_use = np.minimum.reduce([dt_hy, dt_road * 1.1])

        e_list = np.linspace(ec - he, ec + he, 21)
        n_list = np.linspace(nc - hn, nc + hn, 21)
        th_list = np.linspace(th_min, th_max, 17)
        best = _grid_match(pts[::4], cx, cy, scale_nom, th_list, e_list, n_list, dt_use, oe, on, res, sigma=28.0)
        _, th0, e0_i, n0_i = best

        e2 = np.linspace(e0_i - 80.0, e0_i + 80.0, 17)
        n2 = np.linspace(n0_i - 80.0, n0_i + 80.0, 17)
        th2 = np.linspace(th0 - 3.0, th0 + 3.0, 13)
        best2 = _grid_match(pts[::2], cx, cy, scale_nom, th2, e2, n2, dt_all, oe, on, res, sigma=14.0)
        _, th1, e1, n1 = best2

        def _obj(u):
            sm = scale_nom * (1.0 + u[0] * 0.003)
            if abs(sm / scale_nom - 1.0) > 0.03:
                return 10.0
            th = th1 + u[1] * 0.25
            if abs(th - th1) > 3.0:
                return 10.0
            ee = e1 + u[2] * 5.0
            nn = n1 + u[3] * 5.0
            if not (ec - he - 60 <= ee <= ec + he + 60 and nc - hn - 60 <= nn <= nc + hn + 60):
                return 10.0
            le, ln = GR.transform_pts(pts, cx, cy, sm, th, ee, nn)
            da = GR._sample_dt(dt_all, oe, on, res, le, ln)
            return -float(np.mean(np.exp(-0.5 * (da / 7.5) ** 2)))

        r = minimize(_obj, [0.0, 0.0, 0.0, 0.0], method="Powell", options={"xtol": 0.02, "ftol": 1e-4, "maxiter": 60})
        u = r.x
        bsm = scale_nom * (1.0 + u[0] * 0.003)
        bth = th1 + u[1] * 0.25
        be0 = e1 + u[2] * 5.0
        bn0 = n1 + u[3] * 5.0
        le, ln = GR.transform_pts(pts, cx, cy, bsm, bth, be0, bn0)
        da = GR._sample_dt(dt_all, oe, on, res, le, ln)
        in15 = da[da < 15.0]
        px_per_ft = C.M_PER_FT / bsm
        ft_per_in = C.NOMINAL_DPI / px_per_ft
        georef[s] = {
            "sheet": s, "kind": info["kind"], "cx_px": cx, "cy_px": cy,
            "scale_m_per_px": round(float(bsm), 8),
            "px_per_ft": round(float(px_per_ft), 5),
            "scale_ft_per_in": round(float(ft_per_in), 2),
            "scale_ratio_vs_nom": round(float(bsm / scale_nom), 5),
            "theta_ccw_deg": round(float(bth), 4),
            "e0": round(float(be0), 2), "n0": round(float(bn0), 2),
            "score": round(float(np.mean(np.exp(-0.5 * (da / 7.5) ** 2))), 4),
            "inlier_frac_15m": round(float(len(in15) / max(1, len(da))), 3),
            "inlier_med_m": round(float(np.median(in15)) if len(in15) else 999.0, 2),
        }
        print(
            f"Map {int(s):02d} ({mode:7s}): th={bth:+.3f}° sc={ft_per_in:.1f}'/in ({bsm/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} sc={georef[s]['score']:.3f} in15={len(in15)/max(1,len(da)):.2f} med={georef[s]['inlier_med_m']:.1f}m",
            flush=True,
        )

    with open(GEOREF_JSON, "w") as f:
        json.dump(georef, f, indent=2)

    GR._render_qa(georef, cousub_utm, roads, hydro_all)
    # Also save individual 1-per-sheet sanity grid for Maps 10..20!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bp = max(cousub_utm.geoms, key=lambda g: g.area) if hasattr(cousub_utm, "geoms") else cousub_utm
    bx, by = bp.exterior.xy
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    for idx, s in enumerate(C.INSET_SHEETS):
        ax = axes.flat[idx]
        tr = georef[s]
        s4 = cv2.imread(os.path.join(GR.LINES4X_DIR, f"map_{int(s):02d}.png"), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.where(s4 > 60)
        if len(xs) > 12000:
            rng = np.random.default_rng(300 + int(s))
            ii = rng.choice(len(xs), size=12000, replace=False)
            xs, ys = xs[ii], ys[ii]
        pts = np.column_stack([(xs + 0.5) * 4.0, (ys + 0.5) * 4.0])
        e, n = GR.transform_pts(pts, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        for g_list, col, lw in [(hydro_shore, "#1f78b4", 1.1), (roads, "#111111", 0.9)]:
            for g in g_list:
                for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
                    if hasattr(pt, "coords"):
                        c = np.asarray(pt.coords)
                        ax.plot(c[:, 0], c[:, 1], color=col, lw=lw, alpha=0.7)
        ax.plot(bx, by, "k--", lw=1.2)
        ax.scatter(e, n, s=0.35, c="#d95f02", alpha=0.65)
        ax.set_xlim(e.min() - 120, e.max() + 120)
        ax.set_ylim(n.min() - 120, n.max() + 120)
        ax.set_aspect("equal")
        ax.set_title(f"M{s}: th={tr['theta_ccw_deg']:+.1f}° {tr['scale_ft_per_in']:.1f}'/in med={tr['inlier_med_m']}m in15={tr.get('inlier_frac_15m',0):.2f}", fontsize=9)
    axes.flat[-1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "georef_insets_grid.png"), dpi=140)
    plt.close(fig)
    print("Saved georef_insets_grid.png")


if __name__ == "__main__":
    main()
