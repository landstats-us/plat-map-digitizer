"""Stage 2b: Refine Alton georeferencing rigidly using the verified Map 3-8 seam fabric
as a prior for Maps 1 & 2, locking scale near true 1"=500' (400 dpi -> 0.3810 m/px)
and verifying exact boundary/road/rail/hydro alignment across all 8 sheets.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from scipy.optimize import minimize
import config as C
import geo_utils as G
import tiger_control as T
import georeference as GR

CAL_JSON = os.path.join(C.WORK_DIR, "calibration.json")
GEOREF_JSON = os.path.join(C.WORK_DIR, "georef.json")
LINES4X_DIR = os.path.join(C.WORK_DIR, "lines4x")


def _load_pts(sheet: str, max_pts: int = 9000):
    s4 = cv2.imread(os.path.join(LINES4X_DIR, f"map_{int(sheet):02d}.png"), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(s4 > 40)
    rng = np.random.default_rng(7700 + int(sheet))
    if len(xs) > max_pts:
        idx = rng.choice(len(xs), size=max_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    return np.column_stack([(xs + 0.5) * 4.0, (ys + 0.5) * 4.0])


def _grid_shift(e0: float, n0: float, dx_local: float, dy_local: float, theta_deg: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    return e0 + ct * dx_local - st * dy_local, n0 + st * dx_local + ct * dy_local


def refine():
    cal = json.load(open(CAL_JSON))
    old = json.load(open(GEOREF_JSON))
    cousub_utm = G.load_cousub_utm()
    ref = T.build_reference_grid(resolution_m=4.0, pad_m=1500.0)
    oe, on, res = ref["origin_e"], ref["origin_n"], ref["res"]
    dt_all = np.minimum.reduce([ref["dt_roads"], ref["dt_rail"], ref["dt_hydro"], ref["dt_bdy"]])
    dt_rh = np.minimum.reduce([ref["dt_roads"], ref["dt_rail"], ref["dt_hydro"]])
    H_m, W_m = ref["bdy_mask"].shape

    scale_nom = C.M_PER_FT / C.NOMINAL_PX_PER_FT  # 0.381000762 m/px
    # Global orientation from Maps 3-8 median
    th_med = float(np.median([old[s]["theta_ccw_deg"] for s in ("3", "4", "5", "6", "7", "8")]))
    print(f"Median theta from Maps 3-8: {th_med:+.3f}°; nominal scale = {scale_nom:.6f} m/px (500.0'/in)")

    # Predict priors:
    # - Maps 3-8 start from their already-excellent chamfer fits (just tightening theta/scale/alignment)
    # - Map 1 sits straight north of Map 3 by ~8825 px (~3362 m); Map 2 straight north of Map 4 by ~8825 px!
    priors = {}
    for s in ("3", "4", "5", "6", "7", "8"):
        priors[s] = (old[s]["e0"], old[s]["n0"], old[s]["theta_ccw_deg"])
    priors["1"] = (*_grid_shift(old["3"]["e0"], old["3"]["n0"], 0.0, 3362.0, th_med), th_med)
    priors["2"] = (*_grid_shift(old["4"]["e0"], old["4"]["n0"], 0.0, 3362.0, th_med), th_med)

    def eval_sheet(pts, cx, cy, scale_m, th, e0, n0, sf=24.0, w_in=0.15):
        le, ln = GR.transform_pts(pts, cx, cy, scale_m, th, e0, n0)
        da = GR._sample_dt(dt_all, oe, on, res, le, ln)
        sc = float(np.mean(np.exp(-((da / sf) ** 2))))
        r = np.round((on - ln) / res).astype(np.int32)
        c = np.round((le - oe) / res).astype(np.int32)
        ok = (r >= 0) & (r < H_m) & (c >= 0) & (c < W_m)
        inside = np.zeros(len(le), dtype=bool)
        inside[ok] = ref["bdy_mask"][r[ok], c[ok]]
        return (1.0 - w_in) * sc + w_in * float(inside.mean()), sc, float(inside.mean())

    out = {}
    for s in C.ALL_SHEETS:
        info = cal["sheets"][s]
        H, W = info["rect_shape"]
        cx, cy = W / 2.0, H / 2.0
        pts = _load_pts(s, max_pts=9000)
        pe, pn, pth = priors[s]

        # For Maps 1 & 2 do a clean +/- 450 m grid search around the exact Map 3/4 north-shifted prior!
        if s in ("1", "2"):
            pts_c = pts[::2]
            best = (-1.0, pth, pe, pn)
            for dth in (-0.6, -0.3, 0.0, 0.3, 0.6):
                th = pth + dth
                for de in range(-520, 521, 65):
                    for dn in range(-520, 521, 65):
                        v, _, _ = eval_sheet(pts_c, cx, cy, scale_nom, th, pe + de, pn + dn, sf=48.0, w_in=0.20)
                        if v > best[0]:
                            best = (v, th, pe + float(de), pn + float(dn))
            _, pth, pe, pn = best

        # Powell polish: allow only +/- 1.2% scale (keep close to true 500'/in!) and +/- 1.2 deg angle
        def obj(u, sf, w_in):
            sm = scale_nom * (1.0 + u[0] * 0.003)
            if abs(sm / scale_nom - 1.0) > 0.012:
                return 10.0
            th = pth + u[1] * 0.15
            if abs(th - th_med) > 1.2:
                return 10.0
            e0 = pe + u[2] * 12.0
            n0 = pn + u[3] * 12.0
            v, _, _ = eval_sheet(pts, cx, cy, sm, th, e0, n0, sf=sf, w_in=w_in)
            return -v

        # Use slightly tighter boundary-inside weight on Maps 1 & 2 (lots of town border!)
        w_in = 0.18 if s in ("1", "2") else 0.08
        r1 = minimize(obj, [0.0, 0.0, 0.0, 0.0], args=(22.0, w_in), method="Powell", options={"xtol": 0.02, "ftol": 1e-4, "maxiter": 60})
        r2 = minimize(obj, r1.x, args=(12.0, w_in), method="Powell", options={"xtol": 0.01, "ftol": 1e-4, "maxiter": 60})
        u = r2.x
        bscale = scale_nom * (1.0 + u[0] * 0.003)
        bth = pth + u[1] * 0.15
        be0 = pe + u[2] * 12.0
        bn0 = pn + u[3] * 12.0
        v, sc, infr = eval_sheet(pts, cx, cy, bscale, bth, be0, bn0, sf=12.0, w_in=w_in)

        le, ln = GR.transform_pts(pts, cx, cy, bscale, bth, be0, bn0)
        da = GR._sample_dt(dt_all, oe, on, res, le, ln)
        dr = GR._sample_dt(dt_rh, oe, on, res, le, ln)
        db = GR._sample_dt(ref["dt_bdy"], oe, on, res, le, ln)
        in40 = da[da < 40.0]
        rin40 = dr[dr < 40.0]
        bin40 = db[db < 40.0]
        px_per_ft = C.M_PER_FT / bscale
        ft_per_in = C.NOMINAL_DPI / px_per_ft

        out[s] = {
            "sheet": s,
            "cx_px": cx,
            "cy_px": cy,
            "scale_m_per_px": round(float(bscale), 8),
            "px_per_ft": round(float(px_per_ft), 5),
            "scale_ft_per_in": round(float(ft_per_in), 2),
            "scale_ratio_vs_nom": round(float(bscale / scale_nom), 5),
            "theta_ccw_deg": round(float(bth), 4),
            "e0": round(float(be0), 2),
            "n0": round(float(bn0), 2),
            "score": round(float(sc), 4),
            "in_town_frac": round(float(infr), 4),
            "inlier_frac_40m": round(float(len(in40) / max(1, len(da))), 3),
            "inlier_med_m": round(float(np.median(in40)), 2) if len(in40) else None,
            "rh_med_m": round(float(np.median(rin40)), 2) if len(rin40) else None,
            "bdy_med_m": round(float(np.median(bin40)), 2) if len(bin40) else None,
        }
        print(
            f"Map {s}: th={bth:+.3f}° scale={ft_per_in:.1f}'/in ({bscale/scale_nom:.4f}x) "
            f"e0={be0:.0f} n0={bn0:.0f} sc={sc:.3f} in_town={infr:.3f} "
            f"in40={len(in40)/max(1,len(da)):.2f} med={out[s]['inlier_med_m']}m "
            f"(rh={out[s]['rh_med_m']}m bdy={out[s]['bdy_med_m']}m)",
            flush=True,
        )

    with open(GEOREF_JSON, "w") as f:
        json.dump(out, f, indent=2)
    GR._render_qa(cal, out, cousub_utm)
    print(f"Updated {GEOREF_JSON} and {C.QA_DIR}/georef_full.png", flush=True)


if __name__ == "__main__":
    refine()
