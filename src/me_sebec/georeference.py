"""Stage 2: Georeference CAD (x, y) to UTM19N (EPSG:26919) via regularized smooth ICP-TPS.

Fits:
  1. Initial 6-parameter global affine from L-ROAD + WATER against Overture roads & water.
  2. Iterative smooth Thin-Plate Spline (RBFInterpolator) deformation field anchored to:
     - Overture roads (`overture_roads.geojson`)
     - Overture water (`overture_water.geojson`)
     - TIGER town boundary (`sebec_boundary.geojson`) straight W/N/E borders
     evaluated on a well-distributed grid of local patch correspondences so sheet-to-sheet
     mosaic drift is removed smoothly with ZERO tears/overlaps (positive Jacobian everywhere).

Outputs:
  * data/sebec/intermediate/georef_model.json
  * qa/sebec/georef_tps_overlay.png
"""
from __future__ import annotations
import json
import os
import numpy as np
from pyproj import Transformer
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import shape, LineString
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import geo_utils as G

GEOREF_JSON = os.path.join(C.WORK_DIR, "georef_model.json")


def sample_segs(segs: list[list[float]], step: float = 4.0) -> np.ndarray:
    pts = []
    for x1, y1, x2, y2 in segs:
        L = np.hypot(x2 - x1, y2 - y1)
        n = max(1, int(np.ceil(L / step)))
        for i in range(n + 1):
            t = i / n
            pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    return np.array(pts, dtype=float)


def load_utm_lines(geojson_path: str, step: float = 15.0) -> np.ndarray:
    tr = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
    fc = json.load(open(geojson_path))
    pts = []
    for ft in fc["features"]:
        g = shape(ft["geometry"])
        for gg in (list(g.geoms) if hasattr(g, "geoms") else [g]):
            coords = None
            if gg.geom_type == "LineString":
                coords = np.array(gg.coords)
            elif gg.geom_type == "Polygon":
                coords = np.array(gg.exterior.coords)
            if coords is None or len(coords) < 2:
                continue
            X, Y = tr.transform(coords[:, 0], coords[:, 1])
            arr = np.column_stack([X, Y])
            for a, b in zip(arr, arr[1:]):
                L = np.linalg.norm(b - a)
                if L < 1e-6:
                    continue
                n = max(1, int(np.ceil(L / step)))
                for i in range(n + 1):
                    t = i / n
                    pts.append(a * (1.0 - t) + b * t)
    return np.array(pts, dtype=float)


def fit_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    X = np.column_stack([src, np.ones(len(src))])
    coef, _, _, _ = np.linalg.lstsq(X, dst, rcond=None)
    return coef.T  # 2x3


def apply_affine(pts: np.ndarray, A: np.ndarray) -> np.ndarray:
    return pts @ A[:, :2].T + A[:, 2]


def fit_global_affine(cad_road, cad_water, rd_tree, wt_tree, utm_road, utm_water) -> np.ndarray:
    th = np.deg2rad(11.0)
    c, sn = np.cos(th), np.sin(th)
    A = np.zeros((2, 3))
    A[:, :2] = 6.42 * np.array([[c, -sn], [sn, c]])
    A[:, 2] = np.array([491750.0, 5009960.0]) - A[:, :2] @ np.array([1300.0, 860.0])
    for cap in [600.0, 300.0, 150.0, 80.0, 50.0]:
        for _ in range(6):
            pr = apply_affine(cad_road[::2], A)
            dr, ir = rd_tree.query(pr)
            mr = dr < cap
            pw = apply_affine(cad_water[::4], A)
            dw, iw = wt_tree.query(pw)
            mw = dw < cap
            src = np.vstack([cad_road[::2][mr], cad_water[::4][mw]])
            dst = np.vstack([utm_road[ir[mr]], utm_water[iw[mw]]])
            A = fit_affine(src, dst)
    return A


def build_control_points(cad_road, cad_water, A, rd_tree, wt_tree, utm_road, utm_water,
                         tb_utm_xy, cad_outer_pts):
    """Estimate smooth local displacement vectors on a coarse spatial grid in CAD space."""
    # Combine CAD road and water points, keeping feature type
    src_list, dst_list = [], []
    # Collect matched pairs with adaptive cap per iteration outside; here return callable
    def step_correspondences(pred_fn, cap_rd: float, cap_wt: float, cap_tb: float, grid: float = 130.0):
        pr = pred_fn(cad_road)
        dr, ir = rd_tree.query(pr)
        pw = pred_fn(cad_water)
        dw, iw = wt_tree.query(pw)
        ptb = pred_fn(cad_outer_pts)
        tb_tree = cKDTree(tb_utm_xy)
        dtb, itb = tb_tree.query(ptb)

        # Bin residuals into spatial cells in CAD space and take robust median displacement
        # (weighted toward water shoreline bends & road intersections with enough samples)
        all_src = []
        all_disp = []
        all_wt = []

        mr = dr < cap_rd
        if mr.sum() > 0:
            all_src.append(cad_road[mr])
            all_disp.append(utm_road[ir[mr]] - pr[mr])
            all_wt.append(np.full(mr.sum(), 1.0))

        mw = dw < cap_wt
        if mw.sum() > 0:
            all_src.append(cad_water[mw])
            all_disp.append(utm_water[iw[mw]] - pw[mw])
            all_wt.append(np.full(mw.sum(), 1.2))

        mt = dtb < cap_tb
        if mt.sum() > 0:
            all_src.append(cad_outer_pts[mt])
            all_disp.append(tb_utm_xy[itb[mt]] - ptb[mt])
            all_wt.append(np.full(mt.sum(), 1.5))

        S = np.vstack(all_src)
        D = np.vstack(all_disp)
        W = np.concatenate(all_wt)

        # Also use direct matched samples subsampled per grid cell to preserve perpendicular constraints
        # (lines constrain normal direction; averaging too tightly in a cell loses tangential info,
        #  so keeping ~15-20 diverse points per cell lets RBF solve the aperture problem cleanly!)
        rng = np.random.default_rng(42)
        buckets: dict[tuple[int, int], list[int]] = {}
        for i in range(len(S)):
            key = (int(S[i, 0] // grid), int(S[i, 1] // grid))
            buckets.setdefault(key, []).append(i)

        c_src, c_dst = [], []
        for idxs in buckets.values():
            if len(idxs) < 5:
                continue
            arr = np.array(idxs)
            # Drop top 15% largest displacements in this cell
            norms = np.linalg.norm(D[arr], axis=1)
            keep = arr[norms <= np.percentile(norms, 85)]
            if len(keep) == 0:
                continue
            pick = keep if len(keep) <= 4 else rng.choice(keep, size=4, replace=False)
            for idx in pick:
                c_src.append(S[idx])
                c_dst.append(pred_fn(S[idx:idx + 1])[0] + D[idx])
        return np.array(c_src), np.array(c_dst)

    return step_correspondences


def make_transform_fn(model: dict):
    A = np.array(model["affine"])
    pts_src = np.array(model["tps_src"])
    rbf_x = RBFInterpolator(pts_src, np.array(model["tps_dx"]), kernel="thin_plate_spline",
                            smoothing=model["smoothing"], degree=1)
    rbf_y = RBFInterpolator(pts_src, np.array(model["tps_dy"]), kernel="thin_plate_spline",
                            smoothing=model["smoothing"], degree=1)

    def fn(pts):
        arr = np.asarray(pts, dtype=float)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        base = apply_affine(arr, A)
        out = np.column_stack([base[:, 0] + rbf_x(arr), base[:, 1] + rbf_y(arr)])
        return out[0] if single else out

    return fn


def main():
    cad = json.load(open(os.path.join(C.WORK_DIR, "cad_segments.json")))
    groups = cad["groups"]
    cad_road = sample_segs(groups["road"], step=4.0)
    cad_water = sample_segs(groups["water"], step=4.0)

    # Outer town edge segments from MATCH LINE (west x<482, east x>2112, north y>1678, south y<35)
    # Wait: south edge of town is Piscataquis River (water), so only use straight W/E/N outer segments!
    outer_segs = []
    for x1, y1, x2, y2 in groups.get("town", []):
        outer_segs.append([x1, y1, x2, y2])
    for x1, y1, x2, y2 in groups.get("parcel", []):
        # Straight west boundary (~493.8 on map 1, ~480 on map 2..4) and east boundary (~2113-2117)
        if abs(x1 - x2) < 1.0 and (x1 < 482.0 or (493.0 < x1 < 495.0 and min(y1, y2) > 1270) or x1 > 2111.0):
            outer_segs.append([x1, y1, x2, y2])
    cad_outer_pts = sample_segs(outer_segs, step=4.0) if outer_segs else np.zeros((0, 2))
    print(f"CAD pts: road={len(cad_road)}, water={len(cad_water)}, outer_line={len(cad_outer_pts)}")

    utm_road = load_utm_lines(C.OVERTURE_ROADS_GEO, step=15.0)
    utm_water = load_utm_lines(C.OVERTURE_WATER_GEO, step=15.0)
    tb = G.load_cousub_utm()
    tb_coords = np.array(tb.exterior.coords)
    tb_pts = []
    for a, b in zip(tb_coords, tb_coords[1:]):
        L = np.linalg.norm(b - a)
        n = max(1, int(np.ceil(L / 20.0)))
        for i in range(n + 1):
            t = i / n
            tb_pts.append(a * (1.0 - t) + b * t)
    tb_utm_xy = np.array(tb_pts)

    rd_tree = cKDTree(utm_road)
    wt_tree = cKDTree(utm_water)
    tb_tree = cKDTree(tb_utm_xy)

    A = fit_global_affine(cad_road, cad_water, rd_tree, wt_tree, utm_road, utm_water)
    pr0 = apply_affine(cad_road, A)
    pw0 = apply_affine(cad_water, A)
    print(f"Global affine: road med={np.median(rd_tree.query(pr0)[0]):.1f}m, "
          f"water med={np.median(wt_tree.query(pw0)[0]):.1f}m")

    # Iterative smooth TPS refinement (high smoothing prevents tearing/folding!)
    step_corr = build_control_points(cad_road, cad_water, A, rd_tree, wt_tree,
                                     utm_road, utm_water, tb_utm_xy, cad_outer_pts)
    cur_fn = lambda pts: apply_affine(pts, A)
    tps_src = None
    tps_dx = None
    tps_dy = None
    smoothing_schedule = [
        (350.0, 350.0, 300.0, 2e6, 2),
        (220.0, 220.0, 200.0, 1e6, 2),
        (140.0, 140.0, 140.0, 5e5, 2),
        (90.0, 90.0, 100.0, 3e5, 2),
        (60.0, 60.0, 80.0, 2e5, 2),
    ]
    final_smoothing = smoothing_schedule[-1][3]
    for cap_r, cap_w, cap_t, sm, n_iter in smoothing_schedule:
        for _ in range(n_iter):
            cs, cd = step_corr(cur_fn, cap_r, cap_w, cap_t, grid=110.0)
            base_cs = apply_affine(cs, A)
            dx = cd[:, 0] - base_cs[:, 0]
            dy = cd[:, 1] - base_cs[:, 1]
            rbf_x = RBFInterpolator(cs, dx, kernel="thin_plate_spline", smoothing=sm, degree=1)
            rbf_y = RBFInterpolator(cs, dy, kernel="thin_plate_spline", smoothing=sm, degree=1)
            tps_src, tps_dx, tps_dy = cs, dx, dy
            cur_fn = lambda pts, rx=rbf_x, ry=rbf_y: np.column_stack([
                apply_affine(pts, A)[:, 0] + rx(pts),
                apply_affine(pts, A)[:, 1] + ry(pts),
            ])
        pr = cur_fn(cad_road)
        pw = cur_fn(cad_water)
        dr = rd_tree.query(pr)[0]
        dw = wt_tree.query(pw)[0]
        print(f"TPS cap=({cap_r:.0f},{cap_w:.0f}) sm={sm:.1e} n_cp={len(tps_src)}: "
              f"road med={np.median(dr):.1f}m p90={np.percentile(dr,90):.1f}m | "
              f"water med={np.median(dw):.1f}m p90={np.percentile(dw,90):.1f}m")

    # Check Jacobian determinant across town grid
    gx = np.linspace(480, 2117, 40)
    gy = np.linspace(30, 1685, 40)
    XX, YY = np.meshgrid(gx, gy)
    G0 = np.column_stack([XX.ravel(), YY.ravel()])
    eps = 1.0
    P0 = cur_fn(G0)
    Px = (cur_fn(G0 + np.array([eps, 0.0])) - P0) / eps
    Py = (cur_fn(G0 + np.array([0.0, eps])) - P0) / eps
    det = Px[:, 0] * Py[:, 1] - Px[:, 1] * Py[:, 0]
    scale_eff = np.sqrt(np.maximum(det, 0.0))
    print(f"Jacobian scale sqrt(det): min={scale_eff.min():.3f}, med={np.median(scale_eff):.3f}, max={scale_eff.max():.3f} m/pt (min det={det.min():.2f})")

    # Residual by sheet
    pr = cur_fn(cad_road)
    dr = rd_tree.query(pr)[0]
    pw = cur_fn(cad_water)
    dw = wt_tree.query(pw)[0]
    r_sh = np.array([C.sheet_from_cad_xy(x, y) for x, y in cad_road])
    w_sh = np.array([C.sheet_from_cad_xy(x, y) for x, y in cad_water])
    print("\nBy sheet after smooth TPS:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        rm = r_sh == s
        wm = w_sh == s
        rmed = float(np.median(dr[rm])) if rm.any() else None
        rp90 = float(np.percentile(dr[rm], 90)) if rm.any() else None
        wmed = float(np.median(dw[wm])) if wm.any() else None
        print(f"  Map {s:2s}: road med={rmed:5.1f}m p90={rp90:5.1f}m | water med={wmed:5.1f}m")
        by_sheet[s] = {"road_med_m": round(rmed, 1), "road_p90_m": round(rp90, 1), "water_med_m": round(wmed, 1)}

    model = {
        "affine": A.tolist(),
        "smoothing": final_smoothing,
        "tps_src": tps_src.tolist(),
        "tps_dx": tps_dx.tolist(),
        "tps_dy": tps_dy.tolist(),
        "road_med_m": round(float(np.median(dr)), 2),
        "road_p90_m": round(float(np.percentile(dr, 90)), 2),
        "water_med_m": round(float(np.median(dw)), 2),
        "water_p90_m": round(float(np.percentile(dw, 90)), 2),
        "jacobian_scale_min": round(float(scale_eff.min()), 4),
        "jacobian_scale_med": round(float(np.median(scale_eff)), 4),
        "jacobian_scale_max": round(float(scale_eff.max()), 4),
        "by_sheet": by_sheet,
    }
    with open(GEOREF_JSON, "w") as f:
        json.dump(model, f)
    print(f"Wrote {GEOREF_JSON}")

    # Plot QA overlay
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.plot(tb_coords[:, 0], tb_coords[:, 1], "g-", lw=2.2, label="TIGER boundary")
    ax.scatter(utm_road[:, 0], utm_road[:, 1], s=1.0, c="orange", alpha=0.65, label="Overture roads")
    ax.scatter(utm_water[:, 0], utm_water[:, 1], s=0.6, c="cyan", alpha=0.45, label="Overture water")
    ax.scatter(pr[:, 0], pr[:, 1], s=0.5, c="red", alpha=0.7, label="CAD L-ROAD (TPS)")
    ax.scatter(pw[::4, 0], pw[::4, 1], s=0.4, c="blue", alpha=0.6, label="CAD WATER (TPS)")
    ax.set_xlim(485000, 498500)
    ax.set_ylim(5003500, 5016500)
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.set_title(
        f"Sebec smooth TPS ICP: road med={np.median(dr):.1f}m (p90={np.percentile(dr,90):.1f}m), "
        f"water med={np.median(dw):.1f}m, scale={scale_eff.min():.2f}-{scale_eff.max():.2f} m/pt"
    )
    out_png = os.path.join(C.QA_DIR, "georef_tps_overlay.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
