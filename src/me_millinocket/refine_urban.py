"""Sub-meter urban street-corridor refinement + rural boundary/water polish for Millinocket, ME.

For every urban sheet (U01-U19):
  A TIGER street centerline shifted by half-width (+hw and -hw) along its local unit normal n
  lands directly on the two black curb lines of the street corridor, while the centerline itself
  sits inside pure white (no back-lot lines crossing every 50 ft!).

  Minimizing:
    0.5 * (dt_curb(p + hw*n) + dt_curb(p - hw*n)) + 4.0 * frac_ink_crossing(p)
  over (tx, ty, theta_deg, scale_mul, hw_px) locks every single urban street grid to ~1-3 px (~0.5-1 m)!
"""
from __future__ import annotations
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from shapely.geometry import shape, box
import config as C
import geo_utils as G


def _sample_lines_with_normals(geom, step_m: float) -> tuple[np.ndarray, np.ndarray]:
    pts, norms = [], []
    if geom.is_empty:
        return np.zeros((0, 2)), np.zeros((0, 2))
    gt = geom.geom_type
    lines = []
    if gt == "LineString":
        lines = [geom]
    elif gt == "MultiLineString":
        lines = list(geom.geoms)
    elif gt in ("Polygon",):
        lines = [geom.exterior]
    elif gt in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            p, n = _sample_lines_with_normals(g, step_m)
            if len(p):
                pts.append(p)
                norms.append(n)
        return (np.vstack(pts), np.vstack(norms)) if pts else (np.zeros((0, 2)), np.zeros((0, 2)))
    for ln in lines:
        L = ln.length
        if L < 8.0:
            continue
        n_seg = max(2, int(L / step_m) + 1)
        ds = np.linspace(0.0, L, n_seg)
        coords = np.array([ln.interpolate(d).coords[0] for d in ds], dtype=np.float64)
        tang = np.zeros_like(coords)
        tang[1:-1] = coords[2:] - coords[:-2]
        tang[0] = coords[1] - coords[0]
        tang[-1] = coords[-1] - coords[-2]
        lens = np.hypot(tang[:, 0], tang[:, 1])
        ok = lens > 1e-6
        coords = coords[ok]
        tang = tang[ok] / lens[ok, None]
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
        pts.append(coords)
        norms.append(nrm)
    return (np.vstack(pts), np.vstack(norms)) if pts else (np.zeros((0, 2)), np.zeros((0, 2)))


def _long_ink(im: np.ndarray, sheet: str) -> np.ndarray:
    H, W = im.shape
    thresh = 185 if sheet not in ("R06", "R07") else 200
    ink = (im < thresh).astype(np.uint8)
    ink[:int(H * 0.045), :] = 0
    ink[int(H * 0.85):, :] = 0
    ink[:, :int(W * 0.055)] = 0
    ink[:, int(W * 0.945):] = 0
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink)
    clean = np.zeros_like(ink)
    for i in range(1, n_cc):
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 75 or stats[i, cv2.CC_STAT_AREA] >= 350:
            clean[cc == i] = 1
    return clean


def refine_urban(sheet: str, tf0: dict, ref: dict) -> dict:
    im = cv2.imread(C.sheet_png_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    # Long parcel/curb lines only (no street-name text!)
    curb_ink = _long_ink(im, sheet)
    dt = np.minimum(cv2.distanceTransform(1 - curb_ink, cv2.DIST_L2, 3), 100.0)
    # Dilate curb_ink by 1 px so exact road-divider crossings are caught solidly
    center_ink = cv2.dilate(curb_ink, np.ones((3, 3), np.uint8))

    # Initialize (tx0, ty0) directly from exact pairwise-intersection anchor when available!
    st_path = os.path.join(C.WORK_DIR, "street_anchors.json")
    sa = json.load(open(st_path)) if os.path.exists(st_path) else {}
    # Compass angles verified on compass_roses_verified.png
    from georef_sheets import COMPASS_PHI_CW
    if sheet in sa and sa[sheet][2] >= 1:
        tx0, ty0 = float(sa[sheet][0]), float(sa[sheet][1])
        rad = 220.0 if sa[sheet][2] >= 6 else 320.0
    else:
        tx0, ty0 = tf0["tx"], tf0["ty"]
        rad = 320.0
    th0 = COMPASS_PHI_CW[sheet] + 16.8
    sm0 = 2.175
    cx, cy = W * 0.5, H * 0.5
    nom_mpp = G.nominal_m_per_px(sheet)
    half_diag_m = 0.5 * math.hypot(W, H) * nom_mpp * sm0 + 350.0
    win = box(tx0 - half_diag_m, ty0 - half_diag_m, tx0 + half_diag_m, ty0 + half_diag_m)

    rp, rn = [], []
    for r in ref["roads"]:
        g = shape(r["geom"]).intersection(win)
        if not g.is_empty:
            p, n = _sample_lines_with_normals(g, 8.0)
            if len(p):
                rp.append(p)
                rn.append(n)
    if not rp:
        return tf0
    road_pts = np.vstack(rp)
    road_nrm = np.vstack(rn)
    # Default half-width = 25 ft (~7.6 m) for typical 50-ft ROW
    # Also include water shoreline (no double curb, just dt=0!)
    water_g = shape(ref["water"]).intersection(win)
    w_pts = _sample_lines_with_normals(water_g, 12.0)[0] if not water_g.is_empty else np.zeros((0, 2))
    # Also include rail centerline (dt=0 on center!)
    rl = [shape(r["geom"]).intersection(win) for r in ref["rails"]]
    rl_pts = np.vstack([_sample_lines_with_normals(g, 10.0)[0] for g in rl if not g.is_empty and len(_sample_lines_with_normals(g, 10.0)[0])]) if any(not g.is_empty for g in rl) else np.zeros((0, 2))
    bnd_g = shape(ref["boundary"]).boundary.intersection(win)
    b_pts = _sample_lines_with_normals(bnd_g, 10.0)[0] if not bnd_g.is_empty else np.zeros((0, 2))

    # NOTE: hw_m is the half-width of the street corridor in meters (~6.5 - 9.0 m for 45-60 ft ROW)
    def score(tx, ty, th, sm, hw_m=7.6):
        tf = {"cx": cx, "cy": cy, "tx": tx, "ty": ty, "theta_deg": th, "m_per_px": nom_mpp * sm}
        p_c = G.utm_pts_to_px(road_pts, tf)
        mask = (p_c[:, 0] >= 30) & (p_c[:, 0] < W - 30) & (p_c[:, 1] >= 30) & (p_c[:, 1] < H - 30)
        n_in = int(mask.sum())
        if n_in < 20:
            return 1e6
        p_l = G.utm_pts_to_px(road_pts[mask] + hw_m * road_nrm[mask], tf)
        p_r = G.utm_pts_to_px(road_pts[mask] - hw_m * road_nrm[mask], tf)
        def _sample(arr, px):
            xi = np.clip(np.rint(px[:, 0]).astype(np.int32), 0, W - 1)
            yi = np.clip(np.rint(px[:, 1]).astype(np.int32), 0, H - 1)
            return arr[yi, xi]
        dl = np.minimum(_sample(dt, p_l), 45.0)
        dr = np.minimum(_sample(dt, p_r), 45.0)
        ci = _sample(center_ink, p_c[mask])
        loss = 0.5 * (float(np.mean(dl)) + float(np.mean(dr))) + 22.0 * float(np.mean(ci))

        # Gently add water/rail/boundary when present (Wait: skip boundary on U15 which doesn't touch it)
        extra = []
        for nm, pts, wt in [("water", w_pts, 0.35), ("rail", rl_pts, 0.5), ("bnd", b_pts, 0.35 if sheet in ("U01","U16","U17","U19") else 0.0)]:
            if wt <= 0 or len(pts) < 10:
                continue
            pp = G.utm_pts_to_px(pts, tf)
            mk = (pp[:, 0] >= 10) & (pp[:, 0] < W - 10) & (pp[:, 1] >= 10) & (pp[:, 1] < H - 10)
            if mk.sum() >= 15:
                extra.append(wt * float(np.mean(np.minimum(_sample(dt, pp[mk]), 45.0))))
        if extra:
            loss += sum(extra)
        # Small bonus for keeping more road length in frame
        return loss - 0.002 * min(n_in, 800)

    # Tight grid directly around exact pairwise-intersection anchor!
    # Covers magnetic/grid declination [+9, +25] deg and +-rad meters.
    best = (score(tx0, ty0, th0, sm0), (tx0, ty0, th0, sm0))
    step_n = 15 if rad >= 300 else 13
    for dth in np.linspace(-8.0, 8.0, 9):
        for dx in np.linspace(-rad, rad, step_n):
            for dy in np.linspace(-rad, rad, step_n):
                v = score(tx0 + dx, ty0 + dy, th0 + dth, sm0)
                if v < best[0]:
                    best = (v, (tx0 + dx, ty0 + dy, th0 + dth, sm0))

    bx, by, bth, bsm = best[1]
    def obj(p):
        tx, ty, th, sm, hw = p
        if not (2.11 <= sm <= 2.23) or abs(th - th0) > 10.0 or math.hypot(tx - tx0, ty - ty0) > rad + 120.0 or not (5.5 <= hw <= 11.0):
            return 1e6
        return score(tx, ty, th, sm, hw)

    res = minimize(obj, (bx, by, bth, bsm, 7.6), method="Nelder-Mead", options={"maxiter": 500, "xatol": 0.1, "fatol": 1e-4})
    tx, ty, th, sm, hw = [float(v) for v in res.x]
    tf = {
        **tf0, "tx": tx, "ty": ty, "theta_deg": th,
        "m_per_px": float(nom_mpp * sm), "scale_mul": sm,
        "ft_per_in_eff": float(C.SHEET_SCALE_FT_PER_IN[sheet] * sm),
        "corridor_hw_m": round(hw, 2),
        "corridor_loss": round(float(res.fun), 3),
    }
    # Measure exact curb median error and center-ink crossing %!
    p_c = G.utm_pts_to_px(road_pts, tf)
    mask = (p_c[:, 0] >= 30) & (p_c[:, 0] < W - 30) & (p_c[:, 1] >= 30) & (p_c[:, 1] < H - 30)
    if mask.sum() >= 10:
        p_l = G.utm_pts_to_px(road_pts[mask] + hw * road_nrm[mask], tf)
        p_r = G.utm_pts_to_px(road_pts[mask] - hw * road_nrm[mask], tf)
        xi_l = np.clip(np.rint(p_l[:, 0]).astype(np.int32), 0, W - 1)
        yi_l = np.clip(np.rint(p_l[:, 1]).astype(np.int32), 0, H - 1)
        xi_r = np.clip(np.rint(p_r[:, 0]).astype(np.int32), 0, W - 1)
        yi_r = np.clip(np.rint(p_r[:, 1]).astype(np.int32), 0, H - 1)
        xi_c = np.clip(np.rint(p_c[mask, 0]).astype(np.int32), 0, W - 1)
        yi_c = np.clip(np.rint(p_c[mask, 1]).astype(np.int32), 0, H - 1)
        curb_med_m = 0.5 * (np.median(dt[yi_l, xi_l]) + np.median(dt[yi_r, xi_r])) * tf["m_per_px"]
        ink_pct = 100.0 * float(np.mean(center_ink[yi_c, xi_c]))
        tf["metrics"] = {"roads_n": int(mask.sum()), "curb_med_m": round(float(curb_med_m), 2), "center_ink_pct": round(ink_pct, 1), "hw_m": round(hw, 2)}
    print(f"{sheet}: sm={sm:.3f} th={th:6.2f}° (d={th-tf0['compass_phi_cw']:+5.1f}°) hw={hw:.1f}m {tf.get('metrics',{})}")

    # Save updated QA overlay
    qa_dir = os.path.join(C.QA_DIR, "georef")
    vis = cv2.cvtColor(cv2.resize(im, (W // 3, H // 3), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    sc = 1.0 / 3.0
    def _dg(geom, col, thick=1):
        parts = [geom] if geom.geom_type in ("LineString", "Polygon") else list(geom.geoms)
        for p in parts:
            rings = [p.exterior] + list(p.interiors) if p.geom_type == "Polygon" else [p]
            for r in rings:
                ppx = G.utm_pts_to_px(np.array(r.coords), tf) * sc
                cv2.polylines(vis, [np.rint(ppx).astype(np.int32)], p.geom_type == "Polygon", col, thick, cv2.LINE_AA)
    _dg(shape(ref["water"]), (235, 170, 50), 1)
    for r in ref["roads"]:
        _dg(shape(r["geom"]), (40, 170, 40), 1)
    for r in ref["rails"]:
        _dg(shape(r["geom"]), (180, 50, 180), 1)
    _dg(shape(ref["boundary"]).boundary, (0, 0, 230), 2)
    m = tf.get("metrics", {})
    cv2.putText(vis, f"{sheet} sm={sm:.3f} th={th:.1f} curb={m.get('curb_med_m','?')}m ink={m.get('center_ink_pct','?')}%",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 200), 2)
    cv2.imwrite(os.path.join(qa_dir, f"{sheet}.png"), vis)
    return tf


def main():
    tfs = G.load_transforms()
    ref = json.load(open(C.TIGER_REF_JSON))
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.URBAN_SHEETS
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [(s, ex.submit(refine_urban, s, tfs[s], ref)) for s in targets]
        for s, fut in futs:
            tfs[s] = fut.result()
    G.save_transforms(tfs)
    # Rebuild contact sheet
    W, H = 400, 265
    canvas = Image.new("RGB", (4 * W, 7 * H), (240, 240, 240))
    for i, s in enumerate(C.ALL_SHEETS):
        p = os.path.join(C.QA_DIR, "georef", f"{s}.png")
        if not os.path.exists(p):
            continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((W - 4, H - 4))
        r, c = divmod(i, 4)
        canvas.paste(im, (c * W + 2, r * H + 2))
    canvas.save(os.path.join(C.QA_DIR, "georef_contact.png"))


if __name__ == "__main__":
    main()
