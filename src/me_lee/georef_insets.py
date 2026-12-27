"""Georeference all 12 Lee, ME 1"=100' inset maps (13..24) against TIGER + rural mosaic cutouts.

Every inset has exact physical scale 1"=100' (0.2030 m/px @ 150 dpi, 5x finer than rural 01..12)
and a crisp north arrow. Using exact cutout centers from M01/M04/M05 + TIGER road intersections
and theta_utm = (90 + north_arrow_ang) + 13.43 deg (town grid angle), we snap every inset to
within ~2-7 m of TIGER roads, Mattakeunk Pond / Merrill Pond shoreline, and rural cutout edges.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape, LineString, Polygon
import config as C
import geo_utils as G

# (cx_seed_utm, cy_seed_utm, search_rad_m, theta_pred_deg, th_half_deg, prefer_water)
# Derived from cutout_zone_grid.png, TIGER road intersections, and measured north-arrow vectors.
INSET_SEEDS = {
    "13": (553150.0, 5021780.0, 420, +13.4, 8.0, True),    # SW shore Mattakeunk Pond
    "14": (554060.0, 5021290.0, 420, +18.0, 8.0, True),    # S shore Mattakeunk Pond / Arab Rd
    "15": (554360.0, 5021760.0, 420, +13.4, 8.0, True),    # SE cove Mattakeunk Pond / Arab Rd
    "16": (554400.0, 5022260.0, 420, +13.4, 8.0, True),    # E shore Mattakeunk Pond
    "17": (554370.0, 5022870.0, 420, +13.4, 8.0, True),    # NE shore / cove Mattakeunk Pond
    "18": (553360.0, 5022660.0, 420, +13.4, 8.0, True),    # N shore Mattakeunk Pond
    "24": (553820.0, 5022860.0, 420, +13.4, 8.0, True),    # N cove Mattakeunk Pond
    "19": (554707.6, 5023871.9, 250, -23.1, 6.0, False),   # Rt 6 W of village (already dead-on!)
    "20": (555320.0, 5023500.0, 350, -58.5, 10.0, False),  # Rt 6 bend (arrow -161.9 + 90 + 13.4)
    "21": (555860.0, 5023150.0, 350, -60.0, 12.0, True),   # Lee Village 4-corners + Merrill Pond
    "22": (556286.9, 5023431.0, 250, -46.1, 6.0, False),   # Rt 168 x Rt 6 (already dead-on!)
    "23": (556480.0, 5023090.0, 350, -56.3, 12.0, False),  # Rt 6 x Thomas Hill Rd
}


def _sample_tiger():
    roads = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(C.ROADS_GEO))["features"] if ft.get("geometry")]
    waters = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(C.WATER_GEO))["features"] if ft.get("geometry")]
    r_pts = []
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                n = max(2, int(ls.length / 10.0))
                for k in range(n):
                    p = ls.interpolate(k / max(1, n - 1), normalized=True)
                    r_pts.append((p.x, p.y))
    w_pts = []
    for w in waters:
        for poly in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(poly, Polygon) and poly.area > 12000:
                ls = poly.exterior
                n = max(12, int(ls.length / 10.0))
                for k in range(n):
                    p = ls.interpolate(k / n, normalized=True)
                    w_pts.append((p.x, p.y))
    return roads, waters, np.array(r_pts), np.array(w_pts)


def main():
    C.ensure_dirs()
    rural_tfs = json.load(open(C.MOSAIC_TRANSFORM_JSON))["sheets"]
    roads, waters, road_pts, water_pts = _sample_tiger()
    rural_sc = float(np.median([v["sc_m_per_px"] for v in rural_tfs.values()]))
    m_per_px_nom = rural_sc / 5.0
    print(f"Nominal inset 1\"=100' scale: {m_per_px_nom:.5f} m/px")

    # Build 2.0 m/px rural canvas covering M01/M02/M04/M05
    r_res = 2.0
    rx0, ry0, rx1, ry1 = 551800.0, 5020400.0, 557500.0, 5024800.0
    RW = int(math.ceil((rx1 - rx0) / r_res))
    RH = int(math.ceil((ry1 - ry0) / r_res))
    rural_canvas = np.full((RH, RW), 255, dtype=np.uint8)
    for rs in ("01", "02", "04", "05"):
        tf = rural_tfs[rs]
        im = cv2.imread(C.rect_path(rs), cv2.IMREAD_GRAYSCALE)
        im[:65, :] = 255; im[3130:, :] = 255; im[:, :70] = 255; im[:, 4360:] = 255
        cx, cy, sc_c, th_d = tf["cx_m"], tf["cy_m"], tf["sc_m_per_px"], tf["theta_deg"]
        thr = math.radians(th_d); ct, st = math.cos(thr), math.sin(thr)
        A_p2u = np.array([
            [ct * sc_c, st * sc_c, cx - ct * sc_c * tf["rect_w"] * 0.5 - st * sc_c * tf["rect_h"] * 0.5],
            [st * sc_c, -ct * sc_c, cy - st * sc_c * tf["rect_w"] * 0.5 + ct * sc_c * tf["rect_h"] * 0.5],
            [0, 0, 1],
        ])
        A_u2r = np.array([[1 / r_res, 0, -rx0 / r_res], [0, -1 / r_res, ry1 / r_res], [0, 0, 1]])
        rural_canvas = np.minimum(rural_canvas, cv2.warpAffine(im, (A_u2r @ A_p2u)[:2, :], (RW, RH), flags=cv2.INTER_AREA, borderValue=255))

    def _rp(x, y):
        return (int(round((x - rx0) / r_res)), int(round((ry1 - y) / r_res)))

    t_road = np.zeros((RH, RW), dtype=np.uint8)
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                cv2.polylines(t_road, [np.array([_rp(x, y) for x, y in ls.coords], dtype=np.int32)], False, 255, 2)
    t_water = np.zeros((RH, RW), dtype=np.uint8)
    for w in waters:
        for poly in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(poly, Polygon) and poly.area > 12000:
                cv2.polylines(t_water, [np.array([_rp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)], True, 255, 2)

    t_line = np.maximum(t_road, t_water)
    tiger_dt = np.minimum(cv2.distanceTransform(255 - t_line, cv2.DIST_L2, 3), 60.0)
    rural_dt = np.minimum(cv2.distanceTransform(255 - (rural_canvas < 200).astype(np.uint8) * 255, cv2.DIST_L2, 3), 60.0)

    # Also build exact TIGER road-only & water-only feature point arrays inside canvas
    feat_all = np.vstack([road_pts, water_pts])
    feat_is_water = np.concatenate([np.zeros(len(road_pts), bool), np.ones(len(water_pts), bool)])

    inset_tfs = {}
    qa_panels = []
    for s in C.INSET_SHEETS:
        scx, scy, rad, th_pred, th_half, pref_water = INSET_SEEDS[s]
        im = cv2.imread(C.rect_path(s), cv2.IMREAD_GRAYSCALE)
        H, W = im.shape
        ink = (im < 190).astype(np.uint8)
        ink[:40, :] = 0; ink[int(H * 0.90):, :] = 0; ink[:, :40] = 0; ink[:, W - 40:] = 0
        if s in ("13", "14", "15", "16", "17", "18", "19", "20", "21", "23"):
            ink[40:1050, 40:650] = 0
        elif s == "24":
            ink[600:1800, 3700:4350] = 0

        # Downsample inset to 2.0 m/px
        ds_f = r_res / m_per_px_nom
        sw, sh = max(10, int(round(W / ds_f))), max(10, int(round(H / ds_f)))
        s_ink = (cv2.resize(ink.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.03).astype(np.uint8)
        ys_i, xs_i = np.where(s_ink > 0)
        rng = np.random.default_rng(7)
        if len(xs_i) > 1200:
            idx = rng.choice(len(xs_i), size=1200, replace=False)
            px_pts = np.column_stack([(xs_i[idx] - sw * 0.5) * r_res, (sh * 0.5 - ys_i[idx]) * r_res])
        else:
            px_pts = np.column_stack([(xs_i - sw * 0.5) * r_res, (sh * 0.5 - ys_i) * r_res])

        hull_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, cv2.convexHull(np.column_stack([xs_i, ys_i]).astype(np.int32)), 1)
        # Dilate hull slightly (15 m) so shoreline right at edge of inset still counts
        hull_dil = cv2.dilate(hull_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        s_dt = np.minimum(cv2.distanceTransform(255 - s_ink * 255, cv2.DIST_L2, 3), 50.0)

        # Restrict TIGER features to local box around seed + rad + inset radius
        max_r = rad + max(sw, sh) * r_res * 0.65
        m_loc = (
            (feat_all[:, 0] >= scx - max_r) & (feat_all[:, 0] <= scx + max_r)
            & (feat_all[:, 1] >= scy - max_r) & (feat_all[:, 1] <= scy + max_r)
        )
        loc_pts = feat_all[m_loc]
        loc_w = np.where(feat_is_water[m_loc], 2.2 if pref_water else 0.8, 1.8)

        def _score(cx, cy, th_deg, sc_mul=1.0):
            thr = math.radians(th_deg); ct, st = math.cos(thr), math.sin(thr)
            # 1) Forward inset ink -> min(tiger_dt, rural_dt) (trimmed best 60%)
            wx = cx + (ct * px_pts[:, 0] - st * px_pts[:, 1]) * sc_mul
            wy = cy + (st * px_pts[:, 0] + ct * px_pts[:, 1]) * sc_mul
            gx = np.round((wx - rx0) / r_res).astype(np.int32)
            gy = np.round((ry1 - wy) / r_res).astype(np.int32)
            ok = (gx >= 0) & (gx < RW) & (gy >= 0) & (gy < RH)
            if ok.sum() < 0.8 * len(px_pts):
                return 1e5
            d_fwd = np.minimum(tiger_dt[gy[ok], gx[ok]], rural_dt[gy[ok], gx[ok]]) * r_res
            d_s = np.sort(d_fwd)
            fwd_cost = float(d_s[: max(20, int(0.60 * len(d_s)))].mean())

            # 2) Inverse TIGER roads + water inside inset hull -> inset DT
            dx_f = (loc_pts[:, 0] - cx) / sc_mul
            dy_f = (loc_pts[:, 1] - cy) / sc_mul
            ix_s = np.round(sw * 0.5 + (ct * dx_f + st * dy_f) / r_res).astype(np.int32)
            iy_s = np.round(sh * 0.5 - (-st * dx_f + ct * dy_f) / r_res).astype(np.int32)
            in_b = (ix_s >= 0) & (ix_s < sw) & (iy_s >= 0) & (iy_s < sh)
            if not in_b.any():
                return fwd_cost + 80.0
            in_h = np.zeros(len(loc_pts), bool)
            in_h[in_b] = hull_dil[iy_s[in_b], ix_s[in_b]] > 0
            n_hit = int(in_h.sum())
            if n_hit < 25:
                return fwd_cost + 60.0
            d_inv = np.minimum(s_dt[iy_s[in_h], ix_s[in_h]] * r_res * sc_mul, 55.0)
            inv_cost = float(np.average(d_inv, weights=loc_w[in_h]))
            # Soft prior keeping center near rural cutout + scale near 1.000
            shift_pen = 3.0 * (math.hypot(cx - scx, cy - scy) / 300.0) ** 2
            return fwd_cost + 1.8 * inv_cost + shift_pen + 100.0 * abs(sc_mul - 1.0) - min(10.0, n_hit * 0.03)

        best = (1e9, (scx, scy, th_pred, 1.0))
        for th in np.arange(th_pred - th_half, th_pred + th_half + 0.1, 2.5):
            for dx in range(-rad, rad + 1, 70):
                for dy in range(-rad, rad + 1, 70):
                    v = _score(scx + dx, scy + dy, float(th), 1.0)
                    if v < best[0]:
                        best = (v, (scx + dx, scy + dy, float(th), 1.0))

        bcx1, bcy1, bth1, _ = best[1]
        for th in np.arange(bth1 - 4.0, bth1 + 4.1, 1.0):
            for dx in range(-75, 76, 25):
                for dy in range(-75, 76, 25):
                    v = _score(bcx1 + dx, bcy1 + dy, float(th), 1.0)
                    if v < best[0]:
                        best = (v, (bcx1 + dx, bcy1 + dy, float(th), 1.0))

        def _obj(p):
            cx, cy, th, sc_m = p
            if not (0.96 <= sc_m <= 1.04) or abs(th - th_pred) > th_half + 4.0:
                return 1e5
            return _score(cx, cy, th, sc_m)

        opt = minimize(_obj, list(best[1]), method="Nelder-Mead", options={"maxiter": 300})
        cx, cy, th, sc_m = [float(v) for v in opt.x]
        sc_c = m_per_px_nom * sc_m
        thr = math.radians(th); ct, st = math.cos(thr), math.sin(thr)

        def _med(pts):
            dx_f = (pts[:, 0] - cx) / sc_m
            dy_f = (pts[:, 1] - cy) / sc_m
            ix_s = np.round(sw * 0.5 + (ct * dx_f + st * dy_f) / r_res).astype(np.int32)
            iy_s = np.round(sh * 0.5 - (-st * dx_f + ct * dy_f) / r_res).astype(np.int32)
            in_b = (ix_s >= 0) & (ix_s < sw) & (iy_s >= 0) & (iy_s < sh)
            if not in_b.any(): return None, 0
            in_h = hull_dil[iy_s[in_b], ix_s[in_b]] > 0
            if in_h.sum() == 0: return None, 0
            return float(np.median(s_dt[iy_s[in_b][in_h], ix_s[in_b][in_h]] * r_res * sc_m)), int(in_h.sum())

        rm, rn = _med(road_pts)
        wm, wn = _med(water_pts)
        print(f"  M{s}: cx={cx:.1f} cy={cy:.1f} th={th:+.2f}° sc={sc_m:.4f} | road={rm if rm is not None else -1:.1f}m(n={rn}) water={wm if wm is not None else -1:.1f}m(n={wn})")
        inset_tfs[s] = {
            "cx_m": cx, "cy_m": cy, "theta_deg": th, "sc_m_per_px": sc_c, "sc_mul": sc_m,
            "rect_w": W, "rect_h": H,
            "med_road_m": round(rm, 2) if rm is not None else None,
            "med_water_m": round(wm, 2) if wm is not None else None,
            "n_road_pts": rn, "n_water_pts": wn,
        }

        half_m = max(sw, sh) * r_res * sc_m * 0.58
        p_res = 2.0
        PW = int(round(2 * half_m / p_res))
        px0, py1 = cx - half_m, cy + half_m
        bg = np.full((PW, PW, 3), 255, dtype=np.uint8)
        cx_i0, cy_i0 = int(round((px0 - rx0) / r_res)), int(round((ry1 - py1) / r_res))
        sx_a, sy_a = max(0, cx_i0), max(0, cy_i0)
        sx_b, sy_b = min(RW, cx_i0 + PW), min(RH, cy_i0 + PW)
        if sx_b > sx_a and sy_b > sy_a:
            sub_r = rural_canvas[sy_a:sy_b, sx_a:sx_b]
            bg[sy_a - cy_i0:sy_a - cy_i0 + sub_r.shape[0], sx_a - cx_i0:sx_a - cx_i0 + sub_r.shape[1]] = cv2.cvtColor(sub_r, cv2.COLOR_GRAY2BGR)
            bg = cv2.addWeighted(bg, 0.45, np.full_like(bg, 255), 0.55, 0)
        A_p2u = np.array([
            [ct * sc_c, st * sc_c, cx - ct * sc_c * W * 0.5 - st * sc_c * H * 0.5],
            [st * sc_c, -ct * sc_c, cy - st * sc_c * W * 0.5 + ct * sc_c * H * 0.5],
            [0, 0, 1],
        ])
        A_u2p = np.array([[1 / p_res, 0, -px0 / p_res], [0, -1 / p_res, py1 / p_res], [0, 0, 1]])
        w_in = cv2.warpAffine(ink * 255, (A_u2p @ A_p2u)[:2, :], (PW, PW), flags=cv2.INTER_AREA)
        bg[w_in > 30] = (0, 0, 200)
        def _pp(x, y):
            return (int(round((x - px0) / p_res)), int(round((py1 - y) / p_res)))
        for w in waters:
            for poly in (w.geoms if hasattr(w, "geoms") else [w]):
                if isinstance(poly, Polygon):
                    cv2.polylines(bg, [np.array([_pp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)], True, (255, 160, 0), 2)
        for r in roads:
            for ls in (r.geoms if hasattr(r, "geoms") else [r]):
                if isinstance(ls, LineString):
                    cv2.polylines(bg, [np.array([_pp(x, y) for x, y in ls.coords], dtype=np.int32)], False, (0, 200, 0), 2)
        panel = cv2.resize(bg, (600, 600), interpolation=cv2.INTER_AREA)
        txt = f"M{s} th={th:+.1f} r={rm if rm is not None else -1:.1f}m w={wm if wm is not None else -1:.1f}m"
        cv2.putText(panel, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(panel, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 220, 255), 2, cv2.LINE_AA)
        qa_panels.append(panel)

    with open(C.INSET_TRANSFORMS_JSON, "w") as f:
        json.dump(inset_tfs, f, indent=2)
    grid = np.full((600 * 3, 600 * 4, 3), 255, dtype=np.uint8)
    for i, pnl in enumerate(qa_panels):
        r, c = divmod(i, 4)
        grid[r * 600:(r + 1) * 600, c * 600:(c + 1) * 600] = pnl
    cv2.imwrite(os.path.join(C.QA_DIR, "insets_tiger_check.png"), grid)
    print("Saved qa/lee/insets_tiger_check.png")


if __name__ == "__main__":
    main()
