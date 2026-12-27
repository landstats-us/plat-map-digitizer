"""Georeference all 29 Van Buren, ME tax map sheets against TIGER roads, rail, hydro & town boundary.

Every sheet has a crisp black-on-white CAD linework interior inside a known neatline rectangle,
plus a compass rose measured directly into sheet_meta.json (rot_deg_init within ~1 deg).
We match sheet-specific named TIGER streets (+ rail + St. John River + town boundary lines on
perimeter rural sheets) onto the sheet's distance-transform corridor field:
  - Road centerlines sit between two parallel ROW lines (dt ≈ half_row), so minimizing trimmed
    distance from sampled TIGER points to the map ink's road/boundary field locks sheets tightly
    in translation, rotation, and scale.
Outputs data/vanburen/intermediate/transforms.json and QA plots in qa/vanburen/.
"""
from __future__ import annotations
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape, box, LineString
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import geo_utils as G

# Sheet-specific named TIGER roads (lowercase FULLNAME) and optional rough UTM center (E, N).
# Derived from tax_roll.json situs_addr, CoverMap_1/2, and TIGER road geometry.
SHEET_SPECS = {
    # --- Rural 1"=500' (empirical median m_per_px = 0.7565, locked ±2%) ---
    "1":  {"roads": ["settlement rd", "masse rd"], "bnd": True, "rail": True, "hydro": False,
           "hint": (573600, 5222200), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 0.8, "win": 1000},
    "2":  {"roads": ["marquis rd", "lake rd", "castonguay rd", "st marys brook rd", "st marys rd", "masse rd", "champlain st", "gerard dr", "settlement rd"],
           "bnd": True, "rail": False, "hydro": False,
           "hint": (576900, 5222200), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 1.0, "win": 800},
    "3":  {"roads": ["castonguay rd", "state st", "champlain st", "upland rd", "hamlin rd", "riverview dr", "smith st", "tower dr"],
           "bnd": True, "rail": False, "hydro": True,
           "hint": (579600, 5222150), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 1.0, "win": 800},
    "4":  {"roads": ["lake rd", "wilmont rd"], "bnd": True, "rail": True, "hydro": False,
           "hint": (573400, 5224600), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 0.5, "win": 1000},
    "5":  {"roads": ["lake rd", "alexander rd", "masse rd"], "bnd": False, "rail": True, "hydro": False,
           "hint": (575950, 5224400), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 0.8, "win": 1200},
    "6":  {"roads": ["champlain st", "alexander rd", "main st", "lynne st", "industrial dr"],
           "bnd": True, "rail": True, "hydro": True,
           "hint": (579650, 5224700), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 0.5, "win": 800},
    "7":  {"roads": ["alexander rd", "deschaine rd", "ole deschaine rd"], "bnd": True, "rail": False, "hydro": False,
           "hint": (573250, 5227550), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 0.5, "win": 800},
    "8":  {"roads": ["main st", "alexander rd", "martin rd"], "bnd": True, "rail": True, "hydro": True,
           "hint": (576600, 5227650), "scale": 0.7565, "s_tol": 0.02, "r_tol": 5.0, "rot_override": -11.0, "win": 800},
    "9":  {"roads": ["parent rd", "main st", "town line rd", "beaulieu rd"], "bnd": True, "rail": True, "hydro": False,
           "hint": (573050, 5230550), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 1.0, "win": 800},
    "10": {"roads": ["main st", "martin rd", "beaulieu rd"], "bnd": True, "rail": True, "hydro": True,
           "hint": (574100, 5230300), "scale": 0.7565, "s_tol": 0.02, "r_tol": 4.0, "rot_override": 0.5, "win": 1400},
    "11": {"roads": ["main st", "sugar ridge rd", "parent rd"], "bnd": True, "rail": True, "hydro": True,
           "hint": (572550, 5232750), "scale": 0.7565, "s_tol": 0.02, "r_tol": 3.0, "rot_override": 0.8, "win": 800},

    # --- Urban / Inset 1"=100' (empirical median m_per_px = 0.1515, locked ±2.5%) ---
    "3A":  {"roads": ["riverview dr", "smith st"], "bnd": True, "rail": False, "hydro": False,
            "hint": (581340, 5222260), "scale": 0.1515, "s_tol": 0.025, "r_tol": 5.0, "win": 350},
    "12A": {"roads": ["state st", "tower dr"], "bnd": False, "rail": False, "hydro": False,
            "hint": (580550, 5222250), "scale": 0.1515, "s_tol": 0.025, "r_tol": 5.0, "rot_override": 45.0, "win": 550},
    "12B": {"roads": ["tower dr", "marist dr"], "bnd": False, "rail": False, "hydro": False,
            "hint": (580060, 5222180), "scale": 0.1515, "s_tol": 0.025, "r_tol": 6.0, "rot_override": 19.4, "win": 350},
    "13":  {"roads": ["main st", "state st", "st francis", "upland rd", "franklin st", "poplar st"],
            "bnd": True, "rail": True, "hydro": False,
            "hint": (580770, 5222780), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "14":  {"roads": ["high st", "mckinley st", "pine st", "roosevelt ave", "lincoln st", "poplar st", "franklin st", "madison ave", "st francis"],
            "bnd": False, "rail": False, "hydro": False,
            "hint": (580780, 5222750), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 350},
    "15":  {"roads": ["main st", "st john ave", "mcbride ave", "bridge st", "washington ave", "franklin st", "coolidge st"],
            "bnd": False, "rail": True, "hydro": False,
            "hint": (581140, 5222750), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "16":  {"roads": ["violette st", "poplar st", "center st", "watermill rd", "maple ave", "pond rd"],
            "bnd": False, "rail": False, "hydro": False,
            "hint": (580160, 5223190), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "17":  {"roads": ["main st", "st bruno st", "birch ave", "park st", "notre dame st", "montcalm st", "school dr"],
            "bnd": False, "rail": True, "hydro": False,
            "hint": (580440, 5223910), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "18":  {"roads": ["main st", "tyler st", "jackson st", "cote st", "harrison st", "adams st", "ferry st", "jefferson st"],
            "bnd": False, "rail": True, "hydro": False,
            "hint": (580100, 5224460), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 350},
    "18B": {"roads": ["marion dr", "harrison st", "cote st"], "bnd": False, "rail": False, "hydro": False,
            "hint": (580020, 5223800), "scale": 0.1515, "s_tol": 0.025, "r_tol": 5.0, "rot_override": 46.5, "win": 350},
    "18C": {"roads": ["clover hill dr", "laplante hts", "leola ave", "champlain st"], "bnd": False, "rail": False, "hydro": False,
            "hint": (579920, 5224080), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "19":  {"roads": ["champlain st", "lynne st", "fulton st", "patricia st", "elder ave"], "bnd": False, "rail": False, "hydro": False,
            "hint": (579330, 5224100), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "20":  {"roads": ["main st", "lynne st", "champlain st", "fulton st", "garfield ave", "pierce st", "morse st"],
            "bnd": False, "rail": True, "hydro": False,
            "hint": (579850, 5224720), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 350},
    "21":  {"roads": ["main st", "morse st", "wright st", "industrial dr"], "bnd": False, "rail": True, "hydro": False,
            "hint": (579590, 5225240), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 300},
    "22":  {"roads": ["main st"], "bnd": False, "rail": True, "hydro": True,
            "hint": (579700, 5225430), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 350},
    "23":  {"roads": ["hillside st", "main st", "wilson st", "monroe st", "church st", "berry ave"],
            "bnd": False, "rail": True, "hydro": False,
            "hint": (578700, 5226390), "scale": 0.1515, "s_tol": 0.025, "r_tol": 5.0, "win": 350},
    "24":  {"roads": ["main st", "church st", "old mill rd"], "bnd": False, "rail": True, "hydro": True,
            "hint": (579100, 5226600), "scale": 0.1515, "s_tol": 0.025, "r_tol": 4.0, "win": 400},
    "25":  {"roads": ["main st"], "bnd": False, "rail": True, "hydro": True,
            "hint": (578500, 5227050), "scale": 0.1515, "s_tol": 0.025, "r_tol": 5.0, "rot_override": -48.5, "win": 500},
}


def _sample_lines(geoms: list, step_m: float, clip_box=None) -> np.ndarray:
    pts = []
    for g in geoms:
        if clip_box is not None:
            g = g.intersection(clip_box)
        if g.is_empty:
            continue
        if g.geom_type == "LineString":
            ls = [g]
        elif g.geom_type in ("MultiLineString", "GeometryCollection"):
            ls = [x for x in g.geoms if x.geom_type == "LineString"]
        elif g.geom_type == "Polygon":
            ls = [g.exterior] + list(g.interiors)
        elif g.geom_type == "MultiPolygon":
            ls = [p.exterior for p in g.geoms]
        else:
            continue
        for ln in ls:
            L = ln.length
            if L < 1.0:
                continue
            n = max(2, int(L / step_m) + 1)
            for d in np.linspace(0.0, L, n):
                p = ln.interpolate(d)
                pts.append((p.x, p.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_ink_and_dt(sheet: str, nl: dict, ds: int):
    im = cv2.imread(C.sheet_img_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    ink = np.zeros((H, W), dtype=np.uint8)
    # Keep strictly inside neatline (avoid frame borders & legend/lot table!)
    pad = 18
    y0, y1 = nl["top"] + pad, nl["bot"] - pad
    x0, x1 = nl["left"] + pad, nl["right"] - pad
    ink[y0:y1, x0:x1] = (im[y0:y1, x0:x1] < 160).astype(np.uint8)
    # Downsample slightly for fast, smooth DT; keep crisp lines via max-pooling (dilate before resize)
    if ds > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (ds, ds))
        dil = cv2.dilate(ink, k)
        sm = dil[::ds, ::ds]
    else:
        sm = ink
    # Distance to nearest ink pixel (in downsampled px)
    dt = cv2.distanceTransform((1 - sm).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    return sm, dt, (x0, y0, x1, y1), (W, H)


def _fit_sheet(args):
    sheet, meta_s, spec, bnd_utm_wkt, te_data = args
    from shapely import wkt
    bnd = wkt.loads(bnd_utm_wkt)
    is_rural = sheet in C.RURAL_SHEETS
    ds = 4 if is_rural else 3
    sm, dt, (x0, y0, x1, y1), (W, H) = _sheet_ink_and_dt(sheet, meta_s["neatline"], ds)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    s0 = spec["scale"]
    rot0 = spec.get("rot_override", meta_s["rot_deg_init"])
    hx, hy = spec["hint"]

    # Build weighted target point sets in UTM
    half_w = (x1 - x0) * 0.5 * s0
    half_h = (y1 - y0) * 0.5 * s0
    rad = math.hypot(half_w, half_h) + spec["win"]
    cbox = box(hx - rad, hy - rad, hx + rad, hy + rad)

    step_m = 45.0 if is_rural else 12.0
    named = te_data["named"]
    road_pts_list = []
    for rname in spec["roads"]:
        gs = named.get(rname, [])
        if gs:
            p = _sample_lines(gs, step_m, cbox)
            if len(p):
                road_pts_list.append(p)
    # Also include secondary/unnamed local roads near hint at lower weight so grid aligns fully
    all_road_pts = np.vstack(road_pts_list) if road_pts_list else np.zeros((0, 2))
    extra_pts = _sample_lines(te_data["roads_all"], step_m * 1.6, cbox) if not is_rural else np.zeros((0, 2))
    rail_pts = _sample_lines(te_data["rail"], step_m * 1.2, cbox) if spec["rail"] else np.zeros((0, 2))
    hydro_pts = _sample_lines(te_data["hydro"], step_m * 1.5, cbox) if spec["hydro"] else np.zeros((0, 2))
    bnd_pts = _sample_lines([bnd.boundary], step_m * 1.0, cbox) if spec["bnd"] else np.zeros((0, 2))

    # Weight and target offset from linework (roads: centerline sits ~6-8m from curb; rail/bnd/hydro: ~0-3m)
    hd, wd = dt.shape
    m_per_dpx = s0 * ds

    def score_params(tx, ty, s, rot_deg, cap_m=None):
        th = math.radians(rot_deg)
        c, sn = math.cos(th), math.sin(th)
        def eval_pts(pts, w_val, target_off_m, cap):
            if len(pts) == 0:
                return 0.0, 0.0, 0
            de = (pts[:, 0] - tx) / s
            dn = (pts[:, 1] - ty) / s
            dx = c * de + sn * dn
            dy = -sn * de + c * dn
            px = ((cx + dx) / ds).astype(np.int32)
            py = ((cy - dy) / ds).astype(np.int32)
            # Inside neatline region only!
            ok = (px >= x0 // ds) & (px < x1 // ds) & (py >= y0 // ds) & (py < y1 // ds)
            nin = int(ok.sum())
            if nin == 0:
                return 0.0, 0.0, 0
            d_m = dt[py[ok], px[ok]] * (s * ds)
            err = np.abs(d_m - target_off_m)
            # Robust Huber-like capped cost so features outside sheet ink don't explode
            cost = np.minimum(err, cap)
            return float(cost.sum()) * w_val, float(nin) * w_val, nin

        cap_r = cap_m if cap_m is not None else (120.0 if is_rural else 28.0)
        cap_b = cap_m if cap_m is not None else (150.0 if is_rural else 35.0)
        road_off = 7.5 if is_rural else 7.0  # ~half of 50' ROW
        c_sum, w_sum, n_tot = 0.0, 0.0, 0
        for pts, wt, off, cp in (
            (all_road_pts, 3.0, road_off, cap_r),
            (extra_pts, 0.6, road_off, cap_r),
            (rail_pts, 1.5, 4.0, cap_r),
            (hydro_pts, 1.0, 2.0, cap_b),
            (bnd_pts, 2.8, 0.0, cap_b),
        ):
            cs, ws, ni = eval_pts(pts, wt, off, cp)
            c_sum += cs; w_sum += ws; n_tot += ni
        if n_tot < (15 if not is_rural else 20):
            return 1e9, 0
        # Slight penalty for pushing points completely outside the neatline (coverage reward)
        mean_err = c_sum / w_sum
        # Reward sheets covering more of their named road points
        target_n = max(1, len(all_road_pts) + len(bnd_pts))
        cov_bonus = min(1.0, (n_tot / (target_n * 0.7 + 1.0)))
        return mean_err + (1.0 - cov_bonus) * (25.0 if is_rural else 6.0), n_tot

    # Stage 1: coarse grid search around hint
    win = spec["win"]
    step_xy = 120.0 if is_rural else 30.0
    xs = np.arange(hx - win, hx + win + 1, step_xy)
    ys = np.arange(hy - win, hy + win + 1, step_xy)
    rots = np.linspace(rot0 - spec["r_tol"], rot0 + spec["r_tol"], 5)
    best = (1e9, hx, hy, s0, rot0, 0)
    for rot in rots:
        for tx in xs:
            for ty in ys:
                sc, ni = score_params(tx, ty, s0, rot)
                if sc < best[0]:
                    best = (sc, float(tx), float(ty), s0, float(rot), ni)

    # Stage 2: medium grid refining (tx, ty, scale, rot)
    _, bx, by, bs, br, _ = best
    dxy = step_xy * 1.1
    sxy = step_xy * 0.25
    scales = np.linspace(s0 * (1 - spec["s_tol"]), s0 * (1 + spec["s_tol"]), 5)
    rots2 = np.linspace(br - 2.0, br + 2.0, 5)
    for sc_try in scales:
        for rot in rots2:
            for tx in np.arange(bx - dxy, bx + dxy + 1, sxy):
                for ty in np.arange(by - dxy, by + dxy + 1, sxy):
                    sc, ni = score_params(tx, ty, sc_try, rot)
                    if sc < best[0]:
                        best = (sc, float(tx), float(ty), float(sc_try), float(rot), ni)

    # Stage 3: fine Nelder-Mead optimization
    _, bx, by, bs, br, _ = best
    s_lo, s_hi = s0 * (1 - spec["s_tol"]), s0 * (1 + spec["s_tol"])
    r_lo, r_hi = rot0 - spec["r_tol"] - 2.0, rot0 + spec["r_tol"] + 2.0

    def obj(p):
        tx, ty, s, r = p
        if not (s_lo <= s <= s_hi and r_lo <= r <= r_hi):
            return 1e9
        sc, _ = score_params(tx, ty, s, r, cap_m=(60.0 if is_rural else 16.0))
        return sc

    res = minimize(obj, [bx, by, bs, br], method="Nelder-Mead",
                   options={"xatol": 0.5, "fatol": 0.01, "maxiter": 250})
    tx, ty, s, r = res.x
    # Compute final median road error in meters on named roads only!
    def road_median_m():
        if len(all_road_pts) == 0:
            return None
        th = math.radians(r)
        c, sn = math.cos(th), math.sin(th)
        de = (all_road_pts[:, 0] - tx) / s
        dn = (all_road_pts[:, 1] - ty) / s
        dx = c * de + sn * dn
        dy = -sn * de + c * dn
        px = ((cx + dx) / ds).astype(np.int32)
        py = ((cy - dy) / ds).astype(np.int32)
        ok = (px >= x0 // ds) & (px < x1 // ds) & (py >= y0 // ds) & (py < y1 // ds)
        if ok.sum() == 0:
            return None
        d_m = dt[py[ok], px[ok]] * (s * ds)
        return round(float(np.median(np.abs(d_m - (7.5 if is_rural else 7.0)))), 2)

    med_m = road_median_m()
    sc_fin, n_fin = score_params(tx, ty, s, r, cap_m=(60.0 if is_rural else 16.0))
    return sheet, {
        "cx": round(cx, 2), "cy": round(cy, 2),
        "tx": round(float(tx), 2), "ty": round(float(ty), 2),
        "m_per_px": round(float(s), 6),
        "rot_deg": round(float(r), 3),
        "rot_init": round(float(rot0), 3),
        "scale_ratio": round(float(s / s0), 4),
        "score": round(float(sc_fin), 2),
        "road_med_m": med_m,
        "n_pts": int(n_fin),
        "neatline": meta_s["neatline"],
        "img_wh": [W, H],
    }


def render_qa(tfs: dict, bnd, te):
    def sheet_box_utm(tf):
        nl = tf["neatline"]
        corners = np.array([
            [nl["left"], nl["top"]], [nl["right"], nl["top"]],
            [nl["right"], nl["bot"]], [nl["left"], nl["bot"]],
            [nl["left"], nl["top"]],
        ], dtype=np.float64)
        return G.px_pts_to_utm(corners, tf)

    # 1) Rural overview (M1-M11) with actual downsampled linework rasterized onto UTM canvas!
    bx0, by0, bx1, by1 = bnd.bounds
    fig, ax = plt.subplots(figsize=(14, 16), dpi=130)
    for nm, mt, g in te["hydro"]:
        ax.plot(*g.xy, color="#4499ee", lw=1.0, alpha=0.6)
    for nm, mt, g in te["rail"]:
        ax.plot(*g.xy, color="#9944cc", lw=1.0, ls="--", alpha=0.6)
    for nm, mt, g in te["roads"]:
        ax.plot(*g.xy, color="#ff3322", lw=0.8, alpha=0.75)
    for g in (bnd.geoms if bnd.geom_type == "MultiPolygon" else [bnd]):
        ax.plot(*g.exterior.xy, "g-", lw=2.2, alpha=0.9)
    for s in C.RURAL_SHEETS:
        tf = tfs[s]
        c = sheet_box_utm(tf)
        ax.plot(c[:, 0], c[:, 1], color="#114488", lw=1.1, alpha=0.85)
        ax.text(tf["tx"], tf["ty"], f"M{s}", fontsize=10, fontweight="bold", color="#114488",
                ha="center", va="center", bbox=dict(fc="white", alpha=0.7, pad=1, ec="none"))
    ax.set_xlim(bx0 - 600, bx1 + 600); ax.set_ylim(by0 - 600, by1 + 600)
    ax.set_aspect("equal"); ax.set_title("Van Buren Rural Sheet Footprints vs TIGER")
    fig.tight_layout(); fig.savefig(os.path.join(C.QA_DIR, "georef_rural_boxes.png")); plt.close(fig)

    # 2) Urban overview (M3A, M12A-M25)
    fig, ax = plt.subplots(figsize=(14, 14), dpi=130)
    for nm, mt, g in te["hydro"]:
        ax.plot(*g.xy, color="#4499ee", lw=1.2, alpha=0.6)
    for nm, mt, g in te["rail"]:
        ax.plot(*g.xy, color="#9944cc", lw=1.2, ls="--", alpha=0.6)
    for nm, mt, g in te["roads"]:
        ax.plot(*g.xy, color="#ff3322", lw=0.9, alpha=0.85)
    for g in (bnd.geoms if bnd.geom_type == "MultiPolygon" else [bnd]):
        ax.plot(*g.exterior.xy, "g-", lw=2.0, alpha=0.9)
    for s in C.URBAN_SHEETS:
        tf = tfs[s]
        c = sheet_box_utm(tf)
        ax.plot(c[:, 0], c[:, 1], color="#114488", lw=1.0, alpha=0.85)
        ax.text(tf["tx"], tf["ty"], f"M{s}", fontsize=8, fontweight="bold", color="#114488",
                ha="center", va="center", bbox=dict(fc="white", alpha=0.7, pad=1, ec="none"))
    ax.set_xlim(577500, 581800); ax.set_ylim(5221400, 5227800)
    ax.set_aspect("equal"); ax.set_title("Van Buren Urban Sheet Footprints vs TIGER")
    fig.tight_layout(); fig.savefig(os.path.join(C.QA_DIR, "georef_urban_boxes.png")); plt.close(fig)

    # 3) Direct ink-vs-TIGER alignment tiles for ALL 29 sheets! (6x5 grid, each sheet in image coords with TIGER overlaid!)
    tw, th = 460, 310
    grid = np.full((5 * th, 6 * tw, 3), 255, dtype=np.uint8)
    for idx, s in enumerate(C.ALL_SHEETS):
        tf = tfs[s]
        im = cv2.imread(C.sheet_img_path(s), cv2.IMREAD_GRAYSCALE)
        H, W = im.shape
        sm = cv2.resize(im, (tw - 4, th - 4), interpolation=cv2.INTER_AREA)
        tile = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
        sx, sy = (tw - 4) / W, (th - 4) / H
        # Project TIGER roads (red), hydro (blue), rail (purple), bnd (green) onto sheet px!
        def draw_geoms(gs, color, thick=1):
            for g in gs:
                lns = [g] if g.geom_type == "LineString" else (list(g.geoms) if g.geom_type == "MultiLineString" else [])
                for ln in lns:
                    arr = np.asarray(ln.coords, dtype=np.float64)[:, :2]
                    px = G.utm_pts_to_px(arr, tf)
                    pts = np.column_stack([px[:, 0] * sx, px[:, 1] * sy]).astype(np.int32)
                    cv2.polylines(tile, [pts], False, color, thick, lineType=cv2.LINE_AA)
        draw_geoms([g for _, _, g in te["hydro"]], (220, 120, 20), 1)
        draw_geoms([g for _, _, g in te["rail"]], (180, 50, 180), 1)
        draw_geoms([g for _, _, g in te["roads"]], (30, 30, 235), 1)
        bgeoms = [bnd.boundary] if bnd.boundary.geom_type == "LineString" else list(bnd.boundary.geoms)
        draw_geoms(bgeoms, (20, 160, 20), 2)
        r, c = divmod(idx, 6)
        grid[r * th + 2:(r + 1) * th - 2, c * tw + 2:(c + 1) * tw - 2] = tile
        cv2.putText(grid, f"M{s} r={tf['rot_deg']:.1f} s={tf['m_per_px']:.3f} e={tf['road_med_m']}",
                    (c * tw + 8, r * th + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_tiles.png"), grid)
    print("Saved georef_rural_boxes.png, georef_urban_boxes.png, georef_tiles.png")


def main():
    t0 = time.time()
    meta = json.load(open(os.path.join(C.WORK_DIR, "sheet_meta.json")))
    bnd = G.load_boundary_utm()
    te = G.load_tiger_edges()
    te_data = {
        "named": te["named_roads"],
        "roads_all": [g for _, _, g in te["roads"]],
        "rail": [g for _, _, g in te["rail"]],
        "hydro": [g for _, _, g in te["hydro"]],
    }
    bnd_wkt = bnd.wkt
    sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    tasks = [(s, meta[s], SHEET_SPECS[s], bnd_wkt, te_data) for s in sheets]
    tfs = G.load_transforms()
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as ex:
        for s, tf in ex.map(_fit_sheet, tasks):
            tfs[s] = tf
            print(f"M{s:>3s}: tx={tf['tx']:8.1f} ty={tf['ty']:9.1f} s={tf['m_per_px']:.5f} ({tf['scale_ratio']:.3f}x) rot={tf['rot_deg']:+6.2f} (init {tf['rot_init']:+6.2f}) med={tf['road_med_m']}m score={tf['score']:.2f} n={tf['n_pts']}")
    G.save_transforms(tfs)
    if all(s in tfs for s in C.ALL_SHEETS):
        render_qa(tfs, bnd, te)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
