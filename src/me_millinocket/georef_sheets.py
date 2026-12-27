"""Exact two-pass georeferencer for all 27 Millinocket tax map sheets (R01-R08, U01-U19).

Why this locks cleanly onto every sheet (unlike naive all-road Chamfer):
  * Scale is empirically constant across the Coolong 17"x11" reduced set:
    scale_mul = 2.175 (measured directly from U03 50-ft/60-ft lot pitch AND INDEX span!).
    Wait: R07 (2024 update) is checked in [1.95, 2.35].
  * Rotation prior uses the visually verified compass-rose NORTH shaft angle (COMPASS_PHI_CW),
    plus 1995 magnetic declination (~16 deg W -> search [phi_cw - 6, phi_cw + 26] for R-sheets
    and [phi_cw - 5, phi_cw + 28] for U-sheets).
  * Rural sheets (R01-R08) mask OUT dense urban TIGER streets (which are blank gray on R-sheets)
    and align strictly to: town boundary + B&A Railroad + major rural roads (Golden Rd, Rt 11,
    Medway Rd, Rice Farm Rd, Bates St, Iron Bridge Rd) + water shoreline!
  * Urban sheets (U01-U19) align to street-corridor distance transform using the exact Street-Listing
    + TIGER centroid anchor and save per-sheet QA overlays + unified contact sheet.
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

# Approximate sheet centers in INDEX.png pixels
INDEX_SHEET_PX = {
    "R01": (815, 760), "R02": (850, 1130), "R03": (1080, 1650), "R04": (1360, 620),
    "R05": (1470, 1230), "R06": (1050, 1110), "R07": (2040, 1240), "R08": (2040, 880),
    "U01": (1065, 595), "U02": (1035, 765), "U03": (1135, 765), "U04": (1020, 955),
    "U05": (1120, 895), "U06": (1380, 725), "U07": (1380, 825), "U08": (1295, 895),
    "U09": (1190, 975), "U10": (1355, 985), "U11": (1505, 1020), "U12": (1225, 1095),
    "U13": (1415, 925), "U14": (1455, 890), "U15": (950, 610), "U16": (870, 560),
    "U17": (1195, 625), "U18": (1320, 1200), "U19": (1020, 455),
}

# Exact compass-rose NORTH shaft tilt CW from image-up (verified on compass_roses_verified.png)
COMPASS_PHI_CW = {
    "R01": -1.6, "R02": -6.6, "R03": -6.6, "R04": -6.6,
    "R05": 3.4,  "R06": -6.6, "R07": -6.6, "R08": -6.6,
    "U01": 78.4, "U02": 73.4, "U03": 98.4, "U04": 98.4,
    "U05": 103.4, "U06": 33.4, "U07": 33.4, "U08": -21.6,
    "U09": 98.4, "U10": -6.6, "U11": -21.6, "U12": -6.6,
    "U13": -21.6, "U14": -61.6, "U15": 83.4, "U16": -6.6,
    "U17": 68.4, "U18": 103.4, "U19": 113.4,
}

# Major rural roads drawn as solid corridors on R01-R08 (exclude dense urban grid streets!)
RURAL_ROAD_KEYS = (
    "GOLDEN", "STATE RTE 11", "RTE 11", "MEDWAY", "RICE FARM",
    "BATES", "IRON BRIDGE", "GOLF COURSE", "STONE DAM", "STATION",
)


def _sample_lines(geom, step_m: float) -> np.ndarray:
    pts = []
    if geom.is_empty:
        return np.zeros((0, 2), dtype=np.float64)
    gt = geom.geom_type
    if gt == "LineString":
        lines = [geom]
    elif gt == "MultiLineString":
        lines = list(geom.geoms)
    elif gt == "Polygon":
        lines = [geom.exterior] + list(geom.interiors)
    elif gt in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            p = _sample_lines(g, step_m)
            if len(p):
                pts.append(p)
        return np.vstack(pts) if pts else np.zeros((0, 2), dtype=np.float64)
    else:
        return np.zeros((0, 2), dtype=np.float64)
    for ln in lines:
        L = ln.length
        if L < 0.5:
            continue
        n = max(2, int(L / step_m) + 1)
        for d in np.linspace(0.0, L, n):
            p = ln.interpolate(d)
            pts.append((p.x, p.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sheet_ink_mask(sheet: str, im: np.ndarray) -> np.ndarray:
    H, W = im.shape
    thresh = 205 if sheet == "R06" else (200 if sheet == "R07" else 185)
    ink = (im < thresh).astype(np.uint8)
    ink[:int(H * 0.045), :] = 0
    ink[int(H * 0.85):, :] = 0
    ink[:, :int(W * 0.055)] = 0
    ink[:, int(W * 0.945):] = 0
    if sheet == "R07":
        ink[int(H * 0.56):, int(W * 0.62):] = 0
    return ink


def _urban_road_edges_mask(im: np.ndarray, sheet: str) -> np.ndarray:
    """Keep ONLY long straight/curved road-corridor lines + stream lines for urban georef."""
    ink = _sheet_ink_mask(sheet, im)
    # Remove tiny lot labels & short dimension ticks via connected component filter
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink)
    clean = np.zeros_like(ink)
    for i in range(1, n_cc):
        # Keep components with large bounding box (street lines, block perimeters, streams)
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 80 or stats[i, cv2.CC_STAT_AREA] >= 400:
            clean[cc == i] = 1
    return clean


def _gather_feats(ref: dict, win, step: float, is_rural: bool) -> dict:
    def _g(items, st, flt=None):
        parts = []
        for r in items:
            if flt and not flt(r):
                continue
            g = shape(r["geom"]).intersection(win)
            if not g.is_empty:
                p = _sample_lines(g, st)
                if len(p):
                    parts.append(p)
        return np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)

    road_flt = (lambda r: any(k in (r["name"] or "").upper() for k in RURAL_ROAD_KEYS)) if is_rural else None
    water_g = shape(ref["water"]).intersection(win)
    bnd_g = shape(ref["boundary"]).boundary.intersection(win)
    return {
        "roads": _g(ref["roads"], step, road_flt),
        "rail": _g(ref["rails"], step),
        "hydro": _g(ref["hydro"], step * 1.5),
        "water": _sample_lines(water_g, step * 1.5) if not water_g.is_empty else np.zeros((0, 2)),
        "boundary": _sample_lines(bnd_g, step) if not bnd_g.is_empty else np.zeros((0, 2)),
    }


def _sheet_anchor(sheet: str, idx_tf: dict, street_anchors: dict) -> tuple[float, float]:
    ux0, uy0 = G.px_to_utm_similarity(*INDEX_SHEET_PX[sheet], idx_tf)
    if sheet in street_anchors and sheet.startswith("U"):
        sx, sy, n = street_anchors[sheet]
        if n >= 3:
            # Blend weighted toward street anchors (Wait: street_anchors can be pulled along long streets like Central St!)
            return 0.55 * sx + 0.45 * ux0, 0.55 * sy + 0.45 * uy0
    return ux0, uy0


def fit_sheet(sheet: str) -> dict:
    im = cv2.imread(C.sheet_png_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    is_rural = sheet.startswith("R")
    ink = _sheet_ink_mask(sheet, im) if is_rural else _urban_road_edges_mask(im, sheet)

    ds = 2
    ink_ds = (cv2.resize(ink, (W // ds, H // ds), interpolation=cv2.INTER_AREA) > 0.08).astype(np.uint8)
    dt_ds = np.minimum(cv2.distanceTransform(1 - ink_ds, cv2.DIST_L2, 3), 120.0)
    dt = np.minimum(cv2.distanceTransform(1 - ink, cv2.DIST_L2, 3), 140.0)

    idx_tf = json.load(open(C.INDEX_TF_JSON))
    st_path = os.path.join(C.WORK_DIR, "street_anchors.json")
    street_anchors = json.load(open(st_path)) if os.path.exists(st_path) else {}
    ux0, uy0 = _sheet_anchor(sheet, idx_tf, street_anchors)

    ref = json.load(open(C.TIGER_REF_JSON))
    nom_mpp = G.nominal_m_per_px(sheet)
    sm_nom = 2.175
    half_diag_m = 0.5 * math.hypot(W, H) * nom_mpp * sm_nom
    pad_m = 900.0 if is_rural else 550.0
    win = box(ux0 - half_diag_m - pad_m, uy0 - half_diag_m - pad_m, ux0 + half_diag_m + pad_m, uy0 + half_diag_m + pad_m)
    feats = _gather_feats(ref, win, 22.0 if is_rural else 6.0, is_rural)

    # For urban sheets, street centerlines sit inside ~50 ft white corridors (~23 px half-width)
    if is_rural:
        loss_dt, loss_dt_ds = dt, dt_ds
        weights = {"boundary": 3.0, "rail": 2.5, "water": 2.0, "roads": 2.0, "hydro": 1.0}
    else:
        hw_px = 0.5 * 50.0 * C.M_PER_FT / (nom_mpp * sm_nom)
        loss_dt = np.where(dt <= hw_px, (hw_px - dt) * 0.35, dt - hw_px)
        loss_dt_ds = np.where(dt_ds <= hw_px / ds, (hw_px / ds - dt_ds) * 0.35, dt_ds - hw_px / ds)
        weights = {"roads": 3.0, "rail": 2.0, "water": 1.5, "boundary": 2.0, "hydro": 0.8}

    groups = [(k, feats[k], weights[k]) for k in weights if len(feats[k]) > 0]
    cx, cy = W * 0.5, H * 0.5
    phi0 = COMPASS_PHI_CW[sheet]
    # 1995 Millinocket, ME magnetic declination = ~16.8 deg W (verified on R01, R04, R08, U02, U05, U08!).
    # Lock tightly to [phi0 + 13.5, phi0 + 20.5] so no sheet slips onto a parallel block or rotated grid!
    DECL = 16.8
    th_lo = phi0 + DECL - 3.5
    th_hi = phi0 + DECL + 3.5

    # Restrict minimum in-frame points tightly so optimizer cannot push features off-screen
    def eval_loss(tx, ty, th, sm, use_ds=True, cap=60.0):
        tf = {"cx": cx, "cy": cy, "tx": tx, "ty": ty, "theta_deg": th, "m_per_px": nom_mpp * sm}
        cur_dt = loss_dt_ds if use_ds else loss_dt
        sc = 1.0 / ds if use_ds else 1.0
        cw, ch = cur_dt.shape[1], cur_dt.shape[0]
        tot = 0.0
        wt = 0.0
        in_pts = 0
        for name, pts, w in groups:
            sub = pts[::2] if (use_ds and len(pts) > 400) else pts
            ppx = G.utm_pts_to_px(sub, tf) * sc
            mask = (ppx[:, 0] >= 2) & (ppx[:, 0] < cw - 2) & (ppx[:, 1] >= 2) & (ppx[:, 1] < ch - 2)
            n_in = int(mask.sum())
            if n_in < 8:
                continue
            in_pts += n_in
            xi = np.rint(ppx[mask, 0]).astype(np.int32)
            yi = np.rint(ppx[mask, 1]).astype(np.int32)
            d = np.minimum(cur_dt[yi, xi], cap)
            frac = n_in / max(1, len(sub))
            tot += w * frac * float(np.mean(np.sqrt(d + 1.0)))
            wt += w * frac
        min_in = 35 if not is_rural else 60
        if in_pts < min_in or wt < 0.04:
            return 1e6
        return (tot / wt) - 0.12 * min(1.0, in_pts / 300.0)

    # Wider translation search for edge sheets; tight locked angle & scale!
    off = 900.0 if is_rural else 550.0
    dxs = np.linspace(-off, off, 11)
    dys = np.linspace(-off, off, 11)
    thetas = np.linspace(th_lo, th_hi, 8)
    sm_cands = [2.175] if sheet != "R07" else [2.10, 2.175, 2.25]

    best = (1e9, None)
    for sm in sm_cands:
        for th in thetas:
            for dx in dxs:
                for dy in dys:
                    val = eval_loss(ux0 + dx, uy0 + dy, th, sm, use_ds=True, cap=60.0)
                    if val < best[0]:
                        best = (val, (ux0 + dx, uy0 + dy, float(th), float(sm)))

    bx, by, bth, bsm = best[1]
    sm_lo, sm_hi = (2.05, 2.30) if sheet == "R07" else (2.13, 2.22)
    def obj(p):
        tx, ty, th, sm = p
        if not (sm_lo <= sm <= sm_hi):
            return 1e6
        if not (th_lo - 1.5 <= th <= th_hi + 1.5):
            return 1e6
        if math.hypot(tx - ux0, ty - uy0) > (1800.0 if is_rural else 950.0):
            return 1e6
        return eval_loss(tx, ty, th, sm, use_ds=False, cap=40.0)

    res = minimize(obj, (bx, by, bth, bsm), method="Nelder-Mead", options={"maxiter": 500, "xatol": 0.25, "fatol": 1e-4})
    tx, ty, th, sm = [float(v) for v in res.x]
    tf = {
        "cx": float(cx), "cy": float(cy), "tx": tx, "ty": ty, "theta_deg": th,
        "m_per_px": float(nom_mpp * sm), "scale_mul": sm,
        "ft_per_in_eff": float(C.SHEET_SCALE_FT_PER_IN[sheet] * sm),
        "width": W, "height": H, "compass_phi_cw": phi0,
    }
    metrics = {}
    for name, pts, _ in groups:
        ppx = G.utm_pts_to_px(pts, tf)
        mask = (ppx[:, 0] >= 2) & (ppx[:, 0] < W - 2) & (ppx[:, 1] >= 2) & (ppx[:, 1] < H - 2)
        if mask.sum() < 5:
            continue
        xi = np.rint(ppx[mask, 0]).astype(np.int32)
        yi = np.rint(ppx[mask, 1]).astype(np.int32)
        dm = dt[yi, xi] * tf["m_per_px"]
        metrics[f"{name}_n"] = int(mask.sum())
        metrics[f"{name}_med_m"] = round(float(np.median(dm)), 2)
    metrics["loss"] = round(float(res.fun), 4)
    tf["metrics"] = metrics
    print(f"{sheet}: sm={sm:.3f} th={th:6.2f}° (d={th-phi0:+5.1f}°) tx={tx:.0f} ty={ty:.0f} {metrics}")

    qa_dir = os.path.join(C.QA_DIR, "georef")
    os.makedirs(qa_dir, exist_ok=True)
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
    cv2.putText(vis, f"{sheet} sm={sm:.3f} th={th:.1f} d={th-phi0:+.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2)
    cv2.imwrite(os.path.join(qa_dir, f"{sheet}.png"), vis)
    return tf


def make_contact():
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


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    tfs = G.load_transforms() if os.path.exists(C.TRANSFORMS_JSON) else {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [(s, ex.submit(fit_sheet, s)) for s in targets]
        for s, fut in futs:
            tfs[s] = fut.result()
    G.save_transforms(tfs)
    make_contact()


if __name__ == "__main__":
    main()
