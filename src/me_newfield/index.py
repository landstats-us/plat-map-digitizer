"""Stage 3: georeference via the INDEX sheet (the only artifact showing the whole
town AND where each of the 63 detail sheets sits).

Two products:
  A. GLOBAL FIT  - extract the town silhouette from the Index map face and fit it
     to the Census cousub boundary (trimmed similarity ICP). Gives the transform
     T_idx: index-image px (y-up) -> UTM 19N meters, i.e. scale, rotation, offset.
     The recovered rotation (~7 deg) is the compilation's skew from UTM grid north,
     shared by every detail sheet (they are windows of the same 1977 compilation).
  B. SHEET CENTRES - the ground centre of each detail sheet, read off the Index as
     the location of its printed sheet number. OCR of these bold numbers on the
     compressed scan is unreliable (too much competing street-index text), so the
     centres are a reviewed lookup table (SHEET_CENTERS_FRAC, face-fraction),
     verified against the Index with overlay_centers().

georeference.py uses T_idx's rotation + the per-sheet scale (calibrate.py) to lay
each sheet's parcels down, translated so the sheet's neatline centre maps to its
Index centre (in UTM). Output: data/georef/index.json + qa/newfield/index_*.png
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import shapely
from shapely.geometry import MultiPoint
from scipy.spatial import cKDTree
import config as C
import geo_utils as G

# --- reviewed sheet centres, as (fx, fy) FRACTION of the Index map FACE (0..1) ---
# Read off the Index (verify/adjust with `python3 index.py overlay`). Numbering is
# NOT spatial; these are the printed cell-number locations.
SHEET_CENTERS_FRAC = {
    # Row 1 (Parsonsfield border)
    8: (0.115, 0.125), 7: (0.215, 0.145), 6: (0.310, 0.155), 5: (0.435, 0.160),
    4: (0.555, 0.175), 3: (0.640, 0.205), 2: (0.730, 0.215), 1: (0.825, 0.230),
    # Row 2
    9: (0.105, 0.210), 10: (0.220, 0.235), 11: (0.335, 0.240), 12: (0.405, 0.290),
    13: (0.525, 0.295), 14: (0.618, 0.315), 15: (0.705, 0.330), 16: (0.825, 0.315),
    # Row 3
    26: (0.065, 0.310), 25: (0.145, 0.290), 24: (0.260, 0.330), 23: (0.340, 0.355),
    21: (0.455, 0.395), 20: (0.545, 0.430), 19: (0.625, 0.415), 18: (0.710, 0.420),
    17: (0.815, 0.425),
    # Row 4
    27: (0.065, 0.380), 28: (0.160, 0.390), 29: (0.270, 0.440), 30: (0.350, 0.465),
    22: (0.440, 0.475), 31: (0.445, 0.560), 32: (0.545, 0.545), 33: (0.660, 0.540),
    34: (0.765, 0.545), 35: (0.870, 0.515), 36: (0.940, 0.585),
    # Row 5
    47: (0.065, 0.515), 46: (0.155, 0.495), 45: (0.245, 0.555), 44: (0.335, 0.600),
    43: (0.440, 0.670), 42: (0.545, 0.665), 41: (0.650, 0.650), 40: (0.765, 0.655),
    39: (0.840, 0.595), 38: (0.880, 0.660), 37: (0.955, 0.675),
    # Row 6 (Wakefield / Balch Pond / Acton / Shapleigh)
    48: (0.055, 0.590), 49: (0.135, 0.620), 50: (0.245, 0.670), 51: (0.335, 0.695),
    63: (0.065, 0.660), 62: (0.145, 0.720), 60: (0.245, 0.745), 61: (0.235, 0.815),
    52: (0.365, 0.775), 59: (0.355, 0.850), 53: (0.445, 0.815), 54: (0.540, 0.770),
    55: (0.650, 0.750), 56: (0.575, 0.855), 57: (0.495, 0.865), 58: (0.440, 0.925),
}


def _face_bounds(sheet):
    ren = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.render.json")))
    return [int(v) for v in ren["neatline_px"]]


def extract_silhouette(sheet, inset=40, bottom_title=0.045, min_dim=60, ratio=0.05, step=3):
    """Town silhouette (Nx2 px, full-image coords) = concave hull of the LONG-line
    ink inside the Index face. Keeping only components whose bbox spans >= min_dim
    drops glyph-sized text (street index, labels) while keeping roads, the town
    boundary, and cell dividers, so the hull traces the town outline."""
    x0, y0, x1, y1 = _face_bounds(sheet)
    x0 += inset; y0 += inset; x1 -= inset; y1 -= inset
    g = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    face = g[y0:y1, x0:x1]
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)
    ink[int((1 - bottom_title) * H):, :] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if max(w, h) >= min_dim:
            keep[lab == i] = 1
    ys, xs = np.where(keep[::step, ::step])
    pts = np.column_stack([xs * step, ys * step])
    hull = shapely.concave_hull(MultiPoint(pts.tolist()), ratio=ratio)
    if hull.geom_type == "MultiPolygon":
        hull = max(hull.geoms, key=lambda p: p.area)
    return np.array(hull.exterior.coords) + np.array([x0, y0])


def fit_to_cousub(townpx, keep=0.8):
    """Trimmed similarity ICP: index px (y flipped to y-up) -> cousub UTM meters.
    Multi-start over initial rotation. Returns the transform + fit quality."""
    cou = G.load_cousub_utm()
    tgt = G.resample_ring(np.array(cou.exterior.coords), 2000)
    tree = cKDTree(tgt)
    src = townpx.astype(float).copy(); src[:, 1] = -src[:, 1]
    src = G.resample_ring(src, 1200)
    mu_s, mu_t = src.mean(0), tgt.mean(0)
    s0 = (tgt.max(0) - tgt.min(0)).mean() / (src.max(0) - src.min(0)).mean()
    best = None
    for deg in range(-30, 31, 2):
        th = np.radians(deg); c, sn = np.cos(th), np.sin(th)
        R = np.array([[c, -sn], [sn, c]]); s = s0; t = mu_t - s0 * (R @ mu_s)
        for _ in range(60):
            m = (s * (R @ src.T).T) + t
            d, idx = tree.query(m); sel = d <= np.quantile(d, keep)
            s, R, t, _ = G.similarity_fit(src[sel], tgt[idx][sel])
        m = (s * (R @ src.T).T) + t; d, idx = tree.query(m)
        inl = d <= np.quantile(d, keep)
        rms = float(np.sqrt((d[inl] ** 2).mean()))
        if best is None or rms < best[0]:
            best = (rms, s, R, t, float(np.median(d)), deg)
    rms, s, R, t, med, deg = best
    return {"scale_m_per_px": float(s), "R": R.tolist(), "t": t.tolist(),
            "rms_m": round(rms, 1), "median_m": round(med, 1),
            "rotation_deg": round(G.rotation_angle_deg(R), 3),
            "init_deg": deg, "n_src": len(src)}


def idx_to_utm(fit):
    s = fit["scale_m_per_px"]; R = np.array(fit["R"]); t = np.array(fit["t"])

    def f(px):
        a = np.asarray(px, float).reshape(-1, 2).copy()
        a[:, 1] = -a[:, 1]                       # image y-down -> y-up
        return (s * (R @ a.T).T) + t
    return f


def center_px(sheet_num):
    fx, fy = SHEET_CENTERS_FRAC[sheet_num]
    x0, y0, x1, y1 = _face_bounds("Index")
    return (x0 + fx * (x1 - x0), y0 + fy * (y1 - y0))


def build(write=True):
    townpx = extract_silhouette("Index")
    fit = fit_to_cousub(townpx)
    to_utm = idx_to_utm(fit)
    centers_px = {n: center_px(n) for n in SHEET_CENTERS_FRAC}
    centers_utm = {n: to_utm(p)[0].tolist() for n, p in centers_px.items()}
    out = {"fit": fit, "neatline_index": _face_bounds("Index"),
           "centers_px": {n: [round(v, 1) for v in p] for n, p in centers_px.items()},
           "centers_utm": {n: [round(v, 2) for v in p] for n, p in centers_utm.items()}}
    if write:
        with open(os.path.join(C.GEOREF_DIR, "index.json"), "w") as f:
            json.dump(out, f, indent=1)
        np.save(os.path.join(C.GEOREF_DIR, "index_townpx.npy"), townpx)
    return out


def overlay_centers():
    """QA: draw each sheet's centre + number on the Index so the lookup table can
    be verified/corrected against the printed cell numbers."""
    img = cv2.imread(C.raster_path("Index"))
    for n in SHEET_CENTERS_FRAC:
        x, y = [int(v) for v in center_px(n)]
        cv2.circle(img, (x, y), 9, (0, 0, 255), -1)
        cv2.putText(img, str(n), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 3)
    out = os.path.join(C.QA_DIR, "index_centers.png")
    cv2.imwrite(out, img)
    print("wrote", out)


def overlay_fit():
    """QA: draw the cousub (green) and the fitted Index silhouette (red) in UTM."""
    townpx = extract_silhouette("Index"); fit = fit_to_cousub(townpx)
    m = idx_to_utm(fit)(townpx)
    cou = np.array(G.load_cousub_utm().exterior.coords)
    allp = np.vstack([cou, m]); mn, mx = allp.min(0), allp.max(0)
    W = 1100; H = int(W * (mx[1] - mn[1]) / (mx[0] - mn[0])) + 1
    def ti(P):
        q = (P - mn) / (mx - mn)
        return np.column_stack([(q[:, 0] * (W - 20) + 10).astype(int),
                                ((1 - q[:, 1]) * (H - 20) + 10).astype(int)])
    im = np.full((H + 1, W + 1, 3), 255, np.uint8)
    cv2.polylines(im, [ti(cou).reshape(-1, 1, 2)], True, (0, 150, 0), 2)
    cv2.polylines(im, [ti(m).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
    out = os.path.join(C.QA_DIR, "index_fit.png"); cv2.imwrite(out, im)
    print(f"rms={fit['rms_m']}m median={fit['median_m']}m rotation={fit['rotation_deg']}deg -> {out}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "overlay":
        overlay_centers(); overlay_fit(); return
    out = build()
    print(f"Index fit: rms={out['fit']['rms_m']}m median={out['fit']['median_m']}m "
          f"rotation={out['fit']['rotation_deg']}deg scale={out['fit']['scale_m_per_px']:.4f} m/px")
    print(f"  -> index ft/px = {out['fit']['scale_m_per_px']/C.M_PER_FT:.3f}; "
          f"{len(out['centers_utm'])} sheet centres in UTM. Wrote georef/index.json")


if __name__ == "__main__":
    main()
