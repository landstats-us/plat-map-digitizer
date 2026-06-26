"""Stage 3: georeference via the INDEX sheet (the only artifact showing the whole
town AND where each of the 35 detail sheets sits).

The Index is drawn NORTH-UP (its town silhouette fits the cousub at ~0deg rotation,
and its north arrow points up). The detail SHEETS, by contrast, are windows of the
1969 compilation, which is tilted ~46deg from north so the long town fits the
landscape page (see config.CONTENT_ROT_DEG). So this module produces:

  A. SHEET CENTRES - each detail sheet's ground centre in UTM, from a reviewed
     fractional lookup (SHEET_CENTERS_FRAC) read off the north-up Index and mapped
     through the COUSUB's own UTM bounding box. Mapping fractions through the cousub
     bbox (rather than a fitted silhouette) is robust to the hand-drawn index outline
     not matching the Census shoreline; the town's 46deg tilt is already baked into
     the (north-up) fractional positions. Verify with `python3 index.py overlay`.
  B. CONTENT ROTATION - config.CONTENT_ROT_DEG, applied by georeference.py to orient
     each sheet's parcels to UTM north.

A trimmed similarity ICP of the index silhouette -> cousub is also computed, purely
to CONFIRM the index is ~north-up (rotation ~0) and for the QA overlay.
Output: data/otisfield/georef/index.json + qa overlays.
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

# --- reviewed sheet centres, as (fx, fy) FRACTION of the TOWN bbox (0,0)=NW corner,
# (1,1)=SE corner, read off the north-up Index. Verify/adjust with
# `python3 index.py overlay`. ---
SHEET_CENTERS_FRAC = {
    # rural grid, north (top) -> south (bottom)
    "R06": (0.45, 0.06), "R05": (0.43, 0.20), "R04": (0.58, 0.26),
    "R07": (0.30, 0.32), "R08": (0.46, 0.40), "R03": (0.66, 0.37),
    "R13": (0.22, 0.47), "R09": (0.49, 0.51), "R02": (0.70, 0.47),
    "R12": (0.26, 0.56), "R01": (0.78, 0.64),
    "R11": (0.30, 0.69), "R10": (0.51, 0.69),
    # urban insets
    "U18": (0.30, 0.12), "U19": (0.50, 0.17), "U20": (0.37, 0.30),
    "U01": (0.52, 0.30), "U02": (0.72, 0.27), "U03": (0.74, 0.31),
    "U04": (0.74, 0.35), "U05": (0.79, 0.36), "U06": (0.81, 0.30),
    "U07": (0.83, 0.34), "U08": (0.84, 0.41), "U09A": (0.85, 0.50),
    "U09": (0.84, 0.54), "U10": (0.84, 0.57), "U11": (0.80, 0.62),
    "U12": (0.60, 0.58), "U13": (0.62, 0.54), "U14": (0.57, 0.53),
    "U15": (0.53, 0.50), "U16": (0.51, 0.51), "U17": (0.55, 0.53),
    "U21": (0.48, 0.59),
}

MAP_LEFT_FRAC = 0.40        # town map begins here on the Index (legend is to the left)


def _face_bounds(sheet):
    m = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    return [int(v) for v in m["frame_px"]]


def extract_silhouette(inset=30, bottom_title=0.05, min_dim=70, ratio=0.04, step=4):
    """Town silhouette (Nx2 px) = concave hull of the LONG-line ink in the RIGHT part
    of the Index face (drops glyph text via min_dim; drops the legend via MAP_LEFT_FRAC;
    drops the bottom collar/scale bar via bottom_title). QA / rotation-check only."""
    x0, y0, x1, y1 = _face_bounds("Index")
    x0 = max(x0 + inset, int(MAP_LEFT_FRAC * (x1 + x0)))
    y0 += inset; x1 -= inset; y1 -= inset
    g = cv2.imread(C.raster_path("Index"), cv2.IMREAD_GRAYSCALE)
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
    if len(pts) > 9000:
        pts = pts[:: int(np.ceil(len(pts) / 9000))]
    hull = shapely.concave_hull(MultiPoint(pts.tolist()), ratio=ratio)
    if hull.geom_type == "MultiPolygon":
        hull = max(hull.geoms, key=lambda p: p.area)
    return np.array(hull.exterior.coords) + np.array([x0, y0])


def fit_to_cousub(townpx, keep=0.82):
    """Trimmed similarity ICP, index px (y-up) -> cousub UTM. Confirms rotation ~0."""
    cou = G.load_cousub_utm()
    tgt = G.resample_ring(np.array(cou.exterior.coords), 2000)
    tree = cKDTree(tgt)
    src = townpx.astype(float).copy(); src[:, 1] = -src[:, 1]
    src = G.resample_ring(src, 1400)
    mu_s, mu_t = src.mean(0), tgt.mean(0)
    s0 = (tgt.max(0) - tgt.min(0)).mean() / (src.max(0) - src.min(0)).mean()
    best = None
    for deg in range(-30, 31, 3):
        th = np.radians(deg); c, sn = np.cos(th), np.sin(th)
        R = np.array([[c, -sn], [sn, c]]); s = s0; t = mu_t - s0 * (R @ mu_s)
        for _ in range(50):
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
            "rotation_deg": round(G.rotation_angle_deg(R), 3), "init_deg": deg}


def cousub_bbox():
    return G.load_cousub_utm().bounds          # (minx, miny, maxx, maxy)


def center_utm(sheet, bb):
    fx, fy = SHEET_CENTERS_FRAC[sheet]
    minx, miny, maxx, maxy = bb
    return [minx + fx * (maxx - minx), maxy - fy * (maxy - miny)]


def build(write=True):
    bb = cousub_bbox()
    centers_utm = {s: center_utm(s, bb) for s in SHEET_CENTERS_FRAC}
    try:
        fit = fit_to_cousub(extract_silhouette())
    except Exception as e:
        fit = {"error": str(e)}
    out = {"content_rot_deg": C.CONTENT_ROT_DEG, "cousub_bbox_utm": list(bb),
           "silhouette_fit": fit,
           "centers_utm": {s: [round(v, 2) for v in p] for s, p in centers_utm.items()}}
    if write:
        json.dump(out, open(os.path.join(C.GEOREF_DIR, "index.json"), "w"), indent=1)
    return out


def overlay_centers():
    """QA: draw each sheet's centre fraction on the Index (north-up), with a 10x10
    town-bbox grid, so the lookup can be checked against the printed R-n/U-n labels."""
    townpx = extract_silhouette()
    bx0, by0 = townpx[:, 0].min(), townpx[:, 1].min()
    bx1, by1 = townpx[:, 0].max(), townpx[:, 1].max()
    img = cv2.imread(C.raster_path("Index"))
    cv2.polylines(img, [townpx.astype(np.int32).reshape(-1, 1, 2)], True, (0, 180, 0), 4)
    for k in range(11):
        x = int(bx0 + k / 10 * (bx1 - bx0)); y = int(by0 + k / 10 * (by1 - by0))
        cv2.line(img, (x, int(by0)), (x, int(by1)), (200, 200, 200), 1)
        cv2.line(img, (int(bx0), y), (int(bx1), y), (200, 200, 200), 1)
    for s, (fx, fy) in SHEET_CENTERS_FRAC.items():
        x = int(bx0 + fx * (bx1 - bx0)); y = int(by0 + fy * (by1 - by0))
        col = (0, 0, 255) if s.startswith("R") else (255, 0, 0)
        cv2.circle(img, (x, y), 11, col, -1)
        cv2.putText(img, s, (x + 11, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    out = os.path.join(C.QA_DIR, "index_centers.png")
    cv2.imwrite(out, img); print("wrote", out)


def overlay_fit():
    """QA: cousub (green) + water (blue) + placed sheet centres (UTM, north-up)."""
    bb = cousub_bbox()
    cou = np.array(G.load_cousub_utm().exterior.coords)
    cen = {s: np.array(center_utm(s, bb)) for s in SHEET_CENTERS_FRAC}
    pts = np.vstack([cou] + [v[None] for v in cen.values()])
    mn, mx = pts.min(0), pts.max(0)
    W = 1100; H = int(W * (mx[1] - mn[1]) / (mx[0] - mn[0])) + 1

    def ti(P):
        q = (np.atleast_2d(P) - mn) / (mx - mn)
        return np.column_stack([(q[:, 0] * (W - 20) + 10).astype(int),
                                ((1 - q[:, 1]) * (H - 20) + 10).astype(int)])
    im = np.full((H + 1, W + 1, 3), 255, np.uint8)
    water = G.load_water_utm()
    for pg in (water.geoms if water.geom_type == "MultiPolygon" else [water]):
        if not pg.is_empty:
            cv2.fillPoly(im, [ti(np.array(pg.exterior.coords)).reshape(-1, 1, 2)], (240, 200, 150))
    cv2.polylines(im, [ti(cou).reshape(-1, 1, 2)], True, (0, 150, 0), 2)
    for s, c in cen.items():
        p = ti(c)[0]
        col = (0, 0, 200) if s.startswith("R") else (200, 0, 0)
        cv2.circle(im, tuple(p), 5, col, -1)
        cv2.putText(im, s, (p[0] + 4, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    out = os.path.join(C.QA_DIR, "index_fit.png"); cv2.imwrite(out, im); print("wrote", out)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "overlay":
        overlay_centers(); overlay_fit(); return
    out = build()
    sf = out["silhouette_fit"]
    print(f"Built {len(out['centers_utm'])} sheet centres from cousub bbox. "
          f"content_rot={out['content_rot_deg']}deg")
    print(f"  silhouette rotation check: {sf.get('rotation_deg')}deg "
          f"(rms {sf.get('rms_m')}m) -> index is ~north-up. Wrote georef/index.json")


if __name__ == "__main__":
    main()
