"""Stage 4: assemble the per-sheet parcels into one georeferenced (UTM) frame.

Cornish's detail sheets are HARD-CUT tiles (no matchline overlap -> adjacent sheets
share no parcels, so Pittston-style shared-parcel stitching is impossible), and the
maps carry no coordinate ground control. So we georeference against the Census
cousub boundary and the town's own Overall sheet:

  1. GLOBAL FRAME: fit the whole-town silhouette from the Overall sheet to the
     cousub boundary (similarity ICP, full 360 rotation search). This pins the
     world frame and renders the Overall ROAD NETWORK into a UTM distance-transform
     grid used as the placement reference. (RMS ~ a few hundred m over an 11 km town.)
  2. LAYOUT PRIOR: the rural sheets tile the town as two N->S columns (verified from
     the Index sheet): West = R01,R04,R05,R08 ; East = R02,R03,R06,R07. Each sheet
     gets a prior centre = its cell on a 2-col x 4-row grid over the cousub bbox.
  3. PLACEMENT: the detail sheets are north-up (small residual rotation). For each
     sheet, take its long-line (road) network and CHAMFER-MATCH it to the Overall
     road grid -- a local (dx,dy,theta) search around the prior. A TRIMMED cost
     (mean of the best-aligning 60% of road points) ignores the neighbour-town
     content each sheet draws past the town line, which has no match on the Overall.

Output: data/cornish/georef/placement.json (per-sheet centre_utm, theta, scale) +
qa/cornish/georef/{overall_fit,placement}.png.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import fitz
from scipy.spatial import cKDTree
import config as C
import geo_utils as G

GRID_RES = 6.0          # m/px for the Overall road reference grid
SIL_DPI = 150           # render dpi for the Overall silhouette + road grid
DET_DPI = 120           # render dpi for detail-sheet line extraction

# Per-sheet placement prior = the sheet's "R-x" label position on the Index sheet,
# expressed as (fx east, fy north) within the town bounding box. (4 read by OCR with
# >89% conf: R02,R04,R05,R08; the other 4 read off the Index layout image.) The town
# tiles as two N->S columns: West=R01,R04,R05,R08 ; East=R02,R03,R06,R07.
INDEX_LABEL_FRAC = {
    "R01": (0.300, 0.780), "R02": (0.737, 0.776), "R03": (0.700, 0.580),
    "R04": (0.318, 0.547), "R05": (0.383, 0.351), "R06": (0.550, 0.420),
    "R07": (0.660, 0.240), "R08": (0.364, 0.141),
}
# Urban village enlargements all blow up the Cornish Village four-corners cluster
# (just N of town centre); priors near there, refined by chamfer.
URBAN_PRIOR = {"U01": (0.46, 0.74), "U02": (0.46, 0.74), "U03": (0.42, 0.76),
               "U04": (0.50, 0.74), "U05": (0.44, 0.72), "U06": (0.40, 0.78),
               "U07": (0.52, 0.73)}


# ---------- similarity fit ----------
def sim_fit(src, dst):
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    mus, mud = src.mean(0), dst.mean(0); s0, d0 = src - mus, dst - mud
    H = s0.T @ d0; U, S, Vt = np.linalg.svd(H); R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    scale = S.sum() / (s0 ** 2).sum(); t = mud - scale * (R @ mus)
    return scale, R, t


# ---------- Overall silhouette + fit ----------
def overall_silhouette(dpi=SIL_DPI, xr=0.76):
    """Ink-density town silhouette from the Overall sheet (captures the narrow
    southern tail) + the cropped grayscale face (for the road grid)."""
    doc = fitz.open(C.pdf_path("Overall")); page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), colorspace=fitz.csGRAY, alpha=False)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy(); doc.close()
    H, W = g.shape
    face = g[int(0.03 * H):int(0.97 * H), int(0.02 * W):int(xr * W)]
    Hf, Wf = face.shape
    ink = (face < 170).astype(np.uint8)
    dens = cv2.boxFilter(ink.astype(np.float32), -1, (25, 25))
    mask = (dens > 0.02).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (38, 38))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    nc, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if nc > 1:
        mask = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    ff = mask.copy(); m2 = np.zeros((Hf + 2, Wf + 2), np.uint8)
    cv2.floodFill(ff, m2, (0, 0), 1); mask = mask | (1 - ff)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(big, 0.004 * cv2.arcLength(big, True), True).reshape(-1, 2).astype(float)
    return ap, face


def fit_overall():
    cou = G.load_cousub_utm()
    cb = np.asarray(cou.exterior.coords); dst = G.resample_ring(cb, 1000)
    ap, face = overall_silhouette()
    Hf, Wf = face.shape
    src = G.resample_ring(np.column_stack([ap[:, 0], Hf - ap[:, 1]]), 1000)
    smin, smax = src.min(0), src.max(0); dmin, dmax = dst.min(0), dst.max(0)
    s0 = float(np.mean((dmax - dmin) / np.maximum(smax - smin, 1e-9)))
    tree = cKDTree(dst); best = None
    for deg in range(0, 360, 5):
        th = np.radians(deg); c, sn = np.cos(th), np.sin(th)
        R = np.array([[c, -sn], [sn, c]]); scale = s0; t = dst.mean(0) - scale * (R @ src.mean(0))
        for _ in range(60):
            moved = (scale * (R @ src.T).T) + t
            d, idx = tree.query(moved); sel = d <= np.quantile(d, 0.85)
            scale, R, t = sim_fit(src[sel], dst[idx[sel]])
        moved = (scale * (R @ src.T).T) + t
        rms = float(np.sqrt(((moved - dst[tree.query(moved)[1]]) ** 2).sum(1).mean()))
        if best is None or rms < best[-1]:
            best = (scale, R.copy(), t.copy(), face, rms)
    scale, R, t, face, rms = best
    theta = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return {"scale": scale, "R": R, "t": t, "face": face, "rms": rms, "theta": theta}


# ---------- road reference grid (Overall ink -> UTM DT) ----------
def build_road_grid(fit):
    scale, R, t, face = fit["scale"], fit["R"], fit["t"], fit["face"]
    Hf, Wf = face.shape
    ink = (face < 170).astype(np.uint8)
    ys, xs = np.where(ink > 0)
    pf = np.column_stack([xs.astype(float), Hf - ys.astype(float)])
    putm = (scale * (R @ pf.T).T) + t
    cou = G.load_cousub_utm(); b = cou.bounds; pad = 2500
    gx0, gy0 = b[0] - pad, b[1] - pad; gx1, gy1 = b[2] + pad, b[3] + pad
    GW = int((gx1 - gx0) / GRID_RES); GH = int((gy1 - gy0) / GRID_RES)
    M = np.zeros((GH, GW), np.uint8)
    gx = ((putm[:, 0] - gx0) / GRID_RES).astype(int)
    gy = (GH - 1 - (putm[:, 1] - gy0) / GRID_RES).astype(int)
    ok = (gx >= 0) & (gx < GW) & (gy >= 0) & (gy < GH); M[gy[ok], gx[ok]] = 1
    M = cv2.dilate(M, np.ones((2, 2), np.uint8))
    DT = np.clip(cv2.distanceTransform(1 - M, cv2.DIST_L2, 5), 0, 30).astype(np.float32)
    return {"M": M, "DT": DT, "gx0": gx0, "gy0": gy0, "GW": GW, "GH": GH, "bounds": b}


# ---------- detail-sheet road lines (meters, sheet frame, y-up, anchor-centred) ----------
def detail_lines(sheet, anchor_m, dpi=DET_DPI):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]; pw = page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), colorspace=fitz.csGRAY, alpha=False)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy(); doc.close()
    H, W = g.shape
    sc = dpi / meta["dpi"]; fr = [int(v * sc) for v in meta["frame_px"]]; pad = int(dpi / 100)
    face = g[fr[1] + pad:fr[3] - pad, fr[0] + pad:fr[2] - pad]
    thr = 170 if meta.get("flattened") else 140
    ink = (face < thr).astype(np.uint8)
    # keep only long/large structures (roads, rivers, major boundaries); drop text + ticks
    nC, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    for i in range(1, nC):
        w, h, a = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        if max(w, h) >= int(dpi * 0.6) or a >= int(dpi * 0.8):
            keep[lab == i] = 1
    ft_per_px = meta["scale_ft_per_in"] / (W / (pw / 72.0))
    Hd, Wd = face.shape
    ys, xs = np.where(keep > 0)
    pm = np.column_stack([xs.astype(float), (Hd - ys.astype(float))]) * ft_per_px * C.M_PER_FT
    if len(pm) > 5000:
        pm = pm[np.random.RandomState(0).choice(len(pm), 5000, replace=False)]
    # centre at the parcel-content ANCHOR (= georeference.py's origin) so the chamfer
    # centre_utm is exactly the world position of the parcel centroid.
    if len(pm):
        pm = pm - np.asarray(anchor_m)
    return pm


# ---------- trimmed chamfer cost + local placement ----------
def chamfer_cost(pm, cx, cy, theta, grid, keep_frac=0.6):
    if theta != 0.0:
        c, s = np.cos(theta), np.sin(theta)
        q = pm @ np.array([[c, s], [-s, c]])     # rotate points by +theta
    else:
        q = pm
    ux = q[:, 0] + cx; uy = q[:, 1] + cy
    ix = ((ux - grid["gx0"]) / GRID_RES).astype(np.int32)
    iy = (grid["GH"] - 1 - (uy - grid["gy0"]) / GRID_RES).astype(np.int32)
    m = (ix >= 0) & (ix < grid["GW"]) & (iy >= 0) & (iy < grid["GH"])
    if m.sum() < len(pm) * 0.4:
        return 1e9
    d = grid["DT"][iy[m], ix[m]]
    d.sort()
    k = max(1, int(len(d) * keep_frac))
    return float(d[:k].mean()) + (len(pm) - m.sum()) / len(pm) * 15.0


def place_sheet(sheet, pm, prior_xy, grid, win=1400, step=120,
                thetas=(-4, -2, 0, 2, 4)):
    px0, py0 = prior_xy
    best = None
    for th_deg in thetas:
        th = np.radians(th_deg)
        for cx in np.arange(px0 - win, px0 + win, step):
            for cy in np.arange(py0 - win, py0 + win, step):
                c = chamfer_cost(pm, cx, cy, th, grid)
                if best is None or c < best[0]:
                    best = (c, cx, cy, th_deg)
    # refine translation + theta around best
    c0 = best
    for th_deg in np.arange(best[3] - 2, best[3] + 2.01, 1.0):
        th = np.radians(th_deg)
        for cx in np.arange(best[1] - step, best[1] + step, 30):
            for cy in np.arange(best[2] - step, best[2] + step, 30):
                c = chamfer_cost(pm, cx, cy, th, grid)
                if c < c0[0]:
                    c0 = (c, cx, cy, th_deg)
    return c0


def main():
    print("Fitting Overall silhouette -> cousub ...")
    fit = fit_overall()
    print(f"  scale={fit['scale']:.3f} m/px  theta={fit['theta']:.2f}  RMS={fit['rms']:.0f} m")
    grid = build_road_grid(fit)
    cou = G.load_cousub_utm(); b = grid["bounds"]
    bb = cou.bounds                                   # town bbox for label-fraction priors

    def frac_to_utm(fx, fy):
        return (bb[0] + fx * (bb[2] - bb[0]), bb[1] + fy * (bb[3] - bb[1]))

    placement = {"frame": "UTM EPSG:26919", "overall_fit": {
        "scale_m_per_px": fit["scale"], "theta_deg": fit["theta"], "rms_m": fit["rms"]},
        "sheets": {}}
    qa_pts = {}

    def do(sheet, prior, win, step):
        poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
        anchor = G.parcel_anchor_m(poly)
        pm = detail_lines(sheet, anchor)
        cost, cx, cy, th = place_sheet(sheet, pm, prior, grid, win=win, step=step)
        ftpx = poly["ft_per_px"]
        placement["sheets"][sheet] = {"center_utm": [round(cx, 1), round(cy, 1)],
                                      "theta_deg": round(th, 2), "ft_per_px": ftpx,
                                      "anchor_m": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
                                      "cost": round(cost, 3), "prior": [round(prior[0]), round(prior[1])]}
        qa_pts[sheet] = (pm, cx, cy, th)
        print(f"  {sheet}: cost={cost:.2f} center=({cx:.0f},{cy:.0f}) theta={th} prior=({prior[0]:.0f},{prior[1]:.0f})")

    for sheet in C.RURAL_SHEETS:
        do(sheet, frac_to_utm(*INDEX_LABEL_FRAC[sheet]), win=900, step=90)
    for sheet in C.URBAN_SHEETS:
        do(sheet, frac_to_utm(*URBAN_PRIOR[sheet]), win=800, step=80)

    with open(os.path.join(C.GEOREF_DIR, "placement.json"), "w") as f:
        json.dump(placement, f, indent=1)

    # QA overlays
    os.makedirs(os.path.join(C.QA_DIR, "georef"), exist_ok=True)
    _qa_overall(fit)
    _qa_placement(grid, qa_pts)
    print("Wrote data/cornish/georef/placement.json + QA overlays")
    return placement


def _qa_overall(fit):
    cou = G.load_cousub_utm(); cb = np.asarray(cou.exterior.coords)
    ap, face = overall_silhouette(); Hf, Wf = face.shape
    src = np.column_stack([ap[:, 0], Hf - ap[:, 1]])
    moved = (fit["scale"] * (fit["R"] @ src.T).T) + fit["t"]
    mn = np.vstack([moved, cb]).min(0); mx = np.vstack([moved, cb]).max(0)
    sc = 900 / max(mx - mn); cw, ch = int((mx[0] - mn[0]) * sc) + 40, int((mx[1] - mn[1]) * sc) + 40
    img = np.full((ch, cw, 3), 255, np.uint8)
    def px(p): return (int((p[0] - mn[0]) * sc) + 20, ch - (int((p[1] - mn[1]) * sc) + 20))
    cv2.polylines(img, [np.array([px(p) for p in cb], np.int32)], True, (0, 150, 0), 2)
    cv2.polylines(img, [np.array([px(p) for p in moved], np.int32)], True, (0, 0, 220), 2)
    cv2.putText(img, f"green=cousub red=Overall RMS={fit['rms']:.0f}m theta={fit['theta']:.1f}",
                (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef", "overall_fit.png"), img)


def _qa_placement(grid, qa_pts):
    M, GW, GH = grid["M"], grid["GW"], grid["GH"]
    vis = cv2.cvtColor(M * 70, cv2.COLOR_GRAY2BGR)
    cou = G.load_cousub_utm(); cp = np.array(cou.exterior.coords)
    cgx = ((cp[:, 0] - grid["gx0"]) / GRID_RES).astype(int)
    cgy = (GH - 1 - (cp[:, 1] - grid["gy0"]) / GRID_RES).astype(int)
    cv2.polylines(vis, [np.column_stack([cgx, cgy])], True, (0, 220, 0), 2)
    cols = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255),
            (255, 255, 0), (0, 128, 255), (160, 160, 0)]
    for i, (sheet, (pm, cx, cy, th)) in enumerate(qa_pts.items()):
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        q = pm @ np.array([[c, s], [-s, c]])
        ux = q[:, 0] + cx; uy = q[:, 1] + cy
        ix = ((ux - grid["gx0"]) / GRID_RES).astype(int)
        iy = (GH - 1 - (uy - grid["gy0"]) / GRID_RES).astype(int)
        m = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        col = cols[i % len(cols)]
        for xx, yy in zip(ix[m][::2], iy[m][::2]):
            vis[yy, xx] = col
    cv2.imwrite(os.path.join(C.QA_DIR, "georef", "placement.png"), vis)


if __name__ == "__main__":
    main()
