"""Register all 10 Hartland raster CAD plots (11 map panels: 2, 4, 6, 8, 10, 18,
19, 20, 23, 24, 25) onto the georeferenced Map 0 Index CAD fabric (EPSG:26919).

Each raster PDF is a lossless 10176x6576 1-bit CCITT plot (~282 px/in at 24x36").
Registration:
  1. Extract native 1-bit image via PyMuPDF.
  2. Downsample cleanly and isolate structural linework (long spans, removing
     isolated digits/text) so registration locks purely onto parcel/road lines.
  3. Global 2D cv2.matchTemplate against the CAD edge distance transform inside
     each map's known center hint (testing 1-2 candidate scales for 24-25).
  4. Fine KDTree refinement (scale +-6%, rot +-2 deg, tx, ty).
  5. Render high-res QA overlay PNGs with cyan CAD outlines + magenta fid labels
     so every single raster lot can be read and verified accurately!
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np
import pymupdf
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform

import config as C

# Exact printed scales (at 24"x36"); ~10176x6576 px -> check exact px/in dynamically!
RASTER_PANELS = [
    {"key": "2",  "file": "Hartland_Tax_Map_2.pdf",     "scale_ft_in": 520.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (460024, 4966195), "hrad": 1200},
    {"key": "4",  "file": "Hartland_Tax_Map_4.pdf",     "scale_ft_in": 500.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (453120, 4968507), "hrad": 1200},
    {"key": "6",  "file": "Hartland_Tax_Map_6.pdf",     "scale_ft_in": 500.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (459761, 4970447), "hrad": 1200},
    {"key": "8",  "file": "Hartland_Tax_Map_8.pdf",     "scale_ft_in": 500.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (454500, 4971350), "hrad": 500},
    {"key": "10", "file": "Hartland_Tax_Map_10.pdf",    "scale_ft_in": 500.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (460020, 4972550), "hrad": 1200},
    {"key": "18", "file": "Hartland_Tax_Map_18.pdf",    "scale_ft_in": 100.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (464462, 4969794), "hrad": 450},
    {"key": "19", "file": "Hartland_Tax_Map_19.pdf",    "scale_ft_in": 100.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (464102, 4970124), "hrad": 180},
    {"key": "20", "file": "Hartland_Tax_Map_20.pdf",    "scale_ft_in": 100.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (464623, 4970244), "hrad": 300},
    {"key": "23", "file": "Hartland_Tax_Map_23.pdf",    "scale_ft_in": 200.0, "crop": (0.02, 0.02, 0.80, 0.97), "hint": (463151, 4971153), "hrad": 300},
    {"key": "24", "file": "Hartland_Tax_Map_24-25.pdf", "scale_ft_in": 200.0, "crop": (0.04, 0.02, 0.34, 0.96), "hint": (462739, 4972060), "hrad": 300},
    {"key": "25", "file": "Hartland_Tax_Map_24-25.pdf", "scale_ft_in": 200.0, "crop": (0.35, 0.02, 0.80, 0.96), "hint": (461917, 4973376), "hrad": 300},
]


def _extract_1bit_image(pdf_path: str) -> np.ndarray:
    """Return uint8 binary image (1 = dark ink, 0 = white paper) at native res."""
    with pymupdf.open(pdf_path) as doc:
        p = doc[0]
        imgs = p.get_images(full=True)
        if not imgs:
            raise RuntimeError(f"No embedded image in {pdf_path}")
        xref = imgs[0][0]
        # Render directly at 600 dpi of 1221x789 pt? No: extract raw image bytes cleanly!
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n > 1:
            pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        return (arr < 128).astype(np.uint8)


def _extract_line_pts(ink_full: np.ndarray, crop: tuple[float, float, float, float], ds: int = 4) -> np.ndarray:
    """Downsample ink crop by `ds`, drop small text blobs, return (x, y) coords in FULL image px."""
    H, W = ink_full.shape
    x0, y0 = int(crop[0] * W), int(crop[1] * H)
    x1, y1 = int(crop[2] * W), int(crop[3] * H)
    sub = ink_full[y0:y1, x0:x1]
    sh, sw = sub.shape[0] // ds, sub.shape[1] // ds
    # Max-pool block downsample so 1-px thin CAD lines never vanish!
    blk = sub[:sh * ds, :sw * ds].reshape(sh, ds, sw, ds).max(axis=(1, 3)).astype(np.uint8)
    # Remove isolated digits / short labels / swamp tufts (keep long line components)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(blk, 8)
    keep = np.zeros(n, dtype=np.uint8)
    min_span = 22 if ds <= 4 else 14
    for i in range(1, n):
        if max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) >= min_span:
            keep[i] = 1
    lines = keep[lbl]
    # Thin slightly (or just sample pixels evenly)
    ys, xs = np.where(lines > 0)
    if len(xs) == 0:
        return np.empty((0, 2))
    # Subsample up to 4000 pts deterministically
    step = max(1, len(xs) // 4000)
    return np.column_stack([x0 + xs[::step] * ds + ds * 0.5, y0 + ys[::step] * ds + ds * 0.5]).astype(np.float64)


def _build_edge_dt(polys_utm: list, res_m: float, pad_m: float = 200.0):
    bs = [p.bounds for p in polys_utm]
    x0 = min(b[0] for b in bs) - pad_m
    y0 = min(b[1] for b in bs) - pad_m
    x1 = max(b[2] for b in bs) + pad_m
    y1 = max(b[3] for b in bs) + pad_m
    W = int((x1 - x0) / res_m) + 2
    H = int((y1 - y0) / res_m) + 2
    img = np.zeros((H, W), dtype=np.uint8)
    for g in polys_utm:
        ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in ps:
            arr = np.asarray(p.exterior.coords, dtype=np.float64)
            px = np.column_stack([(arr[:, 0] - x0) / res_m, (y1 - arr[:, 1]) / res_m]).round().astype(np.int32)
            cv2.polylines(img, [px], True, 1, 1)
            for hr in p.interiors:
                ha = np.asarray(hr.coords, dtype=np.float64)
                hx = np.column_stack([(ha[:, 0] - x0) / res_m, (y1 - ha[:, 1]) / res_m]).round().astype(np.int32)
                cv2.polylines(img, [hx], True, 1, 1)
    dt = cv2.distanceTransform(1 - img, cv2.DIST_L2, 5).astype(np.float32) * res_m
    return dt, x0, y1, res_m


def _sample_poly_edges(polys_utm: list, step_m: float = 8.0) -> np.ndarray:
    pts = []
    for g in polys_utm:
        ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in ps:
            for ring in [p.exterior] + list(p.interiors):
                L = ring.length
                n = max(4, int(math.ceil(L / step_m)))
                for k in range(n):
                    pts.append(ring.interpolate(L * k / n).coords[0])
    return np.asarray(pts, dtype=np.float64)


def _register_panel(
    pts_px: np.ndarray,
    sc0_m_px: float,
    main_rot_rad: float,
    dt: np.ndarray,
    x0: float,
    y1: float,
    res_m: float,
    fine_tree: cKDTree,
    hint: tuple[float, float],
    hrad: float,
) -> tuple[list[float], dict]:
    sc_c = pts_px.mean(axis=0)
    vx = pts_px[:, 0] - sc_c[0]
    vy = -(pts_px[:, 1] - sc_c[1])
    c, s = math.cos(main_rot_rad), math.sin(main_rot_rad)
    ux = sc0_m_px * (c * vx - s * vy)
    uy = sc0_m_px * (s * vx + c * vy)

    rx0, rx1 = ux.min(), ux.max()
    ry0, ry1 = uy.min(), uy.max()
    tw = max(3, int((rx1 - rx0) / res_m) + 3)
    th = max(3, int((ry1 - ry0) / res_m) + 3)
    tmpl = np.zeros((th, tw), dtype=np.float32)
    ix = ((ux - rx0) / res_m).round().astype(np.int32)
    iy = ((ry1 - uy) / res_m).round().astype(np.int32)
    tmpl[np.clip(iy, 0, th - 1), np.clip(ix, 0, tw - 1)] = 1.0

    score_map = np.exp(-0.5 * (dt / max(20.0, res_m * 1.6)) ** 2).astype(np.float32)
    corr = cv2.matchTemplate(score_map, tmpl, cv2.TM_CCORR)
    hx, hy = hint
    epx = int(round((hx + rx0 - x0) / res_m))
    epy = int(round((y1 - (hy + ry1)) / res_m))
    rad = int(hrad / res_m)
    mask = np.zeros_like(corr, dtype=np.uint8)
    cv2.circle(mask, (epx, epy), rad, 1, -1)
    _, max_val, _, (px, py) = cv2.minMaxLoc(np.where(mask > 0, corr, -1.0))
    tx0 = x0 + px * res_m - rx0
    ty0 = y1 - py * res_m - ry1

    idx_sub = np.arange(0, len(vx), max(1, len(vx) // 1000))
    vsx, vsy = vx[idx_sub], vy[idx_sub]

    def xf(sc, th_r, tx, ty):
        cc, ss = math.cos(th_r), math.sin(th_r)
        return np.column_stack([sc * (cc * vsx - ss * vsy) + tx, sc * (ss * vsx + cc * vsy) + ty])

    def loss(params):
        sc, th_r, tx, ty = params
        if not (sc0_m_px * 0.985 <= sc <= sc0_m_px * 1.015) or abs(th_r - main_rot_rad) > math.radians(0.6):
            return 1e12
        d, _ = fine_tree.query(xf(sc, th_r, tx, ty))
        return float(np.mean(np.minimum(d, 35.0) ** 2))

    res = minimize(loss, [sc0_m_px, main_rot_rad, tx0, ty0], method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 1400})
    sc, th_r, tx, ty = res.x
    dists, _ = fine_tree.query(xf(sc, th_r, tx, ty))

    cc, ss = math.cos(th_r), math.sin(th_r)
    a, b = sc * cc, sc * ss
    d, e = sc * ss, -sc * cc
    xoff = tx - a * sc_c[0] - b * sc_c[1]
    yoff = ty - d * sc_c[0] - e * sc_c[1]
    return [float(a), float(b), float(d), float(e), float(xoff), float(yoff)], {
        "scale_pct_diff": round(100.0 * (sc - sc0_m_px) / sc0_m_px, 2),
        "rot_deg": round(math.degrees(th_r), 3),
        "median_m": round(float(np.median(dists)), 2),
        "p90_m": round(float(np.quantile(dists, 0.90)), 2),
        "hit_10m": round(100.0 * float(np.mean(dists <= 10.0)), 1),
    }


def _invert_affine(m: list[float]) -> list[float]:
    a, b, d, e, xoff, yoff = m
    det = a * e - b * d
    ia, ib, id_, ie = e / det, -b / det, -d / det, a / det
    ix = -(ia * xoff + ib * yoff)
    iy = -(id_ * xoff + ie * yoff)
    return [ia, ib, id_, ie, ix, iy]


def _render_overlay(ink_full: np.ndarray, crop: tuple, polys_utm: list, fids: list, mat_utm_to_px: list[float], out_path: str, max_dim: int = 2400):
    H, W = ink_full.shape
    cx0, cy0, cx1, cy1 = int(crop[0] * W), int(crop[1] * H), int(crop[2] * W), int(crop[3] * H)
    sub = ink_full[cy0:cy1, cx0:cx1]
    sc = min(1.0, max_dim / max(sub.shape))
    dw, dh = int(sub.shape[1] * sc), int(sub.shape[0] * sc)
    gray = cv2.resize((1 - sub) * 255, (dw, dh), interpolation=cv2.INTER_AREA)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Project intersecting polygons onto cropped image coords
    for fid, g in zip(fids, polys_utm):
        gp = affine_transform(g, mat_utm_to_px)
        b = gp.bounds
        if b[2] < cx0 or b[0] > cx1 or b[3] < cy0 or b[1] > cy1:
            continue
        ps = [gp] if gp.geom_type == "Polygon" else list(gp.geoms)
        for p in ps:
            arr = np.asarray(p.exterior.coords, dtype=np.float64)
            px = np.column_stack([(arr[:, 0] - cx0) * sc, (arr[:, 1] - cy0) * sc]).round().astype(np.int32)
            cv2.polylines(vis, [px], True, (255, 160, 0), 1)
        rp = gp.representative_point()
        rx, ry = int((rp.x - cx0) * sc), int((rp.y - cy0) * sc)
        if 0 <= rx < dw and 0 <= ry < dh:
            cv2.putText(vis, str(fid), (rx - 10, ry + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 220), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, vis)


def main():
    with open(C.GEOREF_JSON) as f:
        georef = json.load(f)
    main_rot_rad = math.radians(9.40)  # consensus across Maps 2, 6, 8, 10, 18, 20!

    to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
    with open(C.CAD_POLYS_GEOJSON) as f:
        fc = json.load(f)
    fids = [ft["properties"]["fid"] for ft in fc["features"]]
    polys_utm = [shp_transform(to_utm, shape(ft["geometry"])) for ft in fc["features"]]

    dt_coarse, cx0, cy1, cres = _build_edge_dt(polys_utm, res_m=15.0)
    dt_med, mx0, my1, mres = _build_edge_dt(polys_utm, res_m=5.0)
    fine_tree = cKDTree(_sample_poly_edges(polys_utm, step_m=8.0))

    # Full-sheet native image size is ~10176 x 6576 (24x36" = 36" wide plotted at ~282.67 px/in;
    # wait: 10176/36 = 282.67, 6576/24 = 274.0 -> test 280.0 px/in!).
    out_reg = {}
    img_cache: dict[str, np.ndarray] = {}

    for pan in RASTER_PANELS:
        key = pan["key"]
        fn = pan["file"]
        if fn not in img_cache:
            img_cache[fn] = _extract_1bit_image(os.path.join(C.DATA_DIR, fn))
        ink = img_cache[fn]
        # 10176x6576 is a cropped 24x36" CAD sheet at 282.7? Check exact DPI (~280-300 px/in)!
        # Actually SECnvtToPDF 1221x789 pt @ 600 dpi -> 10176x6576; full 24x36" @ ~292 px/in!
        # Let's test candidate scales on Map 24/25 cleanly (both 100 and 200 ft/in!).
        pts_px = _extract_line_pts(ink, pan["crop"], ds=4)
        sc_cands = [pan["scale_ft_in"]] if key not in ("24", "25") else [155.0, 160.0, 165.0, 170.0, 175.0, 180.0, 190.0, 200.0]
        # Empirically measured on Maps 2, 4, 6, 8, 10, 18, 20: 269.4 px/in at 24x36"
        # (half-size 600 DPI scan with ~5% plot margin).
        px_per_in = 269.4 * (ink.shape[1] / 10176.0)
        best = None
        for sc_ft in sc_cands:
            sc0 = (sc_ft / px_per_in) * C.M_PER_FT
            if sc_ft >= 400:
                mat, stats = _register_panel(pts_px, sc0, main_rot_rad, dt_coarse, cx0, cy1, cres, fine_tree, pan["hint"], pan["hrad"])
            else:
                mat, stats = _register_panel(pts_px, sc0, main_rot_rad, dt_med, mx0, my1, mres, fine_tree, pan["hint"], pan["hrad"])
            if best is None or stats["hit_10m"] > best[1]["hit_10m"] or (stats["hit_10m"] == best[1]["hit_10m"] and stats["median_m"] < best[1]["median_m"]):
                best = (mat, stats, sc_ft)
        mat, stats, best_sc = best
        inv = _invert_affine(mat)
        qa_png = os.path.join(C.QA_DIR, f"raster_reg_{key}.png")
        _render_overlay(ink, pan["crop"], polys_utm, fids, inv, qa_png)
        print(
            f"Raster Map {key:>2s} (sc={best_sc:5.0f}'/in, {ink.shape[1]}x{ink.shape[0]}): "
            f"hit10={stats['hit_10m']:5.1f}% med={stats['median_m']:4.1f}m p90={stats['p90_m']:5.1f}m "
            f"sc_diff={stats['scale_pct_diff']:+5.2f}% rot={stats['rot_deg']:5.2f}"
        )
        out_reg[key] = {
            "file": fn,
            "crop": pan["crop"],
            "img_wh": [int(ink.shape[1]), int(ink.shape[0])],
            "px_to_utm": mat,
            "utm_to_px": inv,
            "scale_ft_in": best_sc,
            "fit": stats,
        }

    reg_path = os.path.join(C.WORK_DIR, "raster_reg.json")
    with open(reg_path, "w") as f:
        json.dump(out_reg, f, indent=2)
    print(f"\nWrote {reg_path}")


if __name__ == "__main__":
    main()
