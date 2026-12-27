"""Place Temple's 4 urban village sheets (U1, U2, U4, U6) into their exact R9 cutout
holes at true 1:1 title-block scale (U1/U2/U4: 1"=200', U6: 1"=100'; R9: 1"=600').

The R9 placeholder basin IDs were verified visually against Temple_2005-R-009.png:
  - U1: [126, 142, 146, 151, 169, 171, 178, 186, 198]
  - U2: [207]
  - U4: [346, 374]
  - U6: [380, 381, 384]

For each U-sheet, optimizes rigid (tx, ty, theta) in R9's local metre frame to
maximize IoU between the U-sheet's outer silhouette and the union of its R9 cutout
placeholder basins (sweeping theta broadly because U2 is rotated ~18 deg on its page).
Transforms are then composed with R9's UTM transform from fit_mosaic.json.

Output: data/temple/georef/fit_urban.json + qa/temple/urban_in_r9.png
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
from shapely.geometry import Polygon
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import config as C
import solve_mosaic as SM

R9_CUTOUT_IDS = {
    "U1": [126, 142, 146, 151, 169, 171, 178, 186, 198],
    "U2": [207],
    "U4": [346, 374],
    "U6": [380, 381, 384],
}


def _r9_cutout_local_m(r9_meta: dict, ids: list[int], buf_m: float = 8.0) -> Polygon:
    gs = []
    idset = set(ids)
    for p in r9_meta["parcels"]:
        if p["id"] in idset:
            pts = np.asarray(p["rings"][0], float)
            lx, ly = SM.local_m(r9_meta, pts[:, 0], pts[:, 1])
            g = Polygon(np.column_stack([lx, ly])).buffer(0)
            if not g.is_empty:
                gs.append(g)
    if not gs:
        raise RuntimeError(f"No R9 placeholder basins found for {ids}")
    u = unary_union([g.buffer(buf_m) for g in gs]).buffer(-buf_m)
    if u.geom_type == "MultiPolygon":
        u = unary_union([Polygon(pg.exterior) for pg in u.geoms])
    else:
        u = Polygon(u.exterior)
    return u.buffer(0)


def _u_silhouette_local_m(s: str, buf_m: float = 12.0) -> tuple[Polygon, dict, np.ndarray]:
    m = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
    gs = []
    for p in m["parcels"]:
        if SM.is_margin_basin(p, m):
            continue
        pts = np.asarray(p["rings"][0], float)
        lx, ly = SM.local_m(m, pts[:, 0], pts[:, 1])
        g = Polygon(np.column_stack([lx, ly])).buffer(0)
        if not g.is_empty:
            gs.append(g)
    u = unary_union([g.buffer(buf_m) for g in gs]).buffer(-buf_m)
    if u.geom_type == "MultiPolygon":
        u = max(u.geoms, key=lambda g: g.area)
    ext = Polygon(u.exterior).simplify(2.0, preserve_topology=True).buffer(0)
    ctr = np.array([ext.centroid.x, ext.centroid.y], float)
    return ext, m, ctr


def _rot(pts: np.ndarray, ctr: np.ndarray, theta_deg: float, t: np.ndarray) -> np.ndarray:
    th = np.radians(theta_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    return (pts - ctr) @ R.T + t


def _fit_one(u_sil: Polygon, u_ctr: np.ndarray, target: Polygon, res: float = 4.0) -> tuple[np.ndarray, float, float]:
    pad = 200.0
    minx, miny, maxx, maxy = target.bounds
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = int((maxx - minx) / res) + 1
    H = int((maxy - miny) / res) + 1

    def to_px(pts):
        return np.round(np.column_stack([(pts[:, 0] - minx) / res, (maxy - pts[:, 1]) / res])).astype(np.int32)

    tgt_mask = np.zeros((H, W), np.uint8)
    for pg in (target.geoms if target.geom_type == "MultiPolygon" else [target]):
        cv2.fillPoly(tgt_mask, [to_px(np.asarray(pg.exterior.coords))], 1)
    tgt_b = tgt_mask.astype(bool)

    u_pts = np.asarray(u_sil.exterior.coords)
    t_ctr = np.array([target.centroid.x, target.centroid.y], float)

    def score(t, th):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [to_px(_rot(u_pts, u_ctr, th, t))], 1)
        mb = m.astype(bool)
        inter = int((mb & tgt_b).sum())
        union = int((mb | tgt_b).sum())
        return inter / union if union else 0.0

    # Coarse sweep over angle (handles U2's ~18 deg rotation cleanly)
    best = (score(t_ctr, 0.0), t_ctr.copy(), 0.0)
    for th in np.arange(-36.0, 36.1, 2.0):
        sc = score(t_ctr, th)
        if sc > best[0]:
            best = (sc, t_ctr.copy(), float(th))

    # Coarse-to-fine coordinate ascent on (tx, ty, theta)
    t_cur, th_cur, sc_cur = best[1], best[2], best[0]
    for dxy, dth in [(32.0, 2.0), (16.0, 1.0), (8.0, 0.5), (4.0, 0.25), (2.0, 0.1)]:
        improved = True
        while improved:
            improved = False
            for dx, dy, dt in (
                [(d, 0, 0) for d in (-dxy, dxy)]
                + [(0, d, 0) for d in (-dxy, dxy)]
                + [(0, 0, dt) for dt in (-dth, dth)]
            ):
                nt = t_cur + np.array([dx, dy])
                nth = th_cur + dt
                sc = score(nt, nth)
                if sc > sc_cur + 1e-6:
                    sc_cur, t_cur, th_cur = sc, nt, nth
                    improved = True
    return t_cur, th_cur, sc_cur


def _plot_poly(ax, poly, **kw):
    for pg in (poly.geoms if poly.geom_type == "MultiPolygon" else [poly]):
        rings = [np.asarray(pg.exterior.coords)] + [np.asarray(h.coords) for h in pg.interiors]
        verts = np.vstack(rings)
        codes = []
        for r in rings:
            codes.append(Path.MOVETO)
            codes.extend([Path.LINETO] * (len(r) - 2))
            codes.append(Path.CLOSEPOLY)
        ax.add_patch(PathPatch(Path(verts, codes), **kw))


def urban_to_utm_fn(fit_mosaic: dict, fit_urban: dict, s: str):
    """Map raw U-sheet pixel (px, py) -> UTM 19N via R9's local_m -> fit_mosaic R9."""
    m = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
    up = fit_urban["sheets"][s]
    u_ctr = np.array(up["ctr_local_m"], float)
    u_t = np.array(up["t_r9_local_m"], float)
    u_th = np.radians(up["theta_rel_r9_deg"])
    Ru = np.array([[np.cos(u_th), -np.sin(u_th)], [np.sin(u_th), np.cos(u_th)]])

    rp = fit_mosaic["sheets"]["R9"]
    r_ctr = np.array(rp["ctr_local_m"], float)
    r_t = np.array(rp["t_utm"], float)
    r_th = np.radians(rp["theta_deg"])
    r_sc = float(rp["scale"])
    Rr = np.array([[np.cos(r_th), -np.sin(r_th)], [np.sin(r_th), np.cos(r_th)]])

    def to_utm(px, py):
        lx, ly = SM.local_m(m, px, py)
        P_r9 = (np.column_stack([lx, ly]) - u_ctr) @ Ru.T + u_t
        return ((P_r9 - r_ctr) * r_sc) @ Rr.T + r_t

    return to_utm, m


def main():
    r9_meta = json.load(open(os.path.join(C.WORK_DIR, "R9.polys.json")))
    out = {"r9_cutout_ids": R9_CUTOUT_IDS, "sheets": {}}
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for ax, s in zip(axes.ravel(), C.URBAN_SHEETS):
        target = _r9_cutout_local_m(r9_meta, R9_CUTOUT_IDS[s])
        u_sil, u_meta, u_ctr = _u_silhouette_local_m(s)
        t_fit, th_fit, iou = _fit_one(u_sil, u_ctr, target)
        print(f"{s}: IoU={iou:.4f}  theta_rel_r9={th_fit:+.2f} deg  "
              f"u_ac={u_sil.area/4046.856:.1f} vs r9_hole_ac={target.area/4046.856:.1f}  "
              f"t_r9=({t_fit[0]:.1f}, {t_fit[1]:.1f})")
        out["sheets"][s] = {
            "ctr_local_m": [round(float(x), 3) for x in u_ctr],
            "t_r9_local_m": [round(float(x), 3) for x in t_fit],
            "theta_rel_r9_deg": round(float(th_fit), 3),
            "iou": round(float(iou), 4),
            "r9_cutout_ids": R9_CUTOUT_IDS[s],
        }
        # Visual check in R9 local metres
        _plot_poly(ax, target, facecolor="#ffe082", edgecolor="red", lw=1.6, alpha=0.6, label="R9 cutout")
        # Draw placed U parcels
        for p in u_meta["parcels"]:
            if SM.is_margin_basin(p, u_meta):
                continue
            pts = np.asarray(p["rings"][0], float)
            lx, ly = SM.local_m(u_meta, pts[:, 0], pts[:, 1])
            rp = _rot(np.column_stack([lx, ly]), u_ctr, th_fit, t_fit)
            ax.fill(rp[:, 0], rp[:, 1], fc="#4caf50", ec="#1b5e20", lw=0.7, alpha=0.65)
        ax.set_aspect("equal")
        ax.set_title(f"{s} placed into R9 cutout — IoU={iou:.3f}, Δθ={th_fit:+.2f}°")
        # Show surrounding R9 parcels for context
        bx0, by0, bx1, by1 = target.bounds
        ax.set_xlim(bx0 - 120, bx1 + 120)
        ax.set_ylim(by0 - 120, by1 + 120)
        for p in r9_meta["parcels"]:
            if SM.is_margin_basin(p, r9_meta) or p["id"] in R9_CUTOUT_IDS[s]:
                continue
            pts = np.asarray(p["rings"][0], float)
            lx, ly = SM.local_m(r9_meta, pts[:, 0], pts[:, 1])
            if lx.max() >= bx0 - 150 and lx.min() <= bx1 + 150 and ly.max() >= by0 - 150 and ly.min() <= by1 + 150:
                ax.plot(lx, ly, color="#555555", lw=0.5, alpha=0.6)
    plt.tight_layout()
    qa_path = os.path.join(C.QA_DIR, "urban_in_r9.png")
    plt.savefig(qa_path, dpi=130)
    plt.close(fig)
    json_path = os.path.join(C.GEOREF_DIR, "fit_urban.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {json_path} + {qa_path}")


if __name__ == "__main__":
    main()
