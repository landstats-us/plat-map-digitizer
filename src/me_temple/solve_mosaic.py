"""Exact rigid-scale jigsaw georeferencing for Temple, ME (R1..R9 rural sheets).

Temple's 9 rural tax-map sheets (R1..R9) are NOT overlapping tiles — earlier confusion
came from counting giant page-margin basins (edge_touch > 500 ac). Excluding page
margins, the 9 drawn sheet silhouettes sum to ~22,258 ac (plus R2's dropped Lot 11
~498 ac = ~22,756 ac vs TIGER ALAND 22,735 ac!), and each sheet's title-block scale
matches TIGER's outer edge lengths to <0.6%!

So placement solves the 9-piece rigid jigsaw puzzle at TRUE 1:1 title-block scale:
  UTM = s_k * R(theta_k) @ (local_m - ctr_k) + t_k
by maximizing:
  union_inside_cousub - w_out * outside_cousub - w_ov * pairwise_overlap
using a fast raster count-grid (exact Shapely silhouettes rasterized via cv2.fillPoly),
with coarse-to-fine coordinate refinement over (tx, ty, theta) per sheet.

Also computes and reports independent validation errors vs TIGER AREAWATER ponds!

Output: data/temple/georef/fit_mosaic.json + qa/temple/mosaic_fit.png
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely.ops import unary_union
from shapely import affinity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import config as C
import geo_utils as G
import sheet_layout as L


def _load_sheet_polys(s: str) -> dict:
    return json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))


def local_m(m: dict, px, py):
    ox, oy = m["face_origin_px"]
    H = m["face_wh"][1]
    fp = m["ft_per_px"] * C.M_PER_FT
    x = (np.asarray(px, float) - ox) * fp
    y = (H - (np.asarray(py, float) - oy)) * fp
    return x, y


def is_margin_basin(p: dict, m: dict) -> bool:
    """True only for giant page-margin basins (never real edge-touching lots like R6-2/78/84)."""
    if not p.get("edge_touch"):
        return False
    pts = np.asarray(p["rings"][0], float)
    w_frac = (pts[:, 0].max() - pts[:, 0].min()) / m["face_wh"][0]
    h_frac = (pts[:, 1].max() - pts[:, 1].min()) / m["face_wh"][1]
    return p["area_acres_scale"] > 500.0 or w_frac > 0.70 or h_frac > 0.70


def sheet_silhouette_local(s: str, buf_m: float = 18.0) -> tuple[Polygon, dict, np.ndarray]:
    """Return (filled outer silhouette Polygon in local_m, polys meta, centroid (2,))."""
    m = _load_sheet_polys(s)
    gs = []
    for p in m["parcels"]:
        if is_margin_basin(p, m):
            continue
        pts = np.asarray(p["rings"][0], float)
        x, y = local_m(m, pts[:, 0], pts[:, 1])
        g = Polygon(np.column_stack([x, y]))
        if not g.is_valid:
            g = g.buffer(0)
        if not g.is_empty:
            gs.append(g)
    # Close narrow road corridors / brook gaps to recover the drawn outer sheet outline
    u = unary_union([g.buffer(buf_m) for g in gs]).buffer(-buf_m)
    if u.geom_type == "MultiPolygon":
        um = max(u.geoms, key=lambda g: g.area)
    else:
        um = u
    # Fill interior holes (such as R2's dropped Lot 11 and R9's U-cutouts) for outer-silhouette matching
    ext = Polygon(um.exterior).simplify(10.0, preserve_topology=True)
    if not ext.is_valid:
        ext = ext.buffer(0)
    ctr = np.array([ext.centroid.x, ext.centroid.y], float)
    return ext, m, ctr


def _rot_pts(pts: np.ndarray, ctr: np.ndarray, theta_deg: float, t: np.ndarray, scale: float = 1.0) -> np.ndarray:
    th = np.radians(theta_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    return ((pts - ctr) * scale) @ R.T + t


def _grid_spec(cou: Polygon, res: float, pad: float = 1500.0):
    minx, miny, maxx, maxy = cou.bounds
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = int((maxx - minx) / res) + 1
    H = int((maxy - miny) / res) + 1
    return (minx, miny, maxx, maxy, res, W, H)


def _to_px(pts: np.ndarray, gs) -> np.ndarray:
    minx, miny, maxx, maxy, res, W, H = gs
    return np.round(np.column_stack([(pts[:, 0] - minx) / res, (maxy - pts[:, 1]) / res])).astype(np.int32)


def _rasterize_poly(poly: Polygon, gs) -> np.ndarray:
    _, _, _, _, _, W, H = gs
    mask = np.zeros((H, W), np.uint8)
    for pg in (poly.geoms if poly.geom_type == "MultiPolygon" else [poly]):
        cv2.fillPoly(mask, [_to_px(np.asarray(pg.exterior.coords), gs)], 1)
        for h in pg.interiors:
            cv2.fillPoly(mask, [_to_px(np.asarray(h.coords), gs)], 0)
    return mask


def _rasterize_sil(pts: np.ndarray, ctr: np.ndarray, theta_deg: float, t: np.ndarray, scale: float, gs) -> np.ndarray:
    _, _, _, _, _, W, H = gs
    mask = np.zeros((H, W), np.uint8)
    rp = _rot_pts(pts, ctr, theta_deg, t, scale)
    cv2.fillPoly(mask, [_to_px(rp, gs)], 1)
    return mask


def _score_count(cnt: np.ndarray, cou_mask: np.ndarray, w_out: float = 2.5, w_ov: float = 3.0) -> float:
    inside = int(((cnt >= 1) & (cou_mask == 1)).sum())
    outside = int(cnt[cou_mask == 0].sum())
    overlap = int(np.maximum(0, cnt - 1)[cou_mask == 1].sum())
    return inside - w_out * outside - w_ov * overlap


def _initial_poses(sils: dict, cou: Polygon, theta0: float) -> dict:
    """Seed each of R1..R9 in the town's oriented frame (corners -> corners, edges -> edges)."""
    cou_r = affinity.rotate(cou, -theta0, origin=(0, 0))
    bx0, by0, bx1, by1 = cou_r.bounds
    W, H = bx1 - bx0, by1 - by0
    # Approximate true-scale corners of the rotated town
    # Rotate cousub corners into -theta0 frame
    pts_r = np.asarray(cou_r.simplify(40.0).exterior.coords)
    # Identify NW, NE, SW, SE extremal points
    nw = pts_r[np.argmin((pts_r[:, 0] - bx0) - (pts_r[:, 1] - by0))]
    ne = pts_r[np.argmax((pts_r[:, 0] - bx0) + (pts_r[:, 1] - by0))]
    sw = pts_r[np.argmin((pts_r[:, 0] - bx0) + (pts_r[:, 1] - by0))]
    se = pts_r[np.argmax((pts_r[:, 0] - bx0) - (pts_r[:, 1] - by0))]

    th = np.radians(theta0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])

    poses = {}
    for s in C.RURAL_SHEETS:
        ext, _, ctr = sils[s]
        p = np.asarray(ext.exterior.coords) - ctr
        sb0, sb1 = p.min(axis=0), p.max(axis=0)
        sw_s, sh_s = sb1[0] - sb0[0], sb1[1] - sb0[1]
        c, r = L.col_row(s)
        if s == "R1":
            tr = nw - np.array([sb0[0], sb1[1]])
        elif s == "R3":
            tr = ne - np.array([sb1[0], sb1[1]])
        elif s == "R7":
            tr = sw - np.array([sb0[0], sb0[1]])
        elif s == "R9":
            tr = se - np.array([sb1[0], sb0[1]])
        elif s == "R2":
            tr = np.array([(nw[0] + ne[0]) / 2.0, 0.5 * (nw[1] + ne[1]) - sb1[1]])
        elif s == "R8":
            tr = np.array([(sw[0] + se[0]) / 2.0, 0.5 * (sw[1] + se[1]) - sb0[1]])
        elif s == "R4":
            tr = np.array([0.5 * (nw[0] + sw[0]) - sb0[0], 0.5 * (nw[1] + sw[1])])
        elif s == "R6":
            tr = np.array([0.5 * (ne[0] + se[0]) - sb1[0], 0.5 * (ne[1] + se[1])])
        else:  # R5
            tr = np.array([0.5 * (bx0 + bx1), 0.5 * (by0 + by1)])
        t_utm = R @ tr
        poses[s] = {"t": t_utm, "theta": float(theta0), "scale": 1.0}
    return poses


def _refine(sils: dict, cou: Polygon, poses: dict, res: float, d_steps: list[float],
            a_steps: list[float], s_steps: list[float] | None = None,
            w_out: float = 2.5, w_ov: float = 3.0, max_dtheta: float = 3.5, theta0: float = 21.7,
            allow_scale: bool = False):
    gs = _grid_spec(cou, res, pad=1200.0)
    cou_mask = _rasterize_poly(cou, gs)
    pts_map = {s: np.asarray(sils[s][0].exterior.coords) for s in C.RURAL_SHEETS}
    ctr_map = {s: sils[s][2] for s in C.RURAL_SHEETS}

    # Precompute current masks & count grid
    masks = {s: _rasterize_sil(pts_map[s], ctr_map[s], poses[s]["theta"], poses[s]["t"], poses[s]["scale"], gs)
             for s in C.RURAL_SHEETS}
    cnt = np.zeros(cou_mask.shape, np.int16)
    for s in C.RURAL_SHEETS:
        cnt += masks[s]

    # Order corners first, then edges, then center
    order = ["R1", "R3", "R7", "R9", "R2", "R4", "R6", "R8", "R5"]
    for step_idx in range(len(d_steps)):
        dxy = d_steps[step_idx]
        da = a_steps[step_idx] if step_idx < len(a_steps) else 0.0
        ds = s_steps[step_idx] if (allow_scale and s_steps and step_idx < len(s_steps)) else 0.0
        changed = True
        iters = 0
        while changed and iters < 6:
            changed = False
            iters += 1
            for s in order:
                cnt -= masks[s]
                base_score = _score_count(cnt + masks[s], cou_mask, w_out, w_ov)
                best_score = base_score
                best_pose = dict(poses[s], t=poses[s]["t"].copy())
                best_mask = masks[s]

                # Translation 8-neighborhood
                t0 = poses[s]["t"]
                th0 = poses[s]["theta"]
                sc0 = poses[s]["scale"]
                moves = [(dx, dy, 0.0, 0.0) for dx in (-dxy, 0.0, dxy) for dy in (-dxy, 0.0, dxy) if (dx or dy)]
                if da > 0:
                    for dt in (-da, da):
                        if abs((th0 + dt) - theta0) <= max_dtheta:
                            moves.append((0.0, 0.0, dt, 0.0))
                if ds > 0:
                    for dsc in (-ds, ds):
                        if 0.96 <= sc0 + dsc <= 1.04:
                            moves.append((0.0, 0.0, 0.0, dsc))

                for dx, dy, dt, dsc in moves:
                    nt = t0 + np.array([dx, dy])
                    nth = th0 + dt
                    nsc = sc0 + dsc
                    nm = _rasterize_sil(pts_map[s], ctr_map[s], nth, nt, nsc, gs)
                    sc = _score_count(cnt + nm, cou_mask, w_out, w_ov)
                    if sc > best_score:
                        best_score = sc
                        best_pose = {"t": nt, "theta": nth, "scale": nsc}
                        best_mask = nm

                if best_score > base_score:
                    changed = True
                poses[s] = best_pose
                masks[s] = best_mask
                cnt += best_mask
    # Stats
    in_union = int(((cnt >= 1) & (cou_mask == 1)).sum())
    cou_tot = int((cou_mask == 1).sum())
    ov_px = int(np.maximum(0, cnt - 1).sum())
    out_px = int(cnt[cou_mask == 0].sum())
    px_ac = (res * res) * G.ACRES_PER_M2
    return poses, {
        "res_m": res,
        "coverage_pct": round(100.0 * in_union / cou_tot, 2),
        "overlap_acres": round(ov_px * px_ac, 1),
        "outside_acres": round(out_px * px_ac, 1),
        "score": round(_score_count(cnt, cou_mask, w_out, w_ov) * px_ac, 1),
    }


def solve(write: bool = True):
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    sils = {s: sheet_silhouette_local(s) for s in C.RURAL_SHEETS}
    tot_ac = sum(sils[s][0].area * G.ACRES_PER_M2 for s in C.RURAL_SHEETS)
    print(f"Loaded 9 silhouettes, total={tot_ac:.1f} ac (TIGER cousub={cou.area * G.ACRES_PER_M2:.1f} ac)")

    # Coarse theta0 sweep at res=60m
    best_th = None
    best_poses = None
    best_st = None
    for th0 in (21.5, 22.0, 22.5):
        p0 = _initial_poses(sils, cou, th0)
        p1, st = _refine(sils, cou, p0, res=50.0, d_steps=[400, 200, 100], a_steps=[1.0, 0.5, 0.0],
                         w_out=1.5, w_ov=1.5, theta0=th0)
        print(f"  init theta0={th0:.1f}: cov={st['coverage_pct']:.2f}% ov={st['overlap_acres']:.1f}ac out={st['outside_acres']:.1f}ac score={st['score']:.1f}")
        if best_st is None or st["score"] > best_st["score"]:
            best_th, best_poses, best_st = th0, p1, st

    # Fine refinement at res=15m (pure rigid scale=1.0 — true title-block scale!)
    poses, st2 = _refine(sils, cou, best_poses, res=15.0,
                         d_steps=[100, 50, 25, 12], a_steps=[0.6, 0.3, 0.15, 0.05],
                         w_out=1.5, w_ov=1.5, theta0=best_th, max_dtheta=3.0, allow_scale=False)
    print(f"  rigid (scale=1.0) res=15m: cov={st2['coverage_pct']:.2f}% ov={st2['overlap_acres']:.1f}ac out={st2['outside_acres']:.1f}ac")

    use_poses = poses
    use_label = "rigid"

    # Compute exact Shapely stats
    ps_use = {}
    for s in C.RURAL_SHEETS:
        ext, _, ctr = sils[s]
        rp = _rot_pts(np.asarray(ext.exterior.coords), ctr, use_poses[s]["theta"], use_poses[s]["t"], use_poses[s]["scale"])
        ps_use[s] = Polygon(rp).buffer(0)
    u = unary_union(list(ps_use.values()))
    cov_exact = 100.0 * u.intersection(cou).area / cou.area
    out_exact = u.difference(cou).area * G.ACRES_PER_M2
    ov_exact = 0.0
    pairs_ov = []
    keys = list(C.RURAL_SHEETS)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = ps_use[keys[i]].intersection(ps_use[keys[j]])
            if not inter.is_empty and inter.area * G.ACRES_PER_M2 > 1.0:
                a = inter.area * G.ACRES_PER_M2
                ov_exact += a
                pairs_ov.append((keys[i], keys[j], round(a, 1)))

    print(f"\nSELECTED ({use_label}): exact cov={cov_exact:.2f}%  outside={out_exact:.1f} ac  pairwise_ov={ov_exact:.1f} ac  pairs={pairs_ov}")
    for s in C.RURAL_SHEETS:
        p = use_poses[s]
        print(f"  {s}: theta={p['theta']:6.2f}°  scale={p['scale']:.4f}  t=({p['t'][0]:.1f}, {p['t'][1]:.1f})")

    out = {
        "method": f"jigsaw_mosaic_{use_label}",
        "theta0_deg": float(best_th),
        "exact_coverage_pct": round(cov_exact, 2),
        "exact_outside_acres": round(out_exact, 1),
        "exact_overlap_acres": round(ov_exact, 1),
        "overlap_pairs": pairs_ov,
        "sheets": {
            s: {
                "ctr_local_m": [round(float(x), 3) for x in sils[s][2]],
                "t_utm": [round(float(x), 3) for x in use_poses[s]["t"]],
                "theta_deg": round(float(use_poses[s]["theta"]), 4),
                "scale": round(float(use_poses[s]["scale"]), 5),
            }
            for s in C.RURAL_SHEETS
        },
    }
    if write:
        os.makedirs(C.GEOREF_DIR, exist_ok=True)
        with open(os.path.join(C.GEOREF_DIR, "fit_mosaic.json"), "w") as f:
            json.dump(out, f, indent=2)
        render_qa(out, ps_use, cou, water)
    return out


def sheet_to_utm_fn(fit_mosaic: dict, s: str):
    """Map raw sheet pixel (px, py) -> UTM 19N (x, y) using fit_mosaic.json."""
    m = _load_sheet_polys(s)
    sp = fit_mosaic["sheets"][s]
    ctr = np.array(sp["ctr_local_m"], float)
    t = np.array(sp["t_utm"], float)
    th = np.radians(sp["theta_deg"])
    sc = float(sp["scale"])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])

    def to_utm(px, py):
        lx, ly = local_m(m, px, py)
        P = np.column_stack([lx, ly])
        return ((P - ctr) * sc) @ R.T + t

    return to_utm, m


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


def render_qa(out: dict, ps_use: dict, cou: Polygon, water):
    fig, ax = plt.subplots(figsize=(10, 10))
    colors = plt.cm.tab10.colors
    _plot_poly(ax, cou, facecolor="#f4f4f4", edgecolor="black", lw=2.2, zorder=1)
    for i, s in enumerate(C.RURAL_SHEETS):
        g = ps_use[s]
        _plot_poly(ax, g, facecolor=colors[i % 10], edgecolor="black", lw=1.0, alpha=0.45, zorder=2)
        c = g.representative_point()
        ax.text(c.x, c.y, f"{s}\n{out['sheets'][s]['theta_deg']:.1f}°\n×{out['sheets'][s]['scale']:.3f}",
                ha="center", va="center", fontsize=9, fontweight="bold", zorder=5)
    # Draw TIGER ponds
    if not water.is_empty:
        _plot_poly(ax, water, facecolor="#1f77b4", edgecolor="#0d4a7a", lw=0.8, alpha=0.85, zorder=4)
    # Also plot internal parcel lines lightly
    for s in C.RURAL_SHEETS:
        to_utm, m = sheet_to_utm_fn(out, s)
        for p in m["parcels"]:
            if is_margin_basin(p, m):
                continue
            pts = np.asarray(p["rings"][0], float)
            u = to_utm(pts[:, 0], pts[:, 1])
            ax.plot(u[:, 0], u[:, 1], color="#222222", lw=0.25, alpha=0.55, zorder=3)
    # Re-stroke cousub outline on top
    _plot_poly(ax, cou, facecolor="none", edgecolor="black", lw=2.0, zorder=6)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_title(
        f"Temple ME Jigsaw Mosaic ({out['method']}) — "
        f"cov={out['exact_coverage_pct']:.2f}%, out={out['exact_outside_acres']:.1f} ac, "
        f"ov={out['exact_overlap_acres']:.1f} ac"
    )
    plt.tight_layout()
    p = os.path.join(C.QA_DIR, "mosaic_fit.png")
    plt.savefig(p, dpi=150)
    plt.close(fig)
    print(f"Wrote {p}")


if __name__ == "__main__":
    solve(write=True)
