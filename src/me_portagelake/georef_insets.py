"""Stage 2b: Georeference all 17 inset sheets (1A, 4A, 10-24) to EPSG:26919.

Uses exact scale-bar m_per_px, georeferenced base sheets (1, 2, 4, 5), and TIGER 2024
roads + Bangor & Aroostook RR + Portage Lake shoreline via coarse-to-fine chamfer matching.
Note: tax_map_22_garagelots is a zoomed schematic legend of the garage-lot strip already drawn
on tax_map_22 (used only to cross-verify lot labels on Map 22).
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import geo_utils as G


def extract_inset_lines(img_gray: np.ndarray, sheet: str) -> np.ndarray:
    bw = (img_gray < 170).astype(np.uint8)
    # Remove right title block, bottom/top sheet border, and dark left scan stripe!
    bw[:, 4240:] = 0
    bw[:55, :] = 0
    bw[3225:, :] = 0
    # Dark scan stripe on left of maps 17..23
    if sheet in ("17", "18", "19", "20", "21", "22", "23"):
        bw[:, :350] = 0
    else:
        bw[:, :45] = 0
    # Scale bar / lot count bottom-right corner
    bw[2950:, 3450:] = 0
    # Map 15 has scale bar around (3326, 2700)
    if sheet == "15":
        bw[2650:, 3250:] = 0
    # Filter small text components (keep walls, roads, shorelines)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = np.zeros_like(bw)
    for i in range(1, n):
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 140:
            out[lab == i] = 255
    return out


def sim_matrix(cx, cy, E0, N0, mpp, theta_rad):
    a = mpp * math.cos(theta_rad)
    b = mpp * math.sin(theta_rad)
    return [[a, b, E0 - a * cx - b * cy], [b, -a, N0 - b * cx + a * cy]]


def apply_M(M, pts):
    a, b, c = M[0]
    d, e, f = M[1]
    return np.column_stack([a * pts[:, 0] + b * pts[:, 1] + c, d * pts[:, 0] + e * pts[:, 1] + f])


def draw_geom(cv_im, g, xmin, ymax, res_m, thickness=1):
    if g.is_empty:
        return
    if isinstance(g, LineString):
        pts = np.array([[int((x - xmin) / res_m), int((ymax - y) / res_m)] for x, y in g.coords], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(cv_im, [pts], False, 255, thickness)
    elif isinstance(g, Polygon):
        pts = np.array([[int((x - xmin) / res_m), int((ymax - y) / res_m)] for x, y in g.exterior.coords], dtype=np.int32)
        cv2.polylines(cv_im, [pts], True, 255, thickness)
        for r in g.interiors:
            pts = np.array([[int((x - xmin) / res_m), int((ymax - y) / res_m)] for x, y in r.coords], dtype=np.int32)
            cv2.polylines(cv_im, [pts], True, 255, thickness)
    elif hasattr(g, "geoms"):
        for part in g.geoms:
            draw_geom(cv_im, part, xmin, ymax, res_m, thickness)


def build_base_and_tiger_dist(xmin, ymin, xmax, ymax, res_m=3.0):
    """Build combined distance transform (in meters) from georeferenced base maps (1,2,4,5) + TIGER."""
    W = int(math.ceil((xmax - xmin) / res_m))
    H = int(math.ceil((ymax - ymin) / res_m))
    canvas_base = np.zeros((H, W), dtype=np.uint8)
    canvas_tiger = np.zeros((H, W), dtype=np.uint8)

    # Georeferenced base sheets 1, 2, 4, 5
    gb = json.load(open(os.path.join(C.WORK_DIR, "georef_base.json")))
    for s in ("1", "2", "4", "5"):
        im = cv2.imread(C.rendered_image_path(s), cv2.IMREAD_GRAYSCALE)
        bw = (im < 170).astype(np.uint8)
        bw[:, 4250:] = 0; bw[3180:, :] = 0; bw[:40, :] = 0; bw[:, :40] = 0; bw[2950:, 3400:] = 0
        n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        ln = np.zeros_like(bw)
        for i in range(1, n):
            if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 80:
                ln[lab == i] = 255
        M = gb[s]["matrix"]
        a, b, c = M[0]
        d, e, f = M[1]
        A_warp = np.array([[a / res_m, b / res_m, (c - xmin) / res_m],
                           [-d / res_m, -e / res_m, (ymax - f) / res_m]], dtype=np.float64)
        warped = cv2.warpAffine(ln, A_warp, (W, H), flags=cv2.INTER_NEAREST)
        canvas_base = np.maximum(canvas_base, warped)

    # TIGER water shoreline + ALL roads + RR
    waters = [g for _, g in G.load_tiger_water_utm()]
    if waters:
        draw_geom(canvas_tiger, unary_union(waters), xmin, ymax, res_m, 1)
    for props, g in G.load_tiger_edges_utm():
        if props.get("roadflg") == "Y" or props.get("railflg") == "Y":
            draw_geom(canvas_tiger, g, xmin, ymax, res_m, 1)

    dist_base = cv2.distanceTransform(np.where(canvas_base > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5) * res_m
    dist_tiger = cv2.distanceTransform(np.where(canvas_tiger > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5) * res_m
    # Also combined image (for plotting!)
    return dist_base, dist_tiger, canvas_base, canvas_tiger, xmin, ymax, res_m


def sample_pts(ln_img, max_pts=2500, seed=42):
    ys, xs = np.where(ln_img > 0)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    if len(pts) > max_pts:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), max_pts, replace=False)]
    return pts


def main():
    C.ensure_dirs()
    xmin, ymin, xmax, ymax = 535000.0, 5178000.0, 541000.0, 5182500.0
    print("Building 3m/px base+TIGER distance fields...")
    dist_base, dist_tiger, canvas_base, canvas_tiger, xmin, ymax, res_m = build_base_and_tiger_dist(
        xmin, ymin, xmax, ymax, res_m=3.0
    )
    H, W = dist_base.shape
    # Combined smooth field (weight base-sheet parcel lines + TIGER roads/water!)
    dist_comb = 0.65 * np.minimum(dist_base, 60.0) + 0.35 * np.minimum(dist_tiger, 60.0)

    # Known approximate (E_center, N_center, radius_m, mpp_candidates, theta_deg_center, theta_half)
    # derived directly from georef_base_check.png + base_3x3_grid.png + insets_gallery.png!
    # Convention: theta_deg > 0 rotates image +x vector CCW in UTM (so sheet tilts CCW from north).
    # Reading north arrows on insets_gallery.png:
    #   If arrow points UP-LEFT by alpha deg -> magnetic north is rotated CCW -> rotate sheet CW -> theta = -alpha!
    #   If arrow points UP-RIGHT by alpha deg -> rotate sheet CCW -> theta = +alpha!
    # Tight corridor centers & exact north-arrow angles derived from px_15..20.png & zone_*.png!
    specs = {
        "1A":  (536320, 5179760, 220, [0.293], -48, 12),
        "4A":  (537120, 5180900, 220, [0.098], -16, 20),
        "10":  (535640, 5181050, 220, [0.195], -42, 18),
        "11":  (536330, 5180460, 220, [0.195], -44, 18),
        "12":  (536850, 5179920, 200, [0.195], -38, 18),
        "13":  (537350, 5179480, 200, [0.195], -38, 18),
        "14":  (538020, 5178920, 240, [0.195], -48, 18),
        "15":  (538760, 5178350, 260, [0.20, 0.24, 0.29], -12, 18),
        "16":  (539600, 5178500, 260, [0.195, 0.23], 0, 15),
        "17":  (540160, 5178300, 260, [0.195], -90, 15),
        "18":  (539780, 5179080, 260, [0.195, 0.22], -62, 15),
        "19":  (540320, 5179020, 260, [0.195, 0.23, 0.27], 45, 15),
        "20":  (539320, 5179580, 260, [0.195, 0.22], -5, 10),
        "21":  (538800, 5179920, 220, [0.195], -40, 20),
        "22":  (538440, 5180550, 220, [0.195], -78, 18),
        "23":  (538100, 5181350, 220, [0.195], -88, 12),
        "24":  (538090, 5182020, 240, [0.195], -60, 25),
    }

    results = {}
    inset_lines = {}
    for s in C.INSET_SHEETS:
        if s == "22G":
            continue
        im = cv2.imread(C.rendered_image_path(s), cv2.IMREAD_GRAYSCALE)
        ln = extract_inset_lines(im, s)
        inset_lines[s] = ln
        ys, xs = np.where(ln > 0)
        cx, cy = float(xs.mean()), float(ys.mean())
        pts_c = sample_pts(ln, max_pts=700, seed=1)
        pts_f = sample_pts(ln, max_pts=2500, seed=2)

        ec, nc, rad, mpps, th_c, th_h = specs[s]
        th_sweep = np.arange(th_c - th_h, th_c + th_h + 1, 3)
        # Coarse search on 25m grid using 450 pts
        pts_s = pts_c[:450]
        # Precompute centered coords
        dx0 = pts_s[:, 0] - cx
        dy0 = pts_s[:, 1] - cy

        # Vectorize over E, N grid!
        Es = np.arange(ec - rad, ec + rad + 1, 35.0)
        Ns = np.arange(nc - rad, nc + rad + 1, 35.0)
        EE, NN = np.meshgrid(Es, Ns)
        E_flat = EE.ravel()
        N_flat = NN.ravel()

        # First screen with 2D base+tiger distance field blurred/capped at 45m
        best_sc = 1e9
        best_p = None
        for mpp in mpps:
            for deg in th_sweep:
                th = math.radians(float(deg))
                ct, st = mpp * math.cos(th), mpp * math.sin(th)
                ux = ct * dx0 + st * dy0
                uy = st * dx0 - ct * dy0
                # Transform all (E_flat, N_flat) offsets into grid indices
                col0 = np.round((ux - xmin) / res_m).astype(np.int32)
                row0 = np.round((ymax - uy) / res_m).astype(np.int32)
                # Shift by grid positions
                gcol = np.round(E_flat / res_m).astype(np.int32)[:, None] + col0[None, :]
                grow = np.round(-N_flat / res_m).astype(np.int32)[:, None] + row0[None, :]
                # Clamp & score (in-bounds penalty if outside)
                gcol = np.clip(gcol, 0, W - 1)
                grow = np.clip(grow, 0, H - 1)
                sc = dist_comb[grow, gcol].mean(axis=1)
                idx_min = int(np.argmin(sc))
                if sc[idx_min] < best_sc:
                    best_sc = float(sc[idx_min])
                    best_p = (float(E_flat[idx_min]), float(N_flat[idx_min]), float(mpp), float(deg))

        # Local finer grid +-50m step 10m, +-5 deg step 1 deg
        e0, n0, mpp0, deg0 = best_p
        best_sc2 = 1e9
        best_p2 = best_p
        for deg in np.arange(deg0 - 5, deg0 + 5.1, 1.0):
            th = math.radians(float(deg))
            ct, st = mpp0 * math.cos(th), mpp0 * math.sin(th)
            ux = ct * (pts_c[:, 0] - cx) + st * (pts_c[:, 1] - cy)
            uy = st * (pts_c[:, 0] - cx) - ct * (pts_c[:, 1] - cy)
            col0 = np.round((ux - xmin) / res_m).astype(np.int32)
            row0 = np.round((ymax - uy) / res_m).astype(np.int32)
            Es2 = np.arange(e0 - 50, e0 + 51, 10.0)
            Ns2 = np.arange(n0 - 50, n0 + 51, 10.0)
            EE2, NN2 = np.meshgrid(Es2, Ns2)
            Ef, Nf = EE2.ravel(), NN2.ravel()
            gc = np.clip(np.round(Ef / res_m).astype(np.int32)[:, None] + col0[None, :], 0, W - 1)
            gr = np.clip(np.round(-Nf / res_m).astype(np.int32)[:, None] + row0[None, :], 0, H - 1)
            sc = dist_comb[gr, gc].mean(axis=1)
            im_i = int(np.argmin(sc))
            if sc[im_i] < best_sc2:
                best_sc2 = float(sc[im_i])
                best_p2 = (float(Ef[im_i]), float(Nf[im_i]), mpp0, float(deg))

        # Final continuous Nelder-Mead refinement on 2500 pts (tight mpp +-4%)
        def cost(params):
            e, n, mpp, deg = params
            if abs(mpp - best_p2[2]) > 0.04 * best_p2[2] or abs(deg - best_p2[3]) > 4.0:
                return 1e6
            if abs(e - best_p2[0]) > 40 or abs(n - best_p2[1]) > 40:
                return 1e6
            M = sim_matrix(cx, cy, e, n, mpp, math.radians(deg))
            utm = apply_M(M, pts_f)
            c = np.clip(((utm[:, 0] - xmin) / res_m).astype(np.int32), 0, W - 1)
            r = np.clip(((ymax - utm[:, 1]) / res_m).astype(np.int32), 0, H - 1)
            return float(dist_comb[r, c].mean())

        x0 = np.array(best_p2, dtype=np.float64)
        simp = np.vstack([x0, x0 + [8, 0, 0, 0], x0 + [0, 8, 0, 0], x0 + [0, 0, 0.004, 0], x0 + [0, 0, 0, 0.6]])
        res = minimize(cost, x0, method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 250, "xatol": 0.1, "fatol": 0.02})
        ef, nf, mppf, degf = res.x
        M = sim_matrix(cx, cy, float(ef), float(nf), float(mppf), math.radians(float(degf)))
        utm = apply_M(M, pts_f)
        cc = np.clip(((utm[:, 0] - xmin) / res_m).astype(np.int32), 0, W - 1)
        rr = np.clip(((ymax - utm[:, 1]) / res_m).astype(np.int32), 0, H - 1)
        db50 = float(np.median(dist_base[rr, cc]))
        dt50 = float(np.median(dist_tiger[rr, cc]))

        results[s] = {
            "matrix": M,
            "cx": round(cx, 1), "cy": round(cy, 1),
            "E0": round(float(ef), 1), "N0": round(float(nf), 1),
            "m_per_px": round(float(mppf), 5),
            "px_per_ft": round(float(C.M_PER_FT / mppf), 5),
            "theta_deg": round(float(degf), 2),
            "base_p50_m": round(db50, 1),
            "tiger_p50_m": round(dt50, 1),
            "score": round(float(res.fun), 2),
        }
        print(f"  Map {s:>3}: E={ef:.0f} N={nf:.0f} mpp={mppf:.4f} ({C.M_PER_FT/mppf:.3f}px/ft) th={degf:+6.1f}°  base_p50={db50:4.1f}m tiger_p50={dt50:4.1f}m sc={res.fun:4.1f}", flush=True)

    out_path = os.path.join(C.WORK_DIR, "georef_insets.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")

    # Plot 3 zoomed QA panels showing ALL 17 insets overlaid on base+TIGER!
    fig, axes = plt.subplots(1, 3, figsize=(24, 10))
    zones = [
        ("West Shore (1A, 4A, 10-15)", 535300, 5178300, 538600, 5181400, ["1A", "4A", "10", "11", "12", "13", "14", "15"]),
        ("South / Village (15-20)", 538200, 5178100, 540800, 5180100, ["15", "16", "17", "18", "19", "20"]),
        ("East Shore (20-24)", 537900, 5179100, 539900, 5182200, ["20", "21", "22", "23", "24"]),
    ]
    cmap = plt.get_cmap("tab20")
    waters = [g for _, g in G.load_tiger_water_utm()]
    edges = G.load_tiger_edges_utm()
    for ax, (title, x0, y0, x1, y1, keys) in zip(axes, zones):
        # Background: TIGER water + roads
        for g in waters:
            for p in (g.geoms if hasattr(g, "geoms") else [g]):
                if isinstance(p, Polygon):
                    wx, wy = p.exterior.xy
                    ax.fill(wx, wy, color="cyan", alpha=0.18)
                    ax.plot(wx, wy, color="blue", lw=0.7, alpha=0.5)
        for pr, g in edges:
            col = "orange" if pr.get("railflg") == "Y" else ("red" if pr.get("roadflg") == "Y" else None)
            if not col:
                continue
            for part in (g.geoms if hasattr(g, "geoms") else [g]):
                px, py = part.xy
                ax.plot(px, py, color=col, lw=0.9, alpha=0.7)
        # Overlay warped inset lines
        w_z = int((x1 - x0) / 3.0)
        h_z = int((y1 - y0) / 3.0)
        ov = np.ones((h_z, w_z, 4), dtype=np.float32) * np.array([1, 1, 1, 0], dtype=np.float32)
        for ki, s in enumerate(keys):
            M = results[s]["matrix"]
            a, b, c = M[0]
            d, e, f = M[1]
            A_w = np.array([[a / 3.0, b / 3.0, (c - x0) / 3.0], [-d / 3.0, -e / 3.0, (y1 - f) / 3.0]], dtype=np.float64)
            wp = cv2.warpAffine(inset_lines[s], A_w, (w_z, h_z), flags=cv2.INTER_NEAREST)
            col = cmap(ki % 20)[:3]
            ov[wp > 0] = [col[0], col[1], col[2], 0.9]
            ax.text(results[s]["E0"], results[s]["N0"], f"{s}\n({results[s]['base_p50_m']}m)",
                    fontsize=9, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.18", fc="yellow", alpha=0.75))
        ax.imshow(ov, extent=[x0, x1, y0, y1])
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12, weight="bold")
    plt.tight_layout()
    qa_path = os.path.join(C.QA_DIR, "georef_insets_check.png")
    fig.savefig(qa_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {qa_path}")


if __name__ == "__main__":
    main()
