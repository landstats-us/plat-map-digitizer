"""Stage 2a: Georeference Portage Lake base sheets (1-9) to EPSG:26919.

Uses verified initial GCPs anchored to exact TIGER intersections & town corners,
followed by tightly-bounded local chamfer refinement against each sheet's own TIGER
roads, Bangor & Aroostook RR, Portage Lake shoreline, rivers/brooks, and town boundary.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import geo_utils as G


def extract_clean_lines(img_gray: np.ndarray) -> np.ndarray:
    bw = (img_gray < 170).astype(np.uint8)
    bw[:, 4250:] = 0
    bw[3180:, :] = 0
    bw[:40, :] = 0
    bw[:, :40] = 0
    bw[2950:, 3400:] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = np.zeros_like(bw)
    for i in range(1, n):
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 100:
            out[lab == i] = 255
    return out


def sim_from_anchor(px, py, E, N, mpp, theta_rad):
    a = mpp * math.cos(theta_rad)
    b = mpp * math.sin(theta_rad)
    return [[a, b, E - a * px - b * py], [b, -a, N - b * px + a * py]]


def apply_M(M, x, y):
    return M[0][0] * x + M[0][1] * y + M[0][2], M[1][0] * x + M[1][1] * y + M[1][2]


def utm_to_px(M, utm_pts):
    a, b, c = M[0]
    d, e, f = M[1]
    det = a * e - b * d
    dx = utm_pts[:, 0] - c
    dy = utm_pts[:, 1] - f
    return np.column_stack([(e * dx - b * dy) / det, (-d * dx + a * dy) / det])


def sample_geom_pts(g, step=15.0):
    out = []
    def add_ls(ls):
        if ls.length < step:
            return
        for d in np.linspace(0, ls.length, max(2, int(ls.length / step))):
            p = ls.interpolate(d)
            out.append((p.x, p.y))
    def walk(x):
        if x.is_empty:
            return
        if isinstance(x, LineString):
            add_ls(x)
        elif isinstance(x, Polygon):
            add_ls(LineString(x.exterior.coords))
            for r in x.interiors:
                add_ls(LineString(r.coords))
        elif hasattr(x, "geoms"):
            for part in x.geoms:
                walk(part)
    walk(g)
    return np.array(out, dtype=np.float64) if out else np.zeros((0, 2))


def build_sheet_dist(ln_img):
    inv = np.where(ln_img > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 5)


def main():
    C.ensure_dirs()
    cousub = G.load_cousub_utm()
    bxmin, bymin, bxmax, bymax = cousub.bounds

    # Separate TIGER reference features (weighted for chamfer locking)
    bnd_pts = sample_geom_pts(cousub.exterior, 15.0)
    water_u = unary_union([g for _, g in G.load_tiger_water_utm()])
    water_pts = sample_geom_pts(water_u, 15.0)
    rr_pts = np.vstack([sample_geom_pts(g, 15.0) for p, g in G.load_tiger_edges_utm() if p.get("railflg") == "Y"])
    # Major roads only (avoids minor driveway mismatch on 1"=600' base sheets)
    major_names = {
        "Portage Rd", "W Cottage Rd", "E Cottage Rd", "Hayward Rd", "Country Club Ave",
        "Fox Hill Rd", "Hathaway Rd", "Mill Rd", "Beaver Brook Rd", "Fish Lake Rd",
    }
    rd_pts = np.vstack([sample_geom_pts(g, 15.0) for p, g in G.load_tiger_edges_utm()
                        if p.get("roadflg") == "Y" and p.get("fullname") in major_names])
    hydro_pts = np.vstack([sample_geom_pts(g, 20.0) for p, g in G.load_tiger_edges_utm()
                           if p.get("hydroflg") == "Y" and p.get("fullname") in ("Fish Riv", "Mosquito Brk", "Beaver Brk", "West Branch Beaver Brk", "Little Machias Riv")])

    # Accurate initial anchors (px, py, E, N, mpp_init, th_deg_init) verified visually on georef_base_check.png!
    # Uniform nominal scale from Map 2 & Map 8 & 1200ft scale bar (~311 px = 1200 ft -> 1.174 m/px)
    nom_mpp = 1.172
    inits = {
        "1": (145, 3036, 533467.1, 5176770.1, nom_mpp, 1.8),    # SW town corner
        "2": (2110, 3015, 539911.3, 5176895.1, nom_mpp, 2.7),   # Rt 11 x S town line
        "3": (2845, 3048, 542766.6, 5176963.5, 1.165, 2.5),   # SE town corner
        "4": (225, 1255, 533376.7, 5182158.4, nom_mpp, 2.5),    # Fish Riv x W town line
        "5": (2280, 745, 539848.1, 5183001.8, nom_mpp, 2.7),    # Rt 11 x Fox Hill Rd N
        "6": (2915, 3058, 542653.5, 5180600.0, 1.165, 2.5),   # Map 6 E town line (refined!)
        "7": (415, 226, 533293.8, 5186353.6, 1.165, 2.3),     # NW town corner
        "8": (2260, 256, 539265.6, 5186522.2, nom_mpp, 2.7),    # Rt 11 x N town line
        "9": (2850, 282, 542594.7, 5186632.1, 1.165, 2.3),    # NE town corner
    }

    # For Map 6, compute SE pixel directly from Map 3 NE border once Map 3 is solved!
    solve_order = ["2", "8", "5", "1", "4", "7", "9", "3", "6"]
    results = {}
    sheet_lines = {}

    for s in solve_order:
        im = cv2.imread(C.rendered_image_path(s), cv2.IMREAD_GRAYSCALE)
        ln = extract_clean_lines(im)
        sheet_lines[s] = ln
        dist = build_sheet_dist(ln)
        H, W = dist.shape

        px0, py0, E0, N0, mpp0, th0_deg = inits[s]
        if s == "6":
            # Map 3 top-right corner on east town line is (2948, 218) -> E, N
            # Map 9 bottom-right corner on east town line is (2808, 2955) -> E, N
            e3, n3 = apply_M(results["3"]["matrix"], 2948, 218)
            e9, n9 = apply_M(results["9"]["matrix"], 2808, 2955)
            # Midpoint along E town line
            E0, N0 = e3, n3
            px0, py0 = 2915, 3058
            th0_deg = results["3"]["theta_deg"]
            mpp0 = 1.165
        elif s == "5":
            # Better init: center using Map 2 top Rt 11 (2980, 212) -> Map 5 bottom Rt 11 (2885, 3080)
            e2, n2 = apply_M(results["2"]["matrix"], 2980, 212)
            px0, py0, E0, N0 = 2885, 3080, e2, n2
            th0_deg = results["2"]["theta_deg"]
        elif s == "4":
            # Check Map 1 top-left (260, 230) -> Map 4 bottom-left (170, 3022)
            e1, n1 = apply_M(results["1"]["matrix"], 260, 230)
            px0, py0, E0, N0 = 170, 3022, e1, n1
            th0_deg = results["1"]["theta_deg"]

        # Define sheet's approximate footprint box in UTM so we ONLY score features INSIDE this sheet!
        M_init = sim_from_anchor(px0, py0, E0, N0, mpp0, math.radians(th0_deg))
        corners = [apply_M(M_init, cx, cy) for cx, cy in [(80, 80), (4150, 80), (4150, 3130), (80, 3130)]]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        pad = 250.0
        fb = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

        def crop_pts(arr):
            if len(arr) == 0:
                return arr
            m = (arr[:, 0] >= fb[0]) & (arr[:, 0] <= fb[2]) & (arr[:, 1] >= fb[1]) & (arr[:, 1] <= fb[3])
            return arr[m]

        # Weight boundary & RR/roads heavily, hydro moderately (brooks are sketched looser on tax maps)
        groups = [
            (crop_pts(bnd_pts), 4.0),
            (crop_pts(rr_pts), 4.0),
            (crop_pts(rd_pts), 3.0),
            (crop_pts(water_pts), 2.5),
            (crop_pts(hydro_pts), 1.0 if s in ("7", "9", "4", "1") else 0.5),
        ]
        groups = [(g, w) for g, w in groups if len(g) >= 8]

        def cost(params):
            dE, dN, dmpp, dth_deg = params
            max_dmpp = 0.015 if s in ("3", "6", "7", "9") else 0.035
            # Soft bounds so sparse sheets NEVER drift off!
            if abs(dE) > 220 or abs(dN) > 220 or abs(dmpp) > max_dmpp or abs(dth_deg) > 1.8:
                return 1e6
            mpp = mpp0 + dmpp
            th = math.radians(th0_deg + dth_deg)
            M = sim_from_anchor(px0, py0, E0 + dE, N0 + dN, mpp, th)
            cap_m = 90.0
            tot_c, tot_w = 0.0, 0.0
            for g, w in groups:
                uv = utm_to_px(M, g)
                ok = (uv[:, 0] >= 40) & (uv[:, 0] < 4240) & (uv[:, 1] >= 40) & (uv[:, 1] < 3160)
                if ok.sum() < 5:
                    continue
                ix = np.clip(uv[ok, 0].astype(np.int32), 0, W - 1)
                iy = np.clip(uv[ok, 1].astype(np.int32), 0, H - 1)
                d = np.minimum(dist[iy, ix] * mpp, cap_m)
                # Use trimmed/Huber-like mean (robust to unmapped roads/streams)
                tot_c += w * float(np.mean(d)) * int(ok.sum())
                tot_w += w * int(ok.sum())
            return tot_c / tot_w if tot_w > 0 else 999.0

        # Allow slight extra E/N search for Map 4/5/6/7/9 if needed, then Nelder-Mead
        best_x = [0.0, 0.0, 0.0, 0.0]
        best_f = cost(best_x)
        # Quick coarse grid inside +-120m
        for dE in (-100, -50, 0, 50, 100):
            for dN in (-100, -50, 0, 50, 100):
                val = cost([dE, dN, 0.0, 0.0])
                if val < best_f:
                    best_f = val
                    best_x = [dE, dN, 0.0, 0.0]

        # Explicit initial simplex so dmpp & dth explore meaningfully alongside dE, dN
        x0 = np.array(best_x, dtype=np.float64)
        simp = np.vstack([
            x0,
            x0 + [25.0, 0.0, 0.0, 0.0],
            x0 + [0.0, 25.0, 0.0, 0.0],
            x0 + [0.0, 0.0, 0.012, 0.0],
            x0 + [0.0, 0.0, 0.0, 0.35],
        ])
        res = minimize(cost, x0, method="Nelder-Mead",
                       options={"initial_simplex": simp, "maxiter": 600, "xatol": 0.1, "fatol": 0.01})
        dE, dN, dmpp, dth_deg = res.x
        mpp = mpp0 + dmpp
        th_deg = th0_deg + dth_deg
        M = sim_from_anchor(px0, py0, E0 + dE, N0 + dN, mpp, math.radians(th_deg))

        # Compute per-feature residuals (median distance from TIGER -> drawn map line!)
        errs_all = []
        feat_stats = {}
        for name, arr in [("bnd", bnd_pts), ("rr", rr_pts), ("rd", rd_pts), ("water", water_pts)]:
            sub = crop_pts(arr)
            if len(sub) < 5:
                continue
            uv = utm_to_px(M, sub)
            ok = (uv[:, 0] >= 40) & (uv[:, 0] < 4240) & (uv[:, 1] >= 40) & (uv[:, 1] < 3160)
            if ok.sum() < 5:
                continue
            ix = np.clip(uv[ok, 0].astype(np.int32), 0, W - 1)
            iy = np.clip(uv[ok, 1].astype(np.int32), 0, H - 1)
            ds = dist[iy, ix] * mpp
            feat_stats[name] = round(float(np.median(ds)), 1)
            if name in ("bnd", "rr", "rd"):
                errs_all.extend(ds.tolist())

        # Note: for Map 6 (no internal roads/water), double-check top-right seam to Map 9 SE!
        p50 = float(np.median(errs_all)) if errs_all else -1.0
        results[s] = {
            "matrix": M,
            "m_per_px": round(float(mpp), 5),
            "px_per_ft": round(float(C.M_PER_FT / mpp), 5),
            "theta_deg": round(float(th_deg), 3),
            "ref_p50_m": round(p50, 1),
            "feat_p50_m": feat_stats,
            "anchor_shift_m": [round(float(dE), 1), round(float(dN), 1)],
        }
        print(
            f"  Map {s}: mpp={mpp:.4f} ({C.M_PER_FT/mpp:.4f} px/ft) th={th_deg:+.2f}° "
            f"shift=({dE:+.0f},{dN:+.0f})m  p50={p50:.1f}m  {feat_stats}"
        )

    # Check shared seams (in meters)
    seams = [
        ("1|2", "1", (3770, 3060), "2", (215, 3005)),
        ("1|4", "1", (260, 230), "4", (170, 3022)),
        ("2|5", "2", (2980, 212), "5", (2885, 3080)),
        ("5|8", "5", (2290, 255), "8", (2550, 2970)),
        ("2|3", "2", (3248, 3032), "3", (1470, 3015)),
        ("3|6", "3", (2948, 218), "6", (2915, 3058)),
        ("6|9", "6", (3025, 250), "9", (2808, 2955)),
        ("4|7", "4", (260, 212), "7", (325, 2930)),
    ]
    print("\nSeam check (shared border point distance in meters):")
    for label, s1, p1, s2, p2 in seams:
        e1, n1 = apply_M(results[s1]["matrix"], *p1)
        e2, n2 = apply_M(results[s2]["matrix"], *p2)
        print(f"  {label}: {math.hypot(e1-e2, n1-n2):.1f} m  (dE={e1-e2:+.1f}, dN={n1-n2:+.1f})")

    out_path = os.path.join(C.WORK_DIR, "georef_base.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")

    # Render QA mosaic overlay (6 m/px for super crisp inspection!)
    rm = 6.0
    mx0, my0, mx1, my1 = bxmin - 350, bymin - 350, bxmax + 350, bymax + 350
    Wm, Hm = int(math.ceil((mx1 - mx0) / rm)), int(math.ceil((my1 - my0) / rm))
    mosaic = np.full((Hm, Wm, 3), 255, dtype=np.uint8)
    colors = [
        (30, 80, 180), (180, 50, 30), (40, 140, 60),
        (140, 60, 150), (20, 130, 150), (170, 110, 20),
        (90, 90, 180), (180, 80, 120), (80, 120, 40),
    ]
    for idx, s in enumerate(C.BASE_SHEETS):
        M = results[s]["matrix"]
        a, b, c = M[0]
        d, e, f = M[1]
        A_warp = np.array([[a / rm, b / rm, (c - mx0) / rm], [-d / rm, -e / rm, (my1 - f) / rm]], dtype=np.float64)
        warped = cv2.warpAffine(sheet_lines[s], A_warp, (Wm, Hm), flags=cv2.INTER_NEAREST)
        mosaic[warped > 0] = colors[idx]

    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(mosaic, extent=[mx0, mx1, my0, my1])
    bx, by = cousub.exterior.xy
    ax.plot(bx, by, color="magenta", lw=1.8, alpha=0.85)
    for _, g in G.load_tiger_water_utm():
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(p, Polygon):
                wx, wy = p.exterior.xy
                ax.fill(wx, wy, color="cyan", alpha=0.20)
                ax.plot(wx, wy, color="blue", lw=0.6, alpha=0.7)
    for props, g in G.load_tiger_edges_utm():
        col_r = "orange" if props.get("railflg") == "Y" else ("red" if props.get("roadflg") == "Y" else ("teal" if props.get("hydroflg") == "Y" else None))
        if not col_r:
            continue
        for part in (g.geoms if hasattr(g, "geoms") else [g]):
            px, py = part.xy
            ax.plot(px, py, color=col_r, lw=0.85, alpha=0.75)
    for s in C.BASE_SHEETS:
        r = results[s]
        cx, cy = apply_M(r["matrix"], 2000, 1650)
        ax.text(cx, cy, f"MAP {s}\np50={r['ref_p50_m']}m\n{r['m_per_px']:.3f} {r['theta_deg']:+.1f}°",
                color="black", fontsize=9.5, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.75))
    ax.set_xlim(mx0, mx1); ax.set_ylim(my0, my1)
    ax.set_title("Portage Lake ME Base Maps (1-9) Refined Georef vs TIGER")
    qa_path = os.path.join(C.QA_DIR, "georef_base_check.png")
    fig.savefig(qa_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {qa_path}")


if __name__ == "__main__":
    main()
