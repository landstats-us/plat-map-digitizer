"""Global coarse-to-fine chamfer georeferencing for all 20 frames of Orient, ME.

Locks rotation to each sheet's measured north-arrow angle (+/- 2 deg) and performs
a vectorized coarse grid search over (dx, dy, scale) before local Powell polish,
eliminating drift onto unrelated interior lot lines.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import box
import config as C
import geo_utils as G
import chamfer_refiner as CR


# Exact frame specs:
# rot_deg: CW angle of north arrow measured directly from pixel grids
# cx, cy: rough initial center in EPSG:26919 (meters)
# s_grid: candidate pixel scales (m/px) to search globally
# exclude: non-map areas (margins, north arrow, title block, legend, inset boxes)
# weights: which reference layers uniquely anchor this frame
FRAME_SPECS = {
    "01": {
        "gcps": [
            ((1031, 229), (584292.0, 5079607.0)),
            ((2470, 223), (593434.0, 5079792.0)),
            ((2350, 1806), (592915.0, 5069598.0)),
            ((1419, 1785), (586848.0, 5069514.0)),
            ((1376, 1590), (586492.0, 5070813.0)),
            ((1054, 1680), (584425.0, 5070245.0)),
        ],
        "exclude": [(0, 0, 520, 2200), (2450, 1850, 3242, 2200), (600, 1980, 1200, 2200)],
        "weights": {"boundary": 5.0, "sec_roads": 2.5, "shore": 2.0, "streams": 0.5},
        "search_m": 150.0, "s_grid": [6.40, 6.47, 6.55], "rot_tol": 1.0, "step_m": 30.0, "cap_px": 25.0,
    },
    "02": {
        # C23=(1044,1898)->(584425,5070245), C22=(2334,1152)->(586492,5070813); rot=-13.8
        "cx": 585650.0, "cy": 5071280.0, "rot_deg": -13.8,
        "s_grid": [1.38, 1.42, 1.45, 1.48],
        "exclude": [(0, 0, 550, 2200), (2350, 1950, 3248, 2200), (550, 1980, 1200, 2200), (580, 180, 820, 700)],
        "weights": {"boundary": 5.0, "local_roads": 3.0},
        "search_m": 250.0, "rot_tol": 1.5, "step_m": 15.0, "cap_px": 25.0,
    },
    "03": {
        "cx": 588250.0, "cy": 5070600.0, "rot_deg": -0.5,
        "s_grid": [1.18, 1.22, 1.26, 1.30],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3247, 2200), (550, 1980, 1200, 2200), (580, 120, 760, 700)],
        "weights": {"boundary": 5.0, "sec_roads": 4.0, "local_roads": 2.5, "shore": 2.5},
        "search_m": 250.0, "rot_tol": 1.5, "step_m": 12.0, "cap_px": 25.0,
    },
    "04": {
        # North arrow = 0 deg. Rt1 x No9 at bottom (2126,2115), Longley Lake center (2800,1625)
        "cx": 588300.0, "cy": 5072100.0, "rot_deg": 0.0,
        "s_grid": [1.20, 1.28, 1.36, 1.44, 1.50],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3246, 2200), (550, 1980, 1200, 2200), (620, 100, 780, 650)],
        "weights": {"sec_roads": 4.0, "local_roads": 3.0, "shore": 4.5, "streams": 0.8},
        "search_m": 450.0, "rot_tol": 1.5, "step_m": 12.0, "cap_px": 30.0,
    },
    "05": {
        # North arrow = 0 deg. Rt1 x School House S (895,420)->(589906,5073531), Peters Cove end (2025,1460)->(591828,5072372)
        "cx": 591000.0, "cy": 5072900.0, "rot_deg": 0.0,
        "s_grid": [1.20, 1.28, 1.36, 1.44, 1.50],
        "exclude": [(0, 0, 540, 2200), (2350, 1980, 3250, 2200), (540, 1980, 1200, 2200), (560, 1280, 700, 1850)],
        "weights": {"sec_roads": 3.5, "local_roads": 4.0, "shore": 4.5},
        "search_m": 500.0, "rot_tol": 1.5, "step_m": 12.0, "cap_px": 30.0,
    },
    "06": {
        # North arrow = 0 deg. Rt1 x School House N (805,1735)->(589801,5074704), Maxell N->S
        "cx": 590900.0, "cy": 5075550.0, "rot_deg": 0.0,
        "s_grid": [1.20, 1.26, 1.32, 1.38, 1.44],
        "exclude": [(0, 0, 550, 2200), (2470, 1020, 3261, 2200), (550, 1980, 1200, 2200), (620, 120, 760, 680)],
        "weights": {"sec_roads": 4.5, "local_roads": 4.5},
        "search_m": 450.0, "rot_tol": 1.5, "step_m": 12.0, "cap_px": 30.0,
    },
    "06_inset": {
        "sheet": "06",
        # Boundary Rd curve around (593050, 5074300) inside right box (2480..3200, 1040..2000)
        "gcps": [
            ((2700, 1930), (592914.0, 5074190.0)),
            ((3120, 1660), (593402.0, 5074459.0)),
        ],
        "exclude": [(0, 0, 2480, 2200), (2480, 0, 3261, 1040), (2480, 2000, 3261, 2200)],
        "weights": {"local_roads": 5.0},
        "search_m": 250.0, "s_grid": [1.20, 1.28, 1.36, 1.44], "rot_tol": 2.0, "step_m": 10.0, "cap_px": 35.0,
    },
    "07": {
        "cx": 588650.0, "cy": 5079420.0, "rot_deg": -0.5,
        "s_grid": [1.12, 1.18, 1.24, 1.32],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3254, 2200), (550, 1980, 1200, 2200), (770, 120, 920, 650)],
        "weights": {"boundary": 5.0, "sec_roads": 4.5},
        "search_m": 250.0, "rot_tol": 1.5, "step_m": 10.0, "cap_px": 25.0,
    },
    "08": {
        "cx": 588420.0, "cy": 5069725.0, "rot_deg": -0.5,
        "s_grid": [0.285, 0.295, 0.305, 0.320],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3259, 2200), (550, 1980, 1200, 2200), (660, 150, 810, 660)],
        "weights": {"boundary": 5.0, "sec_roads": 4.5, "shore": 4.0, "local_roads": 1.5},
        "search_m": 100.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 25.0,
    },
    "09": {
        # North arrow = 0 deg. Longfellow Lake north shore east of Map 08 (x=588800..589530)
        "cx": 589185.0, "cy": 5069730.0, "rot_deg": 0.0,
        "s_grid": [0.29, 0.31, 0.33, 0.355],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3255, 2200), (550, 1980, 1200, 2200), (660, 150, 810, 660)],
        "weights": {"boundary": 5.0, "shore": 5.0, "local_roads": 1.5},
        "search_m": 200.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 30.0,
    },
    "10": {
        # North arrow = +75.2 deg CW. Weston border SW corner on Grand Lake!
        "cx": 591805.0, "cy": 5069960.0, "rot_deg": 75.2,
        "s_grid": [0.285, 0.30, 0.315, 0.33],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3262, 2200), (550, 1980, 1200, 2200), (720, 150, 1200, 350)],
        "weights": {"boundary": 5.0, "shore": 5.0, "local_roads": 1.0},
        "search_m": 180.0, "rot_tol": 2.0, "step_m": 4.0, "cap_px": 30.0,
    },
    "11": {
        # North arrow = +64.7 deg CW. Island Cove Rd (591640,5071150) & Sand Island (591898,5070945)
        "cx": 591670.0, "cy": 5071140.0, "rot_deg": 64.7,
        "s_grid": [0.285, 0.30, 0.315, 0.33],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3256, 2200), (550, 1980, 1200, 2200), (680, 200, 1140, 520)],
        "weights": {"shore": 5.0, "local_roads": 2.5},
        "search_m": 220.0, "rot_tol": 2.0, "step_m": 4.0, "cap_px": 30.0,
    },
    "12": {
        # North arrow = +90.0 deg CW. Little River Cove (591500..591700, 5071450..5072350), tip (591662, 5071445)
        "cx": 591610.0, "cy": 5071950.0, "rot_deg": 90.0,
        "s_grid": [0.29, 0.31, 0.33, 0.35],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3263, 2200), (550, 1980, 1200, 2200), (580, 120, 1080, 280)],
        "weights": {"shore": 5.0, "local_roads": 2.0},
        "search_m": 260.0, "rot_tol": 2.0, "step_m": 4.0, "cap_px": 35.0,
    },
    "13": {
        # North arrow = +48.9 deg CW. Pub Landing / Lake View / Roy Ln / Wissahickon (591800..592050, 5072350..5072900)
        "cx": 591850.0, "cy": 5072680.0, "rot_deg": 48.9,
        "s_grid": [0.285, 0.30, 0.315, 0.33],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3256, 2200), (550, 1980, 1200, 2200), (700, 180, 1100, 520)],
        "weights": {"shore": 5.0, "local_roads": 3.5},
        "search_m": 240.0, "rot_tol": 2.0, "step_m": 4.0, "cap_px": 30.0,
    },
    "14": {
        # North arrow = 0.0 deg. Hemlock Ln west (592290, 5072900) & MacAllister Cove north of Caribou Pt (592350, 5072700)
        "cx": 592200.0, "cy": 5072950.0, "rot_deg": 0.0,
        "s_grid": [0.285, 0.30, 0.315, 0.33],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3261, 2200), (550, 1980, 1200, 2200), (640, 120, 790, 650)],
        "weights": {"shore": 5.0, "local_roads": 3.5},
        "search_m": 280.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 35.0,
    },
    "15": {
        # North arrow = +57.8 deg CW. Caribou Point (592580,5072350) -> Hemlock/Spruce/Birch/Pavilion (592680,5073050)
        "cx": 592570.0, "cy": 5072920.0, "rot_deg": 57.8,
        "s_grid": [0.285, 0.30, 0.315, 0.33],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3255, 2200), (550, 1980, 1200, 2200), (620, 220, 1020, 520)],
        "weights": {"shore": 5.0, "local_roads": 3.5},
        "search_m": 280.0, "rot_tol": 2.0, "step_m": 4.0, "cap_px": 35.0,
    },
    "16": {
        # North arrow = +45.0 deg CW. Sunset Park / Lulu / Oscars / Marshall Hwy / Boundary Rd (592960, 5073800)
        "cx": 593010.0, "cy": 5073820.0, "rot_deg": 45.0,
        "s_grid": [0.325, 0.335, 0.345],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3259, 2200), (550, 1980, 1200, 2200), (600, 520, 950, 900)],
        "weights": {"shore": 5.0, "local_roads": 4.0},
        "search_m": 160.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 25.0,
    },
    "17": {
        # Exact 2-pt GCP fit from grand_lake_ref.png!
        "cx": 593496.0, "cy": 5074171.0, "rot_deg": 27.2,
        "s_grid": [0.305, 0.312, 0.320],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3258, 2200), (550, 1980, 1200, 2200), (540, 80, 760, 480)],
        "weights": {"shore": 5.0, "local_roads": 4.0},
        "search_m": 60.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 25.0,
    },
    "18": {
        # North arrow = 0.0 deg. Shift slightly north (~40m) so Boundary Rd & shore lock dead-on!
        "cx": 594085.0, "cy": 5074555.0, "rot_deg": 0.0,
        "s_grid": [0.325, 0.335, 0.345],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3265, 2200), (550, 1980, 1200, 2200), (620, 150, 770, 680)],
        "weights": {"shore": 5.0, "local_roads": 4.5},
        "search_m": 110.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 25.0,
    },
    "19": {
        # North arrow = 0.0 deg. Boundary Rd east end near Thoroughfare (594742, 5074391)
        "cx": 594690.0, "cy": 5074545.0, "rot_deg": 0.0,
        "s_grid": [0.285, 0.30, 0.315, 0.33],
        "exclude": [(0, 0, 550, 2200), (2350, 1980, 3261, 2200), (550, 1980, 1200, 2200), (960, 120, 1120, 680)],
        "weights": {"shore": 4.5, "local_roads": 4.5, "boundary": 4.0},
        "search_m": 260.0, "rot_tol": 1.5, "step_m": 4.0, "cap_px": 30.0,
    },
}


def coarse_search(bin_img, ref_layers, spec, cx0, cy0, rot0):
    h, w = bin_img.shape
    exclude = spec.get("exclude")
    clean = CR.make_clean_ink_mask(bin_img, exclude_boxes=exclude)
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)

    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[:40, :] = False; valid_mask[-40:, :] = False
    valid_mask[:, :40] = False; valid_mask[:, -40:] = False
    if exclude:
        for x0, y0, x1, y1 in exclude:
            valid_mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = False

    s_max = max(spec["s_grid"])
    search_m = spec["search_m"]
    pad_m = max(w, h) * 0.65 * s_max + search_m
    clip_box = box(cx0 - pad_m, cy0 - pad_m, cx0 + pad_m, cy0 + pad_m)

    pts_list, wts_list = [], []
    step_m = spec["step_m"] * 1.5  # coarser for speed
    for k, wt in spec["weights"].items():
        if wt <= 0:
            continue
        clipped = []
        for ln in ref_layers.get(k, []):
            if clip_box.intersects(ln):
                g = ln.intersection(clip_box)
                if g.geom_type == "LineString":
                    clipped.append(g)
                elif g.geom_type == "MultiLineString":
                    clipped.extend(list(g.geoms))
        p = CR.sample_lines(clipped, step_m=step_m)
        if len(p):
            pts_list.append(p)
            wts_list.append(np.full(len(p), wt, dtype=float))
    ref_pts = np.vstack(pts_list)
    ref_wts = np.concatenate(wts_list)

    cap = spec["cap_px"]
    n_grid = 21
    dxs = np.linspace(-search_m, search_m, n_grid)
    dys = np.linspace(-search_m, search_m, n_grid)

    best = (1e18, cx0, cy0, spec["s_grid"][0], rot0)
    # Require at least a minimum fraction of weight inside valid mask so it doesn't push map off-screen!
    for s in spec["s_grid"]:
        A, _ = CR.params_to_matrix(cx0, cy0, s, rot0, w, h)
        A_inv = np.linalg.inv(A)
        # Base pixel positions when center = (cx0, cy0)
        base_px = (ref_pts - np.array([cx0, cy0])) @ A_inv + np.array([w * 0.5, h * 0.5])
        for dx in dxs:
            for dy in dys:
                # Moving center by (+dx, +dy) shifts projected pts by (-dx, -dy) @ A_inv
                shift = -np.array([dx, dy]) @ A_inv
                pxs = base_px + shift
                xi = np.rint(pxs[:, 0]).astype(int)
                yi = np.rint(pxs[:, 1]).astype(int)
                ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                if ok.sum() < 15:
                    continue
                ok[ok] = valid_mask[yi[ok], xi[ok]]
                n_ok = int(ok.sum())
                if n_ok < 15:
                    continue
                wt_ok = ref_wts[ok]
                wsum = float(wt_ok.sum())
                # Penalize pushing lots of points out of frame by adding a small coverage term
                d = np.minimum(dist[yi[ok], xi[ok]], cap)
                score = float(np.sum(wt_ok * (d ** 2)) / wsum)
                # Coverage guard: need decent in-frame weight
                if n_ok < 25:
                    continue
                if score < best[0]:
                    best = (score, cx0 + dx, cy0 + dy, s, rot0)

    return best[1], best[2], best[3], best[4]


def run(targets=None):
    ref_layers = CR.load_reference_layers()
    ov_dir = os.path.join(C.QA_DIR, "georef")
    os.makedirs(ov_dir, exist_ok=True)
    results = {}
    if os.path.exists(C.GEOREF_JSON):
        with open(C.GEOREF_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)

    keys = targets or list(FRAME_SPECS.keys())
    for key in keys:
        spec = FRAME_SPECS[key]
        s_name = spec.get("sheet", key)
        bin_img = cv2.imread(os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s_name}_bin.png"), cv2.IMREAD_GRAYSCALE)
        gray_img = cv2.imread(os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s_name}.png"), cv2.IMREAD_GRAYSCALE)
        h, w = bin_img.shape
        if s_name == "01":
            gray_img = np.where(gray_img < 248, np.clip(gray_img.astype(int) * 3 - 500, 0, 255), 255).astype(np.uint8)

        if "gcps" in spec:
            src = np.array([g[0] for g in spec["gcps"]], dtype=float)
            dst = np.array([g[1] for g in spec["gcps"]], dtype=float)
            A0, t0 = G.similarity_fit(src, dst, reflect_y=True)
            cx0, cy0, s0, rot0 = CR.matrix_to_params(A0, t0, w, h)
        else:
            cx0, cy0, rot0 = spec["cx"], spec["cy"], spec["rot_deg"]

        cx1, cy1, s1, r1 = coarse_search(bin_img, ref_layers, spec, cx0, cy0, rot0)
        A1, t1 = CR.params_to_matrix(cx1, cy1, s1, r1, w, h)

        # Fine Powell polish around coarse peak
        A, t, stats = CR.refine_chamfer(
            bin_img, A1, t1, ref_layers,
            weights=spec["weights"],
            cap_px=spec["cap_px"],
            step_m=spec["step_m"],
            exclude_boxes=spec.get("exclude"),
            max_shift_m=spec["search_m"] * 0.3,
            max_rot_deg=spec["rot_tol"],
            max_scale_frac=0.05,
        )
        results[key] = {"sheet": s_name, "w": w, "h": h, "A": A.tolist(), "t": t.tolist(), "stats": stats}
        print(f"{key:8s}: med={stats['median_px']:5.1f}px ({stats['median_m']:5.2f}m) p75={stats['p75_px']:5.1f}px s={stats['m_per_px']:.4f} rot={stats['rot_deg']:6.2f} shift={stats['shift_m']}")
        CR.render_overlay(
            gray_img, A, t, ref_layers,
            os.path.join(ov_dir, f"ov_{key}.png"),
            title=f"{key} med={stats['median_m']}m rot={stats['rot_deg']} s={stats['m_per_px']}",
        )

    with open(C.GEOREF_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Wrote", C.GEOREF_JSON)


if __name__ == "__main__":
    run(sys.argv[1:] if len(sys.argv) > 1 else None)
