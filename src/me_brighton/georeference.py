"""Fit affine georeferencing transforms for Brighton Plantation maps 1-4 and insets."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import shape
import config as C
import geo_utils as G


def fit_affine(gcps: list[tuple[str, tuple[float, float], tuple[float, float]]]):
    """Fit least-squares affine: [X, Y] = A @ [u, v, 1]. Returns (M_2x3, residuals_list, rmse_m)."""
    src = np.array([g[1] for g in gcps], dtype=np.float64)
    dst = np.array([g[2] for g in gcps], dtype=np.float64)
    ones = np.ones((len(gcps), 1), dtype=np.float64)
    X = np.hstack([src, ones])
    coef, _, _, _ = np.linalg.lstsq(X, dst, rcond=None)  # 3x2
    M = coef.T  # 2x3
    pred = (X @ coef)
    errs = np.hypot(pred[:, 0] - dst[:, 0], pred[:, 1] - dst[:, 1])
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    res = [
        {"name": gcps[i][0], "px": list(gcps[i][1]), "utm": list(gcps[i][2]),
         "err_m": round(float(errs[i]), 2), "dx_m": round(float(pred[i, 0] - dst[i, 0]), 2),
         "dy_m": round(float(pred[i, 1] - dst[i, 1]), 2)}
        for i in range(len(gcps))
    ]
    # Also report scale (ft/px) and rotation (deg)
    sx = np.hypot(M[0, 0], M[1, 0])
    sy = np.hypot(M[0, 1], M[1, 1])
    rot = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    meta = {
        "matrix": M.tolist(),
        "rmse_m": round(rmse, 2),
        "max_err_m": round(float(np.max(errs)), 2),
        "scale_x_m_per_px": round(float(sx), 5),
        "scale_y_m_per_px": round(float(sy), 5),
        "scale_x_ft_per_in_300dpi": round(float(sx / C.M_PER_FT * 300.0), 1),
        "scale_y_ft_per_in_300dpi": round(float(sy / C.M_PER_FT * 300.0), 1),
        "rotation_deg": round(float(rot), 3),
        "gcps": res,
    }
    return M, meta


def apply_affine(M: np.ndarray, u: float, v: float) -> tuple[float, float]:
    return (float(M[0, 0] * u + M[0, 1] * v + M[0, 2]),
            float(M[1, 0] * u + M[1, 1] * v + M[1, 2]))


def inv_affine(M: np.ndarray) -> np.ndarray:
    A = M[:, :2]
    b = M[:, 2:3]
    Ai = np.linalg.inv(A)
    return np.hstack([Ai, -Ai @ b])


def fit_similarity(gcps):
    """Fit 4-DOF similarity transform [X, Y] = s*R*[u, v] + t."""
    src = np.array([g[1] for g in gcps], dtype=np.float64)
    dst = np.array([g[2] for g in gcps], dtype=np.float64)
    n = len(gcps)
    # Build linear system for [a, -b, tx; b, a, ty]
    A = np.zeros((2 * n, 4))
    y = np.zeros(2 * n)
    for i in range(n):
        u, v = src[i]
        A[2 * i] = [u, -v, 1, 0]
        A[2 * i + 1] = [v, u, 0, 1]
        y[2 * i] = dst[i, 0]
        y[2 * i + 1] = dst[i, 1]
    a, b, tx, ty = np.linalg.lstsq(A, y, rcond=None)[0]
    M = np.array([[a, -b, tx], [b, a, ty]])
    pred = src @ M[:, :2].T + M[:, 2]
    errs = np.hypot(pred[:, 0] - dst[:, 0], pred[:, 1] - dst[:, 1])
    return M, float(np.sqrt(np.mean(errs ** 2)))


def build_transforms() -> dict:
    # Exact TIGER boundary corners & road intersections (EPSG:26919)
    NW = (439161.8, 4992444.3)
    NE = (449194.2, 4994408.9)
    SE = (451067.8, 4984354.9)
    SW = (440853.3, 4982539.9)
    NOTCH_TL = (441403.0, 4983505.9)
    NOTCH_TR = (442402.2, 4983657.4)
    NOTCH_BL = (441528.4, 4982662.0)
    NOTCH_BR = (442525.1, 4982825.5)
    R151_N = (444973.3, 4993591.8)
    R151_S = (446127.6, 4983454.2)
    R151_R154 = (445186.7, 4988414.7)
    R154_E = (450328.9, 4988358.4)
    SOLON_BR = (446070.3, 4984223.9)
    NORTH_S = (443032.1, 4982914.1)
    BACK_E = (449978.0, 4990246.2)
    WH_R154 = (448619.4, 4987799.3)
    WH_E = (450571.2, 4987057.4)
    WYMAN_C = (443318.0, 4985885.4)
    SMITH_C = (444032.3, 4990161.4)
    TROUT_C = (447431.6, 4987810.9)
    PRENTISS_C = (445499.6, 4986218.7)

    transforms = {}

    # 1. MAP 1 main frame (1" = 2540 ft)
    gcps_1 = [
        ("NW", (1494, 2285), NW),
        ("NE", (5294, 2219), NE),
        ("SE", (5365, 6087), SE),
        ("SW", (1492, 6084), SW),
        ("R151_S", (3462, 6086), R151_S),
        ("R151_R154", (3420, 4050), R151_R154),
        ("R154_E", (5346, 4520), R154_E),
    ]
    M1, meta1 = fit_affine(gcps_1)
    transforms["1_main"] = meta1

    # Map 1 SEE INSERT box (main frame) -> 5-1..5-4-1 right inset
    # Main frame box: TL(3415,2872), TR(3795,2872), BR(3795,3175), BL(3415,3175)
    # Right inset parcel block: TL(7148,2118), TR(8540,2095), BR(8500,3545), BL(7062,3495)
    # Better yet: use exact scale 1"=600' checked against deeded 2768.9' x 315/313/600' dimensions!
    # Anchor inset bottom-left to SEE INSERT bottom-left on Map 1 (in UTM)
    box_tl = apply_affine(M1, 3415, 2872)
    box_tr = apply_affine(M1, 3795, 2872)
    box_br = apply_affine(M1, 3795, 3175)
    box_bl = apply_affine(M1, 3415, 3175)
    gcps_1_ins5 = [
        ("TL", (7148, 2118), box_tl),
        ("TR", (8540, 2095), box_tr),
        ("BR", (8500, 3545), box_br),
        ("BL", (7062, 3495), box_bl),
    ]
    _, meta_ins5 = fit_affine(gcps_1_ins5)
    transforms["1_inset5"] = meta_ins5

    # Map 1 ABOVE box (Lot 7/7-1/7-1-1/8/8-1): main frame x=[4535..4940], y=[2520..2735]
    # Top inset: TL(3770,1045), TR(5100,1010), BR(5095,1650), BL(3765,1635)
    # (Bottom wavy shoreline of 7 matches bottom of ABOVE box!)
    a_tl = apply_affine(M1, 4535, 2520)
    a_tr = apply_affine(M1, 4938, 2520)
    a_br = apply_affine(M1, 4938, 2735)
    a_bl = apply_affine(M1, 4535, 2735)
    gcps_1_ins7 = [
        ("TL", (3770, 1045), a_tl),
        ("TR", (5100, 1010), a_tr),
        ("BR", (5095, 1650), a_br),
        ("BL", (3765, 1635), a_bl),
    ]
    _, meta_ins7 = fit_affine(gcps_1_ins7)
    transforms["1_inset7"] = meta_ins7

    # Map 1 Smith Pond inset (lots 13, 14, 15) -> dashed rectangle on Smith Pond (2980..3125, 3180..3335)
    sp_tl = apply_affine(M1, 2980, 3180)
    sp_tr = apply_affine(M1, 3125, 3180)
    sp_br = apply_affine(M1, 3125, 3335)
    sp_bl = apply_affine(M1, 2980, 3335)
    gcps_1_ins13 = [
        ("TL", (2520, 3130), sp_tl),
        ("TR", (2860, 3130), sp_tr),
        ("BR", (2860, 3980), sp_br),
        ("BL", (2520, 3980), sp_bl),
    ]
    _, meta_ins13 = fit_affine(gcps_1_ins13)
    transforms["1_inset13"] = meta_ins13

    # 2. MAP 2 (SW quadrant, 1" = 660 ft)
    gcps_2 = [
        ("SW", (1125, 6940), SW),
        ("NOTCH_TL", (2227, 5633), NOTCH_TL),
        ("NOTCH_TR", (3700, 5642), NOTCH_TR),
        ("NOTCH_BL", (2230, 6943), NOTCH_BL),
        ("NOTCH_BR", (3698, 6947), NOTCH_BR),
        ("BRRD_S", (8946, 6956), R151_S),
        ("WYMAN_C", (5535, 2530), WYMAN_C),
        ("PRENTISS_C", (8890, 2660), PRENTISS_C),
    ]
    M2, meta2 = fit_affine(gcps_2)
    transforms["2"] = meta2

    # Compute exact tie point for Solon x BrRd from Map 2? Wait: use TIGER R151_S + SE + tie points for Map 3!
    # Check Map 2 -> UTM of Solon x BrRd
    solon_br_from_m2 = apply_affine(M2, 9108, 5672)
    print(f"Solon x BrRd: TIGER={SOLON_BR}, M2_proj={tuple(round(v,1) for v in solon_br_from_m2)}")

    # 3. MAP 3 (SE quadrant, 1" = 660 ft)
    # Use corner/edge + Solon/BrRd + White House x E + White House x Main + nominal scale check!
    gcps_3 = [
        ("BRRD_S", (1345, 6952), R151_S),
        ("SE", (8777, 6977), SE),
        ("SOLON_BR", (1505, 5715), solon_br_from_m2),
        ("MAIN_E", (8920, 1180), R154_E),
        ("WH_E", (8875, 2980), WH_E),
        ("WH_R154", (6550, 1525), WH_R154),
    ]
    M3, meta3 = fit_affine(gcps_3)
    transforms["3"] = meta3

    # Also test exact 4-DOF similarity from SW/SE/BrRd/Solon to compare!
    M3_sim, rmse3_sim = fit_similarity(gcps_3[:3])
    print(f"M3 similarity (3 pts) RMSE={rmse3_sim:.1f}m scale={np.hypot(M3_sim[0,0], M3_sim[1,0])/C.M_PER_FT*300:.1f} ft/in")

    # Shared tie points from Map 3 to Map 4 (using M3):
    p_4th_main = apply_affine(M3, 4178, 1300)
    p_wh_main = apply_affine(M3, 6550, 1525)
    p_main_e = apply_affine(M3, 8920, 1180)
    print(f"4thJ x Main (from M3): {tuple(round(v,1) for v in p_4th_main)}")

    # 4. MAP 4 (Central-East, 1" = 660 ft)
    # Look at Map 4: Main St runs from Jct 151/Main (3050,4770) -> 4thJ (5642,6518) -> WH (7600,6425) -> E line (10390,6075)!
    # Note: y=6075 on M4 matches R154_E (y=4988358) -> y=3260 is Back Rd crossing E (4990246)!
    # Actually use Jct 151/Main, Trout Pond, 4thJ x Main, WH x Main, Main x E, Back x E (y=3400 dashed rd at NE?)
    gcps_4 = [
        ("JCT_151_MAIN", (3050, 4770), R151_R154),
        ("4TH_MAIN", (5642, 6518), p_4th_main),
        ("TROUT_C", (6033, 6100), TROUT_C),
        ("WH_MAIN", (7600, 6425), WH_R154),
        ("MAIN_E", (10390, 6075), R154_E),
    ]
    M4, meta4 = fit_affine(gcps_4)
    transforms["4"] = meta4

    # Map 4 Village Inset (lots 1-10) -> hatched ABOVE triangle on Map 4!
    # Inset bottom edge along Back Rd/Kingsbury/Main St, top at Lot 1
    # Map 4 triangle corners: top-apex (2960, 4415), left-base (2930, 4780), right-top (3270, 4425)
    # Inset frame: Route 151/Mayfield junction at (1040, 2900), Kingsbury/Back jct at (2400, 3000), top apex at (1670, 680)
    # Actually place inset proportionally by scale! First use 3 triangle corners to see overlay!
    tri_tl = apply_affine(M4, 2960, 4415)
    tri_tr = apply_affine(M4, 3260, 4415)
    tri_bl = apply_affine(M4, 2960, 4780)
    tri_br = apply_affine(M4, 3150, 4780)
    gcps_4_vil = [
        ("TL", (1660, 690), tri_tl),
        ("TR", (3730, 680), tri_tr),
        ("BL", (1060, 3120), tri_bl),
        ("BR", (2450, 3020), tri_br),
    ]
    _, meta_4vil = fit_affine(gcps_4_vil)
    transforms["4_village"] = meta_4vil

    return transforms


def render_overlay(sheet_key: str, img_path: str, meta: dict, out_path: str, downsample: int = 8):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    small = img[::downsample, ::downsample]
    rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    # Lighten black ink slightly so overlays pop
    M = np.array(meta["matrix"], dtype=np.float64)
    Mi = inv_affine(M)

    def utm_to_px(x, y):
        u = (Mi[0, 0] * x + Mi[0, 1] * y + Mi[0, 2]) / downsample
        v = (Mi[1, 0] * x + Mi[1, 1] * y + Mi[1, 2]) / downsample
        return int(round(u)), int(round(v))

    def draw_geom(g, color, thickness=2, fill=False):
        if g.is_empty:
            return
        if g.geom_type == "Polygon":
            pts = np.array([utm_to_px(x, y) for x, y in g.exterior.coords], dtype=np.int32)
            if fill:
                ov = rgb.copy()
                cv2.fillPoly(ov, [pts], color)
                cv2.addWeighted(ov, 0.25, rgb, 0.75, 0, rgb)
            cv2.polylines(rgb, [pts], True, color, thickness)
        elif g.geom_type == "LineString":
            pts = np.array([utm_to_px(x, y) for x, y in g.coords], dtype=np.int32)
            cv2.polylines(rgb, [pts], False, color, thickness)
        elif hasattr(g, "geoms"):
            for s in g.geoms:
                draw_geom(s, color, thickness, fill)

    water = G.load_overture_water_work()
    for _, wg in water:
        draw_geom(wg, (255, 160, 0), 1, fill=True)

    edges = G.load_tiger_edges_work()
    for props, eg in edges:
        if props.get("roadflg") == "Y":
            fn = props.get("fullname") or ""
            if any(k in fn for k in ("151", "154", "Brighton", "Mayfield", "Main St")):
                draw_geom(eg, (0, 0, 255), 2)
            elif fn in ("Solon Rd", "Back Rd", "Kingsbury Rd", "North Rd", "Bean Corner Rd", "White House Hill Rd"):
                draw_geom(eg, (0, 140, 255), 2)
            else:
                draw_geom(eg, (150, 150, 255), 1)

    bnd = G.load_boundary_work()
    draw_geom(bnd.boundary, (0, 200, 0), 3)

    for gcp in meta["gcps"]:
        px = (int(round(gcp["px"][0] / downsample)), int(round(gcp["px"][1] / downsample)))
        cv2.circle(rgb, px, 7, (255, 0, 255), -1)
        cv2.putText(rgb, f"{gcp['name']}({gcp['err_m']:.0f}m)", (px[0]+8, px[1]-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 0, 180), 1)

    cv2.putText(rgb, f"{sheet_key}  RMSE={meta['rmse_m']}m  max={meta['max_err_m']}m  rot={meta['rotation_deg']}deg  scale={meta['scale_x_ft_per_in_300dpi']}/{meta['scale_y_ft_per_in_300dpi']} ft/in",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(rgb, f"{sheet_key}  RMSE={meta['rmse_m']}m  max={meta['max_err_m']}m  rot={meta['rotation_deg']}deg  scale={meta['scale_x_ft_per_in_300dpi']}/{meta['scale_y_ft_per_in_300dpi']} ft/in",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)
    cv2.imwrite(out_path, rgb)


def main():
    C.ensure_dirs()
    transforms = build_transforms()
    out_json = os.path.join(C.WORK_DIR, "transforms.json")
    with open(out_json, "w") as f:
        json.dump(transforms, f, indent=2)
    for k, meta in transforms.items():
        print(f"=== {k}: RMSE={meta['rmse_m']}m max={meta['max_err_m']}m rot={meta['rotation_deg']}° "
              f"scale={meta['scale_x_ft_per_in_300dpi']}/{meta['scale_y_ft_per_in_300dpi']} ft/in ===")
        for g in meta["gcps"]:
            print(f"  {g['name']:14s} err={g['err_m']:6.1f}m  (dx={g['dx_m']:+6.1f}, dy={g['dy_m']:+6.1f})")

    render_overlay("1_main", C.native_image_path("1"), transforms["1_main"], f"{C.QA_DIR}/georef_map1.png")
    render_overlay("2", C.native_image_path("2"), transforms["2"], f"{C.QA_DIR}/georef_map2.png")
    render_overlay("3", C.native_image_path("3"), transforms["3"], f"{C.QA_DIR}/georef_map3.png")
    render_overlay("4", C.native_image_path("4"), transforms["4"], f"{C.QA_DIR}/georef_map4.png")
    print("Saved georef_map1..4.png")


if __name__ == "__main__":
    main()
