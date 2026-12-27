"""Stage 1b: Detect the exact 16 sheet neatline rectangles on INDEX.pdf, transform
them to UTM 19N using index_georef.json, and register every MAP_1..MAP_16 scan
directly to INDEX.pdf (deskewing scanner rotation + scale + translation to sub-pixel
accuracy) so all 16 sheets form a seamless mosaic aligned with TIGER!

Outputs:
  * data/chester/work/sheet_georef.json
  * qa/chester/sheet_georef_mosaic.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from shapely.geometry import Polygon, LineString, MultiLineString, mapping
import config as C
import geo_utils as G


def detect_index_sheet_boxes(idx_img: np.ndarray) -> dict[str, list[float]]:
    """Measure exact pixel bounds [x0, y0, x1, y1] of each of the 16 non-overlapping
    sheet rectangles on INDEX.pdf."""
    ds = 4
    sm = cv2.resize(idx_img, (idx_img.shape[1] // ds, idx_img.shape[0] // ds), interpolation=cv2.INTER_AREA)
    dark = (sm < 100).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (140, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 140))
    h_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, vk)

    def refine_x(x_est: int, y0: int, y1: int) -> float:
        sl = v_lines[y0 // ds:y1 // ds, max(0, (x_est - 60) // ds):(x_est + 60) // ds]
        cols = sl.sum(axis=0)
        if cols.max() == 0:
            return float(x_est)
        xs = np.where(cols >= 0.7 * cols.max())[0]
        return float((max(0, (x_est - 60) // ds) + xs.mean()) * ds)

    def refine_y(y_est: int, x0: int, x1: int) -> float:
        sl = h_lines[max(0, (y_est - 60) // ds):(y_est + 60) // ds, x0 // ds:x1 // ds]
        rows = sl.sum(axis=1)
        if rows.max() == 0:
            return float(y_est)
        ys = np.where(rows >= 0.7 * rows.max())[0]
        return float((max(0, (y_est - 60) // ds) + ys.mean()) * ds)

    # Known column x-boundaries from morphological scan
    cx = [
        refine_x(912, 800, 6800),
        refine_x(3160, 800, 6800),
        refine_x(4660, 1050, 6050),
        refine_x(6152, 700, 4050),
        refine_x(7650, 500, 3700),
        refine_x(9150, 500, 1520),
    ]
    print("Refined column X:", [round(x, 1) for x in cx])

    # Column-wise horizontal boundaries
    c0y = [refine_y(y, int(cx[0]) + 50, int(cx[1]) - 50) for y in [816, 2316, 3816, 5320, 6828]]
    c1y = [refine_y(y, int(cx[1]) + 50, int(cx[2]) - 50) for y in [1066, 2068, 3068, 4070, 5074, 6074]]
    c2y = [refine_y(y, int(cx[2]) + 50, int(cx[3]) - 50) for y in [1066, 2068, 3068, 4070]]
    c3y = [refine_y(y, int(cx[3]) + 50, int(cx[4]) - 50) for y in [714, 1714, 2714, 3718]]
    c4y = [refine_y(y, int(cx[4]) + 50, int(cx[5]) - 50) for y in [504, 1506]]

    boxes = {}
    for i, s in enumerate(["1", "2", "3", "4"]):
        boxes[s] = [cx[0], c0y[i], cx[1], c0y[i + 1]]
    for i, s in enumerate(["5", "6", "7", "8", "9"]):
        boxes[s] = [cx[1], c1y[i], cx[2], c1y[i + 1]]
    for i, s in enumerate(["10", "11", "12"]):
        boxes[s] = [cx[2], c2y[i], cx[3], c2y[i + 1]]
    for i, s in enumerate(["13", "14", "15"]):
        boxes[s] = [cx[3], c3y[i], cx[4], c3y[i + 1]]
    boxes["16"] = [cx[4], c4y[0], cx[5], c4y[1]]

    for s in C.ALL_SHEETS:
        x0, y0, x1, y1 = boxes[s]
        print(f"  sheet {s:2s}: x={x0:6.1f}..{x1:6.1f} (w={x1-x0:6.1f})  y={y0:6.1f}..{y1:6.1f} (h={y1-y0:6.1f})")
    return boxes


def find_map_outer_border_angle_and_frame(im: np.ndarray) -> tuple[float, tuple[float, float, float, float]]:
    """Detect the scanner skew angle (deg) and approximate frame of the map viewport
    (excluding the right sidebar) using Hough lines on a downsampled binary image."""
    ds = 8
    H, W = im.shape
    sm = cv2.resize(im, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    edges = (sm < 180).astype(np.uint8) * 255
    # Look specifically for long straight vertical lines near x=9600..9950 (sidebar divider)
    # and near x=0..450 (left border), and horizontal lines near top/bottom!
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=250, minLineLength=400, maxLineGap=30)
    angles_v = []
    angles_h = []
    if lines is not None:
        for l in lines[:, 0, :]:
            x1, y1, x2, y2 = l
            dx, dy = x2 - x1, y2 - y1
            if abs(dy) > 3 * abs(dx):
                # Vertical line: angle relative to pure vertical (y down)
                ang = math.degrees(math.atan2(-dx, dy))  # positive => top leans right -> CCW skew
                angles_v.append((ang, math.hypot(dx, dy)))
            elif abs(dx) > 3 * abs(dy):
                ang = math.degrees(math.atan2(dy, dx))
                angles_h.append((ang, math.hypot(dx, dy)))
    all_a = angles_v + angles_h
    if not all_a:
        return 0.0, (200.0, 100.0, 9600.0, float(H - 100))
    # Weighted median angle
    all_a.sort(key=lambda t: t[0])
    tot = sum(w for _, w in all_a)
    acc = 0.0
    med_ang = 0.0
    for a, w in all_a:
        acc += w
        if acc >= 0.5 * tot:
            med_ang = a
            break
    # Keep within reasonable scanner skew [-4, 4]
    if abs(med_ang) > 4.0:
        med_ang = 0.0
    return med_ang, (200.0, 100.0, 9700.0, float(H - 100))


def detect_white_active_box(im: np.ndarray, theta_deg: float) -> tuple[float, float, float, float] | None:
    """In deskewed coordinates (rotate by -theta around center), the active map sheet
    is a pure white rectangle surrounded by stippled gray mask (mean intensity lower than white)!"""
    H, W = im.shape
    ds = 8
    sm = cv2.resize(im, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    h, w = sm.shape
    # Deskew small image
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), theta_deg, 1.0)
    rot = cv2.warpAffine(sm, M, (w, h), borderValue=255)
    # In the map area (0..w*0.89), stippled gray mask has mean ~210-235, pure white has ~250+
    # Actually detect the thick double outer neatline inside the rotated image directly!
    return None


def register_sheet_to_index(
    sheet: str,
    idx_img: np.ndarray,
    idx_box: list[float],
    im: np.ndarray,
    idx_m_per_px: float,
) -> dict:
    """Register MAP_<sheet> (10800x~7250) to INDEX box [ix0, iy0, ix1, iy1] by
    direct multi-scale image-edge / ECC / Chamfer matching!"""
    H, W = im.shape
    ix0, iy0, ix1, iy1 = idx_box
    iw = ix1 - ix0  # ~2248 for 1..4, ~1500 for 5..16
    ih = iy1 - iy0  # ~1500 for 1..4, ~1000 for 5..16

    # Nominal ground scale of sheet in m/px:
    # Maps 1..4 are 1"=600' -> 2.0 ft/px (ratio ~4.0 vs INDEX 8.0 ft/px)
    # Maps 5..16 are 1"=400' -> 1.3333 ft/px (ratio ~6.0 vs INDEX 8.0 ft/px)
    nom_ft_per_px = 2.0 if int(sheet) <= 4 else (400.0 / 300.0)
    nom_m_per_px = nom_ft_per_px * C.M_PER_FT
    # Ratio: map_px per idx_px
    ratio_nom = idx_m_per_px / nom_m_per_px  # ~4.0 for 1..4, ~6.0 for 5..16

    # Crop INDEX with generous margin around the sheet box
    pad_idx = 220
    cx0 = max(0, int(round(ix0 - pad_idx)))
    cy0 = max(0, int(round(iy0 - pad_idx)))
    cx1 = min(idx_img.shape[1], int(round(ix1 + pad_idx)))
    cy1 = min(idx_img.shape[0], int(round(iy1 + pad_idx)))
    idx_crop = idx_img[cy0:cy1, cx0:cx1]

    # Mask out the thick sheet-box lines from idx_crop AND downsample MAP to INDEX resolution!
    # At INDEX resolution (~2.438 m/px), the entire MAP_k viewport is iw x ih px (~1500x1000 or 2248x1500)!
    # Downsample by ds_idx=2 so matching runs in milliseconds on ~750x500!
    ds_i = 2
    idx_sm = cv2.resize(idx_crop, (idx_crop.shape[1] // ds_i, idx_crop.shape[0] // ds_i), interpolation=cv2.INTER_AREA)
    # Create clean binary ink of idx_sm without the thick box borders
    idx_ink = (idx_sm < 215).astype(np.uint8)
    # Remove strictly horizontal/vertical long lines (sheet box borders!)
    bh_m = cv2.morphologyEx(idx_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (120, 1)))
    bv_m = cv2.morphologyEx(idx_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 120)))
    idx_ink_nobox = idx_ink & (~cv2.dilate(bh_m | bv_m, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))))

    # Also build MAP ink scaled to match idx_sm (scale = 1 / (ratio_nom * ds_i))
    # First crop off the right sidebar (~x > 9550) so sidebar text doesn't pollute matching
    # Detect vertical skew angle directly from Hough lines on MAP
    skew_deg, _ = find_map_outer_border_angle_and_frame(im)

    # Mask out stippled gray outside active sheet? Wait: stippled gray has pixel density ~0.12
    # while drawn lines are thick dark strokes! Downsampling with INTER_AREA turns stipple into ~225
    # and drawn lines into < 190!
    map_area = im[:, :9650]
    sc_m = 1.0 / (ratio_nom * ds_i)
    m_sm = cv2.resize(map_area, (int(round(map_area.shape[1] * sc_m)), int(round(map_area.shape[0] * sc_m))), interpolation=cv2.INTER_AREA)
    # Adaptive / high-contrast ink: suppress light uniform stipple (~215-245) while keeping black lines (< 195)
    # Measure 90th-percentile vs stipple median: use Gaussian background subtraction or simple threshold < 195!
    # Also remove very thick border lines inside m_sm so they don't match wrong lines
    m_ink = (m_sm < 195).astype(np.uint8)
    # Keep only interior of m_sm (avoid outer border noise)
    m_ink[:20, :] = 0
    m_ink[-20:, :] = 0
    m_ink[:, :20] = 0
    m_ink[:, -20:] = 0

    # Use normalized cross-correlation (TM_CCOEFF_NORMED) with blurred ink masks across candidate angles!
    # Actually blur both binary ink masks (sigma=2) for smooth basin of attraction!
    # Wait: compute template from INDEX sheet interior (excluding the border box itself)!
    bx0 = int(round((ix0 - cx0) / ds_i)) + 15
    by0 = int(round((iy0 - cy0) / ds_i)) + 15
    bx1 = int(round((ix1 - cx0) / ds_i)) - 15
    by1 = int(round((iy1 - cy0) / ds_i)) - 15
    tpl_raw = idx_ink_nobox[by0:by1, bx0:bx1].astype(np.float32)
    tpl_blur = cv2.GaussianBlur(tpl_raw, (0, 0), 2.0)

    # First check if tpl has enough ink (Map 15 is nearly empty except the Penobscot River corner!)
    m_blur_base = cv2.GaussianBlur(m_ink.astype(np.float32), (0, 0), 2.0)

    # Sweep angle around skew_deg +/- 2.0 deg using matchTemplate (template = INDEX sheet interior, image = MAP)!
    # Wait: INDEX sheet interior (iw/2 x ih/2) fits INSIDE m_sm (9650/(ratio*2) x 7250/(ratio*2))!
    # Check sizes!
    #   Maps 5..16: tpl ~ 720 x 470, m_sm ~ 804 x 604 -> plenty of room to slide!
    #   Maps 1..4:  tpl ~ 1094 x 720, m_sm ~ 1206 x 906 -> plenty of room to slide!
    best_score = -1.0
    best_ang = skew_deg
    best_loc = (0, 0)
    mh, mw = m_blur_base.shape
    th, tw = tpl_blur.shape
    if th >= mh or tw >= mw:
        # Pad m_blur_base slightly if tight
        pad_p = 80
        m_pad = np.pad(m_blur_base, ((pad_p, pad_p), (pad_p, pad_p)))
    else:
        pad_p = 0
        m_pad = m_blur_base

    # Coarse angle sweep: -1.5..1.5 around skew_deg
    # Note: rotating m_sm by +a (CCW) undoes a -a skew
    def try_match(ang_deg: float, sc_mul: float = 1.0):
        # Map rotated by ang_deg CCW + scaled by sc_mul to match INDEX
        M = cv2.getRotationMatrix2D((m_pad.shape[1] / 2.0, m_pad.shape[0] / 2.0), ang_deg, sc_mul)
        rot = cv2.warpAffine(m_pad, M, (m_pad.shape[1], m_pad.shape[0]), borderValue=0.0)
        if tpl_blur.shape[0] >= rot.shape[0] or tpl_blur.shape[1] >= rot.shape[1]:
            return -1.0, (0, 0)
        res = cv2.matchTemplate(rot, tpl_blur, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        return float(max_v), max_loc

    ang_cands = np.linspace(skew_deg - 1.5, skew_deg + 1.5, 13)
    for a in ang_cands:
        v, loc = try_match(float(a), 1.0)
        if v > best_score:
            best_score, best_ang, best_loc = v, float(a), loc

    # Fine angle + scale refinement!
    best2 = (best_score, best_ang, 1.0, best_loc)
    for a in np.linspace(best_ang - 0.35, best_ang + 0.35, 9):
        for smul in np.linspace(0.985, 1.015, 7):
            v, loc = try_match(float(a), float(smul))
            if v > best2[0]:
                best2 = (v, float(a), float(smul), loc)

    score_f, ang_f, smul_f, (lx, ly) = best2

    # Compose exact 3x3 homography: map_full_px -> idx_full_px!
    # Step 1: map_full_px -> m_sm (scale sc_m)
    S1 = np.array([[sc_m, 0, 0], [0, sc_m, 0], [0, 0, 1]], dtype=np.float64)
    # Step 2: pad
    P1 = np.array([[1, 0, pad_p], [0, 1, pad_p], [0, 0, 1]], dtype=np.float64)
    # Step 3: rotate+scale around center of m_pad -> rot
    M_rot = cv2.getRotationMatrix2D((m_pad.shape[1] / 2.0, m_pad.shape[0] / 2.0), ang_f, smul_f)
    R1 = np.vstack([M_rot, [0, 0, 1]])
    # Step 4: rot pixel (lx, ly) corresponds to idx_sm pixel (bx0, by0)
    #   idx_full = (rot - [lx, ly] + [bx0, by0]) * ds_i + [cx0, cy0]
    T1 = np.array([
        [ds_i, 0, (bx0 - lx) * ds_i + cx0],
        [0, ds_i, (by0 - ly) * ds_i + cy0],
        [0, 0, 1],
    ], dtype=np.float64)

    H_map_to_idx = T1 @ R1 @ P1 @ S1

    # Sub-pixel polish using cv2.findTransformECC on blurred ink with H_map_to_idx as init!
    # Map rot -> tpl coordinate system directly
    try:
        # Warp m_blur_base directly onto idx_crop frame at ds_i
        # H_map_to_idxsm_crop maps m_sm (no pad) to idx_sm
        S1_inv = np.linalg.inv(S1)
        C_inv = np.array([[1.0 / ds_i, 0, -cx0 / ds_i], [0, 1.0 / ds_i, -cy0 / ds_i], [0, 0, 1]])
        # Warp idx_sm -> m_sm directly (2x3)
        M_idxsm_to_msm = np.linalg.inv(C_inv @ H_map_to_idx @ S1_inv)[:2, :].astype(np.float32)
        # Mask strictly inside sheet box in idx_sm
        tpl_mask = np.zeros_like(idx_sm, dtype=np.uint8)
        tpl_mask[by0:by1, bx0:bx1] = 255
        idx_f = cv2.GaussianBlur(idx_ink_nobox.astype(np.float32), (0, 0), 1.5)
        m_f = cv2.GaussianBlur(m_ink.astype(np.float32), (0, 0), 1.5)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
        cc, M_ecc = cv2.findTransformECC(
            idx_f, m_f, M_idxsm_to_msm, cv2.MOTION_AFFINE, criteria, inputMask=tpl_mask, gaussFiltSize=3
        )
        if cc > score_f - 0.02 and cc > 0.25:
            # Verify ECC didn't distort scale wildly
            M_e3 = np.vstack([M_ecc.astype(np.float64), [0, 0, 1]])
            H_cand = np.linalg.inv(C_inv) @ np.linalg.inv(M_e3) @ S1
            # Check determinant vs nominal
            det_ratio = abs(np.linalg.det(H_cand[:2, :2])) / (sc_m * ds_i) ** 2
            if 0.94 <= det_ratio <= 1.06:
                H_map_to_idx = H_cand
                score_f = float(cc)
                ecc_used = True
            else:
                ecc_used = False
        else:
            ecc_used = False
    except Exception:
        ecc_used = False

    # Compute effective scale & rotation in map_to_idx
    sx = math.hypot(H_map_to_idx[0, 0], H_map_to_idx[1, 0])
    sy = math.hypot(H_map_to_idx[0, 1], H_map_to_idx[1, 1])
    rot_deg = math.degrees(math.atan2(H_map_to_idx[1, 0], H_map_to_idx[0, 0]))
    eff_m_per_px = 0.5 * (sx + sy) * idx_m_per_px

    # Also compute the exact sheet box polygon in MAP pixels (using inv(H_map_to_idx))!
    H_idx_to_map = np.linalg.inv(H_map_to_idx)
    corners_idx = np.array([
        [ix0, iy0, 1.0],
        [ix1, iy0, 1.0],
        [ix1, iy1, 1.0],
        [ix0, iy1, 1.0],
    ])
    corners_map = (corners_idx @ H_idx_to_map.T)[:, :2]

    print(
        f"MAP_{sheet:2s}: score={score_f:.3f} (ecc={str(ecc_used):5s}) skew_hough={skew_deg:+.2f} "
        f"rot={rot_deg:+.3f} deg  scale={eff_m_per_px:.4f} m/px ({eff_m_per_px/C.M_PER_FT:.3f} ft/px, nom {nom_ft_per_px:.3f}) "
        f"aniso={sx/sy:.4f}  corners_x={corners_map[:,0].min():.0f}..{corners_map[:,0].max():.0f} "
        f"y={corners_map[:,1].min():.0f}..{corners_map[:,1].max():.0f}",
        flush=True,
    )
    return {
        "sheet": sheet,
        "image_wh": [W, H],
        "idx_box": idx_box,
        "map_to_idx_3x3": H_map_to_idx.tolist(),
        "idx_to_map_3x3": H_idx_to_map.tolist(),
        "corners_map_px": corners_map.tolist(),
        "match_score": round(score_f, 4),
        "ecc_used": ecc_used,
        "rot_deg": round(rot_deg, 4),
        "eff_m_per_px": round(eff_m_per_px, 6),
        "eff_ft_per_px": round(eff_m_per_px / C.M_PER_FT, 5),
        "nom_ft_per_px": round(nom_ft_per_px, 5),
    }


def main():
    C.ensure_dirs()
    idx_geo = json.load(open(os.path.join(C.WORK_DIR, "index_georef.json")))
    M_idx_to_utm = np.array(idx_geo["idx_to_utm_3x3"], dtype=np.float64)
    M_utm_to_idx = np.array(idx_geo["utm_to_idx_3x3"], dtype=np.float64)
    idx_m_per_px = 0.5 * (idx_geo["sx_m_per_px"] + idx_geo["sy_m_per_px"])

    idx_img = cv2.imread(C.image_path("index"), cv2.IMREAD_GRAYSCALE)
    boxes = detect_index_sheet_boxes(idx_img)

    out = {"index_m_per_px": idx_m_per_px, "sheets": {}}
    # Build a full mosaic check canvas in INDEX coordinates (downsampled 4x -> 2700x1812)
    ds_m = 4
    mw, mh = idx_img.shape[1] // ds_m, idx_img.shape[0] // ds_m
    mosaic = np.full((mh, mw), 255, dtype=np.uint8)

    for s in C.ALL_SHEETS:
        im = cv2.imread(C.image_path(s), cv2.IMREAD_GRAYSCALE)
        info = register_sheet_to_index(s, idx_img, boxes[s], im, idx_m_per_px)
        H_m2i = np.array(info["map_to_idx_3x3"], dtype=np.float64)
        H_m2u = M_idx_to_utm @ H_m2i
        H_u2m = np.linalg.inv(H_m2u)
        info["map_to_utm_3x3"] = H_m2u.tolist()
        info["utm_to_map_3x3"] = H_u2m.tolist()

        # Sheet clip polygon in UTM 19N
        ix0, iy0, ix1, iy1 = boxes[s]
        c_idx = np.array([[ix0, iy0, 1], [ix1, iy0, 1], [ix1, iy1, 1], [ix0, iy1, 1]])
        c_utm = (c_idx @ M_idx_to_utm.T)[:, :2]
        info["sheet_poly_utm"] = mapping(Polygon(c_utm))
        out["sheets"][s] = info

        # Paint warped sheet interior onto mosaic canvas for visual verification!
        S_ds = np.array([[1.0 / ds_m, 0, 0], [0, 1.0 / ds_m, 0], [0, 0, 1]], dtype=np.float64)
        warped = cv2.warpAffine(im, (S_ds @ H_m2i)[:2, :], (mw, mh), borderValue=255)
        mask = np.zeros((mh, mw), dtype=np.uint8)
        cv2.rectangle(mask, (int(ix0 / ds_m), int(iy0 / ds_m)), (int(ix1 / ds_m), int(iy1 / ds_m)), 1, -1)
        mosaic[mask > 0] = np.minimum(mosaic[mask > 0], warped[mask > 0])

    with open(os.path.join(C.WORK_DIR, "sheet_georef.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Overlay TIGER boundary (red) and roads (blue) on the 16-sheet stitched mosaic!
    vis = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)
    cousub = G.load_cousub_utm()
    roads = [g for _, g in G.load_edges_utm("road")]
    for g in roads:
        parts = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if isinstance(g, LineString) else [])
        for p in parts:
            c = np.asarray(p.coords, dtype=np.float64)
            if len(c) < 2: continue
            px = (np.column_stack([c, np.ones(len(c))]) @ M_utm_to_idx.T)[:, :2] / ds_m
            cv2.polylines(vis, [np.round(px).astype(np.int32)], False, (255, 80, 0), 1)
    c_b = np.asarray(cousub.exterior.coords, dtype=np.float64)
    px_b = (np.column_stack([c_b, np.ones(len(c_b))]) @ M_utm_to_idx.T)[:, :2] / ds_m
    cv2.polylines(vis, [np.round(px_b).astype(np.int32)], True, (0, 0, 220), 2)
    for s in C.ALL_SHEETS:
        ix0, iy0, ix1, iy1 = boxes[s]
        cv2.rectangle(vis, (int(ix0/ds_m), int(iy0/ds_m)), (int(ix1/ds_m), int(iy1/ds_m)), (0, 140, 0), 1)
        cv2.putText(vis, s, (int(ix0/ds_m)+10, int(iy0/ds_m)+30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 0), 2)

    out_qa = os.path.join(C.QA_DIR, "sheet_georef_mosaic.png")
    cv2.imwrite(out_qa, vis)
    print(f"Saved {out_qa}")


if __name__ == "__main__":
    main()
