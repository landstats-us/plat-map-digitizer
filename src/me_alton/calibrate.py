"""Stage 1: Detect outer frame borders, deskew/rectify all 8 Alton tax-map sheets,
detect inner bottom neatline (above title block), and save calibration.json + QA overlay.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C

DESKEW_DIR = os.path.join(C.WORK_DIR, "deskewed")
CAL_JSON = os.path.join(C.WORK_DIR, "calibration.json")


def _fit_edge_line(ink_small: np.ndarray, side: str, scale: int) -> tuple[float, float, float]:
    """Find the dominant long straight border line along top/bottom/left/right edge.
    Returns (a, b, c) normalized line ax + by + c = 0 in FULL-res coordinates.
    """
    H, W = ink_small.shape
    # Restrict search band to outer 22% of sheet (left/right/top/bottom)
    band = np.zeros_like(ink_small)
    if side == "top":
        band[:int(0.18 * H), :] = ink_small[:int(0.18 * H), :]
    elif side == "bottom":
        band[int(0.82 * H):, :] = ink_small[int(0.82 * H):, :]
    elif side == "left":
        band[:, :int(0.24 * W)] = ink_small[:, :int(0.24 * W)]
    elif side == "right":
        band[:, int(0.76 * W):] = ink_small[:, int(0.76 * W):]

    # Use probabilistic Hough with low angle tolerance to get all border segments
    lines = cv2.HoughLinesP(band, 1, np.pi / 3600, threshold=250, minLineLength=int(0.22 * (W if side in ("top", "bottom") else H)), maxLineGap=40)
    cands = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            dx, dy = x2 - x1, y2 - y1
            L = float(np.hypot(dx, dy))
            ang = float(np.degrees(np.arctan2(dy, dx)))
            if side in ("top", "bottom") and abs(ang) < 4.0:
                pos = 0.5 * (y1 + y2)
                cands.append((L, pos, ang, x1, y1, x2, y2))
            elif side in ("left", "right") and abs(abs(ang) - 90.0) < 4.0:
                pos = 0.5 * (x1 + x2)
                cands.append((L, pos, ang, x1, y1, x2, y2))

    if not cands:
        raise RuntimeError(f"Could not find {side} frame border line")

    # Prefer the OUTERMOST long line (outer frame border!)
    if side == "top":
        # Must be near top of frame (ignore tiny artifacts); take longest among top-half clusters
        cands.sort(key=lambda t: (-t[0], t[1]))
        max_len = cands[0][0]
        good = [t for t in cands if t[0] >= 0.45 * max_len]
        chosen = min(good, key=lambda t: t[1])
    elif side == "bottom":
        cands.sort(key=lambda t: (-t[0], -t[1]))
        max_len = cands[0][0]
        good = [t for t in cands if t[0] >= 0.45 * max_len]
        chosen = max(good, key=lambda t: t[1])
    elif side == "left":
        cands.sort(key=lambda t: (-t[0], t[1]))
        max_len = cands[0][0]
        good = [t for t in cands if t[0] >= 0.45 * max_len]
        chosen = min(good, key=lambda t: t[1])
    else:  # right
        cands.sort(key=lambda t: (-t[0], -t[1]))
        max_len = cands[0][0]
        good = [t for t in cands if t[0] >= 0.45 * max_len]
        chosen = max(good, key=lambda t: t[1])

    # Refine by collecting all ink pixels within 3 px of the chosen segment, then SVD/median fit
    _, _, _, x1, y1, x2, y2 = chosen
    vx, vy = float(x2 - x1), float(y2 - y1)
    nrm = np.hypot(vx, vy)
    # Normal vector (nx, ny)
    nx, ny = -vy / nrm, vx / nrm
    c0 = -(nx * x1 + ny * y1)
    # Refine on ALL segments near this line (within 4 px normal and 1.2 deg angle)
    ys, xs = np.where(band > 0)
    dists = np.abs(nx * xs + ny * ys + c0)
    inliers = dists <= 3.0
    if inliers.sum() >= 50:
        pts = np.column_stack([xs[inliers], ys[inliers]]).astype(np.float64) * scale
        # Robust IRLS / fitLine with Huber
        vx_f, vy_f, x0_f, y0_f = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        nx_f, ny_f = -float(vy_f), float(vx_f)
        norm = np.hypot(nx_f, ny_f)
        nx_f, ny_f = nx_f / norm, ny_f / norm
        c_f = -(nx_f * float(x0_f) + ny_f * float(y0_f))
        return (nx_f, ny_f, c_f)
    return (nx, ny, c0 * scale)


def _intersect(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return [float(x), float(y)]


def _line_angle_deg(line, horizontal: bool) -> float:
    a, b, _ = line
    # Direction vector is (-b, a)
    dx, dy = -b, a
    if horizontal:
        if dx < 0:
            dx, dy = -dx, -dy
        return float(np.degrees(np.arctan2(dy, dx)))
    else:
        if dy < 0:
            dx, dy = -dx, -dy
        return float(np.degrees(np.arctan2(-dx, dy)))  # deviation from vertical (+y)


def _find_title_line_y(deskew_gray: np.ndarray) -> int:
    """Find the inner horizontal line separating the map face from the bottom title strip."""
    H, W = deskew_gray.shape
    ink = (deskew_gray[int(0.84 * H):, :] < 160).astype(np.uint8)
    row_frac = ink.mean(axis=1)
    # Candidate full-width horizontal lines (> 0.60 of width)
    hits = np.where(row_frac > 0.60)[0] + int(0.84 * H)
    if len(hits) == 0:
        return H - 20
    # Cluster contiguous rows
    clusters = []
    start = prev = hits[0]
    for r in hits[1:]:
        if r - prev <= 8:
            prev = r
        else:
            clusters.append((start, prev, int(round(0.5 * (start + prev)))))
            start = prev = r
    clusters.append((start, prev, int(round(0.5 * (start + prev)))))
    # Maps 1-6 have an inner title-strip divider ~750-850 px above the bottom outer frame;
    # Maps 7-8 have NO separate inner horizontal divider (title sits in lower-right corner).
    # Pick any divider that is >= 450 px above the bottom edge.
    inner = [c[2] for c in clusters if c[2] < H - 450]
    if inner:
        return int(inner[-1])
    return int(H - 12)


def calibrate():
    C.ensure_dirs()
    os.makedirs(DESKEW_DIR, exist_ok=True)
    scale = 4
    sheets_out = {}

    for s in C.ALL_SHEETS:
        path = C.raw_image_path(s)
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape
        small = cv2.resize(gray, (W // scale, H // scale), interpolation=cv2.INTER_AREA)
        ink_s = (small < 210).astype(np.uint8) * 255

        # Handle map 1 top edge carefully: if outer top line is absent/broken on left,
        # _fit_edge_line still finds it along the full top width (right ~70%).
        l_top = _fit_edge_line(ink_s, "top", scale)
        l_bot = _fit_edge_line(ink_s, "bottom", scale)
        l_lft = _fit_edge_line(ink_s, "left", scale)
        l_rgt = _fit_edge_line(ink_s, "right", scale)

        ang_t = _line_angle_deg(l_top, True)
        ang_b = _line_angle_deg(l_bot, True)
        ang_l = _line_angle_deg(l_lft, False)
        ang_r = _line_angle_deg(l_rgt, False)

        tl = _intersect(l_top, l_lft)
        tr = _intersect(l_top, l_rgt)
        br = _intersect(l_bot, l_rgt)
        bl = _intersect(l_bot, l_lft)

        w_top = float(np.hypot(tr[0] - tl[0], tr[1] - tl[1]))
        w_bot = float(np.hypot(br[0] - bl[0], br[1] - bl[1]))
        h_lft = float(np.hypot(bl[0] - tl[0], bl[1] - tl[1]))
        h_rgt = float(np.hypot(br[0] - tr[0], br[1] - tr[1]))

        out_w = int(round(0.5 * (w_top + w_bot)))
        out_h = int(round(0.5 * (h_lft + h_rgt)))

        # Rectify outer frame strictly to [0, out_w] x [0, out_h] via homography
        # (removes both roller-scan skew and slight trapezoid distortion!)
        src_pts = np.array([tl, tr, br, bl], dtype=np.float32)
        dst_pts = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        # Check if map_01 top edge has outlier angle (>0.8 deg from bottom) -> use rigid rotation from bottom/left/right!
        if abs(ang_t - ang_b) > 0.6 or abs(ang_t - ang_l) > 0.6:
            skew_deg = float(np.median([ang_b, ang_l, ang_r]))
            print(f"  [note] Map {s}: top angle {ang_t:+.3f} diverges from B/L/R ({ang_b:+.3f}/{ang_l:+.3f}/{ang_r:+.3f}); using rigid deskew {skew_deg:+.3f} deg")
            M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), skew_deg, 1.0)
            rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=255)
            def txp(pt):
                return [float(M[0, 0] * pt[0] + M[0, 1] * pt[1] + M[0, 2]),
                        float(M[1, 0] * pt[0] + M[1, 1] * pt[1] + M[1, 2])]
            tl_r, tr_r, br_r, bl_r = txp(tl), txp(tr), txp(br), txp(bl)
            x0 = max(0, int(round(0.5 * (tl_r[0] + bl_r[0]))))
            x1 = min(W, int(round(0.5 * (tr_r[0] + br_r[0]))))
            y1 = min(H, int(round(0.5 * (bl_r[1] + br_r[1]))))
            y0 = max(0, int(round(y1 - 0.5 * (h_lft + h_rgt))))
            rect = rot[y0:y1, x0:x1]
            mode = "rigid_blr"
            out_w, out_h = rect.shape[1], rect.shape[0]
        else:
            rect = cv2.warpPerspective(gray, H_mat, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=255)
            mode = "homography"
            skew_deg = float(np.median([ang_t, ang_b, ang_l, ang_r]))

        # Preserve crisp binary values (re-threshold lightly after warp just in case)
        rect_bin = np.where(rect < 128, 0, 255).astype(np.uint8)
        title_y = _find_title_line_y(rect_bin)

        out_path = os.path.join(DESKEW_DIR, f"map_{int(s):02d}.png")
        cv2.imwrite(out_path, rect_bin)

        sheets_out[s] = {
            "raw_shape": [H, W],
            "rect_shape": [out_h, out_w],
            "rect_path": out_path,
            "mode": mode,
            "skew_deg": round(skew_deg, 4),
            "edge_angles_deg": [round(ang_t, 3), round(ang_b, 3), round(ang_l, 3), round(ang_r, 3)],
            "frame_corners_raw": [tl, tr, br, bl],
            "frame_wh_px": [round(0.5 * (w_top + w_bot), 1), round(0.5 * (h_lft + h_rgt), 1)],
            "frame_delta_px": [round(w_bot - w_top, 1), round(h_rgt - h_lft, 1)],
            "title_y": title_y,
            "nominal_px_per_ft": C.NOMINAL_PX_PER_FT,
        }
        print(
            f"Map {s}: {mode:10s} skew={skew_deg:+.3f}deg ang=[{ang_t:+.2f},{ang_b:+.2f},{ang_l:+.2f},{ang_r:+.2f}] "
            f"rect={out_w}x{out_h} (dW={w_bot-w_top:+.0f} dH={h_rgt-h_lft:+.0f}) title_y={title_y}"
        )

    with open(CAL_JSON, "w") as f:
        json.dump({"nominal_dpi": C.NOMINAL_DPI, "nominal_px_per_ft": C.NOMINAL_PX_PER_FT, "sheets": sheets_out}, f, indent=2)

    # Save quick 4x2 QA montage of rectified sheets showing title_y line
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(12, 18))
    for s in C.ALL_SHEETS:
        r_inv, c_idx = C.GRID_POS[s]
        ax = axes[3 - r_inv, c_idx]
        info = sheets_out[s]
        im = cv2.imread(info["rect_path"], cv2.IMREAD_GRAYSCALE)
        th = cv2.resize(im, (900, int(900 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
        ax.imshow(th, cmap="gray", vmin=0, vmax=255)
        ty = info["title_y"] * th.shape[0] / im.shape[0]
        ax.axhline(ty, color="red", lw=1.2)
        ax.set_title(f"Map {s} ({info['mode']}, skew={info['skew_deg']:+.2f}°, {info['rect_shape'][1]}x{info['rect_shape'][0]}, ty={info['title_y']})", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "calibrate_frames.png"), dpi=110)
    plt.close(fig)
    print(f"Wrote {CAL_JSON} and {C.QA_DIR}/calibrate_frames.png")


if __name__ == "__main__":
    calibrate()
