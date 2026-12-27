"""Stage 1: deskew each scanned Medway tax-map sheet using its thick outer rectangular frame,
detect inner neatline, measure north-arrow shaft angle, and check Map 1 scale bar.

Outputs:
  * data/medway/work/rectified/map_<S>.png  (deskewed 5104x3300 grayscale)
  * data/medway/work/calibration.json
  * qa/medway/north_arrows.png
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C


def _fit_frame_line(pts_xy: np.ndarray, axis: str):
    """Robustly fit top/bottom (y = a*x + b) or left/right (x = a*y + b) line."""
    if axis == "h":
        x, y = pts_xy[:, 0], pts_xy[:, 1]
    else:
        x, y = pts_xy[:, 1], pts_xy[:, 0]
    if len(x) < 10:
        return 0.0, float(np.median(y))
    # IRLS / Huber-like trimmed fit
    a, b = np.polyfit(x, y, 1)
    for _ in range(4):
        res = np.abs(y - (a * x + b))
        thr = max(2.0, np.percentile(res, 75))
        keep = res <= thr
        if keep.sum() < 10:
            break
        a, b = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b)


def detect_outer_frame_and_skew(gray: np.ndarray):
    """Find the outer black rectangular neatline on a skewed 5104x3300 scan.
    Returns (skew_deg_ccw, frame_quad_xy, inner_bbox_after_deskew)."""
    h, w = gray.shape
    dark = (gray < 140)
    # Sample multiple vertical strips in central 50% of width to find top & bottom thick frame lines
    top_pts, bot_pts = [], []
    for fx in np.linspace(0.28, 0.72, 25):
        cx = int(w * fx)
        col = dark[:, cx]
        ys_top = np.where(col[:int(h * 0.12)])[0]
        if len(ys_top):
            # Take thick run near top (exclude tiny border specks near y=0)
            for seg in np.split(ys_top, np.where(np.diff(ys_top) > 4)[0] + 1):
                if len(seg) >= 3 and seg[0] > 8:
                    top_pts.append((cx, float(seg.mean())))
                    break
        ys_bot = np.where(col[int(h * 0.88):])[0] + int(h * 0.88)
        if len(ys_bot):
            for seg in reversed(np.split(ys_bot, np.where(np.diff(ys_bot) > 4)[0] + 1)):
                if len(seg) >= 3 and seg[-1] < h - 8:
                    bot_pts.append((cx, float(seg.mean())))
                    break

    left_pts, right_pts = [], []
    for fy in np.linspace(0.22, 0.78, 25):
        cy = int(h * fy)
        row = dark[cy, :]
        # Skip left hole-punch margin (x < 0.14 * w -> note frame starts around x~0.20*w)
        xs_left = np.where(row[int(w * 0.15):int(w * 0.30)])[0] + int(w * 0.15)
        if len(xs_left):
            for seg in np.split(xs_left, np.where(np.diff(xs_left) > 4)[0] + 1):
                if len(seg) >= 3:
                    left_pts.append((float(seg.mean()), cy))
                    break
        xs_right = np.where(row[int(w * 0.90):])[0] + int(w * 0.90)
        if len(xs_right):
            for seg in reversed(np.split(xs_right, np.where(np.diff(xs_right) > 4)[0] + 1)):
                if len(seg) >= 3 and seg[-1] < w - 8:
                    right_pts.append((float(seg.mean()), cy))
                    break

    at, bt = _fit_frame_line(np.array(top_pts), "h") if top_pts else (0.0, 60.0)
    ab, bb = _fit_frame_line(np.array(bot_pts), "h") if bot_pts else (0.0, h - 60.0)
    al, bl = _fit_frame_line(np.array(left_pts), "v") if left_pts else (0.0, w * 0.21)
    ar, br = _fit_frame_line(np.array(right_pts), "v") if right_pts else (0.0, w - 60.0)

    # Skew angle: in y-down image coords, slope at > 0 means right side is LOWER (frame tilted CW by atan(at)).
    # To level the frame, rotate image CCW by +atan(at) -> in cv2.getRotationMatrix2D, positive angle IS CCW!
    angles = []
    if len(top_pts) >= 5:
        angles.append(np.degrees(np.arctan(at)))
    if len(bot_pts) >= 5:
        angles.append(np.degrees(np.arctan(ab)))
    if len(left_pts) >= 5:
        angles.append(np.degrees(np.arctan(-al)))
    if len(right_pts) >= 5:
        angles.append(np.degrees(np.arctan(-ar)))
    skew_deg_ccw = float(np.median(angles)) if angles else 0.0
    return skew_deg_ccw, {
        "top": [at, bt], "bot": [ab, bb], "left": [al, bl], "right": [ar, br],
        "n_pts": [len(top_pts), len(bot_pts), len(left_pts), len(right_pts)],
    }


def deskew(gray: np.ndarray, angle_ccw_deg: float) -> np.ndarray:
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_ccw_deg, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def detect_neatline(gray: np.ndarray):
    """Detect inner rectangular frame [x0, y0, x1, y1] on a deskewed sheet."""
    h, w = gray.shape
    hdark = (gray[:, int(w * 0.30):int(w * 0.85)] < 150).mean(axis=1)
    hlines = np.where(hdark > 0.65)[0]
    top_c = hlines[(hlines > 8) & (hlines < int(h * 0.12))]
    bot_c = hlines[(hlines > int(h * 0.88)) & (hlines < h - 8)]
    y0 = int(top_c.max()) + 8 if len(top_c) else 80
    y1 = int(bot_c.min()) - 8 if len(bot_c) else h - 120

    vdark = (gray[int(h * 0.18):int(h * 0.82), :] < 150).mean(axis=0)
    vlines = np.where(vdark > 0.65)[0]
    left_c = vlines[(vlines > int(w * 0.14)) & (vlines < int(w * 0.30))]
    right_c = vlines[(vlines > int(w * 0.90)) & (vlines < w - 8)]
    x0 = int(left_c.max()) + 8 if len(left_c) else int(w * 0.21)
    x1 = int(right_c.min()) - 8 if len(right_c) else w - 80
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray, neatline: list[int]):
    """Locate the Sewall north arrow in the left portion and measure CW tilt from page-up."""
    x0, y0, x1, y1 = neatline
    sx0, sy0 = x0 + 6, y0 + 6
    sx1, sy1 = x0 + int((x1 - x0) * 0.30), y0 + int((y1 - y0) * 0.65)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if area < 1000 or area > 40000 or max(bw, bh) < 250 or max(bw, bh) > 1600:
            continue
        ys, xs = np.where(lbl == i)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        mean = pts.mean(axis=0)
        cov = np.cov((pts - mean).T)
        evals, evecs = np.linalg.eigh(cov)
        aspect = float(np.sqrt(max(1e-6, evals[-1]) / max(1e-6, evals[0])))
        if aspect < 5.0:
            continue
        u = evecs[:, -1]
        if u[1] > 0:
            u = -u
        cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
        if abs(cw_deg) > 40.0:
            continue
        y_lo, y_hi = ys.min(), ys.max()
        h_span = y_hi - y_lo + 1
        top_cnt = int((ys < y_lo + h_span * 0.33).sum())
        bot_cnt = int((ys > y_hi - h_span * 0.33).sum())
        if top_cnt < bot_cnt * 1.4:
            continue
        score = float(top_cnt) / max(1, bot_cnt) * min(area, 15000)
        if score > best_score:
            best_score = score
            shaft_mask = ys > y_lo + h_span * 0.42
            if shaft_mask.sum() > 80:
                sp = pts[shaft_mask]
                sm = sp.mean(axis=0)
                _, sevecs = np.linalg.eigh(np.cov((sp - sm).T))
                su = sevecs[:, -1]
                if su[1] > 0:
                    su = -su
                cw_deg = float(np.degrees(np.arctan2(su[0], -su[1])))
                u = su
            bx = int(st[i, cv2.CC_STAT_LEFT]) + sx0
            by = int(st[i, cv2.CC_STAT_TOP]) + sy0
            best = {
                "bbox_px": [bx, by, bw, bh],
                "area_px": area,
                "dir_px": [round(float(u[0]), 6), round(float(u[1]), 6)],
                "cw_tilt_deg": round(cw_deg, 4),
                "rotate_ccw_deg_to_north_up": round(cw_deg, 4),
            }
    return best


def measure_map1_scale_bar(gray: np.ndarray, neatline: list[int]):
    """Measure the 1000-0-1000-2000-3000-4000-5000 (6000 ft total) bar on Map 1."""
    x0, y0, x1, y1 = neatline
    oy, ox = int(y1 - (y1 - y0) * 0.12), int(x0 + (x1 - x0) * 0.72)
    crop = gray[oy:y1, ox:x1]
    dark = (crop < 140).astype(np.uint8)
    row_runs = []
    for ry in range(dark.shape[0]):
        xs = np.where(dark[ry] > 0)[0]
        if len(xs) < 250:
            continue
        for seg in np.split(xs, np.where(np.diff(xs) > 6)[0] + 1):
            span = int(seg[-1] - seg[0])
            if 280 <= span <= 800:
                row_runs.append((span, oy + ry, ox + int(seg[0]), ox + int(seg[-1])))
    if row_runs:
        # Take median of longest 3 runs to avoid random speck extension
        row_runs.sort(key=lambda t: t[0], reverse=True)
        span, ry, xa, xb = row_runs[0]
        return {"total_ft": 6000.0, "span_px": span, "px_per_ft": round(span / 6000.0, 6), "y_px": ry, "x_px": [xa, xb]}
    return None


def main():
    C.ensure_dirs()
    rect_dir = os.path.join(C.WORK_DIR, "rectified")
    os.makedirs(rect_dir, exist_ok=True)
    out = {"sheets": {}}
    tiles = []
    for s in C.ALL_SHEETS:
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        skew_deg, frame_info = detect_outer_frame_and_skew(gray)
        desk = deskew(gray, skew_deg)
        nl = detect_neatline(desk)
        na = detect_north_arrow(desk, nl)
        cv2.imwrite(os.path.join(rect_dir, f"map_{s}.png"), desk)
        rec = {
            "image_wh": [int(desk.shape[1]), int(desk.shape[0])],
            "skew_corrected_ccw_deg": round(skew_deg, 4),
            "frame_n_pts": frame_info["n_pts"],
            "neatline_px": nl,
            "north_arrow": na,
            "kind": C.SHEETS[s]["kind"],
            "nominal_scale_ft_per_in": C.SHEETS[s]["nominal_scale_ft_per_in"],
        }
        if s == "1":
            rec["scale_bar"] = measure_map1_scale_bar(desk, nl)
        out["sheets"][s] = rec
        print(
            f"map_{s:>2s}: skew={skew_deg:+.3f}d nl={nl} "
            f"na_deg={na['cw_tilt_deg'] if na else None} "
            f"{'sb=' + str(rec['scale_bar']) if s == '1' else ''}"
        )
        if na:
            bx, by, bw, bh = na["bbox_px"]
            pad = 25
            crop = desk[max(0, by - pad):min(desk.shape[0], by + bh + pad),
                        max(0, bx - pad):min(desk.shape[1], bx + bw + pad)]
            vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            cx, cy = vis.shape[1] // 2, vis.shape[0] // 2
            ux, uy = na["dir_px"]
            cv2.line(vis, (int(cx - ux * 180), int(cy - uy * 180)), (int(cx + ux * 180), int(cy + uy * 180)), (0, 0, 255), 2)
            cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.1f}", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            tiles.append(cv2.resize(vis, (120, 360)))

    if tiles:
        # 2 rows if >10
        half = (len(tiles) + 1) // 2
        pad_tile = np.full_like(tiles[0], 255)
        r1 = np.hstack(tiles[:half])
        r2_list = tiles[half:] + [pad_tile] * (half - len(tiles[half:]))
        r2 = np.hstack(r2_list)
        cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), np.vstack([r1, r2]))

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
