"""Stage 1: detect neatlines, north-arrow angles, and index scale bar across all 15 Charleston sheets."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C


def detect_neatline(gray: np.ndarray):
    """Detect inner rectangular frame (x0, y0, x1, y1) inside the thick outer border."""
    h, w = gray.shape
    hdark = (gray[:, int(w * 0.2):int(w * 0.8)] < 150).mean(axis=1)
    hlines = np.where(hdark > 0.70)[0]
    top_c = hlines[hlines < int(h * 0.08)]
    bot_c = hlines[hlines > int(h * 0.90)]
    y0 = int(top_c.max()) + 16 if len(top_c) else 300
    y1 = int(bot_c.min()) - 16 if len(bot_c) else h - 300

    vdark = (gray[int(h * 0.2):int(h * 0.8), :] < 150).mean(axis=0)
    vlines = np.where(vdark > 0.70)[0]
    # Use outermost left border (< 5% width) so vertical town lines (e.g. Map 4 Garland border) aren't mistaken for the frame
    left_c = vlines[vlines < int(w * 0.055)]
    if not len(left_c):
        left_c = vlines[vlines < int(w * 0.12)]
    right_c = vlines[vlines > int(w * 0.88)]
    x0 = int(left_c.max()) + 16 if len(left_c) else 300
    x1 = int(right_c.min()) - 16 if len(right_c) else w - 300
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray, neatline: list[int]):
    """Locate the Sewall north arrow (solid tapered black triangle + thin shaft) in the upper-left
    and measure CW tilt of North from page-up (so rotating CCW by +theta makes North up)."""
    x0, y0, x1, y1 = neatline
    sx0, sy0 = x0 + 6, y0 + 6
    sx1, sy1 = x0 + int((x1 - x0) * 0.25), y0 + int((y1 - y0) * 0.45)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if area < 4000 or area > 120000 or max(bw, bh) < 500 or max(bw, bh) > 2800:
            continue
        ys, xs = np.where(lbl == i)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        mean = pts.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((pts - mean).T))
        aspect = float(np.sqrt(max(1e-6, evals[-1]) / max(1e-6, evals[0])))
        if aspect < 5.0:
            continue
        u = evecs[:, -1]
        if u[1] > 0:
            u = -u
        cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
        if abs(cw_deg) > 60.0:
            continue
        y_lo, y_hi = ys.min(), ys.max()
        h_span = y_hi - y_lo + 1
        top_cnt = int((ys < y_lo + h_span * 0.33).sum())
        bot_cnt = int((ys > y_hi - h_span * 0.33).sum())
        if top_cnt < bot_cnt * 1.8:
            continue
        score = float(top_cnt) / max(1, bot_cnt) * min(area, 40000)
        if score > best_score:
            best_score = score
            shaft_mask = ys > y_lo + h_span * 0.42
            if shaft_mask.sum() > 200:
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


def measure_index_scale_bar(gray: np.ndarray):
    """Measure the 1000-0-1000-2000-3000-4000-5000 (6000 ft total) alternating bar on index.png."""
    h, w = gray.shape
    crop = gray[int(h * 0.90):int(h * 0.96), int(w * 0.72):int(w * 0.96)]
    oy, ox = int(h * 0.90), int(w * 0.72)
    dark = (crop < 140).astype(np.uint8)
    row_runs = []
    for ry in range(dark.shape[0]):
        xs = np.where(dark[ry] > 0)[0]
        if len(xs) < 700:
            continue
        for seg in np.split(xs, np.where(np.diff(xs) > 4)[0] + 1):
            span = int(seg[-1] - seg[0])
            if 750 <= span <= 1400:
                row_runs.append((span, oy + ry, ox + int(seg[0]), ox + int(seg[-1])))
    if row_runs:
        span, ry, xa, xb = max(row_runs, key=lambda t: t[0])
        return {
            "total_ft": 6000.0,
            "span_px": span,
            "px_per_ft": round(span / 6000.0, 6),
            "y_px": ry,
            "x_px": [xa, xb],
        }
    return {}


def main():
    C.ensure_dirs()
    out = {"sheets": {}, "index": {}}

    idx_gray = cv2.imread(C.INDEX_IMAGE, cv2.IMREAD_GRAYSCALE)
    idx_nl = detect_neatline(idx_gray)
    idx_na = detect_north_arrow(idx_gray, idx_nl)
    idx_sb = measure_index_scale_bar(idx_gray)
    out["index"] = {
        "image_wh": [int(idx_gray.shape[1]), int(idx_gray.shape[0])],
        "neatline_px": idx_nl,
        "north_arrow": idx_na,
        "scale_bar": idx_sb,
    }
    print(f"index: wh={out['index']['image_wh']} nl={idx_nl} na_deg={idx_na['cw_tilt_deg'] if idx_na else None} sb={idx_sb}")

    tiles = []
    for s in C.ALL_SHEETS:
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        nl = detect_neatline(gray)
        na = detect_north_arrow(gray, nl)
        nom_scale = C.SHEETS[s]["nominal_scale_ft_per_in"]
        nom_px_per_ft = 300.0 / nom_scale
        out["sheets"][s] = {
            "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
            "neatline_px": nl,
            "north_arrow": na,
            "nominal_scale_ft_per_in": nom_scale,
            "nominal_px_per_ft": nom_px_per_ft,
        }
        print(
            f"map_{s:>2s}: wh={out['sheets'][s]['image_wh']} nl={nl} "
            f"na_deg={na['cw_tilt_deg'] if na else None} bbox={na['bbox_px'] if na else None} "
            f"nom_px/ft={nom_px_per_ft:.4f}"
        )
        if na:
            bx, by, bw, bh = na["bbox_px"]
            pad = 40
            crop = gray[max(0, by - pad):min(gray.shape[0], by + bh + pad),
                        max(0, bx - pad):min(gray.shape[1], bx + bw + pad)]
            vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            cx, cy = vis.shape[1] // 2, vis.shape[0] // 2
            ux, uy = na["dir_px"]
            p1 = (int(cx - ux * 350), int(cy - uy * 350))
            p2 = (int(cx + ux * 350), int(cy + uy * 350))
            cv2.line(vis, p1, p2, (0, 0, 255), 2)
            cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.2f}d", (8, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            vis = cv2.resize(vis, (180, 520))
            tiles.append(vis)

    if tiles:
        cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), np.hstack(tiles))

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
