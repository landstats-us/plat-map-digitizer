"""Stage 1: detect neatlines and north-arrow angles across all 23 Sangerville sheets + index."""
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
    y0 = int(top_c.max()) + 16 if len(top_c) else 250
    y1 = int(bot_c.min()) - 16 if len(bot_c) else h - 250

    vdark = (gray[int(h * 0.2):int(h * 0.8), :] < 150).mean(axis=0)
    vlines = np.where(vdark > 0.70)[0]
    left_c = vlines[vlines < int(w * 0.03)]
    if not len(left_c):
        left_c = np.where(vdark[:int(w * 0.03)] > 0.45)[0]
    right_c = vlines[(vlines > int(w * 0.94)) & (vlines < int(w * 0.985))]
    if not len(right_c):
        right_c = vlines[vlines > int(w * 0.90)]
    x0 = int(left_c.max()) + 16 if len(left_c) else 45
    x1 = int(right_c.min()) - 16 if len(right_c) else w - 260
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray, neatline: list[int], max_abs_deg: float = 180.0):
    """Locate the Sewall north arrow (solid tapered black triangle + thin shaft) in the upper-left
    (or anywhere along the top/left border) and measure CW tilt of North from page-up."""
    x0, y0, x1, y1 = neatline
    sx0, sy0 = x0 + 6, y0 + 6
    sx1, sy1 = x0 + int((x1 - x0) * 0.35), y0 + int((y1 - y0) * 0.45)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if area < 3500 or area > 120000 or max(bw, bh) < 450 or max(bw, bh) > 3000:
            continue
        ys, xs = np.where(lbl == i)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        mean = pts.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((pts - mean).T))
        aspect = float(np.sqrt(max(1e-6, evals[-1]) / max(1e-6, evals[0])))
        if aspect < 5.0:
            continue
        u = evecs[:, -1]
        proj = (pts - mean) @ u
        p_lo, p_hi = float(proj.min()), float(proj.max())
        span = p_hi - p_lo
        if span < 450:
            continue
        c_pos = int((proj > p_hi - span * 0.33).sum())
        c_neg = int((proj < p_lo + span * 0.33).sum())
        if max(c_pos, c_neg) < min(c_pos, c_neg) * 1.8:
            continue
        if c_neg > c_pos:
            u = -u
            proj = -proj
            p_lo, p_hi = -p_hi, -p_lo
        shaft_mask = proj < p_hi - span * 0.42
        if shaft_mask.sum() > 200:
            sp = pts[shaft_mask]
            sm = sp.mean(axis=0)
            _, sevecs = np.linalg.eigh(np.cov((sp - sm).T))
            su = sevecs[:, -1]
            if su @ u < 0:
                su = -su
            u = su
        cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
        if abs(cw_deg) > max_abs_deg:
            continue
        score = float(max(c_pos, c_neg)) / max(1, min(c_pos, c_neg)) * min(area, 40000)
        if score > best_score:
            best_score = score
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


def main():
    C.ensure_dirs()
    out = {"sheets": {}, "index": {}}

    idx_gray = cv2.imread(C.INDEX_IMAGE, cv2.IMREAD_GRAYSCALE)
    idx_nl = detect_neatline(idx_gray)
    # index north arrow is on the right side
    out["index"] = {
        "image_wh": [int(idx_gray.shape[1]), int(idx_gray.shape[0])],
        "neatline_px": idx_nl,
    }
    print(f"index: wh={out['index']['image_wh']} nl={idx_nl}")

    tiles = []
    for s in C.ALL_SHEETS:
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        nl = detect_neatline(gray)
        na = detect_north_arrow(gray, nl, max_abs_deg=180.0)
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
            f"nom_px/ft={nom_px_per_ft:.4f}",
            flush=True,
        )
        if na:
            bx, by, bw, bh = na["bbox_px"]
            pad = 40
            crop = gray[max(0, by - pad):min(gray.shape[0], by + bh + pad),
                        max(0, bx - pad):min(gray.shape[1], bx + bw + pad)]
            vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            cx, cy = vis.shape[1] // 2, vis.shape[0] // 2
            ux, uy = na["dir_px"]
            p1 = (int(cx - ux * 200), int(cy - uy * 200))
            p2 = (int(cx + ux * 200), int(cy + uy * 200))
            cv2.arrowedLine(vis, p1, p2, (0, 0, 255), 3, tipLength=0.15)
            vis = cv2.resize(vis, (220, 220))
            cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.1f}d", (6, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            tiles.append(vis)
        else:
            blank = np.full((220, 220, 3), 240, dtype=np.uint8)
            cv2.putText(blank, f"M{s} NONE", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            tiles.append(blank)

    if tiles:
        blank = np.full((220, 220, 3), 255, dtype=np.uint8)
        while len(tiles) < 24:
            tiles.append(blank)
        rows = [np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(4)]
        cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), np.vstack(rows))

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
