"""Stage 1: detect neatlines and north-arrow angles across all 20 Weston tax map sheets.
Also renders qa/weston/title_blocks.png and qa/weston/north_arrows.png for visual verification.
"""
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
    hlines = np.where(hdark > 0.35)[0]
    top_c = hlines[hlines < int(h * 0.08)]
    bot_c = hlines[hlines > int(h * 0.92)]
    y0 = int(top_c.max()) + 16 if len(top_c) else 320
    y1 = int(bot_c.min()) - 16 if len(bot_c) else h - 320

    vdark = (gray[int(h * 0.2):int(h * 0.8), :] < 150).mean(axis=0)
    vlines = np.where(vdark > 0.35)[0]
    left_c = vlines[vlines < int(w * 0.07)]
    right_c = vlines[vlines > int(w * 0.95)]
    x0 = int(left_c.max()) + 16 if len(left_c) else 250
    x1 = int(right_c.min()) - 16 if len(right_c) else w - 150
    # Special case: M13A has an extra wide white left margin (border near x=1150)
    if (gray[int(h * 0.2):int(h * 0.8), 1000:1250] < 150).mean() < 0.01:
        lc2 = vlines[(vlines > 900) & (vlines < 1300)]
        if len(lc2):
            x0 = int(lc2.max()) + 16
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray, neatline: list[int], sheet: str):
    """Locate the north arrow in the upper-left quadrant and measure CW tilt from page-up
    (so rotating CCW by +theta makes North up). Handles steep tilts (e.g. Map 17 ~35-50°)."""
    x0, y0, x1, y1 = neatline
    sx0, sy0 = x0 + 6, y0 + 6
    sx1, sy1 = x0 + int((x1 - x0) * 0.32), y0 + int((y1 - y0) * 0.42)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if area < 3500 or area > 120000 or max(bw, bh) < 450 or max(bw, bh) > 2800:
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
        if abs(cw_deg) > 75.0:
            continue
        # Project along axis u: arrow tip is in the upper half (higher proj) -> arrowhead heavier?
        proj = (pts - mean) @ u
        pmin, pmax = proj.min(), proj.max()
        span = pmax - pmin
        top_cnt = int((proj > pmax - 0.35 * span).sum())
        bot_cnt = int((proj < pmin + 0.35 * span).sum())
        # Note: some Sewall arrows are tapered tip at top with solid dark lower-middle or tip at top;
        # measure shaft axis robustly via central thin portion regardless of tip orientation
        ratio = max(top_cnt, bot_cnt) / max(1, min(top_cnt, bot_cnt))
        # Prefer elongated component closer to upper-left corner with strong taper
        score = ratio * min(area, 45000) * (1.2 if top_cnt >= bot_cnt else 0.9)
        if score > best_score:
            best_score = score
            # Use the thinner/shaft half? Actually full covariance of thin shaft pixels is clean
            # Filter to central 15%-85% along axis to avoid flare of arrowhead/tail
            mid_mask = (proj > pmin + 0.15 * span) & (proj < pmax - 0.15 * span)
            if mid_mask.sum() > 200:
                sp = pts[mid_mask]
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


def main():
    C.ensure_dirs()
    out = {"sheets": {}}
    na_tiles = []
    tb_tiles = []

    for s in C.ALL_SHEETS:
        path = C.raw_image_path(s)
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        nl = detect_neatline(gray)
        na = detect_north_arrow(gray, nl, s)
        nom_scale = C.SHEETS[s]["nominal_scale_ft_per_in"]
        nom_px_per_ft = C.RENDER_DPI / nom_scale
        out["sheets"][s] = {
            "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
            "neatline_px": nl,
            "north_arrow": na,
            "nominal_scale_ft_per_in": nom_scale,
            "nominal_px_per_ft": nom_px_per_ft,
        }
        print(
            f"map_{s:>3s}: wh={out['sheets'][s]['image_wh']} nl={nl} "
            f"na_deg={na['cw_tilt_deg'] if na else None} bbox={na['bbox_px'] if na else None} "
            f"nom_px/ft={nom_px_per_ft:.4f}"
        )

        # North arrow tile
        if na:
            bx, by, bw, bh = na["bbox_px"]
            pad = 40
            crop = gray[max(0, by - pad):min(gray.shape[0], by + bh + pad),
                        max(0, bx - pad):min(gray.shape[1], bx + bw + pad)]
            vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            cx, cy = vis.shape[1] // 2, vis.shape[0] // 2
            ux, uy = na["dir_px"]
            L = max(vis.shape[0], vis.shape[1]) * 0.42
            cv2.line(vis, (int(cx - ux * L), int(cy - uy * L)), (int(cx + ux * L), int(cy + uy * L)), (0, 0, 255), 3)
            vis = cv2.resize(vis, (220, 320))
            cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.2f}d", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            vis = np.full((320, 220, 3), 240, dtype=np.uint8)
            cv2.putText(vis, f"M{s} NONE", (6, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        na_tiles.append(vis)

        # Title block tile (bottom-right inside neatline)
        x0, y0, x1, y1 = nl
        tb = gray[max(0, y1 - 800):min(gray.shape[0], y1 + 20), max(0, x1 - 2100):min(gray.shape[1], x1 + 20)]
        tb_vis = cv2.cvtColor(cv2.resize(tb, (520, 200)), cv2.COLOR_GRAY2BGR)
        cv2.putText(tb_vis, f"M{s}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 220), 2)
        tb_tiles.append(tb_vis)

    # Save 5x4 grid for north arrows and 4x5 for title blocks
    def save_grid(tiles, cols, out_name):
        rows = (len(tiles) + cols - 1) // cols
        th, tw = tiles[0].shape[:2]
        canvas = np.full((rows * th, cols * tw, 3), 255, dtype=np.uint8)
        for i, t in enumerate(tiles):
            r, c = i // cols, i % cols
            canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
        cv2.imwrite(os.path.join(C.QA_DIR, out_name), canvas)

    save_grid(na_tiles, 5, "north_arrows.png")
    save_grid(tb_tiles, 4, "title_blocks.png")

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
