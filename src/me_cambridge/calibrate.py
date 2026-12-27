"""Stage 1: detect inner neatlines, vertical scanner creases, and north-arrow angles across all 10 Cambridge sheets."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C


def detect_neatline(gray: np.ndarray):
    """Detect inner rectangular frame (x0, y0, x1, y1) inside the left binding bar & outer sheet edge."""
    H, W = gray.shape
    vmean = (gray[int(H * 0.15):int(H * 0.85), :] < 120).mean(axis=0)
    bar_xs = np.where(vmean[2000:2900] > 0.75)[0] + 2000
    bar_r = int(bar_xs.max()) if len(bar_xs) else 2500

    vdark = (gray[int(H * 0.12):int(H * 0.88), :] < 175).mean(axis=0)
    hdark = (gray[:, int(W * 0.30):int(W * 0.75)] < 175).mean(axis=1)

    lx = np.where(vdark[bar_r + 30:3100] > 0.35)[0] + (bar_r + 30)
    rx = np.where(vdark[7800:9000] > 0.35)[0] + 7800
    ty = np.where(hdark[150:750] > 0.35)[0] + 150
    by = np.where(hdark[6200:7000] > 0.35)[0] + 6200

    x0 = int(lx.max()) + 16 if len(lx) else bar_r + 120
    x1 = int(rx.min()) - 16 if len(rx) else 8450
    y0 = int(ty.max()) + 16 if len(ty) else 450
    y1 = int(by.min()) - 16 if len(by) else 6400
    return [x0, y0, x1, y1]


def detect_vertical_creases(gray: np.ndarray, neatline: list[int]) -> list[int]:
    """Find thin full-height scanner fold creases inside the neatline so vectorize can ignore them."""
    x0, y0, x1, y1 = neatline
    # Check darkness in top+bottom empty margins AND across full height
    col_dark = (gray[:, x0 + 50:x1 - 50] < 190).mean(axis=0)
    margin_dark = ((gray[:y0, x0 + 50:x1 - 50] < 190).mean(axis=0) +
                   (gray[y1:, x0 + 50:x1 - 50] < 190).mean(axis=0)) * 0.5
    xs = np.where((col_dark > 0.45) & (margin_dark > 0.25))[0] + x0 + 50
    return [int(x) for x in xs]


def detect_north_arrow(gray: np.ndarray, neatline: list[int]):
    """Locate the NKRPC/Dowse north arrow (thin tapered black half-arrow, ~850-950 px tall)
    in bottom-left OR bottom-right corner and measure CW tilt of North from page-up."""
    x0, y0, x1, y1 = neatline
    w = x1 - x0
    h = y1 - y0
    regions = [
        (x0 + 6, y0 + int(h * 0.55), x0 + int(w * 0.22), y1 - int(h * 0.08)),
        (x1 - int(w * 0.25), y0 + int(h * 0.55), x1 - 6, y1 - int(h * 0.14)),
    ]
    best = None
    best_score = -1.0
    for sx0, sy0, sx1, sy1 in regions:
        sub = (gray[sy0:sy1, sx0:sx1] < 165).astype(np.uint8)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            if area < 2000 or area > 40000 or max(bw, bh) < 550 or max(bw, bh) > 1500:
                continue
            ys, xs = np.where(lbl == i)
            pts = np.column_stack([xs, ys]).astype(np.float64)
            mean = pts.mean(axis=0)
            evals, evecs = np.linalg.eigh(np.cov((pts - mean).T))
            aspect = float(np.sqrt(max(1e-6, evals[-1]) / max(1e-6, evals[0])))
            if aspect < 8.0:
                continue
            u = evecs[:, -1]
            # North arrows are near-vertical
            if abs(u[1]) < 0.85:
                continue
            if u[1] > 0:
                u = -u
            proj = (pts - mean) @ u
            p_lo, p_hi = float(proj.min()), float(proj.max())
            span = p_hi - p_lo
            c_pos = int((proj > p_hi - span * 0.45).sum())
            c_neg = int((proj < p_lo + span * 0.45).sum())
            if c_pos < c_neg * 1.3:
                continue
            # Measure angle strictly on thin shaft (lower 45% + tip)
            shaft = pts[proj < p_lo + span * 0.42]
            if len(shaft) > 150:
                sm = shaft.mean(axis=0)
                _, sevecs = np.linalg.eigh(np.cov((shaft - sm).T))
                su = sevecs[:, -1]
                if su @ u < 0:
                    su = -su
                u = su
            cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
            if abs(cw_deg) > 25.0:
                continue
            score = (c_pos / max(1, c_neg)) * min(area, 25000)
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
    out = {"sheets": {}}
    tiles = []
    for s in sorted(C.ALL_SHEETS, key=int):
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        nl = detect_neatline(gray)
        creases = detect_vertical_creases(gray, nl)
        na = detect_north_arrow(gray, nl)
        nom_scale = C.SHEETS[s]["nominal_scale_ft_per_in"]
        nom_px_per_ft = 300.0 / nom_scale
        out["sheets"][s] = {
            "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
            "neatline_px": nl,
            "vertical_creases_x": creases,
            "north_arrow": na,
            "nominal_scale_ft_per_in": nom_scale,
            "nominal_px_per_ft": nom_px_per_ft,
        }
        print(
            f"map_{s:>2s}: nl={nl} creases={creases} "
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
        rows = [np.hstack(tiles[:5]), np.hstack(tiles[5:])]
        cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), np.vstack(rows))

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
