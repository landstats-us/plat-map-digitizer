"""Stage 1: detect neatlines and north-arrow angles across all 27 Mattawamkeag sheets + Index.

John E. O'Donnell & Associates sheets all use the same stamped north arrow
(~25,000 px area, ~780 px length, aspect ~8.5 after 9x9 closing) in either the
upper-left or upper-right corner. Note: M6 (U-6) leans LEFT (~-19 deg)!
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C


def detect_neatline(gray: np.ndarray):
    """Detect inner rectangular frame (x0, y0, x1, y1). Every O'Donnell sheet is ~8205 x 6418 px."""
    h, w = gray.shape
    hdark = (gray[:, int(w * 0.2):int(w * 0.8)] < 150).mean(axis=1)
    hlines = np.where(hdark > 0.82)[0]
    top_c = hlines[hlines < int(h * 0.08)]
    bot_c = hlines[(hlines > int(h * 0.87)) & (hlines < int(h * 0.94))]
    y0 = int(top_c.max()) + 14 if len(top_c) else 210
    y1 = int(bot_c.min()) - 14 if len(bot_c) else y0 + 6418

    vdark = (gray[int(h * 0.2):int(h * 0.75), :] < 150).mean(axis=0)
    vlines = np.where(vdark > 0.82)[0]
    left_c = vlines[vlines < int(w * 0.12)]
    right_c = vlines[vlines > int(w * 0.96)]
    x0 = int(left_c.max()) + 14 if len(left_c) else 730
    x1 = int(right_c.min()) - 14 if len(right_c) else min(w - 30, x0 + 8205)
    # Sanity clamp if a line was missed (all sheets have frame width ~8190..8220, height ~6400..6430)
    if x1 - x0 < 8000:
        x1 = min(w - 30, x0 + 8205)
    if y1 - y0 < 6250:
        y1 = min(h - 300, y0 + 6418)
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray, neatline: list[int]):
    """Locate the O'Donnell stamped north arrow (~25k px, ~780 px tall, aspect ~8.5)
    anywhere in the upper 40% of the left/right edges."""
    x0, y0, x1, y1 = neatline
    fw, fh = x1 - x0, y1 - y0
    regions = [
        (x0 + 6, y0 + 6, x0 + int(fw * 0.25), y0 + int(fh * 0.42)),
        (x0 + int(fw * 0.78), y0 + 6, x1 - 6, y0 + int(fh * 0.42)),
    ]
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    best = None
    best_dist = 1e9
    for sx0, sy0, sx1, sy1 in regions:
        sub = (gray[sy0:sy1, sx0:sx1] < 150).astype(np.uint8)
        cl = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, kern)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(cl, 8)
        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            if not (14000 <= area <= 45000 and 550 <= max(bw, bh) <= 1050 and bh >= bw):
                continue
            ys, xs = np.where(lbl == i)
            pts = np.column_stack([xs, ys]).astype(np.float64)
            cov = np.cov((pts - pts.mean(0)).T)
            ev, evec = np.linalg.eigh(cov)
            aspect = float(np.sqrt(max(1e-6, ev[-1]) / max(1e-6, ev[0])))
            if not (5.5 <= aspect <= 14.0):
                continue
            u = evec[:, -1]
            if u[1] > 0:
                u = -u
            cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
            if abs(cw_deg) > 45.0:
                continue
            # Distance to canonical O'Donnell arrow fingerprint (area=25400, aspect=8.5, length=800)
            dist = abs(area - 25400) / 10000.0 + abs(aspect - 8.5) / 3.0 + abs(bh - 780) / 200.0
            if dist < best_dist:
                best_dist = dist
                # Refine with shaft (exclude wide arrowhead around center-top)
                bx = int(st[i, cv2.CC_STAT_LEFT]) + sx0
                by = int(st[i, cv2.CC_STAT_TOP]) + sy0
                best = {
                    "bbox_px": [bx, by, bw, bh],
                    "area_px": area,
                    "dir_px": [round(float(u[0]), 6), round(float(u[1]), 6)],
                    "cw_tilt_deg": round(cw_deg, 4),
                    "rotate_ccw_deg_to_north_up": round(cw_deg, 4),
                    "aspect": round(aspect, 2),
                    "dist": round(dist, 3),
                }
    return best


def main():
    C.ensure_dirs()
    out = {"sheets": {}, "index": {}}

    idx_gray = cv2.imread(C.INDEX_IMAGE, cv2.IMREAD_GRAYSCALE)
    idx_nl = detect_neatline(idx_gray)
    idx_na = detect_north_arrow(idx_gray, idx_nl)
    out["index"] = {
        "image_wh": [int(idx_gray.shape[1]), int(idx_gray.shape[0])],
        "neatline_px": idx_nl,
        "north_arrow": idx_na,
    }
    print(f"index: nl={idx_nl} na_deg={idx_na['cw_tilt_deg'] if idx_na else None}")

    tiles = []
    for s in C.ALL_SHEETS:
        gray = cv2.imread(C.image_path(s), cv2.IMREAD_GRAYSCALE)
        nl = detect_neatline(gray)
        na = detect_north_arrow(gray, nl)
        nom_scale = C.SHEETS[s]["nominal_scale_ft_per_in"]
        nom_px_per_ft = C.NATIVE_DPI / nom_scale
        out["sheets"][s] = {
            "code": C.SHEETS[s]["code"],
            "kind": C.SHEETS[s]["kind"],
            "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
            "neatline_px": nl,
            "north_arrow": na,
            "nominal_scale_ft_per_in": nom_scale,
            "nominal_px_per_ft": nom_px_per_ft,
        }
        print(
            f"map_{s:>2s} ({C.SHEETS[s]['code']:>4s}): nl={nl} ({nl[2]-nl[0]}x{nl[3]-nl[1]}) "
            f"na_deg={na['cw_tilt_deg'] if na else None} area={na['area_px'] if na else None}",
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
            cv2.line(vis, (int(cx - ux * 350), int(cy - uy * 350)),
                     (int(cx + ux * 350), int(cy + uy * 350)), (0, 0, 255), 3)
            cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.1f}", (8, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            tiles.append(cv2.resize(vis, (160, 360)))
        else:
            blank = np.full((360, 160, 3), 230, dtype=np.uint8)
            cv2.putText(blank, f"M{s} NONE", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            tiles.append(blank)

    cols = 9
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.full((360, 160, 3), 255, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), grid)

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
