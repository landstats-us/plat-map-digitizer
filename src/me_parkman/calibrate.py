"""Stage 1: detect neatlines, SLF right-sidebar north arrows, and 600' scale bars across all 16 Parkman sheets + index."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C


def _group_runs(arr: np.ndarray, max_gap: int = 5):
    if not len(arr):
        return []
    return [(int(g[0]), int(g[-1])) for g in np.split(arr, np.where(np.diff(arr) > max_gap)[0] + 1)]


def detect_neatline(gray: np.ndarray):
    """Detect inner rectangular drawing frame (x0, y0, x1, y1), excluding the right title sidebar."""
    h, w = gray.shape
    hdark = (gray[:, int(w * 0.15):int(w * 0.80)] < 150).mean(axis=1)
    hlines = _group_runs(np.where(hdark > 0.65)[0])
    top_c = [g for g in hlines if g[1] < int(h * 0.08)]
    bot_c = [g for g in hlines if g[0] > int(h * 0.96)]
    y0 = top_c[0][1] + 10 if top_c else 190
    y1 = bot_c[-1][0] - 10 if bot_c else h - 160

    vdark = (gray[int(h * 0.15):int(h * 0.85), :] < 150).mean(axis=0)
    vlines = _group_runs(np.where(vdark > 0.65)[0])
    left_c = [g for g in vlines if g[1] < int(w * 0.13)]
    right_c = [g for g in vlines if g[0] > int(w * 0.88)]
    x0 = left_c[0][1] + 10 if left_c else 950
    if len(right_c) >= 2:
        x1 = right_c[-2][0] - 10
        outer_right = right_c[-1][1]
    elif len(right_c) == 1:
        x1 = right_c[0][0] - 10
        outer_right = right_c[0][1]
    else:
        x1 = int(w * 0.92)
        outer_right = w - 100
    return [x0, y0, x1, y1], outer_right


def detect_slf_north_arrow(gray: np.ndarray, sidebar_x0: int, sidebar_x1: int, y0: int, y1: int):
    """Measure the SLF north arrow in the right sidebar (long shaft with tapered top+bottom needles
    passing through the SLF circle). Returns CW tilt of North from page-up (= CCW rotation needed
    to rotate North up)."""
    sy0 = y0 + int((y1 - y0) * 0.36)
    sy1 = y0 + int((y1 - y0) * 0.66)
    sx0 = max(0, sidebar_x0 + 10)
    sx1 = min(gray.shape[1], sidebar_x1 - 10)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    # Find the main connected component (SLF circle + top/bottom needles)
    best_i = None
    best_area = 0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if bh > 700 and area > best_area:
            best_area = area
            best_i = i
    if best_i is None:
        return None
    bx = int(st[best_i, cv2.CC_STAT_LEFT]) + sx0
    by = int(st[best_i, cv2.CC_STAT_TOP]) + sy0
    bw = int(st[best_i, cv2.CC_STAT_WIDTH])
    bh = int(st[best_i, cv2.CC_STAT_HEIGHT])

    # Extract just the top needle (top 28% of component height) and bottom needle (bottom 26%)
    # and fit a line through their centers/tips — super robust to the SLF logo circle!
    comp = (lbl == best_i)
    ys, xs = np.where(comp)
    y_lo, y_hi = int(ys.min()), int(ys.max())
    span = y_hi - y_lo

    # Find narrowest row near top tip & centroid of upper needle shaft, and lower needle base/tip
    # Use the upper needle + shaft (top 30%) and lower needle (bottom 24%) via Hough / PCA of thin edge
    top_pts = []
    for y in range(y_lo + 4, y_lo + int(span * 0.25)):
        xr = np.where(comp[y])[0]
        if len(xr) >= 2:
            # Right edge of the tapered top arrow is the solid black side along the shaft!
            top_pts.append((float(xr.max()), float(y)))
    bot_pts = []
    for y in range(y_lo + int(span * 0.78), y_hi - 4):
        xr = np.where(comp[y])[0]
        if len(xr) >= 2:
            # Left edge of the lower arrow is the straight shaft continuation
            bot_pts.append((float(xr.min()), float(y)))

    # Actually even cleaner: take midpoint between left tip/right tip of the straight shaft segment
    # immediately above and below the SLF circle (where only the 1-px-ish shaft line exists!)
    shaft_pts = []
    for y in range(y_lo, y_hi):
        xr = np.where(comp[y])[0]
        if 1 <= len(xr) <= 10 and (xr[-1] - xr[0]) <= 12:
            shaft_pts.append((float(xr.mean()), float(y)))
    if len(shaft_pts) >= 30:
        sp = np.asarray(shaft_pts, dtype=np.float64)
        sm = sp.mean(axis=0)
        _, evecs = np.linalg.eigh(np.cov((sp - sm).T))
        u = evecs[:, -1]
    else:
        # Fallback: robust line between median of top tip band and bottom tip band
        tp = np.column_stack([xs[ys < y_lo + int(span * 0.08)], ys[ys < y_lo + int(span * 0.08)]]).mean(axis=0)
        bp = np.column_stack([xs[ys > y_hi - int(span * 0.08)], ys[ys > y_hi - int(span * 0.08)]]).mean(axis=0)
        u = tp - bp
        u = u / max(1e-6, np.linalg.norm(u))
    if u[1] > 0:
        u = -u
    cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
    return {
        "bbox_px": [bx, by, bw, bh],
        "area_px": best_area,
        "n_shaft_pts": len(shaft_pts),
        "dir_px": [round(float(u[0]), 6), round(float(u[1]), 6)],
        "cw_tilt_deg": round(cw_deg, 4),
        "rotate_ccw_deg_to_north_up": round(cw_deg, 4),
    }


def measure_sidebar_scale_bar(gray: np.ndarray, sidebar_x0: int, sidebar_x1: int, y0: int, y1: int):
    """Measure the 0-200'-400'-600' scale bar (600 ft total) in the right sidebar."""
    sy0 = y0 + int((y1 - y0) * 0.65)
    sy1 = y0 + int((y1 - y0) * 0.78)
    sx0 = max(0, sidebar_x0 + 10)
    sx1 = min(gray.shape[1], sidebar_x1 - 10)
    crop = (gray[sy0:sy1, sx0:sx1] < 140).astype(np.uint8)
    row_spans = []
    for ry in range(crop.shape[0]):
        xs = np.where(crop[ry] > 0)[0]
        if len(xs) < 250:
            continue
        span = int(xs[-1] - xs[0])
        if 380 <= span <= 520:
            row_spans.append(span)
    if row_spans:
        span = int(np.median(row_spans))
        return {
            "total_ft": 600.0,
            "span_px": span,
            "px_per_ft": round(span / 600.0, 6),
        }
    return {}


def main():
    C.ensure_dirs()
    out = {"sheets": {}, "index": {}}

    idx_gray = cv2.imread(C.INDEX_IMAGE, cv2.IMREAD_GRAYSCALE)
    idx_nl, idx_or = detect_neatline(idx_gray)
    idx_na = detect_slf_north_arrow(idx_gray, idx_nl[2], idx_or, idx_nl[1], idx_nl[3])
    out["index"] = {
        "image_wh": [int(idx_gray.shape[1]), int(idx_gray.shape[0])],
        "neatline_px": idx_nl,
        "sidebar_x": [idx_nl[2] + 10, idx_or],
        "north_arrow": idx_na,
    }
    print(f"index: wh={out['index']['image_wh']} nl={idx_nl} na_deg={idx_na['cw_tilt_deg'] if idx_na else None}")

    tiles = []
    for s in C.ALL_SHEETS:
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        nl, outer_r = detect_neatline(gray)
        na = detect_slf_north_arrow(gray, nl[2], outer_r, nl[1], nl[3])
        sb = measure_sidebar_scale_bar(gray, nl[2], outer_r, nl[1], nl[3])
        nom_scale = C.SHEETS[s]["nominal_scale_ft_per_in"]
        nom_px_per_ft = 300.0 / nom_scale
        out["sheets"][s] = {
            "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
            "neatline_px": nl,
            "sidebar_x": [nl[2] + 10, outer_r],
            "north_arrow": na,
            "scale_bar": sb,
            "nominal_scale_ft_per_in": nom_scale,
            "nominal_px_per_ft": nom_px_per_ft,
        }
        print(
            f"map_{s:>2s}: nl={nl} na_deg={na['cw_tilt_deg'] if na else None} "
            f"shaft={na['n_shaft_pts'] if na else 0} "
            f"sb_px/ft={sb.get('px_per_ft')} nom_px/ft={nom_px_per_ft:.4f}"
        )
        if na:
            bx, by, bw, bh = na["bbox_px"]
            pad = 30
            crop = gray[max(0, by - pad):min(gray.shape[0], by + bh + pad),
                        max(0, bx - pad):min(gray.shape[1], bx + bw + pad)]
            vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            cx, cy = vis.shape[1] // 2, vis.shape[0] // 2
            ux, uy = na["dir_px"]
            p1 = (int(cx - ux * 420), int(cy - uy * 420))
            p2 = (int(cx + ux * 420), int(cy + uy * 420))
            cv2.arrowedLine(vis, p1, p2, (0, 0, 255), 4, tipLength=0.12)
            vis = cv2.resize(vis, (180, 320))
            cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.2f}d", (6, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            tiles.append(vis)
        else:
            blank = np.full((320, 180, 3), 240, dtype=np.uint8)
            cv2.putText(blank, f"M{s} NONE", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            tiles.append(blank)

    if tiles:
        grid = np.vstack([np.hstack(tiles[r * 8:(r + 1) * 8]) for r in range(2)])
        cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), grid)

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
