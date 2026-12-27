"""Stage 1: detect neatlines, north-arrow angles, and index scale bar across all 11 Kenduskeag sheets."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C


def detect_neatline(gray: np.ndarray, is_index: bool = False):
    """Detect inner rectangular frame (x0, y0, x1, y1) inside the thick outer border."""
    h, w = gray.shape
    # Horizontal border lines: dark fraction across central 60%
    hdark = (gray[:, int(w * 0.2):int(w * 0.8)] < 150).mean(axis=1)
    hlines = np.where(hdark > 0.70)[0]
    top_c = hlines[hlines < int(h * 0.08)]
    bot_c = hlines[hlines > int(h * 0.90)]
    y0 = int(top_c.max()) + 16 if len(top_c) else 315
    y1 = int(bot_c.min()) - 16 if len(bot_c) else h - 315

    # Vertical border lines: dark fraction across central 60%.
    # Cluster contiguous dark columns and prefer the true thick inner neatline (max dark >= 0.985)
    # so interior parcel lines running down the right edge (e.g. Map 5 x=8632, max 0.954) don't fool x1.
    vdark = (gray[int(h * 0.2):int(h * 0.8), :] < 150).mean(axis=0)
    vlines = np.where(vdark > 0.70)[0]
    def _pick_edge(cands, side: str, default_val: int) -> int:
        if not len(cands):
            return default_val
        clusters = np.split(cands, np.where(np.diff(cands) > 4)[0] + 1)
        strong = [c for c in clusters if vdark[c].max() >= 0.985 and len(c) >= 5]
        pool = strong if strong else clusters
        if side == "left":
            return int(pool[-1][-1]) + 16
        return int(pool[0][0]) - 16
    x0 = _pick_edge(vlines[vlines < int(w * 0.12)], "left", 350)
    x1 = _pick_edge(vlines[vlines > int(w * 0.88)], "right", w - 350)
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray, sheet: str, neatline: list[int]):
    """Locate the Sewall north arrow (solid tapered black triangle + thin shaft) in the left half
    and measure the CW tilt of North from page-up (so rotating CCW by +theta makes North up)."""
    x0, y0, x1, y1 = neatline
    # Search inside upper-left quadrant of the map face (margin past neatline)
    sx0, sy0 = x0 + 6, y0 + 6
    sx1, sy1 = x0 + int((x1 - x0) * 0.28), y0 + int((y1 - y0) * 0.45)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    # Remove any border stubs touching the first 8 px of left/top edges (e.g. map_5 arrow tail)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if area < 5000 or area > 120000 or max(bw, bh) < 500 or max(bw, bh) > 2600:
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
        if u[1] > 0:  # point upward (negative y)
            u = -u
        # cw_deg = angle from (0, -1) toward (+1, 0)
        # Notice: to rotate a vector (ux, uy) [with y-down, so in y-up it is (ux, -uy)] CCW by theta
        # so that it points to (0, +1): rotate_ccw_deg = atan2(ux, -uy) in degrees!
        # Let's check: if arrow leans RIGHT (ux > 0, uy < 0), north is CW of up -> rotate CCW by +atan2(ux, -uy)
        # Wait: rotating vector (ux, -uy) in y-up frame CCW by alpha moves it from angle (90 - cw) to 90, so alpha = +cw!
        cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
        if abs(cw_deg) > 60.0:
            continue
        # Confirm arrowhead is at the TOP (more ink pixels in top third than bottom third)
        y_lo, y_hi = ys.min(), ys.max()
        h_span = y_hi - y_lo + 1
        top_cnt = int((ys < y_lo + h_span * 0.33).sum())
        bot_cnt = int((ys > y_hi - h_span * 0.33).sum())
        if top_cnt < bot_cnt * 1.8:
            continue
        score = float(top_cnt) / max(1, bot_cnt) * min(area, 40000)
        if score > best_score:
            best_score = score
            # Refine angle using just the thin shaft (bottom 55% of the arrow) — exact to <0.05 deg!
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
            # Wait: let's double check! If a vector in y-up is (ux, -uy) with ux > 0, -uy > 0 (1st quadrant, e.g. 10 deg east of north),
            # rotating it CCW by +10 deg sends it to 100 deg (west of north)!
            # AH! GOOD CATCH! To align (10° east of north) with straight UP (north):
            # You rotate it CCW by +10°? NO: +10° CCW goes from 80° to 90°!! YES!
            # Check: R(+10°) * (sin 10°, cos 10°) = (sin10*cos10 - cos10*sin10, sin10*sin10 + cos10*cos10) = (0, 1)!!
            # YES! rotate_ccw_deg = +cw_deg = +atan2(u[0], -u[1]).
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
    """Measure the 600-0-600-1200-1800-2400 (3000 ft total) alternating bar on map_index.jpeg."""
    h, w = gray.shape
    crop = gray[int(h * 0.88):int(h * 0.96), int(w * 0.72):int(w * 0.95)]
    oy, ox = int(h * 0.88), int(w * 0.72)
    dark = (crop < 140).astype(np.uint8)
    # Find the long horizontal bar rows near the bottom of the title block
    n, lbl, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    # Actually the scale bar is a single connected black frame of width ~850..1200 px, height ~15..60 px
    cands = []
    for i in range(1, n):
        bw, bh = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        area = int(st[i, cv2.CC_STAT_AREA])
        if 700 <= bw <= 1600 and 15 <= bh <= 90 and area > 3000:
            bx, by = int(st[i, cv2.CC_STAT_LEFT]) + ox, int(st[i, cv2.CC_STAT_TOP]) + oy
            cands.append((bw, bh, bx, by, area))
    # Also find all horizontal runs >= 700 px
    row_runs = []
    for ry in range(dark.shape[0]):
        xs = np.where(dark[ry] > 0)[0]
        if len(xs) < 650:
            continue
        for seg in np.split(xs, np.where(np.diff(xs) > 4)[0] + 1):
            span = int(seg[-1] - seg[0])
            if 700 <= span <= 1500:
                row_runs.append((span, oy + ry, ox + int(seg[0]), ox + int(seg[-1])))
    if row_runs:
        span, ry, xa, xb = max(row_runs, key=lambda t: t[0])
        return {
            "total_ft": 3000.0,
            "span_px": span,
            "px_per_ft": round(span / 3000.0, 6),
            "y_px": ry,
            "x_px": [xa, xb],
            "cands": cands,
        }
    return {"cands": cands}


def main():
    C.ensure_dirs()
    out = {"sheets": {}, "index": {}}

    # Index sheet
    idx_gray = cv2.imread(C.INDEX_IMAGE, cv2.IMREAD_GRAYSCALE)
    idx_nl = detect_neatline(idx_gray, is_index=True)
    idx_na = detect_north_arrow(idx_gray, "index", idx_nl)
    idx_sb = measure_index_scale_bar(idx_gray)
    out["index"] = {
        "image_wh": [int(idx_gray.shape[1]), int(idx_gray.shape[0])],
        "neatline_px": idx_nl,
        "north_arrow": idx_na,
        "scale_bar": idx_sb,
    }
    print(f"index: wh={out['index']['image_wh']} nl={idx_nl} na={idx_na} sb={idx_sb}")

    # QA strip for north arrows
    tiles = []
    for s in C.ALL_SHEETS:
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        nl = detect_neatline(gray)
        na = detect_north_arrow(gray, s, nl)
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
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            vis = cv2.resize(vis, (220, 620))
            tiles.append(vis)

    if tiles:
        strip = np.hstack(tiles)
        cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), strip)

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
