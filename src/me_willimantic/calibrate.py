"""Stage 1: detect map-face bounds and bottom-legend Grid North arrows across all 27 Willimantic sheets.

Also crops M23 title block so its scale text is verified.
"""
from __future__ import annotations
import concurrent.futures
import json
import os
import cv2
import numpy as np
import config as C

cv2.setNumThreads(1)


def detect_map_frame(gray: np.ndarray):
    """Detect the active map face (x0, y0, x1, y1) above the bottom legend strip."""
    h, w = gray.shape
    # Legend/title divider sits near y ~ 6400-6650; map content stays inside the L-crop marks.
    # Find the rightmost heavy legend rule or top of title/legend text to keep bottom neatline clean.
    # Notice M1..M27 have horizontal legend lines spanning x ~ 0.10..0.95 near y ~ 6350..6700.
    dark = gray < 150
    # Bottom cut: look for longest horizontal dark span in y=[0.84h, 0.94h]
    h_frac = dark[:, int(w * 0.08):int(w * 0.85)].mean(axis=1)
    y_bot_c = np.where((np.arange(h) >= int(h * 0.86)) & (np.arange(h) <= int(h * 0.93)) & (h_frac > 0.35))[0]
    y1 = int(y_bot_c[0]) - 6 if len(y_bot_c) else int(h * 0.895)
    # Look for top/side L-marks or content extent; keep generous frame so nothing is clipped
    # Typical L-marks are around x=850..9900, y=300..6500
    x0, y0, x1 = 400, 200, w - 400
    # Check if there is a solid town-boundary frame inside the left/right edges (like Monson/Bowerbank/Guilford)
    # Do NOT crop inside it! Keep 100px margin outside outer border ink (but inside outer L-ticks).
    return [x0, y0, x1, y1]


def detect_north_arrow(gray: np.ndarray):
    """Locate the Sewall Grid North arrow in the bottom-left legend band (y=0.84h..0.99h, x=0.12w..0.28w)."""
    h, w = gray.shape
    sx0, sy0 = int(w * 0.12), int(h * 0.84)
    sx1, sy1 = int(w * 0.28), int(h * 0.995)
    sub = (gray[sy0:sy1, sx0:sx1] < 160).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        if area < 1500 or area > 40000 or max(bw, bh) < 280 or max(bw, bh) > 1200:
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
        if span < 280:
            continue
        c_pos = int((proj > p_hi - span * 0.35).sum())
        c_neg = int((proj < p_lo + span * 0.35).sum())
        if max(c_pos, c_neg) < min(c_pos, c_neg) * 1.6:
            continue
        if c_neg > c_pos:
            u = -u
            proj = -proj
            p_lo, p_hi = -p_hi, -p_lo
        # Measure angle strictly on thin shaft (tail 55%)
        shaft_mask = proj < p_hi - span * 0.45
        if shaft_mask.sum() > 100:
            sp = pts[shaft_mask]
            sm = sp.mean(axis=0)
            _, sevecs = np.linalg.eigh(np.cov((sp - sm).T))
            su = sevecs[:, -1]
            if su @ u < 0:
                su = -su
            u = su
        cw_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
        if abs(cw_deg) > 45.0:
            continue
        score = float(max(c_pos, c_neg)) / max(1, min(c_pos, c_neg)) * min(area, 20000)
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


def _process_one(s: str):
    gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    nl = detect_map_frame(gray)
    na = detect_north_arrow(gray)
    nom_scale = C.SHEETS[s]["nominal_scale_ft_per_in"]
    nom_px_per_ft = 300.0 / nom_scale
    vis = None
    if na:
        bx, by, bw, bh = na["bbox_px"]
        pad = 30
        crop = gray[max(0, by - pad):min(h, by + bh + pad),
                    max(0, bx - pad):min(w, bx + bw + pad)]
        vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        cx, cy = vis.shape[1] // 2, vis.shape[0] // 2
        ux, uy = na["dir_px"]
        cv2.arrowedLine(vis, (int(cx - ux * 150), int(cy - uy * 150)),
                        (int(cx + ux * 150), int(cy + uy * 150)), (0, 0, 255), 3, tipLength=0.15)
        vis = cv2.resize(vis, (180, 180))
        cv2.putText(vis, f"M{s} {na['cw_tilt_deg']:+.1f}d", (4, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    else:
        vis = np.full((180, 180, 3), 240, dtype=np.uint8)
        cv2.putText(vis, f"M{s} NONE", (6, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    m23_crop = None
    if s == "23":
        m23_crop = gray[int(h * 0.90):h, int(w * 0.62):int(w * 0.90)]
    return s, {
        "image_wh": [int(w), int(h)],
        "neatline_px": nl,
        "north_arrow": na,
        "nominal_scale_ft_per_in": nom_scale,
        "nominal_px_per_ft": nom_px_per_ft,
    }, vis, m23_crop


def main():
    C.ensure_dirs()
    out = {"sheets": {}}
    tiles = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for s, rec, vis, m23_crop in ex.map(_process_one, C.ALL_SHEETS):
            out["sheets"][s] = rec
            tiles[s] = vis
            na = rec["north_arrow"]
            print(f"map_{s:>2s}: nl={rec['neatline_px']} na_deg={na['cw_tilt_deg'] if na else None} bbox={na['bbox_px'] if na else None}", flush=True)
            if m23_crop is not None:
                cv2.imwrite(os.path.join(C.QA_DIR, "m23_title.png"), cv2.resize(m23_crop, (900, 220)))

    ordered = [tiles[s] for s in C.ALL_SHEETS]
    while len(ordered) < 30:
        ordered.append(np.full((180, 180, 3), 255, dtype=np.uint8))
    rows = [np.hstack(ordered[r * 6:(r + 1) * 6]) for r in range(5)]
    cv2.imwrite(os.path.join(C.QA_DIR, "north_arrows.png"), np.vstack(rows))

    cal_path = os.path.join(C.WORK_DIR, "calibration.json")
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
