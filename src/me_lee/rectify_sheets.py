"""Rectify all 24 Lee, ME tax-map sheets (01..12 rural, 13..24 inset) to their outer mylar neatline.

Every James W. Sewall sheet on 36"x24" PDF (5400x3600 px @ 150 dpi) shares an outer rectangular
border frame (~4436 x 3484 px, starting around x=890). Detecting all 4 edges robustly de-skews
every scan to within ~0.01 deg while preserving exact 150 dpi physical scale.
"""
from __future__ import annotations
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import config as C

RECT_W = 4436
RECT_H = 3484


def _find_line(dark: np.ndarray, axis: int, lo: int, hi: int, side: int) -> tuple[float, float] | None:
    """Fit outer neatline border line.

    axis=0 -> horizontal (y = b + m*x), searching y in [lo, hi).
    axis=1 -> vertical   (x = b + m*y), searching x in [lo, hi).
    side=0 -> pick outermost (smallest index); side=1 -> pick largest index.
    """
    H, W = dark.shape
    pts_a, pts_b = [], []
    if axis == 0:
        x_start, x_end = int(W * 0.22), int(W * 0.94)
        n_strips = 28
        for k in range(n_strips):
            xa = x_start + int(k * (x_end - x_start) / n_strips)
            xb = x_start + int((k + 1) * (x_end - x_start) / n_strips)
            strip = dark[lo:hi, xa:xb]
            prof = strip.mean(axis=1)
            hits = np.where(prof > 0.30)[0]
            if len(hits) == 0:
                continue
            idx = hits[0] if side == 0 else hits[-1]
            # Find band center
            j = idx
            if side == 0:
                while j + 1 < len(prof) and prof[j + 1] > 0.20 and (j - idx) < 15:
                    j += 1
            else:
                while j - 1 >= 0 and prof[j - 1] > 0.20 and (idx - j) < 15:
                    j -= 1
            pts_a.append(0.5 * (xa + xb))
            pts_b.append(lo + 0.5 * (idx + j))
    else:
        y_start, y_end = int(H * 0.08), int(H * 0.92)
        n_strips = 24
        for k in range(n_strips):
            ya = y_start + int(k * (y_end - y_start) / n_strips)
            yb = y_start + int((k + 1) * (y_end - y_start) / n_strips)
            strip = dark[ya:yb, lo:hi]
            prof = strip.mean(axis=0)
            hits = np.where(prof > 0.30)[0]
            if len(hits) == 0:
                continue
            idx = hits[0] if side == 0 else hits[-1]
            j = idx
            if side == 0:
                while j + 1 < len(prof) and prof[j + 1] > 0.20 and (j - idx) < 15:
                    j += 1
            else:
                while j - 1 >= 0 and prof[j - 1] > 0.20 and (idx - j) < 15:
                    j -= 1
            pts_a.append(0.5 * (ya + yb))
            pts_b.append(lo + 0.5 * (idx + j))

    if len(pts_a) < 6:
        return None
    a, b = np.array(pts_a), np.array(pts_b)
    # RANSAC-like consensus: find best pair-based consensus line to beat any page skew
    best_inliers = None
    best_coef = None
    for i in range(0, len(a), max(1, len(a) // 10)):
        for j in range(i + 2, len(a), max(1, len(a) // 8)):
            if abs(a[j] - a[i]) < 200:
                continue
            m = (b[j] - b[i]) / (a[j] - a[i])
            if abs(m) > 0.05:  # max ~2.9 deg skew
                continue
            bb = b[i] - m * a[i]
            resid = np.abs(b - (bb + m * a))
            inl = resid < 5.0
            if best_inliers is None or inl.sum() > best_inliers.sum():
                best_inliers = inl
                best_coef = (bb, m)
    if best_inliers is None or best_inliers.sum() < 5:
        med = np.median(b)
        best_inliers = np.abs(b - med) < 30
    coef = np.polyfit(a[best_inliers], b[best_inliers], 1)
    # One more tight refit
    resid = np.abs(b - np.polyval(coef, a))
    tight = resid < max(3.5, np.percentile(resid[best_inliers], 80) * 1.8)
    if tight.sum() >= 5:
        coef = np.polyfit(a[tight], b[tight], 1)
    return float(coef[1]), float(coef[0])


def _intersect(h_line: tuple[float, float], v_line: tuple[float, float]) -> tuple[float, float]:
    bh, mh = h_line
    bv, mv = v_line
    denom = 1.0 - mh * mv
    y = (bh + mh * bv) / denom
    x = bv + mv * y
    return (float(x), float(y))


def detect_neatline(gray: np.ndarray) -> tuple[np.ndarray, dict]:
    dark = (gray < 175).astype(np.uint8)
    H, W = gray.shape
    top = _find_line(dark, axis=0, lo=0, hi=180, side=0)
    bot = _find_line(dark, axis=0, lo=H - 180, hi=H, side=1)
    left = _find_line(dark, axis=1, lo=650, hi=1150, side=0)
    right = _find_line(dark, axis=1, lo=W - 260, hi=W, side=1)
    if None in (top, bot, left, right):
        raise RuntimeError(f"Failed neatline detect: top={top} bot={bot} left={left} right={right}")
    tl = _intersect(top, left)
    tr = _intersect(top, right)
    br = _intersect(bot, right)
    bl = _intersect(bot, left)
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    w_top = math.hypot(tr[0] - tl[0], tr[1] - tl[1])
    w_bot = math.hypot(br[0] - bl[0], br[1] - bl[1])
    h_lft = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
    h_rgt = math.hypot(br[0] - tr[0], br[1] - tr[1])
    skew_deg = math.degrees(math.atan2(top[1], 1.0))
    return quad, {
        "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in quad],
        "w_px": round(0.5 * (w_top + w_bot), 2),
        "h_px": round(0.5 * (h_lft + h_rgt), 2),
        "w_diff": round(abs(w_top - w_bot), 2),
        "h_diff": round(abs(h_lft - h_rgt), 2),
        "skew_deg": round(skew_deg, 4),
    }


def process_one(sheet: str) -> dict:
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(C.raster_path(sheet))
    quad, info = detect_neatline(gray)
    dst = np.array([
        [0, 0],
        [RECT_W - 1, 0],
        [RECT_W - 1, RECT_H - 1],
        [0, RECT_H - 1],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    rect = cv2.warpPerspective(gray, M, (RECT_W, RECT_H), flags=cv2.INTER_LINEAR, borderValue=255)
    cv2.imwrite(C.rect_path(sheet), rect)
    info["sheet"] = sheet
    info["kind"] = C.SHEETS[sheet]["kind"]
    return info


def main():
    C.ensure_dirs()
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(process_one, targets))
    rep_path = os.path.join(C.WORK_DIR, "rectify_report.json")
    existing = json.load(open(rep_path)) if os.path.exists(rep_path) and len(targets) < len(C.ALL_SHEETS) else {}
    for r in results:
        existing[r["sheet"]] = r
    with open(rep_path, "w") as f:
        json.dump(existing, f, indent=2)
    for r in sorted(results, key=lambda z: int(z["sheet"])):
        print(f"  {r['sheet']} ({r['kind']:5s}): w={r['w_px']:7.1f} (Δ{r['w_diff']:4.1f}) h={r['h_px']:7.1f} (Δ{r['h_diff']:4.1f}) skew={r['skew_deg']:+.3f}°")


if __name__ == "__main__":
    main()
