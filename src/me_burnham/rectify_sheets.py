"""Deskew all 22 Burnham tax map sheets using left/right/bottom neatlines (preserving aspect ratio).

The PDF scans have crisp left, right, and bottom neatline borders with ~0.4-0.9 deg clockwise
scanner skew (and the top neatline is clipped at the scan edge on several sheets).
Using a pure rigid rotation from the left & right neatlines removes skew without warping
geometry or aspect ratio.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
import config as C


def _fit_edge(dark: np.ndarray, axis: int, side: int) -> tuple[float, float] | None:
    """Fit a straight line to an unbroken left/right/bottom outer neatline border.

    axis=1: vertical border x = b + m * y  (side=0 left, side=1 right)
    axis=0: horizontal border y = b + m * x (side=1 bottom)
    """
    H, W = dark.shape
    pts_x, pts_y = [], []
    if axis == 1:
        lo, hi = (int(W * 0.05), int(W * 0.18)) if side == 0 else (int(W * 0.82), int(W * 0.95))
        for y in range(int(H * 0.15), int(H * 0.88), 20):
            band = dark[y - 2 : y + 3, lo:hi].max(axis=0)
            hits = np.where(band > 0)[0]
            if len(hits) == 0:
                continue
            x = lo + (hits[0] if side == 0 else hits[-1])
            pts_y.append(float(y))
            pts_x.append(float(x))
        if len(pts_y) < 30:
            return None
        ys, xs = np.array(pts_y), np.array(pts_x)
        # Robust line fit via median-of-slopes + IRLS
        med_x = np.median(xs)
        keep = np.abs(xs - med_x) < 120
        for _ in range(5):
            if keep.sum() < 20:
                return None
            coef = np.polyfit(ys[keep], xs[keep], 1)
            resid = np.abs(xs - np.polyval(coef, ys))
            thr = max(3.0, float(np.percentile(resid[keep], 70)) * 2.0)
            keep = resid < thr
        coef = np.polyfit(ys[keep], xs[keep], 1)
        rms = float(np.sqrt(np.mean((xs[keep] - np.polyval(coef, ys[keep])) ** 2)))
        return float(coef[1]), float(coef[0]), rms, int(keep.sum())
    else:
        lo, hi = int(H * 0.90), H
        for x in range(int(W * 0.15), int(W * 0.85), 25):
            band = dark[lo:hi, x - 2 : x + 3].max(axis=1)
            hits = np.where(band > 0)[0]
            if len(hits) == 0:
                continue
            y = lo + hits[-1]
            pts_x.append(float(x))
            pts_y.append(float(y))
        if len(pts_x) < 30:
            return None
        xs, ys = np.array(pts_x), np.array(pts_y)
        med_y = np.median(ys)
        keep = np.abs(ys - med_y) < 100
        for _ in range(5):
            if keep.sum() < 20:
                return None
            coef = np.polyfit(xs[keep], ys[keep], 1)
            resid = np.abs(ys - np.polyval(coef, xs))
            thr = max(3.0, float(np.percentile(resid[keep], 70)) * 2.0)
            keep = resid < thr
        coef = np.polyfit(xs[keep], ys[keep], 1)
        rms = float(np.sqrt(np.mean((ys[keep] - np.polyval(coef, xs[keep])) ** 2)))
        return float(coef[1]), float(coef[0]), rms, int(keep.sum())


def deskew_page(src_path: str, dst_path: str) -> dict:
    gray = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Cannot read {src_path}")
    H, W = gray.shape
    dark = (gray < 180).astype(np.uint8)
    left = _fit_edge(dark, axis=1, side=0)
    right = _fit_edge(dark, axis=1, side=1)
    bot = _fit_edge(dark, axis=0, side=1)

    angles = []
    if left:
        # x = b + m*y -> vertical tilts by atan(m); counter-rotate by -atan(m)
        # Note: in cv2 getRotationMatrix2D, positive angle is CCW.
        # If line has dx/dy = -0.013 (tilts CW: top is further right than bottom),
        # we need CCW rotation of +atan(0.013) = -atan(dx/dy) to make it vertical.
        angles.append(math.degrees(math.atan(-left[1])))
    if right:
        angles.append(math.degrees(math.atan(-right[1])))
    # Use vertical borders primarily (longer & cleanest); compare with bottom
    rot_ccw = float(np.mean(angles)) if angles else 0.0
    bot_ang = math.degrees(math.atan(bot[1])) if bot else None

    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_ccw, 1.0)
    rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # Locate rotated neatline bounds in x and bottom y to record exact frame box (keep full image for safety)
    dark_r = (rot < 180).astype(np.uint8)
    left_r = _fit_edge(dark_r, axis=1, side=0)
    right_r = _fit_edge(dark_r, axis=1, side=1)
    bot_r = _fit_edge(dark_r, axis=0, side=1)
    lx = int(round(left_r[0] + left_r[1] * H / 2)) if left_r else 0
    rx = int(round(right_r[0] + right_r[1] * H / 2)) if right_r else W - 1
    by = int(round(bot_r[0] + bot_r[1] * W / 2)) if bot_r else H - 1

    cv2.imwrite(dst_path, rot)
    return {
        "ok": left is not None and right is not None,
        "rot_ccw_deg": round(rot_ccw, 4),
        "bot_ang_deg": round(bot_ang, 4) if bot_ang is not None else None,
        "left_rms": round(left[2], 2) if left else None,
        "right_rms": round(right[2], 2) if right else None,
        "bot_rms": round(bot[2], 2) if bot else None,
        "frame_x0": lx,
        "frame_x1": rx,
        "frame_y1": by,
        "frame_w": rx - lx,
        "shape": [H, W],
        "M_rot": [[float(v) for v in row] for row in M],
    }


def main():
    C.ensure_dirs()
    report = {}
    idx_src = os.path.join(C.SHEETS_DIR, "page_01.png")
    idx_dst = os.path.join(C.RECT_DIR, "index.png")
    report["index"] = deskew_page(idx_src, idx_dst)
    print(f"index: ok={report['index']['ok']} rot_ccw={report['index']['rot_ccw_deg']:+.3f}° bot={report['index']['bot_ang_deg']} rms=({report['index']['left_rms']},{report['index']['right_rms']}) w={report['index']['frame_w']}")

    for m in C.ALL_MAPS:
        src = C.sheet_raw_path(m)
        dst = C.sheet_rect_path(m)
        info = deskew_page(src, dst)
        report[m] = info
        print(f"map_{int(m):02d}: ok={info['ok']} rot_ccw={info['rot_ccw_deg']:+.3f}° bot={info['bot_ang_deg']} rms=({info['left_rms']},{info['right_rms']}) x=[{info['frame_x0']},{info['frame_x1']}] y1={info['frame_y1']} w={info['frame_w']}")

    with open(os.path.join(C.WORK_DIR, "rectify_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
