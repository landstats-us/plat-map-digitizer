"""Render all 53 Montville, ME tax-map scan pages and perspective-rectify each to its neatline box.

Every page (2..54 of montville_2021_tax_maps.pdf) has a crisp black rectangular neatline
border around the 1"=200' Austin Engineering map frame. We detect the 4 exact outer
corners of that frame and warp to canonical (RECT_W x RECT_H) lossless grayscale PNGs.
"""
from __future__ import annotations
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pymupdf
import config as C


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Return [TL, TR, BR, BL] float32 array."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)


def _find_border_line(mask: np.ndarray, axis: int, side: int) -> tuple[float, float] | None:
    """Fit a robust straight line to the outer neatline edge using peak row/col dark runs.

    axis=0 -> horizontal line (top: side=0, bottom: side=1)
    axis=1 -> vertical line   (left: side=0, right: side=1)
    Returns (pos_at_0, slope) where coord = pos_at_0 + slope * orthogonal_coord.
    """
    H, W = mask.shape
    if axis == 0:
        # Divide image width into 24 strips, sample y of darkest band in outer 10%
        n_strips = 24
        xs, ys = [], []
        lo, hi = (0, int(H * 0.12)) if side == 0 else (int(H * 0.88), H)
        for k in range(1, n_strips - 1):
            x0 = int(k * W / n_strips)
            x1 = int((k + 1) * W / n_strips)
            strip = mask[lo:hi, x0:x1]
            prof = strip.mean(axis=1)
            # Outer-most strong dark line (neatline is ~50%+ dark across the strip)
            hits = np.where(prof > 0.35)[0]
            if len(hits) == 0:
                continue
            y_idx = hits[0] if side == 0 else hits[-1]
            # Refine to center of that dark band
            if side == 0:
                j = y_idx
                while j + 1 < len(prof) and prof[j + 1] > 0.25 and (j - y_idx) < 20:
                    j += 1
                y_c = lo + 0.5 * (y_idx + j)
            else:
                j = y_idx
                while j - 1 >= 0 and prof[j - 1] > 0.25 and (y_idx - j) < 20:
                    j -= 1
                y_c = lo + 0.5 * (y_idx + j)
            xs.append(0.5 * (x0 + x1))
            ys.append(y_c)
        if len(xs) < 6:
            return None
        xs, ys = np.array(xs), np.array(ys)
        # Robust IRLS / trimmed line fit
        med = np.median(ys)
        keep = np.abs(ys - med) < 40
        for _ in range(3):
            if keep.sum() < 4:
                return None
            coef = np.polyfit(xs[keep], ys[keep], 1)
            resid = np.abs(ys - np.polyval(coef, xs))
            keep = resid < max(4.0, np.percentile(resid[keep], 80) * 2.0)
        coef = np.polyfit(xs[keep], ys[keep], 1)
        return float(coef[1]), float(coef[0])
    else:
        n_strips = 18
        xs, ys = [], []
        lo, hi = (0, int(W * 0.12)) if side == 0 else (int(W * 0.88), W)
        for k in range(1, n_strips - 1):
            y0 = int(k * H / n_strips)
            y1 = int((k + 1) * H / n_strips)
            strip = mask[y0:y1, lo:hi]
            prof = strip.mean(axis=0)
            hits = np.where(prof > 0.35)[0]
            if len(hits) == 0:
                continue
            x_idx = hits[0] if side == 0 else hits[-1]
            if side == 0:
                j = x_idx
                while j + 1 < len(prof) and prof[j + 1] > 0.25 and (j - x_idx) < 20:
                    j += 1
                x_c = lo + 0.5 * (x_idx + j)
            else:
                j = x_idx
                while j - 1 >= 0 and prof[j - 1] > 0.25 and (x_idx - j) < 20:
                    j -= 1
                x_c = lo + 0.5 * (x_idx + j)
            ys.append(0.5 * (y0 + y1))
            xs.append(x_c)
        if len(xs) < 6:
            return None
        xs, ys = np.array(xs), np.array(ys)
        med = np.median(xs)
        keep = np.abs(xs - med) < 40
        for _ in range(3):
            if keep.sum() < 4:
                return None
            coef = np.polyfit(ys[keep], xs[keep], 1)
            resid = np.abs(xs - np.polyval(coef, ys))
            keep = resid < max(4.0, np.percentile(resid[keep], 80) * 2.0)
        coef = np.polyfit(ys[keep], xs[keep], 1)
        return float(coef[1]), float(coef[0])


def _intersect(h_line: tuple[float, float], v_line: tuple[float, float]) -> tuple[float, float]:
    """Intersect y = b_h + m_h * x and x = b_v + m_v * y."""
    bh, mh = h_line
    bv, mv = v_line
    denom = 1.0 - mh * mv
    y = (bh + mh * bv) / denom
    x = bv + mv * y
    return (float(x), float(y))


def detect_neatline(gray: np.ndarray) -> tuple[np.ndarray, dict]:
    dark = (gray < 170).astype(np.uint8)
    top = _find_border_line(dark, axis=0, side=0)
    bot = _find_border_line(dark, axis=0, side=1)
    left = _find_border_line(dark, axis=1, side=0)
    right = _find_border_line(dark, axis=1, side=1)
    if None in (top, bot, left, right):
        raise RuntimeError(f"Failed to detect all 4 neatline borders: top={top} bot={bot} left={left} right={right}")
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
    info = {
        "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in quad],
        "w_px": round(0.5 * (w_top + w_bot), 2),
        "h_px": round(0.5 * (h_lft + h_rgt), 2),
        "w_diff": round(abs(w_top - w_bot), 2),
        "h_diff": round(abs(h_lft - h_rgt), 2),
        "aspect": round((0.5 * (w_top + w_bot)) / max(1.0, 0.5 * (h_lft + h_rgt)), 5),
        "skew_deg": round(skew_deg, 4),
    }
    return quad, info


def process_one(sheet: str) -> dict:
    spec = C.SHEETS[sheet]
    doc = pymupdf.open(C.MAPS_PDF)
    pg = doc[spec["pdf_page"]]
    pix = pg.get_pixmap(dpi=C.RENDER_DPI, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    doc.close()

    quad, info = detect_neatline(gray)
    dst = np.array([
        [0, 0],
        [C.RECT_W - 1, 0],
        [C.RECT_W - 1, C.RECT_H - 1],
        [0, C.RECT_H - 1],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    rect = cv2.warpPerspective(gray, M, (C.RECT_W, C.RECT_H), flags=cv2.INTER_LINEAR, borderValue=255)
    out_p = C.rect_path(sheet)
    cv2.imwrite(out_p, rect)
    info["sheet"] = sheet
    info["pdf_page"] = spec["pdf_page"]
    info["src_size"] = [pix.width, pix.height]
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
    aspects = [r["aspect"] for r in results]
    widths = [r["w_px"] for r in results]
    heights = [r["h_px"] for r in results]
    skews = [abs(r["skew_deg"]) for r in results]
    print(
        f"Rectified {len(results)} sheets -> {C.RECT_DIR}\n"
        f"  w_px:   min={min(widths):.1f} med={np.median(widths):.1f} max={max(widths):.1f}\n"
        f"  h_px:   min={min(heights):.1f} med={np.median(heights):.1f} max={max(heights):.1f}\n"
        f"  aspect: min={min(aspects):.4f} med={np.median(aspects):.4f} max={max(aspects):.4f}\n"
        f"  skew:   max={max(skews):.3f} deg"
    )
    bad = [r for r in results if abs(r["aspect"] - np.median(aspects)) > 0.02 or r["w_diff"] > 25 or r["h_diff"] > 25]
    if bad:
        print("  OUTLIERS:", [(r["sheet"], r["aspect"], r["w_px"], r["h_px"], r["w_diff"], r["h_diff"]) for r in bad])


if __name__ == "__main__":
    main()
