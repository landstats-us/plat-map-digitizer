"""Extract lossless native 1-bit PNG rasters from Wellington PDF tax maps
and measure frame bounds, scale bar (exact px/ft), and north-arrow angle.

Outputs:
  * data/wellington/work/map_<s>.png          (upright-oriented? NO: native orientation!)
  * data/wellington/work/map_index.png
  * data/wellington/work/sheet_meta.json
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pymupdf

import config as C


def extract_native_png(pdf_path: str, out_path: str) -> tuple[int, int]:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    info = pg.get_image_info(xrefs=True)[0]
    xref = info["xref"]
    base = doc.extract_image(xref)
    assert base["ext"] == "png", f"Expected embedded png, got {base['ext']} in {pdf_path}"
    arr = np.frombuffer(base["image"], dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    # PDF image transform has negative d (y-scale) on these PDFlib scans, so raw PNG is stored bottom-up
    if info["transform"][3] < 0:
        img = cv2.flip(img, 0)
    # Ensure binary 0/255
    img = np.where(img < 128, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, img)
    return int(img.shape[1]), int(img.shape[0])


def detect_outer_frame_and_title_x(gray: np.ndarray) -> dict:
    """Detect the thick black inner border separating the map field from the right title block."""
    h, w = gray.shape
    dark = (gray < 128)

    # Scan horizontal slices for the rightmost vertical divider line (title block separator)
    # In SLF maps, title block is ~6-8% from the right edge (x ~ 0.90..0.96*w)
    col_sum = dark[int(h * 0.15) : int(h * 0.85), :].mean(axis=0)
    # Rightmost very strong line is the outer right frame (~0.97..0.995*w)
    # Second strongest line left of that (~0.90..0.95*w) is the title-block divider
    right_outer = np.where(col_sum[int(w * 0.95) :] > 0.65)[0]
    x_outer_r = int(w * 0.95) + int(right_outer[-1]) if len(right_outer) else w - 5

    div_band = np.where(col_sum[int(w * 0.88) : int(w * 0.96)] > 0.65)[0]
    x_title = int(w * 0.88) + int(div_band[0]) if len(div_band) else int(w * 0.925)

    left_outer = np.where(col_sum[: int(w * 0.08)] > 0.65)[0]
    x_outer_l = int(left_outer[0]) if len(left_outer) else 5

    row_sum = dark[:, int(w * 0.15) : int(w * 0.85)].mean(axis=1)
    top_outer = np.where(row_sum[: int(h * 0.08)] > 0.65)[0]
    y_outer_t = int(top_outer[0]) if len(top_outer) else 5
    bot_outer = np.where(row_sum[int(h * 0.92) :] > 0.65)[0]
    y_outer_b = int(h * 0.92) + int(bot_outer[-1]) if len(bot_outer) else h - 5

    return {
        "frame_l": x_outer_l,
        "frame_r": x_outer_r,
        "frame_t": y_outer_t,
        "frame_b": y_outer_b,
        "title_div_x": x_title,
        "frame_w": x_title - x_outer_l,
        "frame_h": y_outer_b - y_outer_t,
    }


def measure_scale_bar(gray: np.ndarray, title_x: int, scale_ft_per_in: float) -> dict:
    """Measure the SLF graphic scale bar width in the title block.
    Scale bar has 4 alternating black segments: 0-250-500-750 ft (rural) or 0-50-100-150 ft (village).
    Total width = 1.5 inches (750' at 1\"=500', 150' at 1\"=100', 2250' at 1\"=1500').
    """
    h, w = gray.shape
    # Scale bar sits around y = 0.65..0.77 * h inside [title_x, w]
    y0, y1 = int(h * 0.65), int(h * 0.77)
    x0 = title_x + 15
    roi = (gray[y0:y1, x0:w] < 128).astype(np.uint8)
    # Find tight horizontal band of solid alternating bars (rows with >120 black px)
    row_cov = roi.sum(axis=1)
    # Close tiny gaps between alternating 250' bars (each ~100 px) with wide horizontal kernel
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))
    cl = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cl, connectivity=8)
    best = None
    for i in range(1, n):
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if 200 <= cw <= 450 and 12 <= ch <= 60 and area > 2500:
            if best is None or cw > best[0]:
                best = (cw, ch, x0 + stats[i, cv2.CC_STAT_LEFT], y0 + stats[i, cv2.CC_STAT_TOP])
    if best is None:
        return {"bar_px": None, "px_per_ft": 200.0 / scale_ft_per_in}
    bx0, by0 = best[2] - x0, best[3] - y0
    sub = roi[max(0, by0 - 2) : by0 + best[1] + 2, max(0, bx0 - 4) : bx0 + best[0] + 4]
    col_cov = sub.sum(axis=0)
    xs = np.where(col_cov >= 4)[0]
    bar_px = int(xs[-1] - xs[0] + 1)
    total_ft = 1.5 * scale_ft_per_in
    return {
        "bar_px": bar_px,
        "bar_bbox": [int(best[2]), int(best[3]), int(best[0]), int(best[1])],
        "dpi_est": round(bar_px / 1.5, 2),
        "px_per_ft": round(bar_px / total_ft, 6),
    }


def measure_north_arrow(gray: np.ndarray, title_x: int) -> float:
    """Measure tilt angle (degrees CCW from vertical up) of the SLF north arrow in title block."""
    h, w = gray.shape
    y0, y1 = int(h * 0.40), int(h * 0.65)
    x0 = title_x + 15
    roi = (gray[y0:y1, x0:w] < 128).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cl = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cl, connectivity=8)
    # Largest component in title-block middle is the SLF north arrow (~900 px tall)
    best_i = 0
    best_h = 0
    for i in range(1, n):
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        if ch > best_h:
            best_h = ch
            best_i = i
    if best_i == 0 or best_h < 300:
        return 0.0
    mask = (lbl == best_i)
    ys, xs = np.where(mask)
    pts = np.column_stack([xs - xs.mean(), ys - ys.mean()])
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    v = vt[0]
    if v[1] > 0:  # ensure pointing UP (negative y)
        v = -v
    # Angle of arrow relative to straight up (0, -1):
    # arrow pointing slightly left of up (v[0] < 0) means map north is CCW from image up
    # so rotate image CW by atan2(-v[0], -v[1]) -> wait, let's record raw vector angle:
    # atan2(v[0], -v[1]) > 0 means arrow leans RIGHT of vertical (clockwise); < 0 means leans LEFT (CCW)
    lean_deg = float(np.degrees(np.arctan2(v[0], -v[1])))
    return round(lean_deg, 3)


def main() -> None:
    C.ensure_dirs()
    meta = {}
    items = [("index", C.INDEX_MAP_PDF, 1500.0)] + [
        (s, os.path.join(C.RAW_DIR, C.SHEETS[s]["pdf"]), C.SHEETS[s]["scale_ft_per_in"])
        for s in sorted(C.SHEETS, key=lambda k: int(k))
    ]
    for s, pdf_path, sc in items:
        out_png = os.path.join(C.WORK_DIR, f"map_{s}.png")
        extract_native_png(pdf_path, out_png)
        gray = cv2.imread(out_png, cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        frm = detect_outer_frame_and_title_x(gray)
        sb = measure_scale_bar(gray, frm["title_div_x"], sc)
        na = measure_north_arrow(gray, frm["title_div_x"])
        meta[s] = {
            "width": w,
            "height": h,
            "scale_ft_per_in": sc,
            **frm,
            **sb,
            "north_lean_deg": na,
        }
        print(
            f"Map {s:>5s}: {w}x{h}  title_x={frm['title_div_x']}  bar_px={sb['bar_px']}  "
            f"dpi={sb.get('dpi_est')}  px/ft={sb['px_per_ft']:.5f}  north_lean={na:+.2f} deg"
        )
    with open(C.SHEET_META_JSON, "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
