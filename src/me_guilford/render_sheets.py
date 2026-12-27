"""Stage 1: Render all 20 Guilford tax-map PDF pages at native 400.02 dpi (baking in CAI vector
revision white-outs/lines), detect outer neatline frame, deskew if skewed, and write calibration.json.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
import pymupdf
import config as C

CAL_JSON = os.path.join(C.WORK_DIR, "calibration.json")


def _detect_neatline(gray: np.ndarray):
    """Detect outer dark neatline quadrilateral via connected components on border frame."""
    H, W = gray.shape
    # Downscale 4x for fast frame detection
    s = 4
    small = cv2.resize(gray, (W // s, H // s), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    ink = (small < 200).astype(np.uint8)
    # Close small scan breaks along the long neatline
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kern)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    best_id = None
    best_span = 0.0
    for cid in range(1, n):
        bw, bh = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
        span = bw / sw + bh / sh
        if bw > 0.7 * sw and bh > 0.7 * sh and span > best_span:
            best_span = span
            best_id = cid
    if best_id is None:
        return 0.0, [0, 0, W, H], [0, 0, W, H]

    mask = (lbl == best_id).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(np.float64) * s

    # Extract top/bottom/left/right edge points to fit straight lines and get exact skew angle
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    fw, fh = x1 - x0, y1 - y0

    # Points along central 60% of each edge
    top_pts = pts[(pts[:, 1] < y0 + 0.06 * fh) & (pts[:, 0] > x0 + 0.2 * fw) & (pts[:, 0] < x1 - 0.2 * fw)]
    bot_pts = pts[(pts[:, 1] > y1 - 0.06 * fh) & (pts[:, 0] > x0 + 0.2 * fw) & (pts[:, 0] < x1 - 0.2 * fw)]
    lft_pts = pts[(pts[:, 0] < x0 + 0.06 * fw) & (pts[:, 1] > y0 + 0.2 * fh) & (pts[:, 1] < y1 - 0.2 * fh)]
    rgt_pts = pts[(pts[:, 0] > x1 - 0.06 * fw) & (pts[:, 1] > y0 + 0.2 * fh) & (pts[:, 1] < y1 - 0.2 * fh)]

    # Use outer envelope (min y per x bin for top, max y per x bin for bot, etc.) to avoid interior lines attached to frame
    def edge_angle_h(ep, is_top):
        if len(ep) < 50:
            return None
        bins = np.linspace(ep[:, 0].min(), ep[:, 0].max(), 60)
        xs, ys = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            sel = ep[(ep[:, 0] >= b0) & (ep[:, 0] < b1)]
            if len(sel) >= 1:
                xs.append(float(np.median(sel[:, 0])))
                ys.append(float(sel[:, 1].min() if is_top else sel[:, 1].max()))
        if len(xs) < 10:
            return None
        xs, ys = np.array(xs), np.array(ys)
        # Robust RANSAC-like trim: initial median slope
        m, c = np.polyfit(xs, ys, 1)
        res = np.abs(ys - (m * xs + c))
        keep = res < max(12.0, np.median(res) * 3.0)
        if keep.sum() >= 8:
            m, _ = np.polyfit(xs[keep], ys[keep], 1)
        return float(np.degrees(np.arctan(m)))

    def edge_angle_v(ep, is_left):
        if len(ep) < 50:
            return None
        bins = np.linspace(ep[:, 1].min(), ep[:, 1].max(), 60)
        xs, ys = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            sel = ep[(ep[:, 1] >= b0) & (ep[:, 1] < b1)]
            if len(sel) >= 1:
                ys.append(float(np.median(sel[:, 1])))
                xs.append(float(sel[:, 0].min() if is_left else sel[:, 0].max()))
        if len(xs) < 10:
            return None
        xs, ys = np.array(xs), np.array(ys)
        m, c = np.polyfit(ys, xs, 1)
        res = np.abs(xs - (m * ys + c))
        keep = res < max(12.0, np.median(res) * 3.0)
        if keep.sum() >= 8:
            m, _ = np.polyfit(ys[keep], xs[keep], 1)
        # dx/dy = -tan(skew) for vertical line rotated clockwise by skew
        return float(-np.degrees(np.arctan(m)))

    angs = [
        a for a in (
            edge_angle_h(top_pts, True),
            edge_angle_h(bot_pts, False),
            edge_angle_v(lft_pts, True),
            edge_angle_v(rgt_pts, False),
        )
        if a is not None and abs(a) < 5.0
    ]
    skew_deg = float(np.median(angs)) if angs else 0.0
    return skew_deg, [int(x0), int(y0), int(x1), int(y1)], angs


def _tight_frame_after_deskew(gray: np.ndarray):
    H, W = gray.shape
    ink = (gray < 200).astype(np.uint8)
    # Row/col sums near edges to locate the 4 neatline borders cleanly
    row_sum = ink.sum(axis=1)
    col_sum = ink.sum(axis=0)
    top = int(np.argmax(row_sum[: int(H * 0.08)] > W * 0.45)) if (row_sum[: int(H * 0.08)] > W * 0.45).any() else 0
    bot_slice = row_sum[int(H * 0.90):] > W * 0.45
    bot = int(H * 0.90) + (len(bot_slice) - 1 - int(np.argmax(bot_slice[::-1]))) if bot_slice.any() else H - 1
    lft = int(np.argmax(col_sum[: int(W * 0.08)] > H * 0.45)) if (col_sum[: int(W * 0.08)] > H * 0.45).any() else 0
    rgt_slice = col_sum[int(W * 0.90):] > H * 0.45
    rgt = int(W * 0.90) + (len(rgt_slice) - 1 - int(np.argmax(rgt_slice[::-1]))) if rgt_slice.any() else W - 1
    return [lft, top, rgt, bot]


def render_all(sheets: list[str] | None = None):
    cv2.setNumThreads(2)
    C.ensure_dirs()
    doc = pymupdf.open(C.COMBINED_PDF)
    cal = json.load(open(CAL_JSON)) if os.path.exists(CAL_JSON) else {}
    targets = sheets or C.ALL_SHEETS

    for s in targets:
        info = C.SHEETS[s]
        page = doc[info["page"] - 1]
        imgs = page.get_images(full=True)
        img_rect = page.get_image_rects(imgs[0][0])[0]
        clip = img_rect & page.rect
        pix = page.get_pixmap(dpi=int(round(C.NOMINAL_DPI)), clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
        H, W = gray.shape

        skew_deg, raw_box, angs = _detect_neatline(gray)
        if abs(skew_deg) > 0.02:
            center = (W / 2.0, H / 2.0)
            M = cv2.getRotationMatrix2D(center, skew_deg, 1.0)
            gray = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=255)

        frame_box = _tight_frame_after_deskew(gray)
        _, gray = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        out_path = C.rect_image_path(s)
        cv2.imwrite(out_path, gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        title_y = frame_box[3] - 780
        cal[s] = {
            "sheet": s,
            "kind": info["kind"],
            "rect_path": out_path,
            "width": int(W),
            "height": int(H),
            "skew_deg_corrected": round(skew_deg, 4),
            "edge_angles": [round(a, 4) for a in angs],
            "raw_frame_box": raw_box,
            "frame_box": frame_box,
            "frame_wh": [frame_box[2] - frame_box[0], frame_box[3] - frame_box[1]],
            "title_y": int(title_y),
            "nominal_dpi": C.NOMINAL_DPI,
            "nominal_scale_ft_per_in": info["nominal_scale_ft_per_in"],
            "nominal_px_per_ft": round(info["nominal_px_per_ft"], 5),
            "has_pdf_revisions": s in C.REVISED_SHEETS,
        }
        with open(CAL_JSON, "w") as f:
            json.dump(cal, f, indent=2)
        print(
            f"map_{int(s):02d} ({info['kind']:10s} 1\"={info['nominal_scale_ft_per_in']:.0f}'): "
            f"{W}x{H} skew={skew_deg:+.3f}° frame={frame_box} wh={cal[s]['frame_wh']} rev={s in C.REVISED_SHEETS}",
            flush=True,
        )

    print(f"Wrote {CAL_JSON}")


if __name__ == "__main__":
    args = sys.argv[1:]
    render_all(args or None)
