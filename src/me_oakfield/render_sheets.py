"""Stage 1: Render all 27 Oakfield tax-map PDFs at native 150 dpi grayscale,
detect the outer dark neatline frame, deskew if needed, normalize background illumination,
and write data/oakfield/work/calibration.json.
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
    H, W = gray.shape
    s = 2
    small = cv2.resize(gray, (W // s, H // s), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    # Local adaptive normalization removes folded-paper gray shading on the borders!
    bg = cv2.GaussianBlur(small, (0, 0), 31)
    norm = np.clip(small.astype(np.float32) / np.maximum(bg.astype(np.float32), 40.0) * 240.0, 0, 255).astype(np.uint8)
    ink = (norm < 185).astype(np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kern)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    best_id = None
    best_span = 0.0
    for cid in range(1, n):
        bw, bh = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
        bx, by = stats[cid, cv2.CC_STAT_LEFT], stats[cid, cv2.CC_STAT_TOP]
        # Skip whole-image border artifacts if any
        span = bw / sw + bh / sh
        if bw > 0.70 * sw and bh > 0.70 * sh and span > best_span:
            best_span = span
            best_id = cid
    if best_id is None:
        return 0.0, [0, 0, W, H], []

    mask = (lbl == best_id).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(np.float64) * s

    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    fw, fh = x1 - x0, y1 - y0

    top_pts = pts[(pts[:, 1] < y0 + 0.06 * fh) & (pts[:, 0] > x0 + 0.2 * fw) & (pts[:, 0] < x1 - 0.2 * fw)]
    bot_pts = pts[(pts[:, 1] > y1 - 0.06 * fh) & (pts[:, 0] > x0 + 0.2 * fw) & (pts[:, 0] < x1 - 0.2 * fw)]
    lft_pts = pts[(pts[:, 0] < x0 + 0.06 * fw) & (pts[:, 1] > y0 + 0.2 * fh) & (pts[:, 1] < y1 - 0.2 * fh)]
    rgt_pts = pts[(pts[:, 0] > x1 - 0.06 * fw) & (pts[:, 1] > y0 + 0.2 * fh) & (pts[:, 1] < y1 - 0.2 * fh)]

    def edge_angle_h(ep, is_top):
        if len(ep) < 40:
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
        m, c = np.polyfit(xs, ys, 1)
        res = np.abs(ys - (m * xs + c))
        keep = res < max(8.0, np.median(res) * 3.0)
        if keep.sum() >= 8:
            m, _ = np.polyfit(xs[keep], ys[keep], 1)
        return float(np.degrees(np.arctan(m)))

    def edge_angle_v(ep, is_left):
        if len(ep) < 40:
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
        keep = res < max(8.0, np.median(res) * 3.0)
        if keep.sum() >= 8:
            m, _ = np.polyfit(ys[keep], xs[keep], 1)
        return float(-np.degrees(np.arctan(m)))

    angs = [
        a for a in (
            edge_angle_h(top_pts, True),
            edge_angle_h(bot_pts, False),
            edge_angle_v(lft_pts, True),
            edge_angle_v(rgt_pts, False),
        )
        if a is not None and abs(a) < 1.5
    ]
    skew_deg = float(np.median(angs)) if angs else 0.0
    return skew_deg, [int(x0), int(y0), int(x1), int(y1)], angs


def _normalize_bg(gray: np.ndarray) -> np.ndarray:
    """Flat-field normalize grayscale scan so paper folds/shadows don't threshold as ink."""
    bg = cv2.GaussianBlur(gray, (0, 0), 55)
    norm = np.clip(gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 60.0) * 245.0, 0, 255).astype(np.uint8)
    return norm


def _tight_frame_after_deskew(norm: np.ndarray):
    H, W = norm.shape
    ink = (norm < 195).astype(np.uint8)
    # Dilate slightly so a thin slightly-tilted neatline shows a strong peak in row/col sums
    ink_d = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    row_sum = ink_d.sum(axis=1)
    col_sum = ink_d.sum(axis=0)
    # Search inside outer 12% margin for the INNER neatline closest to the drawing
    top_band = np.where(row_sum[: int(H * 0.10)] > W * 0.35)[0]
    bot_band = np.where(row_sum[int(H * 0.90):] > W * 0.35)[0] + int(H * 0.90)
    lft_band = np.where(col_sum[: int(W * 0.12)] > H * 0.35)[0]
    rgt_band = np.where(col_sum[int(W * 0.90):] > H * 0.35)[0] + int(W * 0.90)
    # Prefer the neatline frame that gives ~4350x3450 px (pick outermost inner edge with margin >= 10 px if present)
    top = int(top_band[-1]) if len(top_band) else 60
    bot = int(bot_band[0]) if len(bot_band) else H - 60
    lft = int(lft_band[-1]) if len(lft_band) else 220
    rgt = int(rgt_band[0]) if len(rgt_band) else W - 120
    # Guard against picking the paper edge vs neatline
    if top < 20:
        inner_t = top_band[top_band >= 20]
        top = int(inner_t[-1]) if len(inner_t) else 60
    if bot > H - 20:
        inner_b = bot_band[bot_band <= H - 20]
        bot = int(inner_b[0]) if len(inner_b) else H - 60
    if lft < 80:
        inner_l = lft_band[lft_band >= 80]
        lft = int(inner_l[-1]) if len(inner_l) else 220
    if rgt > W - 20:
        inner_r = rgt_band[rgt_band <= W - 20]
        rgt = int(inner_r[0]) if len(inner_r) else W - 120
    return [lft, top, rgt, bot]


def render_all(sheets: list[str] | None = None):
    cv2.setNumThreads(2)
    C.ensure_dirs()
    cal = json.load(open(CAL_JSON)) if os.path.exists(CAL_JSON) else {}
    targets = sheets or C.ALL_SHEETS

    for s in targets:
        info = C.SHEETS[s]
        doc = pymupdf.open(info["pdf"])
        page = doc[0]
        pix = page.get_pixmap(dpi=int(round(C.NOMINAL_DPI)), colorspace=pymupdf.csGRAY, alpha=False)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
        H, W = gray.shape

        skew_deg, raw_box, angs = _detect_neatline(gray)
        if abs(skew_deg) > 0.03:
            M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), skew_deg, 1.0)
            gray = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=245)

        norm = _normalize_bg(gray)
        frame_box = _tight_frame_after_deskew(norm)

        # Save grayscale flat-field normalized PNG (preserves anti-aliasing for both OCR and linework!)
        out_path = C.rect_image_path(s)
        cv2.imwrite(out_path, norm, [cv2.IMWRITE_PNG_COMPRESSION, 2])

        # Also save a clean binary preview count to sanity check threshold
        title_y = frame_box[3] - 260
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
        }
        with open(CAL_JSON, "w") as f:
            json.dump(cal, f, indent=2)
        print(
            f"map_{s:>3s} ({info['kind']:10s} 1\"={info['nominal_scale_ft_per_in']:.0f}'): "
            f"{W}x{H} skew={skew_deg:+.3f}° frame={frame_box} wh={cal[s]['frame_wh']}",
            flush=True,
        )

    print(f"Wrote {CAL_JSON}")


if __name__ == "__main__":
    render_all(sys.argv[1:] or None)
