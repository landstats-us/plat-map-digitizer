"""Extract all 24 upright 1-bit tax-map sheets + index sheet from the 2025 PDF and measure metadata."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import pymupdf
import config as C


def detect_neatline(gray: np.ndarray) -> dict:
    """Detect the inner map frame rectangle (above title strip at y~2050)."""
    H, W = gray.shape
    ink = (gray < 128).astype(np.uint8)
    h_prof = ink.sum(axis=1)
    v_prof = ink.sum(axis=0)

    top_cands = np.where(h_prof[:200] > 700)[0]
    bot_cands = np.where(h_prof[1980:2090] > 700)[0] + 1980
    left_cands = np.where(v_prof[:200] > 600)[0]
    right_cands = np.where(v_prof[3150:] > 600)[0] + 3150

    y0 = int(top_cands[0]) if len(top_cands) else 34
    y1 = int(bot_cands[0]) if len(bot_cands) else 2050
    x0 = int(left_cands[0]) if len(left_cands) else 80
    x1 = int(right_cands[-1]) if len(right_cands) else 3274
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def measure_scale_bar_px(gray: np.ndarray) -> int:
    H, W = gray.shape
    roi = (gray[2080:2132, 2100:2800] < 128).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    best = max((int(st[i, 2]) for i in range(1, n) if 4 <= st[i, 3] <= 20), default=0)
    return best


def main():
    C.ensure_dirs()
    doc = pymupdf.open(C.MAPS_PDF)
    if len(doc) != 25:
        raise RuntimeError(f"Expected 25 pages in {C.MAPS_PDF}, found {len(doc)}")

    meta = {}
    for p_idx, page in enumerate(doc):
        imgs = page.get_images(full=True)
        pix = pymupdf.Pixmap(doc, imgs[0][0])
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        # Native 1-bit scans are rotated 90 CW on portrait page -> rotate 90 CCW to upright 2200x3400
        rot = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if p_idx == 0:
            cv2.imwrite(C.INDEX_PNG, rot)
            print(f"Index: {rot.shape[1]}x{rot.shape[0]} -> {C.INDEX_PNG}")
            continue

        map_id = str(p_idx)
        out_path = C.sheet_full_path(map_id)
        cv2.imwrite(out_path, rot)
        neat = detect_neatline(rot)
        bar_px = measure_scale_bar_px(rot)
        ft_total = 400.0 if map_id in C.INSET_MAPS else 1600.0
        if not (350 <= bar_px <= 400):
            bar_px = 375
        m_per_px = (ft_total * 0.3048) / bar_px
        meta[map_id] = {
            "map": map_id,
            "pdf_page": p_idx + 1,
            "kind": C.MAP_KIND[map_id],
            "width": int(rot.shape[1]),
            "height": int(rot.shape[0]),
            "neatline_work": neat,
            "scale_bar_px": bar_px,
            "scale_bar_ft": ft_total,
            "nominal_scale_ft_per_in": C.NOMINAL_SCALE_FT_PER_IN[map_id],
            "nominal_work_m_per_px": round(m_per_px, 6),
        }
        print(
            f"Map {int(map_id):2d} (p{p_idx+1:2d}, {C.MAP_KIND[map_id]:7s}): "
            f"{rot.shape[1]}x{rot.shape[0]} neat=({neat['x0']},{neat['y0']},{neat['x1']},{neat['y1']}) "
            f"bar={bar_px}px -> {m_per_px:.5f} m/px"
        )

    with open(C.META_JSON, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {C.META_JSON}")


if __name__ == "__main__":
    main()
