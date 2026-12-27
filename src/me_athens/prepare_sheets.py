"""Extract native 300-DPI raster images from ATHENS-{1..17}.pdf and create 150-DPI work sheets.

Saves:
  * data/athens/sheets/map_XX_full.png  (native 300 DPI grayscale, for razor-sharp OCR crops)
  * data/athens/sheets/map_XX_work.png  (0.5x downscaled grayscale, for fast vectorization & georef)
  * data/athens/work/sheet_meta.json    (dimensions, north-arrow/neatline angle estimate, scale bar info)
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import cv2
import numpy as np
import config as C


def extract_pdf_raster(map_id: str) -> tuple[np.ndarray, int, int]:
    pdf_path = C.map_pdf_path(map_id)
    out_prefix = os.path.join(C.SHEETS_DIR, f"_tmp_{int(map_id):02d}")
    # Extract exact embedded 1-bit JBIG2 image as PNG (fast & lossless at native 300 DPI)
    subprocess.check_call(["pdfimages", "-png", "-f", "1", "-l", "1", pdf_path, out_prefix])
    cand = sorted(
        f for f in os.listdir(C.SHEETS_DIR)
        if f.startswith(f"_tmp_{int(map_id):02d}-") and f.endswith(".png")
    )
    if not cand:
        raise RuntimeError(f"No embedded image extracted from {pdf_path}")
    raw_path = os.path.join(C.SHEETS_DIR, cand[0])
    img = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
    for fn in cand:
        os.remove(os.path.join(C.SHEETS_DIR, fn))
    if img is None:
        raise RuntimeError(f"Failed to read {raw_path}")
    # Ensure white background (> 200) and black ink (< 100); invert if needed
    if float(img.mean()) < 127.0:
        img = 255 - img
    H, W = img.shape
    return img, W, H


def detect_neatline(work_gray: np.ndarray) -> dict:
    """Find outer rectangular neatline frame inside the scanned sheet."""
    H, W = work_gray.shape
    ink = (work_gray < 180).astype(np.uint8)
    # Row/col density in outer margins to locate the black border frame
    row_sum = ink[:, int(W * 0.1):int(W * 0.9)].sum(axis=1) / (W * 0.8)
    col_sum = ink[int(H * 0.1):int(H * 0.9), :].sum(axis=0) / (H * 0.8)
    top_rows = np.where(row_sum[: int(H * 0.12)] > 0.35)[0]
    bot_rows = np.where(row_sum[int(H * 0.88):] > 0.35)[0] + int(H * 0.88)
    lft_cols = np.where(col_sum[: int(W * 0.15)] > 0.35)[0]
    rgt_cols = np.where(col_sum[int(W * 0.85):] > 0.35)[0] + int(W * 0.85)
    # Pick innermost strong border line (inside scanner outer edge)
    y0 = int(top_rows[-1]) if len(top_rows) else 40
    y1 = int(bot_rows[0]) if len(bot_rows) else H - 40
    x0 = int(lft_cols[-1]) if len(lft_cols) else 150
    x1 = int(rgt_cols[0]) if len(rgt_cols) else W - 150
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def detect_north_arrow_angle(work_gray: np.ndarray) -> float | None:
    """Estimate CCW rotation needed to bring north arrow straight up (degrees)."""
    H, W = work_gray.shape
    # North arrow sits in the upper-left corner on Sewall Athens sheets (x < 0.14*W, y < 0.40*H)
    roi = (work_gray[int(H * 0.04):int(H * 0.38), int(W * 0.03):int(W * 0.15)] < 180).astype(np.uint8)
    edges = cv2.Canny(roi * 255, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=80, minLineLength=180, maxLineGap=20)
    if lines is None:
        return None
    angles = []
    lengths = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        L = float(np.hypot(dx, dy))
        if abs(dy) < abs(dx) * 2.0:
            continue
        # Ensure vector points upward (dy < 0)
        if dy > 0:
            dx, dy = -dx, -dy
        # Tilt east of north: positive if leaning right (dx > 0)
        ang = float(np.degrees(np.arctan2(dx, -dy)))
        if abs(ang) < 25.0:
            angles.append(ang)
            lengths.append(L)
    if not angles:
        return None
    # Weighted median angle: if arrow leans +ang deg clockwise of vertical, rotate image -ang deg
    # Wait: in georef, theta_ccw rotates map vector (xr, yr) CCW into (e, n).
    # If north on image leans +ang deg right (clockwise from up), rotating CCW by +ang makes it straight up!
    order = np.argsort(angles)
    cum = np.cumsum(np.array(lengths)[order])
    med = float(np.array(angles)[order][np.searchsorted(cum, 0.5 * cum[-1])])
    return round(med, 3)


def main():
    C.ensure_dirs()
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    meta_path = os.path.join(C.WORK_DIR, "sheet_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    for m in targets:
        full, Wf, Hf = extract_pdf_raster(m)
        full_path = C.sheet_full_path(m)
        cv2.imwrite(full_path, full, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        # Area-averaged downscale keeps thin 1-px black lines visible as crisp gray!
        Ww = int(round(Wf * C.WORK_DOWNSCALE))
        Hw = int(round(Hf * C.WORK_DOWNSCALE))
        work = cv2.resize(full, (Ww, Hw), interpolation=cv2.INTER_AREA)
        work_path = C.sheet_work_path(m)
        cv2.imwrite(work_path, work, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        neat = detect_neatline(work)
        na_ang = detect_north_arrow_angle(work)
        # Nominal px/ft at 300 DPI PDF (check scale later via georeferencing!)
        dpi_work = 300.0 * C.WORK_DOWNSCALE
        nom_px_per_ft = dpi_work / C.NOMINAL_SCALE_FT_PER_IN[m]
        meta[m] = {
            "map": m,
            "kind": C.MAP_KIND[m],
            "full_w": Wf,
            "full_h": Hf,
            "work_w": Ww,
            "work_h": Hw,
            "downscale": C.WORK_DOWNSCALE,
            "neatline_work": neat,
            "north_arrow_theta_deg": na_ang,
            "nominal_scale_ft_per_in": C.NOMINAL_SCALE_FT_PER_IN[m],
            "nominal_work_px_per_ft": round(nom_px_per_ft, 5),
            "nominal_work_m_per_px": round(0.3048 / nom_px_per_ft, 6),
        }
        print(f"Map {int(m):2d} ({C.MAP_KIND[m]:9s}): full={Wf}x{Hf} work={Ww}x{Hw} neat={neat} na_theta={na_ang}")

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
