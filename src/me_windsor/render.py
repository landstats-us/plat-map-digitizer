"""Render each plat sheet to a high-res binary raster and detect the neatline
(the inner drawing rectangle) so downstream vectorization ignores the title
block, legend, collar and scale bar.

Outputs (per sheet, in data/raster/):
  <sheet>.png         full-res grayscale render at RENDER_DPI
  <sheet>.frame.json  {dpi, w, h, frame:[x0,y0,x1,y1] in px, ppi_x, ppi_y}
QA previews in qa/frames/.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import fitz
import src.me_windsor.config as C


def render_gray(sheet: str, dpi: int):
    doc = fitz.open(C.pdf_path(sheet))
    page = doc[0]
    m = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=m, colorspace=fitz.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return img.copy(), page.rect.width, page.rect.height


def detect_frame(gray: np.ndarray):
    """Find the inner drawing rectangle bounded by the heavy neatline.

    The neatline is a long, near-full-extent rectangle. We locate strong border
    lines via row/column ink projections, then take the rectangle that maximises
    enclosed area while sitting inside the outermost border (drops the collar).
    """
    h, w = gray.shape
    ink = (gray < 128).astype(np.uint8)
    col = ink.sum(axis=0).astype(np.float64)
    row = ink.sum(axis=1).astype(np.float64)
    # border lines: columns/rows whose ink covers a large fraction of the span
    col_lines = np.where(col > 0.55 * h)[0]
    row_lines = np.where(row > 0.55 * w)[0]

    def group(idxs, gap=15):
        if len(idxs) == 0:
            return []
        groups, cur = [], [idxs[0]]
        for v in idxs[1:]:
            if v - cur[-1] <= gap:
                cur.append(v)
            else:
                groups.append(int(np.mean(cur))); cur = [v]
        groups.append(int(np.mean(cur)))
        return groups

    cg = group(col_lines)
    rg = group(row_lines)
    # Expect outer frame + inner frame (double line). Use the inner pair.
    # Left/right: the two leftmost verticals and two rightmost verticals.
    if len(cg) >= 2 and len(rg) >= 2:
        x0 = cg[1] if len(cg) >= 3 and cg[1] < w * 0.25 else cg[0]
        x1 = cg[-2] if len(cg) >= 3 and cg[-2] > w * 0.75 else cg[-1]
        y0 = rg[1] if len(rg) >= 3 and rg[1] < h * 0.25 else rg[0]
        y1 = rg[-2] if len(rg) >= 3 and rg[-2] > h * 0.6 else rg[-1]
        # The title block sits below a horizontal line in the lower ~12% of page.
        # The map face is the largest band; ensure y1 excludes the title block:
        # choose the horizontal border closest to ~0.86*h as the bottom of the face.
        cand_bottoms = [r for r in rg if r > h * 0.55]
        if cand_bottoms:
            y1 = min(cand_bottoms, key=lambda r: abs(r - h * 0.88))
        frame = [int(x0), int(y0), int(x1), int(y1)]
    else:
        # fallback: fixed margins (collar ~3%, title block ~13% bottom)
        frame = [int(w * 0.03), int(h * 0.03), int(w * 0.97), int(h * 0.86)]
    return frame, cg, rg


def process(sheet: str, dpi: int):
    gray, wpt, hpt = render_gray(sheet, dpi)
    h, w = gray.shape
    frame, cg, rg = detect_frame(gray)
    cv2.imwrite(os.path.join(C.RASTER_DIR, f"{sheet}.png"), gray)
    ppi_x = w / (wpt / 72.0)
    ppi_y = h / (hpt / 72.0)
    meta = {"sheet": sheet, "dpi": dpi, "w": w, "h": h,
            "page_pts": [wpt, hpt], "ppi_x": ppi_x, "ppi_y": ppi_y,
            "frame_px": frame, "col_lines": cg, "row_lines": rg,
            "scale_ft_per_in": C.SHEET_SCALE_FT_PER_IN.get(sheet)}
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json"), "w") as f:
        json.dump(meta, f, indent=2)
    # QA preview (downsampled) with frame drawn
    os.makedirs(os.path.join(C.QA_DIR, "frames"), exist_ok=True)
    prev = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(prev, (frame[0], frame[1]), (frame[2], frame[3]), (0, 0, 255), 8)
    scale = 1400 / max(h, w)
    prev = cv2.resize(prev, (int(w * scale), int(h * scale)))
    cv2.imwrite(os.path.join(C.QA_DIR, "frames", f"{sheet}.frame.png"), prev)
    return meta


if __name__ == "__main__":
    args = sys.argv[1:]
    dpi = C.RENDER_DPI
    sheets = []
    for a in args:
        if a.startswith("--dpi="):
            dpi = int(a.split("=")[1])
        else:
            sheets.append(a)
    sheets = sheets or C.PARCEL_SHEETS
    for s in sheets:
        m = process(s, dpi)
        fr = m["frame_px"]
        fw = (fr[2] - fr[0]); fh = (fr[3] - fr[1])
        print(f"{s}: {m['w']}x{m['h']}px @ {dpi}dpi  frame={fr}  "
              f"face={fw}x{fh}px  ppi~{m['ppi_x']:.0f}")
