"""Stage 1: render each Parsonsfield tax-map PDF to a high-res grayscale raster
and detect the neatline (the inner map-face rectangle) so vectorization ignores
the title block / scale bar / collar.

The sheets are O'Donnell & Associates 1976 line drawings, scanned and embedded as
many image tiles in a 1224x792pt (17x11") page. PyMuPDF composites all tiles when
it rasterizes the page, so we just render the page at RENDER_DPI.

Outputs (data/parsonsfield/raster/):
  <sheet>.png         grayscale render at RENDER_DPI
  <sheet>.frame.json  {dpi, w, h, frame_px:[x0,y0,x1,y1], ppi_x, ppi_y, scale_ft_per_in}
QA previews in qa/parsonsfield/frames/.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import fitz
import config as C


def render_gray(sheet: str, dpi: int):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    m = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=m, colorspace=fitz.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    wpt, hpt = page.rect.width, page.rect.height
    doc.close()
    return img.copy(), wpt, hpt


def _group(idxs, gap=15):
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


def detect_frame(gray: np.ndarray):
    """Find the outer neatline rectangle (the map-face border) robustly.

    We morphologically extract long horizontal and vertical line segments (which
    suppresses text, diagonal roads and parcel linework), then pick the outermost
    near-full-span border on each side. The title block (PROPERTY MAP /
    PARSONSFIELD / sheet id / scale bar) is a thin strip below the bottom neatline.
    """
    h, w = gray.shape
    ink = (gray < 110).astype(np.uint8)
    # long horizontal lines (>= 45% of width) and long verticals (>= 45% of height)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.45 * w), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(0.45 * h)))
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk)
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
    col = ver.sum(axis=0).astype(np.float64)      # vertical-line presence per column
    row = hor.sum(axis=1).astype(np.float64)      # horizontal-line presence per row
    col_lines = _group(np.where(col > 0.35 * h)[0])
    row_lines = _group(np.where(row > 0.35 * w)[0])

    def outer(lines, lo, hi, want_min, default):
        cand = [v for v in lines if lo <= v <= hi]
        if not cand:
            return default
        return min(cand) if want_min else max(cand)

    x0 = outer(col_lines, 0, 0.30 * w, True, int(0.02 * w))
    x1 = outer(col_lines, 0.70 * w, w, False, int(0.98 * w))
    y0 = outer(row_lines, 0, 0.30 * h, True, int(0.02 * h))
    # bottom neatline: lowest strong horizontal in [0.80h, 0.96h] (above title strip)
    bot = [r for r in row_lines if 0.80 * h <= r <= 0.965 * h]
    y1 = max(bot) if bot else int(0.92 * h)
    frame = [int(x0), int(y0), int(x1), int(y1)]
    return frame, col_lines, row_lines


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
            "scale_ft_per_in": C.ft_per_pt(sheet) * 72.0}
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json"), "w") as f:
        json.dump(meta, f, indent=2)
    os.makedirs(os.path.join(C.QA_DIR, "frames"), exist_ok=True)
    prev = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(prev, (frame[0], frame[1]), (frame[2], frame[3]), (0, 0, 255), 6)
    scale = 1400 / max(h, w)
    prev = cv2.resize(prev, (int(w * scale), int(h * scale)))
    cv2.imwrite(os.path.join(C.QA_DIR, "frames", f"{sheet}.frame.png"), prev)
    return meta


def main():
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
        print(f"{s:4} {m['w']}x{m['h']}px@{dpi}  frame={fr}  "
              f"face={fr[2]-fr[0]}x{fr[3]-fr[1]}px")


if __name__ == "__main__":
    main()
