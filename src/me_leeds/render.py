"""Stage 1: rasterize each Sewall property-map sheet to a high-res grayscale image
and detect the NEATLINE (the outer heavy drawing rectangle) so downstream
vectorization can ignore the collar (margin notes, adjacent-map numbers).

Leeds sheets store the whole map as one baked-in raster, so we rasterize the PDF
page to grayscale at RENDER_DPI and operate on that. Unlike Cornish (whose title
block is a full-width bottom band), Leeds places a small TITLE BLOCK in the
bottom-right corner and a LEGEND in a bottom corner, sitting INSIDE the neatline
over the map face. Those corner boxes are masked at vectorize time (they fall in
the off-town collar on most sheets and are dropped by the cousub clip anyway);
here we keep the full neatline rectangle as the face.

Outputs (per sheet, in data/leeds/raster/):
  <sheet>.png         full-res grayscale render at RENDER_DPI
  <sheet>.frame.json  {dpi, w, h, page_pts, ppi, neatline_px:[x0,y0,x1,y1], ...}
QA previews (downsampled, neatline drawn) in qa/leeds/frames/.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import pymupdf as fitz
import config as C


def render_gray(sheet: str, dpi: int):
    doc = fitz.open(C.pdf_path(sheet))
    page = doc[0]
    m = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=m, colorspace=fitz.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    wpt, hpt = page.rect.width, page.rect.height
    doc.close()
    return img.copy(), wpt, hpt


def detect_neatline(gray: np.ndarray):
    """Outer heavy drawing rectangle. Find the long, near-full-extent ink lines
    (the neatline border) by row/col ink projection and take the outermost strong
    vertical pair (x0,x1) and horizontal pair (y0,y1). Title-block/legend rules are
    short corner segments and never reach the full-extent threshold."""
    h, w = gray.shape
    ink = (gray < C.INK_THRESH).astype(np.uint8)
    col = ink.sum(axis=0).astype(np.float64)     # per-column ink (full-height verticals peak)
    row = ink.sum(axis=1).astype(np.float64)     # per-row ink (full-width horizontals peak)
    cth, rth = 0.45 * h, 0.45 * w
    cidx = np.where(col > cth)[0]
    ridx = np.where(row > rth)[0]

    def group(idxs, gap=20):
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

    cg, rg = group(cidx), group(ridx)
    # restrict to plausible border bands (within ~6% of each page edge)
    def outer(groups, lo, hi):
        left = [g for g in groups if g <= lo]
        right = [g for g in groups if g >= hi]
        a = min(left) if left else (min(groups) if groups else None)
        b = max(right) if right else (max(groups) if groups else None)
        return a, b
    x0, x1 = outer(cg, 0.10 * w, 0.90 * w)
    y0, y1 = outer(rg, 0.10 * h, 0.90 * h)
    if None in (x0, x1, y0, y1) or (x1 - x0) < 0.6 * w or (y1 - y0) < 0.6 * h:
        x0, y0, x1, y1 = int(0.02 * w), int(0.02 * h), int(0.98 * w), int(0.98 * h)
    return [int(x0), int(y0), int(x1), int(y1)], cg, rg


def process(sheet: str, dpi: int):
    gray, wpt, hpt = render_gray(sheet, dpi)
    h, w = gray.shape
    neat, cg, rg = detect_neatline(gray)
    cv2.imwrite(C.raster_path(sheet), gray)
    ppi_x = w / (wpt / 72.0)
    ppi_y = h / (hpt / 72.0)
    meta = {"sheet": sheet, "dpi": dpi, "w": w, "h": h,
            "page_pts": [wpt, hpt], "ppi_x": ppi_x, "ppi_y": ppi_y,
            "neatline_px": neat, "col_lines": cg, "row_lines": rg,
            "scale_ft_per_in": C.scale_ft_per_in(sheet)}
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json"), "w") as f:
        json.dump(meta, f, indent=2)
    os.makedirs(os.path.join(C.QA_DIR, "frames"), exist_ok=True)
    prev = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(prev, (neat[0], neat[1]), (neat[2], neat[3]), (0, 0, 255), 8)
    sc = 1500 / max(h, w)
    prev = cv2.resize(prev, (int(w * sc), int(h * sc)))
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
        fr = m["neatline_px"]
        fw, fh = fr[2] - fr[0], fr[3] - fr[1]
        print(f"{s:>3}: {m['w']}x{m['h']}px @ {dpi}dpi  neatline={fr}  face={fw}x{fh}px  "
              f"ppi~{m['ppi_x']:.0f}")


if __name__ == "__main__":
    main()
