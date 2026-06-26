"""Stage 1: render each Newfield sheet's PDF page to a PNG raster and detect the
map-face NEATLINE (the bordered rectangle of actual map content, excluding the
bottom title strip with the legend / "PROPERTY MAP NEWFIELD" / scale bar / sheet #).

Each PDF is one 1584x2448 RGB image on a 1224x792pt page (/Rotate 270 -> landscape).
We render the page (rotation applied) at RENDER_DPI. The neatline is the heavy
rectangular border; the title block is the strip BELOW the bottom border line.

Outputs: data/raster/<sheet>_<dpi>.png  and  data/work/<sheet>.render.json (neatline px)
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import fitz
import config as C


def render_page(sheet, dpi=C.RENDER_DPI):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    bgr = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR).copy()
    doc.close()
    return bgr


def _border_lines(ink):
    """Detect long straight border lines via connected components on the
    morphologically-opened ink mask. Returns (Hlines, Vlines):
      Hlines = [(row, x_start, x_end), ...]  for runs wider than 0.45*W
      Vlines = [(col, y_start, y_end), ...]  for runs taller than 0.45*H
    A 121px opening kernel bridges the small scan gaps that defeat full-width
    continuity tests, while CC length filtering rejects roads/parcel walls."""
    H, W = ink.shape
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (121, 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (1, 121)))
    Hl, Vl = [], []
    n, _, st, _ = cv2.connectedComponentsWithStats(hl, 8)
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w > 0.45 * W:
            Hl.append((int(y + h // 2), int(x), int(x + w)))
    n, _, st, _ = cv2.connectedComponentsWithStats(vl, 8)
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if h > 0.45 * H:
            Vl.append((int(x + w // 2), int(y), int(y + h)))
    return sorted(Hl), sorted(Vl)


def detect_neatline(bgr):
    """Return [x0,y0,x1,y1] px of the map-FACE rectangle (excludes the bottom title
    strip and the blank left margin). The face is bounded by:
      top    = topmost long horizontal line (top 20%)
      bottom = the UPPER of the two long horizontal lines near 0.80-0.97H
               (that upper line is the title-strip top = map-face bottom)
      left   = the long left vertical line, else the horizontal lines' left x-extent
      right  = the long right vertical line, else the horizontal lines' right x-extent
    Falls back to template fractions when a border is missed; render.main() then
    snaps any per-sheet outlier to the cross-sheet median (the template is fixed)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < C.INK_THRESH).astype(np.uint8) * 255
    H, W = ink.shape
    Hl, Vl = _border_lines(ink)

    tops = [l for l in Hl if l[0] < 0.20 * H]
    top = min(tops, key=lambda l: l[0]) if tops else None
    bots = [l for l in Hl if 0.80 * H < l[0] < 0.97 * H]
    bot = min(bots, key=lambda l: l[0]) if bots else None    # upper line of the pair
    lefts = [l for l in Vl if l[0] < 0.45 * W]
    left = min(lefts, key=lambda l: l[0]) if lefts else None
    rights = [l for l in Vl if l[0] > 0.80 * W]
    right = max(rights, key=lambda l: l[0]) if rights else None

    def med(vals, default):
        vals = [v for v in vals if v is not None]
        return float(np.median(vals)) if vals else default

    xs_ext = [l[1] for l in (top, bot) if l]   # left x-extent of the H borders
    xe_ext = [l[2] for l in (top, bot) if l]   # right x-extent of the H borders
    x0 = left[0] if left else med(xs_ext, 0.233 * W)
    x1 = right[0] if right else med(xe_ext, 0.945 * W)
    y0 = top[0] if top else 0.033 * H
    y1 = bot[0] if bot else 0.900 * H
    return [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)]


def process(sheet, dpi=C.RENDER_DPI, save_png=True):
    bgr = render_page(sheet, dpi)
    neat = detect_neatline(bgr)
    if save_png:
        cv2.imwrite(C.raster_path(sheet, dpi), bgr)
    H, W = bgr.shape[:2]
    out = {"sheet": sheet, "dpi": dpi, "img_wh": [W, H], "neatline_px": neat}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.render.json"), "w") as f:
        json.dump(out, f)
    return out


def _snap_outliers(results):
    """The 63 detail sheets share one fixed page template, so each neatline edge
    should agree. Snap any edge that deviates from the cross-sheet median by more
    than ~1.5% of the page dimension back to the median (fixes a sheet where a
    border line was broken/occluded and a wrong line got picked)."""
    det = [r for r in results if r["sheet"] in C.PARCEL_SHEETS]
    if len(det) < 5:
        return results
    arr = np.array([r["neatline_px"] for r in det], float)
    med = np.median(arr, 0)
    W = det[0]["img_wh"][0]; H = det[0]["img_wh"][1]
    tol = np.array([0.015 * W, 0.015 * H, 0.015 * W, 0.015 * H])
    fixed = 0
    for r in det:
        n = np.array(r["neatline_px"], float)
        bad = np.abs(n - med) > tol
        if bad.any():
            n[bad] = med[bad]
            r["neatline_px"] = [round(float(v), 1) for v in n]
            r["snapped"] = [bool(b) for b in bad]
            fixed += 1
            with open(os.path.join(C.WORK_DIR, f"{r['sheet']}.render.json"), "w") as f:
                json.dump(r, f)
    print(f"consensus neatline median = {[round(float(v),1) for v in med]}  (snapped {fixed} sheets)")
    return results


def main():
    sheets = sys.argv[1:] or C.ALL_SHEETS
    results = []
    for s in sheets:
        o = process(s)
        results.append(o)
        x0, y0, x1, y1 = o["neatline_px"]
        print(f"{s:9} img={o['img_wh']}  neatline=({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f})  "
              f"face={x1-x0:.0f}x{y1-y0:.0f}px")
    if len(sheets) > 5:
        _snap_outliers(results)


if __name__ == "__main__":
    main()
