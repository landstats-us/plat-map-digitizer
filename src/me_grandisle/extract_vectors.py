"""Extract clean AutoCAD vector linework layers from Grand Isle, ME PDF tax maps.

Every sheet is a pure-vector PDF printed from AutoCAD with consistent color/width
layer encoding:
  - green (0.0, 0.5, 0.0) w=0.84       : parcel lines
  - black (0.2, 0.2, 0.2) w=1.08       : road R.O.W. lines (w=0.96 on Map 7)
  - brown (0.5, 0.25, 0.0) w=1.08      : Eastern Maine Railway R.O.W.
  - blue  (0.0, 0.0, 1.0) w=1.32/1.08  : St. John River shoreline
  - cyan  (0.0, 0.4, 0.8) w=1.08/0.96  : brooks, streams, Lavoie Lake
  - gray  (0.5, 0.5, 0.5) w=0.84       : town line (dash-dot)
  - gray  (0.52, 0.52, 0.52) w=0.84    : dashed easements / minor sub-lot lines
  - magenta (1.0, 0.5, 1.0) w=0.36     : original lot grid lines
  - orange (0.8, 0.4, 0.0) w=0.96      : inset sheet outline boxes
  - purple (0.75, 0.0, 1.0) w=0.84     : large map/lot number labels
  - yellow (1.0, 1.0, 0.5) w=0.84      : inset neatline frame corners

Coordinates are stored in bottom-up PDF points: (x, page_height - y).
"""
from __future__ import annotations
import json
import math
import pymupdf

import config as C


def _color_key(c):
    if not c:
        return None
    return tuple(round(float(x), 2) for x in c)


def _dist(c1, c2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def classify_drawing(color, width: float, sheet: str) -> str:
    if color is None:
        return "other"
    w = round(float(width or 0.0), 2)
    # Exact RGB palette from Matthew MacDonald's AutoCAD CTB
    if _dist(color, (0.0, 0.5, 0.0)) < 0.08:
        return "parcel"
    if _dist(color, (0.5, 0.25, 0.0)) < 0.08:
        return "rail"
    if _dist(color, (0.0, 0.0, 1.0)) < 0.08:
        return "river"
    if _dist(color, (0.0, 0.4, 0.8)) < 0.08:
        return "brook"
    if _dist(color, (1.0, 0.5, 1.0)) < 0.08:
        return "lot_grid"
    if _dist(color, (0.8, 0.4, 0.0)) < 0.08:
        return "inset_box"
    if _dist(color, (0.75, 0.0, 1.0)) < 0.08:
        return "map_num"
    if _dist(color, (1.0, 1.0, 0.5)) < 0.08:
        return "neatline"
    if _dist(color, (0.5, 0.5, 0.5)) < 0.015:
        return "town_line"
    if _dist(color, (0.52, 0.52, 0.52)) < 0.025:
        return "dashed_gray"
    if _dist(color, (0.0, 0.0, 0.6)) < 0.08:
        return "building"
    if _dist(color, (0.68, 0.68, 0.68)) < 0.04 or _dist(color, (0.75, 0.75, 0.75)) < 0.04:
        return "centerline"
    if _dist(color, (0.2, 0.2, 0.2)) < 0.05:
        if sheet == "index":
            if w >= 0.80:
                return "black_084"
            return "text"
        if sheet == "7":
            if abs(w - 0.96) < 0.04:
                return "road"
            return "text"
        if w >= 1.25:
            return "street_text"
        if w >= 1.00:
            return "road"
        if abs(w - 0.96) < 0.04:
            return "dashed_black"
        if abs(w - 0.38) < 0.04:
            return "frame"
        return "text"
    return "other"


def extract_segments(d, H: float) -> list[list[list[float]]]:
    """Convert a PyMuPDF drawing's items into straight line segments (bottom-up PDF pts)."""
    segs = []
    for it in d["items"]:
        kind = it[0]
        if kind == "l":
            p1, p2 = it[1], it[2]
            segs.append([[round(p1.x, 3), round(H - p1.y, 3)], [round(p2.x, 3), round(H - p2.y, 3)]])
        elif kind == "c":
            # Flatten cubic Bezier to 4 segments
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            prev = [p0.x, H - p0.y]
            for k in range(1, 5):
                t = k / 4.0
                mt = 1.0 - t
                x = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
                y = mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y
                cur = [round(x, 3), round(H - y, 3)]
                segs.append([[round(prev[0], 3), round(prev[1], 3)], cur])
                prev = cur
        elif kind == "re":
            r = it[1]
            x0, x1 = round(r.x0, 3), round(r.x1, 3)
            y0, y1 = round(H - r.y1, 3), round(H - r.y0, 3)
            segs.extend([
                [[x0, y0], [x1, y0]],
                [[x1, y0], [x1, y1]],
                [[x1, y1], [x0, y1]],
                [[x0, y1], [x0, y0]],
            ])
        elif kind == "qu":
            q = it[1]
            pts = [[round(p.x, 3), round(H - p.y, 3)] for p in (q.ul, q.ur, q.lr, q.ll)]
            for i in range(4):
                segs.append([pts[i], pts[(i + 1) % 4]])
    return segs


def _is_stamp_seg(seg) -> bool:
    """Detect tiny text stamps on the road layer (e.g. 'Grand Isle ME' in bottom-right)."""
    return False  # Filtered spatially via frame / segment length when polygonizing


def extract_sheet(sheet: str) -> dict:
    pdf_path = C.sheet_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    W, H = float(pg.rect.width), float(pg.rect.height)
    layers: dict[str, list] = {}
    for d in pg.get_drawings():
        c = _color_key(d.get("color"))
        w = float(d.get("width") or 0.0)
        layer = classify_drawing(c, w, sheet)
        if layer == "text":
            # Keep compact metadata only — rendering text for OCR uses PyMuPDF directly
            continue
        segs = extract_segments(d, H)
        if segs:
            layers.setdefault(layer, []).extend(segs)

    # For index, also preserve black outline segments longer than 2 pt separately
    # Note: index panel split is around x = 590–615 pt (1224 / 2 = 612)
    out = {
        "sheet": str(sheet),
        "pdf_path": pdf_path,
        "width": W,
        "height": H,
        "layers": layers,
    }
    out_path = C.sheet_vectors_path(sheet)
    with open(out_path, "w") as f:
        json.dump(out, f)
    counts = {k: len(v) for k, v in sorted(layers.items())}
    print(f"Sheet {sheet:>5s}: saved {out_path} ({W:.0f}x{H:.0f}) layers={counts}")
    return out


def main():
    C.ensure_dirs()
    for s in ["index"] + C.ALL_SHEETS:
        extract_sheet(s)


if __name__ == "__main__":
    main()
