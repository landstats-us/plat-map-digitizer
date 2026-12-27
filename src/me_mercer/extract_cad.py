"""Stage 1: Extract pure vector CAD linework from TOWN-OF-MERCER-INDEX.pdf and SHEET-1..15.pdf.

Applies `page.rotation_matrix` so every coordinate is in the visual displayed page frame,
then y-flips to standard mathematical Cartesian coords (x, H - y) with +Y north (for north-up sheets).

Outputs:
  * data/mercer/intermediate/cad_index.json
  * data/mercer/intermediate/cad_sheets.json
"""
from __future__ import annotations
import json
import math
import pymupdf
import config as C


def _color_key(c):
    if c is None:
        return None
    return (round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2))


def _is_red(c) -> bool:
    return c is not None and c[0] >= 0.85 and c[1] <= 0.15 and c[2] <= 0.35


def _is_blue(c) -> bool:
    return c is not None and c[0] <= 0.15 and c[1] <= 0.15 and c[2] >= 0.70


def _is_gray(c) -> bool:
    return c is not None and 0.45 <= c[0] <= 0.82 and abs(c[0] - c[1]) < 0.05 and abs(c[1] - c[2]) < 0.05


def _is_black(c) -> bool:
    return c is not None and c[0] <= 0.15 and c[1] <= 0.15 and c[2] <= 0.15


def _is_dashed(d) -> bool:
    da = (d.get("dashes") or "").strip()
    return "[" in da and "[] 0" not in da


def _tx_pt(pt, mat: pymupdf.Matrix, H: float) -> tuple[float, float]:
    p = pt * mat
    return round(float(p.x), 3), round(H - float(p.y), 3)


def _flatten_cubic(p0, p1, p2, p3, mat, H: float, n: int = 6):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1.0 - t
        x = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
        y = mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y
        pts.append(_tx_pt(pymupdf.Point(x, y), mat, H))
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def _extract_items_segs(items, mat, H: float) -> list[list[float]]:
    segs = []
    for it in items:
        op = it[0]
        if op == "l":
            a, b = _tx_pt(it[1], mat, H), _tx_pt(it[2], mat, H)
            if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                segs.append([a[0], a[1], b[0], b[1]])
        elif op == "re":
            r = it[1]
            cs = [
                _tx_pt(pymupdf.Point(r.x0, r.y0), mat, H),
                _tx_pt(pymupdf.Point(r.x1, r.y0), mat, H),
                _tx_pt(pymupdf.Point(r.x1, r.y1), mat, H),
                _tx_pt(pymupdf.Point(r.x0, r.y1), mat, H),
            ]
            for i in range(4):
                a, b = cs[i], cs[(i + 1) % 4]
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                    segs.append([a[0], a[1], b[0], b[1]])
        elif op == "qu":
            q = it[1]
            cs = [_tx_pt(q.ul, mat, H), _tx_pt(q.ur, mat, H), _tx_pt(q.lr, mat, H), _tx_pt(q.ll, mat, H)]
            for i in range(4):
                a, b = cs[i], cs[(i + 1) % 4]
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                    segs.append([a[0], a[1], b[0], b[1]])
        elif op == "c":
            for a, b in _flatten_cubic(it[1], it[2], it[3], it[4], mat, H, n=6):
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                    segs.append([a[0], a[1], b[0], b[1]])
    return segs


def _in_index_map_area(x: float, y: float, W: float, H: float) -> bool:
    # Exclude border frame, legend (left x < 600), title block (right x > 2050)
    return 650.0 < x < 2050.0 and 60.0 < y < H - 60.0


def extract_index() -> dict:
    doc = pymupdf.open(C.INDEX_PDF)
    page = doc[0]
    W, H = float(page.rect.width), float(page.rect.height)
    mat = page.rotation_matrix
    groups: dict[str, list[list[float]]] = {
        "parcel": [],
        "road": [],
        "town": [],
        "water": [],
        "map_limit": [],
        "black_thin": [],
        "black_med": [],
    }
    for d in page.get_drawings():
        col = _color_key(d["color"])
        w = round(float(d["width"] or 0), 2)
        if col is None:
            continue
        segs = _extract_items_segs(d["items"], mat, H)
        if not segs:
            continue
        # Classify by exact AutoCAD plot style found in TOWN-OF-MERCER-INDEX.pdf
        if _is_red(col) and w >= 1.5:
            grp = "map_limit"
        elif _is_blue(col):
            grp = "water"
        elif _is_gray(col) and 0.30 <= w <= 0.65:
            grp = "parcel"
        elif _is_black(col) and w >= 1.8:
            grp = "town"
        elif _is_black(col) and 0.70 <= w <= 1.00:
            grp = "road"
        elif _is_black(col) and 1.10 <= w <= 1.60:
            grp = "black_med"
        elif _is_black(col) and 0.30 <= w <= 0.65:
            grp = "black_thin"
        else:
            continue
        for s in segs:
            mx, my = 0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])
            if not _in_index_map_area(mx, my, W, H):
                continue
            groups[grp].append(s)

    out = {"width": W, "height": H, "rotation": page.rotation, "groups": groups}
    with open(C.CAD_INDEX_JSON, "w") as f:
        json.dump(out, f)
    print(f"INDEX ({W:.0f}x{H:.0f}, rot={page.rotation}):")
    for k, v in groups.items():
        print(f"  {k:12s}: {len(v):6d} segs")
    return out


def _in_sheet_map_area(x: float, y: float, W: float, H: float) -> bool:
    # Exclude sheet frame border and bottom legend/title strip (y < 78) and left north arrow (x < 95, y > 550)
    if x < 55.0 or x > W - 55.0 or y < 78.0 or y > H - 30.0:
        return False
    # Exclude north arrow (x < 120 when sheets 1-12, or x < 245 & y > 470 on rotated sheets 13-15 — handled later by shape!)
    return True


def _extract_sheet(sheet: str) -> dict:
    path = C.sheet_pdf_path(sheet)
    doc = pymupdf.open(path)
    page = doc[0]
    W, H = float(page.rect.width), float(page.rect.height)
    mat = page.rotation_matrix
    vp = doc.xref_get_key(page.xref, "VP")
    import re
    m = re.search(r"/X\[<</C ([\d.]+)", vp[1] if vp[0] != "null" else "")
    vp_scale = float(m.group(1)) if m else (15.28449 if int(sheet) <= 10 else 3.0569)

    groups: dict[str, list[list[float]]] = {
        "parcel": [],
        "road": [],
        "town": [],
        "water": [],
        "red_stroke": [],
    }
    red_bboxes: list[list[float]] = []

    for d in page.get_drawings():
        col = _color_key(d["color"])
        fill = _color_key(d["fill"])
        w = round(float(d["width"] or 0), 2)
        if col is None and fill is None:
            continue
        segs = _extract_items_segs(d["items"], mat, H)
        if not segs:
            continue
        # Red labels (stroke on most sheets; fill on Sheets 6 and 8)
        if _is_red(col) or _is_red(fill):
            xs = [s[0] for s in segs] + [s[2] for s in segs]
            ys = [s[1] for s in segs] + [s[3] for s in segs]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            if _in_sheet_map_area(cx, cy, W, H):
                groups["red_stroke"].extend(segs)
                red_bboxes.append([min(xs), min(ys), max(xs), max(ys)])
            continue
        if col is None:
            continue
        if _is_blue(col):
            grp = "water"
        elif _is_black(col) and 1.15 <= w <= 1.70:
            grp = "town"
        elif _is_black(col) and (0.80 <= w <= 1.05 or (sheet in ("1", "10") and 0.65 <= w <= 0.78)):
            grp = "road"
        elif (_is_black(col) and 0.42 <= w <= 0.65) or (_is_gray(col) and 0.60 <= w <= 0.80):
            grp = "parcel"
        else:
            continue
        for s in segs:
            mx, my = 0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])
            if not _in_sheet_map_area(mx, my, W, H):
                continue
            groups[grp].append(s)

    return {
        "sheet": sheet,
        "width": W,
        "height": H,
        "rotation": page.rotation,
        "vp_scale_ft_per_pt": vp_scale,
        "groups": groups,
    }


def main() -> None:
    C.ensure_dirs()
    extract_index()
    sheets = {}
    for s in C.ALL_SHEETS:
        info = _extract_sheet(s)
        sheets[s] = info
        g = info["groups"]
        print(
            f"SHEET-{s:>2s} (rot={info['rotation']}, vp={info['vp_scale_ft_per_pt']:.4f}): "
            f"parcel={len(g['parcel']):4d} road={len(g['road']):4d} town={len(g['town']):4d} "
            f"water={len(g['water']):4d} red={len(g['red_stroke']):5d}"
        )
    with open(C.CAD_SHEETS_JSON, "w") as f:
        json.dump(sheets, f)
    print(f"Wrote {C.CAD_INDEX_JSON} and {C.CAD_SHEETS_JSON}")


if __name__ == "__main__":
    main()
