"""Extract exact QGIS/ArcGIS vector parcel polygons from Knox, ME 2026 tax-map PDFs.

All 12 Knox 2026 PDFs (Eastern Mapping Services, April 1, 2026, Arch D 36x24 in,
rot=0, visual space 2592x1728 pt, 1 in = 400 ft, true north straight up) encode:
  * Active-sheet parcel boundaries: black stroke (0,0,0), fill=None, width=1.7 (or 1.42)
  * Adjacent-sheet parcels: black stroke, GRAY fill (0.78,0.78,0.78), width=1.42 -> EXCLUDED
  * Water bodies: blue fill (0.65,0.81,0.89) -> EXCLUDED
  * Railroad ROW: tan/yellow fill (check exact color per sheet) -> EXCLUDED
  * Lot numbers: RED filled vector glyphs (0.89, 0.1, 0.11)
  * Neatline frame: (72, 36, 2376, 1692) pt
  * Scale bar (right sidebar x>2376): alternating 18.00 pt black/white bars -> 0.18000 pt/ft (1"=400')

Usage:
  python3 src/me_knox/extract_sheet.py --all
  python3 src/me_knox/extract_sheet.py 01
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon, MultiPolygon, LineString, box
from shapely.ops import unary_union
import config as C

# Map neatline clip box inside right sidebar (x1=2376)
NEATLINE = (72.0, 36.0, 2376.0, 1692.0)


def _is_color(col, target, tol=0.06) -> bool:
    if col is None or len(col) < 3:
        return False
    return all(abs(col[i] - target[i]) <= tol for i in range(3))


def _drawing_to_rings(d) -> list[list[tuple[float, float]]]:
    """Convert a PyMuPDF drawing path's items into one or more closed rings."""
    subpaths = []
    pts: list[tuple[float, float]] = []
    for it in d.get("items") or []:
        kind = it[0]
        if kind == "l":
            a, b = it[1], it[2]
            if not pts:
                pts.append((a.x, a.y))
            elif math.hypot(a.x - pts[-1][0], a.y - pts[-1][1]) > 0.5:
                subpaths.append(pts)
                pts = [(a.x, a.y)]
            pts.append((b.x, b.y))
        elif kind == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            if not pts:
                pts.append((p0.x, p0.y))
            elif math.hypot(p0.x - pts[-1][0], p0.y - pts[-1][1]) > 0.5:
                subpaths.append(pts)
                pts = [(p0.x, p0.y)]
            for k in range(1, 9):
                t = k / 8.0
                u = 1.0 - t
                x = u**3 * p0.x + 3 * u**2 * t * p1.x + 3 * u * t**2 * p2.x + t**3 * p3.x
                y = u**3 * p0.y + 3 * u**2 * t * p1.y + 3 * u * t**2 * p2.y + t**3 * p3.y
                pts.append((x, y))
        elif kind == "re":
            r = it[1]
            if pts:
                subpaths.append(pts)
                pts = []
            subpaths.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
    if pts:
        subpaths.append(pts)
    rings = []
    for sp in subpaths:
        if len(sp) < 4:
            continue
        if math.hypot(sp[0][0] - sp[-1][0], sp[0][1] - sp[-1][1]) > 2.0:
            continue
        sp[-1] = sp[0]
        rings.append(sp)
    return rings


def _rings_to_geom(rings: list[list[tuple[float, float]]]):
    """Build a valid Polygon/MultiPolygon from one or more rings (handling holes via even-odd)."""
    if not rings:
        return None
    polys = []
    for ring in rings:
        p = Polygon(ring)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 1.0:
            polys.append(p)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    g = polys[0]
    for p in sorted(polys[1:], key=lambda x: -x.area):
        g = g.symmetric_difference(p)
    return g.buffer(0)


def _drawing_to_ring(d) -> list[tuple[float, float]] | None:
    rings = _drawing_to_rings(d)
    return rings[0] if len(rings) == 1 else None


def _measure_scale_bar(page: pymupdf.Page):
    """Measure the alternating black/white bars in the right sidebar (x in 2380..2550, y in 1200..1270)."""
    widths = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.x0 > 2380 and r.x1 < 2555 and 1210 < r.y0 < 1265:
            if 10 < r.width < 30 and 2 < r.height < 8:
                widths.append(round(r.width, 4))
    if widths:
        med = float(np.median(widths))
        # In 0-400 ft bar, 4 segments = 400 ft => each bar = 100 ft!
        # Wait: check 2393..2537 span on tax_map_01: 2393+18*4 = 2465 (0..400?), let's measure full bar span!
        return med / 100.0, widths
    return 0.18, []


def _dump_expected_roll(sheet: str):
    if not os.path.exists(C.TAX_ROLL_JSON):
        return
    roll = json.load(open(C.TAX_ROLL_JSON))
    mnum = C.SHEETS[sheet]["map_num"]
    by_key = {}
    for rec in roll["records"]:
        for ml in rec.get("map_lots", []):
            if ml["map"] != mnum:
                continue
            by_key.setdefault(ml["lot"], []).append({
                "account": rec["account"],
                "map_lot_raw": rec["map_lot_raw"],
                "unit": ml.get("unit"),
                "owner": rec["owner"],
                "taxacres": rec["taxacres"],
                "situs_addr": rec["situs_addr"],
                "total_value": rec["total_value"],
            })
    out = {
        "sheet": sheet,
        "map_num": mnum,
        "expected_lot_count": len(by_key),
        "lots": dict(sorted(by_key.items())),
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.expected_roll.json"), "w") as f:
        json.dump(out, f, indent=2)


def extract_sheet(sheet: str):
    C.ensure_dirs()
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    neat = box(*NEATLINE)
    dr = pg.get_drawings()

    # Check actual scale bar span (min x0 to max x1 of alternating bar rects, incl. 72 pt right half)
    bar_rects = [
        d["rect"] for d in dr
        if d["rect"].x0 > 2380 and d["rect"].x1 < 2555
        and 1225 < d["rect"].y0 < 1260
        and 2 < d["rect"].height < 12 and 10 < d["rect"].width < 160
    ]
    if bar_rects:
        bx0 = min(r.x0 for r in bar_rects)
        bx1 = max(r.x1 for r in bar_rects)
        bar_span = bx1 - bx0  # 400 - 0 - 400 = 800 ft -> ~144.0 pt
        scale_pt_per_ft = bar_span / 800.0
    else:
        scale_pt_per_ft = 0.18
        bar_span = 144.0

    # Extract closed black parcel rings (fill=None, stroke=black, w=1.7 or 1.42)
    # AND collect gray adjacent-map polygons (fill=0.78,0.78,0.78) for reference & exclusion
    # AND collect town-line (purple), hydro (blue), road lines for georeferencing!
    active_polys = []
    open_black = 0
    gray_polys = []
    water_polys = []
    rail_polys = []
    red_glyph_pts = []
    purple_lines = []
    blue_lines = []

    for d in dr:
        c = d.get("color")
        f = d.get("fill")
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"]
        # Skip sidebar entirely
        if r.x0 >= NEATLINE[2] - 2:
            continue
        # Red lot label glyphs (save centroid for red-label verification)
        if f is not None and _is_color(f, (0.89, 0.1, 0.11), 0.10):
            if r.width < 60 and r.height < 60 and neat.contains(box(r.x0, r.y0, r.x1, r.y1).centroid):
                red_glyph_pts.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
            continue
        # Purple town line
        if c is not None and _is_color(c, (0.44, 0.26, 0.83), 0.12):
            for it in d.get("items") or []:
                if it[0] == "l":
                    purple_lines.append([[round(it[1].x, 2), round(it[1].y, 2)], [round(it[2].x, 2), round(it[2].y, 2)]])
            continue
        # Blue stream / pond lines
        if c is not None and _is_color(c, (0.12, 0.47, 0.71), 0.12):
            for it in d.get("items") or []:
                if it[0] == "l":
                    blue_lines.append([[round(it[1].x, 2), round(it[1].y, 2)], [round(it[2].x, 2), round(it[2].y, 2)]])
        # Water fill
        if f is not None and _is_color(f, (0.65, 0.81, 0.89), 0.10):
            ring = _drawing_to_ring(d)
            if ring:
                try:
                    gp = Polygon(ring).buffer(0).intersection(neat)
                    if not gp.is_empty and gp.area > 10:
                        water_polys.append(gp)
                except Exception:
                    pass
            continue
        # Gray adjacent-sheet parcel fill
        if f is not None and _is_color(f, (0.78, 0.78, 0.78), 0.08):
            if r.width > 3000 or r.height > 3000:
                continue
            rings = _drawing_to_rings(d)
            if rings:
                try:
                    gp = _rings_to_geom(rings)
                    if gp is not None:
                        gp = gp.intersection(neat)
                        if not gp.is_empty and gp.area > 50:
                            gray_polys.append(gp)
                except Exception:
                    pass
            continue
        # Active parcel polygon: black stroke, fill=None, w in (1.42, 1.7)
        if c is not None and f is None and _is_color(c, (0.0, 0.0, 0.0), 0.05) and w in (1.42, 1.7):
            # Skip neatline frame itself
            if r.width > 2200 and r.height > 1550:
                continue
            # Skip quad primitives (legend/hatch/road symbols)
            items = d.get("items") or []
            if items and all(it[0] == "qu" for it in items):
                continue
            rings = _drawing_to_rings(d)
            if rings:
                try:
                    poly = _rings_to_geom(rings)
                    if poly is None:
                        open_black += 1
                        continue
                    poly = poly.intersection(neat)
                    # Convert to list of Polygons
                    ps = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
                    for sp in ps:
                        if isinstance(sp, Polygon) and sp.area > 20.0:
                            active_polys.append(sp)
                except Exception:
                    open_black += 1
            else:
                open_black += 1

    # Deduplicate exact duplicate black rings (some GIS exports draw double outlines)
    # Also exclude any polygon largely covered by gray_polys (adjacent map parcels)
    gray_u = unary_union(gray_polys) if gray_polys else None
    dedup = []
    seen_fp = set()
    skipped_gray = 0
    for poly in sorted(active_polys, key=lambda g: -g.area):
        c = poly.centroid
        fp = (round(c.x, 1), round(c.y, 1), round(poly.area, 1))
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        if gray_u is not None:
            try:
                ov = poly.intersection(gray_u).area
                if ov > 0.85 * poly.area:
                    skipped_gray += 1
                    continue
            except Exception:
                pass
        dedup.append(poly)

    # Also detect duplicate/container polygons (e.g. a huge box enclosing 10+ parcels)
    kept = []
    for idx, poly in enumerate(dedup):
        rp = poly.representative_point()
        kept.append({
            "id": idx,
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
            "pt_area": round(poly.area, 2),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "centroid_pt": [round(poly.centroid.x, 2), round(poly.centroid.y, 2)],
            "est_acres": round(poly.area / (scale_pt_per_ft ** 2) / 43560.0, 3),
        })

    # Render annotated overlay PNG at 72 dpi (2592x1728 px)
    pix = pg.get_pixmap(dpi=72)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in kept:
        pts = np.array(p["rings"][0], dtype=np.int32)
        col = (220, 180, 90) if p["id"] % 2 == 0 else (120, 210, 120)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (180, 40, 0), 1)
    blended = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    for p in kept:
        cx, cy = int(p["rep_pt"][0]), int(p["rep_pt"][1])
        cv2.putText(blended, f"p{p['id']}", (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"map_{sheet}_raw_polys.png"), blended)

    _dump_expected_roll(sheet)
    exp_cnt = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.expected_roll.json")))["expected_lot_count"]
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "page_size_pt": [pg.rect.width, pg.rect.height],
        "neatline_pt": list(NEATLINE),
        "scale_bar_span_pt": round(bar_span, 3),
        "scale_pt_per_ft": round(scale_pt_per_ft, 6),
        "scale_ft_per_in": round(72.0 / scale_pt_per_ft, 3),
        "counts": {
            "raw_active_closed": len(active_polys),
            "open_black_paths": open_black,
            "gray_adjacent_polys": len(gray_polys),
            "skipped_gray_dup": skipped_gray,
            "kept_polys": len(kept),
            "expected_roll": exp_cnt,
            "water_polys": len(water_polys),
            "purple_segs": len(purple_lines),
            "blue_segs": len(blue_lines),
        },
        "purple_lines": purple_lines,
        "blue_lines": blue_lines,
        "parcels": kept,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)
    print(f"map {sheet}: kept={len(kept):3d} / expected={exp_cnt:3d} (raw={len(active_polys):3d} open={open_black:2d} gray={len(gray_polys):3d} skip_gray={skipped_gray:2d}) bar={bar_span:.2f}pt ({scale_pt_per_ft:.5f} pt/ft)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    targets = C.ALL_SHEETS if args.all else [f"{int(s):02d}" for s in args.sheets]
    for s in targets:
        extract_sheet(s)


if __name__ == "__main__":
    main()
