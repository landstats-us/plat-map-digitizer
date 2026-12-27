"""Extract razor-sharp vector parcel polygons, red lot-number anchors, and
georeferencing layers (town lines, roads, water, inset footprints) from
Winterport, ME AutoCAD Map 3D tax-map PDFs.

Color/width structure measured across all 19 PDFs (Aerial Survey & Photo, 2023):
  * black w=0.48  : parcel boundaries
  * black w=0.72  : road ROW / heavier lot lines (+ title block bottom-right)
  * black w=1.32  : town boundary lines (+ heavy adjacent-map letters)
  * black w=0.24  : text, dimensions, acreage notes (EXCLUDED from polygonizer)
  * blue  w=0.48  : streams, brooks, Penobscot River shoreline
  * red   w=0.48  : parcel numbers (plus road names, scale bar, north arrow, corner ticks)
  * magenta w=0.72: street numbers
  * green w=0.24  : circled subdivision lot numbers
  * gray  w=0.48  : urban-sheet inset ghost lines (saved separately for U-sheet alignment!)
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
from collections import Counter
import cv2
import numpy as np
import pymupdf
from shapely import STRtree, set_precision
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import unary_union, polygonize, nearest_points
import config as C


def _pt_key(pt, nd: int = 2):
    return (round(pt[0], nd), round(pt[1], nd))


def _color_kind(c) -> str:
    if c is None:
        return "none"
    r, g, b = c
    if r > 0.85 and g < 0.15 and b < 0.15:
        return "red"
    if r > 0.85 and g < 0.15 and b > 0.85:
        return "magenta"
    if g > 0.85 and r < 0.15 and b < 0.15:
        return "green"
    if b > 0.85 and r < 0.15 and g < 0.15:
        return "blue"
    if r < 0.15 and g < 0.15 and b < 0.15:
        return "black"
    if abs(r - g) < 0.08 and abs(g - b) < 0.08 and 0.25 <= r <= 0.85:
        return "gray"
    return "other"


def _in_margin_or_title(r: pymupdf.Rect, pw: float, ph: float) -> bool:
    """Exclude title block (bottom-right), legend (bottom-center), prepared-by (bottom-left),
    and outer red crop corner marks."""
    # Bottom title block: "PROPERTY MAP / TOWN OF WINTERPORT / SCALE / R-X"
    if r.y0 > 690 and r.x0 > 880:
        return True
    # Bottom legend strip: "LEGEND: PARCEL NUMBER ..."
    if r.y0 > 725 and 480 < r.x0 < 880:
        return True
    # Bottom-left credit block: "PREPARED BY: AERIAL SURVEY & PHOTO"
    if r.y0 > 710 and r.x1 < 440:
        return True
    # Outer corner crop ticks (within 25 pt of page edge and short)
    if (r.x0 < 25 or r.x1 > pw - 25) and (r.y0 < 25 or r.y1 > ph - 25) and max(r.width, r.height) < 60:
        return True
    return False


def _read_measure_ft_per_pt(doc: pymupdf.Document, page: pymupdf.Page) -> float:
    obj = doc.xref_object(page.xref)
    vals = [float(x) for x in re.findall(r"/C\s+([0-9.eE+-]+)", obj)]
    if vals and vals[-1] > 1.0:
        return vals[-1]
    return 12.1914 if "u" not in os.path.basename(doc.name or "").lower() else 3.04785


def _detect_north_arrow(page: pymupdf.Page):
    """Detect the red AutoCAD north arrow shaft (single ~38-48 pt red line, vertical-ish).
    Returns (angle_cw_deg, (cx, cy), bbox) or None."""
    rot = page.rotation_matrix
    cands = []
    for d in page.get_drawings():
        if _color_kind(d.get("color")) != "red":
            continue
        r = d["rect"] * rot
        if r.height > 30 and r.width < 60 and len(d.get("items") or []) <= 4:
            for it in d["items"]:
                if it[0] == "l":
                    a, b = it[1] * rot, it[2] * rot
                    ln = math.hypot(b.x - a.x, b.y - a.y)
                    if 30 <= ln <= 65:
                        dx, dy = (b.x - a.x, b.y - a.y) if b.y < a.y else (a.x - b.x, a.y - b.y)
                        cw_deg = math.degrees(math.atan2(dx, -dy))
                        cands.append((ln, cw_deg, ((a.x + b.x) / 2, (a.y + b.y) / 2), (r.x0, r.y0, r.x1, r.y1)))
    if not cands:
        return None
    # Pick the longest arrow shaft that is not near the bottom-right title block
    cands = [c for c in cands if not (c[2][0] > 900 and c[2][1] > 650)]
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    # Average two halves of the arrow shaft if they share the same angle and are collinear-ish
    best = cands[0]
    peers = [c for c in cands if abs(c[1] - best[1]) < 3.0 and math.hypot(c[2][0] - best[2][0], c[2][1] - best[2][1]) < 150]
    ang = sum(c[1] for c in peers) / len(peers)
    cx = sum(c[2][0] for c in peers) / len(peers)
    cy = sum(c[2][1] for c in peers) / len(peers)
    x0 = min(c[3][0] for c in peers) - 18
    y0 = min(c[3][1] for c in peers) - 18
    x1 = max(c[3][2] for c in peers) + 18
    y1 = max(c[3][3] for c in peers) + 18
    return {"cw_deg": round(ang, 3), "center": [round(cx, 1), round(cy, 1)], "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]}


def _extract_items_as_segs(items, rot) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    out = []
    for it in items:
        kind = it[0]
        if kind == "l":
            a, b = it[1] * rot, it[2] * rot
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif kind == "c":
            pts = [it[1] * rot, it[2] * rot, it[3] * rot, it[4] * rot]
            prev = (pts[0].x, pts[0].y)
            for k in range(1, 7):
                t = k / 6.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif kind == "re":
            r = it[1]
            corners = [
                pymupdf.Point(r.x0, r.y0) * rot,
                pymupdf.Point(r.x1, r.y0) * rot,
                pymupdf.Point(r.x1, r.y1) * rot,
                pymupdf.Point(r.x0, r.y1) * rot,
            ]
            for k in range(4):
                a, b = corners[k], corners[(k + 1) % 4]
                if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                    out.append(((a.x, a.y), (b.x, b.y)))
        elif kind == "qu":
            q = it[1]
            corners = [q.ul * rot, q.ur * rot, q.lr * rot, q.ll * rot]
            for k in range(4):
                a, b = corners[k], corners[(k + 1) % 4]
                if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                    out.append(((a.x, a.y), (b.x, b.y)))
    return out


def _is_dashed(d) -> bool:
    dash = d.get("dashes")
    return bool(dash and dash != "[] 0")


def _bridge_collinear_dashes(lines: list[LineString], max_gap: float = 6.5,
                             max_perp: float = 0.8, max_angle_deg: float = 14.0) -> list[LineString]:
    """Connect collinear dangling endpoints (AutoCAD exploded dashed lot/town/match lines).
    Only bridges endpoints whose local tangent directions align within `max_angle_deg`
    and whose perpendicular offset is <= `max_perp` pt."""
    if not lines:
        return lines
    cos_min = math.cos(math.radians(max_angle_deg))

    # Build directed endpoint records: (pt, unit_dir_outward, line_idx, end_i)
    deg = Counter()
    for ls in lines:
        deg[_pt_key(ls.coords[0])] += 1
        deg[_pt_key(ls.coords[-1])] += 1

    dangling = []
    pts_geom = []
    for idx, ls in enumerate(lines):
        c = ls.coords
        if len(c) < 2:
            continue
        for end_i in (0, -1):
            p = c[end_i]
            if deg[_pt_key(p)] != 1:
                continue
            q = c[1] if end_i == 0 else c[-2]
            dx, dy = p[0] - q[0], p[1] - q[1]
            ln = math.hypot(dx, dy)
            if ln < 1e-4:
                continue
            dangling.append((p, (dx / ln, dy / ln), idx, end_i))
            pts_geom.append(Point(p))

    if len(dangling) < 2:
        return lines

    tree = STRtree(pts_geom)
    used = set()
    bridges = []
    # Sort candidate pairs by distance so tightest collinear dashes pair first
    pairs = []
    for i, (p, u, li, _) in enumerate(dangling):
        for j in tree.query(pts_geom[i].buffer(max_gap)):
            if j <= i:
                continue
            p2, u2, lj, _ = dangling[j]
            if li == lj:
                continue
            vx, vy = p2[0] - p[0], p2[1] - p[1]
            d = math.hypot(vx, vy)
            if d < 0.05 or d > max_gap:
                continue
            # Check both tangents point roughly along v (and opposite each other)
            dot1 = (vx * u[0] + vy * u[1]) / d
            dot2 = (-vx * u2[0] - vy * u2[1]) / d
            if dot1 < cos_min or dot2 < cos_min:
                continue
            perp1 = abs(vx * (-u[1]) + vy * u[0])
            perp2 = abs(vx * (-u2[1]) + vy * u2[0])
            if perp1 <= max_perp and perp2 <= max_perp:
                pairs.append((d, i, j))
    pairs.sort()
    for d, i, j in pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        bridges.append(LineString([dangling[i][0], dangling[j][0]]))
    return lines + bridges


def _node_and_snap(lines: list[LineString], snap_tol: float, drop_isolated_len: float = 12.0,
                   max_iters: int = 3, bridge_dashes: bool = True, max_gap: float = 6.5) -> list[LineString]:
    cur = list(lines)
    if not cur:
        return []
    # Pass 0: bridge collinear dashes BEFORE dropping isolated short ticks!
    if bridge_dashes:
        for _ in range(2):
            u = unary_union(cur)
            noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                     if isinstance(g, LineString) and g.length > 0.05]
            bridged = _bridge_collinear_dashes(noded, max_gap=max_gap)
            if len(bridged) == len(noded):
                cur = noded
                break
            cur = bridged

    for it in range(max_iters):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        deg = Counter()
        for ls in noded:
            deg[_pt_key(ls.coords[0])] += 1
            deg[_pt_key(ls.coords[-1])] += 1

        if it == 0:
            tree = STRtree(noded)
            kept = []
            for idx, ls in enumerate(noded):
                k0, k1 = _pt_key(ls.coords[0]), _pt_key(ls.coords[-1])
                if deg[k0] == 1 and deg[k1] == 1 and ls.length < drop_isolated_len:
                    p0, p1 = Point(ls.coords[0]), Point(ls.coords[-1])
                    near0 = any(ci != idx and p0.distance(noded[ci]) <= 2.5 for ci in tree.query(p0.buffer(2.5)))
                    near1 = any(ci != idx and p1.distance(noded[ci]) <= 2.5 for ci in tree.query(p1.buffer(2.5)))
                    if not (near0 or near1):
                        continue
                kept.append(ls)
            if len(kept) != len(noded):
                noded = kept
                deg = Counter()
                for ls in noded:
                    deg[_pt_key(ls.coords[0])] += 1
                    deg[_pt_key(ls.coords[-1])] += 1

        if snap_tol <= 0:
            cur = noded
            break
        tree = STRtree(noded)
        moved = {}
        for idx, ls in enumerate(noded):
            c = list(ls.coords)
            changed = False
            for end_i in (0, -1):
                pt = c[end_i]
                if deg[_pt_key(pt)] != 1:
                    continue
                p = Point(pt)
                best_d = snap_tol + 1e-6
                best_q = None
                for ci in tree.query(p.buffer(snap_tol)):
                    if ci == idx:
                        continue
                    t = noded[ci]
                    d = p.distance(t)
                    if 0.0 < d <= best_d:
                        best_d = d
                        _, q = nearest_points(p, t)
                        best_q = (q.x, q.y)
                if best_q is not None:
                    c[end_i] = best_q
                    changed = True
            if changed:
                moved[idx] = LineString(c)
        if not moved:
            cur = noded
            break
        cur = [moved.get(i, noded[i]) for i in range(len(noded))]

    # Final pass: bridge any remaining collinear gaps opened by snapping (e.g. dash meeting T-junction)
    if bridge_dashes:
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        cur = _bridge_collinear_dashes(noded, max_gap=max_gap)

    u = unary_union(set_precision(unary_union(cur), 0.02))
    return [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]


def _dump_expected_roll(sheet: str):
    if not os.path.exists(C.TAX_ROLL_2023_JSON):
        return
    roll = json.load(open(C.TAX_ROLL_2023_JSON))
    mcode = C.SHEETS[sheet]["map_code"]
    by_lot = {}
    for rec in roll["records"]:
        ml = rec.get("map_lot")
        if not ml or ml["map_code"] != mcode:
            continue
        by_lot.setdefault(ml["lot"], []).append({
            "account": rec["account"],
            "parcelid": rec["parcelid"],
            "map_lot_raw": rec["map_lot_raw"],
            "dot_lot": ml.get("dot_lot"),
            "owner": rec["owner"],
            "taxacres": rec["taxacres"],
            "situs_addr": rec["situs_addr"],
            "total_value": rec["total_value"],
        })
    p = os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")
    with open(p, "w") as f:
        json.dump({"sheet": sheet, "expected_lot_count": len(by_lot), "lots": dict(sorted(by_lot.items()))}, f, indent=2)


def _is_text_stroke_cluster(d_segs) -> bool:
    """Short polyline strokes with many segments or short max segment len are stroked text."""
    if not d_segs:
        return True
    lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in d_segs]
    mx = max(lens)
    tot = sum(lens)
    if mx < 3.5 and tot < 18.0:
        return True
    return False


def extract_sheet(sheet: str, snap_tol: float | None = None, min_area_pt2: float | None = None):
    C.ensure_dirs()
    info = C.SHEETS[sheet]
    is_urban = info["kind"] == "urban"
    if snap_tol is None:
        snap_tol = 1.2 if is_urban else 0.8
    if min_area_pt2 is None:
        min_area_pt2 = 80.0 if is_urban else 12.0

    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    ft_per_pt = _read_measure_ft_per_pt(doc, pg)
    north = _detect_north_arrow(pg)

    # Collect layers
    bdy_lines = []      # parcel boundaries + roads + shorelines
    town_lines = []     # black w=1.32 long segments (town boundary!)
    road_lines = []     # black w=0.72 long segments (roads/ROW)
    water_lines = []    # blue w=0.48 segments
    gray_lines = []     # urban inset ghost lines on rural sheets
    red_glyph_boxes = []  # bounding boxes of red parcel-number strokes

    # Collect all lines (excluding text/title/north arrow)
    for d in pg.get_drawings():
        ck = _color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if _in_margin_or_title(r, pw, ph):
            continue
        # Skip north arrow area
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue

        if ck == "red":
            # Exclude long red road/border lines; keep compact glyph strokes for lot-number OCR
            if w <= 0.6 and max(r.width, r.height) < 35:
                red_glyph_boxes.append([round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)])
            continue

        if ck == "gray":
            # Ghost lines of U-1..U-6 drawn inside rural sheets — save for U-sheet alignment!
            segs = _extract_items_as_segs(d.get("items") or [], rot)
            for p1, p2 in segs:
                gray_lines.append(LineString([p1, p2]))
            continue

        if ck == "blue":
            segs = _extract_items_as_segs(d.get("items") or [], rot)
            # Only include real river/brook lines (skip tiny marsh tufts)
            if max(r.width, r.height) >= 8.0:
                for p1, p2 in segs:
                    ls = LineString([p1, p2])
                    water_lines.append(ls)
                    bdy_lines.append(ls)
            continue

        if ck == "black":
            # Skip thin text/dimensions/arrows (w=0.24)
            if w < 0.35:
                continue
            segs = _extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]
            max_seg = max(lens)
            # w=1.32 includes BOTH town boundary lines (solid + dashed) AND adjacent-map labels "R-5"
            if w >= 1.1:
                if len(segs) <= 3 and (max_seg >= 12.0 or (len(segs) == 1 and max_seg >= 1.8)):
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        town_lines.append(ls)
                        bdy_lines.append(ls)
                continue
            # w=0.72: roads/ROW (and occasional short arrows/symbols)
            if w >= 0.62:
                if max_seg >= 5.0:
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        road_lines.append(ls)
                        bdy_lines.append(ls)
                continue
            # w=0.48: parcel lines! Keep single/short dash segments (AutoCAD explodes dashed lines!).
            # Only drop multi-segment tiny glyphs (e.g. circles/crosses/arrows with >= 4 tiny segs).
            if len(segs) >= 4 and max_seg < 3.5:
                continue
            for p1, p2 in segs:
                bdy_lines.append(LineString([p1, p2]))

    # Note: town_lines now also includes individual dashes of dashed town lines,
    # keep only segments connected into lines >= 10pt when saving town_lines
    noded_town = _node_and_snap(town_lines, snap_tol=0.8, drop_isolated_len=8.0, max_iters=1, bridge_dashes=True, max_gap=7.5)
    town_lines = [ls for ls in noded_town if ls.length >= 12.0]

    noded = _node_and_snap(bdy_lines, snap_tol=snap_tol, bridge_dashes=True, max_gap=7.5)
    faces = list(polygonize(noded))

    # Build STRtree of gray lines to flag urban-inset placeholder cutouts on rural sheets
    gray_union_buf = None
    if not is_urban and len(gray_lines) >= 20:
        # Cluster gray lines that lie close together (an urban inset cutout)
        gray_union_buf = unary_union([ls.buffer(3.0) for ls in gray_lines])

    # Identify parcel vs road corridor vs tiny noise vs empty urban-inset cutout
    kept = []
    dropped_tiny = 0
    dropped_road = 0
    dropped_inset = 0
    dropped_river = 0

    for poly in faces:
        if poly.is_empty or poly.area < min_area_pt2:
            dropped_tiny += 1
            continue
        area_ft2 = poly.area * (ft_per_pt ** 2)
        area_ac = area_ft2 / 43560.0

        # Minimum oriented bbox for road corridor test
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 4:
            e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            short_pt, long_pt = min(e1, e2), max(e1, e2)
        else:
            short_pt, long_pt = 0.0, 0.0
        short_ft = short_pt * ft_per_pt
        aspect = long_pt / max(0.05, short_pt)
        compact = (4 * math.pi * poly.area) / max(0.01, poly.length ** 2)

        # Urban-inset cutout placeholder on rural sheet: large interior filled with gray ghost lines
        if gray_union_buf is not None and area_ac > 1.5:
            ov = poly.intersection(gray_union_buf).area / poly.area
            # Count how many red glyph boxes fall inside this face (real parcels have red parcel numbers!)
            pb = poly.bounds
            n_red = sum(1 for bx in red_glyph_boxes if bx[0] >= pb[0] and bx[2] <= pb[2] and bx[1] >= pb[1] and bx[3] <= pb[3] and poly.contains(Point((bx[0]+bx[2])/2, (bx[1]+bx[3])/2)))
            if ov > 0.25 and n_red == 0:
                dropped_inset += 1
                continue

        # Road corridor / narrow ROW strip (long, narrow, low compactness, no interior red parcel label)
        if short_ft < 80.0 and aspect > 6.5 and compact < 0.16:
            pb = poly.bounds
            n_red = sum(1 for bx in red_glyph_boxes if bx[0] >= pb[0] and bx[2] <= pb[2] and bx[1] >= pb[1] and bx[3] <= pb[3] and poly.contains(Point((bx[0]+bx[2])/2, (bx[1]+bx[3])/2)))
            if n_red == 0:
                dropped_road += 1
                continue

        # Stream/marsh strip bounded purely by blue water lines
        # (only drop tiny slivers < 0.1 ac with no red number)
        if area_ac < 0.05:
            pb = poly.bounds
            n_red = sum(1 for bx in red_glyph_boxes if bx[0] >= pb[0] and bx[2] <= pb[2] and bx[1] >= pb[1] and bx[3] <= pb[3] and poly.contains(Point((bx[0]+bx[2])/2, (bx[1]+bx[3])/2)))
            if n_red == 0:
                dropped_tiny += 1
                continue

        rp = poly.representative_point()
        kept.append({
            "id": len(kept),
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in hole.coords] for hole in poly.interiors],
            "pt_area": round(poly.area, 2),
            "calc_acres_raw": round(area_ac, 4),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "centroid_pt": [round(poly.centroid.x, 2), round(poly.centroid.y, 2)],
            "short_ft": round(short_ft, 1),
            "aspect": round(aspect, 2),
            "compact": round(compact, 3),
        })

    # Dangle stats
    deg = Counter()
    for ls in noded:
        deg[_pt_key(ls.coords[0])] += 1
        deg[_pt_key(ls.coords[-1])] += 1
    dangles = sum(1 for v in deg.values() if v == 1)

    # Render QA overlay at 150 dpi (2550x1650)
    scale = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in kept:
        pts = np.array([[x * scale, y * scale] for x, y in p["rings"][0]], dtype=np.int32)
        color = (220, 175, 90) if p["id"] % 2 == 0 else (120, 210, 120)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, (180, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    _dump_expected_roll(sheet)
    exp_cnt = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))["expected_lot_count"]

    out = {
        "sheet": sheet,
        "map_code": info["map_code"],
        "kind": info["kind"],
        "page_size_pt": [pw, ph],
        "ft_per_pt": round(ft_per_pt, 6),
        "m_per_pt": round(ft_per_pt * C.M_PER_FT, 6),
        "north_arrow": north,
        "snap_tol": snap_tol,
        "counts": {
            "raw_faces": len(faces),
            "kept_polys": len(kept),
            "expected_roll_lots": exp_cnt,
            "dropped_tiny": dropped_tiny,
            "dropped_road": dropped_road,
            "dropped_inset": dropped_inset,
            "dangles": dangles,
            "town_segs": len(town_lines),
            "road_segs": len(road_lines),
            "water_segs": len(water_lines),
            "gray_segs": len(gray_lines),
            "red_glyphs": len(red_glyph_boxes),
        },
        "town_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in town_lines],
        "road_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in road_lines],
        "water_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in water_lines],
        "gray_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in gray_lines],
        "red_glyph_boxes": red_glyph_boxes,
        "parcels": kept,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)

    c = out["counts"]
    na = north["cw_deg"] if north else None
    print(
        f"{sheet}: kept={c['kept_polys']:3d} / roll={exp_cnt:3d} "
        f"(raw={c['raw_faces']:3d} dt={c['dropped_tiny']:2d} dr={c['dropped_road']:2d} "
        f"di={c['dropped_inset']:2d} dang={c['dangles']:3d}) "
        f"ft/pt={ft_per_pt:.4f} north={na} gray={c['gray_segs']:4d} town={c['town_segs']:2d}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--snap-tol", type=float, default=None)
    ap.add_argument("--min-area", type=float, default=None)
    args = ap.parse_args()
    targets = C.ALL_SHEETS if args.all else [s.upper() for s in args.sheets]
    for s in targets:
        extract_sheet(s, snap_tol=args.snap_tol, min_area_pt2=args.min_area)


if __name__ == "__main__":
    main()
