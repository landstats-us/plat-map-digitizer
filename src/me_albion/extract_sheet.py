"""Extract pure vector CAD geometry from Albion, ME AutoCAD Map 3D 2015 tax-map PDFs.

All 18 PDFs (MAP-01..17 + MAP-INDEX) use consistent monochrome linewidth layers:
  lw=0.24 pt: owner names, dimensions, deed hooks, wetland symbols, title-block text
  lw=0.48 pt: parcel boundaries, streams/brooks, AND parcel-number glyph strokes
  lw=0.72 pt: road ROW casings (paired parallel edges) + curved arcs
  lw=0.96 pt: town boundary lines + adjacent-map / town name labels
  lw=1.56 pt: sheet number (on MAP-01..17) / sheet-outline polygons (on MAP-INDEX)

Output per sheet: data/albion/work/sheets/<SS>_raw.json
"""
from __future__ import annotations
import json
import math
import os
import re
import sys
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union
import config as C


def _eval_cubic(p0, p1, p2, p3, t):
    mt = 1.0 - t
    return (
        mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
        mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
    )


def _eval_quad(p0, p1, p2, t):
    mt = 1.0 - t
    return (
        mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0],
        mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1],
    )


def _drawing_to_polylines(dr: dict, rot: pymupdf.Matrix) -> list[list[tuple[float, float]]]:
    """Flatten a PyMuPDF drawing into rotated landscape polylines (pt)."""
    polys: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def _pt(p):
        rp = p * rot
        return (round(float(rp.x), 3), round(float(rp.y), 3))

    def _flush():
        nonlocal cur
        if len(cur) >= 2:
            polys.append(cur)
        cur = []

    def _append_pt(xy):
        if not cur or math.hypot(xy[0] - cur[-1][0], xy[1] - cur[-1][1]) > 0.02:
            cur.append(xy)

    for it in dr["items"]:
        kind = it[0]
        if kind == "l":
            p0, p1 = _pt(it[1]), _pt(it[2])
            if cur and math.hypot(p0[0] - cur[-1][0], p0[1] - cur[-1][1]) > 0.05:
                _flush()
            _append_pt(p0)
            _append_pt(p1)
        elif kind == "c":
            p0, p1, p2, p3 = _pt(it[1]), _pt(it[2]), _pt(it[3]), _pt(it[4])
            if cur and math.hypot(p0[0] - cur[-1][0], p0[1] - cur[-1][1]) > 0.05:
                _flush()
            length_est = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
            steps = max(4, min(16, int(math.ceil(length_est / 3.0))))
            for k in range(steps + 1):
                _append_pt(_eval_cubic(p0, p1, p2, p3, k / steps))
        elif kind == "qu":
            q = it[1]
            pts = [_pt(q.ul), _pt(q.ur), _pt(q.lr), _pt(q.ll), _pt(q.ul)]
            _flush()
            polys.append(pts)
        elif kind == "re":
            r = it[1]
            pts = [
                _pt(pymupdf.Point(r.x0, r.y0)),
                _pt(pymupdf.Point(r.x1, r.y0)),
                _pt(pymupdf.Point(r.x1, r.y1)),
                _pt(pymupdf.Point(r.x0, r.y1)),
                _pt(pymupdf.Point(r.x0, r.y0)),
            ]
            _flush()
            polys.append(pts)
    if dr.get("closePath") and len(cur) >= 3:
        if math.hypot(cur[0][0] - cur[-1][0], cur[0][1] - cur[-1][1]) > 0.02:
            cur.append(cur[0])
    _flush()
    return polys


def _poly_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _poly_bbox(pts: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _extract_measure_scale(doc: pymupdf.Document, page: pymupdf.Page) -> float:
    obj = doc.xref_object(page.xref)
    mc = re.search(r"/X\s*\[\s*<<\s*/C\s*([\d.eE+-]+)", obj)
    if not mc:
        raise RuntimeError(f"No /Measure /X /C scale found in PDF")
    return float(mc.group(1))


def _detect_north_arrow_boxes(lines_048: list[list[tuple[float, float]]], w: float, h: float) -> tuple[list[tuple[float, float, float, float]], float | None]:
    """Find AutoCAD north-arrow shaft (~162-165 pt, near-vertical in left/right margin) and exclude bbox."""
    boxes = []
    ang_cw = None
    for pts in lines_048:
        ln = _poly_length(pts)
        if not (150.0 <= ln <= 178.0):
            continue
        x0, y0, x1, y1 = _poly_bbox(pts)
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        if abs(dy) < 0.85 * ln:
            continue
        mx = (x0 + x1) / 2.0
        if mx < 190.0 or mx > w - 260.0:
            if dy > 0:
                dx, dy = -dx, -dy
            ang_cw = math.degrees(math.atan2(dx, -dy))
            boxes.append((x0 - 25.0, y0 - 15.0, x1 + 25.0, y1 + 15.0))
    return boxes, ang_cw


def _in_any_box(pts: list[tuple[float, float]], boxes: list[tuple[float, float, float, float]]) -> bool:
    if not boxes:
        return False
    x0, y0, x1, y1 = _poly_bbox(pts)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    for bx0, by0, bx1, by1 in boxes:
        if bx0 <= cx <= bx1 and by0 <= cy <= by1:
            return True
    return False


def _detect_exclusion_boxes(lines_by_lw: dict[float, list], w: float, h: float, sheet: str) -> tuple[list[tuple[float, float, float, float]], float | None]:
    """Exclude page corner crop ticks, title block, legend, scale bar, and north arrow."""
    boxes = [
        # Crop corner ticks at outer L-brackets
        (0.0, 0.0, 105.0, 52.0),
        (w - 105.0, 0.0, w, 52.0),
        (0.0, h - 52.0, 105.0, h),
        (w - 105.0, h - 52.0, w, h),
        # Title block & scale bar (bottom-right on all sheets)
        (w - 215.0, h - 125.0, w, h),
    ]
    # Do NOT exclude detected "north arrow" bboxes: near-vertical 150-178 pt parcel lines
    # triggered false positives on MAP-02/03/07/08/10 and erased valid parcel corners!
    # The true north arrow is an open floating glyph ignored by polygonize().
    _, ang_cw = _detect_north_arrow_boxes(lines_by_lw.get(0.48, []), w, h)
    return boxes, ang_cw


def _is_corner_tick(pts: list[tuple[float, float]], w: float, h: float) -> bool:
    x0, y0, x1, y1 = _poly_bbox(pts)
    near_left = x0 < 90
    near_right = x1 > w - 90
    near_top = y0 < 50
    near_bot = y1 > h - 50
    return (near_left or near_right) and (near_top or near_bot) and len(pts) <= 4


def _classify_048(
    lines_048: list[list[tuple[float, float]]],
    roads: list[list[tuple[float, float]]],
    town_long: list[list[tuple[float, float]]],
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Split lw=0.48 polylines into (boundary_lines, label_glyph_strokes).

    Parcel number glyphs are compact disconnected stroke clusters (max_dim < 10 pt,
    total_len < 22 pt) that do NOT connect to the boundary line network.
    """
    # Seed structural lines: obviously long lw=0.48, roads, and long town boundary segments
    seed_lines = []
    cand_short = []
    boundary = []
    for pts in lines_048:
        x0, y0, x1, y1 = _poly_bbox(pts)
        max_dim = max(x1 - x0, y1 - y0)
        ln = _poly_length(pts)
        if max_dim >= 12.0 or ln >= 20.0 or len(pts) >= 14:
            boundary.append(pts)
            seed_lines.append(LineString(pts))
        else:
            cand_short.append(pts)

    for pts in roads + town_long:
        if len(pts) >= 2:
            seed_lines.append(LineString(pts))

    if not seed_lines:
        return boundary, cand_short

    # Iteratively absorb short segments that connect at an endpoint to the boundary network
    # (catches tiny lot jogs, short cul-de-sac stubs, and stream segments)
    # Use a careful threshold: a glyph NEVER has both endpoints on a boundary, and usually
    # floats completely inside a parcel (> 1.0 pt away from any boundary).
    # First check: a segment touching boundary at BOTH ends (<= 0.7 pt) or one end long (>= 7 pt)
    tree = STRtree(seed_lines)
    seed_endpoints = []
    for ls in seed_lines:
        c = ls.coords
        seed_endpoints.append(Point(c[0]))
        seed_endpoints.append(Point(c[-1]))
    ep_tree = STRtree(seed_endpoints)

    glyphs = []
    absorbed = []
    for pts in cand_short:
        ln = _poly_length(pts)
        x0, y0, x1, y1 = _poly_bbox(pts)
        max_dim = max(x1 - x0, y1 - y0)
        p0, p1 = Point(pts[0]), Point(pts[-1])
        d0 = min((seed_lines[i].distance(p0) for i in tree.query(p0.buffer(1.0))), default=99.0)
        d1 = min((seed_lines[i].distance(p1) for i in tree.query(p1.buffer(1.0))), default=99.0)
        # Closed tiny circle (plan lot numbers like ①, ②)? Exclude from boundaries AND parcel glyphs!
        is_closed = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.4 and len(pts) >= 6
        if is_closed and max_dim < 10.0:
            continue
        # If both endpoints touch boundary network (tiny jog/closure segment) OR length >= 7 and one end touches
        if (d0 <= 0.75 and d1 <= 0.75) or (ln >= 6.5 and min(d0, d1) <= 0.55):
            # Guard against parcel digit '1' or '-' accidentally near a narrow lot line?
            # If max_dim < 6.0 and total vertices <= 2 and d0/d1 aren't BOTH < 0.25, keep as glyph!
            if max_dim < 6.5 and not (d0 <= 0.35 and d1 <= 0.35):
                glyphs.append(pts)
            else:
                absorbed.append(pts)
                boundary.append(pts)
        else:
            # Keep if likely a dashed boundary line? Check later — for now, glyph!
            glyphs.append(pts)

    # Also detect straight collinear dashed lw=0.48 boundary lines? On Albion maps dashed parcel
    # hooks/ROW lines are lw=0.24, while lw=0.48 glyphs are digits/letters/hyphens.
    # Just in case, run a quick second pass absorbing short segments bridging two boundary endpoints.
    still_glyphs = []
    if absorbed:
        all_b_ls = [LineString(p) for p in boundary]
        b_tree = STRtree(all_b_ls)
        for pts in glyphs:
            p0, p1 = Point(pts[0]), Point(pts[-1])
            d0 = min((all_b_ls[i].distance(p0) for i in b_tree.query(p0.buffer(0.6))), default=99.0)
            d1 = min((all_b_ls[i].distance(p1) for i in b_tree.query(p1.buffer(0.6))), default=99.0)
            if d0 <= 0.35 and d1 <= 0.35:
                boundary.append(pts)
            else:
                still_glyphs.append(pts)
    else:
        still_glyphs = glyphs

    return boundary, still_glyphs


def _is_stream_like(pts: list[tuple[float, float]]) -> bool:
    return len(pts) >= 18 and _poly_length(pts) >= 25.0


def _exclude_text_clusters_from_096(lines_096: list[list[tuple[float, float]]], w: float, h: float) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Separate long town-boundary segments (lw=0.96) from adjacent-map / town name labels."""
    bdy = []
    labels = []
    for pts in lines_096:
        if _is_corner_tick(pts, w, h):
            continue
        ln = _poly_length(pts)
        x0, y0, x1, y1 = _poly_bbox(pts)
        max_dim = max(x1 - x0, y1 - y0)
        # Adjacent map labels like "M2", "CHINA", "FREEDOM" are individual letters ~8-14 pt tall!
        # Town boundary dashes/lines are either long (>= 15 pt) or sit in a long straight chain.
        if max_dim >= 16.0 or ln >= 18.0:
            bdy.append(pts)
        else:
            labels.append(pts)
    return bdy, labels


def _absorb_dashed_town_bdy(
    bdy_long: list[list[tuple[float, float]]],
    cand_short: list[list[tuple[float, float]]],
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Re-absorb lw=0.96 dash segments collinear with long town boundary lines."""
    if not bdy_long:
        return bdy_long, cand_short
    # Town boundary on Aerial Survey maps uses a long-dash-short-dash pattern along straight edges
    out_bdy = list(bdy_long)
    out_lbl = []
    changed = True
    while changed:
        changed = False
        ls_list = [LineString(p) for p in out_bdy]
        tree = STRtree(ls_list)
        rem = []
        for pts in cand_short:
            ln = _poly_length(pts)
            if ln < 1.5 or len(pts) > 4:
                out_lbl.append(pts)
                continue
            p0, p1 = pts[0], pts[-1]
            # Direction of short segment
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            if ln < 0.1:
                out_lbl.append(pts)
                continue
            ux, uy = dx / ln, dy / ln
            mid = Point((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            # Check if within 16 pt of a town-boundary line and aligned within 8 deg
            hit = False
            for i in tree.query(mid.buffer(18.0)):
                ref = out_bdy[i]
                for k in range(len(ref) - 1):
                    rx0, ry0 = ref[k]
                    rx1, ry1 = ref[k + 1]
                    rln = math.hypot(rx1 - rx0, ry1 - ry0)
                    if rln < 12.0:
                        continue
                    rux, ruy = (rx1 - rx0) / rln, (ry1 - ry0) / rln
                    if abs(ux * rux + uy * ruy) > 0.99:
                        # perpendicular distance of mid to segment
                        d_perp = abs((mid.x - rx0) * (-ruy) + (mid.y - ry0) * rux)
                        # projection along segment extension within 18 pt
                        t = (mid.x - rx0) * rux + (mid.y - ry0) * ruy
                        if d_perp < 0.8 and -18.0 <= t <= rln + 18.0:
                            hit = True
                            break
                if hit:
                    break
            if hit:
                out_bdy.append(pts)
                changed = True
            else:
                rem.append(pts)
        cand_short = rem
    return out_bdy, out_lbl


def _exclude_text_from_072(lines_072: list[list[tuple[float, float]]], w: float, h: float) -> list[list[tuple[float, float]]]:
    """Keep road ROW lines (lw=0.72), dropping title/legend/crop lines."""
    out = []
    for pts in lines_072:
        if _is_corner_tick(pts, w, h):
            continue
        x0, y0, x1, y1 = _poly_bbox(pts)
        # Drop tiny glyphs in title block (already boxed) or lone short dots
        if _poly_length(pts) < 1.0:
            continue
        out.append(pts)
    return out


def _bridge_town_bdy_dashes(bdy_lines: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Connect collinear gaps (<= 26 pt) between town-boundary long-dash-short-dash segments."""
    if not bdy_lines:
        return []
    # Collect endpoints with their tangent direction
    segs = []
    for pts in bdy_lines:
        if len(pts) < 2:
            continue
        segs.append(pts)
    bridged = list(segs)
    # Build endpoint list: (x, y, seg_idx, is_start, ux_outward, uy_outward)
    eps = []
    for i, pts in enumerate(segs):
        l0 = math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
        if l0 > 0.1:
            eps.append((pts[0][0], pts[0][1], i, (pts[0][0] - pts[1][0]) / l0, (pts[0][1] - pts[1][1]) / l0))
        l1 = math.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
        if l1 > 0.1:
            eps.append((pts[-1][0], pts[-1][1], i, (pts[-1][0] - pts[-2][0]) / l1, (pts[-1][1] - pts[-2][1]) / l1))
    ep_pts = [Point(e[0], e[1]) for e in eps]
    if not ep_pts:
        return bridged
    tree = STRtree(ep_pts)
    used = set()
    for a, (ax, ay, ai, aux, auy) in enumerate(eps):
        if a in used:
            continue
        best = None
        best_d = 26.0
        for b in tree.query(Point(ax, ay).buffer(26.0)):
            if b <= a or b in used:
                continue
            bx, by, bi, bux, buy = eps[b]
            if bi == ai:
                continue
            d = math.hypot(bx - ax, by - ay)
            if d < 0.2 or d > best_d:
                continue
            vx, vy = (bx - ax) / d, (by - ay) / d
            # Both outward tangents should point toward each other (aligned with v and -v)
            if (aux * vx + auy * vy) > 0.96 and (bux * (-vx) + buy * (-vy)) > 0.96:
                best_d = d
                best = b
        if best is not None:
            used.add(a)
            used.add(best)
            bx, by = eps[best][0], eps[best][1]
            bridged.append([(ax, ay), (bx, by)])
    return bridged


def extract_sheet(sheet: str) -> dict:
    pdf_path = C.raw_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    rot = pg.rotation_matrix
    w, h = float(pg.rect.width), float(pg.rect.height)
    scale_ft_per_pt = _extract_measure_scale(doc, pg)
    m_per_pt = scale_ft_per_pt * C.M_PER_FT

    lines_by_lw: dict[float, list[list[tuple[float, float]]]] = {}
    for dr in pg.get_drawings():
        lw = round(dr.get("width") or 0.0, 2)
        if lw == 0.0:
            continue
        polys = _drawing_to_polylines(dr, rot)
        if polys:
            lines_by_lw.setdefault(lw, []).extend(polys)

    ex_boxes, ang_cw = _detect_exclusion_boxes(lines_by_lw, w, h, sheet)

    raw_048 = [p for p in lines_by_lw.get(0.48, []) if not _in_any_box(p, ex_boxes) and not _is_corner_tick(p, w, h)]
    raw_072 = [p for p in lines_by_lw.get(0.72, []) if not _in_any_box(p, ex_boxes)]
    raw_096 = [p for p in lines_by_lw.get(0.96, []) if not _in_any_box(p, ex_boxes)]
    raw_024 = [p for p in lines_by_lw.get(0.24, []) if not _in_any_box(p, ex_boxes) and not _is_corner_tick(p, w, h)]

    roads = _exclude_text_from_072(raw_072, w, h)
    bdy_long, bdy_short = _exclude_text_clusters_from_096(raw_096, w, h)
    town_bdy_raw, adj_labels = _absorb_dashed_town_bdy(bdy_long, bdy_short)
    town_bdy_bridged = _bridge_town_bdy_dashes(town_bdy_raw)

    # Exclude exact north-arrow head / legend line (if any crept past box)
    # Remove any lw=0.48 segments whose bbox sits inside title-block / legend text region
    # Detect "LEGEND:" lines in 0.48 — usually none (just short sample dashed line near bottom right)
    boundary_048, label_glyphs_048 = _classify_048(raw_048, roads, town_bdy_bridged)
    streams = [p for p in boundary_048 if _is_stream_like(p)]

    out = {
        "sheet": sheet,
        "pdf": os.path.basename(pdf_path),
        "width_pt": w,
        "height_pt": h,
        "scale_ft_per_pt": scale_ft_per_pt,
        "m_per_pt": m_per_pt,
        "north_arrow_deg_cw": ang_cw,
        "raw_048": raw_048,
        "boundary_048": boundary_048,
        "label_glyphs_048": label_glyphs_048,
        "streams_048": streams,
        "roads": roads,
        "town_bdy": town_bdy_bridged,
        "town_bdy_raw": town_bdy_raw,
        "adj_labels_096": adj_labels,
        "annot_024": raw_024,
    }
    out_dir = os.path.join(C.WORK_DIR, "sheets")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{sheet}_raw.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    doc.close()
    return out


def extract_index() -> dict:
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    rot = pg.rotation_matrix
    w, h = float(pg.rect.width), float(pg.rect.height)
    scale_ft_per_pt = _extract_measure_scale(doc, pg)
    m_per_pt = scale_ft_per_pt * C.M_PER_FT

    lines_by_lw: dict[float, list] = {}
    for dr in pg.get_drawings():
        lw = round(dr.get("width") or 0.0, 2)
        if lw == 0.0:
            continue
        polys = _drawing_to_polylines(dr, rot)
        if polys:
            lines_by_lw.setdefault(lw, []).extend(polys)

    # Title block bottom-right & frame border rectangle!
    frame_box = (60.0, 35.0, w - 35.0, h - 25.0)
    # Remove outer full-page border lines (lw=0.96 spanning >900 pt)
    town_raw = []
    for p in lines_by_lw.get(0.96, []):
        x0, y0, x1, y1 = _poly_bbox(p)
        if max(x1 - x0, y1 - y0) > 650.0 or x0 > 900.0 or x0 < 150.0:
            continue
        town_raw.append(p)
    bdy_long, bdy_short = _exclude_text_clusters_from_096(town_raw, w, h)
    town_bdy_raw, _ = _absorb_dashed_town_bdy(bdy_long, bdy_short)
    town_bdy = _bridge_town_bdy_dashes(town_bdy_raw)

    roads = []
    for p in lines_by_lw.get(0.72, []):
        x0, y0, x1, y1 = _poly_bbox(p)
        if x0 < 250.0 or x0 > 920.0 or y0 < 35.0 or y1 > h - 30.0:
            continue
        roads.append(p)

    sheet_lines_156 = []
    for p in lines_by_lw.get(1.56, []):
        x0, y0, x1, y1 = _poly_bbox(p)
        if x0 < 250.0 or x0 > 920.0 or y0 < 35.0 or y1 > h - 30.0:
            continue
        sheet_lines_156.append(p)

    # Also grab sheet-number text labels on MAP-INDEX
    text_labels = []
    for b in pg.get_text("dict")["blocks"]:
        if "lines" not in b:
            continue
        for ln in b["lines"]:
            for sp in ln["spans"]:
                t = sp["text"].strip()
                if re.match(r"^\d{1,2}$", t):
                    r = pymupdf.Rect(sp["bbox"])
                    text_labels.append({"text": t, "cx": (r.x0 + r.x1) / 2.0, "cy": (r.y0 + r.y1) / 2.0})

    _, ang_cw = _detect_north_arrow_boxes(lines_by_lw.get(0.48, []), w, h)

    out = {
        "width_pt": w,
        "height_pt": h,
        "scale_ft_per_pt": scale_ft_per_pt,
        "m_per_pt": m_per_pt,
        "north_arrow_deg_cw": ang_cw,
        "town_bdy": town_bdy,
        "roads": roads,
        "sheet_lines_156": sheet_lines_156,
        "text_labels": text_labels,
    }
    out_path = os.path.join(C.WORK_DIR, "index_raw.json")
    os.makedirs(C.WORK_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)
    doc.close()
    return out


def render_diagnostic(raw: dict, out_png: str):
    from PIL import Image, ImageDraw
    s = 2.0
    im = Image.new("RGB", (int(raw["width_pt"] * s), int(raw["height_pt"] * s)), "white")
    dr = ImageDraw.Draw(im)
    def draw_list(lst, col, wpx=1):
        for p in lst:
            if len(p) >= 2:
                dr.line([(x * s, y * s) for x, y in p], fill=col, width=wpx)
    draw_list(raw.get("annot_024", []), (225, 225, 225), 1)
    draw_list(raw.get("boundary_048", []), (0, 0, 220), 2)
    draw_list(raw.get("label_glyphs_048", []), (220, 0, 0), 2)
    draw_list(raw.get("roads", []), (255, 140, 0), 2)
    draw_list(raw.get("town_bdy", []), (0, 160, 0), 3)
    draw_list(raw.get("sheet_lines_156", []), (150, 0, 200), 3)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    im.save(out_png)


def main():
    C.ensure_dirs()
    args = sys.argv[1:]
    sheets = C.ALL_SHEETS if (not args or "--all" in args) else [a.zfill(2) for a in args if a.isdigit()]
    if "--index" in args or not args or "--all" in args:
        idx = extract_index()
        render_diagnostic(idx, os.path.join(C.QA_DIR, "inspect", "index_classified.png"))
        print(
            f"INDEX: scale={idx['scale_ft_per_pt']:.5f} ft/pt north_cw={idx['north_arrow_deg_cw']} "
            f"bdy={len(idx['town_bdy'])} roads={len(idx['roads'])} s156={len(idx['sheet_lines_156'])} labels={len(idx['text_labels'])}"
        )
    for s in sheets:
        raw = extract_sheet(s)
        print(
            f"MAP-{s}: scale={raw['scale_ft_per_pt']:.5f} ft/pt north_cw={raw['north_arrow_deg_cw']} "
            f"bdy048={len(raw['boundary_048'])} glyphs={len(raw['label_glyphs_048'])} "
            f"roads={len(raw['roads'])} town={len(raw['town_bdy'])}"
        )
        if s in ("01", "06", "11", "15", "16", "17"):
            render_diagnostic(raw, os.path.join(C.QA_DIR, "inspect", f"MAP-{s}_classified.png"))


if __name__ == "__main__":
    main()
