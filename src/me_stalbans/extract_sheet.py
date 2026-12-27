"""Extract pure vector CAD geometry from St. Albans, ME AutoCAD Map 3D 2015 tax-map PDFs.

Linewidth semantics across albans-01..30 + albansindex.pdf (verified programmatically):
  lw=0.24 pt: owner names, dimensions, deed hooks, wetland tufts, easements (ignored)
  lw=0.36 pt: subdivision diamond lot numbers & match-label text (ignored)
  lw=0.48 pt: parcel boundaries, streams, AND parcel-number glyph strokes
  lw=0.72 pt: road ROW casings, road names, AND exploded dash-dot-dot shorelines
              (EXCEPTION: albans-02 and albans-05 put roads on lw=0.96!)
  lw=0.96 pt: roads on albans-02/05; adjacent-map labels elsewhere; town bdy + sheet grid on index
  lw=1.08 pt: town boundary dashes (e.g. albans-01), panel dividers on albans-30, adj-map/lake labels

albans-30.pdf is split cleanly into 3 virtual sheets (30A, 30B, 30C) along the two
vertical lw=1.08 divider lines at x=461.44 pt and x=813.40 pt (y < 681.88 pt).

Output per sheet: data/stalbans/work/sheets/<SS>_raw.json
"""
from __future__ import annotations
import json
import math
import os
import re
import sys
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point
import config as C


def _eval_cubic(p0, p1, p2, p3, t):
    mt = 1.0 - t
    return (
        mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
        mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
    )


def _drawing_to_polylines(dr: dict, rot: pymupdf.Matrix) -> list[list[tuple[float, float]]]:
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
        raise RuntimeError("No /Measure /X /C scale found in PDF")
    return float(mc.group(1))


def _in_box(pts: list[tuple[float, float]], bx: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = _poly_bbox(pts)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3]


def _in_any_box(pts: list[tuple[float, float]], boxes: list[tuple[float, float, float, float]]) -> bool:
    return any(_in_box(pts, b) for b in boxes)


def _is_outer_frame_line(pts: list[tuple[float, float]], w: float, h: float) -> bool:
    x0, y0, x1, y1 = _poly_bbox(pts)
    # Full-page outer neatline borders sit near x~66, x~1158, y~17, y~775
    if (x1 - x0) > 850.0 and (y0 < 30.0 or y1 > h - 30.0):
        return True
    if (y1 - y0) > 550.0 and (x0 < 85.0 or x1 > w - 80.0):
        return True
    return False


def _filter_panel(polys: list[list[tuple[float, float]]], panel_clip: tuple[float, float, float, float] | None):
    if panel_clip is None:
        return polys
    px0, px1, py0, py1 = panel_clip
    out = []
    for p in polys:
        x0, y0, x1, y1 = _poly_bbox(p)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        # Exclude panel divider vertical lines sitting right on px0/px1
        if (x1 - x0) < 3.0 and (y1 - y0) > 400.0 and (abs(cx - px0) < 4.0 or abs(cx - px1) < 4.0):
            continue
        if px0 <= cx < px1 and py0 <= cy < py1:
            out.append(p)
    return out


def _detect_north_arrow_angle(lines_024: list, lines_048: list, w: float, h: float) -> float | None:
    """Detect angle (deg CW from up) of the Aerial Survey north arrow if present."""
    # Wait: georeference.py also sweeps robustly, so this is just a helpful prior!
    # The north arrow has a clean circle (diameter 14..22 pt) crossed by a long straight shaft (140..195 pt).
    # Note: we check closed/near-closed curves in lw=0.48 or 0.24
    cands = []
    for pts in lines_048:
        ln = _poly_length(pts)
        if not (140.0 <= ln <= 200.0) or len(pts) > 4:
            continue
        p0, p1 = pts[0], pts[-1]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.98 * ln:
            continue
        mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
        if mx < 250 or mx > w - 250 or my < 250:
            cands.append((p0, p1, mx, my))
    if not cands:
        return None
    p0, p1, _, _ = cands[0]
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if dy > 0:
        dx, dy = -dx, -dy
    return round(math.degrees(math.atan2(dx, -dy)), 2)


def _split_road_and_shoreline_072(lines_072: list[list[tuple[float, float]]]) -> tuple[list, list, list]:
    """Split lw=0.72 polylines into (roads_long, shoreline_bridged, text_dropped).

    In St. Albans AutoCAD Map 3D PDFs:
      - Road ROW edges are continuous curves/lines (usually len >= 18 pt, smooth)
      - Exploded dash-dot-dot lake/pond shorelines are short dashes (~1..25 pt) with
        2-6 pt gaps between consecutive dashes!
      - Road names / lake names ("CORINNA ROAD", "BIG INDIAN LAKE") are short letter
        strokes floating away from parcel boundaries, often tightly packed with multi-angle
        crossings and NO long continuous chain.
    """
    long_segs = []
    short_segs = []
    for pts in lines_072:
        ln = _poly_length(pts)
        if ln < 0.4:
            continue
        # Exclude tiny 0.4-1.2 pt "dots" in dash-dot-dot pattern? Keep 0.8..18 pt for chaining!
        if ln >= 22.0:
            long_segs.append(pts)
        else:
            short_segs.append(pts)

    # Filter out obvious letter-cluster blobs? Better: build a graph connecting short_seg
    # endpoints within 6.5 pt ONLY when aligned roughly along a curve (not branching 4 ways
    # like 'E','R','A','H'). Even simpler: shoreline dashes are almost always collinear with
    # their neighbors AND either connect to a long_seg endpoint or form a smooth chain >= 6 dashes!
    # Also road-name letters like "CORINNA ROAD" have bbox height ~4-8 pt and sit close together
    # inside a road corridor; let's check using endpoint degree + tangent alignment!
    eps = []  # (x, y, idx, ux, uy)
    seg_len = []
    for i, pts in enumerate(short_segs):
        ln = _poly_length(pts)
        seg_len.append(ln)
        if ln < 1.0:
            continue
        dx0, dy0 = pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]
        l0 = math.hypot(dx0, dy0)
        if l0 > 0.05:
            eps.append((pts[0][0], pts[0][1], i, dx0 / l0, dy0 / l0))
        dx1, dy1 = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        l1 = math.hypot(dx1, dy1)
        if l1 > 0.05:
            eps.append((pts[-1][0], pts[-1][1], i, dx1 / l1, dy1 / l1))

    # Build adjacency between short dashes that are collinear (dot > 0.65) and separated by <= 8.5 pt
    bridges = []
    deg = {}
    if eps:
        pts_geom = [Point(e[0], e[1]) for e in eps]
        tree = STRtree(pts_geom)
        adj: dict[int, set[int]] = {}
        for a, (ax, ay, ai, aux, auy) in enumerate(eps):
            # Keep only the single closest collinear partner ahead of each endpoint (chain!)
            best = None
            best_d = 9.0
            for b in tree.query(Point(ax, ay).buffer(9.0)):
                if b == a:
                    continue
                bx, by, bi, bux, buy = eps[b]
                if bi == ai:
                    continue
                d = math.hypot(bx - ax, by - ay)
                if d < 0.05 or d > best_d:
                    continue
                vx, vy = (bx - ax) / d, (by - ay) / d
                # Allow slight curve along shoreline (cos 45 deg = 0.71)
                if (aux * vx + auy * vy) > 0.70 and (bux * (-vx) + buy * (-vy)) > 0.70:
                    # Wait: letters can't easily pass strict dot>0.70 AND spacing 1.5..8.5 pt
                    if seg_len[ai] >= 2.0 or seg_len[bi] >= 2.0:
                        best_d = d
                        best = b
            if best is not None:
                bi = eps[best][2]
                adj.setdefault(ai, set()).add(bi)
                adj.setdefault(bi, set()).add(ai)
                if best > a:
                    bx, by = eps[best][0], eps[best][1]
                    bridges.append([(ax, ay), (bx, by)])
        # Keep connected components of >= 4 dashes (true shorelines!) OR dashes within 8 pt of a long_seg
        visited = set()
        kept_short_idx = set()
        for start in list(adj.keys()):
            if start in visited:
                continue
            comp = []
            stack = [start]
            visited.add(start)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj.get(u, ()):
                    if v not in visited:
                        visited.add(v)
                        stack.append(v)
            if len(comp) >= 4:
                kept_short_idx.update(comp)
        # Also keep any isolated dash between long_seg endpoints? Skip tiny text!
        shore_segs = [short_segs[i] for i in sorted(kept_short_idx)]
        shore_bridges = []
        for bpts in bridges:
            # Keep bridge only if at least one end is in kept_short_idx? Check fast via endpoint set
            pass
        kept_ep = set()
        for i in kept_short_idx:
            kept_ep.add(short_segs[i][0])
            kept_ep.add(short_segs[i][-1])
        shore_bridges = [bp for bp in bridges if bp[0] in kept_ep and bp[1] in kept_ep]
        dropped_text = [short_segs[i] for i in range(len(short_segs)) if i not in kept_short_idx]
        # Also bridge gaps between shore_segs/shore_bridges and long_segs? Keep shore_segs + bridges separate!
        shoreline = shore_segs + shore_bridges
    else:
        shoreline = []
        dropped_text = short_segs

    # Note: keep long_segs as roads (also includes long continuous river/stream/pond edges)
    return long_segs, shoreline, dropped_text


def _bridge_town_bdy_dashes(bdy_lines: list[list[tuple[float, float]]], max_gap: float = 28.0) -> list[list[tuple[float, float]]]:
    if not bdy_lines:
        return []
    bridged = list(bdy_lines)
    eps = []
    for i, pts in enumerate(bdy_lines):
        if len(pts) < 2:
            continue
        l0 = math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
        if l0 > 0.1:
            eps.append((pts[0][0], pts[0][1], i, (pts[0][0] - pts[1][0]) / l0, (pts[0][1] - pts[1][1]) / l0))
        l1 = math.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
        if l1 > 0.1:
            eps.append((pts[-1][0], pts[-1][1], i, (pts[-1][0] - pts[-2][0]) / l1, (pts[-1][1] - pts[-2][1]) / l1))
    if not eps:
        return bridged
    ep_pts = [Point(e[0], e[1]) for e in eps]
    tree = STRtree(ep_pts)
    used = set()
    for a, (ax, ay, ai, aux, auy) in enumerate(eps):
        if a in used:
            continue
        best, best_d = None, max_gap
        for b in tree.query(Point(ax, ay).buffer(max_gap)):
            if b <= a or b in used:
                continue
            bx, by, bi, bux, buy = eps[b]
            if bi == ai:
                continue
            d = math.hypot(bx - ax, by - ay)
            if d < 0.2 or d > best_d:
                continue
            vx, vy = (bx - ax) / d, (by - ay) / d
            if (aux * vx + auy * vy) > 0.96 and (bux * (-vx) + buy * (-vy)) > 0.96:
                best_d = d
                best = b
        if best is not None:
            used.add(a)
            used.add(best)
            bridged.append([(ax, ay), (eps[best][0], eps[best][1])])
    return bridged


def _extract_dashed_town_bdy(lines_108: list, lines_048: list, w: float, h: float) -> tuple[list, list]:
    """Identify straight long-dash town-boundary segments (mostly in lw=1.08 on border sheets,
    or sometimes lw=0.48 long collinear dashes)."""
    cand_108 = []
    for p in lines_108:
        if _is_outer_frame_line(p, w, h):
            continue
        ln = _poly_length(p)
        if 8.0 <= ln <= 65.0 and len(p) <= 4:
            cand_108.append(p)
    # Require straight collinear chains (>= 3 segments) to reject town-name letters like 'HARTLAND'
    kept = []
    if len(cand_108) >= 3:
        mids = [Point((p[0][0] + p[-1][0]) / 2, (p[0][1] + p[-1][1]) / 2) for p in cand_108]
        dirs = []
        for p in cand_108:
            dx, dy = p[-1][0] - p[0][0], p[-1][1] - p[0][1]
            ln = max(1e-6, math.hypot(dx, dy))
            dirs.append((dx / ln, dy / ln))
        for i, p in enumerate(cand_108):
            ux, uy = dirs[i]
            n_col = 0
            for j, q in enumerate(cand_108):
                if i == j:
                    continue
                if abs(ux * dirs[j][0] + uy * dirs[j][1]) > 0.985:
                    d_perp = abs((mids[j].x - p[0][0]) * (-uy) + (mids[j].y - p[0][1]) * ux)
                    d_along = abs((mids[j].x - mids[i].x) * ux + (mids[j].y - mids[i].y) * uy)
                    if d_perp < 1.2 and d_along < 120.0:
                        n_col += 1
            if n_col >= 1:
                kept.append(p)
    bdy = _bridge_town_bdy_dashes(kept, max_gap=45.0)
    return bdy, [p for p in lines_108 if p not in kept]


def _classify_048(lines_048: list, roads: list, shore: list, town_bdy: list) -> tuple[list, list]:
    """Quick split of lw=0.48 into (boundary_048, label_glyphs_048); polygonize_sheet does final exact glyph isolation."""
    seed = [LineString(p) for p in lines_048 if len(p) >= 2 and (_poly_length(p) >= 20.0 or len(p) >= 14)]
    seed.extend(LineString(p) for p in roads + shore + town_bdy if len(p) >= 2)
    bdy = [p for p in lines_048 if _poly_length(p) >= 20.0 or len(p) >= 14]
    cand = [p for p in lines_048 if not (_poly_length(p) >= 20.0 or len(p) >= 14)]
    if not seed:
        return bdy, cand
    tree = STRtree(seed)
    glyphs = []
    for pts in cand:
        x0, y0, x1, y1 = _poly_bbox(pts)
        max_dim = max(x1 - x0, y1 - y0)
        ln = _poly_length(pts)
        is_closed = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.4 and len(pts) >= 6
        if is_closed and max_dim < 9.0:
            continue
        p0, p1 = Point(pts[0]), Point(pts[-1])
        d0 = min((seed[i].distance(p0) for i in tree.query(p0.buffer(1.0))), default=99.0)
        d1 = min((seed[i].distance(p1) for i in tree.query(p1.buffer(1.0))), default=99.0)
        if (d0 <= 0.75 and d1 <= 0.75) or (ln >= 6.5 and min(d0, d1) <= 0.55):
            if max_dim < 6.5 and not (d0 <= 0.35 and d1 <= 0.35):
                glyphs.append(pts)
            else:
                bdy.append(pts)
        else:
            glyphs.append(pts)
    return bdy, glyphs


def extract_sheet(sheet: str) -> dict:
    meta = C.SHEETS[sheet]
    pdf_path = C.raw_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    rot = pg.rotation_matrix
    w, h = float(pg.rect.width), float(pg.rect.height)
    scale_ft_per_pt = _extract_measure_scale(doc, pg)
    m_per_pt = scale_ft_per_pt * C.M_PER_FT
    panel_clip = meta["panel_clip"]

    lines_by_lw: dict[float, list] = {}
    for dr in pg.get_drawings():
        lw = round(dr.get("width") or 0.0, 2)
        if lw == 0.0:
            continue
        polys = _drawing_to_polylines(dr, rot)
        if polys:
            lines_by_lw.setdefault(lw, []).extend(polys)

    # Bottom footer (title block, legend, scale bar) sits below y=700 on 01..29, below y=682 on 30
    footer_y = 681.88 if panel_clip is not None else 705.0
    ex_boxes = [(0.0, footer_y, w, h)]
    # On albans-22, the legend is in the TOP-RIGHT corner!
    if sheet == "22":
        ex_boxes.append((850.0, 0.0, w, 95.0))
    # On albans-01, there is a stray CAD diagram outside the map at top-left
    if sheet == "01":
        ex_boxes.append((0.0, 0.0, 465.0, 235.0))
    # On albans-14, drop tiny stray box at top-left corner
    if sheet == "14":
        ex_boxes.append((0.0, 0.0, 120.0, 120.0))
    # On albans-01..29, bottom-left "PREPARED BY" + bottom-right "TOWN OF ST. ALBANS"
    if panel_clip is None:
        ex_boxes.append((0.0, 685.0, 240.0, h))
        ex_boxes.append((w - 280.0, 685.0, w, h))

    def _keep(lst):
        out = [p for p in lst if not _in_any_box(p, ex_boxes) and not _is_outer_frame_line(p, w, h)]
        return _filter_panel(out, panel_clip)

    raw_048 = _keep(lines_by_lw.get(0.48, []))
    raw_072 = _keep(lines_by_lw.get(0.72, []))
    raw_096 = _keep(lines_by_lw.get(0.96, []))
    raw_108 = _keep(lines_by_lw.get(1.08, []))
    raw_024 = _keep(lines_by_lw.get(0.24, []))

    # Exception: albans-02 and albans-05 drew road casings at lw=0.96 instead of lw=0.72!
    if sheet in ("02", "05"):
        roads_long_96 = [p for p in raw_096 if _poly_length(p) >= 22.0]
        _, shore_72, txt_72 = _split_road_and_shoreline_072(raw_072)
        roads = roads_long_96
        shoreline = shore_72
        dropped_72_txt = txt_72
    else:
        roads, shoreline, dropped_72_txt = _split_road_and_shoreline_072(raw_072)

    town_bdy, _ = _extract_dashed_town_bdy(raw_108, raw_048, w, h)
    boundary_048, label_glyphs_048 = _classify_048(raw_048, roads, shoreline, town_bdy)
    streams_048 = [p for p in boundary_048 if len(p) >= 18 and _poly_length(p) >= 25.0]
    ang_cw = _detect_north_arrow_angle(raw_024, raw_048, w, h)

    # Panel center for transforms (keep PDF coords in full page frame so panel crops line up!)
    if panel_clip is not None:
        pcx = (panel_clip[0] + panel_clip[1]) / 2.0
        pcy = (panel_clip[2] + panel_clip[3]) / 2.0
    else:
        pcx, pcy = w / 2.0, h / 2.0

    out = {
        "sheet": sheet,
        "pdf": os.path.basename(pdf_path),
        "width_pt": w,
        "height_pt": h,
        "panel_clip": list(panel_clip) if panel_clip else None,
        "center_pt": [pcx, pcy],
        "scale_ft_per_pt": scale_ft_per_pt,
        "m_per_pt": m_per_pt,
        "north_arrow_deg_cw": ang_cw,
        "raw_048": raw_048,
        "boundary_048": boundary_048,
        "label_glyphs_048": label_glyphs_048,
        "streams_048": streams_048,
        "roads": roads,
        "shoreline": shoreline,
        "dropped_72_txt": len(dropped_72_txt),
        "town_bdy": town_bdy,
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

    # Filter out outer neatline frame & footer/title/north arrow margins
    def _in_map(p):
        if _is_outer_frame_line(p, w, h):
            return False
        x0, y0, x1, y1 = _poly_bbox(p)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        return 240.0 <= cx <= 1040.0 and 40.0 <= cy <= 685.0

    # On albansindex.pdf, lw=0.96 holds town boundary + sheet outlines, lw=0.72 holds roads, lw=0.48 holds water/lakes
    town_and_sheets = [p for p in lines_by_lw.get(0.96, []) if _in_map(p) and _poly_length(p) >= 20.0]
    roads = [p for p in lines_by_lw.get(0.72, []) if _in_map(p) and _poly_length(p) >= 15.0]
    water = [p for p in lines_by_lw.get(0.48, []) if _in_map(p) and _poly_length(p) >= 15.0]

    out = {
        "width_pt": w,
        "height_pt": h,
        "scale_ft_per_pt": scale_ft_per_pt,
        "m_per_pt": m_per_pt,
        "town_and_sheets": town_and_sheets,
        "roads": roads,
        "water": water,
    }
    os.makedirs(C.WORK_DIR, exist_ok=True)
    with open(os.path.join(C.WORK_DIR, "index_raw.json"), "w") as f:
        json.dump(out, f)
    doc.close()
    return out


def render_diagnostic(raw: dict, out_png: str):
    from PIL import Image, ImageDraw
    s = 1.5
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
    draw_list(raw.get("shoreline", []), (0, 175, 220), 2)
    draw_list(raw.get("town_bdy", []), (0, 160, 0), 3)
    draw_list(raw.get("town_and_sheets", []), (150, 0, 200), 2)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    im.save(out_png)


def main():
    C.ensure_dirs()
    args = sys.argv[1:]
    sheets = C.ALL_SHEETS if (not args or "--all" in args) else [a.upper() if a.upper().startswith("30") else a.zfill(2) for a in args if not a.startswith("-")]
    if "--index" in args or not args or "--all" in args:
        idx = extract_index()
        render_diagnostic(idx, os.path.join(C.QA_DIR, "inspect", "index_classified.png"))
        print(f"INDEX: scale={idx['scale_ft_per_pt']:.5f} ft/pt bdy_sheets={len(idx['town_and_sheets'])} roads={len(idx['roads'])} water={len(idx['water'])}")
    for s in sheets:
        raw = extract_sheet(s)
        print(
            f"MAP-{s:3s}: scale={raw['scale_ft_per_pt']:.5f}  bdy048={len(raw['boundary_048']):4d}  "
            f"glyphs={len(raw['label_glyphs_048']):4d}  roads={len(raw['roads']):3d}  "
            f"shore={len(raw['shoreline']):3d}  drop72txt={raw['dropped_72_txt']:3d}  "
            f"tbdy={len(raw['town_bdy']):2d}  na={raw['north_arrow_deg_cw']}"
        )
        if s in ("01", "02", "05", "07", "21", "23", "24", "29", "30A", "30B", "30C"):
            render_diagnostic(raw, os.path.join(C.QA_DIR, "inspect", f"MAP-{s}_classified.png"))


if __name__ == "__main__":
    main()
