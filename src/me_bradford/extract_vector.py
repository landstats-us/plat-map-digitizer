"""Stage 2: Extract pure CAD vector parcel polygons + native ArialMT lot labels from Bradford PDFs.

Each sheet (map_01..map_15) is a born-digital Plisga & Day CAD vector PDF:
  * w=2.16 black strokes: parcel boundaries, road ROW lines, dashed streams/R/Ws
  * w=0.72 black strokes: parcel tie-hooks (connecting split lots across roads/streams) & dim ticks
  * w=1.44 gray strokes:  hatched inset-map cutout borders (on maps 4, 5, 10)
  * ArialMT ~14.2 pt:     parcel lot labels (zero OCR needed!)
  * Swiss721BT-BoldOutline: adjacent map numbers (completely ignored)
  * ArialMT ~9.8 pt:      dimension strings (completely ignored)

Outputs per-sheet GeoJSONL in EPSG:4326 to output/bradford/sheets/map_XX.geojsonl
plus per-sheet diagnostic JSON + PNGs in qa/bradford/sheets/.
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter, defaultdict
import numpy as np
import pymupdf
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiLineString, Point, Polygon, MultiPolygon, mapping
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

import config as C
import geo_utils as G
from parse_tax_roll import normalize_map_label, canonical_map_lot

LOT_RE = re.compile(r"^(?:P/O\s+)?(\d+[A-Z]?(?:-\d+[A-Z]?){0,2}(?:\([A-Z]\))?)$", re.I)
EXCLUDE_TEXT_WORDS = {"R/W", "R.O.W.", "ROW", "FEET", "FOOT", "INCH", "MAP", "TAX", "SCALE", "ROAD", "LANE", "DRIVE", "STREET", "STREAM", "BROOK", "CEM", "LOT", "PRIVATE", "TOWN", "NOTE", "LEGEND"}


def _is_map_bbox(x, y, page_rect):
    """Exclude only outer page border and legend sample line."""
    # Outer page border frame (left/right ~105 pt, top ~45 pt, bottom ~1680 pt)
    if x < 130 or x > 2460 or y < 48 or y > 1670:
        return False
    # Legend sample line (Stream / Brook dash-dot near bottom-left-center)
    if 430 <= x <= 760 and 1575 <= y <= 1650:
        return False
    return True


def _extract_lines_and_hooks(pg):
    """Return (parcel_segs, hook_components, hatch_pts, leader_arrows)."""
    parcel_segs = []
    hook_segs = []
    hatch_pts = []
    arrowheads = []  # filled black triangles (centroid, vertices)

    for d in pg.get_drawings():
        c = d.get("color")
        f = d.get("fill")
        w = round(d.get("width") or 0, 2)

        # Filled black 3-segment triangles = leader arrowheads (pointing from outside label into tiny lot)
        if c is None and f is not None and max(f) < 0.15:
            r = d["rect"]
            cx_r, cy_r = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if len(d["items"]) == 3 and 1.0 <= max(r.width, r.height) <= 15.0 and _is_map_bbox(cx_r, cy_r, pg.rect):
                pts = []
                for it in d["items"]:
                    if it[0] == "l":
                        pts.extend([(it[1].x, it[1].y), (it[2].x, it[2].y)])
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    arrowheads.append(((sum(xs) / len(xs), sum(ys) / len(ys)), pts))
            # AcroPlot flattens curved thick (~2.16 pt) road arcs into filled black ribbons (color=None)!
            elif (
                len(d["items"]) >= 4
                and _is_map_bbox(r.x0, r.y0, pg.rect)
                and _is_map_bbox(r.x1, r.y1, pg.rect)
                and max(r.width, r.height) >= 4.0
                and max(r.width, r.height) <= 800.0
                # Exclude thick page border bars, logo blobs, and scalebar blocks (y > 1520, x 1050..1620)
                and not (r.y0 > 1520 and 1050 <= cx_r <= 1650)
                and not (r.x0 < 380 and r.y0 > 1250)
                and not (r.x0 < 320 and r.y0 < 450)
                and not (r.x0 > 2130 and r.y0 > 1270)
            ):
                # Keep only ribbon outlines (thin filled polylines like curved road curbs)
                pts = []
                for it in d["items"]:
                    if it[0] == "l":
                        pts.append((it[1].x, it[1].y))
                if len(pts) >= 4:
                    try:
                        poly = Polygon(pts)
                        if poly.is_valid and poly.area > 1.0 and (poly.area / max(1e-6, poly.length)) <= 1.8:
                            # Add exterior edges of ribbon as line segments
                            for it in d["items"]:
                                if it[0] == "l":
                                    p1, p2 = (it[1].x, it[1].y), (it[2].x, it[2].y)
                                    if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 0.3:
                                        parcel_segs.append((p1, p2))
                    except Exception:
                        pass
            continue

        if c is None:
            continue
        is_black = max(c) < 0.15
        is_gray = 0.4 < c[0] < 0.75 and abs(c[0] - c[1]) < 0.05

        if is_gray and 1.2 <= w <= 1.7:
            for it in d["items"]:
                if it[0] == "l":
                    mx = (it[1].x + it[2].x) / 2
                    my = (it[1].y + it[2].y) / 2
                    if _is_map_bbox(mx, my, pg.rect):
                        hatch_pts.append((mx, my))
            continue

        if not is_black:
            continue

        if 2.0 <= w <= 2.3:
            for it in d["items"]:
                if it[0] == "l":
                    p1, p2 = (it[1].x, it[1].y), (it[2].x, it[2].y)
                    # Skip the curved compass icon inside top-left north arrow (short segments only!)
                    L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    if L < 15.0 and max(p1[0], p2[0]) < 310 and max(p1[1], p2[1]) < 450:
                        continue
                    if not (_is_map_bbox(p1[0], p1[1], pg.rect) and _is_map_bbox(p2[0], p2[1], pg.rect)):
                        continue
                    if L >= 0.3:
                        parcel_segs.append((p1, p2))
                elif it[0] == "qu":
                    q = it[1]
                    pts = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
                    if all(_is_map_bbox(x, y, pg.rect) for x, y in pts):
                        for a, b in zip(pts, pts[1:] + pts[:1]):
                            parcel_segs.append((a, b))
                elif it[0] == "re":
                    r = it[1]
                    pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                    if all(_is_map_bbox(x, y, pg.rect) for x, y in pts):
                        for a, b in zip(pts, pts[1:] + pts[:1]):
                            parcel_segs.append((a, b))
        elif 0.55 <= w <= 0.85:
            # Tie-hooks (little Z arrows) & leader shafts
            for it in d["items"]:
                if it[0] == "l":
                    p1, p2 = (it[1].x, it[1].y), (it[2].x, it[2].y)
                    if _is_map_bbox(p1[0], p1[1], pg.rect) and _is_map_bbox(p2[0], p2[1], pg.rect):
                        L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                        if 0.5 <= L <= 150.0:
                            hook_segs.append((p1, p2))

    # Match leader shafts (single w=0.72 segment touching an arrowhead triangle!)
    leader_arrows = []  # (tail_pt, tip_pt_pushed_slightly_into_lot)
    used_hook = set()
    for ah_ctr, ah_pts in arrowheads:
        best = (999.0, None, None, None)
        for idx, (a, b) in enumerate(hook_segs):
            da = math.hypot(a[0] - ah_ctr[0], a[1] - ah_ctr[1])
            db = math.hypot(b[0] - ah_ctr[0], b[1] - ah_ctr[1])
            dmin = min(da, db)
            if dmin < 6.0 and dmin < best[0]:
                head, tail = (a, b) if da < db else (b, a)
                best = (dmin, idx, tail, head)
        if best[1] is not None:
            idx, tail, head = best[1], best[2], best[3]
            used_hook.add(idx)
            # Store tail, arrowhead center, and unit direction vector so we can ray-walk into tiny lots
            vx, vy = head[0] - tail[0], head[1] - tail[1]
            L = max(1e-6, math.hypot(vx, vy))
            ux, uy = vx / L, vy / L
            # Start at arrowhead center
            leader_arrows.append((tail, ah_ctr, (ux, uy)))

    # Group remaining connected hook_segs into polylines (tie-hooks across streams/roads)
    hook_groups = []
    rem_hooks = [s for i, s in enumerate(hook_segs) if i not in used_hook]
    if rem_hooks:
        lines = [LineString([a, b]) for a, b in rem_hooks]
        merged = unary_union([ls.buffer(0.8) for ls in lines])
        parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        for p in parts:
            b = p.bounds
            span = math.hypot(b[2] - b[0], b[3] - b[1])
            if 10.0 <= span <= 115.0:
                hook_groups.append(p)
    return parcel_segs, hook_groups, hatch_pts, leader_arrows


def _extract_lot_labels(pg, sheet: str):
    """Extract native ArialMT lot labels inside the map area."""
    td = pg.get_text("dict")
    labels = []
    for b in td["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            # Sometimes multi-part spans sit on the same line, inspect each span
            for s in l["spans"]:
                font = s["font"]
                size = s["size"]
                if "ArialMT" not in font or "Bold" in font or "Black" in font:
                    continue
                if not (10.5 <= size <= 16.5):
                    continue
                raw = s["text"].strip()
                if not raw:
                    continue
                x0, y0, x1, y1 = s["bbox"]
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if not _is_map_bbox(cx, cy, pg.rect):
                    continue
                # Exclude legend "Parcel numbers 4" sample digit
                if cx < 700 and cy > 1510:
                    continue
                # Skip legend/note/revision area text
                if any(w in raw.upper() for w in EXCLUDE_TEXT_WORDS):
                    continue
                # Skip pure dimensions ending in apostrophe
                if raw.endswith("'") or raw.endswith('"'):
                    continue
                # Skip 'P/O 2-26' (cross-sheet reference lot label for neighboring map!)
                is_po = raw.upper().startswith("P/O ")
                # Match lot pattern
                m = LOT_RE.fullmatch(raw)
                if not m:
                    # Sometimes span contains two labels or a trailing space/dash
                    toks = raw.split()
                    if len(toks) == 1 and re.fullmatch(r"\d+[A-Z]?(?:-\d+[A-Z]?){0,2}", raw, re.I):
                        pass
                    else:
                        continue
                else:
                    raw_lot = m.group(1).upper()
                    labels.append({
                        "raw": raw,
                        "lot": normalize_map_label(raw_lot),
                        "is_po": is_po,
                        "cx": cx,
                        "cy": cy,
                        "bbox": [x0, y0, x1, y1],
                        "size": round(size, 1),
                    })
    # Also catch split spans like "16" + "-" + "A" if any exist? Check later in QA!
    return labels


def _bridge_collinear_dashes(segs, max_gap=20.0, cos_tol=0.92, perp_tol=2.5):
    """Close dashed roads/RWs (collinear dash-dot CAD lines) without creating cross-road spikes."""
    lines = [LineString([a, b]) for a, b in segs]
    if not lines:
        return lines
    # First snap micro-gaps (<= 1.0 pt) from endpoint to nearest segment
    t = STRtree(lines)
    extra = []
    for i, ls in enumerate(lines):
        for ep in (ls.coords[0], ls.coords[-1]):
            pt = Point(ep)
            best = (1.0001, None)
            for j in t.query(pt.buffer(1.0)):
                j = int(j)
                if j == i:
                    continue
                d = lines[j].distance(pt)
                if 1e-6 < d <= 1.0 and d < best[0]:
                    np_pt = shapely.ops.nearest_points(pt, lines[j])[1]
                    best = (d, (np_pt.x, np_pt.y))
            if best[1] is not None:
                extra.append(LineString([ep, best[1]]))

    # Next find degree-1 endpoints after micro-snap and bridge collinear dash pairs
    noded0 = unary_union(lines + extra)
    sub_lines = list(noded0.geoms) if hasattr(noded0, "geoms") else [noded0]
    deg = defaultdict(int)
    eps = []  # (seg_idx, ep_xy, unit_dir_outward)
    def key(pt): return (round(pt[0], 1), round(pt[1], 1))
    for i, ls in enumerate(sub_lines):
        cs = list(ls.coords)
        if len(cs) < 2:
            continue
        p0, p1 = cs[0], cs[-1]
        deg[key(p0)] += 1
        deg[key(p1)] += 1
        v0 = (p0[0] - cs[1][0], p0[1] - cs[1][1])
        L0 = math.hypot(*v0)
        if L0 > 0.2:
            eps.append((i, p0, (v0[0] / L0, v0[1] / L0)))
        v1 = (p1[0] - cs[-2][0], p1[1] - cs[-2][1])
        L1 = math.hypot(*v1)
        if L1 > 0.2:
            eps.append((i, p1, (v1[0] / L1, v1[1] / L1)))

    d1_eps = [e for e in eps if deg[key(e[1])] == 1]
    if not d1_eps:
        return sub_lines

    pts = [Point(e[1]) for e in d1_eps]
    ep_tree = STRtree(pts)
    bridges = []
    used = set()
    candidates = []
    for i, (si, pi, ui) in enumerate(d1_eps):
        for j in ep_tree.query(pts[i].buffer(max_gap)):
            j = int(j)
            if j <= i:
                continue
            sj, pj, uj = d1_eps[j]
            if si == sj:
                continue
            dx, dy = pj[0] - pi[0], pj[1] - pi[1]
            dist = math.hypot(dx, dy)
            if not (0.2 <= dist <= max_gap):
                continue
            w_dir = (dx / dist, dy / dist)
            # Both endpoints must point roughly toward each other!
            ai = ui[0] * w_dir[0] + ui[1] * w_dir[1]
            aj = -(uj[0] * w_dir[0] + uj[1] * w_dir[1])
            if ai >= cos_tol and aj >= cos_tol:
                candidates.append((dist, i, j, pi, pj))
    candidates.sort(key=lambda x: x[0])
    for dist, i, j, pi, pj in candidates:
        if i in used or j in used:
            continue
        bridges.append(LineString([pi, pj]))
        used.add(i)
        used.add(j)

    return sub_lines + bridges


def _polygonize_sheet(parcel_segs, snap_pt=1.0, bridge_dashes=True):
    """Bridge micro-gaps (<=snap_pt), strictly collinear road/RW dashes, and <=3.5pt remaining dangles."""
    if not parcel_segs:
        return []
    if bridge_dashes:
        all_lines = _bridge_collinear_dashes(parcel_segs, max_gap=32.0, cos_tol=0.94)
        # Re-node and: (a) snap remaining d1 endpoints within 3.5 pt onto nearest line,
        # (b) ray-cast remaining d1 endpoints forward along their tangent up to 14 pt!
        noded0 = unary_union(all_lines)
        sub = list(noded0.geoms) if hasattr(noded0, "geoms") else [noded0]
        deg = defaultdict(int)
        def key(pt): return (round(pt[0], 1), round(pt[1], 1))
        for ls in sub:
            cs = list(ls.coords)
            if len(cs) >= 2:
                deg[key(cs[0])] += 1
                deg[key(cs[-1])] += 1
        t = STRtree(sub)
        extra = []
        for i, ls in enumerate(sub):
            cs = list(ls.coords)
            if len(cs) < 2:
                continue
            for ep, prev in ((cs[0], cs[1]), (cs[-1], cs[-2])):
                if deg[key(ep)] != 1:
                    continue
                pt = Point(ep)
                best = (3.51, None)
                for j in t.query(pt.buffer(3.5)):
                    j = int(j)
                    if j == i:
                        continue
                    d = sub[j].distance(pt)
                    if 1e-6 < d <= 3.5 and d < best[0]:
                        np_pt = shapely.ops.nearest_points(pt, sub[j])[1]
                        best = (d, (np_pt.x, np_pt.y))
                if best[1] is not None:
                    extra.append(LineString([ep, best[1]]))
                    continue
                # Forward tangent ray-cast up to 14 pt (closes road dashes meeting perpendicular cross-lines!)
                vx, vy = ep[0] - prev[0], ep[1] - prev[1]
                Lv = math.hypot(vx, vy)
                if Lv >= 2.0:
                    ux, uy = vx / Lv, vy / Lv
                    ray = LineString([ep, (ep[0] + ux * 14.0, ep[1] + uy * 14.0)])
                    rbest = (14.01, None)
                    for j in t.query(ray):
                        j = int(j)
                        if j == i:
                            continue
                        inter = sub[j].intersection(ray)
                        if inter.is_empty:
                            continue
                        # Find closest hit point > 0.1 pt away
                        if inter.geom_type == "Point":
                            cpts = [inter]
                        elif hasattr(inter, "geoms"):
                            cpts = [g for g in inter.geoms if g.geom_type == "Point"]
                        else:
                            cpts = []
                        for cp in cpts:
                            d = pt.distance(cp)
                            if 0.1 < d <= 14.0 and d < rbest[0]:
                                rbest = (d, (cp.x, cp.y))
                    if rbest[1] is not None:
                        extra.append(LineString([ep, rbest[1]]))
        noded = unary_union(sub + extra)
        polys = list(polygonize(noded))
        out = []
        for p in polys:
            if not p.is_valid:
                p = shapely.make_valid(p)
            if p.area >= 4.0:
                if isinstance(p, Polygon):
                    out.append(p)
                elif hasattr(p, "geoms"):
                    for g in p.geoms:
                        if isinstance(g, Polygon) and g.area >= 4.0:
                            out.append(g)
        return out, noded


def _is_road_strip(poly_utm, ov_road_union_buf):
    """Detect unlabeled road ROW strips (long narrow polygons covered by Overture roads)."""
    if poly_utm.area < 1.0:
        return True
    perim = poly_utm.length
    compact = 4.0 * math.pi * poly_utm.area / max(1e-9, perim * perim)
    if compact < 0.08:
        ov_frac = poly_utm.intersection(ov_road_union_buf).area / poly_utm.area
        if ov_frac > 0.55:
            return True
    return False


def _assign_and_extract_sheet(sheet: str, georef: dict, ov_road_union_buf):
    pdf_path = C.raw_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    aff = georef["sheets"][sheet]["affine"]

    parcel_segs, hook_groups, hatch_pts, leader_arrows = _extract_lines_and_hooks(pg)
    labels = _extract_lot_labels(pg, sheet)
    # Ignore P/O (part-of adjacent sheet) labels when naming lots on this sheet
    active_labels = [lb for lb in labels if not lb["is_po"] and lb["lot"]]
    po_labels = [lb for lb in labels if lb["is_po"]]

    polys_pdf, noded_lines = _polygonize_sheet(parcel_segs, snap_pt=1.0 if C.SHEETS[sheet]["scale_ft_per_in"] == 500 else 1.2)
    tree_pdf = STRtree(polys_pdf)

    # Redirect labels that have a leader arrow pointing into a tiny adjacent lot!
    used_arrows = set()
    redirected = 0
    for lb in active_labels:
        bx0, by0, bx1, by1 = lb["bbox"]
        lbox = shapely.geometry.box(bx0 - 6.0, by0 - 6.0, bx1 + 6.0, by1 + 6.0)
        best = (999.0, None, None, None)
        for ai, (tail, ah_ctr, uvec) in enumerate(leader_arrows):
            if ai in used_arrows:
                continue
            d = lbox.distance(Point(tail))
            if d <= 10.0 and d < best[0]:
                best = (d, ai, ah_ctr, uvec)
        if best[1] is not None:
            _, ai, ah_ctr, (ux, uy) = best
            used_arrows.add(ai)
            # Determine area of polygon containing the label text (tail)
            pt_orig = Point(lb["cx"], lb["cy"])
            orig_hits = [int(k) for k in tree_pdf.query(pt_orig) if polys_pdf[int(k)].contains(pt_orig)]
            orig_area = min((polys_pdf[k].area for k in orig_hits), default=1e9)
            orig_idx = min(orig_hits, key=lambda k: polys_pdf[k].area) if orig_hits else None
            # Ray-walk past ah_ctr to find the FIRST smaller polygon distinct from tail polygon!
            chosen_pt = (ah_ctr[0] + 2.0 * ux, ah_ctr[1] + 2.0 * uy)
            for step in (0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0):
                cand = Point(ah_ctr[0] + step * ux, ah_ctr[1] + step * uy)
                chits = [int(k) for k in tree_pdf.query(cand) if polys_pdf[int(k)].contains(cand)]
                if chits:
                    ci = min(chits, key=lambda k: polys_pdf[k].area)
                    if ci != orig_idx and polys_pdf[ci].area < orig_area * 0.6:
                        chosen_pt = (cand.x, cand.y)
                        break
                    elif step == 0.0:
                        chosen_pt = (cand.x, cand.y)
            lb["orig_cx"], lb["orig_cy"] = lb["cx"], lb["cy"]
            lb["cx"], lb["cy"] = chosen_pt
            lb["via_leader"] = True
            redirected += 1

    # Transform polygons + hooks + hatch points to UTM 19N
    polys_utm = [affine_transform(p, aff) for p in polys_pdf]
    hatch_pts_utm = [affine_transform(Point(x, y), aff) for x, y in hatch_pts]

    # Map each active label to the smallest containing polygon (or nearest within 12 pt)
    poly_labels = defaultdict(list)
    unplaced_labels = []
    for lb in active_labels:
        pt = Point(lb["cx"], lb["cy"])
        cands = tree_pdf.query(pt)
        hits = [int(i) for i in cands if polys_pdf[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda idx: polys_pdf[idx].area)
            poly_labels[best_i].append(lb)
        else:
            d_best = (1e9, None)
            for idx in tree_pdf.query(pt.buffer(12.0)):
                i = int(idx)
                d = polys_pdf[i].distance(pt)
                if d < d_best[0]:
                    d_best = (d, i)
            if d_best[1] is not None and d_best[0] <= 12.0:
                lb["outside_dist_pt"] = round(d_best[0], 1)
                poly_labels[d_best[1]].append(lb)
            else:
                unplaced_labels.append(lb)

    # Multi-radius sealed-hole fallback for road-mouth-open parcels (e.g., M2 25/31, M6 7/8/9, M9 21, M11 11/13)
    recovered_holes = 0
    radii = (6.0, 10.5, 16.5) if C.SHEETS[sheet]["scale_ft_per_in"] == 500 else (8.0, 14.0)
    for buf_r in radii:
        if not unplaced_labels:
            break
        sealed = noded_lines.buffer(buf_r, cap_style=2, join_style=2)
        sealed_parts = list(sealed.geoms) if hasattr(sealed, "geoms") else [sealed]
        holes = []
        for sp in sealed_parts:
            if isinstance(sp, Polygon):
                for ring in sp.interiors:
                    hp = Polygon(ring)
                    if hp.area >= 200.0:
                        holes.append(hp)
        if not holes:
            continue
        claimed_pdf = unary_union(polys_pdf) if polys_pdf else Polygon()
        htree = STRtree(holes)
        hole_to_lbs = defaultdict(list)
        still_unplaced = []
        for lb in unplaced_labels:
            pt = Point(lb["cx"], lb["cy"])
            hh = [int(i) for i in htree.query(pt) if holes[int(i)].contains(pt)]
            if hh:
                best_h = min(hh, key=lambda idx: holes[idx].area)
                hole_to_lbs[best_h].append(lb)
            else:
                still_unplaced.append(lb)
        for hi, lbs_h in hole_to_lbs.items():
            hp_exp = holes[hi].buffer(buf_r, cap_style=2, join_style=2).difference(claimed_pdf)
            pt0 = Point(lbs_h[0]["cx"], lbs_h[0]["cy"])
            parts = list(hp_exp.geoms) if hasattr(hp_exp, "geoms") else [hp_exp]
            parts = [p for p in parts if isinstance(p, Polygon) and p.area >= 50.0]
            hit_parts = [p for p in parts if p.contains(pt0)]
            chosen = hit_parts[0] if hit_parts else (max(parts, key=lambda p: p.area) if parts else None)
            if chosen is not None and chosen.is_valid:
                new_idx = len(polys_pdf)
                polys_pdf.append(chosen)
                polys_utm.append(affine_transform(chosen, aff))
                poly_labels[new_idx] = lbs_h
                claimed_pdf = unary_union([claimed_pdf, chosen])
                recovered_holes += 1
        unplaced_labels = still_unplaced

    # Record UTM coordinates on any still-unplaced labels so clip_merge.py can recover them via town boundary!
    for lb in unplaced_labels:
        pu = affine_transform(Point(lb["cx"], lb["cy"]), aff)
        lb["utm_x"] = round(pu.x, 2)
        lb["utm_y"] = round(pu.y, 2)

    # Identify hatched inset cutout polygons (on maps 4, 5, 10)
    hatch_polys = set()
    if hatch_pts_utm:
        for i, pu in enumerate(polys_utm):
            if i in poly_labels:
                continue
            # Check how many hatch midpoints fall within 15 m of polygon boundary inside
            inner = pu.buffer(10.0)
            n_h = sum(1 for hp in hatch_pts_utm if inner.contains(hp))
            if n_h >= 12 and pu.area > 5000:
                # Only mark as hatch cutout if interior hatch density is near boundary, i.e., ring around empty hole
                hatch_polys.add(i)

    # Remove road strips & inset cutout holes
    keep_idx = []
    dropped_roads = 0
    dropped_hatch = 0
    for i, pu in enumerate(polys_utm):
        if i in hatch_polys:
            dropped_hatch += 1
            continue
        if i not in poly_labels:
            if _is_road_strip(pu, ov_road_union_buf):
                dropped_roads += 1
                continue
            # Also drop pure tiny road triangles / ROW stubs (< 0.05 ac) that overlap Overture road
            if pu.area < 200.0 and pu.intersection(ov_road_union_buf).area / pu.area > 0.4:
                dropped_roads += 1
                continue
            # Check if unlabeled polygon contains mostly hatch points
            if hatch_pts_utm and pu.area > 5000:
                cnt_h = sum(1 for hp in hatch_pts_utm if pu.buffer(1.0).contains(hp))
                if cnt_h >= 8:
                    dropped_hatch += 1
                    continue
        keep_idx.append(i)

    # Use tie-hooks (w=0.72 Z-arrows) to attach unlabeled split halves to their labeled partner!
    keep_set = set(keep_idx)
    hook_links = []
    if hook_groups:
        keep_polys_pdf = [polys_pdf[i] for i in keep_idx]
        idx_map = keep_idx
        t_kp = STRtree(keep_polys_pdf)
        for hg in hook_groups:
            # Find kept polygons touched/intersected by hook (buffered slightly)
            hits = [idx_map[int(j)] for j in t_kp.query(hg.buffer(1.5)) if polys_pdf[idx_map[int(j)]].intersects(hg.buffer(1.5))]
            # Keep unique
            hits = list(dict.fromkeys(hits))
            if len(hits) == 2:
                a, b = hits
                la = poly_labels.get(a, [])
                lb = poly_labels.get(b, [])
                if la and not lb:
                    hook_links.append((b, a))
                elif lb and not la:
                    hook_links.append((a, b))

    # Propagate labels along hook links (iterative in case of chain across stream + road)
    inherited_from = {}
    for _ in range(3):
        changed = False
        for src_unlab, dst_lab in hook_links:
            if src_unlab not in poly_labels and dst_lab in poly_labels:
                poly_labels[src_unlab] = [
                    {**x, "via_hook": True} for x in poly_labels[dst_lab]
                ]
                inherited_from[src_unlab] = dst_lab
                changed = True
        if not changed:
            break

    # Build output features (one per polygon for now; clip_merge will union same-lot multi-parts after clipping!)
    features = []
    multi_label_polys = []
    unlabeled_polys = []
    for i in keep_idx:
        lbs = poly_labels.get(i, [])
        pu = polys_utm[i]
        ac = pu.area / 4046.8564224
        # Filter out road-sized unlabeled polygons < 0.15 ac if they overlap road buffer heavily
        if not lbs and ac < 0.15 and pu.intersection(ov_road_union_buf).area / pu.area > 0.25:
            dropped_roads += 1
            continue
        uniq_lots = list(dict.fromkeys(x["lot"] for x in lbs))
        if len(uniq_lots) > 1:
            multi_label_polys.append({"poly_idx": i, "lots": uniq_lots, "acres": round(ac, 2), "raws": [x["raw"] for x in lbs]})
        if not uniq_lots:
            unlabeled_polys.append({"poly_idx": i, "acres": round(ac, 2), "centroid_utm": [round(pu.centroid.x, 1), round(pu.centroid.y, 1)]})

        lot_s = uniq_lots[0] if len(uniq_lots) == 1 else ("/".join(uniq_lots) if uniq_lots else None)
        raw_s = "; ".join(dict.fromkeys(x["raw"] for x in lbs)) if lbs else None
        pg_geo = G.clean_wgs84(G.to_geo(pu))
        mp = G.to_multipolygon(pg_geo)
        if mp is None:
            continue
        features.append({
            "type": "Feature",
            "properties": {
                "sheet": sheet,
                "map": sheet,
                "lot": lot_s,
                "lots_all": uniq_lots,
                "label_raw": raw_s,
                "via_hook": bool(i in inherited_from),
                "multi_label": len(uniq_lots) > 1,
                "calcacres": round(G.geodesic_area_acres(mp), 3),
                "source_page": 1,
                "source_url": C.SHEETS[sheet]["url"],
            },
            "geometry": mapping(mp),
        })

    out_path = os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{int(sheet):02d}.geojsonl")
    G.write_geojsonl(features, out_path)

    diag = {
        "sheet": sheet,
        "polys_raw": len(polys_pdf),
        "dropped_roads": dropped_roads,
        "dropped_hatch": dropped_hatch,
        "features_out": len(features),
        "labels_active": len(active_labels),
        "labels_po_skipped": len(po_labels),
        "unplaced_labels": unplaced_labels,
        "multi_label_polys": multi_label_polys,
        "unlabeled_polys_gt_02ac": [u for u in unlabeled_polys if u["acres"] >= 0.2],
        "unlabeled_total": len(unlabeled_polys),
        "hook_links_applied": len(inherited_from),
        "sum_acres": round(sum(f["properties"]["calcacres"] for f in features), 1),
    }
    doc.close()
    print(
        f"  map_{int(sheet):02d}: polys={len(polys_pdf):3d} (-rd={dropped_roads:2d}, -ht={dropped_hatch:2d}) -> "
        f"feats={len(features):3d} ({diag['sum_acres']:6.1f} ac) | "
        f"lbls={len(active_labels):3d} unplaced={len(unplaced_labels):2d} "
        f"multi={len(multi_label_polys):2d} unlab(>0.2ac)={len(diag['unlabeled_polys_gt_02ac']):2d} "
        f"hooks={len(inherited_from):2d}"
    )
    return diag


def main():
    C.ensure_dirs()
    georef = json.load(open(C.GEOREF_JSON))
    roads_raw = G.load_roads_utm()
    ov_major = [g for cls, g in roads_raw if cls in ("primary", "secondary", "tertiary", "unclassified", "residential", "service")]
    ov_buf = unary_union([g.buffer(18.0) for g in ov_major])

    diags = {}
    for s in C.ALL_SHEETS:
        diags[s] = _assign_and_extract_sheet(s, georef, ov_buf)

    diag_path = os.path.join(C.WORK_DIR, "extract_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(diags, f, indent=2)
    print(f"Wrote {diag_path}")


if __name__ == "__main__":
    main()
