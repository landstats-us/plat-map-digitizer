"""Extract razor-sharp vector parcel polygons from a Frankfort, ME tax-map PDF.

Features:
  * Transforms all PyMuPDF drawings via page.rotation_matrix (rotation=270 -> visual 2592x1728 pt).
  * Drops outer neatline frame (w >= 4.0 pt), bottom title/legend strip (y > 1555),
    north arrow strokes, and square adjacent-map boxes ([1]..[13]).
  * Iteratively snaps dangling endpoints to the nearest line/segment interior within
    `--snap-tol` pt (default 2.0 pt) — closing CAD undershoots without distorting curves.
  * Drops isolated degree-1 leader arrows & tick segments (both endpoints dangling).
  * Polygonizes the noded planar graph, filters tiny glyph/counter faces and long narrow
    road corridors, and writes:
      - data/frankfort/work/map_XX.raw_polys.json
      - qa/frankfort/map_XX_raw_polys.png
      - data/frankfort/work/map_XX.expected_roll.json (from tax_roll_2026.json)

Usage:
  python3 src/me_frankfort/extract_sheet.py 01 [--snap-tol 2.0] [--min-area 60] [--bridge-gap 0]
  python3 src/me_frankfort/extract_sheet.py --all
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
from collections import Counter
import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, polygonize, nearest_points
from shapely import STRtree, set_precision
import config as C


def _pt_key(pt, nd=2):
    return (round(pt[0], nd), round(pt[1], nd))


def _extract_segments(page: pymupdf.Page):
    rot = page.rotation_matrix
    segs = []
    for d in page.get_drawings():
        if d.get("color") is None:
            continue
        w = round(float(d.get("width") or 0.0), 2)
        if w >= 4.0:
            continue
        dashes = d.get("dashes")
        is_dashed = bool(dashes and dashes != "[] 0")
        d_segs = []
        for it in d.get("items") or []:
            kind = it[0]
            if kind == "l":
                a, b = it[1] * rot, it[2] * rot
                if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                    d_segs.append(((a.x, a.y), (b.x, b.y)))
            elif kind == "c":
                pts = [it[1] * rot, it[2] * rot, it[3] * rot, it[4] * rot]
                prev = (pts[0].x, pts[0].y)
                for k in range(1, 9):
                    t = k / 8.0
                    u = 1.0 - t
                    x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                    y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                    if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                        d_segs.append((prev, (x, y)))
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
                        d_segs.append(((a.x, a.y), (b.x, b.y)))
        if d_segs:
            segs.append((w, d_segs, is_dashed))
    return segs


def _detect_north_arrow(page: pymupdf.Page):
    rot = page.rotation_matrix
    best = None
    for d in page.get_drawings():
        if d.get("color") is None:
            continue
        r = d["rect"] * rot
        # Upper-left or left half (map 13 arrow is lower-left!)
        if r.x1 > 700 or r.y1 > 1200:
            continue
        for it in d.get("items") or []:
            if it[0] == "l":
                a, b = it[1] * rot, it[2] * rot
                ln = math.hypot(b.x - a.x, b.y - a.y)
                if ln > 180 and abs(a.x - b.x) < ln * 0.9:
                    dx, dy = (b.x - a.x, b.y - a.y) if b.y < a.y else (a.x - b.x, a.y - b.y)
                    # Exclude horizontal/diagonal road lines that happen to be long
                    if best is None or ln > best[0]:
                        cw_deg = math.degrees(math.atan2(dx, -dy))
                        best = (ln, cw_deg, ((a.x, a.y), (b.x, b.y)))
    return best


def _extract_adjacent_map_boxes(page: pymupdf.Page):
    rot = page.rotation_matrix
    boxes = []
    for d in page.get_drawings():
        if d.get("color") is None:
            continue
        r = d["rect"] * rot
        w, h = r.width, r.height
        if 18 <= w <= 58 and 18 <= h <= 58 and abs(w - h) <= 15:
            items = d.get("items") or []
            if len(items) == 1 and items[0][0] == "re":
                boxes.append((r.x0, r.y0, r.x1, r.y1))
            elif len(items) == 4 and all(it[0] == "l" for it in items):
                boxes.append((r.x0, r.y0, r.x1, r.y1))
    return boxes


def _segment_in_boxes(p1, p2, boxes, pad=2.0) -> bool:
    for x0, y0, x1, y1 in boxes:
        if (x0 - pad <= p1[0] <= x1 + pad and y0 - pad <= p1[1] <= y1 + pad) and \
           (x0 - pad <= p2[0] <= x1 + pad and y0 - pad <= p2[1] <= y1 + pad):
            return True
    return False


def _node_and_snap(lines: list[LineString], snap_tol: float, bridge_gap: float = 0.0,
                   drop_isolated_len: float = 35.0, max_iters: int = 3) -> list[LineString]:
    """Iteratively snap dangling endpoints to nearest line/segment interior, and
    optionally bridge collinear gaps (for dashed boundaries / ticks)."""
    cur = list(lines)
    for it in range(max_iters):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        # Build endpoint degree map
        deg = Counter()
        for ls in noded:
            c = ls.coords
            deg[_pt_key(c[0])] += 1
            deg[_pt_key(c[-1])] += 1

        tol = bridge_gap if (bridge_gap > snap_tol and it == max_iters - 1) else snap_tol
        if tol <= 0:
            cur = noded
            break
        tree = STRtree(noded)
        # First pass: drop ONLY truly detached tiny leader ticks (both endpoints
        # dangling AND both > 3 pt away from every other segment).
        if it == 0:
            kept_noded = []
            for idx, ls in enumerate(noded):
                k0, k1 = _pt_key(ls.coords[0]), _pt_key(ls.coords[-1])
                if deg[k0] == 1 and deg[k1] == 1 and ls.length < drop_isolated_len:
                    p0, p1 = Point(ls.coords[0]), Point(ls.coords[-1])
                    near0 = any(ci != idx and p0.distance(noded[ci]) <= 3.0 for ci in tree.query(p0.buffer(3.0)))
                    near1 = any(ci != idx and p1.distance(noded[ci]) <= 3.0 for ci in tree.query(p1.buffer(3.0)))
                    if not (near0 or near1):
                        continue
                kept_noded.append(ls)
            if len(kept_noded) != len(noded):
                noded = kept_noded
                deg = Counter()
                for ls in noded:
                    deg[_pt_key(ls.coords[0])] += 1
                    deg[_pt_key(ls.coords[-1])] += 1
                tree = STRtree(noded)

        added = []
        moved = {}
        for idx, ls in enumerate(noded):
            c = list(ls.coords)
            changed = False
            for end_i in (0, -1):
                end_pt = c[end_i]
                if deg[_pt_key(end_pt)] != 1:
                    continue
                p = Point(end_pt)
                cand_idxs = tree.query(p.buffer(tol))
                best_d = tol + 1e-6
                best_target = None
                for ci in cand_idxs:
                    if ci == idx:
                        continue
                    target = noded[ci]
                    d = p.distance(target)
                    if 0.0 < d <= best_d:
                        best_d = d
                        _, q = nearest_points(p, target)
                        best_target = (q.x, q.y)
                if best_target is not None:
                    c[end_i] = best_target
                    changed = True
            if changed:
                moved[idx] = LineString(c)
        if not moved:
            cur = noded
            break
        cur = [moved.get(i, noded[i]) for i in range(len(noded))]
    u = unary_union(cur)
    # Snap tiny floating-point gaps with a 0.05 pt grid before polygonizing
    u = unary_union(set_precision(u, 0.05))
    return [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]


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
    p = os.path.join(C.WORK_DIR, f"map_{sheet}.expected_roll.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)


def extract_sheet(sheet: str, snap_tol: float = 2.0, bridge_gap: float = 0.0,
                  min_area_pt2: float = 60.0, y_max: float = 1555.0):
    C.ensure_dirs()
    pdf = C.pdf_path(sheet)
    doc = pymupdf.open(pdf)
    pg = doc[0]
    pw, ph = pg.rect.width, pg.rect.height
    info = C.SHEETS[sheet]

    segs_raw = _extract_segments(pg)
    north = _detect_north_arrow(pg)
    adj_boxes = _extract_adjacent_map_boxes(pg)

    lines = []
    road_lines = []
    bdy_lines = []
    dashed_lines = []
    for w, d_segs, is_dashed in segs_raw:
        # Exclude north arrow shaft strokes (near detected arrow in upper-left/left)
        if north is not None and len(d_segs) <= 5:
            _, _, (na_a, na_b) = north
            ncx, ncy = (na_a[0] + na_b[0]) / 2, (na_a[1] + na_b[1]) / 2
            mx = sum((a[0] + b[0]) / 2 for a, b in d_segs) / len(d_segs)
            my = sum((a[1] + b[1]) / 2 for a, b in d_segs) / len(d_segs)
            if mx < 700 and math.hypot(mx - ncx, my - ncy) < 140 and w < 2.0:
                continue
        for p1, p2 in d_segs:
            if max(p1[1], p2[1]) > y_max:
                continue
            if _segment_in_boxes(p1, p2, adj_boxes):
                continue
            ls = LineString([p1, p2])
            if is_dashed:
                dashed_lines.append(ls)
            if w >= 2.0:
                bdy_lines.append(ls)
            elif w >= 1.4:
                road_lines.append(ls)
            lines.append(ls)

    noded = _node_and_snap(lines, snap_tol=snap_tol, bridge_gap=bridge_gap)
    faces = list(polygonize(noded))

    kept = []
    dropped_tiny = 0
    dropped_road = 0
    for poly in faces:
        if poly.is_empty or poly.area < min_area_pt2:
            dropped_tiny += 1
            continue
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 4:
            e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            short_s, long_s = min(e1, e2), max(e1, e2)
        else:
            short_s, long_s = 0.0, 0.0
        aspect = long_s / max(0.1, short_s)
        compact = (4 * math.pi * poly.area) / max(0.1, poly.length ** 2)
        max_road_w = 55.0 if info["kind"] == "inset_village" else 14.0
        if short_s < max_road_w and aspect > 5.0 and compact < 0.25:
            dropped_road += 1
            continue
        rp = poly.representative_point()
        kept.append({
            "id": len(kept),
            "rings": [
                [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
            ] + [
                [[round(x, 2), round(y, 2)] for x, y in hole.coords]
                for hole in poly.interiors
            ],
            "pt_area": round(poly.area, 2),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "centroid_pt": [round(poly.centroid.x, 2), round(poly.centroid.y, 2)],
            "short_pt": round(short_s, 2),
            "long_pt": round(long_s, 2),
            "aspect": round(aspect, 2),
            "compact": round(compact, 3),
        })

    # Render annotated overlay PNG at 72 dpi (2592x1728 px) for crisp visual inspection
    pix = pg.get_pixmap(dpi=72)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in kept:
        pts = np.array(p["rings"][0], dtype=np.int32)
        color = (220, 175, 90) if p["id"] % 2 == 0 else (120, 210, 120)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, (180, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.24, img, 0.76, 0)
    for p in kept:
        cx, cy = int(p["rep_pt"][0]), int(p["rep_pt"][1])
        cv2.putText(blended, f"p{p['id']}", (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 220), 1, cv2.LINE_AA)
    qa_path = os.path.join(C.QA_DIR, f"map_{sheet}_raw_polys.png")
    cv2.imwrite(qa_path, blended)

    # Also compute residual dangles count
    deg = Counter()
    for ls in noded:
        deg[_pt_key(ls.coords[0])] += 1
        deg[_pt_key(ls.coords[-1])] += 1
    dangles = sum(1 for k, v in deg.items() if v == 1)

    _dump_expected_roll(sheet)
    out = {
        "sheet": sheet,
        "map_num": info["map_num"],
        "kind": info["kind"],
        "page_size_pt": [pw, ph],
        "north_arrow_cw_deg": round(north[1], 3) if north else None,
        "adj_boxes": adj_boxes,
        "snap_tol": snap_tol,
        "bridge_gap": bridge_gap,
        "counts": {
            "raw_faces": len(faces),
            "kept_polys": len(kept),
            "dropped_tiny": dropped_tiny,
            "dropped_road": dropped_road,
            "dangles": dangles,
            "road_segs": len(road_lines),
            "bdy_segs": len(bdy_lines),
            "dashed_segs": len(dashed_lines),
        },
        "road_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in road_lines],
        "bdy_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in bdy_lines],
        "parcels": kept,
    }
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.raw_polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    exp_cnt = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.expected_roll.json")))["expected_lot_count"]
    print(f"map {sheet}: kept={len(kept):3d} / expected={exp_cnt:3d} (raw={len(faces):3d} drop_tiny={dropped_tiny:2d} drop_road={dropped_road:2d} dangles={dangles:3d}) north_cw={out['north_arrow_cw_deg']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--snap-tol", type=float, default=2.0)
    ap.add_argument("--bridge-gap", type=float, default=0.0)
    ap.add_argument("--min-area", type=float, default=60.0)
    ap.add_argument("--y-max", type=float, default=1555.0)
    args = ap.parse_args()
    targets = C.ALL_SHEETS if args.all else [f"{int(s):02d}" for s in args.sheets]
    for s in targets:
        extract_sheet(s, snap_tol=args.snap_tol, bridge_gap=args.bridge_gap,
                      min_area_pt2=args.min_area, y_max=args.y_max)


if __name__ == "__main__":
    main()
