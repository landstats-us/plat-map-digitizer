"""Stage 1: extract vector geometry from each Pittston tax-map PDF.

Pittston's parcels are real PDF vector paths (each parcel = a tan fill + a dark
boundary stroke), so we read them directly — no raster vectorization needed.

Per parcel sheet we harvest, in PAGE-POINT coords (origin top-left, y down):
  * parcels   - tan-filled polygons (with holes), the authoritative lot geometry
  * townline  - magenta municipal-boundary polylines (the georeferencing control)
  * water     - blue-filled polygons (Kennebec River, ponds) for context/masking
The map-face neatline is detected from the long border lines so the legend's tan
swatch in the title block is excluded.

Output: data/work/<sheet>.extract.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import fitz
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C

EPS = 1.5  # pt: point-coincidence tolerance for subpath continuity / closure


def near(a, b, tol):
    return a is not None and all(abs(a[i] - b[i]) <= tol for i in range(3))


def is_parcel_fill(c): return near(c, C.COL_PARCEL_FILL, C.COLOR_TOL)        # tan = adjacent
def is_parcel_stroke(c): return near(c, C.COL_PARCEL_STROKE, 0.04)          # dark-gray boundary
def is_water_fill(c):  return any(near(c, w, C.COLOR_TOL) for w in C.COL_WATER_FILLS)
def is_road_fill(c):   return near(c, C.COL_ROAD_FILL, C.COLOR_TOL)
def is_townline(c):    return near(c, C.COL_TOWNLINE, 0.10) or near(c, C.COL_TOWNLINE_IDX, 0.12)


def _bez(p1, p2, p3, p4, n=4):
    out = []
    for k in range(1, n + 1):
        t = k / n; mt = 1 - t
        out.append((mt**3*p1.x + 3*mt*mt*t*p2.x + 3*mt*t*t*p3.x + t**3*p4.x,
                    mt**3*p1.y + 3*mt*mt*t*p2.y + 3*mt*t*t*p3.y + t**3*p4.y))
    return out


def subpaths(d):
    """Split a get_drawings path into subpaths (list of point-lists), following
    item connectivity (a gap between an item's start and the running point starts
    a new subpath). Beziers are flattened; rects become their own closed subpath."""
    subs = []; cur = []
    def start(pt):
        nonlocal cur
        if cur: subs.append(cur)
        cur = [(pt.x, pt.y)]
    for it in d["items"]:
        op = it[0]
        if op == "l":
            p1, p2 = it[1], it[2]
            if not cur or abs(cur[-1][0]-p1.x) > EPS or abs(cur[-1][1]-p1.y) > EPS:
                start(p1)
            cur.append((p2.x, p2.y))
        elif op == "c":
            p1, p2, p3, p4 = it[1], it[2], it[3], it[4]
            if not cur or abs(cur[-1][0]-p1.x) > EPS or abs(cur[-1][1]-p1.y) > EPS:
                start(p1)
            cur.extend(_bez(p1, p2, p3, p4))
        elif op == "re":
            r = it[1]
            if cur: subs.append(cur); cur = []
            subs.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
        elif op == "qu":
            q = it[1]
            if cur: subs.append(cur); cur = []
            subs.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
    if cur: subs.append(cur)
    return [s for s in subs if len(s) >= 3]


def _to_polys(geom):
    """Flatten any shapely geometry to a list of (valid, area>0) Polygons."""
    if geom is None or geom.is_empty:
        return []
    t = geom.geom_type
    if t == "Polygon":
        return [geom] if geom.area > 0 else []
    if t in ("MultiPolygon", "GeometryCollection"):
        out = []
        for g in geom.geoms:
            out.extend(_to_polys(g))
        return out
    return []


def fill_to_polygon(d):
    """Turn a filled path into a (possibly holed/multipart) shapely polygon using
    the even-odd rule: XOR (symmetric_difference) of the cleaned subpath polygons
    yields holes for nested rings and unions for disjoint ones."""
    polys = []
    for s in subpaths(d):
        try:
            p = Polygon(s)
            if not p.is_valid:
                p = p.buffer(0)
            polys.extend(_to_polys(p))
        except Exception:
            pass
    if not polys:
        return None
    polys.sort(key=lambda p: -p.area)
    result = polys[0]
    for p in polys[1:]:
        try:
            result = result.symmetric_difference(p)
        except Exception:
            result = unary_union([result, p])
    return result


def polyline_points(d):
    pts = []
    for s in subpaths(d):
        pts.append(s)
    # also handle pure open strokes that subpaths() may have merged
    if not pts:
        for it in d["items"]:
            if it[0] == "l":
                pts.append([(it[1].x, it[1].y), (it[2].x, it[2].y)])
    return pts


def detect_neatline(drawings, W, H):
    """Find the map-face rectangle from long dark border lines. The right border
    is the divider before the title block; everything right of it is collar."""
    vx, hy = [], []
    for d in drawings:
        col = d.get("color")
        if col is None or not (near(col, (0.0, 0.0, 0.0), 0.2) or near(col, C.COL_PARCEL_STROKE, 0.2)):
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            (x1, y1), (x2, y2) = (it[1].x, it[1].y), (it[2].x, it[2].y)
            if abs(x1 - x2) < 1.0 and abs(y2 - y1) > 0.55 * H:
                vx.append((x1 + x2) / 2)
            elif abs(y1 - y2) < 1.0 and abs(x2 - x1) > 0.55 * W:
                hy.append((y1 + y2) / 2)
    def pick(vals, lo, hi, default, want_min):
        cand = [v for v in vals if lo <= v <= hi]
        if not cand:
            return default
        return min(cand) if want_min else max(cand)
    x0 = pick(vx, 0, 0.10 * W, 0.0, True)
    x1 = pick(vx, 0.70 * W, 0.97 * W, 0.835 * W, False)
    y0 = pick(hy, 0, 0.10 * H, 0.0, True)
    y1 = pick(hy, 0.80 * H, 1.0 * H, 0.945 * H, False)
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


def _closed_subpaths(d):
    """Yield closed shapely polygons from a path's subpaths (first≈last point)."""
    for s in subpaths(d):
        if len(s) < 4:
            continue
        if abs(s[0][0] - s[-1][0]) > EPS or abs(s[0][1] - s[-1][1]) > EPS:
            continue
        try:
            p = Polygon(s)
        except Exception:
            continue
        if p.is_valid and p.area > 0:
            yield p


def extract_sheet(sheet):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    W, H = page.rect.width, page.rect.height
    drawings = page.get_drawings()
    neat = detect_neatline(drawings, W, H)
    # Title block is a fixed right-hand column; the full-height divider (neat[2]) is
    # the only reliable separator. Everything right of it (legend, seal, north arrow,
    # scale bar, locator inset + its mini-parcels) is collar.
    x_div = neat[2]
    in_face = lambda c: 2.0 <= c.x <= x_div and 0.004 * H <= c.y <= 0.996 * H
    ftpt = C.ft_per_pt(sheet)
    min_pt2 = C.MIN_PARCEL_FT2 / (ftpt * ftpt)
    max_pt2 = 0.6 * W * H

    # ---- context fills: tan (adjacent parcels), water, roads ----
    tan_polys, water_polys, road_polys = [], [], []
    townline = []
    for d in drawings:
        f = d.get("fill"); s = d.get("color")
        if is_parcel_fill(f):
            g = fill_to_polygon(d)
            for poly in _to_polys(g):
                if poly.area > min_pt2 and in_face(poly.representative_point()):
                    tan_polys.append(poly)
        elif is_water_fill(f):
            g = fill_to_polygon(d)
            for poly in _to_polys(g):
                if poly.area > 30:
                    water_polys.append(poly)
        elif is_road_fill(f):
            g = fill_to_polygon(d)
            for poly in _to_polys(g):
                if poly.area > 30:
                    road_polys.append(poly)
        if is_townline(s):
            for pl in polyline_points(d):
                if len(pl) < 2:
                    continue
                mx = sum(p[0] for p in pl) / len(pl)
                my = sum(p[1] for p in pl) / len(pl)
                if not (2.0 <= mx <= x_div and 0.004 * H <= my <= 0.996 * H):
                    continue  # skip the locator-inset town outline in the title block
                townline.append([[round(x, 2), round(y, 2)] for x, y in pl])

    tan_tree = STRtree(tan_polys) if tan_polys else None
    skip_polys = water_polys + road_polys
    skip_tree = STRtree(skip_polys) if skip_polys else None

    # ---- parcels: every parcel (own=white, adjacent=tan) carries a dark-gray
    #      closed boundary stroke. Collect them, drop road/water faces, dedup. ----
    cands = []
    for d in drawings:
        if not is_parcel_stroke(d.get("color")):
            continue
        for poly in _closed_subpaths(d):
            if not (min_pt2 < poly.area < max_pt2):
                continue
            c = poly.representative_point()
            if not in_face(c):
                continue
            cands.append((poly, c))

    polys = []; cents = []
    for poly, c in sorted(cands, key=lambda pc: -pc[0].area):
        # drop road / water faces
        if skip_tree is not None and any(skip_polys[int(j)].contains(c) for j in skip_tree.query(c)):
            continue
        # dedup near-identical boundaries already kept (larger first)
        if any(abs(kp.area - poly.area) < 0.02 * poly.area and kp.centroid.distance(poly.centroid) < 3
               for kp in polys):
            continue
        polys.append(poly); cents.append(c)

    # ---- leaf filter: a real parcel is atomic. A dark closed stroke that traces a
    #      whole tax block / feature outline ENCLOSES many smaller parcels; drop it
    #      if smaller candidates inside it cover the majority of its area. ----
    ptree = STRtree(polys) if polys else None
    keep = [True] * len(polys)
    for i, P in enumerate(polys):
        inside = 0.0
        for j in ptree.query(P):
            j = int(j)
            if j == i or polys[j].area >= 0.85 * P.area:
                continue
            if P.contains(cents[j]):
                inside += polys[j].area
                if inside > 0.55 * P.area:
                    keep[i] = False; break

    parcels = []
    for i, poly in enumerate(polys):
        if not keep[i]:
            continue
        adjacent = (tan_tree is not None and
                    any(tan_polys[int(j)].contains(cents[i]) for j in tan_tree.query(cents[i])))
        ext = [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
        parcels.append({"id": len(parcels), "rings": [ext], "area_pt2": round(poly.area, 1),
                        "origin": "adjacent" if adjacent else "own"})
    n_own = sum(1 for p in parcels if p["origin"] == "own")
    out = {"sheet": sheet, "page_pts": [W, H], "ft_per_pt": ftpt,
           "neatline_pt": neat, "n_parcels": len(parcels), "n_own": n_own,
           "parcels": parcels,
           "water": [[[round(x, 2), round(y, 2)] for x, y in p.exterior.coords] for p in water_polys],
           "townline": townline}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json"), "w") as fp:
        json.dump(out, fp)
    doc.close()
    return out


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tot = 0
    for s in sheets:
        o = extract_sheet(s)
        tot += o["n_parcels"]
        print(f"{s:6} parcels={o['n_parcels']:4d} townline_segs={len(o['townline']):3d} "
              f"water={len(o['water']):3d} neatline={o['neatline_pt']}")
    print(f"TOTAL raw parcel polygons (pre-dedup): {tot}")


if __name__ == "__main__":
    main()
