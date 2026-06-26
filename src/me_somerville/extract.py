"""Stage 1: extract vector parcels from each Somerville Property Map.

Somerville parcels are FACES of a shared-edge boundary line network (not individual
closed strokes). We:
  1. collect the boundary line segments (parcel boundary, ROW, shoreline, town line),
     snap them to a sub-pixel grid to close tiny gaps, and POLYGONIZE -> faces
  2. keep the faces that contain a vector LOT-NUMBER label (Somerville PDFs carry
     extractable text) -> parcels, tagged with that lot id; road/water faces have no
     lot label and are dropped
  3. extract the town line (heaviest line) for georeferencing, and water for context

Title block is on the LEFT; the map face is right of the detected divider.

Outputs: data/work/<sheet>.extract.json (parcels in page points), <sheet>.ocr.json
(lot tokens in page points, for the shared attribute assigner).
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import fitz
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, polygonize
from shapely.strtree import STRtree
import config as C

LOT_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,4}[A-Z]{0,2})?$")


def near(a, b, t=C.COLOR_TOL):
    return a is not None and all(abs(a[i] - b[i]) <= t for i in range(3))


def is_boundary(c):
    return any(near(c, b) for b in C.BOUNDARY_STROKES)


def flatten(d):
    """Path -> list of straight segments [(p0,p1),...] (beziers chorded)."""
    out = []
    for it in d["items"]:
        if it[0] == "l":
            out.append(((it[1].x, it[1].y), (it[2].x, it[2].y)))
        elif it[0] == "c":
            out.append(((it[1].x, it[1].y), (it[4].x, it[4].y)))
        elif it[0] == "re":
            r = it[1]
            out += [((r.x0, r.y0), (r.x1, r.y0)), ((r.x1, r.y0), (r.x1, r.y1)),
                    ((r.x1, r.y1), (r.x0, r.y1)), ((r.x0, r.y1), (r.x0, r.y0))]
    return out


def detect_divider(drawings, W, H):
    """Map face is to the RIGHT of the title-block column. Find the map-face left
    border = a long vertical dark line in the left third."""
    xs = []
    for d in drawings:
        c = d.get("color")
        if c is None or not (near(c, (0, 0, 0), 0.25) or is_boundary(c)):
            continue
        for (x1, y1), (x2, y2) in flatten(d):
            if abs(x1 - x2) < 1.2 and abs(y2 - y1) > 0.5 * H and 0.06 * W < x1 < 0.45 * W:
                xs.append((x1 + x2) / 2)
    return min(xs) if xs else 0.135 * W


def lot_labels(page, x_div):
    pts = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip(); sz = s["size"]
                if C.LOT_FONT_MIN <= sz <= C.LOT_FONT_MAX and LOT_RE.match(t):
                    x, y = s["origin"]
                    if x > x_div:
                        pts.append((Point(x, y - sz * 0.35), t))
    return pts


def extract_sheet(sheet):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    W, H = page.rect.width, page.rect.height
    drawings = page.get_drawings()
    x_div = detect_divider(drawings, W, H)
    ftpt = C.ft_per_pt(sheet)
    min_pt2 = C.MIN_PARCEL_FT2 / (ftpt * ftpt)
    max_pt2 = 0.7 * W * H

    segs = []; town = []; water = []; adj_fills = []
    for d in drawings:
        col = d.get("color"); fill = d.get("fill"); w = d.get("width") or 0
        if col is not None and is_boundary(col):
            for (p0, p1) in flatten(d):
                if max(p0[0], p1[0]) < x_div or p0 == p1:
                    continue
                segs.append(LineString([p0, p1]))
        if col is not None and near(col, C.COL_TOWNLINE) and w > C.TOWNLINE_MIN_WIDTH:
            for (p0, p1) in flatten(d):
                if max(p0[0], p1[0]) >= x_div:
                    town.append([[round(p0[0], 2), round(p0[1], 2)], [round(p1[0], 2), round(p1[1], 2)]])
        # Fill regions (water, wetland, adjacent-map shading) bound the parcels that
        # touch them (e.g. lakefront lots whose lake side is the shoreline, not a
        # parcel stroke). Add their exterior rings as closing edges, and remember
        # water/adjacent regions for context + origin tagging.
        if fill is not None:
            for poly in _fill_polys(d):
                if poly.area <= 100 or max(p[0] for p in poly.exterior.coords) < x_div:
                    continue
                cc = list(poly.exterior.coords)
                for i in range(len(cc) - 1):
                    segs.append(LineString([cc[i], cc[i + 1]]))
                if near(fill, C.COL_ADJACENT_FILL, 0.03):
                    adj_fills.append(poly)
                elif any(near(fill, wf) for wf in C.COL_WATER_FILLS):
                    water.append(poly)

    # polygonize the (gap-snapped) boundary network
    merged = unary_union(segs)
    merged = shapely.set_precision(merged, C.SNAP_GRID_PT)
    merged = unary_union(merged)
    faces = [f for f in polygonize(merged) if min_pt2 < f.area < max_pt2]
    ftree = STRtree(faces) if faces else None
    adj_tree = STRtree(adj_fills) if adj_fills else None

    labels = lot_labels(page, x_div)
    # assign each label to its containing face
    face_lot = {}
    for pt, lid in labels:
        if ftree is None:
            break
        for j in ftree.query(pt):
            j = int(j)
            if faces[j].contains(pt):
                face_lot.setdefault(j, lid)
                break

    parcels = []; tokens = []
    for j, lid in face_lot.items():
        poly = faces[j]
        c = poly.representative_point()
        adjacent = adj_tree is not None and any(adj_fills[int(k)].contains(c) for k in adj_tree.query(c))
        ext = [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
        pid = len(parcels)
        parcels.append({"id": pid, "rings": [ext], "area_pt2": round(poly.area, 1),
                        "origin": "adjacent" if adjacent else "own", "lot_id": lid})

    # lot tokens for the shared attribute assigner (page-point coords)
    for pt, lid in labels:
        tokens.append({"kind": "lot", "val": lid, "x": round(pt.x, 1), "y": round(pt.y, 1)})

    out = {"sheet": sheet, "page_pts": [W, H], "ft_per_pt": ftpt,
           "neatline_pt": [round(x_div, 1), 0.0, round(W, 1), round(H, 1)],
           "n_parcels": len(parcels), "n_own": sum(1 for p in parcels if p["origin"] == "own"),
           "parcels": parcels,
           "water": [[[round(x, 2), round(y, 2)] for x, y in p.exterior.coords] for p in water],
           "townline": town}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json"), "w") as f:
        json.dump(out, f)
    with open(os.path.join(C.WORK_DIR, f"{sheet}.ocr.json"), "w") as f:
        json.dump({"sheet": sheet, "n": len(tokens), "tokens": tokens}, f)
    doc.close()
    return out


def _fill_polys(d):
    """Filled path -> list of polygons (each subpath ring)."""
    polys = []; cur = []
    def flush():
        if len(cur) >= 3:
            try:
                p = Polygon(cur)
                if p.is_valid and p.area > 0:
                    polys.append(p)
            except Exception:
                pass
    for it in d["items"]:
        if it[0] == "l":
            if not cur:
                cur.append((it[1].x, it[1].y))
            cur.append((it[2].x, it[2].y))
        elif it[0] == "c":
            if not cur:
                cur.append((it[1].x, it[1].y))
            cur.append((it[4].x, it[4].y))
        elif it[0] == "re":
            r = it[1]
            polys.append(Polygon([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]))
    flush()
    return polys


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tot = 0
    for s in sheets:
        o = extract_sheet(s)
        tot += o["n_parcels"]
        print(f"{s:7} parcels={o['n_parcels']:4d} townline_segs={len(o['townline']):3d} "
              f"water={len(o['water']):3d} divider={o['neatline_pt'][0]}")
    print(f"TOTAL raw parcels (pre-dedup): {tot}")


if __name__ == "__main__":
    main()
