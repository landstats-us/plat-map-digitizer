"""Stage 1: extract vector parcels from each Farmingdale Property Map.

Farmingdale parcels are FACES of a shared-edge BLACK line network (width ~0.72 pt),
not closed fill polygons. The dense black 0.36-pt strokes are label-glyph outlines
(lot numbers) and are excluded. We:

  1. pull every BLACK (and TEAL) wall segment in the map face into a planar network,
     snap it to a sub-point grid to close hairline gaps, and POLYGONIZE -> faces
  2. keep faces in a plausible parcel area band that aren't road/ROW corridors
     (elongation filter) or water, and aren't the giant "container" outer face
  3. OCR the lot numbers and tag each face with the lot id whose label it contains

Page geometry note: the PDFs are /Rotate=90 (drawings come back in unrotated portrait
space). Every point is mapped through page.rotation_matrix into DISPLAY space (matches
get_pixmap, north-up) before anything else, so ground feet = display_pt * ft_per_pt.

Outputs: data/work/<sheet>.extract.json (parcels + walls in display points),
<sheet>.ocr.json (lot tokens in display points).
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import fitz
import shapely
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union, polygonize
from shapely.strtree import STRtree
import config as C

LOT_RE = re.compile(r"^\d{1,4}[A-Z]?(?:-\d{1,4}[A-Z]?)?$")
# scale-bar numbers, the plot year, and round distances dominate the OCR noise; a lot
# id is rarely one of these, so drop them from the lot-token set (capture-metric denom).
NOISE_TOKENS = {"100", "200", "300", "400", "500", "600", "800", "1000", "2000",
                "3000", "2024", "2023", "2025"}


def near(c, ref, tol=C.COLOR_TOL):
    return c is not None and all(abs(c[i] - ref[i]) <= tol for i in range(3))


def _obb_dims(poly):
    """Minimum-rotated-rectangle (short, long) side lengths in the polygon's own units —
    a rotation-invariant width & length used to spot thin road/ROW corridors."""
    r = poly.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return 0.0, 0.0
    xs, ys = r.exterior.coords.xy
    pts = list(zip(xs, ys))[:4]
    e = [((pts[i][0] - pts[(i + 1) % 4][0]) ** 2 +
          (pts[i][1] - pts[(i + 1) % 4][1]) ** 2) ** 0.5 for i in range(4)]
    return min(e[0], e[1]), max(e[0], e[1])


def _seg_items(d):
    """Path -> list of (Point,Point) straight segments (beziers chorded, rects/quads
    expanded to 4 edges)."""
    out = []
    for it in d["items"]:
        if it[0] == "l":
            out.append((it[1], it[2]))
        elif it[0] == "c":
            out.append((it[1], it[4]))
        elif it[0] == "re":
            r = it[1]
            c = [fitz.Point(r.x0, r.y0), fitz.Point(r.x1, r.y0),
                 fitz.Point(r.x1, r.y1), fitz.Point(r.x0, r.y1)]
            out += [(c[i], c[(i + 1) % 4]) for i in range(4)]
        elif it[0] == "qu":
            q = it[1]
            c = [q.ul, q.ur, q.lr, q.ll]
            out += [(c[i], c[(i + 1) % 4]) for i in range(4)]
    return out


def collect(page):
    """Return display-space segment lists by role: walls (parcel boundaries), water,
    road, town (the brown municipal boundary line). DISPLAY space = north-up."""
    m = page.rotation_matrix
    walls, water, road, town = [], [], [], []
    for d in page.get_drawings():
        col = d.get("color"); w = d.get("width") or 0
        is_town = near(col, C.COL_TOWNLINE)
        is_wall = (near(col, C.COL_BLACK) and abs(w - C.PARCEL_WIDTH) <= C.WIDTH_TOL) \
            or near(col, C.COL_TEAL)
        is_water = near(col, C.COL_WATER)
        # gray = road right-of-way edges; green (0,1,0) on the detail sheets is sparse
        # centreline/driveway marks, NOT a road ROW, so it is NOT collected.
        is_road = near(col, C.COL_ROAD)
        if not (is_town or is_wall or is_water or is_road):
            continue
        for p0, p1 in _seg_items(d):
            a = p0 * m; b = p1 * m
            seg = ((a.x, a.y), (b.x, b.y))
            if a == b:
                continue
            if is_town:
                town.append(seg)
            elif is_wall:
                walls.append(seg)
            elif is_water:
                water.append(seg)
            else:
                road.append(seg)
    return walls, water, road, town


# The neatline is a fixed GIS template, identical on every sheet (display space,
# /Rotate=90 already applied): map face x in [236,1185], y in [19,772]. A few sheets
# draw a broken left border, so per-sheet bbox detection is unreliable -> hardcode it.
NEATLINE = (236.0, 19.0, 1185.0, 772.0)
# The legend / title-block / NOTE furniture occupies the bottom band; faces whose
# centroid sits below this display-y are dropped (parcels along the bottom edge also
# appear on the neighbouring sheet, so net coverage loss is ~nil).
BAND_CUT_Y = 718.0


def face_box():
    x0, y0, x1, y1 = NEATLINE
    return (x0 + 2, y0 + 2, x1 - 2, y1 - 2)


def _bridge_endpoints(segs, tol):
    """Return short bridge LineStrings that close hairline boundary gaps. Each segment
    endpoint is bridged to its SINGLE nearest endpoint on a DIFFERENT segment within
    `tol` pts (mutual-nearest, deduped). Connecting only the nearest neighbour — rather
    than every pair within tol — closes corner/T-junction gaps without exploding into a
    hairball (and without merging parallel walls, which have no dangling gap)."""
    from scipy.spatial import cKDTree
    if not segs:
        return []
    ep = []
    for i, s in enumerate(segs):
        ep.append((s[0][0], s[0][1], i)); ep.append((s[1][0], s[1][1], i))
    pts = np.array([(e[0], e[1]) for e in ep])
    owner = np.array([e[2] for e in ep])
    tree = cKDTree(pts)
    bridges = []; seen = set()
    # query up to a few neighbours; take the nearest one with a different owner
    k = min(6, len(pts))
    dist, idx = tree.query(pts, k=k)
    for a in range(len(pts)):
        for d, b in zip(np.atleast_1d(dist[a]), np.atleast_1d(idx[a])):
            if b == a or d <= 0 or d > tol or owner[b] == owner[a]:
                continue
            key = (min(a, b), max(a, b))
            if key in seen:
                break
            seen.add(key)
            bridges.append(LineString([tuple(pts[a]), tuple(pts[b])]))
            break
    return bridges


def lot_tokens(page, face):
    """OCR lot-number labels in the map face -> [(Point(display), lotid)]."""
    import pytesseract
    from PIL import Image
    import io
    x0, y0, x1, y1 = face
    clip = fitz.Rect(x0, y0, x1, y1)  # display-space rect; get_pixmap honours rotation
    pix = page.get_pixmap(dpi=C.RENDER_DPI, clip=clip)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    sx = (x1 - x0) / pix.width; sy = (y1 - y0) / pix.height
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT,
                                     config="--psm 11")
    # adjacent-MAP references ("M14", "M27", ...) are printed at the four sheet edges
    # pointing to neighbouring sheets; OCR drops the "M" and they masquerade as lot ids.
    # Drop tokens hugging the face edge so they don't pollute the capture denominator.
    EDGE = 26.0
    toks = []
    for i, t in enumerate(data["text"]):
        t = t.strip()
        if not t or not LOT_RE.match(t) or t in NOISE_TOKENS or int(data["conf"][i]) < 30:
            continue
        cx = x0 + (data["left"][i] + data["width"][i] / 2) * sx
        cy = y0 + (data["top"][i] + data["height"][i] / 2) * sy
        if cy > BAND_CUT_Y:                  # legend / title-block band, not a lot
            continue
        if cx < x0 + EDGE or cx > x1 - EDGE or cy < y0 + EDGE:   # edge map-references
            continue
        toks.append((Point(cx, cy), t))
    return toks


def extract_sheet(sheet, do_ocr=True):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    ftpt = C.ft_per_pt(sheet)
    walls, water, road, town = collect(page)
    fx0, fy0, fx1, fy1 = face_box()

    def in_face(seg):
        return all(fx0 <= x <= fx1 and fy0 <= y <= fy1 for x, y in seg)

    wall_in = [s for s in walls if in_face(s)]
    road_in = [s for s in road if in_face(s)]
    water_in = [s for s in water if in_face(s)]
    town_in = [s for s in town if in_face(s)]
    min_pt2 = C.MIN_PARCEL_FT2 / (ftpt * ftpt)
    max_pt2 = C.MAX_PARCEL_FT2 / (ftpt * ftpt)

    # Bridge dangling endpoints: parcel boundaries (esp. large rural lots and dashed
    # lines) often leave hairline gaps at corners/T-junctions that stop a face from
    # closing. We connect each near pair of segment endpoints within BRIDGE_PT, which
    # shuts those gaps WITHOUT the wholesale merging that a large snap grid causes.
    # Road ROW, water and the brown town boundary are added as CLOSING edges so the
    # large perimeter / road-fronting / shore parcels close into faces.
    segs = wall_in + road_in + water_in + town_in
    bridges = _bridge_endpoints(segs, C.BRIDGE_PT)
    net = unary_union([LineString(s) for s in segs] + bridges)
    net = shapely.set_precision(net, C.SNAP_GRID_PT)
    net = unary_union(net)
    faces = list(polygonize(net))

    # water region (for dropping pond faces) from the blue network
    water_geom = None
    if water_in:
        wpolys = [f for f in polygonize(shapely.set_precision(
            unary_union([LineString(s) for s in water_in]), C.SNAP_GRID_PT))]
        if wpolys:
            water_geom = unary_union(wpolys)

    # buffered road right-of-way (gray) — used to reject ROAD faces: a polygonized face
    # whose boundary lies mostly on the road ROW is a road corridor / median / fork, not
    # a parcel. A real road-fronting lot has only ONE side on the road, so it survives.
    road_buf = (unary_union([LineString(s) for s in road_in]).buffer(C.ROAD_FRAC_EPS)
                if road_in else None)

    # Lot tokens are needed up-front so the road-corridor filter can spare a thin face that
    # actually carries a lot label. OCR now when asked; otherwise load the cached ocr.json so
    # the geometry can be re-tuned (NO_OCR=1) without losing labels.
    ocr_path = os.path.join(C.WORK_DIR, f"{sheet}.ocr.json")
    tokens = None
    if do_ocr:
        tokens = [{"val": lid, "x": round(pt.x, 1), "y": round(pt.y, 1)}
                  for pt, lid in lot_tokens(page, (fx0, fy0, fx1, fy1))]
    cached = tokens
    if cached is None and os.path.exists(ocr_path):
        cached = json.load(open(ocr_path)).get("tokens", [])
    tok_pts = [(t["x"], t["y"]) for t in (cached or [])]

    med_edge_min_pt = C.MIN_MEDIAN_EDGE_FT / ftpt
    parcels = []
    for f in faces:
        if not (min_pt2 < f.area < max_pt2):
            continue
        elong = (f.length ** 2) / f.area if f.area > 0 else 1e9
        if elong > C.MAX_ELONGATION:        # very thin road / ROW corridor
            continue
        # text-label rejection: letter-counter faces (from the big MANCHESTER / WEST
        # GARDINER / HALLOWELL labels) are bounded by short letter strokes -> tiny median
        # edge; real lots have long edges. Rotation-invariant, so it catches angled labels.
        cc = list(f.exterior.coords)
        edges = [((cc[i][0] - cc[i + 1][0]) ** 2 + (cc[i][1] - cc[i + 1][1]) ** 2) ** 0.5
                 for i in range(len(cc) - 1)]
        if edges and float(np.median(edges)) < med_edge_min_pt:
            continue
        c = f.centroid
        if c.y > BAND_CUT_Y:                 # legend / title-block furniture band
            continue
        if road_buf is not None:             # mostly road-ROW-bounded -> road face, drop
            ext = f.exterior
            road_len = ext.intersection(road_buf).length
            if road_len > C.MAX_ROAD_FRAC * ext.length:
                continue
        if water_geom is not None:           # mostly-water face (pond) -> drop
            try:
                if water_geom.intersection(f).area > 0.8 * f.area:
                    continue
            except Exception:
                pass
        # road / right-of-way corridor: thin face between two road edge-lines (the local
        # roads + railroad ROW are black-stroked like parcels, so road_buf can't catch them).
        # Drop if very elongated AND narrow, UNLESS a lot label sits squarely on the face.
        short, long = _obb_dims(f)
        if long >= C.ROAD_AR * short and short * ftpt < C.ROAD_MAX_W_FT:
            x0, y0, x1, y1 = f.bounds
            on_face = any(x0 <= tx <= x1 and y0 <= ty <= y1
                          and f.distance(Point(tx, ty)) < C.ROAD_LABEL_SPARE_PT
                          for tx, ty in tok_pts)
            if not on_face:
                continue
        ext = [[round(x, 2), round(y, 2)] for x, y in f.exterior.coords]
        parcels.append({"id": len(parcels), "rings": [ext],
                        "area_pt2": round(f.area, 1), "origin": "own", "lot_id": None})

    town_in = [s for s in town if in_face(s)]
    out = {"sheet": sheet, "page_pts": [page.rect.width, page.rect.height],
           "ft_per_pt": ftpt, "face_pt": [round(v, 1) for v in (fx0, fy0, fx1, fy1)],
           "n_parcels": len(parcels), "parcels": parcels,
           "townline": [[[round(a, 1), round(b, 1)] for a, b in s] for s in town_in],
           "walls": [[[round(a, 1), round(b, 1)] for a, b in s] for s in walls if in_face(s)]}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json"), "w") as f:
        json.dump(out, f)
    # only (re)write OCR tokens when we actually OCR'd; preserve them otherwise so the
    # extraction geometry can be re-tuned quickly (NO_OCR=1) without losing lot labels.
    if tokens is not None:
        with open(ocr_path, "w") as f:
            json.dump({"sheet": sheet, "n": len(tokens), "tokens": tokens}, f)
    doc.close()
    return out


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    do_ocr = os.environ.get("NO_OCR") != "1"
    tot = 0
    for s in sheets:
        o = extract_sheet(s, do_ocr=do_ocr)
        tot += o["n_parcels"]
        print(f"{s:7} parcels={o['n_parcels']:4d}  face={o['face_pt']}")
    print(f"TOTAL raw parcels (pre-assembly): {tot}")


if __name__ == "__main__":
    main()
