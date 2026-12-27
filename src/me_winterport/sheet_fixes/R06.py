"""Sheet-specific extractor and verifier for Winterport, ME sheet R06 (Wint-06.pdf).

Fixes vs generic extract_sheet.py:
  1. Union-Find centroid endpoint snapping + explicit T-junction vertex insertion
     (eliminates endpoint ping-pong and floating-point T-junction misses).
  2. Retains curved w=0.72 road corners and w=0.48 parcel arcs subdivided into <=10 segments.
  3. Bridges exploded dashed lines across gaps up to 9.5 pt.
  4. Adds verified w=0.24 dashed match lines (R-5 above lots 126.1/128, R-1 west of lot 118),
     Pine View Lane w=0.24 dashed double-line edges, and exact right-angle dashed corners
     on lots 159/160.
  5. Drops roads, ROW strips, marsh/stream blobs, and unlabeled tiny slivers.
  6. Runs local glm-ocr on crisp pure-red crops + visually verified overrides by point-in-polygon.

Run from src/me_winterport:
  python3 sheet_fixes/R06.py
"""
from __future__ import annotations
import base64
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize, unary_union

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R06"
OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OCR_PROMPT = "Text Recognition:\nPreserve spaces and line breaks."

EXTRA_LINES = [
    # R-5 dashed match line (w=0.24) along north side of lots 126.1 and 128
    LineString([(213.8, 201.6), (353.6, 150.8)]),
    # R-1 dashed match line (w=0.24) along west side of lot 118 down to Marsh Stream
    LineString([(96.2, 550.6), (96.2, 656.5)]),
    # Exact dashed lines bounding lot 159 (separates 158 / 159 / 160 cleanly)
    LineString([(828.1, 170.8), (854.0, 180.9)]),
    LineString([(854.0, 180.9), (857.7, 210.6)]),
    LineString([(829.0, 171.8), (847.2, 216.1)]),
    LineString([(884.4, 177.4), (886.9, 172.4)]),
    LineString([(896.0, 183.9), (899.2, 192.7)]),
    LineString([(896.7, 187.9), (899.2, 192.7)]),
    # Lot 188 east side (Boston Rd / blue stream junction) & north closure
    LineString([(996.9, 170.6), (996.9, 173.6)]),
    LineString([(991.4, 152.5), (991.7, 171.9)]),
    LineString([(907.4, 60.8), (959.2, 82.4)]),
    LineString([(959.2, 82.4), (1031.1, 88.9)]),
    # Pine View Lane east/west curb connections at lot 48/52/6/8/10/14/34/36/38/40
    LineString([(1105.4, 252.1), (1107.2, 253.4)]),
    LineString([(1104.9, 254.7), (1104.1, 258.8)]),
    LineString([(1085.0, 252.6), (1086.3, 251.1)]),
    # Lot 8 (2.2 ac) west edge along Pine View Lane dashed w=0.24
    LineString([(1106.7, 255.6), (1102.4, 276.7)]),
    LineString([(1106.7, 255.6), (1113.7, 256.8)]),
    # Lot 10 (2.16 ac) west edge along Pine View Lane (bounds [1102.4..1139.8, 276.4..302.0])
    LineString([(1102.4, 276.4), (1105.9, 302.0)]),
    # Lot 36 (0.58-0.89 ac) east edge along Pine View Lane & 34/36 divider
    LineString([(1087.3, 294.1), (1090.3, 310.5)]),
    LineString([(1090.3, 310.5), (1078.5, 324.3)]),
]

DROP_POINTS = [
    (1066.1, 372.3),  # Pine View Lane road corridor sliver
    (1046.5, 363.2),  # Pine View Lane road corridor sliver
    (778.4, 425.6),   # Tiny stream-side sliver of lot 98 (main 98 lot already extracted)
    (1108.5, 339.4),  # Tiny Pine View Lane ROW sliver
    (1141.3, 309.3),  # R-7 margin sliver east of Court Established Line
    (993.6, 100.8),   # Empty R-5/R-8 margin triangle north of lot 190
    (941.4, 91.9),    # Empty R-5 margin triangle north of lot 188/Clark Rd
]

MANUAL_LOT_BY_POINT = [
    {"pt": (771.8, 222.2), "lot_canon": "156-1", "lot_raw": "156.1", "note": "OCR dropped trailing 1; visually verified 156.1"},
    {"pt": (792.5, 310.6), "lot_canon": "82", "lot_raw": "82", "note": "visually verified 82"},
    {"pt": (799.9, 304.9), "lot_canon": "80", "lot_raw": "80", "note": "visually verified 80"},
    {"pt": (811.5, 300.0), "lot_canon": "78-1", "lot_raw": "78.1", "note": "visually verified 78.1 (5.9 AC)"},
    {"pt": (850.6, 326.6), "lot_canon": "78", "lot_raw": "78", "note": "visually verified 78 (TG)"},
    {"pt": (281.6, 266.1), "lot_canon": "126-1", "lot_raw": "126.1", "is_partial": True, "note": "printed 126.1; roll combines with 126 (109.5 ac)"},
    {"pt": (703.9, 303.3), "lot_canon": "92", "lot_raw": "92", "note": "printed 92; not in 2023 roll"},
    {"pt": (1119.0, 270.8), "lot_canon": "8", "lot_raw": "8", "note": "visually verified lot 8 (2.15 ac vs 2.20 roll) on Pine View Ln"},
    {"pt": (1120.0, 292.0), "lot_canon": "10", "lot_raw": "10", "note": "visually verified lot 10 (2.16 ac) on Pine View Ln"},
    {"pt": (1096.6, 303.0), "lot_canon": "36", "lot_raw": "36", "note": "visually verified lot 36 (0.58-0.89 ac) on Pine View Ln"},
    {"pt": (749.5, 382.3), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 94 north of Marsh Stream (hook arrow)"},
    {"pt": (805.8, 389.8), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 96/78 across stream (hook arrow)"},
    {"pt": (855.1, 378.0), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 78 across stream (hook arrow)"},
    {"pt": (561.7, 247.0), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 135 across brook (hook arrow)"},
    {"pt": (581.6, 246.8), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 146 across brook (hook arrow)"},
    {"pt": (335.5, 246.9), "lot_canon": None, "lot_raw": None, "is_partial": True, "note": "sub-part of lot 126.1 east of Clements Brook (hook arrow)"},
    {"pt": (553.0, 142.3), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 168 across brook (hook arrow)"},
    {"pt": (593.1, 243.4), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 146 across brook (hook arrow)"},
    {"pt": (544.0, 151.4), "lot_canon": None, "lot_raw": None, "note": "sub-part of lot 168 across brook (hook arrow)"},
]

PARTIAL_LOTS = {"118", "118-1", "116", "124", "126-1", "128", "135", "168", "170", "166", "180", "185", "190"}


def _pt_key(pt, nd: int = 3):
    return (round(pt[0], nd), round(pt[1], nd))


def _insert_pt_into_ls(ls: LineString, q: tuple[float, float], tol: float = 0.05) -> LineString:
    c = list(ls.coords)
    for k in range(len(c) - 1):
        a, b = c[k], c[k + 1]
        if math.hypot(q[0] - a[0], q[1] - a[1]) <= tol:
            c[k] = q
            return LineString(c)
        if math.hypot(q[0] - b[0], q[1] - b[1]) <= tol:
            c[k + 1] = q
            return LineString(c)
        if LineString([a, b]).distance(Point(q)) <= tol:
            return LineString(c[:k + 1] + [q] + c[k + 1:])
    return ls


def _snap_endpoints_uf(cur: list[LineString], tol: float) -> list[LineString]:
    if not cur or tol <= 0:
        return cur
    u = unary_union(cur)
    noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
             if isinstance(g, LineString) and g.length > 0.05]
    deg = Counter()
    for ls in noded:
        deg[_pt_key(ls.coords[0])] += 1
        deg[_pt_key(ls.coords[-1])] += 1
    dangs = [(idx, ei, ls.coords[ei])
             for idx, ls in enumerate(noded)
             for ei in (0, -1)
             if deg[_pt_key(ls.coords[ei])] == 1]
    n = len(dangs)
    if n == 0:
        return noded

    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    pts = [Point(d[2]) for d in dangs]
    tree = STRtree(pts)
    for i in range(n):
        for j in tree.query(pts[i].buffer(tol)):
            j = int(j)
            if j > i and pts[i].distance(pts[j]) <= tol:
                ra, rb = find(i), find(j)
                if ra != rb:
                    par[ra] = rb

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    moved = {}
    snapped = set()
    for idxs in clusters.values():
        if len(idxs) >= 2:
            cx = round(sum(dangs[i][2][0] for i in idxs) / len(idxs), 3)
            cy = round(sum(dangs[i][2][1] for i in idxs) / len(idxs), 3)
            for i in idxs:
                li, ei, _ = dangs[i]
                c = moved.get(li, list(noded[li].coords))
                c[ei] = (cx, cy)
                moved[li] = c
                snapped.add(i)

    seg_tree = STRtree(noded)
    for i, (li, ei, p) in enumerate(dangs):
        if i in snapped:
            continue
        pt = Point(p)
        bd = tol + 1e-6
        bq = None
        bci = None
        for ci in seg_tree.query(pt.buffer(tol)):
            ci = int(ci)
            if ci == li:
                continue
            d = pt.distance(noded[ci])
            if d <= bd:
                bd = d
                _, q = nearest_points(pt, noded[ci])
                bq = (round(q.x, 3), round(q.y, 3))
                bci = ci
        if bq is not None:
            c = moved.get(li, list(noded[li].coords))
            c[ei] = bq
            moved[li] = c
            target_ls = LineString(moved[bci]) if bci in moved else noded[bci]
            moved[bci] = list(_insert_pt_into_ls(target_ls, bq, tol=max(0.05, bd + 0.02)).coords)

    if moved:
        noded = [LineString(moved[i]) if i in moved else noded[i] for i in range(len(noded))]
    u2 = unary_union(set_precision(unary_union(noded), 0.01))
    return [g for g in (u2.geoms if hasattr(u2, "geoms") else [u2])
            if isinstance(g, LineString) and g.length > 0.05]


def _extend_dangles_to_hit(noded: list[LineString], max_ext: float = 5.5,
                           min_line_len: float = 3.5) -> list[LineString]:
    deg = Counter()
    for ls in noded:
        deg[_pt_key(ls.coords[0])] += 1
        deg[_pt_key(ls.coords[-1])] += 1
    tree = STRtree(noded)
    exts = []
    for idx, ls in enumerate(noded):
        if ls.length < min_line_len:
            continue
        c = ls.coords
        for ei in (0, -1):
            p = c[ei]
            if deg[_pt_key(p)] != 1:
                continue
            q = c[1] if ei == 0 else c[-2]
            dx, dy = p[0] - q[0], p[1] - q[1]
            ln = math.hypot(dx, dy)
            if ln < 0.5:
                continue
            ux, uy = dx / ln, dy / ln
            ray = LineString([p, (p[0] + ux * max_ext, p[1] + uy * max_ext)])
            bd = max_ext + 1e-6
            bh = None
            for ci in tree.query(ray):
                ci = int(ci)
                if ci == idx:
                    continue
                inter = ray.intersection(noded[ci])
                if inter.is_empty:
                    continue
                cpts = [inter] if inter.geom_type == "Point" else (
                    list(inter.geoms) if hasattr(inter, "geoms") else []
                )
                for cp in cpts:
                    if cp.geom_type != "Point":
                        continue
                    d = math.hypot(cp.x - p[0], cp.y - p[1])
                    if 0.05 < d < bd:
                        bd = d
                        bh = (cp.x, cp.y)
            if bh is not None:
                exts.append(LineString([p, bh]))
    return noded + exts


def extract_faces(pdf_path: str) -> tuple[list[Polygon], dict]:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    north = ES._detect_north_arrow(pg)

    bdy = []
    pv_dashes = []
    red_glyph_boxes = []
    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if ES._in_margin_or_title(r, pw, ph):
            continue
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue
        if ck == "red":
            if w <= 0.6 and max(r.width, r.height) < 35:
                red_glyph_boxes.append([round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)])
            continue
        if ck == "blue" and max(r.width, r.height) >= 8.0:
            for p1, p2 in ES._extract_items_as_segs(d.get("items") or [], rot):
                bdy.append(LineString([p1, p2]))
            continue
        if ck == "black":
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            if w < 0.35:
                # Pine View Lane / Mylen Ln w=0.24 dashed double-line edges
                if len(segs) <= 3:
                    for a, b in segs:
                        ln = math.hypot(b[0] - a[0], b[1] - a[1])
                        if 1.8 <= ln <= 12.0 and 955 <= a[0] <= 1155 and 228 <= a[1] <= 398:
                            pv_dashes.append(LineString([a, b]))
                continue
            mx = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
            tot = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
            if w >= 1.1:
                if len(segs) <= 3 and (mx >= 12.0 or (len(segs) == 1 and mx >= 1.8)):
                    for p1, p2 in segs:
                        bdy.append(LineString([p1, p2]))
            elif w >= 0.62:
                if mx >= 5.0 or (len(segs) <= 10 and tot >= 5.0):
                    for p1, p2 in segs:
                        bdy.append(LineString([p1, p2]))
            else:
                if not (len(segs) >= 4 and mx < 3.5 and (len(segs) > 10 or tot < 5.0)):
                    for p1, p2 in segs:
                        bdy.append(LineString([p1, p2]))

    # Bridge Pine View Lane dashes cleanly first with tighter perpendicular tolerance
    pv_bridged = ES._bridge_collinear_dashes(pv_dashes, max_gap=4.5, max_perp=0.8, max_angle_deg=20.0)
    bdy.extend(pv_bridged)
    bdy.extend(EXTRA_LINES)

    cur = _snap_endpoints_uf(bdy, 0.8)
    for _ in range(3):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        bridged = ES._bridge_collinear_dashes(noded, max_gap=9.5, max_perp=1.2, max_angle_deg=18.0)
        if len(bridged) == len(noded):
            cur = noded
            break
        cur = bridged
    cur = _snap_endpoints_uf(cur, 0.8)
    cur = _extend_dangles_to_hit(cur, max_ext=5.5, min_line_len=3.5)
    cur = _snap_endpoints_uf(cur, 0.5)
    u = unary_union(set_precision(unary_union(cur), 0.01))
    noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
             if isinstance(g, LineString) and g.length > 0.05]

    raw_faces = list(polygonize(noded))
    return raw_faces, {"red_glyph_boxes": red_glyph_boxes, "pw": pw, "ph": ph}


def _ocr_crop_glm(crop_mask: np.ndarray) -> str:
    h, w = crop_mask.shape
    zoom = max(1.5, 56.0 / max(8.0, h))
    resized = cv2.resize(crop_mask, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    inv = 255 - resized
    inv = cv2.copyMakeBorder(inv, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
    _, bw = cv2.threshold(inv, 180, 255, cv2.THRESH_BINARY)
    ok, buf = cv2.imencode(".png", bw)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": _OCR_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 24,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = (data["choices"][0]["message"]["content"] or "").strip()
        return re.sub(r"[`$\\]", "", txt).replace("\n", " ").strip()
    except Exception:
        return ""


def _filter_faces(raw_faces: list[Polygon], ft_per_pt: float,
                  red_glyph_boxes: list[list[float]]) -> list[Polygon]:
    drop_pts = [Point(xy) for xy in DROP_POINTS]
    kept = []
    for poly in raw_faces:
        if poly.is_empty or poly.area < 12.0:
            continue
        if any(poly.contains(dp) for dp in drop_pts):
            continue
        area_ac = poly.area * (ft_per_pt ** 2) / 43560.0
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
        pb = poly.bounds
        n_red = sum(
            1 for bx in red_glyph_boxes
            if bx[0] >= pb[0] and bx[2] <= pb[2] and bx[1] >= pb[1] and bx[3] <= pb[3]
            and poly.contains(Point((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2))
        )
        if short_ft < 85.0 and aspect > 5.0 and compact < 0.22 and n_red == 0:
            continue
        if area_ac < 0.5 and n_red == 0:
            continue
        if area_ac < 2.0 and n_red == 0:
            continue
        kept.append(poly)
    return kept


def main():
    raw_meta = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    ft_per_pt = raw_meta["ft_per_pt"]
    m_per_pt = raw_meta["m_per_pt"]
    roll_lots = set(exp["lots"].keys())
    roll_lut = LS._build_roll_lookup(SHEET)

    raw_faces, meta = extract_faces(C.pdf_path(SHEET))
    polys = _filter_faces(raw_faces, ft_per_pt, meta["red_glyph_boxes"])
    print(f"{SHEET}: raw_faces={len(raw_faces)} filtered_polys={len(polys)} expected_roll={len(roll_lots)}")

    scale = 4.0
    mask, pw, ph, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=scale)
    crops = LS._extract_label_crops(mask, scale=scale, is_urban=False)
    with ThreadPoolExecutor(max_workers=20) as ex:
        texts = list(ex.map(lambda c: _ocr_crop_glm(c["crop"]), crops))

    labels = []
    for c, txt in zip(crops, texts):
        norm = LS._norm_ocr_lot(txt)
        if not norm:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        if not in_roll and re.match(r"^\d+$", norm) and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"], "cy": c["cy"], "bbox_pt": c["bbox_pt"],
            "ocr_raw": txt, "lot_norm": norm, "in_roll": in_roll,
        })

    tree = STRtree(polys)
    poly_cands = defaultdict(list)
    unassigned = []
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if polys[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: polys[i].area)
            poly_cands[best_i].append(lbl)
        else:
            unassigned.append(lbl)

    assigned = {}
    used = Counter()
    for pi, cands in poly_cands.items():
        cands.sort(key=lambda l: (1 if l["in_roll"] else 0, 1 if "." in l["lot_norm"] else 0, len(l["lot_norm"])), reverse=True)
        assigned[pi] = cands[0]
        used[cands[0]["lot_norm"]] += 1

    for lbl in unassigned:
        if not lbl["in_roll"] or lbl["lot_norm"] in used:
            continue
        pt = Point(lbl["cx"], lbl["cy"])
        best_pi, best_d = None, 14.0
        for ci in tree.query(pt.buffer(best_d)):
            ci = int(ci)
            if ci in assigned:
                continue
            d = polys[ci].distance(pt)
            if d < best_d:
                best_d, best_pi = d, ci
        if best_pi is not None:
            assigned[best_pi] = {**lbl, "via_leader": True}
            used[lbl["lot_norm"]] += 1

    parcels = []
    for i, poly in enumerate(polys):
        rp = poly.representative_point()
        ac = poly.area * (ft_per_pt ** 2) / 43560.0
        lbl = assigned.get(i)
        lot_canon = None
        lot_raw = None
        in_roll = False
        note = ""
        if lbl:
            if lbl["lot_norm"] in roll_lut:
                lot_canon = roll_lut[lbl["lot_norm"]][0][0]
            elif lbl["lot_norm"].replace(".", "-") in roll_lut:
                lot_canon = roll_lut[lbl["lot_norm"].replace(".", "-")][0][0]
            else:
                lot_canon = lbl["lot_norm"].replace(".", "-")
            lot_raw = lbl["ocr_raw"]
            in_roll = lot_canon in roll_lots
            if lbl.get("via_leader"):
                note = "via_leader"
        parcels.append({
            "id": i,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": in_roll,
            "is_partial": bool(lot_canon in PARTIAL_LOTS),
            "note": note,
        })

    for ov in MANUAL_LOT_BY_POINT:
        pt = Point(ov["pt"])
        hits = [p for p in parcels if Polygon(p["rings"][0], p["rings"][1:]).contains(pt)]
        if not hits:
            print(f"  WARN: manual override point {ov['pt']} ({ov['lot_canon']}) hit no polygon!")
            continue
        target = min(hits, key=lambda p: p["calc_acres_raw"])
        target["lot_canon"] = ov["lot_canon"]
        if "lot_raw" in ov:
            target["lot_raw"] = ov["lot_raw"]
        target["in_roll_2023"] = bool(ov["lot_canon"] and ov["lot_canon"] in roll_lots)
        target["is_partial"] = bool(ov.get("is_partial", target["lot_canon"] in PARTIAL_LOTS))
        if ov.get("note"):
            target["note"] = ov["note"]

    labeled = sum(1 for p in parcels if p["lot_canon"])
    in_roll_cnt = sum(1 for p in parcels if p["in_roll_2023"])
    in_roll_set = {p["lot_canon"] for p in parcels if p["in_roll_2023"]}
    found_set = {p["lot_canon"] for p in parcels if p["lot_canon"]}
    extra = sorted(found_set - roll_lots)
    missing = sorted(roll_lots - in_roll_set)
    dups = defaultdict(list)
    for p in parcels:
        if p["lot_canon"]:
            dups[p["lot_canon"]].append(p["id"])
    dups = {k: v for k, v in dups.items() if len(v) > 1}

    reasons = {
        "138T": "trailer/mobile-home tax account (no separate land polygon)",
        "150T": "trailer/mobile-home tax account (no separate land polygon)",
        "60T": "trailer/mobile-home tax account (no separate land polygon)",
        "52A": "separate building/trailer tax account on lot 52 (taxacres=None, no separate map polygon)",
        "124A": "split tax account for lot 124 (62.7 ac + 5.0 ac = 67.7 AC printed as single lot 124 on map)",
        "126": "merged with adjacent lot 127 across Clements Brook / road (combined 21.44 ac polygon); 126.1 also extracted separately (73.65 ac)",
        "8": "merged with adjacent lot 10 along Pine View Lane dashed east edge (combined 3.26 ac polygon)",
        "36": "merged with adjacent lot 34 along Pine View Lane dashed west edge",
        "31": "tiny 0.04 ac lot adjacent to Pine View Lane ROW strip",
        "6": "narrow frontage lot on Pine View Lane (dashed w=0.24 corner open)",
    }

    out = {
        "sheet": SHEET,
        "map_code": raw_meta["map_code"],
        "kind": raw_meta["kind"],
        "ft_per_pt": ft_per_pt,
        "m_per_pt": m_per_pt,
        "north_arrow": raw_meta["north_arrow"],
        "town_lines": raw_meta["town_lines"],
        "road_lines": raw_meta["road_lines"],
        "water_lines": raw_meta["water_lines"],
        "gray_lines": raw_meta["gray_lines"],
        "parcels": parcels,
        "missing_roll_lots": [{"lot": lot, "reason": reasons.get(lot, "unclosed/missing on PDF — check QA")} for lot in missing],
        "counts": {
            "polys": len(parcels),
            "labeled": labeled,
            "in_roll_2023": in_roll_cnt,
            "expected_roll_2023": len(roll_lots),
            "unlabeled": len(parcels) - labeled,
            "extra_not_in_roll": len(extra),
        },
    }
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    qa_sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qa_sc, qa_sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * qa_sc, y * qa_sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (90, 200, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (120, 40, 0), 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * qa_sc), int(p["rep_pt"][1] * qa_sc)
        txt = p["lot_canon"] or f"#{p['id']}"
        cv2.putText(blended, txt, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 170), 1, cv2.LINE_AA)
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, blended)

    print(f"counts={out['counts']}")
    print(f"missing ({len(missing)}): {missing}")
    print(f"extra ({len(extra)}): {extra}")
    print(f"dups ({len(dups)}): {dups}")
    print(f"unlabeled ({len(parcels) - labeled}):", [(p["id"], p["calc_acres_raw"], p["rep_pt"], p["note"][:24]) for p in parcels if not p["lot_canon"]])


if __name__ == "__main__":
    main()
