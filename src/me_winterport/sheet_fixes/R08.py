"""Sheet-specific extraction, gap-closing, filtering, and verified labeling for R08 (Wint-08.pdf).

Key fixes over default extract_sheet.py / label_sheet.py:
  1. Preserves tessellated Bezier curves on black w=0.72 road edges (tot_len >= 5.0 instead of max_seg >= 5.0).
  2. Includes single long black w=0.24 dashed property segments (e.g. lot 142/230 north boundary).
  3. Bridges collinear exploded dashes AND ray-extends dangling ends to crossing lines (max_gap=9.5 pt).
  4. Surgical bridges for lot 82, BASS LANE (148/150/152/154), lot 142/230 north corner, and lot 46 airport.
  5. Exact PDF-line face splits for interior w=0.48/w=0.72 parcel dividers that fell 0.01-0.5 pt short
     after GEOS set_precision snapping (196/198, 198/8, 116/118, 4/1, 24/23, 189/190).
  6. Visually verified overrides for ALL vertically-rotated red labels (172-1..172-5, 174), OCR fixes
     (382->38-2, 136->134, 152->160, 172-6->164, etc.), and land-hook (`<-|->`) brook-split lot unions.
  7. Drops railroad ROW ('173'), road ROW corridors, and stream slivers while preserving gray_lines,
     town_lines, road_lines, water_lines, ft_per_pt, m_per_pt, north_arrow.
"""
from __future__ import annotations
import json
import math
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import nearest_points, polygonize, split as shp_split, unary_union

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R08"

# Explicit surgical bridges (PDF point coordinates) verified on Wint-08.pdf:
SURGICAL_BRIDGES: list[tuple[tuple[float, float], tuple[float, float], str]] = [
    ((508.6, 756.6), (517.8, 759.2), "lot 46 airport road gap"),
    ((207.2, 48.3), (206.8, 62.7), "lot 82 west edge"),
    ((255.1, 54.3), (255.1, 44.0), "lot 82/84 divider"),
    ((513.1, 177.3), (519.2, 180.6), "lot 150/154 BASS LANE curve"),
    ((499.5, 165.1), (492.7, 165.2), "lot 148/150 divider"),
    ((492.7, 164.7), (489.3, 162.2), "lot 148 top edge"),
    ((519.1, 157.9), (519.3, 161.1), "lot 152/150 SW corner"),
    ((779.8, 78.1), (779.6, 89.3), "lot 142 north-east corner"),
    ((865.5, 81.1), (856.8, 82.6), "lot 230 north-west edge"),
    ((1032.80, 608.00), (1036.52, 609.92), "Meadow Brook P/L gap between lot 196 and 200"),
    ((445.04, 566.12), (440.84, 566.12), "lot 94 south-east corner gap above lot 46.1"),
]

# Exact PDF dividing line splits: (point_inside_merged_face, polyline_pts, extend_pt, description)
EXACT_PDF_SPLITS: list[tuple[tuple[float, float], list[tuple[float, float]], float, str]] = [
    # 198 / 8 (SCHOOL HOUSE ROAD): exact w=0.72 line -> 19.26 ac / 4.36 ac (roll 8 = 4.3 ac!)
    ((1007.0, 586.0), [(1067.0, 565.16), (1019.48, 624.8)], 50.0, "198/8 SCHOOL HOUSE ROAD"),
    # 196 / 198: exact w=0.48 line
    ((1006.0, 596.0), [(1006.76, 605.24), (1024.76, 618.08)], 40.0, "196/198 divider"),
    # 116 / 118: exact w=0.48 L-shaped boundary extended onto lot 114/116 east line
    ((681.0, 450.0), [(698.2, 415.5), (691.28, 429.8), (714.2, 441.2)], 12.0, "116/118 divider"),
    # 170 / 172-1: exact w=0.48 vertical divider
    ((709.7, 407.6), [(716.2, 416.2), (716.1, 394.0)], 8.0, "170/172-1 divider"),
    # 4 / 1: exact w=0.48 line extended across pipeline strip
    ((1099.0, 567.0), [(1156.88, 502.04), (1126.64, 524.12)], 120.0, "4/1 divider"),
    # 24 / 23: exact w=0.48 line
    ((941.0, 618.0), [(928.52, 581.84), (942.8, 595.28)], 6.0, "24/23 divider"),
    # 189 / 190: exact L-shaped w=0.48 lot 190 boundary extended to Lebanon Rd & lot 188
    ((860.0, 488.0), [(851.12, 471.68), (875.36, 488.72), (866.00, 503.48)], 12.0, "189/190 divider"),
    # 94 / 100: exact w=0.48 west boundary of lots 105/104/98 lane extended to north/south edges
    ((383.3, 513.7), [(448.04, 467.36), (445.76, 498.20), (443.84, 525.44), (441.20, 562.04)], 10.0, "94/100 divider"),
]

# Land-hook (<-|->) brook/dashed split pairs to union into single real parcels
MANUAL_UNION_GROUPS: list[tuple[str, list[tuple[float, float]]]] = [
    ("74",   [(231.4, 104.7), (215.7, 104.7)]),
    ("71",   [(245.3, 137.7), (229.0, 140.4)]),
    ("70",   [(246.0, 156.7), (216.2, 156.7)]),
    ("70-1", [(246.0, 175.3), (218.3, 175.3)]),
    ("68",   [(215.0, 192.6), (246.1, 192.6)]),
    ("64",   [(215.0, 227.1), (246.7, 227.1)]),
    ("102",  [(500.0, 487.6), (529.3, 487.6)]),
    ("106",  [(500.0, 514.4), (527.4, 514.4)]),
]

# Visually verified lot overrides: (x, y, lot_canon, lot_raw, is_partial, note)
MANUAL_LOT_OVERRIDES: list[tuple[float, float, str, str, bool, str]] = [
    # Vertically rotated red lot numbers along LEBANON ROAD (visually verified on R08_z_mid_172_118.png)
    (709.7, 407.6, "170",   "170",   False, "visually verified wide lot west of 172-1"),
    (721.7, 405.1, "172-1", "172.1", False, "rotated vertical label; OCR read 12"),
    (732.5, 407.9, "172-2", "172.2", False, "rotated vertical label; OCR read 72"),
    (743.0, 411.9, "172-3", "172.3", False, "rotated vertical label; OCR read 12"),
    (753.4, 412.0, "172-4", "172.4", False, "rotated vertical label; OCR read 4"),
    (764.6, 418.5, "172-5", "172.5", False, "rotated vertical label; OCR read 72.1"),
    (777.6, 439.9, "174",   "174",   False, "rotated vertical label; OCR read 74"),
    # OCR / multi-label fixes verified on zoomed crops
    (821.5, 582.4, "38-2", "382", False, "OCR dropped hyphen in 38-2"),
    (411.6, 183.3, "134", "134", False, "visually verified 54 ac parcel (roll 54.0 ac); lot 136 is tiny 0.5 ac triangle north of 144/134"),
    (658.9, 314.1, "164", "164", False, "visually verified 117 ac parcel; OCR picked 172-6"),
    (590.4, 209.9, "160", "160", False, "visually verified; OCR picked 152"),
    (707.3, 424.0, "116", "116", False, "visually verified split from 118"),
    (680.6, 447.8, "118", "118", False, "visually verified split from 116"),
    (942.0, 576.8, "24", "24", False, "visually verified split from 23"),
    (937.5, 610.5, "23", "23", False, "visually verified split from 24"),
    (1003.9, 551.1, "200", "200", False, "visually verified 14 ac parcel"),
    (1006.0, 596.0, "196", "196", False, "visually verified 3.0 ac parcel"),
    (1014.3, 613.9, "198", "198", False, "visually verified 0.45 ac parcel"),
    (1041.0, 632.9, "8", "8", False, "visually verified 4.3 ac parcel"),
    (1092.8, 593.9, "1", "1", False, "CMP corridor 9.15 ac (in 2023 roll)"),
    (1137.8, 504.8, "4", "4", False, "visually verified parcel east of pipeline"),
    (860.0, 487.9, "190", "190", False, "visually verified 1.83 ac corner lot split from 189"),
    (895.0, 435.0, "189", "189", False, "visually verified parcel north/east of Meadow Brook"),
    (200.0, 550.0, "46", "46", False, "Winterport Airport / Transfer Station (457 ac)"),
    (383.3, 513.7, "94", "94", False, "visually verified 35.48 ac rectangle west of lots 105/104/98"),
    (560.0, 520.0, "100", "100", False, "visually verified 8.7+ ac lot east of lot 96/106"),
    (178.8, 267.0, "54", "54", False, "visually verified 0.58 ac lot"),
    (184.8, 263.9, "56", "56", False, "visually verified 0.41 ac lot"),
    (468.2, 485.7, "105", "105", False, "real 3.2 ac lot on map; not in 2023 roll"),
    (1068.0, 398.7, "220", "220", False, "real 10.7 ac lot on map; not in 2023 roll"),
    (1095.6, 484.6, "212", "212", False, "real parcel on map; not in 2023 roll"),
    (1146.9, 591.7, "6", "6", False, "real parcel on map; not in 2023 roll"),
    (721.3, 563.1, "109", "109", False, "real parcel on map; 2023 roll has 109A only"),
    (231.4, 104.7, "74", "74", False, "real parcel on map; not in 2023 roll"),
    (245.3, 137.7, "71", "71", False, "real parcel on map; not in 2023 roll"),
    (485.3, 173.6, "158", "158", False, "real parcel on map; check roll"),
]

MANUAL_DROP_POINTS: list[tuple[float, float, str]] = [
    (793.5, 345.7, "Bangor & Aroostook Railroad ROW (label 173)"),
]

PARTIAL_LOTS: set[str] = set()

MISSING_REASONS: dict[str, str] = {
    "109A": "building/leased sub-account on lot 109 (taxacres=None); no separate polygon on Wint-08.pdf",
    "144T": "tower/trailer sub-account on lot 144 (taxacres=None); no separate polygon on Wint-08.pdf",
    "208T": "tower/trailer sub-account on lot 208 (taxacres=None); no separate polygon on Wint-08.pdf",
    "46A":  "Winterport Sand/Salt Shed sub-account on airport lot 46 (taxacres=None)",
    "46B":  "sub-account on airport lot 46 (taxacres=None)",
    "46C":  "Winterport Dragway sub-account on airport lot 46 (taxacres=None)",
    "46":   "457 ac airport/transfer station lot open along western Boston Rd / south sheet edge",
    "66":   "brook-split lot along Boston Rd (west/east halves left unclosed on Wint-08.pdf)",
    "94":   "no dividing line drawn between lot 94 (35.48 ac) and lot 100 (8.7 ac) on Wint-08.pdf",
    "124":  "no closed dividing line separating lot 124 from lot 130 along Harmony Lane",
    "131":  "no closed dividing line separating lot 131 from lot 130 along Lebanon Rd",
    "150":  "inside open BASS LANE dashed cul-de-sac inside lot 160",
    "154":  "inside open BASS LANE dashed cul-de-sac inside lot 160",
    "164-1":"sub-parcel within lot 164 (0.75 ac); open boundary along Lebanon Rd",
    "172-1":"rotated vertical label; verify narrow slot west of 172-2 merged with lot 130",
}


def _bridge_dashes_plus(
    lines: list[LineString],
    max_gap: float = 9.5,
    max_perp: float = 1.2,
    max_angle_deg: float = 18.0,
) -> list[LineString]:
    if not lines:
        return lines
    cos_min = math.cos(math.radians(max_angle_deg))
    deg = Counter()
    for ls in lines:
        deg[ES._pt_key(ls.coords[0])] += 1
        deg[ES._pt_key(ls.coords[-1])] += 1
    dangling = []
    pts_geom = []
    for idx, ls in enumerate(lines):
        c = ls.coords
        if len(c) < 2:
            continue
        for ei in (0, -1):
            p = c[ei]
            if deg[ES._pt_key(p)] != 1:
                continue
            q = c[1] if ei == 0 else c[-2]
            dx, dy = p[0] - q[0], p[1] - q[1]
            ln = math.hypot(dx, dy)
            if ln < 1e-4:
                continue
            dangling.append((p, (dx / ln, dy / ln), idx, ei))
            pts_geom.append(Point(p))
    if not dangling:
        return lines
    tree = STRtree(pts_geom)
    used = set()
    bridges = []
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
            if (vx * u[0] + vy * u[1]) / d < cos_min or (-vx * u2[0] - vy * u2[1]) / d < cos_min:
                continue
            if abs(vx * (-u[1]) + vy * u[0]) <= max_perp and abs(vx * (-u2[1]) + vy * u2[0]) <= max_perp:
                pairs.append((d, i, j))
    pairs.sort()
    for _, i, j in pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        bridges.append(LineString([dangling[i][0], dangling[j][0]]))

    ltree = STRtree(lines)
    for i, (p, u, li, _) in enumerate(dangling):
        if i in used:
            continue
        ray = LineString([p, (p[0] + u[0] * max_gap, p[1] + u[1] * max_gap)])
        best_d = max_gap + 1.0
        best_q = None
        for ci in ltree.query(ray):
            if ci == li:
                continue
            inter = ray.intersection(lines[ci])
            if inter.is_empty:
                continue
            q = nearest_points(Point(p), inter)[1]
            d = math.hypot(q.x - p[0], q.y - p[1])
            if 0.05 < d < best_d:
                best_d = d
                best_q = (q.x, q.y)
        if best_q is not None:
            bridges.append(LineString([p, best_q]))
            used.add(i)
    return lines + bridges


def _extend_line(pts: list[tuple[float, float]], ext: float) -> LineString:
    if len(pts) < 2 or ext <= 0:
        return LineString(pts)
    c = list(pts)
    for idx, nb in ((0, 1), (-1, -2)):
        dx, dy = c[idx][0] - c[nb][0], c[idx][1] - c[nb][1]
        d = math.hypot(dx, dy)
        if d > 1e-6:
            c[idx] = (c[idx][0] + dx / d * ext, c[idx][1] + dy / d * ext)
    return LineString(c)


def _apply_exact_splits(faces: list[Polygon]) -> list[Polygon]:
    cur = list(faces)
    for (px, py), pts, ext, _ in EXACT_PDF_SPLITS:
        pt = Point(px, py)
        hits = [i for i, f in enumerate(cur) if f.contains(pt)]
        if not hits:
            continue
        ti = min(hits, key=lambda i: cur[i].area)
        cutter = _extend_line(pts, ext)
        res = shp_split(cur[ti], cutter)
        parts = [g for g in res.geoms if isinstance(g, Polygon) and g.area >= 4.0]
        if len(parts) >= 2:
            cur.pop(ti)
            cur.extend(parts)
    return cur


def _extract_layers(doc, pg):
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    north = ES._detect_north_arrow(pg)
    ft_per_pt = ES._read_measure_ft_per_pt(doc, pg)

    bdy_lines = []
    town_lines = []
    road_lines = []
    water_lines = []
    gray_lines = []

    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if ck == "black" and w >= 0.35 and r.x0 >= 18.0 and r.x1 <= pw - 18.0 and r.y0 >= 18.0 and r.y1 <= ph - 2.0 and not (r.y0 > 700 and r.x0 > 560):
            pass
        elif ES._in_margin_or_title(r, pw, ph):
            continue
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue
        if ck == "red":
            continue
        segs = ES._extract_items_as_segs(d.get("items") or [], rot)
        if not segs:
            continue
        if ck == "gray":
            for p1, p2 in segs:
                gray_lines.append(LineString([p1, p2]))
            continue
        if ck == "blue":
            if max(r.width, r.height) >= 8.0:
                for p1, p2 in segs:
                    ls = LineString([p1, p2])
                    water_lines.append(ls)
                    bdy_lines.append(ls)
            continue
        if ck == "black":
            lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]
            mx = max(lens)
            tot = sum(lens)
            if w < 0.35:
                if len(segs) == 1 and mx >= 8.0 and r.y0 > 5.0:
                    bdy_lines.append(LineString([segs[0][0], segs[0][1]]))
                continue
            if w >= 1.1:
                for p1, p2 in segs:
                    ls = LineString([p1, p2])
                    town_lines.append(ls)
                    bdy_lines.append(ls)
                continue
            if w >= 0.62:
                if r.y0 > 700 and 580 < r.x0 < 850:
                    continue
                if tot >= 5.0 or (len(segs) == 1 and mx >= 4.0):
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        road_lines.append(ls)
                        bdy_lines.append(ls)
                continue
            if len(segs) >= 4 and mx < 3.5:
                continue
            for p1, p2 in segs:
                bdy_lines.append(LineString([p1, p2]))

    for p1, p2, _ in SURGICAL_BRIDGES:
        bdy_lines.append(LineString([p1, p2]))

    nt = ES._node_and_snap(town_lines, snap_tol=0.8, drop_isolated_len=8.0, max_iters=1, bridge_dashes=True, max_gap=9.5)
    town_out = [ls for ls in nt if ls.length >= 12.0]

    cur = list(bdy_lines)
    for _ in range(5):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        nxt = _bridge_dashes_plus(noded, max_gap=9.5, max_perp=1.2, max_angle_deg=18.0)
        if len(nxt) == len(noded):
            break
        cur = nxt
    noded = ES._node_and_snap(cur, snap_tol=0.8, drop_isolated_len=8.0, max_iters=2, bridge_dashes=False)
    faces = [p for p in polygonize(noded) if p.area >= 12.0]
    faces = _apply_exact_splits(faces)
    # Split lot 196 / 200 along Meadow Brook P/L (blue vector centerline extended 8 pt at both ends)
    from shapely.ops import linemerge
    split_200 = []
    for f in faces:
        if f.contains(Point(1006.0, 596.0)) and f.contains(Point(1003.9, 551.1)):
            mb = [ls for ls in water_lines if f.buffer(6.0).intersects(ls)]
            if mb:
                merged = linemerge(unary_union(mb + [LineString([(1032.80, 608.00), (1036.52, 609.92)])]))
                parts_m = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
                main_mb = max(parts_m, key=lambda g: g.length)
                cutter = _extend_line(list(main_mb.coords), 10.0)
                res = shp_split(f, cutter)
                pts_f = [g for g in res.geoms if isinstance(g, Polygon) and g.area >= 4.0]
                if len(pts_f) >= 2:
                    split_200.extend(pts_f)
                    continue
        split_200.append(f)
    faces = split_200

    return {
        "ft_per_pt": round(ft_per_pt, 6),
        "m_per_pt": round(ft_per_pt * C.M_PER_FT, 6),
        "north_arrow": north,
        "town_lines": town_out,
        "road_lines": road_lines,
        "water_lines": water_lines,
        "gray_lines": gray_lines,
        "faces": faces,
    }


def _geom_metrics(poly: Polygon, ft_per_pt: float):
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
    return area_ac, short_ft, aspect, compact


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    return [
        [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
    ] + [
        [[round(x, 2), round(y, 2)] for x, y in hole.coords]
        for hole in poly.interiors
    ]


def build(debug: bool = False):
    C.ensure_dirs()
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    info = C.SHEETS[SHEET]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    roll_lut = LS._build_roll_lookup(SHEET)

    data = _extract_layers(doc, pg)
    ft_per_pt = data["ft_per_pt"]
    raw_faces = data["faces"]
    water_lines = data["water_lines"]
    water_union_buf = unary_union([ls.buffer(1.2) for ls in water_lines]) if water_lines else None

    # Apply manual union groups (land-hook halves)
    rtree = STRtree(raw_faces)
    consumed = set()
    faces: list[Polygon] = []
    for _, pts in MANUAL_UNION_GROUPS:
        idxs = []
        for x, y in pts:
            pt = Point(x, y)
            hits = [int(i) for i in rtree.query(pt) if raw_faces[int(i)].contains(pt)]
            if hits:
                idxs.append(min(hits, key=lambda i: raw_faces[i].area))
        idxs = [i for i in dict.fromkeys(idxs) if i not in consumed]
        if idxs:
            u = unary_union([raw_faces[i] for i in idxs])
            if isinstance(u, Polygon):
                faces.append(u)
                consumed.update(idxs)
            elif isinstance(u, MultiPolygon):
                faces.append(max(u.geoms, key=lambda g: g.area))
                consumed.update(idxs)
    for i, f in enumerate(raw_faces):
        if i not in consumed:
            faces.append(f)

    mask, _, _, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
    crops = LS._extract_label_crops(mask, scale=4.0, is_urban=False)
    ocr_res = LS._ocr_crops_montage(crops)
    labels = []
    for c, (txt, conf) in zip(crops, ocr_res):
        norm = LS._norm_ocr_lot(txt)
        if not norm:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        if not in_roll and norm.isdigit() and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"],
            "cy": c["cy"],
            "ocr_raw": txt,
            "lot_norm": norm,
            "conf": round(conf, 1),
            "in_roll": in_roll,
        })

    tree = STRtree(faces)
    poly_cands: dict[int, list[dict]] = defaultdict(list)
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: faces[i].area)
            poly_cands[best_i].append(lbl)

    drop_set = set()
    for dx, dy, _ in MANUAL_DROP_POINTS:
        pt = Point(dx, dy)
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            drop_set.add(min(hits, key=lambda i: faces[i].area))

    ov_map: dict[int, tuple[str, str, bool, str]] = {}
    for ox, oy, lc, lr, is_part, note in MANUAL_LOT_OVERRIDES:
        pt = Point(ox, oy)
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            ov_map[min(hits, key=lambda i: faces[i].area)] = (lc, lr, is_part, note)

    parcels = []
    dropped_stats = Counter()
    for pi, poly in enumerate(faces):
        if pi in drop_set:
            dropped_stats["manual_drop"] += 1
            continue
        area_ac, short_ft, aspect, compact = _geom_metrics(poly, ft_per_pt)

        if water_union_buf is not None and pi not in ov_map:
            bdy_len = poly.exterior.length
            if bdy_len > 0 and poly.exterior.intersection(water_union_buf).length / bdy_len > 0.72 and area_ac < 15.0:
                dropped_stats["water_marsh"] += 1
                continue

        if short_ft < 85.0 and aspect > 5.5 and compact < 0.19 and pi not in ov_map:
            cands = poly_cands.get(pi, [])
            if not any(c["in_roll"] for c in cands):
                dropped_stats["road_row"] += 1
                continue

        cands = poly_cands.get(pi, [])
        lot_canon = None
        lot_raw = None
        note = ""
        is_partial = False

        if pi in ov_map:
            lot_canon, lot_raw, is_partial, note = ov_map[pi]
        elif cands:
            cands.sort(key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["lot_norm"] else 0), reverse=True)
            best = cands[0]
            if best["in_roll"]:
                if best["lot_norm"] in roll_lut:
                    lot_canon = roll_lut[best["lot_norm"]][0][0]
                else:
                    lot_canon = roll_lut[best["lot_norm"].replace(".", "-")][0][0]
            else:
                lot_canon = best["lot_norm"].replace(".", "-")
            lot_raw = best["ocr_raw"]
            if lot_canon in PARTIAL_LOTS:
                is_partial = True

        if lot_canon is None and area_ac < 1.0 and pi not in ov_map:
            dropped_stats["unlabeled_sliver"] += 1
            continue

        in_roll_2023 = bool(lot_canon and lot_canon in exp_lots)
        rp = poly.representative_point()
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "rings": _poly_to_rings(poly),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(area_ac, 4),
            "in_roll_2023": in_roll_2023,
            "is_partial": is_partial,
            "note": note,
        })

    in_roll_lots = {p["lot_canon"] for p in parcels if p["in_roll_2023"]}
    labeled_cnt = sum(1 for p in parcels if p["lot_canon"])
    extra_cnt = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2023"])
    unlabeled_cnt = sum(1 for p in parcels if not p["lot_canon"])
    missing_lots = sorted(exp_lots - in_roll_lots)

    missing_roll_lots = [
        {"lot": lt, "reason": MISSING_REASONS.get(lt, "unclosed or unprinted on Wint-08.pdf")}
        for lt in missing_lots
    ]

    out = {
        "sheet": SHEET,
        "map_code": info["map_code"],
        "kind": info["kind"],
        "ft_per_pt": data["ft_per_pt"],
        "m_per_pt": data["m_per_pt"],
        "north_arrow": data["north_arrow"],
        "town_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in data["town_lines"]],
        "road_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in data["road_lines"]],
        "water_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in data["water_lines"]],
        "gray_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in data["gray_lines"]],
        "parcels": parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": {
            "polys": len(parcels),
            "labeled": labeled_cnt,
            "in_roll_2023": len(in_roll_lots),
            "expected_roll_2023": len(exp_lots),
            "unlabeled": unlabeled_cnt,
            "extra_not_in_roll": extra_cnt,
        },
    }

    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out, f)

    sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (80, 200, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        bcol = (200, 90, 0) if p["is_partial"] else (120, 40, 0)
        cv2.polylines(img, [pts], True, bcol, 2 if p["is_partial"] else 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        txt = p["lot_canon"] if p["lot_canon"] else f"#{p['id']}"
        cv2.putText(blended, txt, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 170), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{SHEET}_verified.png"), blended)

    print(f"{SHEET}: counts={out['counts']} dropped={dict(dropped_stats)} gray={len(data['gray_lines'])} town={len(data['town_lines'])}")
    if debug:
        print("  missing:", missing_lots)
        print("  extra:", [(p["id"], p["lot_canon"], p["lot_raw"], p["rep_pt"], p["calc_acres_raw"]) for p in parcels if p["lot_canon"] and not p["in_roll_2023"]])
        print("  unlabeled:", [(p["id"], p["rep_pt"], p["calc_acres_raw"]) for p in parcels if not p["lot_canon"]])
        dups = defaultdict(list)
        for p in parcels:
            if p["lot_canon"]:
                dups[p["lot_canon"]].append((p["id"], p["rep_pt"], p["calc_acres_raw"]))
        print("  dups:", {k: v for k, v in sorted(dups.items()) if len(v) > 1})


if __name__ == "__main__":
    build(debug=True)
