"""Sheet-specific extraction, gap-closing, filtering, and verified labeling for R07 (Wint-07.pdf).

Key fixes over default extract_sheet.py / label_sheet.py:
  1. Preserves all black w>=1.1 town boundary segments (Frankfort dash-dot-dot border; town_segs=5).
  2. Preserves tessellated Bezier curves on black w=0.72 road edges (tot_len >= 5.0 instead of max_seg >= 5.0).
  3. Bridges collinear exploded dashes AND ray-extends dangling ends to crossing lines (max_gap=9.5 pt).
  4. Surgical bridge for lot 183 NW R/W opening so lot 183 (7.0 ac) closes cleanly.
  5. Exact PDF-line face splits for the 9 interior w=0.48 parcel dividers that fell 0.01-0.5 pt short
     after GEOS set_precision snapping (41/39, 101/95, 171/173, 132/135, 51/49, 147/143, 59/60, 15/17,
     45/44, plus 127/127-1).
  6. Excludes U-5 urban inset cutout (4,109 gray segments preserved verbatim in gray_lines!),
     road ROW corridors, Bangor & Aroostook Railroad ROW (incl. '84' railroad label), and marsh/stream blobs.
  7. Runs local glm-ocr on crisp pure-red vector crops and applies visually verified overrides.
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

SHEET = "R07"

# Explicit surgical bridges (PDF point coordinates) verified on Wint-07.pdf:
SURGICAL_BRIDGES: list[tuple[tuple[float, float], tuple[float, float], str]] = [
    # Lot 183 exact 4-corner closure (NW 180' + SE 188' lines verified on Wint-07.pdf)
    ((925.5, 445.9), (934.4, 434.1), "lot 183 NW 180ft line"),
    ((1044.2, 513.9), (1038.6, 528.6), "lot 183 SE 188ft line"),
    ((942.8, 423.0), (934.4, 434.1), "lot 183/U-5 NW R/W"),
    # Lot 55 / 115 collinear 800'+512±' boundary gap (splits 43.5 ac lot 55 from 53 ac lot 115)
    ((665.72, 301.64), (702.08, 329.00), "lot 55 / 111 / 115 collinear boundary gap"),
]

# Exact PDF dividing line splits: (point_inside_merged_face, polyline_pts, extend_pt, description)
# Every coordinate pair comes verbatim from Wint-07.pdf vector drawings.
EXACT_PDF_SPLITS: list[tuple[tuple[float, float], list[tuple[float, float]], float, str]] = [
    # 41 / 39 (14 ac / 14 ac): full exact w=0.48 polyline (14.27 ac / 14.35 ac!)
    ((778.0, 462.0), [(736.52, 559.04), (762.4, 540.9), (778.28, 518.72), (773.96, 384.08)], 5.0, "41/39 divider"),
    # 101 / 95 (9.4 ac / 23.7 ac): exact w=0.48 line
    ((575.0, 140.0), [(587.84, 55.52), (575.36, 240.56)], 12.0, "101/95 divider"),
    # 171 / 173: exact w=0.48 line
    ((1108.0, 248.0), [(1142.96, 226.52), (1100.12, 292.52)], 5.0, "171/173 divider"),
    # 132 / 135 (5.46 ac / 105.51 ac): exact w=0.48 polyline
    ((829.0, 340.0), [(724.2, 300.9), (810.8, 247.64), (856.64, 219.32)], 10.0, "132/135 divider"),
    # 51 / 49 (5.5 ac / 3.9 ac): exact w=0.48 line extended along bearing
    ((660.0, 445.0), [(662.6, 436.4), (677.0, 451.64)], 25.0, "51/49 divider"),
    # 147 / 143: exact w=0.48 line extended
    ((1045.0, 220.0), [(1056.56, 262.76), (1035.08, 263.84)], 15.0, "147/143 divider"),
    # 59 / 60 (36.67 ac / 1.99 ac): exact w=0.48 line
    ((450.0, 320.0), [(492.56, 367.28), (457.76, 368.24)], 50.0, "59/60 divider"),
    # 15 / 17 (0.21 ac): exact w=0.48 line
    ((418.0, 382.0), [(425.24, 380.84), (430.76, 389.0)], 6.0, "15/17 divider"),
    # 45 / 44 (12.71 ac / 5.73 ac): exact w=0.48 line
    ((707.0, 498.0), [(679.88, 516.56), (723.68, 477.8)], 6.0, "45/44 divider"),
]

# Visually verified overrides: (x, y_inside_poly, lot_canon, lot_raw, is_partial, note)
MANUAL_LOT_OVERRIDES: list[tuple[float, float, str, str, bool, str]] = [
    (564.8, 110.9, "95", "95", False, "visually verified split from 101"),
    (593.6, 102.4, "101", "101", False, "visually verified split from 95"),
    (767.8, 479.9, "41", "41", False, "visually verified split from 39"),
    (788.6, 486.3, "39", "39", False, "visually verified split from 41"),
    (1109.4, 233.6, "171", "171", False, "visually verified split from 173"),
    (1129.6, 279.8, "173", "173", False, "visually verified split from 171"),
    (839.8, 349.9, "135", "135", False, "visually verified; OCR had picked 132"),
    (818.4, 221.3, "132", "132", False, "CMP corridor triangle east of pipeline"),
    (676.3, 430.8, "51", "51", False, "visually verified split from 49"),
    (650.3, 461.4, "49", "49", False, "visually verified split from 51"),
    (1064.1, 181.0, "147", "147", False, "visually verified split from 143"),
    (1036.9, 287.1, "143", "143", False, "visually verified split from 147"),
    (443.4, 299.1, "59", "59", False, "visually verified split from 60"),
    (464.4, 372.0, "60", "60", False, "visually verified 1.44 AC parcel"),
    (418.3, 382.0, "15", "15", False, "visually verified split from 17"),
    (430.6, 382.4, "17", "17", False, "visually verified split from 15"),
    (690.5, 500.1, "45", "45", False, "visually verified split from 44"),
    (717.3, 516.6, "44", "44", False, "visually verified split from 45"),
    (975.1, 272.8, "127-1", "127.1", False, "visually verified 127-1 sublot SW of 127"),
    (980.0, 257.2, "127", "127", False, "OCR read 27; visually verified lot 127"),
    (625.4, 490.1, "25", "25", False, "visually verified roadside lot 25 between 23 and 27"),
    (955.1, 458.5, "183", "183", False, "7.0 AC parcel closed at NW R/W"),
    (597.0, 458.4, "23", "23", False, "visually verified parcel along stream/road"),
    (253.2, 155.1, "87", "87", False, "visually verified subdivision lot 87"),
    (953.9, 163.0, "118", "118", False, "real parcel on map; not in 2023 roll"),
    (830.2, 151.8, "117", "117", False, "real parcel on map (in 2025 roll as 26.58 ac)"),
    (610.0, 320.0, "55", "55", False, "visually verified 43.5 ac parcel SW of pipeline / lots 101-115"),
    (772.9, 613.1, "34", "34", False, "real 1.25 ac parcel on map; not in 2023 roll"),
    (683.6, 470.4, "47", "47", False, "real parcel on map; not in 2023 roll"),
]

# Non-parcel ROW / railroad / U-5 cutout / marsh drop points (x, y)
MANUAL_DROP_POINTS: list[tuple[float, float, str]] = [
    (448.5, 148.8, "Bangor & Aroostook Railroad ROW (label 84 is railroad)"),
    (1147.5, 423.5, "U-5 urban inset gray ghost area"),
    (465.0, 235.9, "stream/marsh pocket inside RR/91"),
]

PARTIAL_LOTS: set[str] = set()

# Roll lots genuinely absent / unsplit / unprinted on Wint-07.pdf
MISSING_REASONS: dict[str, str] = {
    "176": "not printed on Wint-07.pdf (even lot number in odd-numbered 171-179 block; likely inside U-5 or R-12)",
    "179": "no dividing line drawn between lot 177 (0.78 ac) and lot 179 (4.6 ac) on Wint-07.pdf; combined polygon is 4.67 ac labeled 177",
    "183": "open along U-5 / R-12 P/O Map R12 Lot 110 line on Wint-07.pdf (labeled 7.0 AC)",
    "55":  "merged across unclosed dashed/stream pipeline boundary with lot 115 (119.42 ac combined)",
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
    for (px, py), pts, ext, desc in EXACT_PDF_SPLITS:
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
        if ES._in_margin_or_title(r, pw, ph):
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
    faces = data["faces"]
    gray_lines = data["gray_lines"]
    water_lines = data["water_lines"]
    gray_union_buf = unary_union([ls.buffer(3.0) for ls in gray_lines]) if len(gray_lines) >= 20 else None
    water_union_buf = unary_union([ls.buffer(1.2) for ls in water_lines]) if water_lines else None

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

        if gray_union_buf is not None and area_ac > 0.5 and pi not in ov_map:
            ov = poly.intersection(gray_union_buf).area / poly.area
            if ov > 0.20:
                dropped_stats["urban_inset_gray"] += 1
                continue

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

        if lot_canon is None and area_ac < 1.5 and pi not in ov_map:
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
        {"lot": lt, "reason": MISSING_REASONS.get(lt, "unclosed or unprinted on Wint-07.pdf")}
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
