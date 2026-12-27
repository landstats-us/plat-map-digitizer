"""Reproducible verification & extraction script for Etna, ME Tax Map M07 (Map-7-2022.pdf).

Fixes vs raw extract_sheet.py:
  1. Parses all PDF drawing item types ('l', 'c', 're', 'qu') in upright rotated coords.
  2. Recovers short black w=1.02 structural boundary segments (diag < 25 pt) that connect
     to the parcel graph (including lot 8's 4-sided triangle and lot 72's Stage/Bunker Rd
     corner), while excluding Z-hook barbs and OCR digit glyphs.
  3. Splits lot 10-4 from 10-14 along the solid gray w=1.5 line (200' rear line) and splits
     lot 10-5 from 10-6 along the gray w=1.5 dash-dot line (432.29').
  4. Does NOT split on dashed utility/historic lines (Telephone Line in NE across 69-3/78/
     79-1/79, CMP powerline across 17-8/16/5-3/3/1/2, dash-dot lines in 41/42/32/28/35-1,
     or the rear triangle line behind 10-2).
  5. Uses tight dangle snapping (max_gap=1.0 pt) so lines never bridge across 11-12 pt road
     corridors or 4 pt Z-hook barbs.
  6. Excludes adjacent-sheet colored overlap masks (amber=M05, magenta=M06, peach=M08),
     EXCEPT 'P/O MAP 7 LOT 2' in the SE amber mask, which is literally the southern part of
     M07 lot 2 (confirmed on Map-5-2022 where it sits in M07's green overlap mask).
  7. Excludes outer-town margin faces (Plymouth/Newport/Stetson) and road ROW corridor(s).
  8. Applies visually verified label overrides for OCR misreads/missed labels, dissolves
     verified combined parcels (64+65 -> 7-65 per Z-hook and 5.2 ac roll entry; 40+40-1 ->
     7-40 = 10.19 ac vs 10.18 ac; 19+19-2 -> 7-19 = 21.04 ac vs 22.0 ac; 20+20-1 -> 7-20-1
     per Z-hook; 49-3+49-4 -> second 7-49-2 polygon per 4.07 ac Clark account alongside
     2.33 ac Allen lot 49-2), and documents non-roll map labels (17-6 [in 2026 roll], 55).
  9. Extends the clip bottom from fy1=1613.64 to 1650.0 so southern lots 20-3, 20-9, and 25
     keep their full true parcel boundaries (M05 amber mask excludes all M05 lots).
 10. Writes data/etna/work/M07.verified.json and renders qa/etna/M07_verified.png.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pymupdf
from rapidocr_onnxruntime import RapidOCR
from shapely import STRtree, union_all
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_ETNA_DIR = os.path.dirname(SCRIPT_DIR)
if ME_ETNA_DIR not in sys.path:
    sys.path.insert(0, ME_ETNA_DIR)

import config as C  # noqa: E402
import geo_utils as G  # noqa: E402

SHEET = "M07"
MAP_NUM = "7"
MAP_CODE = "07"

PARCEL_COLORS = {
    (0.29, 0.58, 0.44),  # teal (M01..M06)
    (0.72, 0.00, 0.54),  # magenta (M07/M05 sheet border)
    (0.00, 0.18, 0.72),  # blue (M08/M06 sheet border)
}

LOT_OCR_RE = re.compile(r"^(\d{1,3}(?:[-.]\d{1,3}[A-Z]?)*[A-Z]?)$", re.I)

# Visually verified label overrides keyed by a guaranteed-interior PDF point (pt, upright 2592x1728).
# Used after OCR matching to fix misreads, missed rotated/tiny labels, and non-split merges.
POINT_LABEL_OVERRIDES: list[tuple[float, float, str, str, str]] = [
    # (x, y, lot_canon, lot_raw, note)
    (1497.5, 722.8, "10-9", "10-9", "Missed by OCR on re-run; West Etna Rd 200'x425.63' lot"),
    (1137.6, 213.3, "69-5", "69-5", "OCR misread as 9-89; Bunker Rd west frontage"),
    (183.1, 132.2, "60-1", "60-1", "Missed by OCR; Stage Rd south frontage"),
    (123.6, 62.6, "61-1", "61-1", "NW corner sliver with leader line; 0.12 ac"),
    (170.0, 70.0, "61", "61", "NW Stage Rd frontage"),
    (295.0, 95.0, "64", "64", "Will be merged into 65 (Z-hook; 64 absent from 2022/2026 roll)"),
    (324.5, 116.7, "65", "65", "Z-hook ties 64 & 65 (192x300 = 1.29 ac + 64 = ~5.2 ac)"),
    (620.0, 290.0, "57-1", "57-1", "Rotated vertical label misread as 1-29 by OCR"),
    (722.5, 337.3, "56", "56", "Stage Rd south frontage"),
    (884.8, 349.2, "55", "55", "Map label 55 (north of Stage Rd); not in 2022/2026 tax roll"),
    (869.3, 483.3, "54", "54", "Stage Rd south frontage"),
    (1171.6, 448.4, "71", "71", "Missed by OCR; Stage Rd / Bunker Rd corner"),
    (1275.0, 450.0, "72", "72", "East of Bunker Rd, north of Stage Rd"),
    (1469.6, 611.9, "76", "76", "Missed by OCR; Stage Rd north frontage"),
    (1644.9, 269.4, "78", "78", "Stage Rd north frontage; Telephone Line dashed ROW ignored"),
    (1826.0, 432.9, "79-1", "79-1", "OCR misread as 1-82; Telephone Line dashed ROW ignored"),
    (2089.4, 453.2, "79", "79", "OCR misread as 73; Telephone Line dashed ROW ignored"),
    (2036.5, 143.7, "83", "83", "North of curvy road, east NE corner"),
    (1208.7, 728.6, "10-14", "10-14", "Split from 10-4 along gray 200' rear line"),
    (1205.0, 895.0, "10-2", "10-2", "Includes rear triangle per Z-hook across gray 228.47' line"),
    (1237.7, 903.0, "10-3", "10-3", "West Etna Rd 200'x440.20' lot"),
    (1264.0, 878.4, "10-4", "10-4", "Split from 10-14 along gray 200' rear line"),
    (1291.1, 854.9, "10-5", "10-5", "West Etna Rd 225'x432.29' lot (dash-dot gray line ignored)"),
    (1323.8, 829.0, "10-6", "10-6", "West Etna Rd 204'x432.29' lot"),
    (1354.3, 809.4, "10-7", "10-7", "West Etna Rd 180'x432.29' lot"),
    (1381.9, 792.4, "10-8", "10-8", "West Etna Rd 180'x428.07' lot"),
    (1355.8, 944.7, "5", "5", "Missed by OCR; West Etna Rd south frontage"),
    (1539.5, 945.0, "5-1", "5-1", "Missed by OCR; Shaw Hill Rd west frontage"),
    (1474.7, 836.6, "5-2", "5-2", "West Etna Rd & Shaw Hill Rd"),
    (1356.8, 1129.8, "11", "11", "Missed by OCR; West Etna Rd south frontage"),
    (1128.6, 710.8, "48", "48", "Separated from 49-3/49-4"),
    (1267.1, 578.3, "49-2", "49-2", "Allen 2.33 ac (acct 723); map label 49-2"),
    (1212.7, 566.6, "49-3", "49-3", "Temp label; dissolved with 49-4 into 49-2 (Clark 4.07 ac acct 1065)"),
    (1199.3, 579.6, "49-4", "49-4", "Temp label; dissolved with 49-3 into 49-2 (Clark 4.07 ac acct 1065)"),
    (1188.1, 516.3, "50", "50", "Corner of Stage Rd & Bunker Rd"),
    (908.9, 676.0, "44-2", "44-2", "Missed by OCR; Bardon Hill Rd north frontage"),
    (628.3, 768.9, "57-4", "57-4", "Missed by OCR (rotated vertical)"),
    (660.6, 759.7, "57-2", "57-2", "Missed by OCR (rotated vertical)"),
    (1641.5, 707.9, "8", "8", "Tiny 0.08 ac triangle between 9, 6-1, and West Etna Rd"),
    (1673.3, 732.0, "6-1", "6-1", "West Etna Rd south frontage"),
    (1715.8, 713.1, "6", "6", "West Etna Rd south frontage"),
    (1620.0, 727.5, "9", "9", "West Etna Rd & Shaw Hill Rd corner"),
    (1570.0, 675.0, "10-13", "10-13", "Stage Rd south frontage"),
    (1620.0, 670.0, "10-13-1", "10-13-1", "Stage Rd / West Etna Rd wedge"),
    (1779.1, 1048.3, "80-5", "80-5", "OCR misread as 60-5"),
    (1605.3, 1149.3, "82-3", "82-3", "East of Shaw Hill Rd (440'x200')"),
    (1678.6, 1271.9, "82-1", "82-1", "East of Shaw Hill Rd (1261'x382')"),
    (1801.2, 1459.3, "2", "2", "Includes 'P/O MAP 7 LOT 2' extending into M05 amber overlap mask"),
    (1528.8, 1352.2, "3", "3", "West of Shaw Hill Rd"),
    (1515.3, 1419.4, "1", "1", "West of Shaw Hill Rd, north of M05 lot 15"),
    (1656.7, 903.3, "4", "4", "East of Shaw Hill Rd"),
    (246.5, 723.2, "59-2", "59-2", "West of lot 38, along Town of Plymouth line"),
    (184.4, 822.3, "37", "37", "Bardon Hill Rd / Plymouth line"),
    (382.5, 720.4, "38", "38", "Bardon Hill Rd strip (11.36 ac vs 11.6 ac)"),
    (422.9, 631.0, "39", "39", "Bardon Hill Rd strip (10.56 ac vs 10.5 ac)"),
    (462.6, 604.8, "40", "40", "Bardon Hill Rd strip"),
    (463.9, 809.1, "40-1", "40-1", "Temp label; dissolved into 40 (8.26+1.93=10.19 ac vs roll 10.18 ac)"),
    (646.6, 919.7, "17-6", "17-6", "In 2022 roll combined with 7-17-3 (4.70+9.43=14.13 vs 14.15 ac); split in 2026 roll as 7-17-6"),
    (657.8, 1245.1, "19", "19", "Valley Rd north frontage (22.0 ac roll)"),
    (699.4, 1294.3, "19-2", "19-2", "Temp label; dissolved into 19 (17.97+3.07=21.04 ac vs roll 22.0 ac)"),
    (666.9, 1443.2, "20", "20", "Temp label; dissolved into 20-1 per Z-hook (20 absent from 2022/2026 roll)"),
    (633.0, 1398.1, "20-1", "20-1", "Z-hook ties 20 & 20-1 (roll 7-20-1 = 7.93 ac)"),
    (698.0, 1539.0, "20-2", "20-2", "West Etna Rd back lot (1.18 ac vs 1.2 ac)"),
    (744.8, 1478.1, "20-7", "20-7", "OCR misread as 2-02 (2.16 ac vs 2.4 ac)"),
    (745.2, 1541.6, "20-6", "20-6", "West Etna Rd frontage"),
    (649.0, 1533.3, "20-8", "20-8", "West Etna Rd back lot"),
    (672.9, 1578.6, "20-9", "20-9", "OCR misread as 6-02"),
    (736.7, 1607.1, "20-3", "20-3", "West Etna Rd frontage (extended clip frame to y=1650)"),
    (830.2, 1169.8, "17-4", "17-4", "West Etna Rd north frontage"),
    (802.6, 1314.1, "18-5", "18-5", "West Etna Rd south frontage"),
    (1018.7, 1270.0, "18-2", "18-2", "West Etna Rd south frontage (2.98 ac exact)"),
    (976.8, 1255.6, "18-3", "18-3", "Missed by OCR (3.76 ac exact)"),
    (934.8, 1281.1, "18-10", "18-10", "West Etna Rd south frontage (6.25 vs 6.24 ac)"),
    (872.6, 1313.7, "18-4", "18-4", "West Etna Rd south frontage (7.91 ac exact)"),
    (1208.9, 179.6, "69-4", "69-4", "OCR misread as 89-4"),
    (1170.9, 360.1, "69-6", "69-6", "OCR misread as 64-6"),
    (250.0, 1058.1, "36", "36", "West of Curtis Rd (33.66 vs 35.0 ac)"),
    (251.8, 1149.0, "34", "34", "West of Curtis Rd (8.16 vs 8.1 ac)"),
    (252.2, 1217.8, "33", "33", "West of Curtis Rd (7.94 vs 8.1 ac)"),
    (252.6, 1247.0, "30", "30", "West of Curtis Rd (7.93 vs 8.3 ac)"),
    (252.9, 1308.4, "29", "29", "West of Curtis Rd (7.92 vs 8.1 ac)"),
    (251.2, 1395.4, "28", "28", "West of Curtis Rd (18.37 vs 19.4 ac)"),
    (250.9, 1487.3, "27", "27", "West of Curtis Rd (10.23 vs 10.3 ac)"),
    (252.0, 1545.4, "26", "26", "West of Curtis Rd (10.13 vs 10.0 ac)"),
    (308.5, 1585.6, "25", "25", "West of Curtis Rd / north of M05 lot 7"),
    (406.6, 1511.9, "24", "24", "East of Curtis Rd / west of Valley Rd"),
    (426.7, 1309.6, "31", "31", "East of Curtis Rd"),
    (546.8, 1320.3, "23-3", "23-3", "North of Valley Rd"),
    (490.9, 976.6, "35", "35", "South of Bardon Hill Rd"),
    (753.9, 1123.4, "17", "17", "West Etna Rd north frontage"),
]

# Lots where map has separate closed polygons that map to a single 2022 roll lot
DISSOLVE_MAP = {
    "64": "65",  # Z-hook ties 64 & 65 (roll 7-65 = 5.2 ac)
}
# Note: 49-3 & 49-4 are dissolved together and assigned lot_canon "49-2" as a separate
# parcel entry (Clark 4.07 ac acct 1065) alongside 49-2 (Allen 2.33 ac acct 723).


def _round_col(c):
    if not c or len(c) < 3:
        return None
    return tuple(round(float(x), 2) for x in c[:3])


def _is_saturated_mask(fill) -> bool:
    c = _round_col(fill)
    return c is not None and (max(c) - min(c)) >= 0.25


def _extract_segs_rot(items, rm: pymupdf.Matrix):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1] * rm, it[2] * rm
            if math.hypot(b.x - a.x, b.y - a.y) > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1] * rm, it[2] * rm, it[3] * rm, it[4] * rm]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif k == "re":
            r = it[1] * rm
            cs = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            cs = [(p.x, p.y) for p in (q.ul * rm, q.ur * rm, q.lr * rm, q.ll * rm)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
    return out


def _norm_lot(s: str) -> str:
    s = s.upper().strip().replace(" ", "").replace("—", "-").replace("–", "-").replace("_", "-")
    parts = []
    for p in s.split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _snap_dangles(ls_list: list[LineString], max_gap: float = 1.0) -> list[LineString]:
    n = union_all(ls_list, grid_size=0.05)
    nl = list(n.geoms) if hasattr(n, "geoms") else [n]
    deg = Counter()
    for l in nl:
        cs = list(l.coords)
        deg[(round(cs[0][0], 2), round(cs[0][1], 2))] += 1
        deg[(round(cs[-1][0], 2), round(cs[-1][1], 2))] += 1
    tree = STRtree(nl)
    bridges = []
    for i, l in enumerate(nl):
        cs = list(l.coords)
        for pt_xy in (cs[0], cs[-1]):
            if deg[(round(pt_xy[0], 2), round(pt_xy[1], 2))] != 1:
                continue
            p = Point(pt_xy)
            best_d, best_q = max_gap + 1.0, None
            for j in tree.query(p.buffer(max_gap)):
                j = int(j)
                if j == i:
                    continue
                d = nl[j].distance(p)
                if 0.001 < d < best_d:
                    best_d = d
                    best_q = nearest_points(p, nl[j])[1]
            if best_q is not None:
                bridges.append(LineString([p, best_q]))
    return nl + bridges


def _ocr_labels(lbl_canvas: np.ndarray) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    img_bgr = cv2.cvtColor(lbl_canvas, cv2.COLOR_GRAY2BGR)
    res, _ = ocr(img_bgr, use_det=True, use_cls=False, use_rec=True)
    out = []
    for item in (res or []):
        if not item or len(item) < 3:
            continue
        box_pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
        if not txt or score < 0.45:
            continue
        if "P/O" in txt.upper() or "MAP" in txt.upper():
            continue
        xs = [float(p[0]) for p in box_pts]
        ys = [float(p[1]) for p in box_pts]
        t_clean = (
            txt.replace(" ", "").replace("O", "0").replace("o", "0")
            .replace("l", "1").replace("I", "1").replace("—", "-").replace("–", "-")
            .strip(",;: ")
        )
        m = LOT_OCR_RE.match(t_clean)
        if m:
            out.append({
                "text": txt,
                "lot_canon": _norm_lot(m.group(1)),
                "score": round(score, 3),
                "cx": sum(xs) / len(xs),
                "cy": sum(ys) / len(ys),
            })
    return out


def _extend_line_to_boundary(p0, p1, poly: Polygon) -> LineString | None:
    """Extend segment (p0->p1) until it cleanly spans across `poly`."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ext = LineString([(p0[0] - 2.0 * dx, p0[1] - 2.0 * dy), (p1[0] + 2.0 * dx, p1[1] + 2.0 * dy)])
    inter = ext.intersection(poly)
    if inter.is_empty:
        return None
    segs = [g for g in (inter.geoms if hasattr(inter, "geoms") else [inter]) if isinstance(g, LineString)]
    if not segs:
        return None
    # Pick segment closest to midpoint of original dash-dot line
    mid = Point((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
    return min(segs, key=lambda s: s.distance(mid))


def _poly_to_rings(geom):
    rings_list = []
    polys = [geom] if isinstance(geom, Polygon) else [g for g in geom.geoms if isinstance(g, Polygon)]
    # Return list of rings for the largest polygon (or all rings? schema is single rings list [[[x,y],...]], holes)
    # Callers emitting MultiPolygon should emit separate features or pick single Polygon; here we keep Polygon!
    polys.sort(key=lambda g: -g.area)
    p = polys[0]
    rings_list.append([[round(x, 2), round(y, 2)] for x, y in p.exterior.coords])
    for h in p.interiors:
        rings_list.append([[round(x, 2), round(y, 2)] for x, y in h.coords])
    return rings_list


def build_verified():
    C.ensure_dirs()
    tf = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))[SHEET]
    pt2_to_ac = (tf["scale"] ** 2) / 4046.8564224
    exp7 = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))["lots"]
    roll26 = json.load(open(C.TAX_ROLL_2026_JSON))["records"]
    m7_26 = {r["parcelid"]: r for r in roll26 if (r.get("map_lot") or {}).get("map_num") == MAP_NUM}

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1_nom = C.FRAME_RECT_PT
    fy1 = 1650.0  # Extend south past neatline to keep full 20-3, 20-9, and 25 boundaries
    frame = box(fx0, fy0, fx1, fy1)
    W, H = int(math.ceil(pg.rect.width)), int(math.ceil(pg.rect.height))

    mask_canvas = np.zeros((H, W), dtype=np.uint8)
    lbl_canvas = np.full((H, W), 255, dtype=np.uint8)
    long_ls: list[LineString] = []
    colored_ls: list[LineString] = []
    short_cands = []

    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
            continue
        col = _round_col(d.get("color"))
        fill = _round_col(d.get("fill"))
        w = round(d.get("width") or 0, 2)
        segs = _extract_segs_rot(d.get("items") or [], rm)
        if not segs:
            continue
        if fill is not None and _is_saturated_mask(fill):
            pts = np.array([[s[0][0], s[0][1]] for s in segs] + [[segs[-1][1][0], segs[-1][1][1]]], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask_canvas, [pts], 255)
            continue
        if fill is not None:
            continue
        diag = math.hypot(r.width, r.height)
        if col in PARCEL_COLORS:
            for a, b in segs:
                colored_ls.append(LineString([a, b]))
        elif col == (0.0, 0.0, 0.0) and w == 1.02:
            if diag >= 25.0:
                for a, b in segs:
                    long_ls.append(LineString([a, b]))
            else:
                for a, b in segs:
                    cv2.line(lbl_canvas, (int(round(a[0])), int(round(a[1]))),
                             (int(round(b[0])), int(round(b[1]))), 0, 2)
                if len(segs) <= 6:
                    short_cands.append((diag, len(segs), r, segs))

    # Recover short black w=1.02 structural boundary segments:
    # - Any short polyline (<=6 segs) whose both endpoints touch long_ls (<1.0 pt)
    # - Lot 8 tiny triangle closing segments at (1635..1646, 697..713)
    # - Lot 72 Bunker/Stage corner segment at (1221, 501)->(1237.6, 509.4)
    u_long = union_all(long_ls + [frame.exterior])
    all_ls = list(long_ls) + list(colored_ls)
    kept_short = 0
    for diag, n, r, segs in short_cands:
        cx, cy = (r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0
        d0 = u_long.distance(Point(segs[0][0]))
        d1 = u_long.distance(Point(segs[-1][1]))
        is_both = (d0 < 1.0 and d1 < 1.0)
        is_lot8 = (1630.0 < cx < 1650.0 and 695.0 < cy < 715.0 and n <= 2)
        is_lot72 = (1220.0 <= cx <= 1238.0 and 500.0 <= cy <= 510.0 and n == 1)
        if is_both or is_lot8 or is_lot72:
            for a, b in segs:
                all_ls.append(LineString([a, b]))
            kept_short += 1

    # Add solid gray w=1.5 rear boundary separating 10-4 from 10-14 (200' rear line)
    all_ls.append(LineString([(1254.48, 833.58), (1228.20, 858.18)]))
    # Close lot 72's 5.95 pt Bunker Rd / Stage Rd frontage gap
    all_ls.append(LineString([(1215.60, 498.72), (1221.00, 501.18)]))

    # Clip to frame, snap <= 1.0 pt gaps (now keyed to 0.01 pt so 0.05 pt corner misses close!), polygonize
    clipped = []
    for ls in all_ls:
        inter = ls.intersection(frame.buffer(0.05))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame.exterior)
    snapped = _snap_dangles(clipped, max_gap=1.0)
    faces = list(polygonize(union_all(snapped, grid_size=0.05)))

    # Filter masks (keep P/O MAP 7 LOT 2 containing (1800, 1450)), tiny slivers, road corridor, town margins
    kept_polys: list[Polygon] = []
    dropped_mask = 0
    dropped_other = 0
    pt_lot2_white = Point(1800.0, 1450.0)
    for f in faces:
        if f.is_empty or not isinstance(f, Polygon):
            continue
        ac = f.area * pt2_to_ac
        if ac < 0.02:
            dropped_other += 1
            continue
        # Drop huge road corridor (>100 vertices or >135 ac) or outer town margins
        if ac > 135.0 or len(f.exterior.coords) > 100:
            dropped_other += 1
            continue
        # Drop tiny 0.217 ac unlabeled seam notch at east edge of lot 82 / peach mask
        rp = f.representative_point()
        if ac < 0.30 and 2035.0 < rp.x < 2052.0 and 745.0 < rp.y < 780.0:
            dropped_mask += 1
            continue
        # Drop curvy road ROW north of 78/79-1/79 and south of 83 (~8.34 ac)
        if 7.5 < ac < 9.5 and 1780.0 < rp.x < 1850.0 and 130.0 < rp.y < 175.0:
            dropped_other += 1
            continue
        if not f.contains(pt_lot2_white):
            b0, b1, b2, b3 = [int(round(v)) for v in f.bounds]
            b0, b1 = max(0, b0), max(0, b1)
            b2, b3 = min(W, b2 + 1), min(H, b3 + 1)
            if b2 > b0 and b3 > b1:
                sub = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
                pts = np.array([[x - b0, y - b1] for x, y in f.exterior.coords], dtype=np.int32)
                cv2.fillPoly(sub, [pts], 255)
                tot = int(np.count_nonzero(sub))
                if tot > 0 and (np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub) / tot) >= 0.55:
                    dropped_mask += 1
                    continue
        kept_polys.append(f)

    # OCR match + verified overrides
    ocr_lbls = _ocr_labels(lbl_canvas)
    tree = STRtree(kept_polys)
    ocr_by_idx: dict[int, list[dict]] = defaultdict(list)
    for lbl in ocr_lbls:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if kept_polys[int(i)].contains(pt)]
        if cands:
            best = min(cands, key=lambda i: kept_polys[i].area)
            ocr_by_idx[best].append(lbl)

    override_by_idx: dict[int, tuple[str, str, str]] = {}
    for ox, oy, lc, lr, note in POINT_LABEL_OVERRIDES:
        pt = Point(ox, oy)
        cands = [int(i) for i in tree.query(pt) if kept_polys[int(i)].contains(pt)]
        if not cands:
            print(f"WARNING: override ({ox},{oy})->{lc} missed all polygons!")
            continue
        best = min(cands, key=lambda i: kept_polys[i].area)
        override_by_idx[best] = (lc, lr, note)

    # Assemble raw parcel records
    records = []
    for i, poly in enumerate(kept_polys):
        if i in override_by_idx:
            lc, lr, note = override_by_idx[i]
        elif ocr_by_idx[i]:
            lls = sorted(ocr_by_idx[i], key=lambda l: -l["score"])
            lc, lr, note = lls[0]["lot_canon"], lls[0]["text"], ""
        else:
            lc, lr, note = None, None, "unlabeled"
        records.append({"poly": poly, "lot_canon": lc, "lot_raw": lr, "note": note})

    # Dissolve verified combined map lots:
    # - 64+65 -> 65 (Z-hook; roll 7-65 = 5.2 ac)
    # - 40+40-1 -> 40 (8.26+1.93=10.19 ac vs roll 7-40 = 10.18 ac; 40-1 absent from 2022/2026 roll)
    # - 19+19-2 -> 19 (17.97+3.07=21.04 ac vs roll 7-19 = 22.0 ac; 19-2 absent from 2022/2026 roll)
    # - 20+20-1 -> 20-1 (Z-hook H5; 20 absent from 2022/2026 roll)
    # - 49-3+49-4 -> second 49-2 parcel (4.08 ac vs 7-49-2 acct 1065 Clark 4.07 ac)
    by_temp = defaultdict(list)
    normals = []
    for rec in records:
        lc = rec["lot_canon"]
        if lc in ("64", "65"):
            by_temp["65"].append(rec)
        elif lc in ("40", "40-1"):
            by_temp["40"].append(rec)
        elif lc in ("19", "19-2"):
            by_temp["19"].append(rec)
        elif lc in ("20", "20-1"):
            by_temp["20-1"].append(rec)
        elif lc in ("49-3", "49-4"):
            by_temp["49-3+49-4"].append(rec)
        else:
            normals.append(rec)

    final_records = list(normals)
    dissolve_specs = [
        ("65", "65", "65", "Combined map lots 64 & 65 per Z-hook (roll 7-65 = 5.2 ac; 64 absent from roll)"),
        ("40", "40", "40", "Combined map lots 40 & 40-1 (10.19 ac vs roll 7-40 = 10.18 ac; 40-1 absent from 2022/2026 roll)"),
        ("19", "19", "19", "Combined map lots 19 & 19-2 (21.04 ac vs roll 7-19 = 22.0 ac; 19-2 absent from 2022/2026 roll)"),
        ("20-1", "20-1", "20-1", "Combined map lots 20 & 20-1 per Z-hook (roll 7-20-1 = 7.93 ac; 20 absent from 2022/2026 roll)"),
        ("49-3+49-4", "49-2", "49-3/49-4", "Combined map lots 49-3 & 49-4 = 4.08 ac (matches 7-49-2 acct 1065 Clark 4.07 ac; 49-3/49-4 absent from roll)"),
    ]
    for grp_key, out_lc, out_raw, note in dissolve_specs:
        if by_temp[grp_key]:
            ug = G.clean_polygonal(unary_union([r["poly"] for r in by_temp[grp_key]]))
            final_records.append({
                "poly": ug,
                "lot_canon": out_lc,
                "lot_raw": out_raw,
                "note": note,
            })

    # Sort deterministically for clean diffs
    def _sort_key(r):
        lc = r["lot_canon"] or "ZZZ"
        return (0 if r["lot_canon"] else 1, [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", lc)])

    final_records.sort(key=_sort_key)

    parcels_out = []
    for r in final_records:
        poly = r["poly"]
        assert poly.is_valid and isinstance(poly, Polygon), f"Invalid/non-Polygon for {r['lot_canon']}"
        rings = _poly_to_rings(poly)
        parcels_out.append({
            "lot_canon": r["lot_canon"],
            "lot_raw": r["lot_raw"],
            "map_acres": None,
            "is_partial": False,
            "note": r["note"],
            "rings": rings,
        })

    # Verify zero interior overlaps among output polygons
    out_polys = [r["poly"] for r in final_records]
    otree = STRtree(out_polys)
    overlap_pairs = 0
    for i, pi in enumerate(out_polys):
        for j in otree.query(pi):
            j = int(j)
            if j <= i:
                continue
            ov_a = pi.intersection(out_polys[j]).area * pt2_to_ac
            if ov_a > 0.005:
                overlap_pairs += 1
                print(f"WARNING overlap {ov_a:.4f} ac: {final_records[i]['lot_canon']} vs {final_records[j]['lot_canon']}")
    print(f"Geometry check: valid={len(out_polys)}/{len(out_polys)} overlaps>0.005ac={overlap_pairs}")

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "sheet": SHEET,
                "map_num": MAP_NUM,
                "map_code": MAP_CODE,
                "parcels": parcels_out,
            },
            f,
            indent=1,
        )

    # Render QA overlay
    qsc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    ov = img.copy()
    for r in final_records:
        lc = r["lot_canon"]
        in22 = bool(lc and lc in exp7)
        in26 = bool(lc and f"{MAP_NUM}-{lc}" in m7_26)
        col = (110, 215, 110) if in22 else ((60, 215, 255) if in26 else (80, 175, 255) if lc else (110, 110, 240))
        pts = np.array([[x * qsc, y * qsc] for x, y in r["rings"][0]] if "rings" in r else [[x * qsc, y * qsc] for x, y in r["poly"].exterior.coords], dtype=np.int32)
        cv2.fillPoly(ov, [pts], col)
        for h in r["poly"].interiors:
            hpts = np.array([[x * qsc, y * qsc] for x, y in h.coords], dtype=np.int32)
            cv2.fillPoly(ov, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (170, 50, 0), 1)
    blended = cv2.addWeighted(ov, 0.30, img, 0.70, 0)
    for r in final_records:
        rp = r["poly"].representative_point()
        lc = r["lot_canon"] or "?"
        cv2.putText(blended, lc, (int(rp.x * qsc) - 10, int(rp.y * qsc) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 160), 1, cv2.LINE_AA)
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, blended)

    # Full diagnostics: matched roll, missing roll, duplicates, area ratios
    by_lot_ac = defaultdict(float)
    by_lot_cnt = Counter()
    for r in final_records:
        if r["lot_canon"]:
            by_lot_ac[r["lot_canon"]] += r["poly"].area * pt2_to_ac
            by_lot_cnt[r["lot_canon"]] += 1

    matched_lots = sorted(set(by_lot_cnt.keys()) & set(exp7.keys()))
    missing_lots = sorted(set(exp7.keys()) - set(by_lot_cnt.keys()))
    extra_lots = sorted(set(by_lot_cnt.keys()) - set(exp7.keys()))
    dup_lots = {k: v for k, v in sorted(by_lot_cnt.items()) if v > 1}
    unlabeled = [r for r in final_records if not r["lot_canon"]]

    print(f"=== {SHEET} VERIFIED SUMMARY ===")
    print(f"short_segs_kept={kept_short} mask_drop={dropped_mask} other_drop={dropped_other}")
    print(f"parcels={len(final_records)} labeled={len(final_records)-len(unlabeled)} unlabeled={len(unlabeled)}")
    print(f"roll22_matched={len(matched_lots)}/{len(exp7)} extra_labels={extra_lots} dup_labels={dup_lots}")
    print(f"\nMissing from 2022 roll ({len(missing_lots)}):")
    for k in missing_lots:
        print(f"  {k:10s}: {exp7[k]}")
    print(f"\nExtra labels not in 2022 roll ({len(extra_lots)}):")
    for k in extra_lots:
        r26 = m7_26.get(f"{MAP_NUM}-{k}")
        print(f"  {k:10s}: calc={by_lot_ac[k]:6.2f} ac  2026={('ac='+str(r26['taxacres'])+' '+r26['owner'][:28]) if r26 else 'NOT IN 2026'}")
    print(f"\nUnlabeled faces ({len(unlabeled)}):")
    for r in unlabeled:
        rp = r["poly"].representative_point()
        print(f"  ac={r['poly'].area*pt2_to_ac:6.3f} rp=({rp.x:6.1f},{rp.y:6.1f})")

    outliers = []
    for k in matched_lots:
        tac = sum(x["taxacres"] or 0.0 for x in exp7[k])
        cac = by_lot_ac[k]
        if tac > 0:
            ratio = cac / tac
            if ratio < 0.80 or ratio > 1.25:
                outliers.append((ratio, k, cac, tac))
    print(f"\nArea-ratio outliers (<0.80 or >1.25, n={len(outliers)}):")
    for ratio, k, cac, tac in sorted(outliers):
        print(f"  7-{k:9s}: calc={cac:7.2f} tax={tac:7.2f} ratio={ratio:.2f}")
    print(f"\nWrote {out_path} and {qa_path}")


if __name__ == "__main__":
    build_verified()
