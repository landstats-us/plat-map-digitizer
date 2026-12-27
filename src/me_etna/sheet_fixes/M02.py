"""Reproducible verification and geometry fix script for Etna, ME Tax Map M02
(Map-2-2022.pdf, Perry Land Surveying, June 17, 2022).

Reconstructs every active parcel polygon directly from pure PDF vector linework:
- Recovers 4 short (<25 pt) black w=1.02 parcel edges misclassified as text
  (lot 3 south edge, lot 30-3 west edge, lot 30-3/31 divider, lot 30-2/30 road edge).
- Excludes 6 black w=1.02 Z-hook arrows (n=2, diag~37 pt) so no triangular holes remain.
- Fixes 0.06 pt dangle rounding bug so lot 59-6/59-3 and lots 36-1/36-2/37-1 node cleanly.
- Bridges Burke Lane's terminus into lot 57 so lots 56 and 57 separate cleanly from road ROW.
- Includes the cyan NE MAP 4 | MAP 2 line so lot 47-1 and P/O MAP 4 LOT 25 trim cleanly.
- Splits lot 27 (② + ③ = 1.837 ac vs 1.84 ac taxacres) from the 53-ft unlabeled strip east of ③
  using the exact gray w=1.5 drafting line at x=1298.46..1296.96.
- Dissolves Z-hooked / stream-split lots: 19-2 (4 faces), 23 (2 faces), and 21-8 (2 faces).
- Assigns every polygon its visually verified label, excluding neighbor masks (salmon=M01,
  olive=M03, cyan=M04), road ROWs, outer-town Town of Carmel faces, and slivers.

Outputs:
- data/etna/work/M02.verified.json
- qa/etna/M02_verified.png
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, union_all
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, polygonize, split, unary_union

SHEET = "M02"
MAP_NUM = "2"
MAP_CODE = "02"

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))
PDF_PATH = os.path.join(REPO_ROOT, "data", "etna", "pdfs", "Map-2-2022.pdf")
WORK_DIR = os.path.join(REPO_ROOT, "data", "etna", "work")
QA_DIR = os.path.join(REPO_ROOT, "qa", "etna")
EXPECTED_PATH = os.path.join(WORK_DIR, "M02.expected_roll.json")
TRANSFORMS_PATH = os.path.join(WORK_DIR, "transforms.json")
OUT_JSON = os.path.join(WORK_DIR, "M02.verified.json")
OUT_PNG = os.path.join(QA_DIR, "M02_verified.png")

FRAME_RECT_PT = (54.9, 28.02, 2344.08, 1613.64)
PARCEL_COLORS = {
    (0.29, 0.58, 0.44),  # teal (M01 seam)
    (0.72, 0.00, 0.54),
    (0.00, 0.18, 0.72),
}

# Exact bboxes of the 6 n=2, diag~37 pt black w=1.02 Z-hook arrows on Map-2-2022.pdf
Z_HOOK_BBOXES = [
    (249.8, 1311.6, 267.5, 1344.2),   # lot 19-2 <-> 19-3
    (342.5, 1378.6, 370.4, 1403.0),   # lot 19-1 <-> 19-3
    (199.1, 1432.9, 228.5, 1455.5),   # west strip (x=175..216) <-> 19-3
    (126.8, 1293.7, 140.8, 1328.0),   # inside M01 salmon mask (19-1-2 <-> 19-1)
    (59.5, 1025.1, 84.3, 1052.6),     # inside M01 salmon mask (18-2)
    (1029.5, 1119.0, 1054.4, 1146.5), # lot 23 <-> east face
]

# Visually verified anchor points (upright PDF pt) -> assignment spec.
# Multiple anchors sharing the same (lot_canon, target_map_num) are dissolved into one parcel.
ANCHORS = [
    # --- Northern tier (north of Hibbard Ln / east across Dixmont Rd) ---
    (1208.8, 104.3, "42", "42", None, False, ""),
    (1419.6, 134.2, "43", "43", None, False, ""),
    (1483.6, 65.0, "44", "44", None, False, ""),
    (1633.2, 62.7, "47", "47", None, False, ""),
    (1859.1, 79.8, "47-1", "47-1", None, False, "Trimmed at NE cyan MAP 4 | MAP 2 matchline"),
    (1826.7, 172.6, "48", "48", None, False, ""),
    (1641.9, 247.6, "49", "49", None, False, "OCR misread as 43 in raw_polys"),
    (1898.0, 344.8, "50", "50", None, False, ""),
    (
        2144.9, 136.1, "25", "P/O MAP 4 LOT 25", "4", True,
        "Cross-sheet partial of Map 4 Lot 25 (4-25, 103.0 ac); trimmed at cyan MAP 4 | MAP 2 line",
    ),

    # --- NW block (south of Hibbard Ln, west of Dixmont Rd) ---
    (800.8, 408.8, "41", "41", None, False, ""),
    (1062.2, 341.8, "40", "40", None, False, ""),
    (1424.5, 249.0, "39", "39", None, False, ""),
    (1353.3, 322.5, "36-1", "36-1", None, False, "OCR misread as 38-1 in raw_polys"),
    (1349.5, 376.9, "36-2", "36-2", None, False, "OCR misread as 38-2 in raw_polys"),
    (1453.5, 334.2, "38", "38", None, False, ""),
    (1428.4, 385.8, "37-1", "37-1", None, False, "OCR misread as 1-25 in raw_polys"),
    (1480.4, 398.7, "37", "37", None, False, ""),
    (1392.4, 438.3, "36", "36", None, False, ""),
    (1373.5, 499.0, "35", "35", None, False, ""),
    (1442.8, 498.6, "34-1", "34-1", None, False, ""),
    (1384.1, 543.3, "34", "34", None, False, ""),
    (1375.2, 630.5, "33", "33", None, False, ""),
    (1275.6, 644.2, "32", "32", None, False, ""),
    (1230.4, 526.6, "30-5", "30-5", None, False, ""),
    (1112.2, 560.8, "30-4", "30-4", None, False, ""),

    # --- East of Dixmont Rd, north of Burke Ln ---
    (1554.7, 424.6, "51", "51", None, False, ""),
    (
        1544.7, 457.8, "51-1", "51-1", None, False,
        "2022 roll lists parcelid 2-051.1 / map_lot_raw 002-051.1 (acct 995, 2.4 ac, KURRY); merged into 2-51 (5.0 ac) in 2026 roll",
    ),
    (1556.2, 526.8, "52", "52", None, False, ""),
    (1679.2, 498.6, "53", "53", None, False, ""),
    (1789.2, 537.2, "54-1", "54-1", None, False, ""),
    (
        2028.7, 578.5, "54", "54", None, False,
        "Single closed polygon east of 54-1 (60.14 ac vs 41.12 ac roll taxacres; genuine map-vs-roll discrepancy)",
    ),
    (1939.6, 691.2, "55", "55", None, False, ""),

    # --- Burke Ln subdivision (58-1..58-9) ---
    (1491.6, 687.0, "58-1", "58-1", None, False, ""),
    (1489.8, 646.3, "58-2", "58-2", None, False, ""),
    (1495.7, 606.3, "58-3", "58-3", None, False, ""),
    (1577.0, 641.8, "58-4", "58-4", None, False, ""),
    (1643.3, 647.1, "58-5", "58-5", None, False, ""),
    (1688.7, 648.9, "58-6", "58-6", None, False, ""),
    (1734.2, 650.7, "58-7", "58-7", None, False, "OCR concatenated 58-5..58-8 in raw_polys"),
    (1779.5, 653.0, "58-8", "58-8", None, False, ""),
    (1844.5, 661.5, "58-9", "58-9", None, False, ""),

    # --- Center west of Dixmont Rd (30, 30-1..30-3, 31) ---
    (1366.6, 716.2, "30-3", "30-3", None, False, "Recovered using short (<25 pt) west edge & 30-3/31 divider"),
    (1411.6, 717.0, "31", "31", None, False, "Recovered using short (<25 pt) 30-3/31 divider (0.22 ac vs 0.34 ac roll)"),
    (1369.1, 743.9, "30-1", "30-1", None, False, "Map area 2.41 ac vs 3.4 ac roll (with 30-3 = 3.31 ac; same owner Randall)"),
    (1361.9, 774.6, "30-2", "30-2", None, False, ""),
    (1228.8, 828.3, "30", "30", None, False, "Recovered using short (<25 pt) road edge east of 30-2"),

    # --- Center east of Dixmont Rd (59-*, 56, 57) ---
    (1458.4, 721.6, "59-1", "59-1", None, False, "OCR misread as 591 in raw_polys"),
    (1512.7, 723.2, "59-2", "59-2", None, False, "OCR misread as 30-2 in raw_polys"),
    (1660.5, 769.2, "59-5", "59-5", None, False, "OCR misread as 50-5 in raw_polys"),
    (1427.7, 856.6, "59", "59", None, False, ""),
    (1485.0, 865.0, "59-6", "59-6", None, False, "Split from raw_polys id=15 along w=1.02 line at y=906.5 (OCR misread 9-69)"),
    (1445.0, 925.0, "59-3", "59-3", None, False, "Split from raw_polys id=15 along w=1.02 line at y=906.5"),
    (1662.9, 886.9, "59-4", "59-4", None, False, "Includes dashed gray interior line (27.59 ac vs 27.0 ac roll)"),
    (1900.0, 830.0, "57", "57", None, False, "Recovered by bridging Burke Ln mouth (1915.26,723.54)-(1921.02,725.64)-(1923.66,720.48)"),
    (2071.4, 830.4, "56", "56", None, False, "Recovered by bridging 5.79 pt gap at (1921.02,725.64)-(1923.66,720.48)"),

    # --- North of Marcho Rd / east of Dixmont Rd (60..62, 66-1, 66) ---
    (1502.3, 1063.4, "60", "60", None, False, ""),
    (1727.0, 1067.0, "61", "61", None, False, ""),
    (1898.2, 1073.1, "62", "62", None, False, ""),
    (2000.3, 1066.0, "66-1", "66-1", None, False, ""),
    (2108.9, 1073.9, "66", "66", None, False, "Trimmed at Town of Carmel line (0.16 ac east sliver dropped)"),

    # --- South of Marcho Rd / east of Dixmont Rd (6..8, 6-1, 6-2, 2, 5, 63..65, 67) ---
    (1404.8, 1202.8, "8", "8", None, False, ""),
    (1404.1, 1226.6, "7", "7", None, False, ""),
    (1402.4, 1276.5, "6-1", "6-1", None, False, ""),
    (1501.6, 1217.0, "6-2", "6-2", None, False, ""),
    (1527.3, 1259.1, "6", "6", None, False, ""),
    (1600.0, 1404.4, "5", "5", None, False, ""),
    (1484.0, 1549.8, "2", "2", None, False, ""),
    (1840.2, 1409.7, "63", "63", None, False, ""),
    (1992.1, 1412.1, "64", "64", None, False, ""),
    (2072.9, 1413.3, "65", "65", None, False, ""),
    (2132.7, 1414.2, "67", "67", None, False, ""),

    # --- South of Old County Rd / west of Dixmont Rd (1, 3, 4*, 9..19-4) ---
    (1343.8, 1207.4, "9", "9", None, False, ""),
    (1298.6, 1203.9, "11-1", "11-1", None, False, ""),
    (1233.1, 1201.2, "11", "11", None, False, ""),
    (1325.8, 1239.7, "10-1", "10-1", None, False, ""),
    (1265.7, 1301.4, "10", "10", None, False, ""),
    (1135.9, 1274.8, "12", "12", None, False, ""),
    (1266.0, 1397.3, "4", "4", None, False, ""),
    (1174.5, 1437.0, "4-1", "4-1", None, False, ""),
    (1324.7, 1456.0, "4-1-1", "4-1-1", None, False, ""),
    (1339.7, 1507.7, "3", "3", None, False, "Recovered using short (23.76 pt / 132') south edge"),
    (1146.6, 1548.7, "1", "1", None, False, ""),
    (1035.1, 1230.8, "13-1", "13-1", None, False, ""),
    (986.7, 1204.5, "14", "14", None, False, ""),
    (912.5, 1236.5, "14-1", "14-1", None, False, ""),
    (917.8, 1423.3, "13", "13", None, False, ""),
    (
        727.6, 1378.8, "15", "15", None, False,
        "Single closed polygon (40.78 ac vs 63.0 ac roll taxacres; likely retains historic pre-split acreage of 14/14-1)",
    ),
    (685.6, 1188.8, "16", "16", None, False, ""),
    (554.1, 1505.0, "17", "17", None, False, ""),
    (
        559.4, 1283.6, "18", "18", None, False,
        "2022 roll also lists 2-18-2 (acct 1092, 2.0 ac, 342 Old County Rd, PAYNE), not drafted on Map-2-2022.pdf",
    ),
    (531.3, 1174.7, "18-1", "18-1", None, False, ""),
    (386.5, 1263.1, "19", "19", None, False, ""),
    (285.0, 1173.4, "19-4", "19-4", None, False, ""),
    # Lot 19-2: 4 faces joined by 3 Z-hooks (19-2, 19-3, 19-1, and west strip east of MAP 1 | MAP 2)
    (256.6, 1250.1, "19-2", "19-2", None, False, "Combined via Z-hooks: 19-2 + 19-3 + 19-1 + west strip (x=175..216) = 64.03 ac vs 63.23 ac roll"),
    (326.0, 1482.6, "19-2", "19-3", None, False, ""),
    (384.3, 1382.8, "19-2", "19-1", None, False, ""),
    (196.8, 1425.5, "19-2", "19-2 (west strip)", None, False, ""),

    # --- North of Old County Rd (20, 21*, 22, 23, 25..29) ---
    (723.8, 778.3, "21", "21", None, False, "Map area 280.08 ac vs 344.0 ac roll (roll retains pre-split acreage of 21-* lots ~64 ac)"),
    (365.1, 1022.1, "21-1", "21-1", None, False, ""),
    (410.7, 1058.8, "21-7", "21-7", None, False, ""),
    (491.8, 1044.3, "21-2", "21-2", None, False, ""),
    (561.5, 1046.7, "21-3", "21-3", None, False, "OCR concatenated 21-3 21-4 in raw_polys"),
    (597.5, 1047.9, "21-4", "21-4", None, False, ""),
    (664.9, 1117.8, "20", "20", None, False, ""),
    (737.9, 1137.4, "21-6", "21-6", None, False, "Vertical label missed by OCR in raw_polys"),
    (887.1, 1139.5, "22", "22", None, False, ""),
    # Lot 23: 2 faces joined by Z-hook across x=1043.2
    (1014.2, 1136.1, "23", "23", None, False, "Combined via Z-hook with face east to 21-8 line (6.15 ac vs 8.6 ac roll; deed may include wetland north of stream line)"),
    (1090.1, 1135.6, "23", "23 (Z-hook east)", None, False, ""),
    # Lot 21-8: north + south of black drainage/stream line (west line continues straight to lot 25)
    (1228.2, 1020.4, "21-8", "21-8", None, False, "Combined north + south of interior black drainage line (22.15 ac vs 20.0 ac roll)"),
    (1239.1, 1115.2, "21-8", "21-8 (south of drainage)", None, False, ""),
    (1149.5, 1145.3, "25", "25", None, False, ""),
    (1194.3, 1151.7, "26", "26", None, False, ""),
    # Split lot 27 block along gray w=1.5 line at x=1298.46..1296.96
    (1260.0, 1155.0, "27", "27", None, False, "Lots ②+③ split from east 53-ft strip along gray w=1.5 line (1.84 ac vs 1.84 ac roll)"),
    (1302.4, 1156.0, None, None, None, False, "53-ft unlabeled strip between lot 27 east gray line and lot 28; possible access ROW or remnant"),
    (1337.3, 1129.5, "28", "28", None, False, ""),
    (1340.3, 1010.7, "29", "29", None, False, ""),
]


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


def _is_z_hook(r, n_items: int) -> bool:
    if n_items != 2:
        return False
    for bx0, by0, bx1, by1 in Z_HOOK_BBOXES:
        if abs(r.x0 - bx0) < 2.0 and abs(r.y0 - by0) < 2.0 and abs(r.x1 - bx1) < 2.0 and abs(r.y1 - by1) < 2.0:
            return True
    return False


def _snap_dangles(ls_list: list[LineString], max_gap: float = 2.0) -> list[LineString]:
    deg = Counter()
    for l in ls_list:
        cs = list(l.coords)
        deg[(round(cs[0][0], 2), round(cs[0][1], 2))] += 1
        deg[(round(cs[-1][0], 2), round(cs[-1][1], 2))] += 1
    tree = STRtree(ls_list)
    bridges = []
    for i, l in enumerate(ls_list):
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
                d = ls_list[j].distance(p)
                if 0.001 < d < best_d:
                    best_d = d
                    best_q = nearest_points(p, ls_list[j])[1]
            if best_q is not None:
                bridges.append(LineString([p, best_q]))
    return ls_list + bridges


def _clean_ring(ring):
    out = []
    for x, y in ring:
        pt = [round(float(x), 2), round(float(y), 2)]
        if not out or pt != out[-1]:
            out.append(pt)
    if len(out) >= 2 and out[0] != out[-1]:
        out.append(list(out[0]))
    return out


def _poly_to_rings(geom):
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = sorted(geom.geoms, key=lambda g: -g.area)
    else:
        polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    # M02 schema stores rings=[ext, hole1, ...] per parcel; all dissolved lots are single contiguous Polygons.
    assert len(polys) == 1, f"Expected single contiguous Polygon, got {len(polys)} parts"
    p = polys[0]
    rings = [_clean_ring(p.exterior.coords)]
    for h in p.interiors:
        rings.append(_clean_ring(h.coords))
    return rings


def build_faces(pg: pymupdf.Page, ac_factor: float):
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = FRAME_RECT_PT
    frame = box(fx0, fy0, fx1, fy1)

    parcel_lines: list[LineString] = []
    mask_canvas = np.zeros((int(pg.rect.height), int(pg.rect.width)), dtype=np.uint8)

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
                parcel_lines.append(LineString([a, b]))
        elif col == (0.0, 0.0, 0.0) and w == 1.02:
            if diag >= 25.0:
                if _is_z_hook(r, len(d["items"])):
                    continue
                for a, b in segs:
                    parcel_lines.append(LineString([a, b]))
            elif r.x0 < 2250 and len(segs) == 1:
                L = math.hypot(segs[0][1][0] - segs[0][0][0], segs[0][1][1] - segs[0][0][1])
                # L >= 17.8 recovers lot 3 south (23.76), 30-3/31 (17.87), 30-3 west (17.99), 30-2/30 (24.58)
                # while excluding '/' in "P/O MAP 4" (17.62).
                if L >= 17.8:
                    parcel_lines.append(LineString(segs[0]))
        elif col == (0.0, 0.54, 0.72) and r.x1 > 1500 and r.y0 < 50:
            # Cyan NE MAP 4 | MAP 2 matchline trims lot 47-1 and P/O MAP 4 LOT 25 cleanly.
            for a, b in segs:
                parcel_lines.append(LineString([a, b]))

    # Close Burke Lane terminus into lot 57 and 56/57 corner gap
    parcel_lines.append(LineString([(1921.02, 725.64), (1923.66, 720.48)]))
    parcel_lines.append(LineString([(1915.26, 723.54), (1921.02, 725.64)]))

    clipped: list[LineString] = []
    for ls in parcel_lines:
        inter = ls.intersection(frame.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame.exterior)

    noded = union_all(_snap_dangles(clipped, max_gap=2.0), grid_size=0.02)
    raw_faces = list(polygonize(noded))

    # Filter out neighbor-mask faces and tiny slivers; split lot 27 block along gray w=1.5 east line of ③.
    gray_lot27_cut = LineString([(1298.8, 1130.0), (1296.6, 1182.0)])
    faces: list[Polygon] = []
    for poly in raw_faces:
        ac = poly.area * ac_factor
        if ac < 0.05 or ac > 1200.0:
            continue
        b0, b1, b2, b3 = [int(round(v)) for v in poly.bounds]
        b0, b1 = max(0, b0), max(0, b1)
        b2, b3 = min(mask_canvas.shape[1], b2 + 1), min(mask_canvas.shape[0], b3 + 1)
        mf = 0.0
        if b2 > b0 and b3 > b1:
            sub_m = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
            pts = np.array([[x - b0, y - b1] for x, y in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(sub_m, [pts], 255)
            tot = int(np.count_nonzero(sub_m))
            if tot > 0:
                mf = np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub_m) / tot
        if mf >= 0.55:
            continue
        if poly.contains(Point(1266.4, 1154.7)):
            for part in split(poly, gray_lot27_cut).geoms:
                if isinstance(part, Polygon) and part.area * ac_factor >= 0.05:
                    faces.append(part)
        else:
            faces.append(poly)
    return faces


def main():
    os.makedirs(QA_DIR, exist_ok=True)
    doc = pymupdf.open(PDF_PATH)
    pg = doc[0]
    transforms = json.load(open(TRANSFORMS_PATH))
    tf = transforms[SHEET]
    ac_factor = (tf["scale"] ** 2) / 4046.8564224
    exp = json.load(open(EXPECTED_PATH))
    exp_lots = exp["lots"]

    faces = build_faces(pg, ac_factor)
    tree = STRtree(faces)

    used_face_idxs: set[int] = set()
    grouped: dict[tuple, dict] = {}
    unlabeled: list[dict] = []

    for ax, ay, lot_canon, lot_raw, target_map_num, is_partial, note in ANCHORS:
        pt = Point(ax, ay)
        cands = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Anchor ({ax}, {ay}) for lot {lot_canon} ({lot_raw}) hit no face!")
        best = min(cands, key=lambda i: faces[i].area)
        if best in used_face_idxs:
            raise RuntimeError(f"Face {best} matched twice at anchor ({ax}, {ay}) for {lot_canon}!")
        used_face_idxs.add(best)
        if lot_canon is None:
            unlabeled.append({
                "lot_canon": None,
                "lot_raw": lot_raw,
                "map_acres": None,
                "is_partial": is_partial,
                "note": note,
                "geom": faces[best],
            })
        else:
            key = (target_map_num or MAP_NUM, lot_canon)
            if key not in grouped:
                grouped[key] = {
                    "lot_canon": lot_canon,
                    "lot_raw": lot_raw,
                    "target_map_num": target_map_num,
                    "is_partial": is_partial,
                    "notes": [note] if note else [],
                    "geoms": [faces[best]],
                }
            else:
                grouped[key]["geoms"].append(faces[best])
                if note and note not in grouped[key]["notes"]:
                    grouped[key]["notes"].append(note)

    # Check any unassigned face >= 0.15 ac (should only be road ROW + Town of Carmel outer margin + east sliver)
    leftover = []
    for i, f in enumerate(faces):
        if i in used_face_idxs:
            continue
        ac = f.area * ac_factor
        if ac >= 0.15:
            c = f.centroid
            leftover.append((i, ac, round(c.x, 1), round(c.y, 1)))
    print(f"Total faces: {len(faces)}, assigned: {len(used_face_idxs)}, unassigned>=0.15ac: {len(leftover)}")
    for row in leftover:
        print(f"  DROPPED face={row[0]:3d} ac={row[1]:7.3f} center=({row[2]}, {row[3]})")

    parcels = []
    for key in sorted(grouped.keys(), key=lambda k: (k[0], k[1])):
        ginfo = grouped[key]
        geom = unary_union(ginfo["geoms"]) if len(ginfo["geoms"]) > 1 else ginfo["geoms"][0]
        if not geom.is_valid:
            geom = geom.buffer(0)
        entry = {
            "lot_canon": ginfo["lot_canon"],
            "lot_raw": ginfo["lot_raw"],
            "map_acres": None,
            "is_partial": bool(ginfo["is_partial"]),
            "note": "; ".join(ginfo["notes"]),
            "rings": _poly_to_rings(geom),
        }
        if ginfo["target_map_num"]:
            entry["target_map_num"] = ginfo["target_map_num"]
        parcels.append(entry)

    for u in unlabeled:
        geom = u["geom"]
        if not geom.is_valid:
            geom = geom.buffer(0)
        parcels.append({
            "lot_canon": None,
            "lot_raw": u["lot_raw"],
            "map_acres": None,
            "is_partial": bool(u["is_partial"]),
            "note": u["note"],
            "rings": _poly_to_rings(geom),
        })

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "parcels": parcels,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    # Audit against 2022 expected roll (note: 2-51-1 corresponds to 2022 roll typo 2-051.1)
    ALIAS_TO_ROLL = {"51-1": "051.1"}
    m02_parcels = [p for p in parcels if not p.get("target_map_num")]
    matched_roll = set()
    outliers = []
    ratios = []
    for p in m02_parcels:
        lc = p["lot_canon"]
        if not lc:
            continue
        poly = Polygon(p["rings"][0], p["rings"][1:])
        ac = poly.area * ac_factor
        rk = ALIAS_TO_ROLL.get(lc, lc)
        if rk in exp_lots:
            matched_roll.add(rk)
            ta = exp_lots[rk][0]["taxacres"]
            if ta and ta > 0:
                rat = ac / ta
                ratios.append(rat)
                if rat < 0.75 or rat > 1.25:
                    outliers.append((lc, round(ac, 2), ta, round(rat, 3)))

    missing_roll = sorted(set(exp_lots.keys()) - matched_roll)
    arr = np.asarray(ratios, dtype=np.float64)
    print(
        f"\nWrote {OUT_JSON}\n"
        f"  Total parcels: {len(parcels)} (M02={len(m02_parcels)}, cross-sheet={len(parcels)-len(m02_parcels)}, "
        f"labeled={sum(1 for p in parcels if p['lot_canon'])})\n"
        f"  2022 roll matched (incl. 51-1->051.1 alias): {len(matched_roll)}/{len(exp_lots)}\n"
        f"  Missing 2022 roll keys: {missing_roll}\n"
        f"  Area ratio (n={len(arr)}): med={np.median(arr):.3f} p10={np.percentile(arr,10):.3f} "
        f"p90={np.percentile(arr,90):.3f} within +/-25%: {int(np.sum((arr>=0.75)&(arr<=1.25)))}/{len(arr)}"
    )
    print("  Outliers outside [0.75, 1.25]:")
    for lc, ac, ta, rat in sorted(outliers, key=lambda t: t[3]):
        print(f"    {lc:6s}: calc={ac:6.2f} ac vs roll={ta:6.2f} ac (ratio={rat:.3f})")

    # Render QA overlay M02_verified.png
    qsc = 1.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * qsc, y * qsc] for x, y in p["rings"][0]], dtype=np.int32)
        if p.get("target_map_num"):
            col = (255, 180, 60)      # blue-ish cyan = cross-sheet P/O
        elif not p["lot_canon"]:
            col = (120, 120, 240)     # red = unlabeled strip
        else:
            rk = ALIAS_TO_ROLL.get(p["lot_canon"], p["lot_canon"])
            ta = exp_lots[rk][0]["taxacres"] if rk in exp_lots else None
            ac = Polygon(p["rings"][0], p["rings"][1:]).area * ac_factor
            rat = (ac / ta) if ta else None
            if rk == "051.1":
                col = (90, 225, 255)  # yellow = alias 51-1 -> 2-051.1
            elif rat is not None and (rat < 0.75 or rat > 1.25):
                col = (0, 175, 255)   # orange = area ratio outlier
            else:
                col = (110, 215, 110) # green = exact roll match
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * qsc, y * qsc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (130, 40, 0), 1)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * qsc), int(rp.y * qsc)
        if p.get("target_map_num"):
            lbl = f"M{p['target_map_num']}-{p['lot_canon']}*"
        elif p["lot_canon"]:
            lbl = p["lot_canon"]
        else:
            lbl = "UNK"
        fs = 0.36 if len(lbl) >= 5 else 0.44
        cv2.putText(blended, lbl, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, lbl, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (10, 10, 150), 1, cv2.LINE_AA)

    cv2.imwrite(OUT_PNG, blended)
    print(f"Saved {OUT_PNG} ({blended.shape[1]}x{blended.shape[0]})")


if __name__ == "__main__":
    main()
