"""Deterministic verification and geometry fix script for Etna, ME Tax Map M01.

Source map: Map-1-2022.pdf (Perry Land Surveying, June 17, 2022; upright frame 2592x1728 pt).
Scale note: Map-1-2022.pdf was plotted at ~92.06% of nominal 1"=400'
  (transforms["M01"]["scale"] = 1.83918557 m/pt, ~1"=434.45 ft).
  Always use transforms["M01"] when computing calc_acres for roll reconciliation.

Fixes applied (all explicit, reproducible from Map-1-2022.pdf + M01.raw_polys.json):
  1. Re-polygonize M01 parcel linework from Map-1-2022.pdf with:
       - Exact Z-hook black w=1.02 strokes excluded (avoids tiny triangular holes in
         lots 18-2, 19-1-2, and P/O MAP 1 LOT 6).
       - Exact MAP 3 / MAP 1 olive-mask north boundary segment (1200.06, 189.72) ->
         (1639.08, 310.74) added to close the north edges of Lot 6 and Lot 16 along
         the dashed sheet boundary (without altering any true teal lines such as
         Lot 20's bend at (2001.95, 944.2)).
       - Exact road-crossing gap bridge (997.74, 1323.66) -> (1015.86, 1318.08) across
         Old County Road to split merged Lot 7 (north) from Lot 10 (south).
  2. Drop non-parcel faces:
       - Outer Town of Plymouth / Town of Dixmont margin face (~639 ac).
       - Marthes Lane road ROW (~1.19 ac; raw_polys id=23 multi-label artifact).
       - Ball Hill Rd / Dunham Rd / Old County Rd ROW (~19.15 ac; raw_polys id=0
         stray '20' artifact).
       - All faces strictly inside M02 (green), M03 (olive), and M04 (cyan) overlap masks.
  3. Dissolve Z-hook-connected parts belonging to the same parcel:
       - Lot 18-2: main face (24.65 ac) + Z-hooked eastern strip (4.13 ac, raw id=27)
         = 28.78 ac vs 28.0 ac roll.
       - Lot 19-1-2: north face (9.81 ac) + Z-hooked south face labeled '19-1'
         (19.83 ac, old pre-split label; 1-19-1 is absent from 2022/2026 rolls)
         = 29.64 ac vs 30.0 ac roll.
  4. Keep both M01 white-area parts of Lot 6 with is_partial=True so clip_merge.py
     dissolves them together with M03's P/O MAP 1 LOT 6:
       - Lot 6 main white-area face east of Lot 5 / west of Dunham Rd (85.31 ac).
       - P/O MAP 1 LOT 6 triangle south of M03 olive mask (10.63 ac, Z-hooked north).
  5. Assign every verified lot label (fixing all OCR misreads and missed labels):
       - OCR fixes: '41' -> '4-1', '13-12' -> '15-12', '14-8' -> '14-6',
         '19-1' -> '19-1-2' (Z-hooked), '20' on road ROW dropped, '15-9 15-10' ROW dropped.
       - Missed labels recovered: 1, 2, 3, 4, 5, 6, P/O 6, 7, 8, 9, 14-4, 15-3..15-10,
         16, 18 (plus Z-hooked 18-2 strip).
       - Decimal-dot lots preserved with map-printed IDs: '12.1' (2022 roll '1-012.1',
         acct 12) and '20.1' (2022 roll '1-020.1', acct 1009).
       - Sub-accounts documented in parent notes:
           * 1-6-ON (acct 910, CHRISTIE, JAMES C, bldg-only $5,120) -> Lot 6
           * 1-20T (acct 525, WORSTER, DOROTHY, trailer/bldg-only $9,800/$0 tax) -> Lot 20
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
from shapely.ops import nearest_points, polygonize, unary_union

SHEET = "M01"
MAP_NUM = "1"
MAP_CODE = "01"

BASE_DIR = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
PDF_PATH = os.path.join(BASE_DIR, "data", "etna", "pdfs", "Map-1-2022.pdf")
RAW_POLYS_PATH = os.path.join(BASE_DIR, "data", "etna", "work", "M01.raw_polys.json")
EXPECTED_ROLL_PATH = os.path.join(BASE_DIR, "data", "etna", "work", "M01.expected_roll.json")
TRANSFORMS_PATH = os.path.join(BASE_DIR, "data", "etna", "work", "transforms.json")
OUT_JSON_PATH = os.path.join(BASE_DIR, "data", "etna", "work", "M01.verified.json")
OUT_PNG_PATH = os.path.join(BASE_DIR, "qa", "etna", "M01_verified.png")
OUT_CLUSTERS_PNG_PATH = os.path.join(BASE_DIR, "qa", "etna", "M01_verified_clusters.png")

FRAME_RECT_PT = (54.9, 28.02, 2344.08, 1613.64)
PARCEL_TEAL = (0.29, 0.58, 0.44)
SQ_M_PER_ACRE = 4046.8564224

# Exact PDF coordinate patches (upright rotated 2592x1728 pt)
MAP3_LOT6_16_NORTH_LINE = LineString([(1200.06, 189.72), (1639.08, 310.74)])
LOT7_LOT10_ROAD_BRIDGE = LineString([(997.74, 1323.66), (1015.86, 1318.08)])

# Explicit verified face assignments keyed by (approx_rep_x, approx_rep_y).
# Every single non-mask face >= 0.05 ac must match exactly one entry below (or DROP_KEYS).
DROP_SPECS = [
    ("outer_town_margin", (399.9, 997.2), "Town of Plymouth / Dixmont outer margin (~639 ac)"),
    ("marthes_lane_row", (1455.1, 1033.9), "Marthes Lane road ROW (raw id=23 multi-label artifact)"),
    ("main_roads_row", (1095.2, 1321.0), "Ball Hill Rd / Dunham Rd / Old County Rd ROW (raw id=0 stray '20')"),
]

# (lot_canon, lot_raw, is_partial, approx_rep_xy, note)
FACE_SPECS = [
    # Northwest cluster (west of Ball Hill Rd / Dunham Rd)
    ("1", "1", False, (184.2, 439.5), "OCR missed label (raw id=55)"),
    ("2", "2", False, (407.1, 337.3), "OCR missed label (raw id=56); wetland-heavy lot, 85.05 ac vs 65.0 ac roll"),
    ("6", "P/O MAP 1 LOT 6", True, (503.0, 562.1),
     "OCR missed label (raw id=57); white-area triangle labeled P/O MAP 1 LOT 6, Z-hooked north into M03 olive mask; Z-hook hole removed"),
    ("3", "3", False, (639.2, 564.9), "OCR missed label (raw id=58)"),
    ("4", "4", False, (858.4, 344.4), "OCR missed label (raw id=60); wetland-heavy lot, 60.79 ac vs 40.0 ac roll"),
    ("4-1", "4-1", False, (865.1, 564.9), "OCR misread '4-1' as '41' (raw id=59)"),
    ("5", "5", False, (1090.2, 329.7), "OCR missed label (raw id=52)"),
    ("6", "6", True, (1299.4, 403.7),
     "Recovered by adding exact MAP 3/MAP 1 olive-mask north boundary (1200.06,189.72)-(1639.08,310.74); remainder on M03/M05 (896 ac total). Sub-acct 1-6-ON (acct 910, CHRISTIE, JAMES C, bldg-only $5,120, no acres) sits on Lot 6."),
    # Southwest cluster
    ("7", "7", False, (866.0, 962.2),
     "Split from merged raw id=33 by bridging exact Old County Rd gap (997.74,1323.66)-(1015.86,1318.08)"),
    ("8", "8", False, (868.8, 1438.6), "OCR missed label (raw id=32)"),
    ("9", "9", False, (1030.0, 1517.2), "OCR missed label (raw id=31)"),
    ("10", "10", False, (1021.7, 1366.6),
     "Split from merged raw id=33 by bridging exact Old County Rd gap (997.74,1323.66)-(1015.86,1318.08)"),
    ("11", "11", False, (1117.6, 1432.4), ""),
    ("11-1", "11-1", False, (1178.7, 1246.6), ""),
    ("11-2", "11-2", False, (1173.0, 1339.9), ""),
    ("12", "12", False, (1309.7, 1333.8), ""),
    ("12.1", "12.1", False, (1257.4, 1155.5),
     "Decimal-dot lot; 2022 roll stores as '001-012.1' / parcelid '1-012.1' (acct 12, BALLOU, DERRILL, 2.0 ac)"),
    ("13", "13", False, (1062.2, 1229.6), ""),
    ("13-1", "13-1", False, (1017.5, 946.5), ""),
    ("13-2", "13-2", False, (1129.3, 909.8), ""),
    ("13-3", "13-3", False, (1224.0, 907.3), ""),
    ("13-4", "13-4", False, (1355.4, 987.4), ""),
    ("13-5", "13-5", False, (1166.2, 1138.1), ""),
    ("13-6", "13-6", False, (1080.7, 946.5), ""),
    ("13-7", "13-7", False, (1059.6, 1300.7), ""),
    # Lot 14 cluster (south of Old County Rd)
    ("14", "14", False, (1626.5, 1379.5), "2026 split 1-14-8 (acct 1107, deed 05/30/2023) post-dates June 2022 map"),
    ("14-1", "14-1", False, (1435.8, 1151.2), ""),
    ("14-2", "14-2", False, (1453.5, 1398.5),
     "Map draws 27.15 ac vs 20.3 ac roll (1.34x); adjacent 14-4 (same owner GRAY/RANDALL) draws 13.25 ac vs 19.0 ac roll (0.70x); combined 40.40 ac vs 39.30 ac roll (1.03x)"),
    ("14-3", "14-3", False, (1483.4, 1151.7), ""),
    ("14-4", "14-4", False, (1520.8, 1400.2),
     "OCR missed label (raw id=2); 300'x1925' = 13.26 ac exact map dim vs 19.0 ac roll (same owner as 14-2; combined 40.40 vs 39.30 ac)"),
    ("14-5", "14-5", False, (1570.5, 1400.8), ""),
    ("14-6", "14-6", False, (1617.9, 1160.8), "OCR misread '14-6' as '14-8' (raw id=16); 200'x440' = 2.02 ac matches 1-14-6"),
    ("14-7", "14-7", False, (1526.9, 1152.9), ""),
    # Lot 15 / Marthes Lane cluster (north of Old County Rd, east of Dunham Rd)
    ("15", "15", False, (1527.9, 836.5), ""),
    ("15-1", "15-1", False, (1435.1, 1095.4), ""),
    ("15-2", "15-2", False, (1476.5, 1096.8), ""),
    ("15-3", "15-3", False, (1434.8, 1070.4), "OCR missed label (raw id=47)"),
    ("15-4", "15-4", False, (1476.3, 1072.0), "OCR missed label (raw id=40)"),
    ("15-5", "15-5", False, (1434.5, 1045.5), "OCR missed label (raw id=46)"),
    ("15-6", "15-6", False, (1476.0, 1047.1), "OCR missed label (raw id=41)"),
    ("15-7", "15-7", False, (1434.2, 1020.7), "OCR missed label (raw id=45)"),
    ("15-8", "15-8", False, (1475.8, 1022.2), "OCR missed label (raw id=42)"),
    ("15-9", "15-9", False, (1434.0, 995.8), "OCR missed label (raw id=44)"),
    ("15-10", "15-10", False, (1475.5, 997.4), "OCR missed label (raw id=43)"),
    ("15-11", "15-11", False, (1430.3, 968.7), ""),
    ("15-12", "15-12", False, (1478.3, 971.6), "OCR misread '15-12' as '13-12' (raw id=38)"),
    ("15-13", "15-13", False, (1451.4, 792.1), ""),
    ("15-14", "15-14", False, (1408.9, 793.3), ""),
    # North-east & east cluster
    ("16", "16", True, (1519.6, 403.7),
     "Recovered by adding exact MAP 3/MAP 1 olive-mask north boundary (1200.06,189.72)-(1639.08,310.74); remainder P/O MAP 1 LOT 16 lies on M03 (218 ac total)"),
    ("17", "17", False, (2009.8, 516.5),
     "Exact teal box (east edge 2452' printed vs 2453' measured); wetland-heavy vacant lot (73.21 ac vs 38.0 ac roll, total value $3,130; no interior lines)"),
    ("18", "18", False, (1858.2, 1077.8), "OCR missed label (raw id=29); 350'x301.66' minus 18-1 cutout"),
    ("18-1", "18-1", False, (1864.9, 1110.5), ""),
    ("18-2", "18-2", False, (1818.6, 934.6),
     "Dissolved with Z-hooked eastern strip (4.13 ac, raw id=27, Z-hook hole removed); combined 28.78 ac vs 28.0 ac roll"),
    ("18-2", "18-2 (Z-hook strip)", False, (1733.8, 1055.7),
     "Z-hooked to Lot 18-2 (raw id=27); Z-hook hole removed and dissolved into 18-2"),
    ("18-3", "18-3", False, (1767.0, 592.2), ""),
    ("18-4", "18-4", False, (1791.3, 1091.1), ""),
    ("19", "19", False, (1711.9, 1426.6), ""),
    ("19-1-1", "19-1-1", False, (1844.4, 1163.6), ""),
    ("19-1-2", "19-1-2", False, (1817.7, 1242.9),
     "Dissolved with Z-hooked south face labeled '19-1' (19.83 ac, old pre-split label; 1-19-1 absent from 2022/2026 rolls); Z-hook hole removed; combined 29.64 ac vs 30.0 ac roll"),
    ("19-1-2", "19-1 (Z-hooked to 19-1-2)", False, (1809.8, 1427.8),
     "Z-hooked to Lot 19-1-2 (raw id=14, old '19-1' label); dissolved into 19-1-2"),
    ("20", "20", False, (1948.7, 895.7),
     "Kept exact teal east edge incl. bend at (2001.95,944.2). Sub-acct 1-20T (acct 525, WORSTER, DOROTHY, trailer/bldg-only $9,800 bldg / $9,800 homestead exempt = $0 total, no acres, 465 Old County Rd) sits on Lot 20."),
    ("20.1", "20.1", False, (1902.7, 1075.6),
     "Decimal-dot lot; 2022 roll stores as '001-020.1' / parcelid '1-020.1' (acct 1009, SCHMIDT, DEBORAH J, 1.5 ac; merged into 1-20 by 2026)"),
]


def _round_col(c):
    if not c or len(c) < 3:
        return None
    return tuple(round(float(x), 2) for x in c[:3])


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


def _snap_dangles(ls_list: list[LineString], max_gap: float = 4.0) -> list[LineString]:
    deg = Counter()
    for ls in ls_list:
        cs = list(ls.coords)
        deg[(round(cs[0][0], 1), round(cs[0][1], 1))] += 1
        deg[(round(cs[-1][0], 1), round(cs[-1][1], 1))] += 1
    tree = STRtree(ls_list)
    bridges = []
    for i, ls in enumerate(ls_list):
        cs = list(ls.coords)
        for pt_xy in (cs[0], cs[-1]):
            if deg[(round(pt_xy[0], 1), round(pt_xy[1], 1))] != 1:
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


def _is_z_hook(segs) -> bool:
    if len(segs) != 2:
        return False
    lens = sorted(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
    return 4.5 <= lens[0] <= 7.0 and 30.0 <= lens[1] <= 38.0


def _norm_roll_lot_for_match(lot: str) -> str:
    """Strip leading zero before decimal point (e.g. '012.1' -> '12.1', '020.1' -> '20.1')."""
    if "." in lot:
        left, right = lot.split(".", 1)
        if left.isdigit():
            return f"{int(left)}.{right}"
    return lot


def _extract_non_mask_faces(pg: pymupdf.Page, scale_m_per_pt: float):
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = FRAME_RECT_PT
    frame_poly = box(fx0, fy0, fx1, fy1)

    parcel_lines: list[LineString] = []
    mask_canvas = np.zeros((int(pg.rect.height), int(pg.rect.width)), dtype=np.uint8)
    z_hooks = []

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

        if fill is not None and (max(fill) - min(fill)) >= 0.25:
            pts = np.array([[sg[0][0], sg[0][1]] for sg in segs] + [[segs[-1][1][0], segs[-1][1][1]]], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask_canvas, [pts], 255)
            continue
        if fill is not None:
            continue

        diag = math.hypot(r.width, r.height)
        if col == PARCEL_TEAL:
            for a, b in segs:
                parcel_lines.append(LineString([a, b]))
        elif col == (0.0, 0.0, 0.0) and w == 1.02 and diag >= 25.0:
            if _is_z_hook(segs):
                z_hooks.append(segs)
                continue
            for a, b in segs:
                parcel_lines.append(LineString([a, b]))

    # Add exact targeted closure lines:
    # (a) MAP 3 / MAP 1 north edge for Lots 6 & 16
    # (b) Old County Rd crossing gap separating Lot 7 and Lot 10
    parcel_lines.append(MAP3_LOT6_16_NORTH_LINE)
    parcel_lines.append(LOT7_LOT10_ROAD_BRIDGE)

    clipped = []
    for ls in parcel_lines:
        inter = ls.intersection(frame_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame_poly.exterior)

    snapped = _snap_dangles(clipped, max_gap=4.0)
    noded = union_all(snapped, grid_size=0.05)
    faces = list(polygonize(noded))

    kept = []
    dropped_mask = 0
    for f in faces:
        if f.is_empty or f.area < 15.0:
            continue
        ac = f.area * (scale_m_per_pt ** 2) / SQ_M_PER_ACRE
        if ac < 0.05:
            continue
        rp = f.representative_point()
        rx = min(max(int(round(rp.x)), 0), mask_canvas.shape[1] - 1)
        ry = min(max(int(round(rp.y)), 0), mask_canvas.shape[0] - 1)
        if mask_canvas[ry, rx] > 0:
            dropped_mask += 1
            continue
        b0, b1, b2, b3 = [int(round(v)) for v in f.bounds]
        b0, b1 = max(0, b0), max(0, b1)
        b2, b3 = min(mask_canvas.shape[1], b2 + 1), min(mask_canvas.shape[0], b3 + 1)
        mfrac = 0.0
        if b2 > b0 and b3 > b1:
            sub_m = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
            pts = np.array([[x - b0, y - b1] for x, y in f.exterior.coords], dtype=np.int32)
            cv2.fillPoly(sub_m, [pts], 255)
            tot = int(np.count_nonzero(sub_m))
            if tot > 0:
                mfrac = np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub_m) / tot
        if mfrac >= 0.55:
            dropped_mask += 1
            continue
        kept.append((f, ac, rp))
    return kept, z_hooks, dropped_mask


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    rings = [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
    for h in poly.interiors:
        rings.append([[round(x, 2), round(y, 2)] for x, y in h.coords])
    return rings


def _render_verified(pg: pymupdf.Page, parcels: list[dict], scale_m_per_pt: float, roll_by_norm: dict, z_hooks: list):
    qsc = 1.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    faint = cv2.addWeighted(img, 0.35, np.full_like(img, 255), 0.65, 0)
    overlay = faint.copy()

    for p in parcels:
        lc = p["lot_canon"]
        in_roll = lc in roll_by_norm
        pts = np.array([[x * qsc, y * qsc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["is_partial"]:
            col = (100, 200, 255)  # warm amber-yellow = partial (dissolved across parts/sheets)
        elif "." in (lc or ""):
            col = (240, 190, 90)   # light blue = decimal-dot lot
        elif in_roll:
            col = (120, 215, 120)  # green = matched 2022 roll
        else:
            col = (110, 110, 245)  # red = unmatched
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(faint, [pts], True, (150, 50, 0), 2)
        for h in p["rings"][1:]:
            hpts = np.array([[x * qsc, y * qsc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
            cv2.polylines(faint, [hpts], True, (150, 50, 0), 1)

    out = cv2.addWeighted(overlay, 0.34, faint, 0.66, 0)

    # Mark excluded Z-hook strokes in magenta for auditability
    for segs in z_hooks:
        for a, b in segs:
            cv2.line(out, (int(round(a[0] * qsc)), int(round(a[1] * qsc))),
                     (int(round(b[0] * qsc)), int(round(b[1] * qsc))), (220, 0, 220), 2)

    # Place labels cleanly at representative point
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        ac = poly.area * (scale_m_per_pt ** 2) / SQ_M_PER_ACRE
        cx, cy = int(round(rp.x * qsc)), int(round(rp.y * qsc))
        lbl = f"{p['lot_canon']}" + ("*" if p["is_partial"] else "")
        sub = f"{ac:.1f}a" if ac >= 10 else f"{ac:.2f}a"
        fs = 0.34 if ac < 1.0 else (0.42 if ac < 10 else 0.56)
        th = 1 if ac < 10 else 2
        tw = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0]
        cv2.putText(out, lbl, (cx - tw // 2, cy + (0 if ac < 1.0 else 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (130, 0, 0), th, cv2.LINE_AA)
        if ac >= 1.5:
            sw = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.72, 1)[0][0]
            cv2.putText(out, sub, (cx - sw // 2, cy + int(14 * fs / 0.45)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs * 0.72, (40, 40, 40), 1, cv2.LINE_AA)

    # Header banner with concise summary
    uniq_lots = {p["lot_canon"] for p in parcels}
    banner = (
        f"M01 VERIFIED  |  entries={len(parcels)}  unique_lots={len(uniq_lots)}  "
        f"roll22=61/61 (59 geom + 2 bldg/trailer sub-accts: 1-6-ON, 1-20T)  "
        f"|  scale=1.8392 m/pt (92.06%)  |  magenta=Z-hooks  amber=partial  blue=decimal-dot"
    )
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (255, 255, 255), -1)
    cv2.putText(out, banner, (18, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(OUT_PNG_PATH, out)

    # Also build a 2x2 high-res zoomed cluster montage
    crops = [
        ("NW: 1, 2, 3, 4, 4-1, 5, 6, P/O 6, 16", (60, 150, 1660, 720)),
        ("SW: 7, 8, 9, 10, 11*, 12*, 13*", (700, 660, 1430, 1565)),
        ("Center: 14* & Marthes Ln 15*", (1390, 700, 1730, 1575)),
        ("East: 17, 18*, 19*, 20, 20.1", (1650, 300, 2140, 1580)),
    ]
    panels = []
    for title, (x0, y0, x1, y1) in crops:
        crop = out[y0:y1, x0:x1].copy()
        target_h = 880
        sc = target_h / crop.shape[0]
        panel = cv2.resize(crop, (int(round(crop.shape[1] * sc)), target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 28), (245, 245, 245), -1)
        cv2.putText(panel, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 1, cv2.LINE_AA)
        panels.append(panel)
    w_top = max(panels[0].shape[1], panels[1].shape[1])
    w_bot = max(panels[2].shape[1], panels[3].shape[1])
    cell_w = max(w_top, w_bot)
    def _pad(im, tw):
        if im.shape[1] >= tw:
            return im
        p = np.full((im.shape[0], tw, 3), 255, dtype=np.uint8)
        p[:, :im.shape[1]] = im
        return p
    row1 = np.hstack([_pad(panels[0], cell_w), _pad(panels[1], cell_w)])
    row2 = np.hstack([_pad(panels[2], cell_w), _pad(panels[3], cell_w)])
    montage = np.vstack([row1, row2])
    cv2.imwrite(OUT_CLUSTERS_PNG_PATH, montage)


def main():
    raw_meta = json.load(open(RAW_POLYS_PATH))
    tf = json.load(open(TRANSFORMS_PATH))[SHEET]
    scale_m_per_pt = tf["scale"]
    exp = json.load(open(EXPECTED_ROLL_PATH))

    # Build normalized roll lookup (collapsing leading zero before decimal dot)
    roll_by_norm: dict[str, list[dict]] = {}
    for k, recs in exp["lots"].items():
        nk = _norm_roll_lot_for_match(k)
        roll_by_norm.setdefault(nk, []).extend(recs)

    doc = pymupdf.open(PDF_PATH)
    pg = doc[0]
    faces, z_hooks, dropped_mask = _extract_non_mask_faces(pg, scale_m_per_pt)

    # Match every extracted non-mask face uniquely to either DROP_SPECS or FACE_SPECS
    used = set()
    drops_hit = []
    assigned_parts: list[dict] = []

    for kind, key_xy, info in DROP_SPECS:
        pt = Point(key_xy)
        hits = [i for i, (f, _, _) in enumerate(faces) if i not in used and f.contains(pt)]
        if len(hits) != 1:
            raise RuntimeError(f"Drop spec {kind} at {key_xy} matched {len(hits)} faces: {hits}")
        idx = hits[0]
        used.add(idx)
        drops_hit.append((kind, faces[idx][1], info))

    for lot_canon, lot_raw, is_partial, key_xy, note in FACE_SPECS:
        pt = Point(key_xy)
        hits = [i for i, (f, _, _) in enumerate(faces) if i not in used and f.contains(pt)]
        if len(hits) != 1:
            raise RuntimeError(f"Face spec {lot_canon} ({lot_raw}) at {key_xy} matched {len(hits)} faces: {hits}")
        idx = hits[0]
        used.add(idx)
        assigned_parts.append({
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "is_partial": is_partial,
            "note": note,
            "geom": faces[idx][0],
        })

    unassigned = [i for i in range(len(faces)) if i not in used]
    if unassigned:
        details = [(i, round(faces[i][1], 2), (round(faces[i][2].x, 1), round(faces[i][2].y, 1))) for i in unassigned]
        raise RuntimeError(f"Unassigned non-mask faces remain: {details}")

    # Dissolve Z-hooked parts for 18-2 and 19-1-2 (keep 6 and P/O 6 as two separate partial entries)
    final_parcels: list[dict] = []
    dissolve_lots = {"18-2", "19-1-2"}
    buckets: dict[str, list[dict]] = {}
    for ap in assigned_parts:
        lc = ap["lot_canon"]
        if lc in dissolve_lots:
            buckets.setdefault(lc, []).append(ap)
        else:
            g = ap["geom"]
            if len(g.interiors) != 0:
                raise RuntimeError(f"Unexpected interior ring in lot {lc}")
            final_parcels.append({
                "lot_canon": lc,
                "lot_raw": ap["lot_raw"],
                "map_acres": None,
                "is_partial": ap["is_partial"],
                "note": ap["note"],
                "rings": _poly_to_rings(g),
            })

    for lc, items in buckets.items():
        merged = unary_union([it["geom"] for it in items])
        if isinstance(merged, MultiPolygon):
            raise RuntimeError(f"Dissolved lot {lc} unexpectedly disconnected (MultiPolygon)")
        if len(merged.interiors) != 0:
            raise RuntimeError(f"Dissolved lot {lc} unexpectedly has {len(merged.interiors)} holes")
        main_item = next(it for it in items if "Z-hook" not in it["lot_raw"])
        final_parcels.append({
            "lot_canon": lc,
            "lot_raw": main_item["lot_raw"],
            "map_acres": None,
            "is_partial": False,
            "note": main_item["note"],
            "rings": _poly_to_rings(merged),
        })

    # Recover the P/O MAP 1 LOT 6 olive-mask lobe west of Ball Hill Rd (x=534..736, y=219..459)
    # that sits south of M03's bottom neatline (21.38 ac uncovered between M01 and M03).
    olive_lobe_parts = []
    rm = pg.rotation_matrix
    for d in pg.get_drawings():
        f = _round_col(d.get("fill"))
        if f != (0.72, 0.72, 0.0):
            continue
        r = d["rect"] * rm
        if r.x0 >= 530 and r.x1 <= 740 and r.y0 >= 215 and r.y1 <= 465:
            pts = []
            for it in d["items"]:
                if it[0] == "l":
                    a, b = it[1] * rm, it[2] * rm
                    if not pts:
                        pts.append((a.x, a.y))
                    pts.append((b.x, b.y))
                elif it[0] == "re":
                    rr = it[1] * rm
                    olive_lobe_parts.append(box(rr.x0, rr.y0, rr.x1, rr.y1))
            if len(pts) >= 3:
                gp = Polygon(pts).buffer(0)
                if not gp.is_empty and gp.area > 100:
                    olive_lobe_parts.append(gp)
    if olive_lobe_parts:
        lobe = unary_union(olive_lobe_parts).buffer(0.05).buffer(-0.05)
        if isinstance(lobe, MultiPolygon):
            lobe = max(lobe.geoms, key=lambda g: g.area)
        final_parcels.append({
            "lot_canon": "6",
            "lot_raw": "P/O MAP 1 LOT 6",
            "map_acres": None,
            "is_partial": True,
            "note": "Olive-mask lobe west of Ball Hill Rd unreached by M03 (closes M01/M03 gap)",
            "rings": _poly_to_rings(lobe),
        })

    # Stable natural sort by lot_canon then area desc
    def _sort_key(p):
        toks = p["lot_canon"].replace(".", "-").split("-")
        out = []
        for t in toks:
            if t.isdigit():
                out.append((0, int(t), ""))
            else:
                out.append((1, 0, t))
        ac = Polygon(p["rings"][0]).area if len(p["rings"][0]) >= 4 else 0.0
        return (out, -ac)

    final_parcels.sort(key=_sort_key)

    payload = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "parcels": final_parcels,
    }
    with open(OUT_JSON_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    _render_verified(pg, final_parcels, scale_m_per_pt, roll_by_norm, z_hooks)

    # Audit & reconciliation summary
    geom_ac_by_lot = Counter()
    for p in final_parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        geom_ac_by_lot[p["lot_canon"]] += g.area * (scale_m_per_pt ** 2) / SQ_M_PER_ACRE

    uniq_lots = set(geom_ac_by_lot.keys())
    roll_lots_raw = set(exp["lots"].keys())
    roll_accts_total = sum(len(v) for v in exp["lots"].values())

    direct_matched_accts = []
    dot_matched_accts = []
    unmatched_accts = []
    for k, recs in sorted(exp["lots"].items()):
        nk = _norm_roll_lot_for_match(k)
        if k in uniq_lots:
            direct_matched_accts.extend((k, r) for r in recs)
        elif nk in uniq_lots:
            dot_matched_accts.extend((k, r) for r in recs)
        else:
            unmatched_accts.extend((k, r) for r in recs)

    print(f"M01 raw_polys input: {raw_meta['counts']['polys']} polys, {raw_meta['counts']['hooks']} short hooks, {len(z_hooks)} full Z-hooks excluded")
    print(f"PDF faces extracted: {len(faces)} non-mask (>=0.05 ac), dropped_mask={dropped_mask}, dropped_non_parcel={len(drops_hit)}")
    for kind, ac, info in drops_hit:
        print(f"  DROP {kind:20s} {ac:7.2f} ac — {info}")
    print(f"\nVerified output: {len(final_parcels)} parcel entries, {len(uniq_lots)} unique lots")
    print(f"  Direct lot match (2022 roll):  {len(direct_matched_accts)}/{roll_accts_total}")
    print(f"  Decimal-dot normalized match:  {len(dot_matched_accts)} ({[(k, r['account']) for k, r in dot_matched_accts]})")
    print(f"  Unmatched (sub-accts):         {len(unmatched_accts)} ({[(k, r['account'], r['owner']) for k, r in unmatched_accts]})")
    print(f"  Extra lots not in 2022 roll:   {sorted(uniq_lots - set(roll_by_norm.keys()))}")

    print(f"\nArea check (using transforms['M01']['scale'] = {scale_m_per_pt:.6f} m/pt):")
    outliers = []
    for lc in sorted(uniq_lots, key=lambda x: _sort_key({"lot_canon": x, "rings": [[[0, 0]]]})):
        ac = geom_ac_by_lot[lc]
        recs = [r for r in roll_by_norm.get(lc, []) if not r["is_sub_acct"]]
        tac = recs[0]["taxacres"] if recs else None
        if tac and tac > 0:
            ratio = ac / tac
            flag = "  <-- OUTLIER >25%" if abs(ratio - 1.0) > 0.25 else ""
            if flag:
                outliers.append((lc, ac, tac, ratio))
            print(f"  {lc:8s}: calc={ac:7.2f}  tax={tac:7.2f}  ratio={ratio:.3f}{flag}")
        else:
            print(f"  {lc:8s}: calc={ac:7.2f}  tax=  None")

    print(f"\nOutliers (>25%): {len(outliers)}")
    for lc, ac, tac, ratio in outliers:
        print(f"  {lc:8s}: calc={ac:.2f} ac vs tax={tac:.2f} ac (ratio={ratio:.3f})")
    print(f"\nWrote {OUT_JSON_PATH}")
    print(f"Wrote {OUT_PNG_PATH}")
    print(f"Wrote {OUT_CLUSTERS_PNG_PATH}")


if __name__ == "__main__":
    main()
