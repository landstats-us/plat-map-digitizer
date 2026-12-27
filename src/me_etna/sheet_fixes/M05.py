"""Verified, reproducible extraction and label-fixing script for Etna, ME Tax Map M05
(Map-5-2022-1.pdf, Perry Land Surveying, June 17, 2022).

Fixes relative to raw extract_sheet.py output:
  1. Uses the true PDF neatline frame (48.54, 22.86, 2346.00, 1704.66) instead of
     config.FRAME_RECT_PT (whose y1=1613.64 truncated ~25-45 pt off the south edge of
     parcels along West Plymouth Road: 35, 34, 31.1, 33, 31, 32, 3-4, 23-6, 24, 25,
     25-1, 26, 27, 37, 38, 39, 40, 41, 42, 44, 45, and 28).
  2. Auto-recovers short black w=1.02 road-step connector segments (diag < 25 pt) whose
     endpoints connect degree-1 dangles of diag >= 25 pt parcel lines:
       - (792.9, 1115.4) -> (788.52, 1115.46) at NW corner of 23-1
       - (780.78, 1115.52) -> (774.9, 1115.58) at NE corner of 21
     This stops parcel 21 from leaking into I-95 / West Etna Rd / Valley Rd.
  3. Extracts the exact dashed brook/parcel boundary encoded as thin black filled
     rectangles (fill=(0,0,0), col=None) separating 29-5 and 29-4 from 29 (from SE
     corner of 29-2 through east end of 29-5/29-4 line to the 29/46 line), splitting
     the raw multi_label face [29, 29-5, 29-4] into its three exact parcels.
  4. Closes the dead-end mouth of Shaw Hill Road between the SE corner of 16-1
     (1548.72, 439.32) and the SW corner of 29-2 (1557.72, 435.96) so Shaw Hill Road
     ROW splits cleanly off parcel 29-5 and is excluded.
  5. Splits lot 41 out of lot 40 using its two exact black w=1.02 parcel walls that
     fell below extract_sheet.py's 25 pt diagonal cutoff (and previously triggered
     hook 1):
       - east wall:  (1641.60, 1599.78) -> (1643.82, 1618.74)  (diag=19.09 pt)
       - south wall: (1624.98, 1620.18) -> (1643.82, 1618.74)  (diag=18.89 pt)
  6. Excludes all adjacent-sheet colored overlap masks (lime=M07, peach=M08, magenta=M06,
     olive=M03, cyan=M04), road ROWs (I-95, West Etna Rd, Shaw Hill Rd, Valley Rd),
     and the outer-town Plymouth margin face west of the town line.
  7. Replaces OCR misreads/misses with visually verified anchor points covering all 92
     parcel polygons (91 distinct lots; 5-28 has two parts: main 28 south of I-95 and
     "P/O MAP 5 LOT 28" north of I-95).
     Fixes OCR errors from raw_polys.json:
       - 11-40  -> 11-4D
       - 18-2   -> 19-2
       - 11-8   -> 11-6
       - 207    -> 20-7
       - 20-1   -> 28-1
       - 31.1   -> 31-1 (map literally prints "31.1"; roll uses 005-031-1)
       - 15-2   -> 16-2
     Recovers all 28 unlabeled faces (including P/O MAP 5 LOT 28, 28, 30, 11-4B, 13-1,
     29-5, 29-4, 29, 1..8, 9, 9A, 20-5, 22-2, 23-3, 23-4, 24, 25-1, 26, 31, 34, 35,
     39, 40, 41, 42).
  8. Note on hooks: raw_polys['hooks'] flagged 9 candidates on M05. Visual inspection
     confirmed none are parcel Z-hooks: 3 inside M07 mask, 1 is lot 41's east wall
     (recovered above), 1 is the road-sideline segment above 11-4, 1 is digit '1' in
     16-1, 1 is '/' in "P/O MAP 5 LOT 28", 1 is digit '7' in 47, 1 is digit '7' in 7.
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
from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, polygonize

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G
from extract_sheet import _extract_segs_rot, _is_saturated_mask, _round_col, _snap_dangles

SHEET = "M05"
MAP_NUM = "5"
MAP_CODE = "05"

# True inner neatline frame of Map-5-2022-1.pdf (rotated upright coords, 2592x1728 pt)
FULL_FRAME_PT = (48.54, 22.86, 2346.00, 1704.66)

# Visually verified anchor points (x, y) in upright PDF pt ->
#   (lot_canon, lot_raw, is_partial, note)
# Order arbitrary; script asserts every anchor hits a unique face and every kept
# parcel face has exactly one anchor.
ANCHORS: list[tuple[float, float, str, str, bool, str]] = [
    # West edge along Town of Plymouth
    (182.0, 1341.0, "1", "1", False, ""),
    (302.0, 1360.0, "2", "2", False, ""),
    (251.0, 995.0, "4", "4", False, ""),
    (254.0, 495.0, "5", "5", False, ""),
    (174.0, 365.0, "6", "6", False, ""),
    (303.0, 258.0, "7", "7", False, ""),
    (485.0, 455.0, "8", "8", False, ""),
    (677.0, 310.0, "9", "9", False, ""),
    (673.0, 262.0, "9A", "9A", False, ""),
    (694.0, 482.0, "10", "10", False, ""),

    # 3-* cluster & SW corner (31..35)
    (539.0, 1390.0, "3", "3", False, ""),
    (696.0, 1320.0, "3-1", "3-1", False, ""),
    (697.0, 1401.0, "3-2", "3-2", False, ""),
    (698.0, 1492.0, "3-3", "3-3", False, ""),
    (753.0, 1569.0, "3-4", "3-4", False, ""),
    (526.0, 1519.0, "3-6", "3-6", False, ""),
    (406.0, 1520.0, "3-7", "3-7", False, ""),
    (420.0, 1349.0, "3-8", "3-8", False, ""),
    (626.0, 1570.0, "31", "31", False, ""),
    (499.0, 1575.0, "31-1", "31.1", False, "Map labels lot 31.1; roll uses 005-031-1"),
    (655.0, 1600.0, "32", "32", False, ""),
    (545.0, 1603.0, "33", "33", False, "Merged into 5-31-1 in 2026 roll (005-031-1 & 033)"),
    (450.0, 1586.0, "34", "34", False, "Has sub-account 005-034/ON (acct 1091, building only)"),
    (395.0, 1585.0, "35", "35", False, ""),

    # 11-* / 12 / 13-* cluster
    (819.0, 221.0, "11", "11", False, ""),
    (812.0, 168.0, "11-1", "11-1", False, "Has sub-account 005-011-1-ON (acct 867, Calvary Radio Network)"),
    (1082.0, 173.0, "11-1-1", "11-1-1", False, ""),
    (1085.0, 331.0, "11-2", "11-2", False, ""),
    (879.0, 262.0, "11-2-1", "11-2-1", False, ""),
    (1054.0, 484.0, "11-3", "11-3", False, "Roll also has unmapped 5-11-3B (2.0 ac) and 5-11-3T (trailer)"),
    (812.0, 602.0, "11-4", "11-4", False, ""),
    (878.0, 602.0, "11-4A", "11-4A", False, ""),
    (937.0, 602.0, "11-4B", "11-4B", False, ""),
    (974.0, 670.0, "11-4C", "11-4C", False, ""),
    (996.0, 616.0, "11-4D", "11-4D", False, ""),
    (864.0, 669.0, "11-5", "11-5", False, ""),
    (819.0, 241.0, "11-6", "11-6", False, ""),
    (805.0, 285.0, "12", "12", False, ""),
    (816.0, 380.0, "13", "13", False, ""),
    (816.0, 330.0, "13-1", "13-1", False, ""),

    # 14..19-*
    (1381.0, 490.0, "14", "14", False, ""),
    (1439.0, 165.0, "15", "15", False, ""),
    (1468.0, 326.0, "16", "16", False, ""),
    (1525.0, 326.0, "16-1", "16-1", False, ""),
    (1496.0, 632.0, "16-2", "16-2", False, ""),
    (1683.0, 781.0, "17", "17", False, ""),
    (1446.0, 1046.0, "18", "18", False, ""),
    (865.0, 836.0, "19", "19", False, ""),
    (864.0, 764.0, "19-1", "19-1", False, ""),
    (1136.0, 840.0, "19-2", "19-2", False, ""),

    # 20-* / 21 / 22-* cluster
    (537.0, 618.0, "20", "20", False, ""),
    (696.0, 693.0, "20-2", "20-2", False, ""),
    (697.0, 738.0, "20-3", "20-3", False, ""),
    (697.0, 783.0, "20-4", "20-4", False, ""),
    (493.0, 778.0, "20-5", "20-5", False, "Has sub-account 005-020-005-ON (acct 137, Tillman Infrastructure tower)"),
    (703.0, 927.0, "20-6", "20-6", False, ""),
    (740.0, 619.0, "20-7", "20-7", False, ""),
    (470.0, 991.0, "21", "21", False, ""),
    (576.0, 1183.0, "22-1", "22-1", False, ""),
    (576.0, 1248.0, "22-2", "22-2", False, ""),

    # 23-* cluster
    (865.0, 1122.0, "23-1", "23-1", False, "Roll also has unmapped 5-23-1A (val=0) and 5-23-1D (SBA Towers II)"),
    (945.0, 1195.0, "23-2", "23-2", False, "Roll 5-23-2 (30.0 ac, Newcomb) covers both 23-2 (15.05 ac) and 23-3 (15.01 ac); also unmapped 5-23-2T"),
    (946.0, 1264.0, "23-3", "23-3", False, "No separate land row in 2022/2026 roll; combined with 5-23-2 (30.0 ac, Newcomb); trailer acct 5-23-3T"),
    (947.0, 1345.0, "23-4", "23-4", False, ""),
    (948.0, 1429.0, "23-5", "23-5", False, ""),
    (949.0, 1509.0, "23-6", "23-6", False, ""),

    # 24..28-*
    (1160.0, 1407.0, "24", "24", False, ""),
    (1285.0, 1396.0, "25", "25", False, ""),
    (1284.0, 1597.0, "25-1", "25-1", False, ""),
    (1367.0, 1597.0, "26", "26", False, ""),
    (1454.0, 1403.0, "27", "27", False, ""),
    (2011.0, 1467.0, "28", "28", True, "South of I-95; dissolves with P/O MAP 5 LOT 28 north of I-95"),
    (2160.0, 1255.0, "28", "P/O MAP 5 LOT 28", True, "P/O MAP 5 LOT 28 (north of I-95, south of 47); dissolves with 5-28"),
    (1676.0, 1062.0, "28-1", "28-1", False, ""),

    # 29-* (split along exact black-fill dashed brook boundary)
    (1702.0, 460.0, "29", "29", False, ""),
    (1615.0, 259.0, "29-1", "29-1", False, ""),
    (1614.0, 400.0, "29-2", "29-2", False, ""),
    (1619.0, 321.0, "29-3", "29-3", False, ""),
    (1628.0, 635.0, "29-4", "29-4", False, "East boundary follows dashed brook centerline"),
    (1585.0, 505.0, "29-5", "29-5", False, "East boundary follows dashed brook centerline; west line shared with 16-2"),

    # 30, 37..47
    (1921.0, 1070.0, "30", "30", False, ""),
    (1563.0, 1574.0, "37", "37", False, ""),
    (1589.0, 1570.0, "38", "38", False, ""),
    (1615.0, 1615.0, "39", "39", False, ""),
    (1640.0, 1632.0, "40", "40", False, "Wraps around east and south sides of lot 41"),
    (1634.0, 1610.0, "41", "41", False, "Small lot enclosed on east and south by lot 40"),
    (1682.0, 1615.0, "42", "42", False, ""),
    (1688.0, 1422.0, "43", "43", False, ""),
    (1729.0, 1568.0, "44", "44", False, ""),
    (1781.0, 1562.0, "45", "45", False, ""),
    (1979.0, 465.0, "46", "46", False, ""),
    (2173.0, 1026.0, "47", "47", False, ""),
]

# Known non-parcel faces to exclude explicitly (matched by representative point)
DROP_FACES = [
    ("outer_town_plymouth", lambda poly, rp: rp.x < 130.0 or (poly.bounds[0] < 60.0 and poly.bounds[1] < 40.0)),
    ("i95_and_roads", lambda poly, rp: poly.bounds[0] < 140.0 and poly.bounds[2] > 2300.0),
    ("shaw_hill_rd_row", lambda poly, rp: 1546.0 <= rp.x <= 1562.0 and rp.y < 440.0 and poly.bounds[2] - poly.bounds[0] < 25.0),
    ("cedar_lane_row", lambda poly, rp: 418.0 <= rp.x <= 434.0 and 1555.0 <= rp.y <= 1620.0 and poly.bounds[2] - poly.bounds[0] < 16.0),
]


def _build_mask_canvas(pg, rm, fx0, fy0, fx1, fy1) -> np.ndarray:
    mask_canvas = np.zeros((int(pg.rect.height), int(pg.rect.width)), dtype=np.uint8)
    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
            continue
        fill = _round_col(d.get("fill"))
        if fill is None or not _is_saturated_mask(fill):
            continue
        segs = _extract_segs_rot(d.get("items") or [], rm)
        if not segs:
            continue
        pts = np.array([[s[0][0], s[0][1]] for s in segs] + [[segs[-1][1][0], segs[-1][1][1]]], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask_canvas, [pts], 255)
    return mask_canvas


def _extract_brook_chain(dash_pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Order the exact PDF black-fill dash centroids separating 29-5/29-4 from 29."""
    uniq = []
    for x in sorted(dash_pts, key=lambda t: (t[1], t[0])):
        if not uniq or math.hypot(x[0] - uniq[-1][0], x[1] - uniq[-1][1]) > 1.5:
            uniq.append(x)
    # Start at SE corner of lot 29-2 (exact PDF vertex) and chain to 29/46 vertical line
    cur = (1568.22, 445.74)
    rem = [p for p in uniq if p[0] <= 1796.0]
    chain = [cur]
    while rem:
        nxt = min(rem, key=lambda p: math.hypot(p[0] - cur[0], p[1] - cur[1]))
        if math.hypot(nxt[0] - cur[0], nxt[1] - cur[1]) > 35.0:
            break
        chain.append(nxt)
        rem.remove(nxt)
        cur = nxt
    # Extend last point slightly past x=1794.0 so it cleanly nodes with the 29/46 line
    chain.append((1796.0, chain[-1][1] + 0.5))
    return chain


def extract_faces():
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = FULL_FRAME_PT
    frame_poly = box(fx0, fy0, fx1, fy1)

    mask_canvas = _build_mask_canvas(pg, rm, fx0, fy0, fx1, fy1)
    long_segs = []
    short_single = []
    dash_pts = []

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
        if fill == (0.0, 0.0, 0.0) and 1555 <= r.x0 <= 1805 and 440 <= r.y0 <= 730:
            pts = [s[0] for s in segs] + [segs[-1][1]]
            dash_pts.append((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)))
            continue
        if fill is not None:
            continue
        if col == (0.0, 0.0, 0.0) and w == 1.02:
            if math.hypot(r.width, r.height) >= 25.0:
                long_segs.extend(segs)
            elif len(segs) == 1:
                short_single.append(segs[0])

    # Auto-detect short road-step connector segments touching degree-1 dangles on both ends
    deg = Counter()
    for a, b in long_segs:
        deg[(round(a[0], 1), round(a[1], 1))] += 1
        deg[(round(b[0], 1), round(b[1], 1))] += 1
    dangles = [pt for pt, c in deg.items() if c == 1]

    def _near_d(xy, tol=0.5):
        return any(math.hypot(xy[0] - p[0], xy[1] - p[1]) <= tol for p in dangles)

    connectors = []
    for a, b in short_single:
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if 0.2 <= L <= 15.0 and _near_d(a) and _near_d(b):
            connectors.append((a, b))
            print(f"Auto-connector: ({a[0]:.2f},{a[1]:.2f}) -> ({b[0]:.2f},{b[1]:.2f}) L={L:.2f}")

    # Lot 41 east & south walls (exact PDF black w=1.02 segments with diag < 25 pt)
    lot41_walls = [
        ((1641.60, 1599.78), (1643.82, 1618.74)),
        ((1624.98, 1620.18), (1643.82, 1618.74)),
    ]

    # Close dead-end mouth of Shaw Hill Rd between 16-1 SE corner and 29-2 SW corner
    # Extend 0.2 pt at each end to guarantee clean intersection with both parcel polylines
    shaw_close = ((1548.50, 439.35), (1557.95, 435.88))
    brook_chain = _extract_brook_chain(dash_pts)
    print(f"Brook chain: {len(brook_chain)} pts, {brook_chain[0]} -> ({brook_chain[-1][0]:.2f}, {brook_chain[-1][1]:.2f})")

    ls_list = [LineString([a, b]) for a, b in long_segs + connectors + lot41_walls + [shaw_close]]
    ls_list.append(LineString(brook_chain))

    clipped = []
    for ls in ls_list:
        inter = ls.intersection(frame_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame_poly.exterior)
    snapped = _snap_dangles(clipped, max_gap=4.0)
    faces = list(polygonize(union_all(snapped, grid_size=0.05)))

    non_mask = []
    dropped_mask = 0
    dropped_known = defaultdict(int)
    for poly in faces:
        if poly.is_empty or poly.area < 15.0:
            continue
        ac_nom = poly.area * (C.M_PER_PT ** 2) / 4046.8564224
        if ac_nom < 0.02 or ac_nom > 1200.0:
            continue
        b0, b1, b2, b3 = [int(round(v)) for v in poly.bounds]
        b0, b1 = max(0, b0), max(0, b1)
        b2, b3 = min(mask_canvas.shape[1], b2 + 1), min(mask_canvas.shape[0], b3 + 1)
        if b2 > b0 and b3 > b1:
            sub_m = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
            pts = np.array([[x - b0, y - b1] for x, y in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(sub_m, [pts], 255)
            tot = int(np.count_nonzero(sub_m))
            if tot > 0 and (np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub_m) / tot) >= 0.55:
                dropped_mask += 1
                continue
        rp = poly.representative_point()
        drop_reason = None
        for name, pred in DROP_FACES:
            if pred(poly, rp):
                drop_reason = name
                break
        if drop_reason:
            dropped_known[drop_reason] += 1
            continue
        non_mask.append(poly)

    print(f"Faces: raw={len(faces)}, dropped_mask={dropped_mask}, dropped_known={dict(dropped_known)}, kept={len(non_mask)}")
    return pg, non_mask


def _calc_acres_utm(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    p_utm = G.clean_polygonal(Polygon(ext, holes))
    return G.geodesic_acres(G.to_geo(p_utm))


def _render_qa(pg, parcels_out, exp_lots, tf):
    qsc = 1.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels_out:
        pts = np.array([[x * qsc, y * qsc] for x, y in p["rings"][0]], dtype=np.int32)
        lc = p["lot_canon"]
        if p["is_partial"]:
            col = (255, 200, 100)    # cyan-blue = partial (5-28 north/south of I-95)
        elif lc and lc in exp_lots:
            col = (110, 215, 110)    # green = exact 2022 roll match
        elif lc:
            col = (90, 220, 255)     # yellow = map lot without standalone roll land row (23-3)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (150, 50, 0), 2)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels_out:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * qsc), int(rp.y * qsc)
        lbl = p["lot_canon"] or "?"
        if p["lot_raw"] == "P/O MAP 5 LOT 28":
            lbl = "P/O 28"
        fs = 0.42 if poly.area < 4000 else 0.55
        cv2.putText(blended, lbl, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, lbl, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 160), 1, cv2.LINE_AA)

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)
    print(f"Saved {out_png} ({blended.shape[1]}x{blended.shape[0]})")

    # Zoomed QA crops for dense clusters & south border
    zooms = {
        f"{SHEET}_qa_37_45.png": (1520, 1500, 1840, 1680),
        f"{SHEET}_qa_31_35.png": (360, 1460, 810, 1650),
        f"{SHEET}_qa_29.png": (1480, 210, 1820, 740),
        f"{SHEET}_qa_po28.png": (1780, 700, 2330, 1640),
        f"{SHEET}_qa_11_13.png": (760, 130, 1060, 730),
    }
    for fname, (x0, y0, x1, y1) in zooms.items():
        crop = blended[int(y0 * qsc):int(y1 * qsc), int(x0 * qsc):int(x1 * qsc)]
        cv2.imwrite(os.path.join(C.QA_DIR, fname), crop)
        print(f"Saved {os.path.join(C.QA_DIR, fname)}")


def main():
    C.ensure_dirs()
    tf = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))[SHEET]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]

    pg, faces = extract_faces()
    tree = STRtree(faces)

    assigned = {}
    used_faces = set()
    misses = []
    for ax, ay, lc, lr, is_part, note in ANCHORS:
        pt = Point(ax, ay)
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if not hits:
            misses.append((ax, ay, lc, lr))
            continue
        best = min(hits, key=lambda i: faces[i].area)
        if best in assigned:
            raise RuntimeError(f"Face {best} matched by multiple anchors: {assigned[best][0]} and {lc} at ({ax},{ay})")
        assigned[best] = (lc, lr, is_part, note)
        used_faces.add(best)

    unmatched_faces = [i for i in range(len(faces)) if i not in used_faces]
    if misses or unmatched_faces:
        print("MISSES:", misses)
        for i in unmatched_faces:
            rp = faces[i].representative_point()
            ac = _calc_acres_utm(faces[i], tf)
            print(f"UNMATCHED FACE {i}: rep=({rp.x:.1f},{rp.y:.1f}) ac={ac:.3f} bounds={tuple(round(v,1) for v in faces[i].bounds)}")
        raise SystemExit(1)

    parcels_out = []
    by_lot_ac = defaultdict(float)
    for i in sorted(assigned.keys(), key=lambda idx: (assigned[idx][0], not assigned[idx][2])):
        lc, lr, is_part, note = assigned[i]
        poly = faces[i]
        ac_calc = _calc_acres_utm(poly, tf)
        by_lot_ac[lc] += ac_calc
        rings = [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
        for h in poly.interiors:
            rings.append([[round(x, 2), round(y, 2)] for x, y in h.coords])
        parcels_out.append({
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "is_partial": is_part,
            "note": note,
            "rings": rings,
        })

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "parcels": parcels_out,
    }
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {len(parcels_out)} parcels ({len(by_lot_ac)} unique lots) to {out_path}")

    # Reconciliation & area check
    matched_keys = sorted(k for k in by_lot_ac if k in exp_lots)
    missing_keys = sorted(k for k in exp_lots if k not in by_lot_ac)
    extra_keys = sorted(k for k in by_lot_ac if k not in exp_lots)
    print(f"\n2022 roll match: {len(matched_keys)}/{len(exp_lots)} unique lots")
    print(f"Missing roll lots ({len(missing_keys)}): {missing_keys}")
    print(f"Map lots not in 2022 roll ({len(extra_keys)}): {extra_keys}")

    print("\nArea check (calc_acres via transforms['M05'] vs 2022 taxacres):")
    outliers = []
    for lc in sorted(by_lot_ac.keys()):
        ac_c = by_lot_ac[lc]
        recs = exp_lots.get(lc) or []
        prim = [r for r in recs if not r.get("is_sub_acct")]
        tac = prim[0]["taxacres"] if prim else None
        if tac and tac > 0:
            ratio = ac_c / tac
            if ratio < 0.85 or ratio > 1.15:
                outliers.append((lc, ac_c, tac, ratio))
        else:
            ratio = None
        if ratio is None or ratio < 0.85 or ratio > 1.15:
            print(f"  {lc:8s} calc={ac_c:7.3f}  tax={str(tac):7s}  ratio={f'{ratio:.3f}' if ratio else 'N/A'}")
    print(f"Total area-ratio outliers (<0.85 or >1.15): {len(outliers)}")

    _render_qa(pg, parcels_out, exp_lots, tf)


if __name__ == "__main__":
    main()
