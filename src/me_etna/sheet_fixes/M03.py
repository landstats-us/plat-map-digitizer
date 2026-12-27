"""Reproducible vector extraction & verification script for Etna, ME Tax Map M03
(Map-3-2022.pdf, Perry Land Surveying, June 17, 2022).

Fixes relative to raw extract_sheet.py output (47 raw polys, 3 multi-label, 34/55 roll):
  1. Uses the true outer drawing neatline (48.5, 22.8, 2346.0, 1704.7) instead of
     FRAME_RECT_PT (y1=1613.64) so the southern P/O MAP 1 LOT 6 notch and SE
     P/O MAP 1 LOT 16 extend cleanly down to the MAP 3 / MAP 1 boundary.
  2. Recovers short black w=1.02 parcel boundary segments (< 25 pt diagonal) connected
     to dangling parcel endpoints (closing Ball Hill Rd along 10-6/7/8/16 and Dunham Rd
     stubs near y=226/689).
  3. Bridges the 3 Dunham Rd east-side parcel stubs (18, 8-1, 7) that stop 4.3-6.5 pt
     short of Dunham Rd centerline (exceeding default max_gap=4.0).
  4. Splits the 17-5 / 17-5-1 / 17-5-2 multi-label face along the vector gray driveway
     curves (col=0.6, w=0.72) and the black vertical line at x~1430.9, retaining the
     0.494 ac private driveway strip inside parent lot 17-5 (yielding 17-5=10.81 vs
     11.06 ac, 17-5-1=6.41 vs 6.41 ac, 17-5-2=2.24 vs 2.00 ac).
  5. Clips M03 parcels cleanly along the exact adjacent-sheet mask boundaries
     (amber=M05, cyan=M04, salmon=M01) and excludes adjacent-sheet overlays, the
     West Plymouth Rd ROW strip, and the Town of Plymouth west margin.
  6. Recovers ALL 3 huge P/O cross-sheet faces previously dropped by the >120 ac
     unlabeled filter:
       - P/O MAP 1 LOT 6 (west of Ball Hill Rd, incl. south notch) -> target_map_num="1", lot_canon="6"
       - P/O MAP 1 LOT 6 (center, east of Ball Hill Rd)            -> target_map_num="1", lot_canon="6"
       - P/O MAP 1 LOT 16 (SE, east of Dunham Rd)                  -> target_map_num="1", lot_canon="16"
     and tags the stepped white peninsula of Lot 1 (west of cyan M04 mask) as
     lot_canon="1", is_partial=True so clip_merge.py dissolves it into 3-1.
  7. Assigns Lot 22-2 (8.97 ac) as lot_canon="22", lot_raw="22-2", is_partial=True so
     it dissolves with Lot 22 (101.90 ac) into 3-22 (roll acct 675: 003-022&022-002,
     106.0 ac; combined 110.87 ac, ratio 1.046).
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_ETNA_DIR = os.path.dirname(SCRIPT_DIR)
if ME_ETNA_DIR not in sys.path:
    sys.path.insert(0, ME_ETNA_DIR)

import config as C  # noqa: E402
import geo_utils as G  # noqa: E402

SHEET = "M03"
MAP_NUM = "3"
MAP_CODE = "03"

# Outer drawing neatline of Map-3-2022.pdf (upright rotated 2592x1728 pt coords)
SHEET_RECT_PT = (48.5, 22.8, 2346.0, 1704.7)

# Adjacent-sheet filled overlay mask colors (rounded to 2 decimals)
MASK_COLORS = {
    "M05": (1.0, 0.75, 0.0),   # amber (north)
    "M04": (0.0, 0.54, 0.72),  # cyan (east)
    "M01": (1.0, 0.62, 0.49),  # salmon (south)
}

PARCEL_COLORS = {
    (0.29, 0.58, 0.44),  # teal
}

# Verified 1-to-1 seed points inside every M03 parcel face (upright PDF pt).
# Schema: (seed_x, seed_y, lot_canon, lot_raw, is_partial, target_map_num, note)
PARCEL_SEEDS: list[tuple[float, float, str, str, bool, str | None, str]] = [
    # West edge: Lot 9 cluster
    (168.4, 242.9, "9-2", "9-2", False, None, ""),
    (323.4, 222.2, "9-1", "9-1", False, None, ""),
    (241.1, 365.9, "9", "9", False, None, ""),
    # Lot 10 cluster (west of Ball Hill Rd)
    (374.0, 212.7, "10", "10", False, None, ""),
    (389.6, 350.4, "10-1", "10-1", False, None, ""),
    (445.0, 400.0, "10-10", "10-10", False, None, ""),
    (439.5, 317.4, "10-10-1", "10-10-1", False, None, ""),
    (466.7, 317.1, "10-2", "10-2", False, None, ""),
    (510.7, 322.6, "10-3", "10-3", False, None, ""),
    (599.5, 265.8, "10-4", "10-4", False, None, ""),
    (730.1, 252.2, "10-5", "10-5", False, None, ""),
    (665.1, 405.4, "10-6", "10-6", False, None, "split from raw multi-label face id=8 via Ball Hill Rd w=1.02 stub"),
    (709.0, 439.7, "10-7", "10-7", False, None, "split from raw multi-label face id=8 via Ball Hill Rd w=1.02 stubs"),
    (707.5, 538.8, "10-8", "10-8", False, None, "split from raw multi-label face id=8 via Ball Hill Rd w=1.02 stub"),
    (709.6, 620.9, "10-9", "10-9", False, None, ""),
    (719.0, 792.4, "24", "24", False, None, ""),
    # Central: Lots 15, 16, 17 cluster
    (838.0, 187.9, "15-1", "15-1", False, None, ""),
    (969.9, 179.0, "15", "15", False, None, ""),
    (1029.2, 426.6, "16", "16", False, None, "split from raw id=8; encompasses unmapped 2021 split 3-16-1 (acct 418, 51.0 ac; 16+16-1=151.0 ac)"),
    (1302.0, 529.5, "17A", "17A", False, None, ""),
    (1353.2, 297.6, "17", "17", False, None, ""),
    (1401.9, 298.3, "17-12", "17-12", False, None, "split from raw multi-label face id=0"),
    (1462.0, 293.2, "17-9", "17-9", False, None, ""),
    (1504.0, 283.4, "17-11", "17-11", False, None, ""),
    (1439.6, 464.1, "17-10", "17-10", False, None, "split from raw multi-label face id=0"),
    (1379.0, 745.5, "17-1", "17-1", False, None, ""),
    (1382.0, 806.3, "17-2", "17-2", False, None, ""),
    (1382.9, 872.7, "17-3", "17-3", False, None, ""),
    (1376.4, 935.4, "17-4", "17-4", False, None, ""),
    (1258.3, 985.0, "17-5", "17-5", False, None, "split from raw multi-label face id=42 via driveway curves + x~1430.9 line; retains driveway strip"),
    (1497.9, 955.2, "17-5-1", "17-5-1", False, None, "split from raw multi-label face id=42 via north driveway curve"),
    (1500.0, 1018.0, "17-5-2", "17-5-2", False, None, "split from raw multi-label face id=42 via south driveway curve + x~1430.9 line"),
    (1414.8, 1047.8, "17-6", "17-6", False, None, ""),
    (1402.6, 1098.5, "17-7", "17-7", False, None, ""),
    (1416.0, 1145.0, "17-8", "17-8", False, None, ""),
    # East of Dunham Rd: Lots 18, 8-1, 7..2, 19..22-2
    (1568.0, 315.0, "18", "18", False, None, "split from raw multi-label face id=0 via Dunham Rd east-side bridge"),
    (1585.0, 458.0, "8-1", "8-1", False, None, "split from raw multi-label face id=0 via Dunham Rd east-side bridges"),
    (1700.0, 445.0, "7", "7", False, None, "split from raw id=0/Dunham Rd east-side bridges"),
    (1692.1, 525.8, "6", "6", False, None, ""),
    (1706.8, 594.7, "5", "5", False, None, ""),
    (1696.8, 667.5, "4", "4", False, None, ""),
    (1685.9, 806.3, "3", "3", False, None, ""),
    (1675.4, 923.4, "2", "2", False, None, ""),
    (1710.1, 330.4, "19", "19", False, None, ""),
    (1760.9, 212.1, "20-1", "20-1", False, None, ""),
    (1804.9, 217.0, "20", "20", False, None, ""),
    (1857.2, 449.1, "21-3", "21-3", False, None, ""),
    (1913.8, 445.0, "21", "21", False, None, ""),
    (1932.0, 206.2, "21-2", "21-2", False, None, ""),
    (1890.1, 800.6, "21-4", "21-4", False, None, ""),
    (2004.6, 822.0, "21-5", "21-5", False, None, "labeled 21-5 on Map 3 (17.0 ac); no matching account in 2022 or 2026 tax roll"),
    (1982.1, 163.6, "22-1", "22-1", False, None, ""),
    (2070.0, 364.0, "22", "22", True, None, "combined roll acct 675 (003-022&022-002, 106.0 ac) with lot 22-2"),
    (2154.4, 119.7, "22", "22-2", True, None, "lot 22-2; combined with 3-22 in roll acct 675 (003-022&022-002, 106.0 ac)"),
    # Lot 23 (south-central, north of M01 seam)
    (967.5, 1458.1, "23", "23", False, None, "roll acct 880 (003-023, 40.0 ac)"),
    # Cross-sheet partial of M03 Lot 1 (stepped peninsula west of cyan M04 mask)
    (1900.0, 960.0, "1", "P/O 1", True, None, "west peninsula of 3-1 extending from cyan M04 mask (3-1 main body + label '1' lie on M04)"),
    # Huge cross-sheet P/O MAP 1 parcels (previously dropped by >120 ac blank filter)
    (475.6, 994.7, "6", "P/O MAP 1 LOT 6", True, "1", "P/O MAP 1 LOT 6 west of Ball Hill Rd incl. southern notch (x=624..834)"),
    (1025.5, 1142.4, "6", "P/O MAP 1 LOT 6", True, "1", "P/O MAP 1 LOT 6 center, east of Ball Hill Rd to Dunham Rd"),
    (1824.0, 1325.9, "16", "P/O MAP 1 LOT 16", True, "1", "P/O MAP 1 LOT 16 southeast corner, east of Dunham Rd to M04 mask"),
]

# Dunham Rd east-side stub endpoints that stop 4.3-6.5 pt short of Dunham Rd centerline
DUNHAM_STUB_POINTS = [
    (1546.14, 404.28),  # south line of lot 18
    (1547.40, 427.44),  # north line of lot 8-1
    (1550.58, 489.60),  # south line of lot 8-1 / north line of lot 7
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


def _get_dangles(lines: list[LineString]) -> Counter:
    deg: Counter = Counter()
    for l in lines:
        cs = list(l.coords)
        deg[(round(cs[0][0], 1), round(cs[0][1], 1))] += 1
        deg[(round(cs[-1][0], 1), round(cs[-1][1], 1))] += 1
    return deg


def _snap_dangles(ls_list: list[LineString], max_gap: float = 4.0) -> list[LineString]:
    deg = _get_dangles(ls_list)
    tree = STRtree(ls_list)
    bridges = []
    for i, l in enumerate(ls_list):
        cs = list(l.coords)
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


def _utm_area_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    p = Polygon(ext, holes).buffer(0)
    return p.area / 4046.8564224


def _extend_curve(pts: list[tuple[float, float]], ext_start: float = 2.0, ext_end: float = 10.0) -> LineString:
    """Extend endpoints of a polyline along its terminal tangent vectors."""
    dx0, dy0 = pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]
    L0 = math.hypot(dx0, dy0)
    dx1, dy1 = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
    L1 = math.hypot(dx1, dy1)
    return LineString(
        [(pts[0][0] + ext_start * dx0 / L0, pts[0][1] + ext_start * dy0 / L0)]
        + pts
        + [(pts[-1][0] + ext_end * dx1 / L1, pts[-1][1] + ext_end * dy1 / L1)]
    )


def _extract_faces(pdf_path: str):
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = SHEET_RECT_PT
    frame_poly = box(fx0, fy0, fx1, fy1)

    mask_geoms: dict[str, list[Polygon]] = {k: [] for k in MASK_COLORS}
    mask_canvas = np.zeros((int(math.ceil(pg.rect.height)), int(math.ceil(pg.rect.width))), dtype=np.uint8)
    long_lines: list[LineString] = []
    short_black: list[tuple[float, list, pymupdf.Rect]] = []
    drive_paths: list[list[tuple[float, float]]] = []
    vert_1752: LineString | None = None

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

        if fill is not None:
            for mk, mc in MASK_COLORS.items():
                if fill == mc:
                    pts = [segs[0][0]] + [s[1] for s in segs]
                    if len(pts) >= 3:
                        cv2.fillPoly(mask_canvas, [np.array(pts, dtype=np.int32)], 255)
                        p = Polygon(pts).buffer(0)
                        if not p.is_empty:
                            mask_geoms[mk].append(p)
                    break
            continue

        diag = math.hypot(r.width, r.height)
        if col in PARCEL_COLORS:
            for a, b in segs:
                long_lines.append(LineString([a, b]))
        elif col == (0.0, 0.0, 0.0) and w == 1.02:
            if diag >= 25.0:
                for a, b in segs:
                    long_lines.append(LineString([a, b]))
            else:
                if len(segs) == 1 and 1429.0 < r.x0 < 1433.0 and 1004.0 < r.y0 < 1008.0 and 15.0 < diag < 16.0:
                    vert_1752 = LineString([segs[0][0], segs[0][1]])
                short_black.append((diag, segs, r))
        elif col == (0.6, 0.6, 0.6) and w == 0.72 and 1405.0 < r.x0 < 1415.0 and 978.0 < r.y0 < 985.0 and len(segs) >= 10:
            drive_paths.append([segs[0][0]] + [s[1] for s in segs])

    assert len(drive_paths) == 2, f"Expected 2 gray driveway curves for 17-5-1/17-5-2, found {len(drive_paths)}"
    assert vert_1752 is not None, "Expected vertical line at x~1430.9 splitting 17-5 from 17-5-2"

    # Extend both driveway curves cleanly to 17-4 on the west and Dunham Rd on the east.
    # The 0.494 ac driveway strip between them belongs to parent lot 17-5 and is unioned in below.
    drive_paths.sort(key=lambda pts: pts[0][1])  # north curve first
    drive_n_ext = _extend_curve(drive_paths[0], ext_start=2.0, ext_end=10.0)
    drive_s_ext = _extend_curve(drive_paths[1], ext_start=2.0, ext_end=10.0)

    # Extend vert_1752 slightly north to intersect south driveway curve ONLY (not north curve!)
    # and south to hit 17-6 line.
    vc = sorted(list(vert_1752.coords), key=lambda p: p[1])  # north, south
    vert_1752_ext = LineString([(vc[0][0], vc[0][1] - 1.5), (vc[1][0], vc[1][1] + 4.0)])

    # Iteratively pull in short w=1.02 line segments connected to dangling parcel endpoints
    added_short: list[LineString] = []
    used_idx: set[int] = set()
    for _ in range(5):
        deg = _get_dangles(long_lines + added_short)
        dpts = [Point(xy) for xy, c in deg.items() if c == 1]
        dtree = STRtree(dpts)
        new_count = 0
        for idx, (diag, segs, r) in enumerate(short_black):
            if idx in used_idx or len(segs) > 2:
                continue
            ls = LineString([segs[0][0]] + [s[1] for s in segs])
            p0, p1 = Point(ls.coords[0]), Point(ls.coords[-1])
            h0 = any(dpts[int(j)].distance(p0) < 0.5 for j in dtree.query(p0.buffer(0.6)))
            h1 = any(dpts[int(j)].distance(p1) < 0.5 for j in dtree.query(p1.buffer(0.6)))
            if h0 or h1:
                added_short.append(ls)
                used_idx.add(idx)
                new_count += 1
        if new_count == 0:
            break

    # Clip parcel lines to frame
    clipped: list[LineString] = []
    for ls in long_lines + added_short:
        inter = ls.intersection(frame_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)

    # Explicitly bridge the 3 Dunham Rd east-side stubs (lots 18, 8-1, 7) straight to Dunham Rd,
    # overshooting by 0.5 pt so grid_size=0.05 snap-rounding always nodes the intersection cleanly.
    dunham_candidates = [
        l for l in clipped
        if l.bounds[0] < 1555 and l.bounds[2] > 1535 and l.bounds[1] < 510 and l.bounds[3] > 380 and l.length > 10
    ]
    dunham_bridges: list[LineString] = []
    for sx, sy in DUNHAM_STUB_POINTS:
        p = Point(sx, sy)
        best_d, best_q = 12.0, None
        for l in dunham_candidates:
            if l.distance(p) < 0.5:
                continue
            q = nearest_points(p, l)[1]
            if q.x < sx - 2.0 and p.distance(q) < best_d:
                best_d = p.distance(q)
                best_q = q
        assert best_q is not None, f"Failed to find Dunham Rd bridge for ({sx}, {sy})"
        dx, dy = best_q.x - sx, best_q.y - sy
        ll = math.hypot(dx, dy)
        dunham_bridges.append(LineString([(sx + 0.5 * (-dx / ll), sy + 0.5 * (-dy / ll)), (best_q.x + 0.5 * (dx / ll), best_q.y + 0.5 * (dy / ll))]))
        print(f"  Dunham bridge: ({sx:.2f}, {sy:.2f}) -> ({best_q.x:.2f}, {best_q.y:.2f}) ({best_d:.2f} pt)")

    # General dangle snap (<= 4.0 pt) on parcel lines + 17-5 split lines
    clipped_all = clipped + dunham_bridges + [frame_poly.exterior]
    snapped = _snap_dangles(clipped_all, max_gap=4.0)
    # Also ensure lot 8-1 SE corner (1622.52, 491.94) nodes into lot 7's north line (0.043 pt gap)
    snapped.append(LineString([(1622.50, 491.40), (1622.54, 492.40)]))
    snapped.extend([drive_n_ext, drive_s_ext, vert_1752_ext])

    # Add adjacent-sheet mask outer boundaries AFTER snapping parcel lines
    for mk, gs in mask_geoms.items():
        u = unary_union([g.buffer(0.3) for g in gs]).buffer(-0.3)
        b = u.boundary.intersection(frame_poly)
        for g in (b.geoms if hasattr(b, "geoms") else [b]):
            if isinstance(g, LineString) and g.length > 1.0:
                snapped.append(g)

    noded = union_all(snapped, grid_size=0.05)
    faces = list(polygonize(noded))
    return pg, faces, mask_canvas, dunham_bridges


def _mask_fraction(poly: Polygon, mask_canvas: np.ndarray) -> float:
    H, W = mask_canvas.shape
    b0, b1, b2, b3 = [int(round(v)) for v in poly.bounds]
    b0, b1 = max(0, b0), max(0, b1)
    b2, b3 = min(W, b2 + 1), min(H, b3 + 1)
    if b2 <= b0 or b3 <= b1:
        return 0.0
    sub = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
    pts = np.array([[x - b0, y - b1] for x, y in poly.exterior.coords], dtype=np.int32)
    cv2.fillPoly(sub, [pts], 255)
    tot = int(np.count_nonzero(sub))
    if tot == 0:
        return 0.0
    return float(np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub)) / tot


def _round_ring(coords) -> list[list[float]]:
    out = []
    for x, y in coords:
        p = [round(float(x), 2), round(float(y), 2)]
        if not out or p != out[-1]:
            out.append(p)
    if len(out) >= 2 and out[0] != out[-1]:
        out.append(list(out[0]))
    return out


def _render_qa(pg: pymupdf.Page, parcels: list[dict], dropped: list[tuple[Polygon, float, str]], out_png: str):
    sc = 0.9
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p.get("target_map_num") == "1":
            col = (220, 140, 220)   # purple = cross-sheet P/O to Map 1
            bcol = (140, 0, 140)
        elif p["lot_canon"] == "21-5":
            col = (80, 180, 255)    # orange = labeled not in roll
            bcol = (0, 90, 200)
        elif p["is_partial"]:
            col = (230, 210, 90)    # cyan-yellow = partial (3-1, 3-22/22-2)
            bcol = (140, 110, 0)
        else:
            col = (110, 215, 110)   # green = exact 2022 roll match
            bcol = (0, 120, 0)
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, bcol, 2)

    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p.get("target_map_num") == "1":
            lbl = f"P/O 1-{p['lot_canon']}"
        elif p["lot_raw"] == "22-2":
            lbl = "22-2->22"
        elif p["lot_canon"] == "1":
            lbl = "P/O 3-1"
        else:
            lbl = p["lot_canon"]
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(blended, lbl, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 130), 1, cv2.LINE_AA)

    # Legend
    leg = [
        ((110, 215, 110), "M03 exact roll match"),
        ((230, 210, 90), "M03 partial (3-1, 3-22/22-2)"),
        ((220, 140, 220), "Cross-sheet P/O -> Map 1"),
        ((80, 180, 255), "Labeled, not in roll (21-5)"),
    ]
    lx, ly = int(2353 * sc), int(515 * sc)
    for i, (c, txt) in enumerate(leg):
        y0 = ly + i * 22
        cv2.rectangle(blended, (lx, y0), (lx + 16, y0 + 14), c, -1)
        cv2.rectangle(blended, (lx, y0), (lx + 16, y0 + 14), (40, 40, 40), 1)
        cv2.putText(blended, txt, (lx + 22, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.imwrite(out_png, blended)
    print(f"Saved QA image: {out_png} ({blended.shape[1]}x{blended.shape[0]})")


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    C.ensure_dirs()
    tf = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))[SHEET]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    roll22 = json.load(open(C.TAX_ROLL_2022_JSON))
    by_pid22 = {
        r["parcelid"].upper(): r
        for r in roll22["records"]
        if r.get("map_lot") and r["parcelid"]
    }

    pg, faces, mask_canvas, _ = _extract_faces(C.pdf_path(SHEET))

    # Filter adjacent-sheet masks first
    non_mask_faces: list[tuple[Polygon, float]] = []
    for f in faces:
        if f.is_empty or f.area < 15.0:
            continue
        mf = _mask_fraction(f, mask_canvas)
        if mf >= 0.55:
            continue
        ac = _utm_area_acres(f, tf)
        if ac >= 0.05:
            non_mask_faces.append((f, ac))

    # Match seed points 1-to-1 to smallest containing non-mask face
    geoms = [f for f, _ in non_mask_faces]
    tree = STRtree(geoms)
    face_to_seeds: dict[int, list[int]] = {}
    for si, (sx, sy, lc, lraw, is_p, tmn, note) in enumerate(PARCEL_SEEDS):
        pt = Point(sx, sy)
        cands = [int(i) for i in tree.query(pt) if geoms[int(i)].contains(pt)]
        assert cands, f"Seed {si} ({lc} / {lraw}) at ({sx}, {sy}) fell inside NO non-mask face!"
        best = min(cands, key=lambda i: geoms[i].area)
        assert best not in face_to_seeds, (
            f"Face {best} (ac={non_mask_faces[best][1]:.3f}) hit by TWO seeds: "
            f"{PARCEL_SEEDS[face_to_seeds[best][0]][:4]} and {(sx, sy, lc, lraw)}!"
        )
        face_to_seeds[best] = [si]

    # Absorb the 0.494 ac private driveway strip (between north/south gray curves) into parent lot 17-5.
    drive_pt = Point(1501.8, 994.8)
    drive_cands = [int(i) for i in tree.query(drive_pt) if geoms[int(i)].contains(drive_pt)]
    assert len(drive_cands) == 1, f"Expected 1 driveway strip face at (1501.8, 994.8), got {len(drive_cands)}"
    drive_fi = drive_cands[0]
    assert drive_fi not in face_to_seeds, "Driveway strip overlapped a seeded parcel!"

    parcels = []
    dropped = []
    for fi, (poly, ac) in enumerate(non_mask_faces):
        if fi == drive_fi:
            continue
        if fi not in face_to_seeds:
            if ac >= 0.15:
                rp = poly.representative_point()
                dropped.append((poly, ac, f"rep=({rp.x:.1f},{rp.y:.1f}) bounds={tuple(round(v,1) for v in poly.bounds)}"))
            continue
        si = face_to_seeds[fi][0]
        _, _, lc, lraw, is_p, tmn, note = PARCEL_SEEDS[si]
        if lc == "17-5":
            merged = unary_union([poly, non_mask_faces[drive_fi][0]]).buffer(0)
            assert merged.geom_type == "Polygon", f"Expected contiguous Polygon for 17-5 + driveway, got {merged.geom_type}"
            poly = merged
            ac = _utm_area_acres(poly, tf)
        rings = [_round_ring(poly.exterior.coords)] + [_round_ring(h.coords) for h in poly.interiors]
        rec = {
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "is_partial": is_p,
            "note": note,
            "rings": rings,
        }
        if tmn is not None:
            rec["target_map_num"] = tmn
        parcels.append((rec, ac))

    # Sort deterministically
    parcels.sort(key=lambda t: (t[0].get("target_map_num") or MAP_NUM, t[0]["lot_canon"], -t[1]))
    parcel_dicts = [r for r, _ in parcels]

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(
            {"sheet": SHEET, "map_num": MAP_NUM, "map_code": MAP_CODE, "parcels": parcel_dicts},
            f,
            indent=2,
        )
    print(f"Wrote {len(parcel_dicts)} parcels to {out_json}")

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(pg, parcel_dicts, dropped, out_png)

    # Report dropped non-mask faces >= 0.15 ac
    print(f"\n=== Dropped non-mask faces >= 0.15 ac ({len(dropped)}) ===")
    for _, ac, desc in sorted(dropped, key=lambda t: -t[1]):
        print(f"  ac={ac:7.3f} {desc}")

    # Dissolve by (target_map_num or MAP_NUM, lot_canon) to verify calc_acres vs 2022 taxacres
    by_pid_calc: dict[str, float] = {}
    by_pid_parts: dict[str, list[str]] = {}
    for rec, ac in parcels:
        pid = f"{rec.get('target_map_num') or MAP_NUM}-{rec['lot_canon'].upper()}"
        by_pid_calc[pid] = by_pid_calc.get(pid, 0.0) + ac
        by_pid_parts.setdefault(pid, []).append(f"{rec['lot_raw']}({ac:.2f})")

    print(f"\n=== Area comparison vs 2022 tax roll ({len(by_pid_calc)} unique target PIDs) ===")
    outliers = []
    for pid in sorted(by_pid_calc.keys()):
        calc = by_pid_calc[pid]
        r22 = by_pid22.get(pid)
        tac = r22["taxacres"] if r22 else None
        ratio = calc / tac if (tac and tac > 0) else None
        flag = ""
        if r22 is None:
            flag = " [NO ROLL ACCT]"
        elif ratio is not None and (ratio < 0.85 or ratio > 1.25):
            flag = " [OUTLIER]"
            outliers.append((pid, calc, tac, ratio))
        tac_s = f"{tac:7.2f}" if tac is not None else "    N/A"
        rat_s = f"{ratio:5.3f}" if ratio is not None else "  N/A"
        parts_s = f"  parts={','.join(by_pid_parts[pid])}" if len(by_pid_parts[pid]) > 1 else ""
        print(f"  {pid:12s} calc={calc:7.3f} tax={tac_s} ratio={rat_s}{flag}{parts_s}")

    exp_pids = {f"{MAP_NUM}-{k.upper()}" for k in exp["lots"].keys()}
    m3_pids = {p for p in by_pid_calc if p.startswith(f"{MAP_NUM}-")}
    matched = sorted(exp_pids & m3_pids)
    missing = sorted(exp_pids - m3_pids)
    extra = sorted(m3_pids - exp_pids)
    print(f"\n=== M03 2022 Roll Summary ===")
    print(f"  Total output polygons: {len(parcel_dicts)} (M03={sum(1 for r in parcel_dicts if not r.get('target_map_num'))}, P/O->M01={sum(1 for r in parcel_dicts if r.get('target_map_num') == '1')})")
    print(f"  Unique M03 PIDs:       {len(m3_pids)}")
    print(f"  Matched 2022 roll:     {len(matched)}/{len(exp_pids)}")
    print(f"  Missing from M03:      {missing}")
    print(f"  Extra (not in roll):   {extra}")
    print(f"  Area outliers (<0.85 or >1.25): {outliers}")


if __name__ == "__main__":
    main()
