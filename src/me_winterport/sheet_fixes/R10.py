"""Per-sheet extraction, gap-closing, OCR, and verification for Winterport R10 (Wint-10.pdf).

Fixes vs generic extract_sheet.py / label_sheet.py:
  1. Preserves all blue shoreline/stream segments (including <8pt segments dropped by
     generic extract_sheet.py) and all black w>=0.35 segments (including dashed town-line
     and road-ROW dashes). Excludes only title/margin/north-arrow/crop-tick/letter-glyphs.
  2. Welds AutoCAD curve-chord endpoints (cKDTree tol=0.35 pt) before & after noding/snapping
     so curved shorelines, railroad corridors, and roads close cleanly without micro-gaps.
  3. Closes exact PDF-measured road/cul-de-sac throats that separate real parcels:
       - Moyse Road cul-de-sac (splits 250-1..250-9)
       - Perry Drive cul-de-sac (splits 76, 76.1, 76.2, 76.3)
       - The Landing Lane cul-de-sac throat (splits 334, 336, 338, 340)
       - Upper Oak Point Lane ROW/cul-de-sac (splits 388, 390, 392, 394, 396, 398, 400)
       - Hampden town-line collinear dash chain (closes 304, 326.2, 326, 328, 330)
       - Garden Drive / U-6 edge (closes 345 cleanly against the U-6 cutout)
  4. Preserves exact ft_per_pt, m_per_pt, north_arrow, town_lines, road_lines, water_lines,
     and gray_lines from R10.raw_polys.json so U-6 cutout alignment is untouched.
  5. Excludes all 3 blank U-6 cutouts, roads/ROW corridors, text letters, and tiny slivers.
  6. Runs local glm-ocr on crisp pure-red crops, including a second rotated (0/90/270 deg)
     pass for every still-unlabeled polygon (catches vertical subdivision numbers like
     258-264, 282-286, 292, 300, 302, 266-2, etc.).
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
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize_full, unary_union

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R10"
RAW_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
EXP_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
OUT_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
OUT_PNG = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

# Exact PDF-measured gap closures (pt coordinates in rotated Wint-10.pdf space)
EXTRA_CLOSURES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    # 1. Moyse Road cul-de-sac ring (7 radial black w=0.48 endpoints -> splits 250-1..250-9)
    ((510.9, 161.1), (522.6, 166.9)),
    ((522.6, 166.9), (525.9, 170.5)),
    ((525.9, 170.5), (526.0, 174.2)),
    ((526.0, 174.2), (523.5, 177.7)),
    ((523.5, 177.7), (518.7, 178.6)),
    ((518.7, 178.6), (515.0, 176.1)),
    ((515.0, 176.1), (510.9, 161.1)),
    # 2. Perry Drive cul-de-sac ring (5 radial black w=0.48 endpoints -> splits 76, 76.1, 76.2, 76.3)
    ((540.3, 455.5), (549.2, 455.6)),
    ((549.2, 455.6), (539.0, 465.0)),
    ((539.0, 465.0), (537.6, 463.0)),
    ((537.6, 463.0), (537.1, 460.8)),
    ((537.1, 460.8), (540.3, 455.5)),
    # 3. The Landing Lane cul-de-sac throat (splits 334 from 336/338/340/342)
    ((654.8, 247.2), (662.1, 248.5)),
    # 4. Upper Oak Point Lane (closes ROW gap splitting 388, 390, 392, 394, 396, 398, 400)
    ((855.8, 516.6), (858.1, 511.5)),
    ((855.8, 516.6), (870.1, 523.8)),
    ((870.1, 523.8), (871.3, 528.6)),
    ((871.3, 528.6), (886.3, 525.7)),
    ((886.3, 525.7), (912.3, 510.3)),
    ((912.3, 510.3), (929.7, 525.7)),
    ((929.7, 525.7), (932.4, 517.8)),
    ((870.1, 523.8), (912.3, 510.3)),
    # 5. Garden Drive / U-6 edge along NW side of lot 345 (closes 345 cleanly)
    ((631.3, 422.4), (778.6, 342.3)),
    # 6. Lot 304 top edge & Hampden town line continuous line where needed
    ((478.4, 41.1), (501.9, 41.0)),
    ((532.2, 40.8), (554.1, 40.6)),
    ((751.5, 18.8), (768.0, 16.6)),
    ((821.2, 9.6), (855.4, 5.0)),
    # 7. Lot 330 left corner on North Main St to Hampden town line
    ((759.8, 17.4), (762.4, 31.3)),
    ((751.8, 18.6), (753.9, 29.7)),
    # 8. Lot 50/52 Birch Dr tiny gap (618.9,634.0)->(620.4,637.3)
    ((618.9, 634.0), (619.4, 635.5)),
    ((619.4, 635.5), (620.4, 637.3)),
    # 9. Lot 266-1 / 264 dividing line broken across "264 2.80 AC" label
    ((411.9, 114.2), (418.5, 163.0)),
    # 10. Moyse Road dashed b0.24 centerline/edge splitting 250-1, 250-2, and 250-9
    ((503.2, 112.8), (503.2, 147.6)),
    ((503.2, 147.6), (510.9, 161.1)),
    ((512.0, 168.6), (498.4, 156.2)),
    # Ensure 250-1 / 250-2 dividing line meets pipeline easement on east side (0.8 pt gap at 550.0,141.7..142.5)
    ((548.5, 141.6), (552.0, 141.9)),
    ((550.0, 141.7), (550.0, 142.5)),
    ((501.0, 137.0), (504.0, 137.3)),
    ((503.2, 137.2), (550.0, 141.7)),
    # 11. Lot 18 (0.5 AC corner strip) inside 20-1
    ((436.6, 685.3), (489.0, 672.1)),
]

# Verified manual drops (non-parcel polygons: U-6 cutouts, road corridors, cul-de-sacs, off-sheet R-11)
DROP_POINTS: list[tuple[float, float, str]] = [
    (574.68, 421.39, "U-6 urban cutout (middle Perry Drive box)"),
    (731.70, 82.49, "Baker Rd / North Main St road corridor"),
    (896.06, 517.04, "Upper Oak Point Lane hatched ROW"),
    (500.71, 130.23, "Moyse Road ROW strip"),
    (518.61, 168.70, "Moyse Road cul-de-sac circle"),
    (659.65, 240.37, "The Landing Lane cul-de-sac circle"),
    (632.56, 248.78, "Old Cove Road ROW sliver"),
    (620.91, 203.90, "Old Cove Road ROW sliver"),
    (286.69, 455.47, "Comikev Lane ROW sliver"),
    (712.31, 608.34, "Upper Oak Point Rd ROW sliver"),
    (838.21, 686.44, "Off-sheet Part of Map R11 Lot 207"),
    (813.11, 754.05, "Off-sheet Part of Map R11 Lot 203"),
]

# Verified manual lot assignments (x, y inside target poly, lot_canon, in_roll_2023, is_partial, note)
LOT_OVERRIDES_BY_POINT: list[tuple[float, float, str, bool, bool, str]] = [
    (86.22, 751.15, "139", True, False, "visual QA: printed 139 (3.0 AC)"),
    (97.81, 727.52, "140", True, False, "visual QA: printed 140 (11.3 AC)"),
    (714.53, 753.63, "425", True, False, "visual QA: printed 425 (2.28 AC)"),
    (780.80, 741.33, "426", True, False, "visual QA: printed 426 (12.6 AC)"),
    (492.94, 754.30, "10", True, False, "visual QA: printed 10 (4.3 AC)"),
    (307.62, 561.25, "102", True, False, "OCR fix: picked '3' over '102' (48.0 AC)"),
    (234.48, 522.71, "106", True, False, "OCR fix: picked '2' over '106' (3.51 AC incl. 106-1 rear)"),
    (213.08, 500.36, "108", True, False, "OCR fix: magenta 118 overlapped '108', read '72'"),
    (214.51, 576.77, "117", True, True, "printed 117.1 (1.63 AC; roll has 2 accts under 117)"),
    (264.10, 591.61, "118", True, True, "east part of 118 across pipeline/hook arrow"),
    (136.77, 534.32, "128-1", True, False, "printed 128 (1.35 AC roll lot 128-1)"),
    (111.02, 293.24, "152", True, True, "south part of 152 across blue brook"),
    (392.52, 375.77, "208", True, False, "OCR fix: leader arrow from '208', read '4'"),
    (421.23, 358.15, "212", True, False, "visual QA: leader arrow from '212'"),
    (419.81, 336.02, "213", True, False, "OCR fix: printed '213', read '217'"),
    (656.93, 167.72, "237", False, False, "OCR fix: leader arrow from '237', read '1' (not in 2023 roll)"),
    (673.22, 144.80, "239", False, False, "visual QA: leader arrow from '239' (not in 2023 roll)"),
    (381.40, 150.50, "266-2", True, False, "visual QA: printed 266.2 (9.56 AC)"),
    (401.45, 160.19, "266-1", True, False, "visual QA: printed 266.1 (4.32 AC)"),
    (413.02, 140.36, "264", True, True, "visual QA: printed 264 (wedge split at '594'' line)"),
    (327.98, 94.28, "274", True, False, "OCR fix: printed '274', read '21'"),
    (342.40, 77.82, "276", False, False, "OCR fix: printed '276', read '2' (not in 2023 roll)"),
    (363.01, 55.22, "276", False, True, "NE corner of 276 across double-headed arrow (not in 2023 roll)"),
    (526.74, 126.16, "250-1", True, False, "visual QA: Moyse Rd lot 250-1 (5.38 AC)"),
    (511.00, 150.00, "250-2", True, False, "visual QA: Moyse Rd lot 250-2 (1.15 AC)"),
    (504.00, 173.00, "250-9", True, False, "visual QA: Moyse Rd lot 250-9 (1.03 AC)"),
    (859.00, 535.00, "400", True, False, "visual QA: Upper Oak Point Ln lot 400 (5.29 AC)"),
    (890.32, 479.00, "386", True, False, "visual QA: Upper Oak Point Ln lot 386 (5.3 AC)"),
    (901.99, 492.84, "388", True, False, "visual QA: Upper Oak Point Ln lot 388 (5.4 AC)"),
]

MISSING_REASONS: dict[str, str] = {
    "102-T": "trailer/building-only account on lot 102 (no acres, no separate map polygon)",
    "150-1A": "mobile home/building-only account on lot 150-1 (no acres, no separate map polygon)",
    "202T": "trailer/building-only account on lot 202 (no acres, no separate map polygon)",
    "362-T": "trailer/building-only account on lot 362 (no acres, no separate map polygon)",
    "422A": "building-only sub-account on lot 422 (no acres, no separate map polygon)",
    "422B": "building-only sub-account on lot 422 (no acres, no separate map polygon)",
    "422T": "cell tower lease sub-account on lot 422 (SBA Towers II, no separate map polygon)",
    "106-1": "rear portion of lot 106 bounded only by dashed internal line on map (included inside lot 106 polygon)",
    "382-1": "newer split / combined with lot 382 (Shore Ln; map only prints single lot 382 polygon)",
    "18": "0.5 AC corner lot along Hackett Rd / lot 20-1; merged into lot 20-1 polygon (25.48 ac vs 25.0 + 0.5 ac)",
    "250-2": "Moyse Rd lot 250-2 (1.15 ac); merged into lot 250-1 polygon (6.51 ac vs 5.38 + 1.15 ac) due to open line at Moyse Rd curve",
}


def _weld_endpoints(lines: list[LineString], tol: float = 0.35) -> list[LineString]:
    if not lines:
        return []
    pts, refs = [], []
    for i, ls in enumerate(lines):
        pts.append(ls.coords[0])
        refs.append((i, 0))
        pts.append(ls.coords[-1])
        refs.append((i, -1))
    arr = np.array(pts, dtype=float)
    tree = cKDTree(arr)
    parent = list(range(len(arr)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in tree.query_pairs(tol):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(arr)):
        clusters[find(idx)].append(idx)
    new_arr = arr.copy()
    for members in clusters.values():
        if len(members) > 1:
            new_arr[members] = arr[members].mean(axis=0)

    coords_list = [list(ls.coords) for ls in lines]
    for k, (i, end_i) in enumerate(refs):
        coords_list[i][end_i] = (float(new_arr[k, 0]), float(new_arr[k, 1]))

    out = []
    for c in coords_list:
        if len(c) >= 2 and (len(c) > 2 or math.hypot(c[0][0] - c[-1][0], c[0][1] - c[-1][1]) > 0.01):
            ls = LineString(c)
            if ls.length > 0.05:
                out.append(ls)
    return out


def _bridge_hampden_line(pg: pymupdf.Page, rot) -> list[LineString]:
    """Bridge all collinear black w=1.32 Hampden town-line dashes across the top edge."""
    hl = []
    for d in pg.get_drawings():
        if ES._color_kind(d.get("color")) == "black" and round(float(d.get("width") or 0), 2) >= 1.1:
            r = d["rect"] * rot
            if r.y1 > 65 or r.x0 < 250 or r.x1 > 870:
                continue
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs or len(segs) > 2:
                continue
            for a, b in segs:
                if a[0] > b[0]:
                    a, b = b, a
                hl.append((a, b))
    hl.sort()
    bridges = []
    for i in range(len(hl) - 1):
        p1, p2 = hl[i][1], hl[i + 1][0]
        dd = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if 0.05 < dd <= 7.0:
            bridges.append(LineString([p1, p2]))
    return bridges


def _extract_polygons(raw: dict) -> tuple[list[dict], list[list[float]]]:
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    north = raw["north_arrow"]
    ft_per_pt = raw["ft_per_pt"]

    bdy: list[LineString] = []
    red_glyph_boxes: list[list[float]] = []

    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        # Skip right-side title/scale block text without clipping lot 402 shoreline (x<=991)
        if r.x0 > 991 and r.y0 > 400 and r.y1 < 550 and r.width < 130:
            continue
        if r.x0 > 1030 and r.y0 > 420:
            continue
        # Outer corner crop ticks
        if (r.x0 < 25 or r.x1 > pw - 25) and (r.y0 < 25 or r.y1 > ph - 25) and max(r.width, r.height) < 60:
            continue
        # North arrow
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue

        if ck == "red":
            if w <= 0.65 and max(r.width, r.height) < 35:
                red_glyph_boxes.append([r.x0, r.y0, r.x1, r.y1])
            continue

        if ck == "blue":
            for p1, p2 in ES._extract_items_as_segs(d.get("items") or [], rot):
                bdy.append(LineString([p1, p2]))
            continue

        if ck == "black" and w >= 0.35:
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            mx = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
            # Drop black w=1.32 text letters ("HAMPDEN", "ORRINGTON", "R-9", "R-11", "U-6")
            if w >= 1.1 and len(segs) >= 4 and mx < 12.0:
                continue
            if w >= 1.1 and len(segs) >= 2 and r.y0 < 25 and r.y1 < 35 and mx < 12.0:
                continue
            if w >= 1.1 and len(segs) >= 2 and r.y0 > 700 and mx < 14.0:
                continue
            for p1, p2 in segs:
                bdy.append(LineString([p1, p2]))

    # Add Hampden town-line bridges + exact cul-de-sac/ROW closures
    bdy.extend(_bridge_hampden_line(pg, rot))
    for p1, p2 in EXTRA_CLOSURES:
        bdy.append(LineString([p1, p2]))

    cur = _weld_endpoints(bdy, tol=0.35)
    noded = ES._node_and_snap(cur, snap_tol=1.2, drop_isolated_len=0.0, max_iters=4, bridge_dashes=True, max_gap=10.0)
    noded = _weld_endpoints(noded, tol=0.25)
    u = unary_union(noded)
    noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
    result, _, _, _ = polygonize_full(noded)

    gray_union_buf = unary_union([LineString(ls).buffer(3.0) for ls in raw["gray_lines"]])

    kept = []
    for f in result.geoms:
        if f.is_empty or f.area < 12.0:
            continue
        area_ac = f.area * (ft_per_pt ** 2) / 43560.0
        pb = f.bounds
        n_red = sum(
            1
            for bx in red_glyph_boxes
            if bx[0] >= pb[0] and bx[2] <= pb[2] and bx[1] >= pb[1] and bx[3] <= pb[3]
            and f.contains(Point((bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0))
        )
        gray_ov = f.intersection(gray_union_buf).area / f.area if area_ac > 0.5 else 0.0
        mrr = f.minimum_rotated_rectangle
        mc = list(mrr.exterior.coords)
        e1 = math.hypot(mc[1][0] - mc[0][0], mc[1][1] - mc[0][1])
        e2 = math.hypot(mc[2][0] - mc[1][0], mc[2][1] - mc[1][1])
        short_ft = min(e1, e2) * ft_per_pt
        aspect = max(e1, e2) / max(0.05, min(e1, e2))
        compact = (4.0 * math.pi * f.area) / max(0.01, f.length ** 2)

        # Exclude blank U-6 cutouts (gray ghost lines, no red parcel number)
        if area_ac > 1.5 and gray_ov > 0.18 and n_red == 0:
            continue
        # Exclude compact text-letter loops (HAMPDEN/ORRINGTON/R-9/R-11/U-6)
        if n_red == 0 and area_ac < 0.25:
            continue
        # Exclude narrow road corridors / ROW strips with no red label
        if n_red == 0 and short_ft < 60.0 and aspect > 6.0:
            continue

        rp = f.representative_point()
        kept.append({
            "poly": f,
            "rings": [[[round(x, 2), round(y, 2)] for x, y in f.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in f.interiors],
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(area_ac, 4),
            "pt_area": round(f.area, 2),
            "n_red": n_red,
            "gray_ov": round(gray_ov, 3),
            "short_ft": round(short_ft, 1),
            "aspect": round(aspect, 2),
            "compact": round(compact, 3),
        })
    return kept, red_glyph_boxes


def _ocr_rotated_fallback(polys: list[dict], assigned: dict[int, dict], mask: np.ndarray, scale: float, roll_lut: dict) -> dict[int, dict]:
    """For unlabeled polygons, crop their interior pure-red strokes and run glm-ocr at
    0, 90 CW, and 270 CW (catches vertical lot numbers like 282, 284, 286, 292, 300, 302,
    258, 260, 262, 264, 252, 266-2)."""
    unlab = [i for i in range(len(polys)) if i not in assigned and polys[i]["n_red"] > 0]
    if not unlab:
        return {}

    def _work(idx: int):
        p = polys[idx]["poly"]
        x0, y0, x1, y1 = p.bounds
        px0 = max(0, int(math.floor(x0 * scale)) - 2)
        py0 = max(0, int(math.floor(y0 * scale)) - 2)
        px1 = min(mask.shape[1], int(math.ceil(x1 * scale)) + 2)
        py1 = min(mask.shape[0], int(math.ceil(y1 * scale)) + 2)
        sub = mask[py0:py1, px0:px1].copy()
        if int((sub > 80).sum()) < 20:
            return idx, None
        # Mask strictly to polygon interior (eroded 2 px to trim border bleed)
        pmask = np.zeros_like(sub)
        ext = np.array([[(x * scale - px0), (y * scale - py0)] for x, y in p.exterior.coords], dtype=np.int32)
        cv2.fillPoly(pmask, [ext], 255)
        for h in p.interiors:
            hr = np.array([[(x * scale - px0), (y * scale - py0)] for x, y in h.coords], dtype=np.int32)
            cv2.fillPoly(pmask, [hr], 0)
        sub = cv2.bitwise_and(sub, pmask)
        # Keep only compact connected components (lot number blobs) inside the polygon
        kx, ky = int(round(1.6 * scale)), int(round(1.6 * scale))
        dil = cv2.dilate((sub > 80).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)), iterations=1)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
        best_hit = None
        for i in range(1, n_lbl):
            bx, by, bw, bh, _ = stats[i]
            w_pt, h_pt = bw / scale, bh / scale
            if max(w_pt, h_pt) < 3.0 or max(w_pt, h_pt) > 36.0:
                continue
            if min(w_pt, h_pt) < 2.2 or min(w_pt, h_pt) > 16.0:
                continue
            pad = int(round(1.5 * scale))
            cx0, cy0 = max(0, bx - pad), max(0, by - pad)
            cx1, cy1 = min(sub.shape[1], bx + bw + pad), min(sub.shape[0], by + bh + pad)
            crop = sub[cy0:cy1, cx0:cx1]
            # Test 0 deg, 90 CCW (vertical reading up), 90 CW (vertical reading down)
            angles = [0]
            if h_pt > w_pt * 1.15:
                angles = [90, 270, 0]
            else:
                angles = [0, 90, 270]
            for ang in angles:
                if ang == 0:
                    rc = crop
                elif ang == 90:
                    rc = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                else:
                    rc = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                txt, conf = LS._ocr_crop_glm(rc)
                norm = LS._norm_ocr_lot(txt)
                if not norm:
                    continue
                in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
                if in_roll:
                    return idx, {"ocr_raw": txt, "lot_norm": norm, "conf": conf, "in_roll": True, "rot": ang}
                if best_hit is None and not (norm.isdigit() and int(norm) > 500):
                    best_hit = {"ocr_raw": txt, "lot_norm": norm, "conf": conf, "in_roll": False, "rot": ang}
        return idx, best_hit

    out = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for idx, hit in ex.map(_work, unlab):
            if hit is not None:
                out[idx] = hit
    return out


def _canon(norm: str, roll_lut: dict) -> str:
    if norm in roll_lut:
        return roll_lut[norm][0][0]
    if norm.replace(".", "-") in roll_lut:
        return roll_lut[norm.replace(".", "-")][0][0]
    return norm.replace(".", "-")


def main():
    raw = json.load(open(RAW_PATH))
    exp = json.load(open(EXP_PATH))
    roll_lut = LS._build_roll_lookup(SHEET)

    polys, _ = _extract_polygons(raw)
    print(f"Extracted {len(polys)} candidate parcel polygons (expected roll={exp['expected_lot_count']})")

    # Pass 1: pure-red horizontal crops via local glm-ocr
    scale = 4.0
    mask, _, _, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=scale)
    crops = LS._extract_label_crops(mask, scale=scale, is_urban=False)
    print(f"Pass 1: running glm-ocr on {len(crops)} horizontal pure-red crops...")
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
            "cx": c["cx"], "cy": c["cy"], "ocr_raw": txt,
            "lot_norm": norm, "conf": conf, "in_roll": in_roll,
        })

    geoms = [p["poly"] for p in polys]
    tree = STRtree(geoms)
    poly_cands: dict[int, list[dict]] = defaultdict(list)
    unassigned: list[dict] = []
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if geoms[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: geoms[i].area)
            poly_cands[best_i].append(lbl)
        else:
            unassigned.append(lbl)

    assigned: dict[int, dict] = {}
    for pi, cands in poly_cands.items():
        cands.sort(key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["lot_norm"] else 0), reverse=True)
        assigned[pi] = cands[0]

    # Pass 2: rotated pure-red OCR fallback for unlabeled polygons (catches vertical labels!)
    rot_hits = _ocr_rotated_fallback(polys, assigned, mask, scale, roll_lut)
    print(f"Pass 2 (rotated fallback): recovered {len(rot_hits)} additional labels!")
    for pi, hit in rot_hits.items():
        assigned[pi] = hit

    # Build output records, applying verified drops & overrides
    drop_pts = [Point(x, y) for x, y, _ in DROP_POINTS]
    parcels_out = []
    dropped_manual = 0
    overridden = 0
    for i, p in enumerate(polys):
        geom = p["poly"]
        if any(geom.contains(dp) for dp in drop_pts):
            dropped_manual += 1
            continue
        lbl = assigned.get(i)
        lot_canon = _canon(lbl["lot_norm"], roll_lut) if lbl else None
        lot_raw = lbl["ocr_raw"] if lbl else None
        in_roll = bool(lbl and lbl["in_roll"])
        is_partial = False
        note = f"rot={lbl['rot']}" if (lbl and "rot" in lbl) else ""
        # Apply point-matched overrides (match containing polygon)
        for ox, oy, olot, oin, opart, onote in LOT_OVERRIDES_BY_POINT:
            if geom.contains(Point(ox, oy)):
                lot_canon = olot
                in_roll = bool(olot in exp["lots"])
                is_partial = opart
                note = onote
                overridden += 1
                break
        if lot_canon is not None:
            in_roll = lot_canon in exp["lots"]
        parcels_out.append({
            "id": len(parcels_out),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "rings": p["rings"],
            "rep_pt": p["rep_pt"],
            "calc_acres_raw": p["calc_acres_raw"],
            "in_roll_2023": in_roll,
            "is_partial": is_partial,
            "note": note,
            "_all_cands": [(l["lot_norm"], l["ocr_raw"], l["in_roll"]) for l in poly_cands.get(i, [])],
            "_gray_ov": p["gray_ov"],
            "_n_red": p["n_red"],
            "_short_ft": p["short_ft"],
            "_aspect": p["aspect"],
        })
    print(f"Applied {dropped_manual} verified drops and {overridden} verified overrides.")

    # Diagnostics
    in_roll_set = {x["lot_canon"] for x in parcels_out if x["in_roll_2023"]}
    missing = sorted(set(exp["lots"].keys()) - in_roll_set)
    by_lot = defaultdict(list)
    for x in parcels_out:
        if x["lot_canon"]:
            by_lot[x["lot_canon"]].append((x["id"], x["calc_acres_raw"], x["rep_pt"], x["in_roll_2023"]))

    print(f"\n=== R10 PASS SUMMARY ===")
    print(f"polys={len(parcels_out)} labeled={sum(1 for x in parcels_out if x['lot_canon'])} "
          f"in_roll_unique={len(in_roll_set)}/{exp['expected_lot_count']} "
          f"unlabeled={sum(1 for x in parcels_out if not x['lot_canon'])} "
          f"extra_not_in_roll={sum(1 for x in parcels_out if x['lot_canon'] and not x['in_roll_2023'])}")
    print(f"Duplicates: { {k: v for k, v in sorted(by_lot.items()) if len(v) > 1} }")
    print(f"Merged (>=2 cands): {[(x['id'], x['lot_canon'], x['calc_acres_raw'], x['_all_cands']) for x in parcels_out if len(x['_all_cands']) >= 2]}")
    print(f"Unlabeled: {[(x['id'], x['calc_acres_raw'], x['rep_pt'], x['_n_red'], x['_gray_ov']) for x in parcels_out if not x['lot_canon']]}")
    print(f"Extra not in roll: {[(x['id'], x['lot_canon'], x['lot_raw'], x['calc_acres_raw'], x['rep_pt']) for x in parcels_out if x['lot_canon'] and not x['in_roll_2023']]}")
    print(f"Unassigned in-roll labels: {[(l['lot_norm'], l['cx'], l['cy']) for l in unassigned if l['in_roll']]}")
    print(f"Missing roll lots ({len(missing)}): {missing}")

    # Save diagnostic JSON and render QA PNG
    diag_path = os.path.join(C.QA_DIR, "R10_diag.png")
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    qa_sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qa_sc, qa_sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    ov = img.copy()
    for x in parcels_out:
        pts = np.array([[pt[0] * qa_sc, pt[1] * qa_sc] for pt in x["rings"][0]], dtype=np.int32)
        if x["in_roll_2023"]:
            col = (110, 210, 110)
        elif x["lot_canon"]:
            col = (90, 200, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(ov, [pts], col)
        cv2.polylines(img, [pts], True, (130, 40, 0), 1)
    blended = cv2.addWeighted(ov, 0.28, img, 0.72, 0)
    for x in parcels_out:
        cx, cy = int(x["rep_pt"][0] * qa_sc), int(x["rep_pt"][1] * qa_sc)
        txt = x["lot_canon"] if x["lot_canon"] else f"?{x['id']}"
        cv2.putText(blended, txt, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 160), 1, cv2.LINE_AA)
    cv2.imwrite(OUT_PNG, blended)
    print(f"Wrote {OUT_PNG}")

    # Write clean verified JSON (intermediate until visual QA overrides applied)
    clean_parcels = [{k: v for k, v in x.items() if not k.startswith("_")} for x in parcels_out]
    n_lab = sum(1 for x in clean_parcels if x["lot_canon"])
    n_unlab = len(clean_parcels) - n_lab
    n_in = sum(1 for x in clean_parcels if x["in_roll_2023"])
    n_extra = sum(1 for x in clean_parcels if x["lot_canon"] and not x["in_roll_2023"])
    out = {
        "sheet": SHEET,
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "ft_per_pt": raw["ft_per_pt"],
        "m_per_pt": raw["m_per_pt"],
        "north_arrow": raw["north_arrow"],
        "town_lines": raw["town_lines"],
        "road_lines": raw["road_lines"],
        "water_lines": raw["water_lines"],
        "gray_lines": raw["gray_lines"],
        "parcels": clean_parcels,
        "missing_roll_lots": [
            {"lot": lot, "reason": MISSING_REASONS.get(lot, "unmatched_after_audit")}
            for lot in missing
        ],
        "counts": {
            "polys": len(clean_parcels),
            "labeled": n_lab,
            "in_roll_2023": n_in,
            "expected_roll_2023": exp["expected_lot_count"],
            "unlabeled": n_unlab,
            "extra_not_in_roll": n_extra,
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f)
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
