"""Verified per-sheet fix script for Exeter, ME (Penobscot County, 23019) Tax Map 5 (M05).

Standalone runnable:
    python3 src/me_exeter/sheet_fixes/M05.py

Outputs:
    data/exeter/work/M05.verified.json
    qa/exeter/M05_verified.png

Summary of audited CAD fixes on Exeter_Map_5_2026.pdf (Plisga & Day, 1"=500'):
  1. Re-rasterizes exact PDF CAD boundary layers (PARCEL, PARCELS, BOUND, MATCH, ROW,
     TAXSTRM, UPDATE*) at 2 px/pt, excluding layer '0' (which holds only the 4 adjacent-
     sheet bubbles (8), (4), (6), (2) and 2 hook arrows) and bridging dashed CAD linework
     using exact vector endpoints:
       - West MATCH line (Map 4) [62..68]: closes p/o 4-42 (147.5 ac west of brook).
       - North MATCH line (Map 8) [69..77]: closes lot 55 (122.1 ac south of match line).
       - South MATCH line (Map 2) [163..165]: closes lot 2-1 and lot 2-A north strip.
       - DISCONT north/south lines [35..38, 134..140]: splits 46 (north) from 46-A (south)
         and closes lot 46-1 (0.83 ac on Stetson Rd); discontinued road strip dropped.
       - UPDATE99 dashed sides of 11-1 [267..272] extended to Folger Rd south ROW [7]:
         recovers lot 11-1 (3.22 ac; deed 200x757 ft = 3.48 ac roll) from lot 11.
       - Bottom frame/UPDATE93 closure for 2-A south of MATCH line (y <= 1715).
  2. Extracts ArialMT lot labels down to 9.5 pt (recovers '23-3' at 10.1 pt).
  3. Recovers unlabeled cemetery lot 37-1 (PID layer cross symbol, 3.81 ac vs 4.0 ac Town
     of Exeter roll acct 863).
  4. Normalizes map labels to match 2026 tax roll parcel IDs:
       - '10B' -> '10-13' (acct 798, 21.39 ac, 274 Tibbetts Rd; abuts 10-13-A).
       - '10-13A' -> '10-13-A' (acct 751, 4.94 ac, 260 Tibbetts Rd).
       - '2A' -> '2-A' (acct 761, 47.0 ac; north strip + south block across MATCH).
       - '46A' -> '46-A' (acct 907, 178.0 ac; south of DISCONT + west of 38 east of brook).
  5. Assigns cross-sheet p/o parcel: unlabeled 147.5 ac block west of TAXSTRM brook [48]
     and east of Map 4 MATCH line -> owner_sheet='M04', lot_canon='42', is_partial=True
     (Stonyvale Inc 4-42, 518.0 ac roll; M04 holds 383.7 ac -> combined 531.2 ac = 1.026x).
  6. Merges all CAD hook-arrow (z-arrow) and interior pond/corner polygons into their
     parent lots:
       - 55: interior pond east of 47 (2.21 ac).
       - 46: interior pond west of 43 (1.99 ac) + trapped pocket east of pond (0.99 ac).
       - 32-2: hooked L-parcel (2.80 ac) + hooked strip (0.40 ac) -> 6.49 ac vs 6.79 ac.
       - 16: corner sliver west of 16/15 line (0.23 ac) -> 37.84 ac vs 38.0 ac.
       - 17: hooked block north of French Stream (7.66 ac) -> 39.29 ac vs 39.0 ac.
       - 26: hooked meander north of 15/26 line (0.75 ac) -> 79.18 ac vs 79.0 ac.
       - 15: hooked southward stream loop (5.40 ac) + east corner (1.01 ac) -> 41.43 ac vs 37.0 ac.
       - 35: three hooked meanders north of 15/13 line (0.82, 0.33, 0.44 ac) across stream.
       - 6-1: UPDATE 2026 hooked block east of 6-1 (19.98 ac) -> 68.70 ac vs 30.0 ac roll.
       - 2-3: hooked east triangle (0.76 ac) -> 2.63 ac vs 2.05 ac roll.
       - 56-6: UPDATE 2025 hooked lots 56-7 (1.89 ac) + 56-10 (21.40 ac) -> 25.17 ac vs 19.5 ac.
  7. Keeps labeled lot 23-4 (11.12 ac, UPDATE 2025, not separately listed on 2026 roll).
  8. Drops non-parcel faces: 4 adjacent-sheet bubbles (layer '0'), 2 double-banked French
     Stream channel faces (0.49 ac, 0.08 ac), and the discontinued road strip between 46
     and 46-A.
  9. Resolves raster-dilation boundary overlaps so output has 0 invalid geometries and
     0 internal overlaps > 1 m^2, emitting one dict per Polygon (never dropping
     MultiPolygon parts).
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
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config as C  # noqa: E402
import geo_utils as G  # noqa: E402

SHEET = "M05"
MAP_NUM = "5"
MAP_CODE = "005"
RASTER_SC = 2.0
MIN_HOLE_PX2 = 1200.0
MIN_FACE_PX2 = 150.0
APPROX_EPS_PX = 1.5
BDY_LAYERS = {"PARCEL", "PARCELS", "BOUND", "MATCH", "ROW", "TAXSTRM"}
LOT_ID_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)*)$", re.I)

# Exact CAD bridge segments (PDF pt, y-down) closing dashed/open boundaries.
# Each endpoint comes directly from Exeter_Map_5_2026.pdf vector drawings.
CAD_BRIDGES = [
    # West MATCH line to Map 4 [62..68]
    ((549.84, 684.24), (554.64, 132.24)),
    # North MATCH line to Map 8 [69..77]
    ((1372.32, 44.88), (2049.84, 48.96)),
    # South MATCH line to Map 2 [163..165]
    ((637.44, 1519.92), (901.20, 1522.80)),
    # DISCONT north line (46 south edge) [35..38] meeting PARCEL [59] at (1207.20, 417.12)
    # and extending across 1-px corner gap to lot 38 east line at x~997.68
    ((997.68, 413.28), (1207.20, 417.12)),
    # DISCONT south line (46-A / 46-1 north edge) [134..140] meeting Stetson Rd west ROW [11]
    ((997.68, 420.24), (1359.84, 427.20)),
    # West cap of 46/46-A DISCONT corridor connecting lot 38 SE corner down to south DISCONT
    ((997.68, 413.28), (997.68, 420.24)),
    # Close tiny gap at 46-1 SE corner to Stetson Rd west ROW [11]
    ((1359.36, 455.76), (1359.84, 455.76)),
    # 11-1 UPDATE99 dashed sides [267..272] extended to Folger Rd south ROW [7]
    ((2072.16, 1258.56), (2049.13, 1152.05)),
    ((2044.08, 1264.80), (2021.02, 1158.15)),
    # 2-A UPDATE93 south border [249..250] closed at bottom of drawing
    ((872.64, 1710.24), (903.60, 1710.24)),
    # Ensure lot 38 east line stays closed right down to north DISCONT
    ((997.68, 410.0), (997.68, 413.5)),
]

# Audited point-in-polygon assignments / merges (PDF pt, y-down)
# Maps sample point -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
POINT_OVERRIDES = [
    # Recovered missing roll lots
    ((1960.5, 154.9), "M05", "55", "55", True, "Closed by north MATCH line to M08; roll 261 ac (continues as p/o 5-55 on M08)"),
    ((717.4, 1407.2), "M05", "2-1", "2-1", True, "Closed by south MATCH line to M02; roll 44 ac (continues as p/o 5-2-1 on M02)"),
    ((1342.3, 442.9), "M05", "46-1", "46-1", False, "Closed by DISCONT south line + PARCEL [150,151] + Stetson Rd ROW"),
    ((2044.9, 1198.6), "M05", "11-1", "11-1", False, "Split from lot 11 by bridging UPDATE99 dashed sides to Folger Rd ROW [7]"),
    ((1325.4, 321.0), "M05", "37-1", None, False, "Town of Exeter cemetery (PID cross symbol; roll acct 863, 4.0 ac, exempt)"),
    ((1282.2, 1063.1), "M05", "23-3", "23-3", False, "Label '23-3' at 10.1 pt (missed by 10.5 pt threshold in extract_sheet.py)"),

    # Cross-sheet p/o parcel (west of brook TAXSTRM [48] to Map 4 MATCH line)
    ((650.0, 400.0), "M04", "42", None, True, "Unlabeled 147.5 ac block west of TAXSTRM brook [48] abutting M04 4-42 (Stonyvale Inc, 518 ac roll; M04 holds 383.7 ac -> 531.2 ac = 1.026x)"),

    # 46-A south of DISCONT road (east of brook [48]; note lot 38 west wall x=895 separates 46 east vs 46-A west)
    ((1000.0, 467.3), "M05", "46-A", "46A", False, "Lot 46A normalized to roll 5-46-A (south of DISCONT road, east of TAXSTRM brook [48])"),

    # 2-A north strip (between 2/2-2 and MATCH line) and south block (UPDATE93)
    ((850.7, 1490.8), "M05", "2-A", "2A", False, "Lot 2A normalized to roll 5-2-A (north of MATCH line)"),
    ((837.5, 1601.0), "M05", "2-A", "2A", True, "Lot 2A normalized to roll 5-2-A (south of MATCH line, UPDATE93; M02 also shows this polygon labeled p/o 5-2)"),

    # Unlabeled interior ponds / trapped corners / CAD hook-arrow (z-arrow) parcels
    ((1434.8, 85.8), "M05", "55", None, True, "Interior pond/wetland (TAXSTRM) inside lot 55 east of lot 47"),
    ((1329.6, 257.4), "M05", "46", None, False, "Interior pond/wetland (TAXSTRM) inside lot 46 west of lot 43"),
    ((1352.5, 259.6), "M05", "46", None, False, "Trapped pocket of lot 46 between pond, lot 43, cemetery 37-1, and Stetson Rd"),
    ((1445.6, 607.7), "M05", "32-2", None, False, "Hooked L-shaped parcel merged into lot 32-2 per CAD z-arrow"),
    ((1418.6, 607.8), "M05", "32-2", None, False, "Hooked rectangular strip merged into lot 32-2 per CAD z-arrow"),
    ((1717.1, 933.4), "M05", "16", None, False, "Corner sliver west of 16/15 vertical line merged into lot 16 (37.84 vs 38.0 ac)"),
    ((1443.7, 968.2), "M05", "17", None, False, "Hooked block north of French Stream merged into lot 17 per CAD z-arrow (39.29 vs 39.0 ac)"),
    ((1731.6, 895.8), "M05", "26", None, False, "Hooked stream meander north of 15/26 line merged into lot 26 per CAD z-arrow (79.18 vs 79.0 ac)"),
    ((1827.4, 954.6), "M05", "15", None, False, "Hooked southward stream loop merged into lot 15 per CAD z-arrow"),
    ((1876.6, 935.1), "M05", "15", None, False, "Hooked corner east of 15/13 line merged into lot 15 per CAD z-arrow"),
    ((1776.0, 896.0), "M05", "35", None, True, "Hooked stream meander north of 15/35 line merged into lot 35 per CAD z-arrow"),
    ((2009.7, 922.0), "M05", "35", None, True, "Hooked west stream meander north of lot 13 merged into lot 35 per CAD z-arrow"),
    ((1955.6, 911.8), "M05", "35", None, True, "Hooked narrow stream meander north of lot 13 (west of 0.33 ac meander) merged into lot 35 per CAD z-arrow"),
    ((2068.0, 912.3), "M05", "35", None, True, "Hooked east stream meander north of lot 13 merged into lot 35 per CAD z-arrow"),
    ((968.8, 1013.3), "M05", "6-1", None, False, "Hooked block east of 6-1 merged into lot 6-1 per UPDATE 2026 z-arrow [6476] (combined 68.7 vs 30.0 ac roll)"),
    ((865.5, 1365.7), "M05", "2-3", None, False, "Hooked east triangle merged into lot 2-3 per CAD z-arrow [6446]"),

    # Hooked labeled lots not separately on 2026 roll -> merged into 56-6
    ((2051.7, 348.4), "M05", "56-6", "56-7", False, "Labeled 56-7, hooked into 56-6 per UPDATE 2025 z-arrow [6465] (not separately on 2026 roll)"),
    ((2036.3, 447.9), "M05", "56-6", "56-10", False, "Labeled 56-10, hooked into 56-6 per UPDATE 2025 z-arrow [6464] (not separately on 2026 roll)"),
]

# Label renames (for faces matched by embedded text)
LABEL_RENAMES = {
    "10B": ("10-13", "Map label '10B' matched to 2026 roll acct 798 (005-010-013, 21.39 ac, 274 Tibbetts Rd; abuts 10-13-A)"),
    "10-13A": ("10-13-A", "Map label '10-13A' normalized to roll parcel ID 5-10-13-A"),
    "2A": ("2-A", "Map label '2A' normalized to roll parcel ID 5-2-A"),
    "46A": ("46-A", "Map label '46A' normalized to roll parcel ID 5-46-A"),
    "23-4": ("23-4", "Drawn & labeled 23-4 on Map 5 (UPDATE 2025); no separate 2026 roll account (only 5-23-4A)"),
}

# Explicit non-parcel faces to drop (PDF pt inside face)
DROP_POINTS = [
    ((1346.0, 1023.8), "French Stream double-banked water channel"),
    ((1295.3, 1040.2), "French Stream double-banked water channel below dam"),
    ((1150.0, 419.0), "Discontinued road corridor between lots 46 and 46-A"),
    ((649.6, 204.0), "Double-banked TAXSTRM brook channel [49] on north edge of p/o 4-42"),
]


def _norm_lot(s: str) -> str:
    parts = []
    for p in re.split(r"[-.]", s.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _extract_segs(items):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif k == "re":
            r = it[1]
            c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((c[j], c[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
            for j in range(4):
                out.append((c[j], c[(j + 1) % 4]))
    return out


def _in_legend_or_title(x: float, y: float) -> bool:
    if x < 460 and y > 960:
        return True
    if x > 2200 and y > 1300:
        return True
    if x < 100 or x > 2500 or y < 30 or y > 1715:
        return True
    return False


def _poly_list(geom):
    g = G.clean_polygonal(geom)
    if g is None:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 0]


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_u = [G.pdf_pt_to_utm(px, py, tf) for px, py in poly.exterior.coords]
    hs_u = [[G.pdf_pt_to_utm(px, py, tf) for px, py in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_u, hs_u).area) / 4046.8564224


def _poly_utm_geom(poly: Polygon, tf: dict):
    ext_u = [G.pdf_pt_to_utm(px, py, tf) for px, py in poly.exterior.coords]
    hs_u = [[G.pdf_pt_to_utm(px, py, tf) for px, py in h.coords] for h in poly.interiors]
    return G.clean_polygonal(Polygon(ext_u, hs_u))


def _extract_labels(pg: pymupdf.Page):
    out = []
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp["text"].strip()
                if not txt:
                    continue
                bb = sp["bbox"]
                cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if _in_legend_or_title(cx, cy):
                    continue
                if sp["font"] == "ArialMT" and 9.5 <= sp["size"] <= 14.5:
                    if txt.lower() in ("legend", "sheet", "exeter"):
                        continue
                    m = LOT_ID_RE.match(txt)
                    if m:
                        out.append({
                            "text": txt,
                            "lot_canon": _norm_lot(m.group(1)),
                            "cx": cx,
                            "cy": cy,
                            "size": round(sp["size"], 1),
                        })
    return out


def _rasterize_faces(pg: pymupdf.Page, tf: dict) -> list[tuple[Polygon, float]]:
    W = int(math.ceil(pg.rect.width * RASTER_SC))
    H = int(math.ceil(pg.rect.height * RASTER_SC))
    ink = np.zeros((H, W), dtype=np.uint8)
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in BDY_LAYERS or ly.upper().startswith("UPD"):
            for a, b in _extract_segs(d.get("items") or []):
                cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                if _in_legend_or_title(cx, cy):
                    continue
                cv2.line(
                    ink,
                    (int(round(a[0] * RASTER_SC)), int(round(a[1] * RASTER_SC))),
                    (int(round(b[0] * RASTER_SC)), int(round(b[1] * RASTER_SC))),
                    255,
                    2,
                )
    for a, b in CAD_BRIDGES:
        cv2.line(
            ink,
            (int(round(a[0] * RASTER_SC)), int(round(a[1] * RASTER_SC))),
            (int(round(b[0] * RASTER_SC)), int(round(b[1] * RASTER_SC))),
            255,
            2,
        )

    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    white = 255 - ink_c
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), connectivity=4)

    faces = []
    for i in range(1, n_cc):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_FACE_PX2 or area > 0.35 * W * H:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:
            continue
        m = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        m[1:bh + 1, 1:bw + 1] = (cc[y:y + bh, x:x + bw] == i).astype(np.uint8)
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None or not cnts:
            continue
        hier = hier[0]
        ox, oy = x - 1, y - 1
        for ci, cnt in enumerate(cnts):
            if hier[ci][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX2:
                continue
            ap = cv2.approxPolyDP(cnt, APPROX_EPS_PX, True)
            if len(ap) < 3:
                continue
            ext = [(float(p[0][0] + ox) / RASTER_SC, float(p[0][1] + oy) / RASTER_SC) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / RASTER_SC, float(p[0][1] + oy) / RASTER_SC) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            # Restore half-stroke removed by thickness=2 rasterization; overlaps cleaned later.
            for poly in _poly_list(Polygon(ext, holes).buffer(0.5 / RASTER_SC, join_style=2)):
                ac = _poly_utm_acres(poly, tf)
                if ac < 0.02:
                    continue
                faces.append((poly, ac))
    return faces


def _close_ring(coords) -> list[list[float]]:
    pts = [[round(float(x), 2), round(float(y), 2)] for x, y in coords]
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts


def _resolve_overlaps(items: list[dict], tf: dict) -> list[dict]:
    """Eliminate raster-dilation overlaps so 0 pairs overlap > 1 m^2 in UTM."""
    # Smaller polygons keep their full boundary first (protects small house lots).
    items.sort(key=lambda d: (0 if d["lot_canon"] else 1, d["geom"].area))
    accepted = []
    accepted_geoms = []
    tree = None
    tree_n = 0
    for it in items:
        g = G.clean_polygonal(it["geom"])
        if g is None:
            continue
        if accepted_geoms:
            if tree is None or len(accepted_geoms) - tree_n >= 40:
                tree = STRtree(accepted_geoms)
                tree_n = len(accepted_geoms)
            hits = [int(h) for h in tree.query(g)] + list(range(tree_n, len(accepted_geoms)))
            ov = [accepted_geoms[h] for h in set(hits) if accepted_geoms[h].intersects(g)]
            if ov:
                g = G.clean_polygonal(g.difference(unary_union(ov)))
        for p in _poly_list(g):
            ac = _poly_utm_acres(p, tf)
            if ac < 0.02:
                continue
            d = dict(it)
            d["geom"] = p
            d["calc_acres_utm"] = round(ac, 3)
            accepted.append(d)
            accepted_geoms.append(p)
    return accepted


def _render_qa(pg: pymupdf.Page, parcels: list[dict], exp_lots: set[str], out_png: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET:
            col = (240, 190, 90)  # cross-sheet p/o: blue-teal
        elif p["lot_canon"] in exp_lots:
            col = (110, 210, 110)  # matched 2026 roll: green
        elif p["lot_canon"]:
            col = (90, 220, 255)   # labeled non-roll (23-4): yellow
        else:
            col = (120, 120, 240)  # unlabeled: red
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.33, img, 0.67, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"{p['owner_sheet']}:{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNK ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 22, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 150), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def build():
    C.ensure_dirs()
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    tf = raw["transform"]
    exp_lots = set(exp["lots"].keys())

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    faces = _rasterize_faces(pg, tf)
    labels = _extract_labels(pg)

    geoms = [f[0] for f in faces]
    tree = STRtree(geoms)

    # First assign explicit drops & point overrides
    dropped_idx = {}
    for pt, reason in DROP_POINTS:
        p = Point(pt)
        hits = [int(i) for i in tree.query(p) if geoms[int(i)].contains(p)]
        if not hits:
            raise RuntimeError(f"DROP point missed all faces: {pt} ({reason})")
        idx = min(hits, key=lambda i: geoms[i].area)
        dropped_idx[idx] = reason

    override_idx = {}
    for pt, osh, lc, lr, is_po, note in POINT_OVERRIDES:
        p = Point(pt)
        hits = [int(i) for i in tree.query(p) if geoms[int(i)].contains(p)]
        if not hits:
            raise RuntimeError(f"OVERRIDE point missed all faces: {pt} -> {osh}:{lc} ({note})")
        idx = min(hits, key=lambda i: geoms[i].area)
        if idx in override_idx and (override_idx[idx][0], override_idx[idx][1]) != (osh, lc):
            raise RuntimeError(f"Conflicting overrides on face {idx}: {override_idx[idx]} vs {(osh, lc)}")
        override_idx[idx] = (osh, lc, lr, is_po, note)

    # Assign embedded labels to faces
    face_labels = defaultdict(list)
    unmatched_labels = []
    for lbl in labels:
        p = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(p) if geoms[int(i)].contains(p)]
        if hits:
            idx = min(hits, key=lambda i: geoms[i].area)
            face_labels[idx].append(lbl)
        else:
            unmatched_labels.append(lbl)

    raw_items = []
    unlabeled_leftover = []
    multi_leftover = []
    for i, (poly, ac) in enumerate(faces):
        if i in dropped_idx:
            continue
        if i in override_idx:
            osh, lc, lr, is_po, note = override_idx[i]
            raw_items.append({
                "owner_sheet": osh,
                "lot_canon": lc,
                "lot_raw": lr,
                "is_partial": bool(is_po),
                "note": note,
                "geom": poly,
            })
            continue
        lls = face_labels.get(i, [])
        if not lls:
            rp = poly.representative_point()
            unlabeled_leftover.append((i, ac, (round(rp.x, 1), round(rp.y, 1))))
            continue
        if len(lls) > 1:
            multi_leftover.append((i, ac, [l["text"] for l in lls]))
        lbl = lls[0]
        lc_orig = lbl["lot_canon"]
        note = ""
        if lc_orig in LABEL_RENAMES:
            lc, note = LABEL_RENAMES[lc_orig]
        else:
            lc = lc_orig
        raw_items.append({
            "owner_sheet": SHEET,
            "lot_canon": lc,
            "lot_raw": lbl["text"],
            "is_partial": False,
            "note": note,
            "geom": poly,
        })

    # Union touching polygons sharing (owner_sheet, lot_canon) before overlap cleanup
    # so internal shared walls (e.g., 32-2 + hooks, 56-6 + 56-7 + 56-10) dissolve cleanly.
    grouped = defaultdict(list)
    for it in raw_items:
        grouped[(it["owner_sheet"], it["lot_canon"])].append(it)

    merged_items = []
    for (osh, lc), grp in grouped.items():
        if len(grp) == 1:
            merged_items.append(grp[0])
            continue
        u = G.clean_polygonal(unary_union([g["geom"] for g in grp]))
        # Prefer primary label (non-hooked) lot_raw and combine notes
        primary = sorted(grp, key=lambda g: (0 if g["lot_raw"] == lc else (1 if g["lot_raw"] else 2), -g["geom"].area))[0]
        notes = []
        for g in grp:
            if g["note"] and g["note"] not in notes:
                notes.append(g["note"])
        note_str = "; ".join(notes)
        # Keep every Polygon part (never drop MultiPolygon parts)
        parts = _poly_list(u)
        is_po = any(g["is_partial"] for g in grp) if len(parts) == 1 else True
        for p in parts:
            merged_items.append({
                "owner_sheet": osh,
                "lot_canon": lc,
                "lot_raw": primary["lot_raw"],
                "is_partial": is_po,
                "note": note_str,
                "geom": p,
            })

    # Eliminate raster-dilation boundary overlaps strictly (0 overlaps > 1 m^2)
    clean_items = _resolve_overlaps(merged_items, tf)

    # Re-dissolve touching pieces of same (owner_sheet, lot_canon) after overlap removal?
    # Skip if already minimal; just keep every Polygon cleanly ordered.
    clean_items.sort(key=lambda d: (0 if d["owner_sheet"] == SHEET else 1, d["lot_canon"] or "ZZZ", -d["calc_acres_utm"]))

    parcels = []
    for it in clean_items:
        p = it["geom"]
        rings = [_close_ring(p.exterior.coords)] + [_close_ring(h.coords) for h in p.interiors]
        # Recompute UTM area from the exact serialized rounded coordinates
        p_ser = Polygon(rings[0], rings[1:])
        ac_ser = round(_poly_utm_acres(p_ser, tf), 3)
        parcels.append({
            "owner_sheet": it["owner_sheet"],
            "lot_canon": it["lot_canon"],
            "lot_raw": it["lot_raw"],
            "map_acres": None,
            "calc_acres_utm": ac_ser,
            "is_partial": bool(it["is_partial"]),
            "note": it["note"],
            "rings": rings,
        })

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    payload = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f)

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(pg, parcels, exp_lots, out_png)

    # Validation checks on serialized JSON
    utm_geoms = [_poly_utm_geom(Polygon(p["rings"][0], p["rings"][1:]), tf) for p in parcels]
    invalid = sum(1 for g in utm_geoms if g is None or not g.is_valid or g.is_empty)
    ov_pairs = []
    st = STRtree(utm_geoms)
    for i, g in enumerate(utm_geoms):
        if g is None:
            continue
        for j in st.query(g):
            j = int(j)
            if j <= i or utm_geoms[j] is None:
                continue
            inter = g.intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_pairs.append((i, j, round(inter.area, 2), parcels[i]["lot_canon"], parcels[j]["lot_canon"]))

    m5_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"]}
    matched = m5_lots & exp_lots
    missing = sorted(exp_lots - m5_lots)
    extra = sorted(m5_lots - exp_lots)
    cross_sheet = [p for p in parcels if p["owner_sheet"] != SHEET]

    area_by_lot = defaultdict(float)
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            area_by_lot[p["lot_canon"]] += p["calc_acres_utm"]

    print(f"=== {SHEET} VERIFICATION SUMMARY ===")
    print(f"Wrote {out_json} ({len(parcels)} polygon records, {len(m5_lots)} unique M05 lots)")
    print(f"Wrote {out_png}")
    print(f"Unmatched labels: {len(unmatched_labels)} -> {unmatched_labels}")
    print(f"Multi-label faces left: {len(multi_leftover)} -> {multi_leftover}")
    print(f"Unlabeled faces left (not dropped/overridden): {len(unlabeled_leftover)} -> {unlabeled_leftover}")
    print(f"Dropped faces: {len(dropped_idx)}")
    for idx, rsn in sorted(dropped_idx.items()):
        print(f"  drop face {idx:3d} ({faces[idx][1]:.3f} ac): {rsn}")
    print(f"Matched 2026 roll lots: {len(matched)}/{len(exp_lots)}")
    print(f"Missing roll lots ({len(missing)}): {missing}")
    print(f"Extra M05 lots not in roll ({len(extra)}): {extra}")
    print(f"Cross-sheet p/o parcels ({len(cross_sheet)}):")
    for cp in cross_sheet:
        print(f"  {cp['owner_sheet']}:{cp['lot_canon']} ac={cp['calc_acres_utm']} partial={cp['is_partial']} note={cp['note']}")
    print(f"Invalid geometries: {invalid}")
    print(f"Internal overlaps > 1 m^2: {len(ov_pairs)}")
    for ov in ov_pairs[:10]:
        print(f"  OVERLAP: {ov}")

    print("\nArea-ratio outliers (>1.5x or <0.67x) across M05 roll lots:")
    for lc in sorted(matched):
        recs = exp["lots"][lc]
        tac = sum((r.get("taxacres") or 0) for r in recs)
        ac = area_by_lot[lc]
        if tac > 0:
            r = ac / tac
            if r > 1.5 or r < 0.67:
                print(f"  {lc:8s} calc={ac:7.3f} tax={tac:7.3f} ratio={r:.3f}")
    # Also print notable fixed lots for auditing
    print("\nKey audited lots:")
    for lc in ["1", "2", "2-1", "2-3", "2-A", "6-1", "10-13", "10-13-A", "11", "11-1", "13", "15", "16", "17", "23", "23-3", "24", "24-1", "26", "32-2", "35", "37", "37-1", "38", "43", "45", "46", "46-1", "46-A", "55", "56", "56-6"]:
        if lc in exp["lots"]:
            tac = sum((r.get("taxacres") or 0) for r in exp["lots"][lc])
            ac = area_by_lot.get(lc, 0.0)
            ratio = f"{ac/tac:.3f}" if tac > 0 else "-"
            print(f"  {lc:8s} calc={ac:7.3f} tax={tac:7.3f} ratio={ratio}")

    if invalid > 0:
        raise RuntimeError(f"Found {invalid} invalid geometries")
    if ov_pairs:
        raise RuntimeError(f"Found {len(ov_pairs)} internal overlaps > 1 m^2")


if __name__ == "__main__":
    build()
