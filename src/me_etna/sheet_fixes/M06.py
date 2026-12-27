"""Reproducible verified extractor for Etna, ME Tax Map M06 (Map-6-2022.pdf,
Perry Land Surveying, revised June 17, 2022).

Key sheet-specific fixes verified directly against Map-6-2022.pdf and the
2022 / 2026 commitment books:
  * M06 draws all fee parcel boundaries as black w=1.02 strokes (no teal color)
    and adjacent-sheet matchlines as colored mask outlines (w=0.72):
      - amber  (1.00,0.75,0.00): M05 overlap (west of 4, 5-1, 35, 36; P/O 5-28)
      - peach  (1.00,0.75,0.49): M08 overlap (north of 4, 5, 6, 8-5, 8-3, P/O 8-120, 21..24)
      - lime   (0.43,0.87,0.00): M07 overlap (NW corner)
      - olive  (0.72,0.72,0.00): M03 overlap (SW corner)
      - cyan   (0.00,0.54,0.72): M04 overlap (south of I-95 / Center Ln / Plymouth Rd)
    Adding the w=0.72 mask outlines closes every edge parcel cleanly while
    excluding all adjacent-sheet colored overlay faces.
  * Central Maine Power corridor lines are dashed gray (ignored automatically),
    so they never split underlying fee lots (4, 5, 10, 9, 37, 20, 26, 25, 23-2).
  * Recovers NW dashed Shadow Lane boundary (black-filled dash primitives)
    separating lots 4 (38.5 ac vs 37.0 ac), L-shaped 5-1 (94.3 ac vs 92.0 ac),
    and 5 (65.7 ac vs 79.6 ac) — eliminates the NW white gap.
  * Recovers short (diag < 25 pt) black w=1.02 boundary segments dropped by the
    generic extractor:
      - lot 14 SW end-cap (18.0 pt) -> punches clean hole out of lot 11
      - lots 10 / 9 connecting brook/woods segments (11.8, 24.3, 10.9 pt)
      - lot 23-1 north cap (18.0 pt)
  * Excludes the 3 Z-hook strokes with diag >= 25 pt (15<->16, 16<->32,
    30-1<->30); excludes the 25-1 Z-hook automatically via diag < 25 pt.
  * Merges Z-hooked lot 32 (72.95 ac, no roll account in 2022 or 2026) into
    lot 16 (39.84 ac) -> 112.79 ac vs 109.0 ac (2022 roll) / 104.65 ac (2026).
  * Keeps lot 15 (4.36 ac, Z-hooked to 16 in 2022) as its own polygon because
    it carries its own map label and exact 2026 account 006-015 (4.35 ac).
  * Keeps multi-lot map polygons separate with notes:
      - 2, 3, 11 (combined 2022/2026 acct 006-002-3&11 = 318.0 ac; map sum ~316.2 ac)
      - 19, 20-1 (combined 2022/2026 acct 006-019&020-001 = 23.0 ac; map sum ~25.5 ac)
  * Tags NW corner "P/O MAP 8 LOT 120" with target_map_num="8", lot_canon="120",
    is_partial=True.
  * Excludes Town of Carmel (east/notch), Dixmont/Carter road ROWs, and tiny
    border slivers.
"""
from __future__ import annotations
from collections import Counter
import json
import math
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, union_all
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import nearest_points, polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_ETNA_DIR = os.path.dirname(SCRIPT_DIR)
if ME_ETNA_DIR not in sys.path:
    sys.path.insert(0, ME_ETNA_DIR)

import config as C
import geo_utils as G

SHEET = "M06"
MAP_NUM = "6"
MAP_CODE = "06"

MASK_COLS = {
    (1.00, 0.75, 0.00),  # amber = M05
    (0.00, 0.54, 0.72),  # cyan  = M04
    (0.72, 0.72, 0.00),  # olive = M03
    (0.43, 0.87, 0.00),  # lime  = M07
    (1.00, 0.75, 0.49),  # peach = M08
}

# Verified interior anchor points (upright PDF pt) -> parcel metadata.
# Multi-entry list for same lot_canon is unioned into a single parcel geometry.
ANCHORS: list[dict] = [
    # --- NW block (recovered via M05/M08 mask outlines + Shadow Lane dashes) ---
    {"lot": "4", "pt": (520.0, 290.0), "note": "recovered NW lot bounded south by dashed Shadow Lane"},
    {"lot": "5-1", "pt": (350.0, 300.0), "note": "L-shaped lot (west strip + south of Shadow Lane)"},
    {"lot": "5-1", "pt": (510.0, 500.0), "note": "L-shaped lot (west strip + south of Shadow Lane)"},
    {"lot": "5", "pt": (750.0, 480.0), "note": "recovered NW lot (east of 4/5-1)"},
    # --- Shadow Lane / 8-* subdivision ---
    {"lot": "6", "pt": (930.0, 195.0)},
    {"lot": "7", "pt": (900.0, 275.0)},
    {"lot": "8-5", "pt": (1055.0, 80.0)},
    {"lot": "8-6", "pt": (1055.0, 120.0)},
    {"lot": "8-7", "pt": (1055.0, 165.0)},
    {"lot": "8-8", "pt": (1065.0, 192.0)},
    {"lot": "8-3", "pt": (1220.0, 195.0), "note": "parent lot of ON accounts 8-3-ON1/ON2/ON3 (Oak Dr)"},
    {"lot": "8-2", "pt": (1360.0, 210.0)},
    {"lot": "8-1", "pt": (1290.0, 248.0)},
    {"lot": "9-1", "pt": (1290.0, 278.0)},
    # --- Central-north (10/9 recovered via short brook/woods segments) ---
    {"lot": "10", "pt": (980.0, 460.0), "note": "split from 9 by recovered short black w=1.02 segments"},
    {"lot": "9", "pt": (1290.0, 470.0), "note": "split from 10 by recovered short black w=1.02 segments"},
    {"lot": "37", "pt": (1504.0, 505.0)},
    {"lot": "20", "pt": (1540.0, 598.0)},
    # --- Cross-sheet partial in north-central M06 ---
    {
        "lot": "120",
        "target_map_num": "8",
        "lot_raw": "P/O MAP 8 LOT 120",
        "is_partial": True,
        "pt": (1560.0, 313.0),
        "note": "P/O MAP 8 LOT 120 (008-120, 75.48 ac total)",
    },
    # --- NE / Dixmont Rd / Carter Rd / Mountain View Dr ---
    {"lot": "21", "pt": (1745.0, 125.0)},
    {"lot": "22", "pt": (1820.0, 115.0)},
    {"lot": "23", "pt": (1876.0, 182.0)},
    {"lot": "24", "pt": (2065.0, 246.0), "note": "2022 single lot 25 ac (split into 24 & 24-1 in 2026)"},
    {"lot": "23-2", "pt": (2025.0, 446.0)},
    {"lot": "25-2", "pt": (1748.0, 227.0)},
    {"lot": "25-1", "pt": (1818.0, 235.0), "note": "includes Z-hooked east sliver (200x218 ft = 1.23 ac)"},
    {"lot": "23-1", "pt": (1846.0, 241.0), "note": "narrow strip east of 25-1 (recovered 18 pt north cap)"},
    {"lot": "25", "pt": (1732.0, 360.0)},
    {"lot": "26", "pt": (1671.0, 589.0)},
    # --- West/central row ---
    {"lot": "35", "pt": (540.0, 900.0)},
    {"lot": "36", "pt": (547.0, 1192.0)},
    {"lot": "3", "pt": (781.0, 900.0), "note": "combined roll acct 006-002-3&11 (318.0 ac across lots 2, 3, 11)"},
    {"lot": "2", "pt": (1019.0, 902.0), "note": "combined roll acct 006-002-3&11 (318.0 ac across lots 2, 3, 11)"},
    {"lot": "1", "pt": (972.0, 1375.0)},
    {"lot": "11", "pt": (1364.0, 1097.0), "note": "combined roll acct 006-002-3&11 (318.0 ac across lots 2, 3, 11); lot 14 cut out"},
    {"lot": "14", "pt": (1449.0, 1104.0), "note": "recovered 18 pt SW cap; punched out of lot 11"},
    # --- Carmel notch & mid-east ---
    {"lot": "18", "pt": (1470.0, 782.0)},
    {"lot": "20-1", "pt": (1613.0, 786.0), "note": "combined roll acct 006-019&020-001 (23.0 ac across lots 19 & 20-1)"},
    {"lot": "19", "pt": (1744.0, 725.0), "note": "combined roll acct 006-019&020-001 (23.0 ac across lots 19 & 20-1)"},
    {"lot": "17", "pt": (1750.0, 802.0)},
    {"lot": "17-1", "pt": (1750.0, 875.0)},
    {
        "lot": "15",
        "pt": (1602.0, 1000.0),
        "note": "Z-hooked across Dixmont Rd to 16 in 2022 roll (006-016=109.0 ac); separate acct 006-015 (4.35 ac) in 2026",
    },
    {"lot": "16", "pt": (1736.0, 999.0), "note": "merged lot 16 (39.84 ac) + Z-hooked lot 32 (72.95 ac); 2022 acct 006-016=109.0 ac"},
    {"lot": "16", "pt": (1838.0, 1271.0), "note": "merged lot 16 (39.84 ac) + Z-hooked lot 32 (72.95 ac); 2022 acct 006-016=109.0 ac"},
    {"lot": "27", "pt": (2056.0, 971.0)},
    # --- SE block (Dixmont Rd / Center Ln / Plymouth Rd) ---
    {"lot": "13", "pt": (1464.0, 1421.0)},
    {"lot": "12", "pt": (1349.0, 1565.0)},
    {"lot": "13-1", "pt": (1543.0, 1553.0)},
    {"lot": "29-1", "pt": (1530.0, 1236.0)},
    {"lot": "29", "pt": (1564.0, 1290.0)},
    {"lot": "30-1", "pt": (1687.0, 1306.0), "note": "Z-hook drawn across y=1380 line between 30-1 and 30"},
    {"lot": "28", "pt": (1637.0, 1297.0)},
    {"lot": "30-2", "pt": (1641.0, 1417.0), "note": "cemetery / Town of Etna lot"},
    {"lot": "31", "pt": (1621.0, 1560.0)},
    {"lot": "30", "pt": (1699.0, 1489.0), "note": "Z-hook drawn across y=1380 line between 30-1 and 30"},
    {"lot": "33", "pt": (1931.0, 1557.0)},
    {"lot": "34-4", "pt": (1982.0, 1558.0)},
    {"lot": "34-5", "pt": (2060.0, 1565.0)},
    {"lot": "34-3", "pt": (2107.0, 1565.0)},
    {"lot": "34-2", "pt": (2220.0, 1557.0)},
    {"lot": "34", "pt": (2030.0, 1334.0)},
    {"lot": "34-1", "pt": (2178.0, 1286.0)},
]

# Z-hook strokes (diag >= 25 pt) to exclude from parcel boundary extraction.
EXCLUDED_HOOKS = [
    (1634.5, 936.8, 37.0),   # 15 <-> 16 across Dixmont Rd
    (1776.4, 1162.3, 37.1),  # 16 <-> 32 across horizontal lot line
    (1688.6, 1379.7, 37.0),  # 30-1 <-> 30 across y=1380
]


def _rc(c):
    if not c or len(c) < 3:
        return None
    return tuple(round(float(x), 2) for x in c[:3])


def _segs_rot(items, rm: pymupdf.Matrix):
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


def _is_excluded_hook(cx: float, cy: float, diag: float, n_segs: int) -> bool:
    if n_segs < 2:
        return False
    for hx, hy, hdiag in EXCLUDED_HOOKS:
        if math.hypot(cx - hx, cy - hy) < 2.0 and abs(diag - hdiag) < 0.6:
            return True
    return False


def _is_recovered_short_seg(r: pymupdf.Rect, diag: float) -> bool:
    if diag >= 25.0 or diag < 8.0:
        return False
    # Lot 14 SW end-cap (18.0 pt)
    if 1410.0 < r.x0 < 1490.0 and 1065.0 < r.y0 < 1145.0 and diag >= 15.0:
        return True
    # Lots 10 / 9 connecting brook/woods segments (11.8, 24.3, 10.9 pt)
    if 1090.0 < r.x0 < 1120.0 and 310.0 < r.y0 < 500.0 and diag >= 10.0:
        return True
    # Lot 23-1 north cap (18.0 pt)
    if 1830.0 < r.x0 < 1860.0 and 218.0 < r.y0 < 230.0 and diag >= 15.0:
        return True
    # Lot 17-1 west frontage curve on east side of Dixmont Rd (17.2 pt)
    if 1655.0 < r.x0 < 1662.0 and 850.0 < r.y0 < 870.0 and diag >= 15.0:
        return True
    return False


def _extract_shadow_lane_curve(pg: pymupdf.Page, rm: pymupdf.Matrix) -> LineString:
    """Extract the dashed Shadow Lane boundary across NW lots 4 / 5-1 / 5
    from its black-filled dash primitives."""
    dashes = []
    for d in pg.get_drawings():
        if _rc(d.get("fill")) != (0.0, 0.0, 0.0):
            continue
        r = d["rect"] * rm
        diag = math.hypot(r.width, r.height)
        if not (270.0 <= r.x0 <= 745.0 and 150.0 <= r.y0 <= 535.0):
            continue
        if not (8.0 <= diag <= 22.0 and r.width > 3.0 and r.height > 3.0):
            continue
        # Exclude flat CMP/matchline dashes near y=167..169
        if abs((r.y0 + r.y1) / 2.0 - 167.3) < 3.0 and r.width > 2.2 * r.height:
            continue
        dashes.append(((r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0))

    # Deduplicate doubled dash fills and sort SW -> NE by x
    uniq: list[tuple[float, float]] = []
    for x, y in sorted(dashes, key=lambda p: p[0]):
        if not uniq or math.hypot(x - uniq[-1][0], y - uniq[-1][1]) > 8.0:
            uniq.append((x, y))
    if len(uniq) < 15:
        raise RuntimeError(f"Expected >=15 Shadow Lane dash points, got {len(uniq)}")

    # Extend both ends slightly past the M05 west edge and M08 north edge so
    # union_all nodes cleanly onto the exact vector mask outlines.
    x0, y0 = uniq[0]
    x1, y1 = uniq[1]
    t_sw = (284.0 - x0) / (x1 - x0)
    p_sw = (284.0, y0 + t_sw * (y1 - y0))

    xa, ya = uniq[-2]
    xb, yb = uniq[-1]
    t_ne = (150.0 - yb) / (yb - ya)
    p_ne = (xb + t_ne * (xb - xa), 150.0)

    return LineString([p_sw] + uniq + [p_ne])


def _snap_dangles(ls_list: list[LineString], max_gap: float = 4.0) -> list[LineString]:
    deg = Counter()
    for l in ls_list:
        cs = list(l.coords)
        deg[(round(cs[0][0], 1), round(cs[0][1], 1))] += 1
        deg[(round(cs[-1][0], 1), round(cs[-1][1], 1))] += 1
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


def _poly_to_rings(geom) -> list[list[list[float]]]:
    polys = [geom] if isinstance(geom, Polygon) else [g for g in geom.geoms if isinstance(g, Polygon)]
    if len(polys) > 1:
        # Schema stores rings for one polygon (exterior + holes). Unioned parcels
        # in M06 (5-1 L-shape, 16+32) share edges and form a single Polygon.
        polys = sorted(polys, key=lambda p: -p.area)
        raise RuntimeError(f"Expected single Polygon after union, got {len(polys)} pieces: {[round(p.area,1) for p in polys]}")
    poly = polys[0]
    rings = [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
    for h in poly.interiors:
        rings.append([[round(x, 2), round(y, 2)] for x, y in h.coords])
    return rings


def _load_roll_acres() -> tuple[dict[str, float | None], dict[str, float | None], dict[str, float | None]]:
    exp22 = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    ac22: dict[str, float | None] = {}
    for lot, recs in exp22["lots"].items():
        ac22[lot.upper()] = recs[0]["taxacres"]

    r22 = json.load(open(C.TAX_ROLL_2022_JSON))
    ac_m8: dict[str, float | None] = {}
    for rec in r22["records"]:
        if rec.get("map_lot_raw") == "008-120":
            ac_m8["120"] = rec["taxacres"]

    r26 = json.load(open(C.TAX_ROLL_2026_JSON))
    ac26: dict[str, float | None] = {}
    for rec in r26["records"]:
        raw = str(rec.get("map_lot_raw") or "")
        if raw.startswith("006-"):
            ac26[rec["parcelid"].split("-", 1)[1].upper()] = rec["taxacres"]
    return ac22, ac26, ac_m8


def _render_qa(pg: pymupdf.Page, parcels: list[dict], ac_by_key: dict[tuple[str, str], float], ac22: dict, ac26: dict):
    def _draw_overlay(img_bgr: np.ndarray, sc: float, show_labels: bool = True) -> np.ndarray:
        overlay = img_bgr.copy()
        for p in parcels:
            is_po = bool(p.get("target_map_num"))
            lot = p["lot_canon"]
            if is_po:
                fill_col = (220, 120, 220)   # purple = P/O other map
                edge_col = (140, 0, 140)
            elif lot == "15":
                fill_col = (230, 200, 70)    # cyan-ish = 2026 split (006-015)
                edge_col = (150, 90, 0)
            elif lot in ("2", "3", "11", "19", "20-1"):
                fill_col = (80, 210, 175)    # teal-green = multi-lot roll acct
                edge_col = (0, 110, 60)
            elif lot in ("4", "5-1", "5", "16", "14", "10", "9", "25-1", "23-1"):
                fill_col = (110, 215, 110)   # green = key recovered/merged
                edge_col = (0, 120, 0)
            else:
                fill_col = (120, 205, 130)   # green = matched 2022 roll
                edge_col = (0, 110, 0)
            pts_ext = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
            cv2.fillPoly(overlay, [pts_ext], fill_col)
            for hr in p["rings"][1:]:
                pts_h = np.array([[x * sc, y * sc] for x, y in hr], dtype=np.int32)
                cv2.fillPoly(overlay, [pts_h], (255, 255, 255))
            cv2.polylines(img_bgr, [pts_ext], True, edge_col, max(1, int(round(sc * 1.4))))
            for hr in p["rings"][1:]:
                pts_h = np.array([[x * sc, y * sc] for x, y in hr], dtype=np.int32)
                cv2.polylines(img_bgr, [pts_h], True, edge_col, max(1, int(round(sc * 1.4))))

        out = cv2.addWeighted(overlay, 0.30, img_bgr, 0.70, 0)
        if show_labels:
            for p in parcels:
                poly = Polygon(p["rings"][0], p["rings"][1:])
                rp = poly.representative_point()
                cx, cy = int(round(rp.x * sc)), int(round(rp.y * sc))
                tmn = p.get("target_map_num") or MAP_NUM
                ac = ac_by_key[(tmn, p["lot_canon"])]
                lbl = f"8-{p['lot_canon']}" if tmn != MAP_NUM else p["lot_canon"]
                fsc = max(0.32, 0.48 * sc)
                if ac < 3.0:
                    fsc *= 0.80
                cv2.putText(out, lbl, (cx - 10, cy), cv2.FONT_HERSHEY_SIMPLEX, fsc, (0, 0, 140), 1, cv2.LINE_AA)
                if ac >= 2.0 or sc >= 1.5:
                    cv2.putText(out, f"{ac:.1f}", (cx - 10, cy + int(11 * sc)), cv2.FONT_HERSHEY_SIMPLEX, fsc * 0.78, (20, 60, 20), 1, cv2.LINE_AA)
        return out

    # Full-sheet QA image
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    full = _draw_overlay(img, sc, show_labels=True)
    cv2.putText(
        full,
        f"M06 VERIFIED: {len(parcels)} parcels (59 Etna M06 + P/O 8-120) | 0 overlaps | 0 Carmel/mask",
        (60, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 0, 160),
        1,
        cv2.LINE_AA,
    )
    out_full = os.path.join(C.QA_DIR, "M06_verified.png")
    cv2.imwrite(out_full, full)

    # Multi-panel high-res zoom QA sheet for tricky zones
    zsc = 1.6
    pix2 = pg.get_pixmap(matrix=pymupdf.Matrix(zsc, zsc))
    img2 = np.frombuffer(pix2.samples, dtype=np.uint8).reshape(pix2.height, pix2.width, pix2.n).copy()
    img2 = cv2.cvtColor(img2, cv2.COLOR_RGBA2BGR if pix2.n == 4 else cv2.COLOR_RGB2BGR)
    ver2 = _draw_overlay(img2, zsc, show_labels=True)
    panels = [
        ("NW: 4, 5-1, 5, 10, 9", (240, 120, 1470, 690)),
        ("8-* sub + 25-1 / 23-1 / 21-24", (940, 30, 2310, 370)),
        ("Carmel notch + 14 / 15 / 16", (1340, 640, 2290, 1180)),
        ("SE: 28..34-5 / 12 / 13-1", (1320, 1080, 2290, 1615)),
    ]
    cell_w, cell_h = 1100, 560
    grid = np.full((cell_h * 2, cell_w * 2, 3), 255, dtype=np.uint8)
    for idx, (title, (x0, y0, x1, y1)) in enumerate(panels):
        crop = ver2[int(y0 * zsc):int(y1 * zsc), int(x0 * zsc):int(x1 * zsc)]
        h, w = crop.shape[:2]
        fit = min((cell_w - 16) / w, (cell_h - 36) / h)
        resized = cv2.resize(crop, (int(w * fit), int(h * fit)), interpolation=cv2.INTER_AREA)
        rr, cc = idx // 2, idx % 2
        oy, ox = rr * cell_h + 28, cc * cell_w + 8
        grid[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
        cv2.putText(grid, title, (ox + 4, rr * cell_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 140), 2, cv2.LINE_AA)
        cv2.rectangle(grid, (cc * cell_w, rr * cell_h), ((cc + 1) * cell_w - 1, (rr + 1) * cell_h - 1), (120, 120, 120), 1)
    out_zoom = os.path.join(C.QA_DIR, "M06_verified_zooms.png")
    cv2.imwrite(out_zoom, grid)
    print(f"Saved {out_full} and {out_zoom}")


def main():
    C.ensure_dirs()
    tf = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))[SHEET]
    ac_per_pt2 = (tf["scale"] ** 2) / 4046.8564224

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = C.FRAME_RECT_PT
    frame_poly = box(fx0, fy0, fx1, fy1)

    lines: list[LineString] = []
    mask_canvas = np.zeros((int(pg.rect.height), int(pg.rect.width)), dtype=np.uint8)
    skipped_hooks = 0
    recovered_short = 0

    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
            continue
        col = _rc(d.get("color"))
        fill = _rc(d.get("fill"))
        w = round(d.get("width") or 0, 2)
        items = d.get("items") or []
        segs = _segs_rot(items, rm)
        if not segs:
            continue

        if fill is not None and fill in MASK_COLS:
            pts = np.array([[s[0][0], s[0][1]] for s in segs] + [[segs[-1][1][0], segs[-1][1][1]]], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask_canvas, [pts], 255)
            continue
        if fill is not None:
            continue

        diag = math.hypot(r.width, r.height)
        cx, cy = (r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0

        # Exact colored mask outlines (sheet matchlines M03/M04/M05/M07/M08)
        if col in MASK_COLS and w == 0.72:
            for a, b in segs:
                lines.append(LineString([a, b]))
        # Black w=1.02 fee parcel lines (plus targeted recovered short segments)
        elif col == (0.0, 0.0, 0.0) and w == 1.02:
            if diag >= 25.0:
                if _is_excluded_hook(cx, cy, diag, len(segs)):
                    skipped_hooks += 1
                    continue
                for a, b in segs:
                    lines.append(LineString([a, b]))
            elif _is_recovered_short_seg(r, diag):
                recovered_short += 1
                for a, b in segs:
                    lines.append(LineString([a, b]))

    # Add recovered Shadow Lane dashed curve across NW lots 4 / 5-1 / 5
    shadow_lane = _extract_shadow_lane_curve(pg, rm)
    lines.append(shadow_lane)
    print(f"Extracted {len(lines)} vector segments (skipped_hooks={skipped_hooks}, recovered_short={recovered_short}, shadow_lane_pts={len(shadow_lane.coords)})")

    clipped: list[LineString] = []
    for ls in lines:
        inter = ls.intersection(frame_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame_poly.exterior)

    noded = union_all(_snap_dangles(clipped, max_gap=4.0), grid_size=0.05)
    faces = list(polygonize(noded))
    print(f"Polygonized {len(faces)} raw faces")

    # Drop faces covered >= 50% by adjacent-sheet colored masks
    valid_faces: list[Polygon] = []
    for f in faces:
        if f.is_empty or f.area < 20.0:
            continue
        b0, b1, b2, b3 = [int(round(v)) for v in f.bounds]
        b0, b1 = max(0, b0), max(0, b1)
        b2, b3 = min(mask_canvas.shape[1], b2 + 1), min(mask_canvas.shape[0], b3 + 1)
        if b2 <= b0 or b3 <= b1:
            continue
        sub_m = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
        pts = np.array([[x - b0, y - b1] for x, y in f.exterior.coords], dtype=np.int32)
        cv2.fillPoly(sub_m, [pts], 255)
        tot = int(np.count_nonzero(sub_m))
        if tot == 0 or (np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub_m) / tot) >= 0.50:
            continue
        valid_faces.append(f)

    # Map verified anchor points -> smallest containing face
    tree = STRtree(valid_faces)
    grouped: dict[tuple[str, str], dict] = {}
    used_face_idxs: set[int] = set()
    for a in ANCHORS:
        pt = Point(a["pt"])
        cands = [int(i) for i in tree.query(pt) if valid_faces[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Anchor {a['lot']} at {a['pt']} fell inside NO non-mask face!")
        best = min(cands, key=lambda i: valid_faces[i].area)
        if best in used_face_idxs:
            raise RuntimeError(f"Face #{best} matched multiple anchors (including {a['lot']})!")
        used_face_idxs.add(best)
        tmn = str(a.get("target_map_num") or MAP_NUM)
        key = (tmn, a["lot"])
        entry = grouped.setdefault(key, {
            "target_map_num": a.get("target_map_num"),
            "lot_canon": a["lot"],
            "lot_raw": a.get("lot_raw") or a["lot"],
            "is_partial": bool(a.get("is_partial", False)),
            "note": a.get("note", ""),
            "geoms": [],
        })
        entry["geoms"].append(valid_faces[best])

    # Build final parcel polygons (punch lot 14 out of lot 11 so zero overlap)
    lot14_geom = grouped[(MAP_NUM, "14")]["geoms"][0]
    parcels: list[dict] = []
    final_geoms: list[tuple[tuple[str, str], Polygon]] = []
    ac_by_key: dict[tuple[str, str], float] = {}

    for key, entry in grouped.items():
        geom = unary_union(entry["geoms"]) if len(entry["geoms"]) > 1 else entry["geoms"][0]
        if key == (MAP_NUM, "11"):
            geom = geom.difference(lot14_geom)
        geom = G.clean_polygonal(geom)
        if geom is None:
            raise RuntimeError(f"Empty geometry for {key}")
        rings = _poly_to_rings(geom)
        poly_check = G.clean_polygonal(Polygon(rings[0], rings[1:]))
        ac = round(poly_check.area * ac_per_pt2, 4)
        ac_by_key[key] = ac
        final_geoms.append((key, poly_check))

        rec = {
            "lot_canon": entry["lot_canon"],
            "lot_raw": entry["lot_raw"],
            "map_acres": None,
            "is_partial": entry["is_partial"],
            "note": entry["note"],
            "rings": rings,
        }
        if entry["target_map_num"]:
            rec["target_map_num"] = str(entry["target_map_num"])
        parcels.append(rec)

    # Sort nicely: numeric lot order, then cross-sheet P/O at end
    def _sort_key(p):
        is_po = 1 if p.get("target_map_num") else 0
        parts = [int(x) if x.isdigit() else 999 for x in p["lot_canon"].split("-")]
        return (is_po, parts, p["lot_canon"])

    parcels.sort(key=_sort_key)

    # Validate zero pairwise overlap (> 0.05 pt^2 tolerance for rounded coords)
    max_ov = 0.0
    ov_pairs = []
    for i in range(len(final_geoms)):
        k1, g1 = final_geoms[i]
        for j in range(i + 1, len(final_geoms)):
            k2, g2 = final_geoms[j]
            if g1.intersects(g2):
                ia = g1.intersection(g2).area
                if ia > max_ov:
                    max_ov = ia
                if ia > 0.05:
                    ov_pairs.append((k1, k2, round(ia, 3)))
    if ov_pairs:
        raise RuntimeError(f"Pairwise overlaps detected: {ov_pairs}")

    out_json = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "parcels": parcels,
    }
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"Wrote {out_path} ({len(parcels)} parcels, max_overlap={max_ov:.5f} pt^2)")

    # Print full verification table vs 2022 & 2026 rolls
    ac22, ac26, ac_m8 = _load_roll_acres()
    print(f"\n{'LOT':10s} {'CALC_AC':>8s} {'ROLL22':>8s} {'RATIO22':>8s} {'ROLL26':>8s}  NOTE")
    outliers = []
    for p in parcels:
        tmn = p.get("target_map_num") or MAP_NUM
        lot = p["lot_canon"]
        ac = ac_by_key[(tmn, lot)]
        if tmn != MAP_NUM:
            r22 = ac_m8.get(lot)
            r26 = None
            lbl = f"{tmn}-{lot}*"
        else:
            r22 = ac22.get(lot.upper())
            r26 = ac26.get(lot.upper())
            lbl = lot
        rat = (ac / r22) if (r22 and r22 > 0) else None
        rat_s = f"{rat:.3f}" if rat is not None else "-"
        if rat is not None and (rat < 0.75 or rat > 1.25) and tmn == MAP_NUM:
            outliers.append((lbl, ac, r22, round(rat, 3)))
        print(f"{lbl:10s} {ac:8.3f} {str(r22) if r22 is not None else '-':>8s} {rat_s:>8s} {str(r26) if r26 is not None else '-':>8s}  {p['note']}")

    # Combined multi-lot sums
    sum_2_3_11 = ac_by_key[(MAP_NUM, "2")] + ac_by_key[(MAP_NUM, "3")] + ac_by_key[(MAP_NUM, "11")]
    sum_19_201 = ac_by_key[(MAP_NUM, "19")] + ac_by_key[(MAP_NUM, "20-1")]
    sum_15_16 = ac_by_key[(MAP_NUM, "15")] + ac_by_key[(MAP_NUM, "16")]
    sum_4_51_5 = ac_by_key[(MAP_NUM, "4")] + ac_by_key[(MAP_NUM, "5-1")] + ac_by_key[(MAP_NUM, "5")]
    print("\nMulti-lot / hooked sums:")
    print(f"  2 + 3 + 11 (006-002-3&11):    {sum_2_3_11:6.2f} ac vs 318.00 ac (ratio={sum_2_3_11/318.0:.3f})")
    print(f"  19 + 20-1 (006-019&020-001):  {sum_19_201:6.2f} ac vs  23.00 ac (ratio={sum_19_201/23.0:.3f})")
    print(f"  16 (+32 merged):              {ac_by_key[(MAP_NUM, '16')]:6.2f} ac vs 109.00 ac 2022 / 104.65 ac 2026")
    print(f"  15 + 16 (+32):                {sum_15_16:6.2f} ac vs 109.00 ac 2022 (ratio={sum_15_16/109.0:.3f})")
    print(f"  4 + 5-1 + 5:                  {sum_4_51_5:6.2f} ac vs 208.60 ac (ratio={sum_4_51_5/208.6:.3f})")
    print(f"  Area-ratio outliers (<0.75 or >1.25 vs 2022 roll): {outliers}")

    # Report roll22 coverage
    exp_lots = set(ac22.keys())
    emitted_m6 = {p["lot_canon"].upper() for p in parcels if not p.get("target_map_num")}
    missing_from_m6 = sorted(exp_lots - emitted_m6)
    extra_on_m6 = sorted(emitted_m6 - exp_lots)
    print(f"\nRoll 2022 direct key match: {len(exp_lots & emitted_m6)}/{len(exp_lots)}")
    print(f"  Not direct key (multi-lot/ON): {missing_from_m6}")
    print(f"  Extra M06 polygons not direct 2022 key: {extra_on_m6}")

    _render_qa(pg, parcels, ac_by_key, ac22, ac26)


if __name__ == "__main__":
    main()
