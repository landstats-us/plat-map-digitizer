"""Verified extraction for Exeter, ME tax-map sheet M09 (Exeter_Map_9_2026.pdf).

Standalone runnable: python3 src/me_exeter/sheet_fixes/M09.py

Key fixes over raw extraction:
  * Expands drawing-frame mask in the SW corner (x >= 260, y <= 1445) so lots 39 and
    cross-sheet p/o 5-30 (owner_sheet='M05', lot_canon='30', is_partial=True) close cleanly
    from exact PDF PARCEL/ROW/UPDATE lines.
  * Bridges the bottom dashed MATCH line (931.44,1364.64)->(1446.48,1370.16) so lot 16
    closes cleanly against M06's p/o 9-16.
  * Excludes dashed UPDATE 2025 access-easement segments inside lot 39, and excludes
    small closed TAXSTRM pond loops (#17 inside 33, #86 inside 16) and creek #123/#63
    so real parcels have no spurious donut holes.
  * Splits multi-label #76 via the orange leader arrow: #87 (1.2 ac) -> lot 20-1,
    remainder (~68.4 ac) -> lot 21-2.
  * Rebuilds unlabeled UPDATE 2025 rectangle #33 (300' x 100') from exact PDF vector
    vertices as lot 10-1 (~0.69 ac vs 0.70 taxacres).
  * Assigns unlabeled cemetery-cross (†) parcels:
      - #7 (0.21 ac, carved out of lot 3 on Champeon/Peabody Rd) -> 3-1 (Town of Exeter, 0.25 ac)
      - #8 (0.90 ac, Downing Rd between 35 and 36) -> 40 (Town of Exeter, 1.50 ac)
  * Merges stream-split / Z-hooked portions into their owning parcels:
      - #20 (71.4 ac) -> 8  (TAXSTRM split; combined 123.6 vs 124.3 taxacres)
      - #36 (1.8 ac) -> 10-2 (TAXSTRM split inside UPDATE 2025 box; combined 6.8 vs 5.0 taxacres)
      - #46 (0.9 ac), #48 (0.7 ac), #56 (0.1 ac) -> 10 (frontage corridor + UPDATE93 Z-hook jog)
      - #65 (11.8 ac) -> 12-2 (TAXSTRM split; combined 20.7 vs 16.5 taxacres)
      - #71 (0.3 ac) -> 13 (Z-hook; combined 1.60 vs 1.60 taxacres)
      - #72 (0.4 ac) -> 12 (Z-hook; combined 12.2 vs 7.5 taxacres)
      - #31 (17.3 ac) -> 20 (Z-hook across Allen Brook; combined 151.7 vs 144.0 taxacres)
      - #32 (9.7 ac) -> 21-1 (Z-hook across Allen Brook; combined 42.9 vs 40.0 taxacres)
      - #57 (3.6 ac) -> 6 (Z-hook across Allen Brook)
      - #55 (0.13 ac), #52 (2.20 ac) -> 6 (unlabeled triangles east of Atkins Rd, west of 6/20 lot line)
  * Drops Kenduskeag Stream channel polygons (#27, #44, #82), Allen Brook channel (#58),
    and western DISCONT road strips (#47, #68).
"""
from __future__ import annotations
import json
import math
import os
import sys
from collections import defaultdict
import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_EXETER_DIR = os.path.dirname(SCRIPT_DIR)
if ME_EXETER_DIR not in sys.path:
    sys.path.insert(0, ME_EXETER_DIR)

import config as C
import geo_utils as G

SHEET = "M09"
MAP_NUM = "9"
MAP_CODE = "009"
BDY_LAYERS = {"PARCEL", "PARCELS", "BOUND", "MATCH", "ROW", "0"}
RASTER_SC = 2.0
MIN_HOLE_PX2 = 1200.0
MIN_FACE_PX2 = 150.0
APPROX_EPS_PX = 1.2

# TAXSTRM drawing indices to KEEP (all streams/creeks, skipping only the two closed pond loops
# 69 (#86 inside lot 16) and 70 (#17 inside lot 33)).
KEEP_TAXSTRM_INDICES = {59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 123, 6446, 6447}

# Drop rules by representative point / containment test (PDF pt coordinates)
# These are stream channels and western DISCONT road strips.
DROP_SEEDS = [
    ("Kenduskeag Stream channel #27", (1952.7, 749.0)),
    ("Kenduskeag Stream channel #44", (1949.3, 1062.5)),
    ("Kenduskeag Stream channel #82", (2132.3, 1328.0)),
    ("Allen Brook channel #58", (1193.5, 928.2)),
    ("Western DISCONT strip #47", (513.6, 944.2)),
    ("Western DISCONT strip #68", (515.1, 1056.9)),
]

# Explicit assignments for unlabeled / mis-seeded polygons (owner_sheet, lot_canon, lot_raw, is_partial, note, seed_pt)
# Bridge-merge groups share the same (owner_sheet, lot_canon) and have gap-bridge applied if separated only by single creek.
EXPLICIT_SEEDS = [
    ("M05", "30", "p/o 5-30", True, "Cross-sheet partial of M05 lot 30 (5-30) in SW corner west of lot 39", (331.7, 1202.2)),
    ("M09", "39", "39", False, "Recovered SW lot 39 (previously clipped by legend mask)", (449.5, 1259.1)),
    ("M09", "16", "16", True, "Closed along bottom MATCH line (partial; continues onto M06 as p/o 9-16); pond #86 filled", (1066.9, 1258.2)),
    ("M09", "20-1", "20-1", False, "Split from multi-label #76 via orange leader arrow pointing into #87", (1555.1, 1402.7)),
    ("M09", "21-2", "21-2", False, "Remainder of #76 after splitting out lot 20-1 (#87)", (1623.9, 1257.9)),
    ("M09", "3-1", None, False, "Cemetery cross (†) carved out of lot 3 on Champeon/Peabody Rd; Town of Exeter 9-3-1 (0.25 ac)", (1243.0, 154.5)),
    ("M09", "40", None, False, "Cemetery cross (†) on Downing Rd between 35 and 36; Town of Exeter 9-40 (1.50 ac)", (1594.1, 241.8)),
    ("M09", "8", None, False, "East portion of lot 8 (#20) split by TAXSTRM", (803.3, 678.3)),
    ("M09", "10-2", None, False, "SW portion of lot 10-2 (#36) inside UPDATE 2025 box, split by TAXSTRM", (723.6, 838.8)),
    ("M09", "10", None, False, "Frontage strip (#46) between 8-1 and 12-1 connecting lot 10 to Route 11 & 43", (754.5, 918.5)),
    ("M09", "10", None, False, "UPDATE93 jog (#48) with Z-hook connecting to lot 10", (804.5, 904.1)),
    ("M09", "10", None, False, "Sliver (#56) inside UPDATE93 jog of lot 10 above 12-1", (800.0, 916.5)),
    ("M09", "12-2", None, False, "East half of lot 12-2 (#65) split by TAXSTRM", (981.2, 1029.9)),
    ("M09", "12-2", None, False, "Tiny 0.05 ac sliver of 12-2 north of lot 13/14 line, split by TAXSTRM", (959.6, 1067.9)),
    ("M09", "13", None, False, "West piece (#71) with Z-hook across creek into lot 13", (934.7, 1067.0)),
    ("M09", "12", None, False, "West piece (#72) with Z-hook across creek into lot 12", (911.6, 1080.1)),
    ("M09", "20", None, False, "North piece (#31) with Z-hook across Allen Brook into lot 20", (1402.0, 786.3)),
    ("M09", "21-1", None, False, "North piece (#32) with Z-hook across Allen Brook into lot 21-1", (1590.6, 789.3)),
    ("M09", "6", None, False, "South piece (#57) with Z-hook across Allen Brook into lot 6", (1207.4, 943.5)),
    ("M09", "6", None, False, "Unlabeled triangle (#52) east of Atkins Rd, west of 6/20 N-S lot line (Crane Brothers)", (1266.9, 948.2)),
    ("M09", "6", None, False, "Unlabeled sliver (#55) east of Atkins Rd, north of Allen Brook, west of 6/20 N-S lot line", (1238.4, 908.1)),
]

# Same-parcel single-line creek splits to bridge smoothly into one Polygon (keeping double-bank
# Allen Brook / Atkins Rd ROW splits as separate Polygon records dissolved later by clip_merge).
BRIDGE_LOTS = {("M09", "8"), ("M09", "10-2"), ("M09", "10"), ("M09", "12-2"), ("M09", "12"), ("M09", "13"), ("M09", "20"), ("M09", "21-1")}


def _in_mask(x: float, y: float) -> bool:
    """Keep SW corner (p/o 5-30 and lot 39 down to y=1440), exclude legend/title/border."""
    if x < 100 or x > 2500 or y < 30 or y > 1700:
        return True
    if x < 260 and y > 960:
        return True
    if x < 460 and y > 1390:
        return True
    if x > 2200 and y > 1300:
        return True
    return False


def _pt_to_utm(poly: Polygon, tf: dict) -> Polygon:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return Polygon(ext, holes)


def _utm_acres(geom, tf: dict) -> float:
    if isinstance(geom, Polygon):
        return abs(_pt_to_utm(geom, tf).area) / 4046.8564224
    return sum(_utm_acres(p, tf) for p in geom.geoms if isinstance(p, Polygon))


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


def _poly_list(geom) -> list[Polygon]:
    g = G.clean_polygonal(geom)
    if g is None:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 0]


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    def _cr(coords):
        ring = [[round(float(x), 3), round(float(y), 3)] for x, y in coords]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        return ring

    return [_cr(poly.exterior.coords)] + [_cr(h.coords) for h in poly.interiors]


def _extract_faces(pg: pymupdf.Page, tf: dict, sc: float = RASTER_SC) -> list[tuple[Polygon, float]]:
    W = int(math.ceil(pg.rect.width * sc))
    H = int(math.ceil(pg.rect.height * sc))
    ink = np.zeros((H, W), dtype=np.uint8)
    for idx, d in enumerate(pg.get_drawings()):
        ly = d.get("layer") or ""
        keep = ly in BDY_LAYERS or ly.upper().startswith("UPD") or (ly == "TAXSTRM" and idx in KEEP_TAXSTRM_INDICES)
        if not keep:
            continue
        for a, b in _extract_segs(d.get("items") or []):
            cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
            if _in_mask(cx, cy):
                continue
            # Skip dashed UPDATE 2025 access-easement segments inside lot 39 (keep solid 39-1 box y<=1273)
            if ly == "UPDATE 2025" and cx < 520 and min(a[1], b[1]) > 1272.5 and max(a[1], b[1]) < 1380:
                if math.hypot(b[0] - a[0], b[1] - a[1]) < 25.0:
                    continue
            p0 = (int(round(a[0] * sc)), int(round(a[1] * sc)))
            p1 = (int(round(b[0] * sc)), int(round(b[1] * sc)))
            cv2.line(ink, p0, p1, 255, 2)

    # Close the dashed MATCH line along bottom of lot 16
    cv2.line(ink, (int(round(931.44 * sc)), int(round(1364.64 * sc))),
             (int(round(1446.48 * sc)), int(round(1370.16 * sc))), 255, 2)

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
            ext = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            base = Polygon(ext, holes)
            for poly in _poly_list(base.buffer(0.5 / sc, join_style=2)):
                ac = _utm_acres(poly, tf)
                if ac < 0.02:
                    continue
                faces.append((poly, ac))
    return faces


def _render_verified_png(pg: pymupdf.Page, parcels: list[dict], out_path: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET or p["is_partial"]:
            col = (0, 210, 255)
        elif p["lot_canon"] in exp_lots:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (255, 200, 110)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (160, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.32, img, 0.68, 0)
    for p in parcels:
        rp = Polygon(p["rings"][0], p["rings"][1:]).representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"p/o {int(p['owner_sheet'][1:])}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNL ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 22, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, tag, (cx - 22, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 170), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def build_verified():
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    tf = raw["transform"]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]

    faces = _extract_faces(pg, tf)
    geom_list = [p for p, _ in faces]
    tree = STRtree(geom_list)

    def _find_face(pt_xy: tuple[float, float]) -> int:
        pt = Point(pt_xy)
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Seed {pt_xy} fell in no face!")
        return min(cands, key=lambda i: geom_list[i].area)

    # Extract standard PDF lot labels (skip multi-label #76's 20-1/21-2 and SW lots handled explicitly)
    import extract_sheet as ES
    lot_labels, _ = ES._extract_labels(pg, MAP_NUM)

    face_assign: dict[int, dict] = {}
    dropped_faces: dict[int, str] = {}
    for reason, spt in DROP_SEEDS:
        fi = _find_face(spt)
        dropped_faces[fi] = reason

    # Explicit assignments first (overrides label hits for #76/#87, 39, p/o 5-30, 16, etc.)
    for osh, lc, lr, is_po, note, spt in EXPLICIT_SEEDS:
        fi = _find_face(spt)
        if fi in dropped_faces:
            raise RuntimeError(f"Conflict: face {fi} both dropped and assigned ({osh}-{lc})")
        face_assign[fi] = {
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lr,
            "is_partial": is_po,
            "notes": [note] if note else [],
        }

    # Exact vector rebuild for 10-1 (#33, UPDATE 2025 rectangle 300' x 100' = 0.69 ac vs 0.70 taxacres)
    fi_10_1 = _find_face((812.4, 785.9))
    exact_10_1 = Polygon([
        (792.00, 776.64),
        (834.96, 782.40),
        (833.04, 796.56),
        (790.32, 791.04),
        (792.00, 776.64),
    ])
    faces[fi_10_1] = (exact_10_1, _utm_acres(exact_10_1, tf))
    geom_list[fi_10_1] = exact_10_1
    face_assign[fi_10_1] = {
        "owner_sheet": "M09",
        "lot_canon": "10-1",
        "lot_raw": None,
        "is_partial": False,
        "notes": ["Unlabeled UPDATE 2025 300'x100' rectangle (#33) rebuilt from exact PDF vector coords as 9-10-1 (0.7 ac)"],
    }

    # Assign remaining faces from embedded PDF lot labels
    for lbl in lot_labels:
        if lbl["lot_canon"] in ("20-1", "21-2", "16", "39"):
            continue
        fi = _find_face((lbl["cx"], lbl["cy"]))
        if fi in dropped_faces:
            continue
        if fi in face_assign:
            if face_assign[fi]["lot_canon"] != lbl["lot_canon"]:
                raise RuntimeError(f"Face {fi} label clash: {face_assign[fi]['lot_canon']} vs {lbl['lot_canon']}")
            if face_assign[fi]["lot_raw"] is None:
                face_assign[fi]["lot_raw"] = lbl["text"]
            continue
        note = "On map as lot 3 (34.5 ac); no separate 9-3 account in 2026 tax commitment roll" if lbl["lot_canon"] == "3" else (
            "UPDATE 2025 subdivision carved from 9-39; not yet separately assessed in 2026 tax commitment roll" if lbl["lot_canon"] == "39-1" else ""
        )
        face_assign[fi] = {
            "owner_sheet": "M09",
            "lot_canon": lbl["lot_canon"],
            "lot_raw": lbl["text"],
            "is_partial": bool(lbl["is_po"]),
            "notes": [note] if note else [],
        }

    # Check if ANY face was neither assigned nor explicitly dropped
    leftover = [i for i in range(len(faces)) if i not in face_assign and i not in dropped_faces]
    print(f"M09 faces={len(faces)} assigned={len(face_assign)} dropped={len(dropped_faces)} leftover={len(leftover)}")
    for fi, rsn in sorted(dropped_faces.items()):
        print(f"  DROPPED face #{fi} ({faces[fi][1]:.3f} ac): {rsn}")
    for fi in leftover:
        rp = faces[fi][0].representative_point()
        print(f"  LEFTOVER face #{fi} ({faces[fi][1]:.3f} ac) rep=({rp.x:.1f},{rp.y:.1f})")
    assert not leftover, f"Unaccounted leftover faces on M09: {leftover}"

    # Group faces by (owner_sheet, lot_canon); bridge single-line creek splits for BRIDGE_LOTS
    groups = defaultdict(list)
    for fi, meta in face_assign.items():
        groups[(meta["owner_sheet"], meta["lot_canon"])].append((fi, meta, geom_list[fi]))

    # Keep track of original geometries for overlap clamping when bridging
    all_raw_by_key = {k: unary_union([g for _, _, g in items]) for k, items in groups.items()}

    parcels = []
    for (osh, lc), items in sorted(groups.items()):
        notes = []
        lr = None
        is_po = all(m["is_partial"] for _, m, _ in items)
        for _, m, _ in items:
            if m["lot_raw"] and lr is None:
                lr = m["lot_raw"]
            for n in m["notes"]:
                if n and n not in notes:
                    notes.append(n)
        geoms = [g for _, _, g in items]
        if (osh, lc) in BRIDGE_LOTS and len(geoms) > 1:
            # Close tiny 0.5-1 pt creek gap without intruding on any other parcel
            bridged = unary_union([g.buffer(0.9, join_style=2) for g in geoms]).buffer(-0.9, join_style=2)
            # Clip against union of other parcels so bridging cannot overlap neighbors
            others = unary_union([g for k, g in all_raw_by_key.items() if k != (osh, lc)])
            if not others.is_empty:
                bridged = bridged.difference(others)
            # Restore original unbuffered parts cleanly (avoid rounding shrinkage)
            merged = G.clean_polygonal(unary_union([bridged] + geoms))
            # Drop spurious creek-bridge pinch holes (< 500 m^2 and unoccupied by any other parcel)
            out_polys = []
            for p in _poly_list(merged):
                kept_holes = []
                for ring in p.interiors:
                    hp = Polygon(ring)
                    hole_m2 = _utm_acres(hp, tf) * 4046.8564224
                    occ_m2 = 0.0 if others.is_empty else _utm_acres(hp.intersection(others), tf) * 4046.8564224
                    if hole_m2 < 500.0 and occ_m2 < 1.0:
                        continue
                    kept_holes.append(ring.coords)
                out_polys.append(Polygon(p.exterior.coords, kept_holes))
        else:
            out_polys = []
            for g in geoms:
                out_polys.extend(_poly_list(g))
        # Ensure significant parts only (>0.01 ac)
        out_polys = [p for p in out_polys if _utm_acres(p, tf) >= 0.01]
        for poly in out_polys:
            parcels.append({
                "owner_sheet": osh,
                "lot_canon": lc,
                "lot_raw": lr,
                "map_acres": None,
                "calc_acres_utm": round(_utm_acres(poly, tf), 3),
                "is_partial": is_po,
                "note": "; ".join(notes),
                "rings": _poly_to_rings(poly),
                "_geom": poly,
            })

    # Enforce 0 invalid and 0 internal overlaps > 1 m^2 (trim tiny raster-dilation overlaps cleanly)
    parcels.sort(key=lambda p: (0 if p["lot_canon"] in ("10-1",) else 1, p["calc_acres_utm"]))
    accepted_utm = []
    accepted_idx = []
    for idx, p in enumerate(parcels):
        g_pt = G.clean_polygonal(p["_geom"])
        g_utm = _pt_to_utm(g_pt, tf)
        if not g_utm.is_valid:
            g_pt = G.clean_polygonal(g_pt)
            g_utm = _pt_to_utm(g_pt, tf)
        overlappers_pt = []
        for ai, a_utm in zip(accepted_idx, accepted_utm):
            if g_utm.intersects(a_utm) and g_utm.intersection(a_utm).area > 0.2:
                overlappers_pt.append(parcels[ai]["_geom"])
        if overlappers_pt:
            g_pt = G.clean_polygonal(g_pt.difference(unary_union(overlappers_pt)))
            if g_pt is None:
                continue
            parts = _poly_list(g_pt)
            g_pt = max(parts, key=lambda q: q.area)
            g_utm = _pt_to_utm(g_pt, tf)
        p["_geom"] = g_pt
        p["rings"] = _poly_to_rings(g_pt)
        p["calc_acres_utm"] = round(abs(g_utm.area) / 4046.8564224, 3)
        accepted_utm.append(g_utm)
        accepted_idx.append(idx)

    # Final strict validation
    invalid = sum(1 for g in accepted_utm if not g.is_valid or g.is_empty)
    n_ov = 0
    max_ov = 0.0
    for i in range(len(accepted_utm)):
        for j in range(i + 1, len(accepted_utm)):
            if accepted_utm[i].intersects(accepted_utm[j]):
                a = accepted_utm[i].intersection(accepted_utm[j]).area
                if a > 1.0:
                    n_ov += 1
                    max_ov = max(max_ov, a)
    assert invalid == 0, f"M09 invalid={invalid}"
    assert n_ov == 0, f"M09 overlaps={n_ov} max={max_ov:.2f} m2"

    # Roll & area-ratio summary
    by_lot_ac = defaultdict(float)
    for p in parcels:
        if p["owner_sheet"] == SHEET:
            by_lot_ac[p["lot_canon"]] += p["calc_acres_utm"]
    exp_lots = set(exp["lots"].keys())
    matched = exp_lots & set(by_lot_ac.keys())
    print(f"M09 roll match: {len(matched)}/{len(exp_lots)} missing={sorted(exp_lots - matched)}")
    print("M09 area-ratio outliers (>1.5x or <0.67x):")
    for lc in sorted(exp_lots):
        tac = sum(r["taxacres"] or 0 for r in exp["lots"][lc])
        cac = by_lot_ac.get(lc, 0.0)
        if tac > 0:
            ratio = cac / tac
            if ratio > 1.5 or ratio < 0.67:
                print(f"  {lc:5s}: calc={cac:7.2f} tax={tac:7.2f} ratio={ratio:.2f}")
    print("M09 key merged/recovered lot acres:")
    for lc in ["3", "3-1", "6", "8", "10", "10-1", "10-2", "12", "12-1", "12-2", "13", "14", "16", "17", "20", "20-1", "21-1", "21-2", "33", "39", "39-1", "40"]:
        tac = sum(r["taxacres"] or 0 for r in exp["lots"].get(lc, []))
        cac = by_lot_ac.get(lc, 0.0)
        nparts = sum(1 for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] == lc)
        ratio_s = f"{cac/tac:.2f}" if tac > 0 else "n/a"
        print(f"  {lc:5s}: parts={nparts} calc={cac:7.2f} tax={tac:7.2f} ratio={ratio_s}")
    for p in parcels:
        if p["owner_sheet"] != SHEET:
            print(f"  CROSS-SHEET: {p['owner_sheet']}-{p['lot_canon']} ({p['lot_raw']}) calc={p['calc_acres_utm']:.2f} ac")

    for p in parcels:
        del p["_geom"]

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    with open(out_json, "w") as f:
        json.dump({
            "sheet": SHEET,
            "map_num": MAP_NUM,
            "map_code": MAP_CODE,
            "transform": tf,
            "parcels": parcels,
        }, f, indent=2)
    _render_verified_png(pg, parcels, out_png)
    print(f"Wrote {len(parcels)} parcels to {out_json} and {out_png} (invalid={invalid}, overlaps>1m2={n_ov}, max_ov={max_ov:.3f} m2)")


if __name__ == "__main__":
    build_verified()
