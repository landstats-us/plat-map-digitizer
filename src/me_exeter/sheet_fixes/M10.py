"""Verified extraction for Exeter, ME tax-map sheet M10 (Exeter_Map_10_2026.pdf).

Standalone runnable: python3 src/me_exeter/sheet_fixes/M10.py

Key fixes over raw extraction:
  * Includes exact closing segments along DISCONT (red double-dashed discontinued roads:
    Airport Rd extension and Old Avenue Rd) to close missing roll lots 6, 8, and P/O 6-6,
    and cleanly separate 6-1, 6-2, and 6-7.
  * Extends the 6-1/6-2 PARCEL divider west (~10 pt) to meet the DISCONT edge of Old
    Avenue Rd / Valley Ave spur so 6-1, 6-2, and 6-7 split cleanly without gaps.
  * Omits the internal UPDATE99 division line and Z-hook separating #16 (79.9 ac) from
    6-7 so #16 merges seamlessly into 6-7 (~203 ac vs 207.5 taxacres).
  * Reclassifies 'P/O 6-6' as owner_sheet='M10', lot_canon='6-6', is_partial=True
    (same-sheet partial of 10-6-6 north of discontinued Airport Rd, NOT Map 6 lot 6
    which is a 2.5 ac lot on Avenue Rd).
  * Drops Airport Rd ROW strip (#2, 2.5 ac).
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_EXETER_DIR = os.path.dirname(SCRIPT_DIR)
if ME_EXETER_DIR not in sys.path:
    sys.path.insert(0, ME_EXETER_DIR)

import config as C
import geo_utils as G

SHEET = "M10"
MAP_NUM = "10"
MAP_CODE = "010"
RASTER_SC = 3.0  # 7776 x 5184 px for crisp CAD boundaries
MIN_FACE_PX2 = 300.0
MIN_HOLE_PX2 = 2500.0
APPROX_EPS_PX = 1.5


def _pt_to_utm(poly: Polygon, tf: dict) -> Polygon:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return Polygon(ext, holes)


def _utm_acres(geom, tf: dict) -> float:
    if isinstance(geom, Polygon):
        return abs(_pt_to_utm(geom, tf).area) / 4046.8564224
    return sum(_utm_acres(p, tf) for p in geom.geoms if isinstance(p, Polygon))


def _line_intersection(p1, p2, p3, p4):
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3; x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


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
    bdy_layers = {"PARCEL", "BOUND", "ROW", "UPDATE 2013", "UPDATE99"}

    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly not in bdy_layers:
            continue
        for a, b in _extract_segs(d.get("items") or []):
            cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
            if cx < 560 or cx > 2100 or cy < 430 or cy > 1420:
                continue
            # Omit UPDATE99 Z-hook and interior divider between #16 and 6-7 so they merge seamlessly
            if ly == "UPDATE99":
                if 1605 < cx < 1665 and 860 < cy < 900:
                    continue
                if 1570 < cx < 1700 and 740 < cy < 1040:
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    if abs(dy) > 2.0 * abs(dx) and math.hypot(dx, dy) > 80:
                        continue
            p0 = (int(round(a[0] * sc)), int(round(a[1] * sc)))
            p1 = (int(round(b[0] * sc)), int(round(b[1] * sc)))
            cv2.line(ink, p0, p1, 255, 2)

    def _draw_seg(p_a, p_b):
        cv2.line(ink, (int(round(p_a[0] * sc)), int(round(p_a[1] * sc))),
                 (int(round(p_b[0] * sc)), int(round(p_b[1] * sc))), 255, 2)

    # 0) Restore the upper segment of UPDATE99 (6-9 east edge) above #16's NE corner
    _draw_seg((1706.4, 695.3), (1687.4, 744.7))

    # 0b) Close 1.8 pt CAD gap between BOUND (x=589.1) and Airport Rd north ROW (x=590.9, y=467.5)
    _draw_seg((588.5, 466.96), (591.5, 467.67))

    # 1) Discontinued Airport Rd extension closing P/O 6-6 south edge
    _draw_seg((967.44, 554.64), (1092.00, 589.92))

    # 2) Valley Ave / Old Avenue Rd DISCONT edge closing 6-1 south edge + extending 6-1/6-2 divider
    d_pt0 = (1798.32, 719.76)
    d_pt1 = (1833.84, 727.92)
    d_pt2 = (1898.64, 733.20)
    d_pt3 = (1908.24, 734.64)
    d_pt4 = (1908.24, 738.24)
    div_hit = _line_intersection((1939.68, 712.56), (1827.12, 726.48), d_pt0, d_pt1)
    assert div_hit is not None
    _draw_seg(d_pt0, div_hit)
    _draw_seg(div_hit, d_pt1)
    _draw_seg(d_pt1, d_pt2)
    _draw_seg(d_pt2, d_pt3)
    _draw_seg(d_pt3, d_pt4)
    _draw_seg((1827.12, 726.48), div_hit)
    _draw_seg((2034.96, 738.24), (2038.08, 741.84))

    # 3) Old Avenue Rd DISCONT edge closing lot 6 (NE side) and lot 8 (SW side)
    _draw_seg((1479.60, 933.60), (1614.24, 1075.68))
    _draw_seg((1812.48, 1220.88), (1993.44, 1348.80))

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
        if p["is_partial"]:
            col = (0, 210, 255)
        elif p["lot_canon"] in exp_lots:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (90, 190, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (160, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.32, img, 0.68, 0)
    for p in parcels:
        rp = Polygon(p["rings"][0], p["rings"][1:]).representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        prefix = "p/o " if p["is_partial"] else ""
        tag = f"{prefix}{p['lot_canon']} ({p['calc_acres_utm']:.1f})" if p["lot_canon"] else f"UNL ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 28, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, tag, (cx - 28, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 170), 1, cv2.LINE_AA)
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

    labels = [
        {"lot_canon": "2-1", "lot_raw": "2-1", "owner_sheet": "M10", "is_partial": False, "pt": (613.9, 462.8)},
        {"lot_canon": "2", "lot_raw": "2", "owner_sheet": "M10", "is_partial": False, "pt": (735.8, 483.4)},
        {"lot_canon": "4", "lot_raw": "4", "owner_sheet": "M10", "is_partial": False, "pt": (900.8, 510.8)},
        {"lot_canon": "1-1", "lot_raw": "1-1", "owner_sheet": "M10", "is_partial": False, "pt": (656.4, 522.2)},
        {"lot_canon": "1", "lot_raw": "1", "owner_sheet": "M10", "is_partial": False, "pt": (704.0, 530.6)},
        {"lot_canon": "6-6", "lot_raw": "P/O 6-6", "owner_sheet": "M10", "is_partial": True, "pt": (1034.5, 537.0)},
        {"lot_canon": "6-9", "lot_raw": "6-9", "owner_sheet": "M10", "is_partial": False, "pt": (1253.9, 573.0)},
        {"lot_canon": "3-1", "lot_raw": "3-1", "owner_sheet": "M10", "is_partial": False, "pt": (612.2, 588.9)},
        {"lot_canon": "1-2", "lot_raw": "1-2", "owner_sheet": "M10", "is_partial": False, "pt": (684.9, 610.8)},
        {"lot_canon": "6-10", "lot_raw": "6-10", "owner_sheet": "M10", "is_partial": False, "pt": (1575.0, 614.0)},
        {"lot_canon": "6-5", "lot_raw": "6-5", "owner_sheet": "M10", "is_partial": False, "pt": (1860.1, 615.7)},
        {"lot_canon": "6-4", "lot_raw": "6-4", "owner_sheet": "M10", "is_partial": False, "pt": (1898.7, 643.7)},
        {"lot_canon": "6-3", "lot_raw": "6-3", "owner_sheet": "M10", "is_partial": False, "pt": (1902.8, 670.6)},
        {"lot_canon": "6-2", "lot_raw": "6-2", "owner_sheet": "M10", "is_partial": False, "pt": (1926.1, 696.6)},
        {"lot_canon": "6-1", "lot_raw": "6-1", "owner_sheet": "M10", "is_partial": False, "pt": (1981.6, 721.4)},
        {"lot_canon": "6-6", "lot_raw": "6-6", "owner_sheet": "M10", "is_partial": False, "pt": (850.5, 830.0)},
        {"lot_canon": "6-7", "lot_raw": "6-7", "owner_sheet": "M10", "is_partial": False, "pt": (1731.2, 956.6)},
        {"lot_canon": "6-8", "lot_raw": "6-8", "owner_sheet": "M10", "is_partial": False, "pt": (1241.3, 1008.5)},
        {"lot_canon": "6", "lot_raw": "6", "owner_sheet": "M10", "is_partial": False, "pt": (1419.3, 1084.4)},
        {"lot_canon": "8", "lot_raw": "8", "owner_sheet": "M10", "is_partial": False, "pt": (1909.1, 1168.1)},
    ]

    used_face_idx = set()
    parcels = []
    for lbl in labels:
        pt = Point(lbl["pt"])
        hits = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)]
        if not hits:
            raise RuntimeError(f"M10 label {lbl['lot_raw']} at {lbl['pt']} fell in no face! (total={len(faces)})")
        fi = min(hits, key=lambda i: geom_list[i].area)
        if fi in used_face_idx:
            raise RuntimeError(f"M10 label {lbl['lot_raw']} shares face {fi} with another label!")
        used_face_idx.add(fi)
        poly, ac = faces[fi]
        note = ""
        if lbl["lot_raw"] == "P/O 6-6":
            note = "Same-sheet partial of 10-6-6 north of discontinued Airport Rd; closed on south by DISCONT edge"
        elif lbl["lot_canon"] == "6-7":
            note = "Includes #16 (79.9 ac) merged via UPDATE99 Z-hook; split from 6-1/6-2 along DISCONT edge"
        elif lbl["lot_canon"] in ("6-1", "6-2"):
            note = "Split via extended 6-1/6-2 PARCEL divider and DISCONT upper edge"
        elif lbl["lot_canon"] in ("6", "8"):
            note = "Closed along Old Avenue Rd DISCONT edge"
        parcels.append({
            "owner_sheet": lbl["owner_sheet"],
            "lot_canon": lbl["lot_canon"],
            "lot_raw": lbl["lot_raw"],
            "map_acres": None,
            "calc_acres_utm": round(ac, 3),
            "is_partial": lbl["is_partial"],
            "note": note,
            "rings": _poly_to_rings(poly),
            "_geom": poly,
        })

    print(f"M10 faces={len(faces)}, matched={len(parcels)}, dropped={len(faces) - len(parcels)}:")
    for i, (poly, ac) in enumerate(faces):
        if i not in used_face_idx:
            rp = poly.representative_point()
            print(f"  DROPPED face #{i}: ac={ac:.3f} rep=({rp.x:.1f},{rp.y:.1f})")

    # Trim any tiny raster-dilation overlaps (>0.2 m^2)
    parcels.sort(key=lambda p: p["calc_acres_utm"])
    accepted_utm = []
    accepted_idx = []
    for idx, p in enumerate(parcels):
        g_pt = G.clean_polygonal(p["_geom"])
        g_utm = _pt_to_utm(g_pt, tf)
        overlappers_pt = []
        for ai, a_utm in zip(accepted_idx, accepted_utm):
            if g_utm.intersects(a_utm) and g_utm.intersection(a_utm).area > 0.2:
                overlappers_pt.append(parcels[ai]["_geom"])
        if overlappers_pt:
            g_pt = G.clean_polygonal(g_pt.difference(unary_union(overlappers_pt)))
            parts = _poly_list(g_pt)
            g_pt = max(parts, key=lambda q: q.area)
            g_utm = _pt_to_utm(g_pt, tf)
        p["_geom"] = g_pt
        p["rings"] = _poly_to_rings(g_pt)
        p["calc_acres_utm"] = round(abs(g_utm.area) / 4046.8564224, 3)
        accepted_utm.append(g_utm)
        accepted_idx.append(idx)

    # Strict validation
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
    assert invalid == 0, f"M10 invalid={invalid}"
    assert n_ov == 0, f"M10 overlaps={n_ov} max={max_ov:.2f} m2"

    by_lot_ac = {}
    for p in parcels:
        by_lot_ac[p["lot_canon"]] = by_lot_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    exp_lots = set(exp["lots"].keys())
    matched_lots = set(by_lot_ac.keys()) & exp_lots
    print(f"M10 roll match: {len(matched_lots)}/{len(exp_lots)} missing={sorted(exp_lots - matched_lots)}")
    print("M10 area ratios:")
    for lc in sorted(exp_lots):
        tac = sum(r["taxacres"] or 0 for r in exp["lots"][lc])
        cac = by_lot_ac.get(lc, 0.0)
        ratio = cac / tac if tac > 0 else 0.0
        flag = " *** OUTLIER" if tac > 0 and (ratio > 1.5 or ratio < 0.67) else ""
        print(f"  {lc:5s}: calc={cac:7.2f} tax={tac:7.2f} ratio={ratio:.2f}{flag}")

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
