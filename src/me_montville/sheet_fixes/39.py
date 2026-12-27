"""Reproducible verification and fix script for Montville, ME Tax Map 39.

Fixes applied on top of rectified/39.png:
  1. Re-vectorize keeping ALL valid Polygon parts produced by buffer(0) (raw_polys.json
     dropped the huge contour containing both 39-4 and 44-2 because they touched at an
     X-crossing near (344, 1583) and buffer(0) yielded a MultiPolygon).
  2. Drop Kingdom Road ribbon and Pond inside 44-1 (confirmed labeled 'Pond' on Map 44).
  3. Capture Z-hooked partials across streams:
       - east side of 33-1 corner (NE) and west side of stream (NW, Z-hooked to 33-1)
       - west & SW sides of stream (Z-hooked to 40-14.2)
  4. Cross-check calc_acres_utm vs 2026 taxacres and note >25% discrepancies.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "39"
MAP_NUM = "39"
MAP_CODE = "039"

INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Each entry: (sample_x, sample_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Map-39-owned lots (all 9 roll accounts)
    (3356, 570, "39", "1", "1", True, "Continues onto Map 38 (39-1, 15.83 ac) and Map 33; sum 57.4 ac on 38+39 vs 86.0 ac roll"),
    (2896, 848, "39", "2", "2", False, ""),
    (1902, 1130, "39", "3", "3", False, ""),
    (500, 750, "39", "4", "4", True, "Continues onto Map 40/33 (150.0 ac roll); recovered from buffer(0) split of merged 4+44-2 contour"),
    (2609, 2350, "39", "5-1", "5.1", True, "Continues south onto Map 44 (39-5.1; 6.25 ac roll)"),
    (2785, 2191, "39", "5-2", "5.2", False, ""),
    (2497, 1637, "39", "5-3-1", "5.3.1", False, "Roll shows 44.75 ac (B4593P221, same owner as 39-3); map polygon measures 72.7 ac (+62.5%)"),
    (3038, 1731, "39", "5-3-2", "5.3.2", False, ""),
    (2982, 2152, "39", "6", "6", False, ""),
    # Cross-sheet partials
    (1613, 419, "33", "1", "33-1", True, ""),
    (726, 150, "33", "1", "p/o 33-1 (hooked)", True, "Z-hook across stream links to 33-1"),
    (3577, 25, "33", "1", "33-1", True, "Tiny NE corner labeled '33-1->'"),
    (3401, 1675, "38", "5", "38-5", True, ""),
    (57, 839, "40", "13", "40-13", True, ""),
    (464, 2006, "40", "14-2", "40-14.2", True, ""),
    (132, 1723, "40", "14-2", "p/o 40-14.2 (hooked)", True, "Z-hook across stream links to 40-14.2"),
    (134, 2276, "40", "14-2", "p/o 40-14.2 (hooked)", True, "Z-hook across stream links to 40-14.2"),
    (3305, 2126, "44", "1", "44-1", True, "Pond cutout at south edge excluded as water (labeled 'Pond' on Map 44)"),
    (1000, 1200, "44", "2", "44-2", True, "Recovered from buffer(0) split of merged 4+44-2 contour"),
    (2346, 2347, "44", "2-2", "44-2.2", True, ""),
]


def _extract_faces(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=2)
    white = (1 - ink_c).astype(np.uint8) * 255
    contours, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces: list[Polygon] = []
    if hier is None:
        return faces
    hier = hier[0]
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        if cv2.contourArea(cnt) < MIN_FACE_PX:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ring = [(float(p[0][0]), float(p[0][1])) for p in approx]
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    holes.append([(float(p[0][0]), float(p[0][1])) for p in ha])
            ch = hier[ch][0]
        poly = Polygon(ring, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        parts = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        for pt in parts:
            if pt.geom_type == "Polygon" and not pt.is_empty and pt.area >= MIN_FACE_PX:
                faces.append(pt)
    return faces


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    def _rr(seq):
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in seq]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts
    return [_rr(poly.exterior.coords)] + [_rr(h.coords) for h in poly.interiors]


def _load_roll_acres() -> dict[str, float | None]:
    roll = json.load(open(C.TAX_ROLL_JSON))
    return {r["parcelid"].upper(): r.get("taxacres") for r in roll["records"] if r.get("parcelid")}


def _utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    holes = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _validate_and_render(parcels: list[dict], roll_ac: dict[str, float | None]) -> None:
    geoms = []
    for p in parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        if not g.is_valid or g.is_empty:
            raise AssertionError(f"Invalid/empty polygon: {p['owner_sheet']}-{p['lot_canon']}")
        geoms.append(g)
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            inter = geoms[i].intersection(geoms[j])
            if not inter.is_empty and inter.area > 1.0:
                raise AssertionError(f"Overlap {inter.area:.1f} px^2 between {parcels[i]['lot_canon']} and {parcels[j]['lot_canon']}")

    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (175, 230, 200), (225, 185, 185),
    ]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        is_x = p["owner_sheet"] != SHEET
        col = (230, 205, 230) if is_x else palette[i % len(palette)]
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hp = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hp], (255, 255, 255))
        tac = roll_ac.get(f"{int(p['owner_sheet'])}-{p['lot_canon']}".upper())
        bad_ratio = (not p["is_partial"] and tac and tac > 0 and not (0.75 <= p["calc_acres_utm"] / tac <= 1.33))
        edge_col = (0, 0, 220) if bad_ratio else ((150, 0, 150) if is_x else (160, 60, 0))
        cv2.polylines(vis, [pts], True, edge_col, 2 if bad_ratio else 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for i, p in enumerate(parcels):
        rp = geoms[i].representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{p['owner_sheet']}-{p['lot_canon']}*" if p["is_partial"] else p["lot_canon"]
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        txt_col = (120, 0, 120) if p["owner_sheet"] != SHEET else (140, 0, 0)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt_col, 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{SHEET}_verified.png"), blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    roll_ac = _load_roll_acres()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    faces = _extract_faces(im)
    used: set[int] = set()
    parcels = []
    for sx, sy, osh, lc, lraw, is_part, note in SEEDS:
        pt = Point(sx, sy)
        hits = [(idx, f) for idx, f in enumerate(faces) if f.contains(pt)]
        if not hits:
            raise RuntimeError(f"No face at ({sx}, {sy}) for {osh}-{lc}")
        idx, face = min(hits, key=lambda kv: kv[1].area)
        if idx in used:
            raise RuntimeError(f"Duplicate face idx={idx} for {osh}-{lc}")
        used.add(idx)
        rings = _poly_rings(face)
        ac_utm = round(_utm_acres(rings, tf), 3)
        tac = roll_ac.get(f"{int(osh)}-{lc}".upper())
        if not is_part and tac and tac > 0:
            ratio = ac_utm / tac
            if not (0.75 <= ratio <= 1.33):
                disc = f"area discrepancy: {ac_utm:.2f} vs {tac:.2f} ac ({100*(ratio-1):+.1f}%)"
                note = f"{note}; {disc}" if note else disc
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac_utm,
            "is_partial": is_part,
            "note": note,
            "rings": rings,
        })
    unused = [(i, round(f.area, 0), tuple(round(v, 0) for v in f.representative_point().coords[0])) for i, f in enumerate(faces) if i not in used]
    print(f"Sheet {SHEET}: matched {len(parcels)} parcels; dropped {len(unused)} non-parcel faces: {unused}")
    _validate_and_render(parcels, roll_ac)
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump({"sheet": SHEET, "map_num": MAP_NUM, "map_code": MAP_CODE, "parcels": parcels}, f)
    for p in parcels:
        tac = roll_ac.get(f"{int(p['owner_sheet'])}-{p['lot_canon']}".upper())
        r_str = f"{p['calc_acres_utm']/tac:.2f}" if (tac and tac > 0 and not p['is_partial']) else "-"
        print(f"  {p['owner_sheet']}-{p['lot_canon']:10s} part={str(p['is_partial']):5s} utm={p['calc_acres_utm']:6.2f} tax={str(tac):>6s} ratio={r_str}")


if __name__ == "__main__":
    main()
