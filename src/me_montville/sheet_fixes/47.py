"""Verified extraction, repair, and labeling for Montville, ME tax map sheet 47.

Repairs vs. baseline vectorize.py:
  1. Uses make_valid + largest-polygon extraction instead of dropping MultiPolygons,
     recovering 47-11-2 (0.4 ac lot on Choate Rd).
  2. Draws the faint pencil dividing line between 47-5-1-2 and 47-21 along Trues Pond Rd
     (verified on zoomed scan).
  3. Re-attaches Z-hooked strips to their owning lots: #48 -> 47-15-2, #49 -> 47-6,
     #50 -> 47-2, #55 -> 47-14 (sheet 46 edge).
  4. Matches State of Me. D.O.T. parcel/road (#24 + #46) to 47-99 (217 Acadia Hwy,
     17.0 ac total incl. sheet 43).
  5. Drops merged road ribbon (#11: Acadia Way/Choate Rd/Trues Pond Rd/North Ridge Rd)
     and North Ridge Rd top-edge sliver (#57).
"""
from __future__ import annotations
import json
import os
import sys

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "47"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 2500
SIMPLIFY_EPS_PX = 1.2

INK_SEALS: list[tuple[int, int, int, int, int]] = [
    # Faint pencil dividing line separating 47-5-1-2 (SW) from 47-21 (NE)
    (492, 1152, 574, 1211, 2),
]

# Seed points (x, y) -> (owner_sheet, lot_canon, lot_raw, is_partial, note).
LABELED_SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Own sheet 47 lots
    (2868, 368,  "47", "1-1",    "1.1",     True,  "47-1-1 (42.3 ac; continues onto 43, 46; 78.5 ac roll)"),
    (2942, 638,  "47", "1-1-1",  "1.1.1",   False, "47-1-1-1 (1.9 ac vs 2.32 ac roll)"),
    (2714, 571,  "47", "1-2",    "1.2",     False, "47-1-2 (3.4 ac vs 4.0 ac roll)"),
    (3423, 477,  "47", "1-3",    "1.3",     True,  "47-1-3 (19.3 ac; continues onto 42, 46; 74.8 ac roll)"),
    (1948, 653,  "47", "2",      "2",       False, "47-2 main (5.6 ac; plus #50 Z-hook = 6.3 ac vs 6.5 ac roll)"),
    (1825, 774,  "47", "2",      "2",       True,  "47-2 Z-hooked strip (0.7 ac, linked to 47-2)"),
    (1722, 543,  "47", "3",      "3",       False, "47-3 (1.0 ac vs 0.75 ac roll)"),
    (1592, 500,  "47", "4",      "4",       False, "47-4 (1.7 ac vs 2.0 ac roll)"),
    (666,  1402, "47", "5-1-1",  "5.1.1",   True,  "47-5-1-1 (82.8 ac; continues onto 48; 101.0 ac roll)"),
    (475,  1215, "47", "5-1-2",  "5.1.2",   False, "47-5-1-2 SW of faint line (1.2 ac roll)"),
    (580,  1115, "47", "21",     "21",      False, "47-21 NE of faint line (1.75 ac roll; faint label '21')"),
    (717,  870,  "47", "5-1-3",  "5.1.3",   False, "47-5-1-3 (1.0 ac vs 1.0 ac roll)"),
    (756,  1061, "47", "5-1-4",  "5.1.4",   False, "47-5-1-4 (0.3 ac vs 0.75 ac roll)"),
    (1372, 796,  "47", "5-1-5",  "5.1.5",   False, "47-5-1-5 (28.4 ac vs 36.0 ac roll)"),
    (1772, 858,  "47", "5-2",    "5.2",     False, "47-5-2 (2.0 ac vs 3.2 ac roll)"),
    (892,  331,  "47", "6",      "6",       False, "47-6 main (5.4 ac; plus #49 Z-hook = 6.1 ac vs 6.0 ac roll)"),
    (471,  268,  "47", "6",      "6",       True,  "47-6 Z-hooked strip (0.7 ac, linked to 47-6)"),
    (394,  724,  "47", "7",      "7",       False, "47-7 (32.2 ac vs 37.0 ac roll)"),
    (500,  879,  "47", "7-1",    "7.1",     False, "47-7-1 (1.0 ac vs 1.25 ac roll)"),
    (611,  971,  "47", "8",      "8",       False, "47-8 (1.1 ac vs 1.25 ac roll)"),
    (711,  1021, "47", "9",      "9",       False, "47-9 (1.3 ac vs 2.0 ac roll)"),
    (1435, 1620, "47", "10-1-1", "10.1.1",  True,  "47-10-1-1 (49.7 ac; continues onto 51; 19.5 ac roll — check 10-1-3)"),
    (1826, 1276, "47", "10-1-2", "10.1.2",  False, "47-10-1-2 (11.8 ac vs 10.0 ac roll)"),
    (2119, 763,  "47", "10-2",   "10.2",    False, "47-10-2 (5.8 ac vs 5.0 ac roll)"),
    (2473, 1167, "47", "11-1",   "11.1",    False, "47-11-1 (36.3 ac vs 42.0 ac roll)"),
    (2105, 1595, "47", "11-2",   "11.2",    False, "47-11-2 (recovered GeometryCollection; 0.4 ac roll)"),
    (3228, 1114, "47", "12",     "12",      False, "47-12 (26.4 ac vs 35.5 ac roll)"),
    (3109, 1610, "47", "13",     "13",      False, "47-13 (22.2 ac vs 25.0 ac roll)"),
    (2832, 1859, "47", "14",     "14",      True,  "47-14 main (39.7 ac; continues onto 46; 29.0 ac roll)"),
    (3582, 1910, "47", "14",     "14",      True,  "47-14 sliver along sheet 46 (Z-hook links to 47-14)"),
    (3429, 2262, "47", "14-1",   "14.1",    True,  "47-14-1 (7.8 ac; continues onto 46, 51; 20.0 ac roll)"),
    (1673, 1970, "47", "15-1-1", "15.1",    True,  "Printed 15.1 (22.6 ac; continues onto 51; 36.7 ac roll)"),
    (2079, 2127, "47", "15-1-2", "15.1.2",  False, "47-15-1-2 (2.3 ac vs 3.3 ac roll)"),
    (2010, 1920, "47", "15-2",   "15.2",    False, "47-15-2 main (4.6 ac; plus #48 Z-hook = 5.5 ac vs 5.0 ac roll)"),
    (1955, 1790, "47", "15-2",   "15.2",    True,  "47-15-2 Z-hooked strip (0.9 ac, linked to 47-15-2)"),
    (785,  2127, "47", "16",     "16",      False, "47-16 (14.2 ac vs 24.0 ac roll)"),
    (376,  2083, "47", "17-1",   "17.1",    False, "Printed 17.1 (17.4 ac; roll lists 17-1-1 3 ac & 17-2 0.5 ac)"),
    (226,  2351, "47", "17-1-2", "17.1.2",  True,  "47-17-1-2 (0.7 ac; continues onto 51/48; 2.0 ac roll)"),
    (1544, 308,  "47", "18-1",   "18.1",    False, "47-18-1 (1.8 ac vs 1.25 ac roll)"),
    (2316, 1886, "47", "19",     "19",      False, "47-19 (7.9 ac vs 8.0 ac roll)"),
    (1857, 129,  "47", "99",     "State of Me. D.O.T. Road", True, "47-99 (217 Acadia Hwy, 17.0 ac incl. sheet 43)"),
    (1446, 267,  "47", "99",     "State of Me. D.O.T.",      True, "47-99 Z-hooked parcel (linked across dashed DOT road)"),

    # Cross-sheet matchline partials
    (794,  108,  "43", "2",      "43-2",    True,  "Matchline partial from sheet 43"),
    (1349, 174,  "43", "9",      "43-9",    True,  "Matchline partial from sheet 43"),
    (343,  75,   "43", "11-1",   "43-11.1", True,  "Matchline partial from sheet 43"),
    (101,  61,   "43", "11-2",   "43-11.2", True,  "Matchline partial from sheet 43"),
    (479,  15,   "43", "11-2",   "43-11.2", True,  "Matchline partial from sheet 43 (north of North Ridge Rd)"),
    (2208, 235,  "43", "12",     "43-12",   True,  "Matchline partial from sheet 43"),
    (3440, 1454, "46", "4",      "46-4",    True,  "Matchline partial from sheet 46"),
    (192,  428,  "48", "22",     "48-22",   True,  "Matchline partial from sheet 48"),
    (88,   1863, "48", "45",     "48-45",   True,  "Matchline partial from sheet 48"),
    (139,  2055, "48", "45-3",   "48-45.3", True,  "Matchline partial from sheet 48"),
    (2393, 2145, "51", "1-2",    "51-1.2",  True,  "Matchline partial from sheet 51"),
    (1843, 2268, "51", "2-1",    "51-2.1",  True,  "Matchline partial from sheet 51"),
    (1931, 2243, "51", "2-3",    "51-2.3",  True,  "Printed 51-2.3; not in 2026 tax roll"),
    (1337, 2370, "51", "4",      "51-4",    True,  "Matchline partial from sheet 51"),
    (1022, 2224, "51", "5",      "51-5",    True,  "Matchline partial from sheet 51"),
    (2688, 2113, "51", "25",     "51-25",   True,  "Matchline partial from sheet 51"),
]

DROP_SEEDS: list[tuple[float, float, str]] = [
    (2070, 1238, "Merged road ribbons (Acadia Way/Choate Rd/Trues Pond Rd/North Ridge Rd)"),
    (547,  43,   "North Ridge Rd stub at north neatline"),
]


def _flatten_polys(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom] if geom.area > 0 else []
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_flatten_polys(g))
        return out
    return []


def _best_poly(geom):
    polys = _flatten_polys(make_valid(geom))
    return max(polys, key=lambda p: p.area) if polys else None


def _poly_utm_acres(poly: Polygon, sheet: str, tf: dict) -> float:
    ext = [G.rect_px_to_utm(sheet, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(sheet, x, y, tf) for x, y in r.coords] for r in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in r.coords] for r in poly.interiors]
    return [ext] + hs


def extract_faces(sheet: str, ink_thresh: int, ink_seals: list) -> tuple[np.ndarray, list[Polygon]]:
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(sheet))
    ink = (im < ink_thresh).astype(np.uint8)
    for x1, y1, x2, y2, th in ink_seals:
        cv2.line(ink, (x1, y1), (x2, y2), 1, thickness=th)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = (1 - ink_closed).astype(np.uint8) * 255
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean_white = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean_white[cc == i] = 255
    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys: list[Polygon] = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX:
                continue
            approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
            if len(approx) < 3:
                continue
            ring = [(float(p[0][0]), float(p[0][1])) for p in approx]
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                    h_app = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                    if len(h_app) >= 3:
                        holes.append([(float(p[0][0]), float(p[0][1])) for p in h_app])
                ch = hier[ch][0]
            poly = _best_poly(Polygon(ring, holes))
            if poly is not None and poly.area >= MIN_FACE_PX:
                polys.append(poly)
    polys.sort(key=lambda p: -p.area)
    return im, polys


def _render_qa(sheet: str, im: np.ndarray, parcels: list[dict], out_png: str):
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for i, rec in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in rec["rings"][0]], dtype=np.int32)
        is_cross = rec["owner_sheet"] != sheet
        col = (200, 215, 245) if is_cross else palette[i % len(palette)]
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, (0, 0, 170) if is_cross else (0, 110, 0), 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for rec in parcels:
        p = Polygon(rec["rings"][0], rec["rings"][1:])
        rp = p.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{rec['owner_sheet']}-{rec['lot_canon']}" if rec["owner_sheet"] != sheet else rec["lot_canon"]
        tag = f"{lbl} ({rec['calc_acres_utm']:.1f})"
        col = (0, 0, 160) if rec["owner_sheet"] != sheet else (0, 85, 0)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def main():
    tf = G.load_mosaic_transform()
    im, faces = extract_faces(SHEET, INK_THRESH, INK_SEALS)
    print(f"Sheet {SHEET}: extracted {len(faces)} faces at thr={INK_THRESH}")

    face_to_seeds: dict[int, list] = {}
    for entry in LABELED_SEEDS:
        sx, sy, osh, lc, lraw, is_p, note = entry
        hit = next((i for i, f in enumerate(faces) if f.contains(Point(sx, sy))), None)
        if hit is None:
            print(f"  WARNING: seed ({sx},{sy}) {osh}-{lc} missed all faces!")
            continue
        face_to_seeds.setdefault(hit, []).append(entry)

    dropped_idx = {
        hit for sx, sy, _ in DROP_SEEDS
        if (hit := next((i for i, f in enumerate(faces) if f.contains(Point(sx, sy))), None)) is not None
    }
    for fi, entries in face_to_seeds.items():
        if len(entries) > 1:
            print(f"  CONFLICT face {fi}: {[(e[2], e[3]) for e in entries]}")
        if fi in dropped_idx:
            print(f"  WARNING face {fi} matched BOTH labeled and dropped!")

    unclaimed = [
        (i, _poly_utm_acres(f, SHEET, tf), round(f.area), (round(f.representative_point().x, 1), round(f.representative_point().y, 1)))
        for i, f in enumerate(faces) if i not in face_to_seeds and i not in dropped_idx
    ]
    if unclaimed:
        print(f"  UNCLAIMED ({len(unclaimed)}):")
        for u in unclaimed:
            print(f"    face {u[0]:3d}: {u[1]:6.3f} ac ({u[2]:7d} px) rep={u[3]}")

    selected = [(faces[fi], entries[0]) for fi, entries in sorted(face_to_seeds.items())]
    selected.sort(key=lambda x: x[0].area)
    accepted: list[Polygon] = []
    parcels = []
    for poly, entry in selected:
        _, _, osh, lc, lraw, is_p, note = entry
        p = poly
        for prev in accepted:
            if p.intersects(prev) and p.intersection(prev).area > 0:
                p = _best_poly(p.difference(prev))
                if p is None:
                    break
        if p is None or p.area < MIN_FACE_PX:
            continue
        assert p.is_valid
        accepted.append(p)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(_poly_utm_acres(p, SHEET, tf), 3),
            "is_partial": bool(is_p),
            "note": note,
            "rings": _poly_to_rings(p),
        })

    n_invalid = sum(1 for r in parcels if not Polygon(r["rings"][0], r["rings"][1:]).is_valid)
    geoms = [Polygon(r["rings"][0], r["rings"][1:]) for r in parcels]
    tree = STRtree(geoms)
    n_ov = 0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            if j <= i:
                continue
            ov = g.intersection(geoms[j]).area
            if ov > 1e-4:
                n_ov += 1

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    with open(out_json, "w") as f:
        json.dump({
            "sheet": SHEET,
            "map_num": C.SHEETS[SHEET]["map_num"],
            "map_code": C.SHEETS[SHEET]["map_code"],
            "parcels": parcels,
        }, f)
    _render_qa(SHEET, im, parcels, out_png)
    print(f"Wrote {out_json} ({len(parcels)} parcels, invalid={n_invalid}, overlaps={n_ov}) and {out_png}")


if __name__ == "__main__":
    main()
