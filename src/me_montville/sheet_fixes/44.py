"""Verified extraction, repair, and labeling for Montville, ME tax map sheet 44.

Repairs vs. baseline vectorize.py:
  1. Uses make_valid + largest-polygon extraction instead of dropping faces whose
     approxPolyDP/buffer(0) produced a MultiPolygon (recovering 44-1 NW and 44-10).
  2. Seals tiny 1-4 px ink breaks along 44-2.3 (faint gray lines vs 44-2), 44-4 SE
     corner (which leaked into Acadia Way), and the Kingdom Bog SE shoreline exit
     at x=3593..3599, y~995 (separating open Kingdom Bog from 44-1 SE upland).
  3. Drops outside-town/non-parcel faces: Kingdom Bog, NE Pond, road ribbons
     (Acadia Way, Thompson Rd, Kingdom Rd, New Ireland Rd), streams, and text specks.
  4. Maps cross-sheet matchline partials to their owning sheets (39, 40, 43, 45, 48).
"""
from __future__ import annotations
import json
import os
import sys

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "44"
INK_THRESH = 226
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 2500
SIMPLIFY_EPS_PX = 1.2

# Explicit ink seals (x1, y1, x2, y2, thickness) verified against rectified/44.png.
INK_SEALS: list[tuple[int, int, int, int, int]] = [
    # Seal Kingdom Bog SE shoreline exit into the east neatline border (gap ~3 px at x=3594..3596, y=995)
    (3589, 996, 3599, 996, 3),
    # Seal exact 1-2 px gaps along Kingdom Bog south shoreline (found via dil1 boundary diff)
    (3130, 1053, 3135, 1053, 3),
    (2711, 1410, 2717, 1412, 3),
    # Seal 44-4 SE line to Acadia Way SW edge (tiny gap near (183, 1465))
    (175, 1467, 192, 1462, 2),
]

# Seed points (x, y) -> (owner_sheet, lot_canon, lot_raw, is_partial, note).
# Coordinates verified against rectified/44.png and neighbor sheets 39, 40, 43, 45, 48.
LABELED_SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Own sheet 44 lots
    (2900, 450,  "44", "1",     "1",     True,  "44-1 NW upland (continues onto 39, 43, 48; 339.7 ac total)"),
    (3200, 1800, "44", "1",     "1",     True,  "44-1 SE upland across Kingdom Bog (Z-hook; continues onto 43, 48)"),
    (1300, 400,  "44", "2",     "2",     True,  "44-2 west of stream (Z-hook to main 44-2; 332 ac total incl. sheet 39)"),
    (1559, 706,  "44", "2",     "2",     True,  "44-2 east of stream (continues onto sheet 39)"),
    (2329, 1337, "44", "2-1",   "2.1",   False, "44-2-1 (11.2 ac vs 11.0 ac roll)"),
    (2243, 484,  "44", "2-2",   "2.2",   True,  "44-2-2 (30.3 ac; tiny tip on sheet 39; 33.0 ac roll)"),
    (500,  750,  "44", "2-3",   "2.3",   True,  "44-2-3 (continues onto sheet 45 #22; 33.0 ac roll)"),
    (263,  1327, "44", "3",     "3",     False, "44-3 (3.1 ac vs 7.0 ac roll)"),
    (100,  1421, "44", "4",     "4",     False, "44-4 (0.9 ac vs 1.0 ac roll)"),
    (642,  1447, "44", "5",     "5",     False, "Printed as 5; roll lists 44-5-2-2 (13.0 ac) instead of 5"),
    (828,  1624, "44", "5-2",   "5.2",   False, "44-5-2 (9.2 ac vs 9.0 ac roll)"),
    (689,  1786, "44", "5-2-1", "5.2.1", False, "44-5-2-1 (0.8 ac vs 1.0 ac roll; 300x150 ft)"),
    (2578, 758,  "44", "7",     "7",     False, "Printed as 7; not in 2026 tax roll"),
    (2132, 2036, "44", "8",     "8",     False, "44-8 (1.3 ac vs 1.0 ac roll)"),
    (1935, 2103, "44", "9",     "9",     True,  "44-9 main west of Kingdom Rd (continues onto sheet 48; 8.2 ac roll)"),
    (1741, 1970, "44", "9",     "9",     True,  "44-9 strip west of stream (Z-hook across stream to 44-9)"),
    (2104, 2378, "44", "9",     "9",     True,  "44-9 south tip along New Ireland/Kingdom Rd (continues onto 48)"),
    (1850, 1200, "44", "10",    "10",    True,  "44-10 east of stream (43.1 ac; Z-hook to west half; 69.0 ac roll)"),
    (1500, 1650, "44", "10",    "10",    True,  "44-10 west of stream (~17.6 ac; Z-hook to east half; 69.0 ac roll)"),
    (1057, 1829, "44", "11",    "11",    False, "44-11 (18.4 ac vs 20.15 ac roll)"),
    (617,  2043, "44", "12",    "12",    False, "44-12 (5.1 ac vs 5.0 ac roll)"),
    (346,  1722, "44", "13",    "13",    False, "44-13 (5.6 ac vs 6.0 ac roll)"),
    (275,  2168, "44", "14",    "14",    True,  "44-14 (continues onto 45, 48, 49; 26.63 ac roll)"),
    (791,  2224, "44", "15",    "15",    False, "44-15 (2.1 ac vs 2.0 ac roll)"),
    (934,  2284, "44", "16",    "16",    False, "44-16 (1.1 ac vs 1.0 ac roll)"),
    (1321, 2124, "44", "17",    "17",    False, "44-17 (6.5 ac vs 7.0 ac roll)"),
    (1023, 2189, "44", "17-1",  "17.1",  False, "44-17-1 (1.6 ac vs 2.0 ac roll)"),
    (1560, 2192, "44", "18",    "18",    True,  "44-18 (6.0 ac; continues onto sheet 48; 6.85 ac roll)"),
    (1701, 2246, "44", "19",    "19",    True,  "44-19 (4.1 ac; continues onto sheet 48; 2.5 ac roll)"),
    (2116, 2227, "44", "21",    "21",    False, "44-21 (1.4 ac vs 1.75 ac roll)"),
    (2258, 2359, "44", "22-1",  "22.1",  True,  "44-22-1 (0.7 ac; continues onto sheet 48; 2.0 ac roll)"),
    (2176, 2327, "44", "22-2",  "22.2",  False, "44-22-2 (1.0 ac vs 2.0 ac roll)"),
    (2942, 2263, "44", "23",    "23",    True,  "44-23 (8.1 ac; continues onto sheet 48; 17.5 ac roll)"),
    (2048, 1979, "44", "25",    "25",    False, "44-25 (0.6 ac vs 0.5 ac roll)"),
    (1146, 2255, "44", "26",    "26",    True,  "44-26 (2.4 ac; tiny tip on sheet 48; 2.95 ac roll)"),

    # Cross-sheet matchline partials
    (2453, 22,   "39", "5-3-1", "39-5.3.1", True, "Matchline partial from sheet 39"),
    (2613, 132,  "39", "5-1",   "39-5.1",   True, "Matchline partial from sheet 39"),
    (2761, 15,   "39", "5-2",   "39-5.2",   True, "Matchline partial from sheet 39"),
    (2756, 136,  "39", "6",     "39-6",     True, "Matchline partial from sheet 39"),
    (187,  391,  "40", "14-2",  "40-14.2",  True, "Matchline partial from sheet 40 (continues onto 39, 45)"),
    (3404, 868,  "43", "5",     "43-5",     True, "Island in Kingdom Bog labeled 43-5; not in 2026 roll"),
    (3585, 1567, "43", "11-2",  "43-11.2",  True, "Z-hook matchline sliver from sheet 43"),
    (3578, 2259, "43", "11-2",  "43-11.2",  True, "Matchline partial from sheet 43"),
    (26,   1516, "45", "11",    "45-11",    True, "Matchline partial from sheet 45 (29x80 corner)"),
    (17,   1435, "45", "11",    "45-11",    True, "Matchline partial from sheet 45 (sliver under '45-11' text)"),
    (68,   1614, "45", "25-1",  "45-25.1",  True, "Matchline partial from sheet 45"),
    (19,   1693, "45", "25-1-1","25-1.1",   True, "Arrow label 25-1.1 from sheet 45"),
    (137,  1807, "45", "25-1-2","45-25.1.2",True, "Matchline partial from sheet 45"),
    (163,  1998, "45", "25-1-3","45-25.1.3",True, "Matchline partial from sheet 45"),
    (357,  2361, "48", "12",    "48-12",    True, "Matchline partial from sheet 48"),
    (568,  2315, "48", "10",    "48-10",    True, "Matchline partial from sheet 48"),
    (766,  2350, "48", "10-1",  "48-10.1",  True, "Matchline partial from sheet 48"),
    (868,  2380, "48", "10-1",  "48-10.1",  True, "Matchline partial from sheet 48 (east sliver)"),
    (956,  2370, "48", "9",     "48-9",     True, "Matchline partial from sheet 48"),
    (1002, 2378, "48", "48",    "48-48",    True, "Matchline partial from sheet 48"),
    (1140, 2379, "48", "8",     "48-8",     True, "Matchline partial from sheet 48"),
]

# Non-parcel polygons explicitly dropped (seed point -> reason)
DROP_SEEDS: list[tuple[float, float, str]] = [
    (2750, 1150, "Kingdom Bog (open wetland)"),
    (3369, 490,  "Kingdom Bog NE lobe"),
    (3081, 57,   "Pond (NE corner)"),
    (522,  1769, "Acadia Way road ribbon"),
    (518,  2096, "Thompson Rd road ribbon"),
    (2108, 1867, "Kingdom Rd south ribbon"),
    (2464, 1078, "Kingdom Rd mid ribbon"),
    (2630, 335,  "Kingdom Rd north ribbon"),
    (1954, 2383, "New Ireland Rd road ribbon"),
    (1388, 1242, "Stream between 44-2 and 44-2.3/44-10"),
    (1640, 1560, "Stream between 44-10 and 44-9"),
    (2274, 1755, "Stream outflow of Kingdom Bog"),
    (2169, 2191, "Stream between 44-21 and 44-22-2"),
    (2185, 2025, "Stream east of 44-8"),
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
    H, W = im.shape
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
        for h in rec["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
            cv2.polylines(vis, [hpts], True, (0, 100, 0), 1)
        cv2.polylines(vis, [pts], True, (0, 0, 170) if is_cross else (0, 110, 0), 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for rec in parcels:
        p = Polygon(rec["rings"][0], rec["rings"][1:])
        rp = p.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{rec['owner_sheet']}-{rec['lot_canon']}" if rec["owner_sheet"] != sheet else rec["lot_canon"]
        tag = f"{lbl} ({rec['calc_acres_utm']:.1f})"
        col = (0, 0, 160) if rec["owner_sheet"] != sheet else (0, 85, 0)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def main():
    tf = G.load_mosaic_transform()
    im, faces = extract_faces(SHEET, INK_THRESH, INK_SEALS)
    print(f"Sheet {SHEET}: extracted {len(faces)} faces at thr={INK_THRESH}")

    face_to_seeds: dict[int, list] = {}
    for entry in LABELED_SEEDS:
        sx, sy, osh, lc, lraw, is_p, note = entry
        pt = Point(sx, sy)
        hit = next((i for i, f in enumerate(faces) if f.contains(pt)), None)
        if hit is None:
            print(f"  WARNING: seed ({sx},{sy}) {osh}-{lc} missed all faces!")
            continue
        face_to_seeds.setdefault(hit, []).append(entry)

    dropped_idx = set()
    for sx, sy, reason in DROP_SEEDS:
        pt = Point(sx, sy)
        hit = next((i for i, f in enumerate(faces) if f.contains(pt)), None)
        if hit is not None:
            dropped_idx.add(hit)

    # Report any conflicts, unclaimed faces
    for fi, entries in face_to_seeds.items():
        if len(entries) > 1:
            names = [(e[2], e[3]) for e in entries]
            print(f"  CONFLICT face {fi} ({_poly_utm_acres(faces[fi], SHEET, tf):.3f} ac): {names}")
        if fi in dropped_idx:
            ds = [r for dx, dy, r in DROP_SEEDS if faces[fi].contains(Point(dx, dy))]
            print(f"  WARNING face {fi} matched BOTH labeled {[(e[2], e[3]) for e in entries]} and dropped {ds}!")

    unclaimed = []
    for i, f in enumerate(faces):
        if i not in face_to_seeds and i not in dropped_idx:
            ac = _poly_utm_acres(f, SHEET, tf)
            rp = f.representative_point()
            unclaimed.append((i, ac, round(f.area), (round(rp.x, 1), round(rp.y, 1))))
    if unclaimed:
        print(f"  UNCLAIMED ({len(unclaimed)}):")
        for u in unclaimed:
            print(f"    face {u[0]:3d}: {u[1]:6.3f} ac ({u[2]:7d} px) rep={u[3]}")

    # Build parcels (dissolving nothing unless same face — keep separate parts labeled with is_partial)
    selected: list[tuple[Polygon, tuple]] = []
    for fi, entries in sorted(face_to_seeds.items()):
        selected.append((faces[fi], entries[0]))

    # Resolve any tiny approxPolyDP corner overlaps deterministically (smaller keeps border)
    selected.sort(key=lambda x: x[0].area)
    accepted: list[Polygon] = []
    parcels = []
    for poly, entry in selected:
        _, _, osh, lc, lraw, is_p, note = entry
        p = poly
        for prev in accepted:
            if p.intersects(prev):
                ia = p.intersection(prev).area
                if ia > 0:
                    p = _best_poly(p.difference(prev))
                    if p is None:
                        break
        if p is None or p.area < MIN_FACE_PX:
            continue
        rings = _poly_to_rings(p)
        rp = _best_poly(Polygon(rings[0], rings[1:]))
        assert rp is not None and rp.is_valid, f"Invalid rounded geom for {osh}-{lc}"
        accepted.append(p)
        ac = _poly_utm_acres(rp, SHEET, tf)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(ac, 3),
            "is_partial": bool(is_p),
            "note": note,
            "rings": _poly_to_rings(rp),
        })

    # Verify 0 invalid / 0 internal overlaps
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
                print(f"  OVERLAP {i} ({parcels[i]['owner_sheet']}-{parcels[i]['lot_canon']}) vs {j} ({parcels[j]['owner_sheet']}-{parcels[j]['lot_canon']}): {ov:.4f} px^2")

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    payload = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f)
    _render_qa(SHEET, im, parcels, out_png)
    print(f"Wrote {out_json} ({len(parcels)} parcels, invalid={n_invalid}, overlaps={n_ov}) and {out_png}")


if __name__ == "__main__":
    main()
