"""Verified extraction and labeling for Montville, ME tax map sheet 46.

Clean sheet: all 5 own-sheet lots (1-5) plus matchline partials from sheets 42
(Ruffingham Meadow State Game Mgt. Area, 42-99) and 47 (1-1, 1-3, 14, 14-1).
Fills the small text-loop hole inside 42-99. Drops Searsmont outside-town sky and
Acadia Way road ribbon.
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

SHEET = "46"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 5000
SIMPLIFY_EPS_PX = 1.2

LABELED_SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Own sheet 46 lots
    (725,  543,  "46", "1",    "1",                                     False, "46-1 (35.6 ac vs 44.0 ac roll)"),
    (595,  1043, "46", "2",    "2",                                     False, "46-2 (1.6 ac vs 1.5 ac roll)"),
    (928,  740,  "46", "3",    "3",                                     False, "46-3 (12.7 ac vs 15.0 ac roll)"),
    (108,  1446, "46", "4",    "4",                                     True,  "46-4 (14.9 ac; continues onto sheet 47 #19; 45.0 ac roll)"),
    (439,  1404, "46", "5",    "5",                                     False, "46-5 (12.1 ac vs 5.0 ac roll)"),
    # Cross-sheet matchline partials
    (1245, 146,  "42", "99",   "Ruffingham Meadow State Game Mgt. Area",True,  "State Game Mgt. Area (42-99, 235 ac total)"),
    (28,   56,   "47", "1-1",  "47-1.1",                                True,  "Matchline partial from sheet 47"),
    (254,  488,  "47", "1-3",  "47-1.3",                                True,  "Matchline partial from sheet 47 (continues onto 42)"),
    (198,  1864, "47", "14",   "47-14",                                 True,  "Matchline partial from sheet 47 (29.0 ac roll)"),
    (51,   2227, "47", "14-1", "47-14.1",                               True,  "Matchline partial from sheet 47 (continues onto 51)"),
]

DROP_SEEDS: list[tuple[float, float, str]] = [
    (2215, 1079, "Outside town (Searsmont)"),
    (371,  1092, "Acadia Way road ribbon"),
]


def _best_poly(geom):
    g = make_valid(geom)
    if g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    if hasattr(g, "geoms"):
        polys = [p for p in g.geoms if p.geom_type == "Polygon" and p.area > 0]
        return max(polys, key=lambda p: p.area) if polys else None
    return None


def _poly_utm_acres(poly: Polygon, sheet: str, tf: dict) -> float:
    ext = [G.rect_px_to_utm(sheet, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(sheet, x, y, tf) for x, y in r.coords] for r in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in r.coords] for r in poly.interiors]
    return [ext] + hs


def extract_faces(sheet: str) -> tuple[np.ndarray, list[Polygon]]:
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(sheet))
    ink = (im < INK_THRESH).astype(np.uint8)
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
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 32), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def main():
    tf = G.load_mosaic_transform()
    im, faces = extract_faces(SHEET)
    print(f"Sheet {SHEET}: extracted {len(faces)} faces")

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
    unclaimed = [
        (i, _poly_utm_acres(f, SHEET, tf), round(f.area), (round(f.representative_point().x, 1), round(f.representative_point().y, 1)))
        for i, f in enumerate(faces) if i not in face_to_seeds and i not in dropped_idx
    ]
    if unclaimed:
        print(f"  UNCLAIMED ({len(unclaimed)}): {unclaimed}")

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
