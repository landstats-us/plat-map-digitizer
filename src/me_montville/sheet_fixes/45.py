"""Verified extraction, repair, and labeling for Montville, ME tax map sheet 45.

Repairs vs. baseline vectorize.py:
  1. Draws the faint real boundary line between 45-1 and 40-14.2 from (2744, 42)
     to (2597, 643) (verified against sheet 40 bottom seam and enhanced scan).
  2. Uses INK_THRESH=245 (with morphological close) so faint hairline lines cleanly
     separate 45-14.1 / 45-24 / 45-26, and keeps largest valid polygon via make_valid
     so vectorize.py's dropped MultiPolygons (2.1.2, 14.1, 14.2, 24, 26, 25.1.2,
     15.1.2) are all recovered cleanly.
  3. Merges the two halves of 40-14.3 (#39 + #40, split by text baseline) and
     absorbs the V.F.D. building box (#46) into 45-7-1 (and #47 corner into 45-5).
  4. Drops Mud Pond, Liberty outside-town sky, and road ribbons.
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

SHEET = "45"
INK_THRESH = 244
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 2500
SIMPLIFY_EPS_PX = 1.2

# Explicit ink seals verified against rectified/45.png and neighbor sheet 40.
INK_SEALS: list[tuple[int, int, int, int, int]] = [
    # Straight boundary between 45-1 and 40-14.2 (top jog meets straight line at (2744, 42))
    (2744, 42, 2597, 643, 2),
    # Short jog from top neatline corner (2717, 0) to (2744, 42)
    (2717, 0, 2744, 42, 2),
    # Ensure 45-1 SW line to 40-14.3 NW corner is closed (matches faint line)
    (2597, 643, 2385, 629, 2),
    (2385, 629, 2350, 793, 2),
]

# Seed points (x, y) -> (owner_sheet, lot_canon, lot_raw, is_partial, note).
LABELED_SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Own sheet 45 lots
    (2300, 450,  "45", "1",      "1",      True,  "45-1 (continues onto sheet 40; 55.0 ac roll)"),
    (1389, 608,  "45", "2-1",    "2.1",    False, "45-2-1 (7.2 ac vs 8.0 ac roll)"),
    (1620, 620,  "45", "2-1-2",  "2.1.2",  False, "45-2-1-2 (recovered MultiPolygon)"),
    (1494, 243,  "45", "2-2",    "2.2",    False, "45-2-2 (13.9 ac vs 14.0 ac roll)"),
    (1176, 89,   "45", "3",      "3",      False, "45-3 (tiny box 0.18 ac; roll lists 1.87 ac)"),
    (1081, 169,  "45", "4",      "4",      False, "45-4 (5.6 ac vs 8.19 ac roll)"),
    (614,  491,  "45", "5",      "5",      False, "45-5 (64.6 ac vs 72.0 ac roll)"),
    (654,  1071, "45", "6",      "6",      False, "45-6 (5.6 ac vs 6.0 ac roll)"),
    (848,  1013, "45", "6-100",  "6.1",    False, "Printed 6.1 (0.9 ac vs 1.12 ac roll for 45-6-100)"),
    (1028, 1119, "45", "7-1",    "7.1",    False, "45-7-1 (4.9 ac vs 4.7 ac roll; absorbs V.F.D. box)"),
    (1180, 1048, "45", "29",     "29",     False, "45-29 (Town of Montville; 3.1 ac vs 3.8 ac roll)"),
    (1871, 1010, "45", "8",      "8",      False, "45-8 (6.6 ac vs 4.49 ac roll)"),
    (1818, 918,  "45", "8-1",    "8.1",    False, "45-8-1 (2.5 ac vs 2.51 ac roll)"),
    (2224, 997,  "45", "9",      "9",      False, "45-9 (2.0 ac vs 2.0 ac roll)"),
    (3256, 951,  "45", "10",     "10",     False, "45-10 (0.9 ac vs 1.3 ac roll)"),
    (3445, 1471, "45", "11",     "11",     True,  "45-11 (10.1 ac; continues onto sheet 44; 12.0 ac roll)"),
    (2650, 1662, "45", "12",     "12",     True,  "45-12 (100.0 ac; continues onto sheet 49; 98.0 ac roll)"),
    (2164, 1150, "45", "13",     "13",     False, "45-13 (1.2 ac vs 1.5 ac roll)"),
    (1750, 1300, "45", "14-1",   "14.1",   False, "45-14-1 (recovered MultiPolygon; 23.0 ac roll)"),
    (1980, 1180, "45", "14-2",   "14.2",   False, "45-14-2 (recovered MultiPolygon; 2.0 ac roll)"),
    (1413, 1319, "45", "15-1",   "15.1",   False, "45-15-1 (1.3 ac vs 1.9 ac roll)"),
    (1345, 1325, "45", "15-1-2", "15.1.2", False, "45-15-1-2 (50-ft strip; merged across arrow/text)"),
    (1341, 1291, "45", "15-1-2", "15.1.2", False, "45-15-1-2 north tip (merged across arrow/text)"),
    (1366, 1155, "45", "16",     "16",     False, "45-16 (1.5 ac vs 1.5 ac roll)"),
    (1196, 1196, "45", "17",     "17",     False, "45-17 (0.9 ac vs 0.67 ac roll)"),
    (1079, 1217, "45", "18",     "18",     False, "45-18 (1.0 ac vs 0.69 ac roll)"),
    (1051, 1410, "45", "19",     "19",     False, "45-19 (1.6 ac vs 2.5 ac roll)"),
    (1105, 1373, "45", "20",     "20",     False, "45-20 (0.6 ac vs 1.5 ac roll)"),
    (1256, 1366, "45", "21",     "21",     False, "45-21 (1.0 ac vs 1.5 ac roll)"),
    (1315, 1327, "45", "22",     "22",     False, "45-22 south part (merged across arrow/text)"),
    (1313, 1293, "45", "22",     "22",     False, "45-22 north part (merged across arrow/text)"),
    (1341, 1494, "45", "23-1",   "23.1",   False, "45-23-1 (1.4 ac vs 1.5 ac roll)"),
    (1136, 1546, "45", "23-2",   "23.2",   False, "45-23-2 (3.0 ac vs 3.5 ac roll)"),
    (1248, 1518, "45", "23-2-1", "23.2.1", False, "45-23-2-1 (0.9 ac vs 1.0 ac roll)"),
    (1550, 1750, "45", "24",     "24",     False, "45-24 (separated from 14.1/26; 15.0 ac roll)"),
    (3583, 1630, "45", "25-1",   "25.1",   True,  "45-25-1 (0.08 ac; continues onto sheet 44; 2.03 ac roll)"),
    (3389, 1771, "45", "25-1-1", "25.1.1", True,  "45-25-1-1 (5.4 ac; continues onto sheet 44; 6.0 ac roll)"),
    (3100, 1900, "45", "25-1-2", "25.1.2", True,  "45-25-1-2 (recovered MultiPolygon; continues onto 44)"),
    (3365, 2195, "45", "25-1-3", "25.1.3", True,  "45-25-1-3 (9.2 ac; continues onto 44, 49; 16.4 ac roll)"),
    (1950, 2000, "45", "26",     "26",     True,  "45-26 (separated from 14.1/24; continues onto 49)"),
    (1494, 1083, "45", "27",     "27",     False, "45-27 (1.8 ac vs 1.5 ac roll)"),
    (1239, 1025, "45", "7-2",    "7.2",    False, "45-7-2 (0.4 ac vs 0.5 ac roll)"),
    (1342, 1030, "45", "30",     "30",     False, "45-30 (4.7 ac vs 5.2 ac roll)"),

    # Cross-sheet matchline partials
    (3200, 450,  "40", "14-2",   "40-14.2", True, "Matchline partial from sheet 40 (continues onto 39, 44)"),
    (2385, 818,  "40", "14-3",   "40-14.3", True, "Matchline partial from sheet 40 (merged across text baseline)"),
    (2374, 869,  "40", "14-3",   "40-14.3", True, "Matchline partial from sheet 40 (merged across text baseline)"),
    (2051, 84,   "40", "16",     "40-16",   True, "Matchline partial from sheet 40"),
    (1603, 102,  "40", "17-1",   "40-17.1", True, "Matchline partial from sheet 40"),
    (1774, 163,  "40", "17-2",   "40-17.2", True, "Matchline partial from sheet 40"),
    (3526, 1048, "44", "2-3",    "44-2.3",  True, "Matchline partial from sheet 44"),
    (3486, 2292, "44", "14",     "44-14",   True, "Matchline partial from sheet 44"),
    (3579, 1320, "44", "9",      "44-9",    True, "Printed 44-9 -> on east border (historic numbering)"),
    (3583, 1372, "44", "9",      "44-9",    True, "Printed 44-9 -> outer arc on east border"),
    (2500, 2348, "49", "2",      "49-2",    True, "Matchline partial from sheet 49"),
]

DROP_SEEDS: list[tuple[float, float, str]] = [
    (190,  218,  "Mud Pond"),
    (482,  1449, "Outside town (Liberty)"),
    (1172, 915,  "V.F.D. building footprint inside 45-7-1 (absorbed or non-parcel)"),
    (11,   418,  "Tiny edge sliver below Mud Pond along Liberty line"),
    (1500, 810,  "Foy Rd ribbon"),
    (1500, 1210, "Acadia Way ribbon"),
    (1220, 400,  "S Mtn Valley Hwy ribbon"),
    (1239, 182,  "Text loop inside 'Highway' road label"),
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
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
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

    for fi, entries in face_to_seeds.items():
        if len(entries) > 1:
            print(f"  CONFLICT face {fi}: {[(e[2], e[3]) for e in entries]}")
        if fi in dropped_idx:
            print(f"  WARNING face {fi} matched BOTH labeled and dropped!")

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

    # Group faces sharing (owner_sheet, lot_canon) when split only by text baseline/arrow
    merge_keys = {("40", "14-3"), ("45", "15-1-2"), ("45", "22")}
    grouped_polys: dict[tuple[str, str], list] = {}
    selected: list[tuple[Polygon, tuple]] = []
    for fi, entries in sorted(face_to_seeds.items()):
        e = entries[0]
        key = (e[2], e[3])
        if key in merge_keys:
            grouped_polys.setdefault(key, []).append((faces[fi], e))
        else:
            selected.append((faces[fi], e))
    for key, items in grouped_polys.items():
        u = _best_poly(unary_union([p.buffer(3.0) for p, _ in items]).buffer(-3.0))
        selected.append((u, items[0][1]))

    selected.sort(key=lambda x: x[0].area)
    accepted: list[Polygon] = []
    parcels = []
    for poly, entry in selected:
        _, _, osh, lc, lraw, is_p, note = entry
        p = poly
        for prev in accepted:
            if p.intersects(prev):
                if p.intersection(prev).area > 0:
                    p = _best_poly(p.difference(prev))
                    if p is None:
                        break
        if p is None or p.area < MIN_FACE_PX:
            continue
        rings = _poly_to_rings(p)
        rp = _best_poly(Polygon(rings[0], rings[1:]))
        assert rp is not None and rp.is_valid, f"Invalid rounded geom for {osh}-{lc}"
        accepted.append(p)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(_poly_utm_acres(rp, SHEET, tf), 3),
            "is_partial": bool(is_p),
            "note": note,
            "rings": _poly_to_rings(rp),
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
