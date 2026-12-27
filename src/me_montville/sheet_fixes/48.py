"""Reproducible verification and labeling script for Montville, ME Tax Map 48.

Fixes applied on top of rectified/48.png:
1. Use INK_THRESH = 248 (same 3x3 ellipse close, iter=2) instead of 222:
   - Recovers lot 30-2 (12.23 ac vs 12.5 ac taxacres, -2.1%) cleanly from Liberty sky.
   - Recovers lot 41-1 (2.50 ac vs 5.7 ac taxacres) cleanly as a valid polygon.
   - Recovers lot 46 (2.74 ac vs 2.68 ac taxacres, +2.3%) cleanly from lot 45-1.
   - Recovers lot 33 (1.96 ac vs 2.13 ac taxacres, -8.2%) cleanly from Trues Pond.
   - Keeps lot 45-1 valid (25.7 ac on 48 + 5.0 ac on 47 = 30.7 ac vs 41.02 ac).
   - Recovers Cem. / Town lot 40 (2.41 ac), lot 22 (16.2 ac), lot 48 (0.26 ac),
     and cross-sheet partials 47-7.2.1, 47-7.2.2, 47-7.3, and 47-5.1.1.
2. Draw one dashed-line bridge splitting lot 3 from lot 2 along the dashed boundary
   between Acadia Hwy and New Ireland Rd: (1840, 285) -> (1972, 22) (width 3), verified
   against grid_48_3_2.png.
3. Draw one thin bridge across the '45.3' text break? No — both halves of 45-3 (NE and
   SW of the bold '45.3' digits) are emitted as owner_sheet='48', lot_canon='45-3',
   is_partial=True so clip_merge.py dissolves them with Sheet 47's 48-45.3 piece.
   (Same for 48-2 split by the hand-drawn arrow mark.)
4. Keep largest valid polygon component when make_valid produces a MultiPolygon or
   GeometryCollection from tiny 1-px pinches.

Note on Trues Pond:
  - Main Trues Pond basin (28.7 ac) and south bay near 52-21 (16.9 ac) are DROPPED.

Unmapped 2026 roll accounts on Sheet 48 (with reasons):
  - 48-24-ON (secondary acct / building on lot 48-24, 21 Bog Rd)
  - 48-28-2 (1.3 ac, 28 Bog Rd): not drawn separately on 2021 scan (only 28 and 28.1)

Printed map labels absent from 2026 roll (kept verbatim with audit notes):
  - 48-47 (0.79 ac; north matchline with sheet 44)
  - 47-7.2.2 (2.59 ac; east matchline with sheet 47)
  - Duplicate printed '49' NW on Haystack Mtn Rd (2.20 ac; roll 48-49 is 210A Trues Pond Rd)

Intentionally dropped non-parcel faces:
  - Outside-town sky (Liberty, SW)
  - Trues Pond water (main basin + south bay)
  - Acadia Hwy, Haystack Mtn Rd, New Ireland Rd, Kingdom Rd, Bog Rd, Trues Pond Rd,
    North Trotting Park Rd ROW ribbons and text specks
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "48"
INK_THRESH = 248
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Seal dashed dividing line between lots 3 and 2 (grid_48_3_2.png)
BRIDGES = [
    ((1840, 285), (1972, 22), 3),
]

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS = [
    # --- West / North edge matchline (Sheets 44, 43, 49) ---
    (42,   44,   "44", "14",     "44-14",     True,  "Cross-sheet partial; continues north onto sheet 44"),
    (155,  330,  "49", "3",      "49-3",      True,  "Cross-sheet partial; continues west onto sheet 49"),
    (92,   677,  "49", "1",      "49-1",      True,  "Cross-sheet partial; continues west onto sheet 49"),
    (1132, 24,   "44", "26",     "44-26",     True,  "Cross-sheet sliver with '44-26' arrow"),
    (1220, 54,   "44", "18",     "44-18",     True,  "Cross-sheet partial W of New Ireland Rd"),
    (1425, 40,   "44", "18",     "44-18",     True,  "Cross-sheet partial between New Ireland Rd and 44-19"),
    (1568, 23,   "44", "19",     "44-19",     True,  "Cross-sheet partial"),
    (2050, 40,   "44", "9",      "44-9",      True,  "Cross-sheet sliver N of New Ireland Rd"),
    (2260, 81,   "44", "22-1",   "44-22.1",   True,  "Cross-sheet partial"),
    (2422, 137,  "44", "1",      "44-1",      True,  "Cross-sheet partial"),
    (2804, 124,  "44", "23",     "44-23",     True,  "Cross-sheet partial"),
    (3324, 42,   "44", "1",      "44-1",      True,  "Cross-sheet partial E of 44-23"),
    (3549, 39,   "43", "11-2",   "43-11.2",   True,  "Cross-sheet corner sliver"),

    # --- Own Sheet 48 lots ---
    (390,  211,  "48", "12",     "12",        True,  "7.08 ac on 48; continues north onto sheet 44 (5.0 ac taxacres)"),
    (403,  366,  "48", "12-1",   "12.1",      False, ""),
    (537,  118,  "48", "10",     "10",        True,  "1.91 ac on 48; continues north onto sheet 44 (5.8 ac taxacres)"),
    (661,  80,   "48", "10-1",   "10.1",      True,  "2.42 ac on 48 + piece on sheet 44 (4.2 ac taxacres)"),
    (677,  242,  "48", "49",     "49",        False, "Duplicate printed '49' NW on Haystack Mtn Rd (roll 48-49 is 210A Trues Pond Rd)"),
    (849,  153,  "48", "11",     "11",        False, "0.55 ac vs 0.76 ac taxacres"),
    (880,  65,   "48", "9",      "9",         False, "0.58 ac vs 1.0 ac taxacres (-42%)"),
    (930,  30,   "48", "48",     "48",        True,  "0.26 ac on 48; continues north onto sheet 44 (1.0 ac taxacres)"),
    (891,  279,  "48", "8-4",    "8.4",       False, ""),
    (760,  511,  "48", "8-3",    "8.3",       False, ""),
    (1043, 584,  "48", "8",      "8",         False, "24.7 ac vs 33.0 ac taxacres (-25.2%)"),
    (1225, 454,  "48", "8-2",    "8.2",       False, ""),
    (1229, 306,  "48", "8-1",    "8.1",       True,  "NW half of 25'x200' strip (split by dimensions/arrow)"),
    (1272, 334,  "48", "8-1",    "8.1",       True,  "SE half of 25'x200' strip (split by dimensions/arrow)"),
    (1288, 266,  "48", "7",      "7",         False, "0.83 ac vs 0.50 ac taxacres (+66%)"),
    (1334, 102,  "48", "47",     "47",        True,  "Printed '47'; absent from 2026 roll (continues onto sheet 44)"),
    (1523, 165,  "48", "5",      "5",         False, ""),
    (1709, 177,  "48", "4",      "4",         False, "2.2 ac vs 3.5 ac taxacres (-38%)"),
    (1800, 140,  "48", "3",      "3",         False, "Separated from lot 2 along dashed line (1840,285)-(1972,22)"),
    (2000, 160,  "48", "2",      "2",         True,  "W portion of lot 2 (west of hand-drawn arrow mark)"),
    (2135, 190,  "48", "2",      "2",         True,  "E portion of lot 2 (east of hand-drawn arrow mark)"),
    (2201, 254,  "48", "16",     "16",        False, "Tiny corner triangle with '16' arrow (0.02 ac vs 0.20 ac taxacres)"),
    (2235, 224,  "48", "17",     "17",        False, ""),
    (2320, 255,  "48", "18",     "18",        False, "0.53 ac vs 1.01 ac taxacres (-47%)"),
    (2374, 439,  "48", "19",     "19",        False, ""),
    (2761, 334,  "48", "20-1",   "20.1",      False, ""),
    (2647, 491,  "48", "20-2",   "20.2",      False, ""),
    (2920, 316,  "48", "40",     "Cem.",      False, "Cemetery on Acadia Hwy (Town of Montville, exempt; 2.41 ac vs 0.5 ac taxacres)"),
    (3474, 172,  "48", "21",     "21",        False, "0.44 ac vs 2.0 ac taxacres (-78%); clean 150' box on scan"),
    (3069, 229,  "48", "52-2",   "52.2",      False, "1.05 ac vs 1.5 ac taxacres (-30%)"),
    (3039, 586,  "48", "52-1",   "52.1",      False, ""),
    (3368, 513,  "48", "22",     "22",        True,  "16.2 ac on 48 + 13.1 ac on 47 = 29.3 ac vs 29.0 ac taxacres"),
    (318,  1041, "48", "32",     "32",        False, ""),
    (613,  822,  "48", "31",     "31",        False, ""),
    (829,  1352, "48", "30-1",   "30.1",      False, ""),
    (1109, 1502, "48", "30-2",   "30.2",      False, "Recovered at t=248 (12.23 ac vs 12.5 ac taxacres, -2.1%)"),
    (1428, 737,  "48", "14",     "14",        False, ""),
    (1590, 979,  "48", "29",     "29",        False, ""),
    (1832, 693,  "48", "15",     "15",        False, ""),
    (2250, 578,  "48", "51-2",   "51.2",      False, ""),
    (2398, 905,  "48", "51-2-1", "51.2.1",    False, ""),
    (2319, 1142, "48", "26",     "26",        False, ""),
    (2195, 1241, "48", "28-1",   "28.1",      False, "0.49 ac vs 1.0 ac taxacres (-51%); 208'x208' square on scan"),
    (1921, 1440, "48", "28",     "28",        False, ""),
    (2259, 1451, "48", "27",     "27",        False, "3.25 ac vs 2.1 ac taxacres (+55%)"),
    (2446, 1243, "48", "24",     "24",        False, "Secondary acct 48-24-ON sits on this lot"),
    (2468, 1501, "48", "25",     "25",        False, "0.48 ac vs 1.5 ac taxacres (-68%)"),
    (2594, 1438, "48", "23",     "23",        False, ""),
    (2738, 1303, "48", "49",     "49",        False, "3.32 ac vs 3.9 ac taxacres (210A Trues Pond Rd)"),
    (2947, 1263, "48", "60-1",   "60.1",      False, "1.47 ac vs 2.0 ac taxacres (-27%)"),
    (2712, 937,  "48", "60-2",   "60.2",      False, ""),
    (3089, 1204, "48", "1",      "1",         False, ""),
    (3175, 1131, "48", "50",     "50",        False, "1.10 ac vs 1.5 ac taxacres (-27%)"),
    (3097, 1447, "48", "43",     "43",        False, "11.48 ac vs 5.21 ac taxacres (+120%); clean closed parcel on scan"),
    (3383, 1324, "48", "45-2",   "45.2",      False, ""),
    (3330, 1750, "48", "45-1",   "45.1",      True,  "25.7 ac on 48 + 5.0 ac on 47 = 30.7 ac vs 41.02 ac taxacres"),
    (3560, 2220, "48", "45-3",   "45.3",      True,  "NE half of 45-3 (split by bold '45.3' digits); continues onto sheet 47"),
    (3490, 2269, "48", "45-3",   "45.3",      True,  "SW half of 45-3 (split by bold '45.3' digits); continues onto sheet 47"),
    (2861, 1692, "48", "42",     "42",        False, "10.39 ac vs 7.19 ac taxacres (+45%)"),
    (3063, 1875, "48", "46",     "46",        False, "Recovered at t=248 (2.74 ac vs 2.68 ac taxacres, +2.3%)"),
    (2609, 1984, "48", "41",     "41",        False, ""),
    (2219, 1931, "48", "41-1",   "41.1",      False, "Recovered at t=248 (2.50 ac vs 5.7 ac taxacres, -56%)"),
    (1668, 1945, "48", "33",     "33",        False, "Recovered at t=248 (1.96 ac vs 2.13 ac taxacres, -8.2%)"),
    (1694, 1837, "48", "34",     "34",        False, ""),
    (1706, 1979, "48", "35",     "35",        False, ""),
    (1687, 2136, "48", "36",     "36",        False, "0.11 ac vs 0.18 ac taxacres (-38%)"),
    (1734, 2090, "48", "37",     "37",        False, ""),
    (1772, 2039, "48", "38",     "38",        True,  "NW half of lot 38 (split by bold '38' digits)"),
    (1805, 2078, "48", "38",     "38",        True,  "SE half of lot 38 (split by bold '38' digits); combined ~0.16 ac vs 1.0 ac taxacres"),
    (1829, 2026, "48", "39",     "39",        False, "0.57 ac vs 1.1 ac taxacres (-48%)"),
    (1902, 2005, "48", "55",     "55",        False, "Faint printed '55' (0.36 ac vs 0.42 ac taxacres, -13%)"),
    (1979, 1919, "48", "57",     "57",        False, "1.52 ac vs 2.17 ac taxacres (-30%)"),
    (2086, 1788, "48", "56",     "56",        False, "Faint printed '56' (0.63 ac vs 1.0 ac taxacres, -37%)"),
    (3503, 1239, "48", "44",     "44",        False, ""),

    # --- East / South cross-sheet matchline partials (Sheets 47 & 52) ---
    (3253, 1133, "47", "7-3",    "47-7.3",    True,  "Cross-sheet partial (1.23 ac vs 0.5 ac taxacres; Light)"),
    (3362, 1029, "47", "7-2-1",  "47-7.2.1",  True,  "Cross-sheet partial (2.61 ac vs 4.8 ac taxacres)"),
    (3484, 913,  "47", "7",      "47-7 (unlab)", True, "Unlabeled wedge under '47' header; continues east onto sheet 47 lot 7 (34.8 ac total vs 37.0 ac)"),
    (3512, 1052, "47", "7-2-2",  "47-7.2.2",  True,  "Printed '47-7.2.2'; absent from 2026 roll (likely combined with 47-7-2-1 or 47-7)"),
    (3539, 1353, "47", "5-1-1",  "47-5.1.1",  True,  "Cross-sheet partial; continues east onto sheet 47"),
    (3550, 2360, "47", "17-1-1", "47-17",     True,  "Printed '47-17'; SE corner sliver"),
    (3073, 2209, "52", "19",     "52-19",     True,  "Cross-sheet partial; continues south onto sheets 51/52"),
    (1902, 2266, "52", "21",     "52-21",     True,  "Cross-sheet partial; continues south onto sheet 52"),
]


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + hs


def _extract_faces(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    for p1, p2, th in BRIDGES:
        cv2.line(ink, p1, p2, 1, th)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = (1 - ink_closed).astype(np.uint8) * 255
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean[cc == i] = 255
    contours, hier = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces = []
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
            ring = [[float(p[0][0]), float(p[0][1])] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                    ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                    if len(ha) >= 3:
                        hr = [[float(p[0][0]), float(p[0][1])] for p in ha]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            p = Polygon(ring, holes)
            if not p.is_valid:
                p = make_valid(p)
            flat = []
            if p.geom_type == "Polygon":
                flat = [p]
            elif p.geom_type == "MultiPolygon":
                flat = list(p.geoms)
            elif p.geom_type == "GeometryCollection":
                for g in p.geoms:
                    if g.geom_type == "Polygon":
                        flat.append(g)
                    elif g.geom_type == "MultiPolygon":
                        flat.extend(g.geoms)
            if flat:
                p = max(flat, key=lambda g: g.area)
                if p.area >= MIN_FACE_PX:
                    faces.append(p)
    return faces


def _find_face(faces: list[Polygon], x: float, y: float) -> tuple[int, Polygon]:
    pt = Point(x, y)
    hits = [(i, f) for i, f in enumerate(faces) if f.contains(pt)]
    if not hits:
        raise RuntimeError(f"Sheet {SHEET}: no extracted face contains seed ({x}, {y})")
    return min(hits, key=lambda t: t[1].area)


def _load_roll_acres() -> dict[str, float | None]:
    roll = json.load(open(C.TAX_ROLL_JSON))
    out: dict[str, float | None] = {}
    for r in roll["records"]:
        pid = (r.get("parcelid") or "").upper()
        if pid and pid not in out:
            out[pid] = r.get("taxacres")
    return out


def _render_qa(im: np.ndarray, parcels: list[dict], out_path: str) -> None:
    sc = 0.5
    H, W = im.shape
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for i, pr in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in pr["rings"][0]], dtype=np.int32)
        col = (195, 215, 250) if pr["owner_sheet"] != SHEET else palette[i % len(palette)]
        cv2.fillPoly(overlay, [pts], col)
        border = (0, 120, 200) if pr["owner_sheet"] != SHEET else (140, 40, 0)
        cv2.polylines(vis, [pts], True, border, 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for pr in parcels:
        poly = Polygon(pr["rings"][0], pr["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{pr['owner_sheet']}-{pr['lot_canon']}" if pr["owner_sheet"] != SHEET else pr["lot_canon"]
        tag = f"{lbl} ({pr['calc_acres_utm']:.2f})" if pr["calc_acres_utm"] < 1.5 else (
            f"{lbl} ({pr['calc_acres_utm']:.1f}/{pr['map_acres']:.1f})" if pr["map_acres"] else f"{lbl} ({pr['calc_acres_utm']:.1f})"
        )
        txt_col = (120, 40, 0)
        if pr["map_acres"] and not pr["is_partial"]:
            ratio = pr["calc_acres_utm"] / pr["map_acres"]
            if ratio < 0.75 or ratio > 1.33:
                txt_col = (0, 0, 200)
        cv2.putText(blended, tag, (max(2, cx - 22), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 22), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, txt_col, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    roll_ac = _load_roll_acres()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))

    faces = _extract_faces(im)
    used_idx: dict[int, str] = {}
    parcels: list[dict] = []

    for sx, sy, osh, lc, lraw, is_part, note in SEEDS:
        idx, poly = _find_face(faces, sx, sy)
        if idx in used_idx:
            raise RuntimeError(f"Sheet {SHEET}: duplicate hit on face {idx} for {osh}-{lc} and {used_idx[idx]}")
        used_idx[idx] = f"{osh}-{lc}"
        pid = f"{int(osh)}-{lc}".upper()
        ac = round(_poly_utm_acres(poly, tf), 3)
        tac = roll_ac.get(pid)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": tac,
            "calc_acres_utm": ac,
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings(poly),
        })

    dropped = []
    for i, f in enumerate(faces):
        if i not in used_idx:
            rp = f.representative_point()
            dropped.append((round(_poly_utm_acres(f, tf), 3), round(rp.x, 1), round(rp.y, 1), [int(v) for v in f.bounds]))
    dropped.sort(reverse=True)

    utm_geoms = []
    invalid = 0
    for pr in parcels:
        ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in pr["rings"][0]]
        hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in pr["rings"][1:]]
        g = Polygon(ext, hs)
        if not g.is_valid or g.is_empty:
            invalid += 1
        utm_geoms.append(g)

    overlaps = 0
    for i in range(len(utm_geoms)):
        for j in range(i + 1, len(utm_geoms)):
            inter = utm_geoms[i].intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 0.01:
                overlaps += 1

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    _render_qa(im, parcels, qa_path)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    mapped_own = {pr["lot_canon"] for pr in parcels if pr["owner_sheet"] == SHEET}
    missing = sorted(exp_lots - mapped_own)
    extra = sorted(mapped_own - exp_lots)
    partials = sum(1 for pr in parcels if pr["is_partial"])
    print(f"Sheet {SHEET}: {len(parcels)} parcels ({len(mapped_own)} own, {len(parcels)-len(mapped_own)} cross-sheet, {partials} partial)")
    print(f"  expected roll lots: {len(exp_lots)} | matched: {len(exp_lots & mapped_own)} | missing: {missing} | extra_on_map: {extra}")
    print(f"  invalid: {invalid} | internal overlaps (>0.01 m2): {overlaps}")
    print(f"  dropped >= 0.3 ac: {[d for d in dropped if d[0] >= 0.3]}")
    for pr in parcels:
        r_str = f"{pr['calc_acres_utm']/pr['map_acres']:.2f}x" if pr["map_acres"] else "-"
        print(f"    {pr['owner_sheet']}-{pr['lot_canon']:8s} partial={int(pr['is_partial'])} calc={pr['calc_acres_utm']:6.2f} tax={str(pr['map_acres']):6s} ratio={r_str:5s} {pr['note']}")


if __name__ == "__main__":
    main()
