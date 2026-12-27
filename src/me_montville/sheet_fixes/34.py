"""Reproducible verification and fix script for Montville, ME Tax Map 34.

Fixes applied on top of rectified/34.png:
  1. Re-vectorize with dil=1 on the ink mask to close 1-px breaks that merged
     6-1 / 6-2-1 / 6-2-2 and pinched 8-2 and 15-2 into invalid MultiPolygons.
     Extract all valid Polygon parts from buffer(0).
  2. Digitize tiny corner lot 34-12-3 (bottom edge near x=488..532, y=2372..2384;
     too small after dil=1 for contour extraction).
  3. Label cross-sheet matchline partials verified against neighbor scans & 2026 roll
     (including #40 -> 34-1.2, confirmed on Map 28; #45 -> 35-3-1, printed '35-3';
     #46 -> 40-2; #21 -> 40-28).
  4. Drop road ribbons (South Mountain Valley Hwy, Twitchell Hill Rd, Peavey Town Rd),
     sheet-label loop under '28', and road-edge slivers.
  5. Note roll lots not drawn on Map 34: 34-6-1-1 (27.8 ac, Dec 2020 split not drawn),
     and 34-11-2, 34-11-3, 34-11-4 (all cleanly on Map 40).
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

SHEET = "34"
MAP_NUM = "34"
MAP_CODE = "034"

INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (sample_x, sample_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Map-34-owned lots
    (3067, 40, "34", "1-1-1", "1.1.1", True, "Continues north onto Map 28 as 34-1.1.1 (26.9 ac roll)"),
    (2818, 156, "34", "1-1-2", "1.1.2", True, "Continues north onto Map 28 as 34-1.1.2 (15.2 ac roll)"),
    (2236, 539, "34", "1-2", "1.2", True, "Continues north onto Map 28 as 34-1.2; combined on Map 34 = 74.39 vs 74.5 ac roll"),
    (2237, 54, "34", "1-2", "34-1.2", True, "Northern tip across matchline; confirmed labeled '34-1.2' on Map 28"),
    (402, 640, "34", "2", "2", True, "Continues west onto Map 35 as 34-2 (69.0 ac roll)"),
    (1141, 648, "34", "3", "3", False, ""),
    (1153, 728, "34", "4", "4", False, ""),
    (1741, 803, "34", "5", "5", False, ""),
    (3257, 301, "34", "6-1", "6.1", True, "Continues onto Map 28/33; 34-6-1-1 (27.8 ac, Dec 2020) not drawn separately on 2021 map"),
    (2996, 990, "34", "6-2-1", "6.2.1", False, "Includes faint erased former lot 19 line; 28.57 vs 29.9 ac roll"),
    (2976, 581, "34", "6-2-2", "6.2.2", False, ""),
    (2711, 1398, "34", "8-1", "8.1", False, ""),
    (2562, 1270, "34", "8-2", "8.2", False, "Recovered from buffer(0)/dil=1 split"),
    (2273, 1479, "34", "9-1-1", "9.1.1", False, ""),
    (1736, 1241, "34", "9-1-2", "9.1.2", False, ""),
    (2319, 1727, "34", "9-2", "9.2", False, ""),
    (694, 1145, "34", "10", "10", False, "Printed '10' on map (faint erased label); not in 2026 roll (roll lists 10-1, 10-2-1, 10-2-2, 10-2-3)"),
    (566, 1830, "34", "10-1", "10.1", False, ""),
    (464, 1416, "34", "10-2-1", "10.2.1", False, ""),
    (569, 1603, "34", "10-2-2", "10.2.2", False, ""),
    (666, 1704, "34", "10-2-3", "10.2.3", False, ""),
    (234, 1826, "34", "11-1-0-1-1", "11.1.0.1.1", True, "Continues west onto Map 35 as 34-11.0.1.1 (28.0 ac roll)"),
    (301, 2272, "34", "11-1-0-2", "11.1.0.2", True, "Continues south onto Map 40 as 34-1.0.2 (4.0 ac roll)"),
    (131, 2145, "34", "11-1-1", "11.1.1", True, "Continues onto Maps 35 & 40 (12.34 ac roll)"),
    (960, 1972, "34", "12", "12", True, "Continues south onto Map 40 as 34-12 (25.06 ac roll)"),
    (876, 1565, "34", "12-1", "12.1", False, ""),
    (689, 2134, "34", "12-1-1", "12.1.1", False, ""),
    (1232, 1873, "34", "12-2", "12.2", False, ""),
    (909, 2292, "34", "12-4-1", "12.4.1", True, "Continues south onto Map 40 as 34-12.4.1 (9.4 ac roll)"),
    (783, 2272, "34", "12-4-2", "12.4.2", True, "Continues south onto Map 40 as 34-12.4.2 (5.0 ac roll)"),
    (1508, 1617, "34", "13", "13", True, "Tiny south tip on Map 40 as 34-13 (77.0 ac roll)"),
    (2288, 1802, "34", "14", "14", False, ""),
    (2643, 1679, "34", "15-1", "15.1", False, ""),
    (2610, 1943, "34", "15-2", "15.2", False, "Recovered from buffer(0)/dil=1 split"),
    (3131, 1780, "34", "16", "16", False, ""),
    (2498, 2141, "34", "17", "17", True, "Continues south onto Map 40 as 34-17 (17.0 ac roll)"),
    (878, 403, "34", "18", "18", False, ""),
    (2349, 2190, "34", "20", "20", False, ""),
    # Cross-sheet partials
    (1314, 137, "28", "7", "28-7", True, ""),
    (3507, 574, "33", "2", "33-2", True, ""),
    (112, 1350, "35", "3-1", "35-3.1", True, ""),
    (12, 2329, "35", "3-1", "35-3", True, "Map prints '35-3' with arrow; 2026 roll lot is 35-3-1 (no 35-3)"),
    (53, 1188, "35", "7", "35-7", True, ""),
    (3477, 1745, "39", "4", "39-4", True, ""),
    (2913, 2063, "40", "1", "40-1", True, ""),
    (2022, 2367, "40", "2", "40-2", True, "Tiny corner triangle labeled '40-2' at south edge"),
    (1523, 2176, "40", "3", "40-3", True, ""),
    (2251, 2297, "40", "28", "40-28", True, ""),
]

# Explicit tiny corner polygon digitized from rectified/34.png pixel grid (34_12_3_grid.png)
MANUAL_PARCELS: list[tuple[list[list[float]], str, str, str, bool, str]] = [
    (
        [[491.0, 2372.0], [532.0, 2384.0], [488.0, 2384.0], [491.0, 2372.0]],
        "34", "12-3", "12.3", True,
        "Tiny north tip digitized directly from scan; main 215'x215' lot on Map 40 as 34-12.3 (1.1 ac roll)",
    ),
]


def _extract_faces(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=2)
    ink_c = cv2.dilate(ink_c, k, iterations=1)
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
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        txt_col = (120, 0, 120) if p["owner_sheet"] != SHEET else (140, 0, 0)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, txt_col, 1, cv2.LINE_AA)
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
    for ring, osh, lc, lraw, is_part, note in MANUAL_PARCELS:
        rings = [ring]
        ac_utm = round(_utm_acres(rings, tf), 3)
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
        print(f"  {p['owner_sheet']}-{p['lot_canon']:12s} part={str(p['is_partial']):5s} utm={p['calc_acres_utm']:6.2f} tax={str(tac):>6s} ratio={r_str}")


if __name__ == "__main__":
    main()
