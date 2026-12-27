"""Reproducible verification and fix script for Montville, ME Tax Map 37.

Fixes applied on top of rectified/37.png:
  1. Re-vectorize with dil=1 on the ink mask to close 1-px breaks that merged
     3 + 5-1-1, 10 + 10-1, 2 + Cem., and pinched 12-1-1 / 12-2 / 19 into invalid
     MultiPolygons. Extract all valid Polygon parts from buffer(0).
  2. Verify Whispering Pines MHP parent lot 37-12-2 (main Lucas Drive body = 8.14 ac
     + Z-hooked east strip = 0.70 ac; paired with Map 36 11.71 ac = 20.55 vs 22.0 ac roll).
     All 20 sub-accounts 037-012-2(LOT 1..20) auto-link to 37-12-2 in clip_merge.py.
     Sub-account 037-013-ON auto-links to 37-13.
  3. Capture Z-hooked parcels across Bartlett Stream:
       - east-bank strip -> p/o 37-2 (hooked)
       - west-bank parcel (7.64 ac) -> p/o 37-10 (hooked)
       - west-bank parcel -> p/o 37-10-1 (hooked)
       - east-bank parcel -> p/o 37-17 (hooked)
       - south-east corner east of stream -> p/o 42-2-1 (hooked)
  4. Drop cemetery ('Cem.' west of Howes Rd), Center/Mehuren/Hannon road ribbons,
     and tiny specks. All 37 regular lots (58/58 roll accounts!) are mapped.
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

SHEET = "37"
MAP_NUM = "37"
MAP_CODE = "037"

INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (sample_x, sample_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS: list[tuple[float, float, str, str, str, bool, str]] = [
    # Map-37-owned regular lots (37/37 -> covers 58/58 roll accounts incl. 20 MHP + 13-ON)
    (3090, 382, "37", "1", "1", False, "Roll 21.0 ac vs 10.7 ac on Map 37 (verify deed/boundary)"),
    (2320, 752, "37", "2", "2", False, "Main body between Bartlett Stream & Center Rd; combines w/ west & hooked pieces"),
    (2037, 303, "37", "2", "p/o 2", True, "Part of lot 2 north-west of Bartlett Stream (Z-hook across stream)"),
    (1938, 879, "37", "2", "p/o 2 (hooked)", True, "Z-hook across Bartlett Stream links west-bank strip to lot 2"),
    (1548, 558, "37", "3", "3", False, "Recovered from dil=1 split from 5-1-1"),
    (760, 585, "37", "4", "4", False, ""),
    (485, 802, "37", "5-1", "5.1", False, ""),
    (1340, 1069, "37", "5-1-1", "5.1.1", False, "Recovered from dil=1 split from 3"),
    (230, 1353, "37", "7", "7", False, ""),
    (344, 2132, "37", "8-1", "8.1", False, ""),
    (706, 2054, "37", "8-2", "8.2", False, ""),
    (1576, 1775, "37", "9", "9", False, "Continues south onto Map 42 (31.7 ac roll)? Check ratio"),
    (1173, 1448, "37", "9-1", "9.1", False, "Roll 13.3 ac vs 28.3 ac on map (verify against lot 9 31.7 ac)"),
    (2102, 1489, "37", "10", "10", False, "Recovered from dil=1 split; combines w/ Z-hooked west-bank piece (7.64 ac) = 19.90 vs 28.0 ac roll"),
    (1689, 1418, "37", "10", "p/o 10 (hooked)", True, "Z-hook across Bartlett Stream links west-bank parcel (7.64 ac) to lot 10"),
    (2092, 1751, "37", "10-1", "10.1", False, "Recovered from dil=1 split; combined w/ hooked piece = 11.65 vs 14.0 ac roll"),
    (1898, 1807, "37", "10-1", "p/o 10.1 (hooked)", True, "Z-hook across Bartlett Stream links west-bank parcel to 10.1"),
    (3001, 1411, "37", "11", "11", False, ""),
    (3396, 813, "37", "12-1-1", "12.1", True, "Printed '12.1'; continues onto Map 36 (0.43 ac); roll 59.4 ac vs 25.2 ac on 36+37"),
    (3182, 1302, "37", "12-1-2", "12.1.2", False, ""),
    (3481, 1175, "37", "12-2", "12.2", True, "Whispering Pines MHP parent lot (Lucas Drive private road inside); 20 LOT sub-accts auto-link"),
    (3541, 686, "37", "12-2", "p/o 12.2 (hooked)", True, "Z-hook across dashed 307.43' line (confirmed on Map 36) links to 37-12-2"),
    (3339, 1631, "37", "13", "13", False, "Sub-account 037-013-ON auto-links to 37-13"),
    (3152, 1863, "37", "14", "14", False, ""),
    (2572, 2083, "37", "15", "15", True, "Continues south onto Map 42 (54.0 ac roll)"),
    (2323, 1965, "37", "16", "16", False, "Roll 1.5 ac vs 0.56 ac on map"),
    (1670, 2166, "37", "17", "17", False, "Combined w/ hooked east-bank parcel = 5.32 vs 5.5 ac roll"),
    (1820, 2168, "37", "17", "p/o 17 (hooked)", True, "Z-hook across Bartlett Stream links east-bank parcel to 17"),
    (78, 1667, "37", "19", "19", True, "Continues west onto Map 38 as 37-19 (0.81 ac); combined 3.95 vs 4.5 ac roll"),
    (2944, 638, "37", "20", "20", False, ""),
    (1706, 210, "37", "21", "21", True, "Continues north onto Map 31 as 37-21 (20.4 ac roll)"),
    (2762, 1879, "37", "22", "22", False, ""),
    (168, 754, "37", "23", "23", False, ""),
    (2447, 1418, "37", "24", "24", False, "Faint erased '24' inside polygon"),
    (2917, 1720, "37", "25", "25", False, "Faint erased '25' inside polygon"),
    (349, 458, "37", "26", "26", False, ""),
    (3137, 1147, "37", "27", "27", False, "Faint erased '27' inside polygon"),
    (2816, 960, "37", "28", "28", False, ""),
    (2494, 1066, "37", "29-1", "29.1", False, ""),
    (2818, 1333, "37", "29-2", "29.2", False, ""),
    (2669, 1194, "37", "29-3", "29.3", False, ""),
    (306, 1258, "37", "30", "30", False, ""),
    (409, 1576, "37", "31", "31", False, "Roll 5.5 ac vs 16.43 ac on map (verify deed/subdivision)"),
    # Cross-sheet partials
    (3528, 262, "30", "4", "30-4", True, ""),
    (3299, 257, "31", "21", "31-21", True, ""),
    (1515, 82, "31", "22", "31-22", True, "Map prints '31-22'; 2026 roll splits into 31-22-1 (37.8 ac) & 31-22-2 (2.0 ac)"),
    (244, 239, "32", "94", "32-94", True, ""),
    (52, 588, "38", "1", "38-1", True, ""),
    (85, 1109, "38", "1", "38-1", True, ""),
    (42, 2209, "38", "6", "38-6", True, ""),
    (21, 1446, "38", "9", "38-9", True, "Tiny sliver on west edge labeled '38-9'"),
    (2086, 2174, "42", "2-1", "42-2.1", True, ""),
    (1812, 2354, "42", "2-1", "p/o 42-2.1 (hooked)", True, "Z-hook across Bartlett Stream at south edge links to 42-2.1"),
    (1597, 2332, "42", "3-2", "42-3.2", True, "Map prints '42-3.2'; 2026 roll has 42-3 (10 ac) & 42-3-1 (19 ac)"),
    (1191, 2107, "42", "4", "42-4", True, ""),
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
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 3, cv2.LINE_AA)
        txt_col = (120, 0, 120) if p["owner_sheet"] != SHEET else (140, 0, 0)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, txt_col, 1, cv2.LINE_AA)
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
        print(f"  {p['owner_sheet']}-{p['lot_canon']:12s} part={str(p['is_partial']):5s} utm={p['calc_acres_utm']:6.2f} tax={str(tac):>6s} ratio={r_str}")


if __name__ == "__main__":
    main()
