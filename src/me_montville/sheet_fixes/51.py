"""Reproducible verification and labeling script for Montville, ME Tax Map 51.

Fixes applied on top of rectified/51.png:
1. Raise INK_THRESH from 222 -> 248 (same 3x3 ellipse close, iter=2):
   - Seals faint shoreline and parcel-line breaks separating Trues Pond from lots
     7 (34.08 ac), 12 (28.15 ac), 14 (12.87 ac), 17 (2.13 ac), and 18 (14.71 ac),
     and separating lots 25 (25.13 ac), 21 (7.86 ac), and 8-2 (5.91 ac).
2. Draw one missing faint-pencil segment completing the SW side of lot 22 inside
   lot 23: (1796, 1356) -> (2165, 1666) (width 3), verified against 51_22_enhanced_grid.png.
   Recovers lot 22 (5.77 ac vs 7.0 ac taxacres) and clean lot 23 (50.28 ac vs 48.0 ac).
3. Keep largest valid polygon component when make_valid produces a MultiPolygon
   from tiny 1-px pinches (recovers 2-4, 3-3, 19-2, etc.).
4. Cross-sheet matchline reconciliation verified against Sheet 47 and stitched 51-53:
   - 47-10 -> owner_sheet='47', lot_canon='10-1-1' (printed '47-10'; matches 47-10.1.1)
   - 47-15 -> owner_sheet='47', lot_canon='15-1-1' (printed '47-15'; matches 47-15.1)
   - 47-14.1 -> owner_sheet='47', lot_canon='14-1'
   - 47-16 -> owner_sheet='47', lot_canon='16'
   - 47-17.1 (2 arrow slivers) -> owner_sheet='47', lot_canon='17-1-1'
   - 47-17.1.1.2 -> owner_sheet='47', lot_canon='17-1-2'
   - 47-17.2 (arrow sliver) -> owner_sheet='47', lot_canon='17-2'
   - 52-19, 52-20, 53-1, 53-4, 53-6, 53-7 -> owning sheet, is_partial=True

Unmapped 2026 roll lot on Sheet 51:
  - 51-1-2 (5.0 ac, 305 Choate Rd): drawn ENTIRELY on Sheet 47 as '51-1.2' (4.1 ac).
  - 51-21-1 (1.76 ac, Choate Rd): absent from 2021 map; post-2021 split likely carved
    out of lot 51-21 (7.86 ac drawn vs 4.0 + 1.76 = 5.76 ac).

Printed map labels absent from 2026 roll (kept verbatim with audit notes):
  - 51-2-3 (0.57 ac on 51 + 1.1 ac on 47)
  - 51-17 (2.13 ac, peninsula on Trues Pond)

Intentionally dropped non-parcel faces:
  - Outside-town sky (Searsmont, E/SE)
  - Trues Pond water body (37.21 ac)
  - Top banner margin ('TOWN OF MONTVILLE' / '47')
  - Choate Rd, N. Trotting Park Rd, Jackson Rd ROW ribbons & tiny text specks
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

SHEET = "51"
INK_THRESH = 248
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Seal faint pencil SW side of lot 22 inside lot 23
BRIDGES = [
    ((1796, 1356), (2165, 1666), 3),
]

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS = [
    # Cross-sheet matchline partials along north edge (Sheet 47)
    (55,   82,   "47", "17-1-1", "47-17.1",     True, "Printed '47-17.1' arrow; NW sliver flanking 47-17.1.1.2"),
    (243,  90,   "47", "17-1-1", "47-17.1",     True, "Printed '47-17.1' arrow; NE strip flanking 47-17.1.1.2"),
    (123,  116,  "47", "17-1-2", "47-17.1.1.2", True, "Printed '47-17.1.1.2'; continues onto sheet 47 (0.90+0.70=1.60 ac vs 2.0 ac)"),
    (190,  141,  "47", "17-2",   "47-17.2",     True, "Printed '47-17.2' arrow; 60'x200' strip"),
    (387,  203,  "47", "16",     "47-16",       True, "Cross-sheet partial; continues onto sheet 47 (21.8 ac total vs 24.0 ac)"),
    (1570, 149,  "47", "10-1-1", "47-10",       True, "Printed '47-10'; continues north onto sheet 47 lot 10.1.1"),
    (2194, 266,  "47", "15-1-1", "47-15",       True, "Printed '47-15'; continues north onto sheet 47 lot 15.1"),
    (3472, 155,  "47", "14-1",   "47-14.1",     True, "Cross-sheet partial; continues onto sheet 47"),
    # Own Sheet 51 lots
    (3121, 450,  "51", "1-1",    "1.1",         False, ""),
    (1894, 375,  "51", "2-1",    "2.1",         True,  "16.38 ac on 51 + 2.5 ac on 47 = 18.88 ac vs 4.5 ac taxacres; likely swapped/merged with 2-4 (4.72 vs 13.9 ac)"),
    (2283, 480,  "51", "2-2",    "2.2",         False, ""),
    (2028, 259,  "51", "2-3",    "2.3",         True,  "Printed '2.3'; absent from 2026 roll (0.57 ac + 1.1 ac on 47)"),
    (2315, 844,  "51", "2-4",    "2.4",         False, "4.72 ac vs 13.9 ac taxacres; combined 2-1 + 2-4 = 21.1 ac (+2.5 on 47) vs 18.4 ac"),
    (1761, 590,  "51", "3-1",    "3.1",         False, ""),
    (2445, 1249, "51", "3-2",    "3.2",         False, ""),
    (2176, 968,  "51", "3-3",    "3.3",         False, ""),
    (1033, 601,  "51", "4",      "4",           True,  "37.68 ac + 0.3 ac on 47 = 37.98 ac vs 40.0 ac taxacres"),
    (714,  300,  "51", "5",      "5",           True,  "13.96 ac + 7.4 ac on 47 = 21.36 ac vs 20.0 ac taxacres"),
    (208,  359,  "51", "6",      "6",           False, ""),
    (471,  1123, "51", "7",      "7",           False, "Camp NEOFA (NEDFA Circle dashed interior ignored)"),
    (2883, 1047, "51", "8-1",    "8.1",         False, ""),
    (2666, 1053, "51", "8-2",    "8.2",         False, "5.91 ac vs 8.0 ac taxacres (-26.1%)"),
    (2337, 1759, "51", "9-1",    "9.1",         False, ""),
    (2535, 1469, "51", "9-2",    "9.2",         False, "3.45 ac vs 4.8 ac taxacres (-28.1%)"),
    (2166, 1914, "51", "10",     "10",          False, ""),
    (1027, 1848, "51", "12",     "12",          True,  "28.15 ac + 0.94 ac on 53 = 29.09 ac vs 50.0 ac taxacres"),
    (198,  1546, "51", "14",     "14",          True,  "12.87 ac + 13.33 ac on 52 = 26.20 ac vs 34.0 ac taxacres"),
    (887,  2155, "51", "15",     "15",          True,  "9.27 ac + 5.50 ac on 53 = 14.77 ac vs 15.0 ac taxacres"),
    (1428, 1630, "51", "16-1",   "16.1",        False, ""),
    (1768, 1940, "51", "16-2",   "16.2",        False, ""),
    (706,  1820, "51", "17",     "17",          False, "Printed '17'; absent from 2026 roll (Trues Pond peninsula)"),
    (226,  2021, "51", "18",     "18",          True,  "14.71 ac + 0.09 ac on 52 = 14.80 ac vs 14.0 ac taxacres"),
    (927,  1034, "51", "19-1",   "19.1",        False, "3.01 ac vs 4.67 ac taxacres (-35.6%); clean closed lot on scan"),
    (808,  766,  "51", "19-2",   "19.2",        False, ""),
    (469,  596,  "51", "20",     "20",          False, ""),
    (2711, 802,  "51", "21",     "21",          False, "7.86 ac vs 4.0 ac taxacres (+96.5%); check 21 vs 8-2 boundary (sum 13.77 vs 12.0 ac)"),
    (2057, 1467, "51", "22",     "22",          False, "Sealed faint pencil SW side (1796,1356)-(2165,1666) inside lot 23"),
    (1794, 1219, "51", "23",     "23",          False, "50.28 ac vs 48.0 ac taxacres (after carving out lot 22)"),
    (2658, 373,  "51", "25",     "25",          True,  "25.13 ac + 14.2 ac on 47 = 39.33 ac vs 41.8 ac taxacres"),
    (2383, 1572, "51", "27",     "27",          False, ""),
    (2305, 1651, "51", "28",     "28",          False, ""),
    # Cross-sheet matchline partials along west/south edges (Sheets 52 & 53)
    (77,   215,  "52", "19",     "52-19",       True,  "Cross-sheet partial; continues onto sheets 48/52"),
    (62,   2186, "52", "20",     "52-20",       True,  "Cross-sheet partial; 2.36 + 7.76 (52) + 4.84 (53) = 14.96 ac vs 14.0 ac"),
    (112,  2346, "53", "7",      "53-7",        True,  "Cross-sheet partial; continues south onto sheet 53"),
    (481,  2302, "53", "6",      "53-6",        True,  "Cross-sheet partial; 3.48 + 13.81 (53) = 17.29 ac vs 20.16 ac"),
    (1180, 2384, "53", "4",      "53-4",        True,  "Cross-sheet corner sliver with '53-4' arrow"),
    (1951, 2139, "53", "1",      "53-1",        True,  "Cross-sheet partial; continues south onto sheet 53"),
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
            if p.geom_type == "MultiPolygon":
                p = max(p.geoms, key=lambda g: g.area)
            elif p.geom_type == "GeometryCollection":
                polys = [g for g in p.geoms if g.geom_type == "Polygon"]
                if not polys:
                    continue
                p = max(polys, key=lambda g: g.area)
            if p.geom_type == "Polygon" and p.area >= MIN_FACE_PX:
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
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, txt_col, 1, cv2.LINE_AA)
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
    print(f"  dropped non-parcel faces ({len(dropped)}): {dropped}")
    for pr in parcels:
        r_str = f"{pr['calc_acres_utm']/pr['map_acres']:.2f}x" if pr["map_acres"] else "-"
        print(f"    {pr['owner_sheet']}-{pr['lot_canon']:8s} partial={int(pr['is_partial'])} calc={pr['calc_acres_utm']:6.2f} tax={str(pr['map_acres']):6s} ratio={r_str:5s} {pr['note']}")


if __name__ == "__main__":
    main()
