"""Reproducible verification and labeling script for Montville, ME Tax Map 52.

Fixes applied on top of rectified/52.png:
1. Raise INK_THRESH from 222 -> 248 (same 3x3 ellipse close, iter=2) so faint
   shoreline segments separating lot 19 from Trues Pond close cleanly (lot 19:
   39.00 ac on 52 + 11.35 ac on 48 = 50.35 ac vs 74.0 ac taxacres).
2. Add one short 4-px corner bridge on the Liberty town line / Trues Pond brook
   corner at (728, 932)-(760, 960) (width 5) to seal lot 21 from the outside-town
   western sky (lot 21: 77.05 ac vs 98.76 ac taxacres).
3. Keep largest valid polygon component when make_valid produces a MultiPolygon
   from tiny 1-px pinches (recovers cross-sheet partial 53-8, 7.57 ac).

All 23 Map-52 tax-roll lots (1..23) are verified, plus 5 cross-sheet matchline
partials (51-14, 51-18, 53-7, 53-8, 54-2).

Intentionally dropped non-parcel faces:
  - Outside-town sky (Liberty, SW)
  - Trues Pond water body (85.33 ac)
  - Dashed brook inlet NW of lot 21 (2.09 ac)
  - Top banner margin ('TOWN OF MONTVILLE' / '48')
  - Wagner Road ROW, cul-de-sac turnaround, Cram Road ROW, Adam Road ROW
  - Tiny edge/text slivers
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

SHEET = "52"
INK_THRESH = 248
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Seal faint 4-px break where Liberty town line meets Trues Pond shoreline at lot 21 NW
BRIDGES = [
    ((728, 932), (760, 960), 5),
]

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS = [
    (1678, 1912, "52", "1",  "1",     False, ""),
    (1728, 1716, "52", "2",  "2",     False, ""),
    (1757, 1503, "52", "3",  "3",     False, ""),
    (1887, 1361, "52", "4",  "4",     False, ""),
    (2027, 1241, "52", "5",  "5",     False, ""),
    (2240, 1122, "52", "6",  "6",     False, ""),
    (2454, 1384, "52", "7",  "7",     False, ""),
    (2611, 1406, "52", "8",  "8",     False, ""),
    (2764, 1442, "52", "9",  "9",     False, ""),
    (2942, 1455, "52", "10", "10",    False, ""),
    (3163, 1373, "52", "11", "11",    False, ""),
    (3322, 1387, "52", "12", "12",    False, ""),
    (2832, 2117, "52", "13", "13",    False, ""),
    (2579, 2050, "52", "14", "14",    False, ""),
    (2277, 1986, "52", "15", "15",    False, ""),
    (2178, 2214, "52", "16", "16",    True,  "Partial on sheet 52; continues south onto sheet 54"),
    (2424, 2303, "52", "17", "17",    True,  "Partial on sheet 52; continues south onto sheet 54"),
    (2673, 2325, "52", "18", "18",    True,  "Partial on sheet 52; continues south onto sheet 54"),
    (2958, 456,  "52", "19", "19",    True,  "Partial on sheet 52 (39.00 ac + 11.35 ac on sheet 48 vs 74.0 ac taxacres)"),
    (3472, 2095, "52", "20", "20",    True,  "Partial on sheet 52 (7.76 ac + 2.36 ac on sheet 51 vs 14.0 ac taxacres)"),
    (1372, 784,  "52", "21", "21",    False, "Sealed 4-px Liberty/shoreline corner gap; 77.05 ac vs 98.76 ac taxacres (-22%)"),
    (1405, 1422, "52", "22", "22",    False, ""),
    (2418, 1202, "52", "23", "23",    False, "Common Lot (Trues Pond Assoc)"),
    (3473, 1486, "51", "14", "51-14", True,  "Cross-sheet partial; continues onto sheet 51"),
    (3579, 1942, "51", "18", "51-18", True,  "Cross-sheet corner sliver with '51-18' arrow"),
    (3107, 2073, "54", "2",  "54-2",  True,  "Cross-sheet partial; continues south onto sheet 54"),
    (3282, 2182, "53", "8",  "53-8",  True,  "Cross-sheet partial; continues onto sheets 53/54"),
    (3570, 2378, "53", "7",  "53-7",  True,  "Cross-sheet corner sliver with '53-7' arrow"),
]

DROP_SEEDS = [
    (478,  1224, "Outside-town sky (Liberty)"),
    (2178, 635,  "Trues Pond water"),
    (1327, 271,  "Dashed brook inlet NW of lot 21"),
    (782,  26,   "Top banner margin"),
    (2762, 26,   "Top banner margin"),
    (3569, 16,   "Top banner NE sliver"),
    (1578, 36,   "Top banner text loop"),
    (2181, 1834, "Wagner Rd / Cram Rd ROW"),
    (2436, 1290, "Wagner Rd cul-de-sac turnaround"),
    (2659, 2164, "Adam Rd ROW"),
    (2839, 1864, "Adam Rd north stub ROW"),
    (2951, 1816, "Cram Rd east segment ROW"),
    (2669, 1813, "Cram Rd middle segment ROW"),
    (2788, 1807, "Cram Rd text sliver"),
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
        if pr["map_acres"]:
            tag = f"{lbl} ({pr['calc_acres_utm']:.2f}/{pr['map_acres']:.2f})"
            ratio = pr["calc_acres_utm"] / pr["map_acres"]
            txt_col = (0, 0, 200) if (not pr["is_partial"] and (ratio < 0.75 or ratio > 1.33)) else (20, 20, 140)
        else:
            tag = f"{lbl} ({pr['calc_acres_utm']:.2f})"
            txt_col = (120, 40, 0)
        cv2.putText(blended, tag, (max(2, cx - 35), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 35), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, txt_col, 1, cv2.LINE_AA)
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

    for sx, sy, reason in DROP_SEEDS:
        idx, _ = _find_face(faces, sx, sy)
        if idx in used_idx:
            raise RuntimeError(f"Sheet {SHEET}: drop seed ({reason}) collided with parcel {used_idx[idx]}")
        used_idx[idx] = f"DROP:{reason}"

    leftover = [i for i in range(len(faces)) if i not in used_idx]
    if leftover:
        info = [(i, round(_poly_utm_acres(faces[i], tf), 3), [round(v, 1) for v in faces[i].bounds]) for i in leftover]
        raise RuntimeError(f"Sheet {SHEET}: unaccounted faces >= {MIN_FACE_PX} px: {info}")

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
    for pr in parcels:
        r_str = f"{pr['calc_acres_utm']/pr['map_acres']:.2f}x" if pr["map_acres"] else "-"
        print(f"    {pr['owner_sheet']}-{pr['lot_canon']:8s} partial={int(pr['is_partial'])} calc={pr['calc_acres_utm']:6.2f} tax={str(pr['map_acres']):6s} ratio={r_str:5s} {pr['note']}")


if __name__ == "__main__":
    main()
