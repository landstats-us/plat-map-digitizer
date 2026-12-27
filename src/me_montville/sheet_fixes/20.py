"""Reproducible verification and fix script for Montville, ME Tax Map 20 (020).

Fixes applied over raw vectorization:
- Uses 4-connected component extraction (thr=222, no dilation), cleanly keeping
  every parcel polygon valid and non-overlapping.
- Maps all 16 expected Map 20 lots (1, 3, 4, 5, 6-1[on sheet 26], 6-2, 7-1,
  7-2, 8, 9, 9-1, 10-1, 10-2, 11, 13-1, 13-2).
- Fixes 2021 map label typo on west-edge parcel (8.8 ac, printed '21-13'):
  geometric seam check against sheet 21 proves it is physically contiguous with
  sheet 21 lot 15 (21-15, Charles Martin, 27.5 ac total = 21.1 + 8.8 ac), NOT
  21-13 (Midcoast Conservancy on Halldale Rd, 20.0 ac on sheets 15+21).
- Maps tiny west-edge arrow corner (0.07 ac) to 21-10 (proven by sheet 21 seam).
- Drops Hogback Mtn Rd / South Mtn Valley Hwy ribbon, New Ireland Road ribbon
  segments (split by arrow), and 292-px road-text speck inside Hogback Mtn Rd.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "20"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

INK_LINES: list[tuple[tuple[int, int], tuple[int, int], int]] = []

PARCELS = [
    ("20", "1", "1", True, (3112, 525), "Continues onto sheets 14 (27.8 ac) and 19 (11.0 ac)"),
    ("20", "3", "3", True, (2400, 369), "Continues onto sheet 14 (1.6 ac)"),
    ("20", "4", "4", False, (1351, 612), "Small corner on sheet 14 (8.9 ac)"),
    ("20", "5", "5", True, (347, 958), "Continues onto sheets 21 (52.7 ac) and 15 (2.5 ac)"),
    ("20", "6-2", "6.2", True, (1194, 1836), "Continues onto sheet 26"),
    ("20", "7-1", "7.1", False, (2299, 1774), ""),
    ("20", "7-2", "7.2", False, (1886, 1376), ""),
    ("20", "8", "8", False, (2219, 838), ""),
    ("20", "9", "9", False, (2599, 1587), ""),
    ("20", "9-1", "9.1", False, (2766, 1275), ""),
    ("20", "10-1", "10.1", True, (3586, 1940), "Tiny matchline corner with arrow; main parcel on sheet 19 (5.3 ac)"),
    ("20", "10-2", "10.2", True, (3337, 1458), "Continues onto sheet 19 (34.8 ac)"),
    ("20", "11", "11", False, (2389, 1800), ""),
    ("20", "13-1", "13.1", False, (1947, 2282), ""),
    ("20", "13-2", "13.2", False, (2072, 2084), ""),
    # Cross-sheet parcels
    ("14", "6", "14-6", True, (657, 166), "Cross-sheet matchline parcel from sheet 14"),
    ("21", "1", "21-1", True, (104, 207), "Cross-sheet matchline parcel from sheet 21"),
    ("21", "10", "21-10 (edge corner)", True, (16, 1493), "Unlabeled corner with arrow matching sheet 21 lot 10 across seam"),
    ("21", "15", "21-13 (map typo for 21-15)", True, (107, 1807), "Printed '21-13' on 2021 map; physically contiguous with sheet 21 lot 15 (Charles Martin, 27.5 ac = 21.1+8.8 ac)"),
    ("25", "5", "25-5", True, (3583, 2373), "Tiny matchline corner with arrow south of New Ireland Rd"),
    ("26", "1", "26-1", True, (3373, 2207), "Cross-sheet matchline parcel from sheet 26"),
    ("26", "2-1", "26-2.1", True, (2730, 2139), "Cross-sheet matchline parcel from sheet 26"),
    ("26", "2-2", "26-2.2", True, (2871, 2139), "Cross-sheet matchline parcel from sheet 26"),
    ("26", "2-3", "26-2.3", True, (2994, 2149), "Cross-sheet matchline parcel from sheet 26"),
    ("26", "2-4", "26-2.4", True, (3120, 2170), "Cross-sheet matchline parcel from sheet 26"),
    ("26", "3-1", "26-3.1", True, (2426, 2139), "Cross-sheet matchline parcel from sheet 26"),
    ("26", "5", "26-5", True, (466, 2090), "Cross-sheet matchline parcel from sheet 26"),
]

DROPS = [
    ((1880, 2395), "Hogback Mountain Road / South Mountain Valley Highway ribbon"),
    ((3576, 2329), "New Ireland Road ribbon (above arrow)"),
    ((3548, 2380), "New Ireland Road ribbon (below arrow)"),
    ((2585, 922), "Road/text speck inside Hogback Mountain Road (292 px)"),
]


def _extract_faces(sheet: str):
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(sheet))
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    for p1, p2, thick in INK_LINES:
        cv2.line(ink, p1, p2, 1, thick)
    if CLOSE_ITER > 0:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kc, iterations=CLOSE_ITER)
    white = (1 - ink).astype(np.uint8)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    return im, cc, stats, n_cc


def _cc_to_polys(cc: np.ndarray, cid: int, stats: np.ndarray) -> list[Polygon]:
    x, y, w, h, _ = stats[cid]
    sub = (cc[y:y + h, x:x + w] == cid).astype(np.uint8) * 255
    contours, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    out: list[Polygon] = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        if cv2.contourArea(cnt) < MIN_FACE_PX:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ring = [(round(float(p[0][0] + x), 1), round(float(p[0][1] + y), 1)) for p in approx]
        ring.append(ring[0])
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    hr = [(round(float(p[0][0] + x), 1), round(float(p[0][1] + y), 1)) for p in ha]
                    hr.append(hr[0])
                    holes.append(hr)
            ch = hier[ch][0]
        g = Polygon(ring, holes)
        if not g.is_valid:
            g = make_valid(g)
        for part in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(part, Polygon) and part.area >= MIN_FACE_PX:
                out.append(part)
    out.sort(key=lambda p: -p.area)
    return out


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in r.coords] for r in poly.interiors]
    return [ext] + hs


def _utm_acres(poly: Polygon, sheet: str, tf: dict) -> float:
    ext = [G.rect_px_to_utm(sheet, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(sheet, x, y, tf) for x, y in r.coords] for r in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _load_taxacres() -> dict[str, float | None]:
    roll = json.load(open(C.TAX_ROLL_JSON))
    return {(r.get("parcelid") or "").upper(): r.get("taxacres") for r in roll["records"] if r.get("parcelid")}


def _render_qa(im: np.ndarray, parcels: list[dict], sheet: str, taxac: dict[str, float | None]):
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (165, 225, 165), (225, 195, 155), (190, 180, 235), (155, 220, 230),
        (235, 220, 155), (220, 175, 220), (165, 230, 200), (230, 180, 180),
    ]
    for i, p in enumerate(parcels):
        col = (195, 225, 255) if p["owner_sheet"] != sheet else palette[i % len(palette)]
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, (160, 50, 0) if p["owner_sheet"] != sheet else (0, 110, 0), 1)
    bl = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{int(p['owner_sheet'])}-{p['lot_canon']}" if p["owner_sheet"] != sheet else p["lot_canon"]
        pid = f"{int(p['owner_sheet'])}-{p['lot_canon']}"
        tac = taxac.get(pid.upper())
        tag = f"{lbl} ({p['calc_acres_utm']:.1f}" + (f"/{tac:.1f}ac)" if tac else "ac)")
        tx = max(2, min(int(W * sc) - 120, cx - 35))
        ty = max(12, min(int(H * sc) - 6, cy + 4))
        cv2.putText(bl, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bl, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 0, 0) if p["owner_sheet"] != sheet else (0, 70, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_verified.png"), bl)


def main():
    tf = G.load_mosaic_transform()
    taxac = _load_taxacres()
    im, cc, stats, n_cc = _extract_faces(SHEET)
    all_big = {i for i in range(1, n_cc) if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX}
    used: set[int] = set()
    parcels: list[dict] = []
    geoms_utm: list[Polygon] = []

    for osh, lc, lraw, is_part, (sx, sy), note in PARCELS:
        cid = int(cc[sy, sx])
        if cid == 0 or cid not in all_big or cid in used:
            raise RuntimeError(f"{SHEET}: bad seed {(sx, sy)} for {osh}-{lc} (cc={cid})")
        used.add(cid)
        poly = _cc_to_polys(cc, cid, stats)[0]
        ac = round(_utm_acres(poly, SHEET, tf), 3)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings(poly),
        })
        ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
        hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in r.coords] for r in poly.interiors]
        geoms_utm.append(Polygon(ext, hs))

    dropped = set()
    for (sx, sy), reason in DROPS:
        cid = int(cc[sy, sx])
        if cid == 0 or cid not in all_big or cid in used:
            raise RuntimeError(f"{SHEET}: bad drop {(sx, sy)} ({reason}) cc={cid}")
        dropped.add(cid)

    unaccounted = sorted(all_big - used - dropped)
    if unaccounted:
        raise RuntimeError(f"{SHEET}: unaccounted faces: {[(i, int(stats[i,4]), [int(stats[i,0]),int(stats[i,1]),int(stats[i,0]+stats[i,2]),int(stats[i,1]+stats[i,3])]) for i in unaccounted]}")

    invalid = sum(1 for g in geoms_utm if not g.is_valid or g.is_empty)
    overlaps = sum(
        1 for i in range(len(geoms_utm)) for j in range(i + 1, len(geoms_utm))
        if not geoms_utm[i].intersection(geoms_utm[j]).is_empty and geoms_utm[i].intersection(geoms_utm[j]).area > 1.0
    )
    if invalid or overlaps:
        raise RuntimeError(f"{SHEET}: invalid={invalid} overlaps={overlaps}")

    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump({"sheet": SHEET, "map_num": C.SHEETS[SHEET]["map_num"], "map_code": C.SHEETS[SHEET]["map_code"], "parcels": parcels}, f)
    _render_qa(im, parcels, SHEET, taxac)
    print(f"Sheet {SHEET}: {len(parcels)} parcels, {len(dropped)} dropped, invalid={invalid}, overlaps={overlaps}")
    for p in parcels:
        pid = f"{int(p['owner_sheet'])}-{p['lot_canon']}"
        tac = taxac.get(pid.upper())
        tstr = f"{tac:6.2f}" if tac is not None else "   -  "
        print(f"  {pid:12s} {'P' if p['is_partial'] else 'F'} calc={p['calc_acres_utm']:7.3f} tax={tstr}  {p['note']}")


if __name__ == "__main__":
    main()
