"""Reproducible verification and fix script for Montville, ME Tax Map 21 (021).

Fixes applied over raw vectorization:
- Uses 4-connected component extraction (thr=222, no dilation), cleanly
  recovering lots 8 (30.2 ac), 9 (128.6 ac), and 12 (18.4 ac) that raw
  vectorize.py silently dropped as MultiPolygons.
- Maps printed lot '5' (14.1 ac) to 21-5-2 (Midcoast Conservancy, 15.5 ac,
  deed B4424P114; roll entry 21-5 is a 0-ac historical parent stub of 21-5-2).
- Maps printed '22-1' (4.2 ac) to 22-1-2 (Midcoast Conservancy, 179.0 ac).
- Notes that 21-9 (128.6 ac), 21-10 (14.7 ac), and 21-11 (48.7 ac) are billed
  under combined 2026 roll acct 744 (ml=None, situs 'Howard Road 021-009, 10 & 11',
  182.0 ac vs 192.0 ac mapped).
- Maps cross-sheet matchline parcels: 15-8-1, 15-9, 16-3, 20-5, 22-1-2, 26-5,
  27-1, 27-2, 27-3, 27-5-1.
- Drops Halldale Road and Howard Road ribbons and text/corner specks.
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

SHEET = "21"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

INK_LINES: list[tuple[tuple[int, int], tuple[int, int], int]] = []

PARCELS = [
    ("21", "1", "1", True, (3491, 133), "Continues onto sheets 15 (2.5 ac) and 20 (5.5 ac)"),
    ("21", "2", "2", True, (2633, 245), "Continues onto sheet 15 (34.5 ac)"),
    ("21", "3", "3", True, (1172, 464), "Continues onto sheet 15 (2.0 ac)"),
    ("21", "4-1", "4.1", False, (738, 726), ""),
    ("21", "4-2", "4.2", False, (1113, 1089), "Midcoast Conservancy Marshall Preserve"),
    ("21", "5-2", "5", True, (263, 1081), "Printed '5'; maps to 21-5-2 (15.5 ac Midcoast Conservancy, deed B4424P114; 21-5 is 0-ac stub); continues on sheet 22 (2.8 ac)"),
    ("21", "5-1", "5.1", False, (703, 1392), "Midcoast Conservancy Bog Brook Sanctuary"),
    ("21", "6", "6", True, (257, 1730), "Continues onto sheet 22 (14.5 ac)"),
    ("21", "7", "7", True, (701, 2079), "Continues onto sheet 27 (31.9 ac)"),
    ("21", "7-1", "7.1", False, (1256, 1448), "Midcoast Conservancy Bog Brook Sanctuary"),
    ("21", "8", "8", False, (1389, 1903), "Recovered from MultiPolygon pinch-off"),
    ("21", "9", "9", False, (2243, 1119), "Recovered from MultiPolygon; combined in 2026 roll acct 744 ('021-009, 10 & 11', 182.0 ac total)"),
    ("21", "10", "10", True, (3306, 1625), "Combined in roll acct 744 ('021-009, 10 & 11'); tiny corner on sheet 20 (0.07 ac)"),
    ("21", "11", "11", False, (2805, 1851), "Combined in roll acct 744 ('021-009, 10 & 11')"),
    ("21", "12", "12", True, (1698, 2128), "Recovered from MultiPolygon; continues onto sheet 27 (3.3 ac)"),
    ("21", "13", "13", True, (1566, 4), "Continues onto sheet 15 (5.1 ac)"),
    ("21", "14", "14", False, (423, 832), ""),
    ("21", "15", "15", True, (3330, 2070), "Continues onto sheet 20 (8.8 ac, mislabeled '21-13' on sheet 20)"),
    # Cross-sheet parcels
    ("15", "8-1", "15-8-1", True, (1936, 140), "Cross-sheet matchline parcel from sheet 15"),
    ("15", "9", "15-9", True, (363, 128), "Cross-sheet matchline parcel from sheet 15"),
    ("16", "3", "16-3", True, (22, 91), "Cross-sheet matchline parcel from sheet 16"),
    ("20", "5", "20-5", True, (3262, 666), "Cross-sheet matchline parcel from sheet 20"),
    ("22", "1-2", "22-1", True, (79, 406), "Printed '22-1'; maps to 22-1-2 (179.0 ac Midcoast Conservancy)"),
    ("26", "5", "26-5", True, (3503, 2293), "Cross-sheet matchline parcel from sheet 26"),
    ("27", "1", "27-1", True, (2908, 2373), "Cross-sheet matchline corner with arrow"),
    ("27", "2", "27-2", True, (2279, 2277), "Cross-sheet matchline parcel from sheet 27"),
    ("27", "3", "27-3", True, (1981, 2203), "Cross-sheet matchline parcel from sheet 27"),
    ("27", "5-1", "27-5", True, (82, 2348), "Cross-sheet matchline parcel from sheet 27 (27-5-1, 99.0 ac)"),
]

DROPS = [
    ((3121, 1251), "Howard Road ribbon (NE leg)"),
    ((1670, 2395), "Howard Road ribbon (SW leg)"),
    ((4, 733), "Halldale Road ribbon (upper-left leg)"),
    ((767, 93), "Halldale Road ribbon (top-left leg)"),
    ((140, 2311), "Halldale Road ribbon (bottom-left corner)"),
    ((550, 204), "Halldale Road text speck (944 px)"),
    ((38, 13), "Border/text speck inside 16-3 label (361 px)"),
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
