"""Reproducible verification and fix script for Montville, ME Tax Map 22 (022).

Fixes applied over raw vectorization:
- Uses INK_THRESH=230 + 4-connected component extraction (no dilation) to seal
  the faint break on Sheepscot River between lot 17 (22-17) and 28-4, and to
  recover lots 1.1, 1.2, 2, 5, 6.1, 7.1, 11, 14, and 16-E that raw vectorize.py
  dropped as MultiPolygons.
- Maps swapped 2021 map labels 1.1 / 1.2 to match the 2026 tax roll:
    * printed '1.1' (94.9 ac) -> 22-1-2 (Midcoast Conservancy, 179.0 ac combined
      with sheet 16 lot '22-1.1' 67.8 ac and sheet 21 lot '22-1' 4.2 ac).
    * printed '1.2' (19.5 ac, fronts Halldale Rd around Whitten Cemetery) ->
      22-1-1 (Schofield, 10.49 ac, deed B3820P306).
- Maps Whitten Cemetery ('Cem.', 0.13 ac, 106.5' x 62.6') to 22-19 (0.50 ac,
  exempt cemetery, Schofield, same deed B3820P306).
- Maps Z-tied parcel east of lot 16 (19.4 ac) to 22-16, and Z-tied triangle
  across Sheepscot River (0.7 ac) to 22-5.
- Maps printed '21-5' (2.8 ac) to 21-5-2 (Midcoast Conservancy, 15.5 ac, deed
  B4424P114; 21-5 is a 0-ac historical stub).
- Maps cross-sheet parcels: 16-3, 21-5-2, 21-6, 27-5-1, 28-1-1, 28-1-2, 28-2,
  28-4, 29-9 (tiny SW corner).
- Drops Freedom outside-town sky and Burnham Hill / Halldale Road ribbons.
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

SHEET = "22"
INK_THRESH = 230
CLOSE_ITER = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

INK_LINES: list[tuple[tuple[int, int], tuple[int, int], int]] = []

PARCELS = [
    ("22", "1-2", "1.1", True, (2727, 485), "Printed '1.1' on 2021 map; matches 2026 roll 22-1-2 (179.0 ac Midcoast Conservancy; 1.1/1.2 swapped vs roll)"),
    ("22", "1-2", "1.1 (river pocket N)", True, (2004, 96), "Pocket between 22-2/22-1-2 line and Sheepscot River"),
    ("22", "1-2", "1.1 (river pocket S)", True, (1862, 356), "Pocket between 22-2/22-1-2 line and Sheepscot River"),
    ("22", "1-1", "1.2", False, (3193, 1137), "Printed '1.2' on 2021 map; fronts Halldale Rd around Whitten Cemetery (22-19, same deed B3820P306 as Schofield 22-1-1 10.49 ac)"),
    ("22", "2", "2", True, (1286, 304), "Continues onto sheet 16 (33.4 + 3.4 ac)"),
    ("22", "3", "3", False, (824, 592), ""),
    ("22", "4-1", "4.1", False, (615, 967), ""),
    ("22", "4-2", "4.2", False, (598, 727), ""),
    ("22", "5", "5", True, (912, 1222), "Main tract north of Sheepscot River"),
    ("22", "5", "5 (Z-tie)", True, (894, 1517), "Z-tied triangular corner across Sheepscot River"),
    ("22", "6", "6", False, (1498, 568), ""),
    ("22", "6-1", "6.1", False, (1270, 725), ""),
    ("22", "7", "7", False, (1818, 1010), ""),
    ("22", "7-1", "7.1", False, (1685, 689), ""),
    ("22", "8", "8", False, (2088, 942), ""),
    ("22", "10", "10", False, (2268, 1070), "Note: faint erased line in east end; 10+11 = 28.5 vs 27.5 taxacres"),
    ("22", "11", "11", False, (2489, 1394), ""),
    ("22", "12", "12", False, (2974, 1807), ""),
    ("22", "13-1-1", "13.1.1", False, (3370, 1970), ""),
    ("22", "13-1-2", "13.1.2", False, (2997, 1643), ""),
    ("22", "13-2", "13.2", False, (3190, 1547), ""),
    ("22", "14", "14", True, (2421, 1950), "Small corner on sheet 28 (3.2 ac)"),
    ("22", "15-1", "15.1", False, (1752, 1366), ""),
    ("22", "15-2", "15.2", False, (1514, 1114), ""),
    ("22", "16", "16", True, (1177, 1757), "Main tract south of Sheepscot River"),
    ("22", "16", "16 (Z-tie E)", True, (1538, 2093), "Z-tied east tract; continues onto sheet 28 (11.7 ac)"),
    ("22", "17", "17", True, (260, 1400), "Split from 28-4 via INK_THRESH=230 along Sheepscot River; continues on sheet 23 (11.3 ac)"),
    ("22", "19", "Cem.", False, (3365, 1232), "Whitten Cemetery (022-019, 0.50 ac exempt, Schofield deed B3820P306)"),
    # Cross-sheet parcels
    ("16", "3", "16-3", True, (3344, 176), "Cross-sheet matchline parcel from sheet 16"),
    ("21", "5-2", "21-5", True, (3539, 1065), "Printed '21-5'; maps to 21-5-2 (15.5 ac Midcoast Conservancy, deed B4424P114)"),
    ("21", "6", "21-6", True, (3486, 1622), "Cross-sheet matchline parcel from sheet 21"),
    ("27", "5-1", "27-5", True, (3549, 2328), "Cross-sheet matchline parcel from sheet 27"),
    ("28", "1-1", "28-1.1", True, (3353, 2277), "Cross-sheet matchline parcel from sheet 28"),
    ("28", "1-2", "28-1.2", True, (3074, 2235), "Cross-sheet matchline parcel from sheet 28"),
    ("28", "2", "28-2", True, (1903, 2258), "Cross-sheet matchline parcel from sheet 28"),
    ("28", "4", "28-4", True, (350, 2050), "Split from 22-17 via INK_THRESH=230 along Sheepscot River; continues on sheets 23, 28, 29"),
    ("29", "9", "29-9 (corner arrow)", True, (22, 2383), "Tiny SW corner matching 29-9 across sheet seam"),
]

DROPS = [
    ((342, 455), "Town of Freedom outside-town sky"),
    ((3557, 2181), "Burnham Hill Road and Halldale Road ribbon"),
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
        cv2.putText(bl, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bl, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 0, 0) if p["owner_sheet"] != sheet else (0, 70, 0), 1, cv2.LINE_AA)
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
