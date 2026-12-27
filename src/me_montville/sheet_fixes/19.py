"""Reproducible verification and fix script for Montville, ME Tax Map 19 (019).

Fixes applied over raw vectorization:
- Uses INK_THRESH=228 + 4-connected component extraction (no dilation) to seal
  the faint 1-px breaks along Bartlett Stream, cleanly splitting lots 6 (2.8 ac),
  7 (73.3 ac), and 8 (72.4 ac) that raw vectorize.py dropped as a MultiPolygon.
- Draws a short line sealing the southern wedge tip of 13-6 ((714,334)-(684,390))
  where it met North Mountain Valley Highway.
- Maps all 12 expected Map 19 lots (1..12), including multi-part lot 3 (main
  3.0 ac + east-of-stream 2.5 ac + SE-corner 0.28 ac).
- Retains 13-3-1-1-2 (25'-wide right-of-way strip, flagged likely_road by raw
  vectorize.py, real taxable lot 3.0 ac in 2026 roll).
- Maps cross-sheet matchline parcels: 13-3, 13-3-1-1-2, 13-5, 13-6, 13-99 (Frye
  Mountain WMA), 20-1, 20-10-1, 20-10-2, 25-1, 25-3-1-2, 25-4, 25-5, 26-1.
- Drops North Mountain Valley Highway, Berry Road, and South Mtn Valley Hwy
  road-text corner specks.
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

SHEET = "19"
INK_THRESH = 228
CLOSE_ITER = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Seal faint southern tip of 13-6 against North Mountain Valley Highway
INK_LINES = [
    ((714, 334), (684, 390), 2),
]

PARCELS = [
    ("19", "1", "1", False, (1576, 270), ""),
    ("19", "2", "2", False, (979, 257), ""),
    ("19", "3", "3 (west)", True, (561, 163), "West of stream"),
    ("19", "3", "3 (east)", True, (673, 189), "East of stream"),
    ("19", "3", "3 (SE river corner)", True, (646, 422), "SE corner of lot 3 east of stream, north of lot 4 line"),
    ("19", "4", "4", False, (442, 467), ""),
    ("19", "5", "5", False, (616, 501), ""),
    ("19", "6", "6", False, (826, 526), "Split from lots 7/8 via INK_THRESH=228 along Bartlett Stream"),
    ("19", "7", "7", False, (800, 1200), "Split from lots 6/8 via INK_THRESH=228 along Bartlett Stream"),
    ("19", "8", "8", False, (1300, 1400), "Split from lots 6/7 via INK_THRESH=228 along Bartlett Stream"),
    ("19", "9", "9", False, (1909, 620), ""),
    ("19", "10", "10", False, (1933, 1153), ""),
    ("19", "11", "11", False, (2083, 1843), ""),
    ("19", "12", "12", False, (913, 2234), ""),
    # Cross-sheet parcels
    ("13", "3", "13-3", True, (400, 61), "Cross-sheet matchline parcel from sheet 13"),
    ("13", "3-1-1-2", "13-3.1.1.2 (strip)", True, (418, 185), "25'-wide taxable access strip (SD Childs & Sons, 3.0 ac); do not drop as road"),
    ("13", "3-1-1-2", "13-3.1.1.2 (NW)", True, (224, 33), "NW corner of 13-3-1-1-2 strip"),
    ("13", "5", "13-5", True, (1258, 79), "Cross-sheet matchline parcel from sheet 13"),
    ("13", "6", "13-6", True, (799, 79), "Recovered from Valley Hwy leak by sealing tip at (714,334)-(684,390)"),
    ("13", "99", "Frye Mountain State Game Management Area", True, (2948, 1151), "State of Maine / IFW Frye Mountain WMA (13-99, 2725.0 ac)"),
    ("20", "1", "20-1", True, (148, 254), "Cross-sheet matchline parcel from sheet 20"),
    ("20", "10-1", "20-10.1", True, (142, 1766), "Cross-sheet matchline parcel from sheet 20"),
    ("20", "10-2", "20-10.2", True, (208, 1073), "Cross-sheet matchline parcel from sheet 20"),
    ("25", "1", "25-1", True, (2510, 2354), "Cross-sheet matchline parcel from sheet 25"),
    ("25", "3-1-2", "25-3.1.2", True, (1165, 2057), "Cross-sheet matchline parcel from sheet 25"),
    ("25", "4", "25-4", True, (649, 2383), "Tiny matchline corner with arrow at bottom edge"),
    ("25", "5", "25-5", True, (280, 2259), "Cross-sheet matchline parcel from sheet 25"),
    ("26", "1", "26-1", True, (65, 2079), "Cross-sheet matchline parcel from sheet 26"),
]

DROPS = [
    ((430, 1150), "North Mountain Valley Highway ribbon"),
    ((1451, 1021), "Berry Road ribbon"),
    ((82, 1972), "South Mtn Valley Hwy text box speck"),
    ((5, 1979), "South Mtn Valley Hwy west edge corner speck"),
    ((8, 2281), "Hidden Valley Road west edge ribbon"),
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
