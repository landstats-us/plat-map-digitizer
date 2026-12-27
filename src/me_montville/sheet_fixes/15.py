"""Reproducible verification and fix script for Montville, ME Tax Map 15 (015).

Fixes applied over raw vectorization:
- Uses 4-connected component extraction on the closed binary ink mask (thr=222,
  no dilation) and extracts valid polygonal parts per component (keeping parts
  >= 250 px) so that 1-px diagonal pinch-offs no longer drop lots 4, 5, 8.3,
  and 10 (which raw vectorize.py silently skipped as MultiPolygons).
- Maps all 12 expected Map 15 lots (1, 2, 3, 4, 5, 6, 7, 8-1, 8-2, 8-3, 9, 10).
- Maps cross-sheet matchline parcels: 11-4, 11-7, 11-9, 11-14, 14-3, 14-4,
  14-6, 16-1, 16-3, 20-5, 21-1, 21-2, 21-3, 21-13 (printed over old '12').
- Retains cemetery parcel ('Cem.', 1.4 ac) as unlabeled (not in 2026 roll).
- Drops Halldale Road and Whitten Hill Road ribbons (including east stub).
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

SHEET = "15"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Optional ink-line repairs: ((x1, y1), (x2, y2), thickness)
INK_LINES: list[tuple[tuple[int, int], tuple[int, int], int]] = []

# (owner_sheet, lot_canon, lot_raw, is_partial, seed_xy, note)
PARCELS = [
    ("15", "1", "1", False, (3050, 320), "Continues slightly across sheet edge?"),
    ("15", "2", "2", True, (1050, 580), "Continues onto sheets 11, 12, 16"),
    ("15", "3", "3", True, (697, 1185), "Continues onto sheet 16"),
    ("15", "4", "4", False, (1420, 1890), "Recovered from MultiPolygon pinch-off with lot 5"),
    ("15", "5", "5", False, (1760, 1590), "Recovered from MultiPolygon pinch-off with lot 4"),
    ("15", "6", "6", False, (2190, 1005), ""),
    ("15", "7", "7", True, (3000, 1130), "Continues slightly onto sheet 14 (4.2 ac)"),
    ("15", "8-1", "8.1", True, (2230, 2005), "Continues onto sheet 21 (6.7 ac)"),
    ("15", "8-2", "8.2", False, (2665, 1715), "Midcoast Conservancy Eric Bruun Preserve"),
    ("15", "8-3", "8.3", False, (1742, 2145), "Recovered from MultiPolygon pinch-off"),
    ("15", "9", "9", True, (700, 2135), "Continues onto sheet 21 (13.0 ac)"),
    ("15", "10", "10", True, (560, 1595), "Recovered from MultiPolygon pinch-off; continues onto sheet 16"),
    # Cross-sheet parcels
    ("11", "4", "11-4", True, (1405, 125), "Cross-sheet matchline parcel from sheet 11"),
    ("11", "7", "11-7", True, (828, 14), "Tiny matchline corner with arrow at top edge matching sheet 11 lot 7"),
    ("11", "9", "11-9", True, (2150, 200), "Cross-sheet matchline parcel from sheet 11"),
    ("11", "14", "11-14", True, (2423, 29), "Cross-sheet matchline parcel from sheet 11"),
    ("14", "3", "14-3", True, (3584, 762), "Cross-sheet matchline corner with arrow"),
    ("14", "4", "14-4", True, (3410, 1670), "Cross-sheet matchline parcel from sheet 14"),
    ("14", "6", "14-6", True, (3532, 2069), "Cross-sheet matchline parcel from sheet 14"),
    ("16", "1", "16-1", True, (12, 69), "Tiny matchline corner with arrow matching sheet 16 lot 1"),
    ("16", "3", "16-3", True, (105, 1975), "Cross-sheet matchline parcel from sheet 16"),
    ("20", "5", "20-5", True, (3347, 2261), "Cross-sheet matchline sliver with arrow"),
    ("21", "1", "21-1", True, (3476, 2320), "Cross-sheet matchline parcel from sheet 21"),
    ("21", "2", "21-2", True, (2937, 2094), "Cross-sheet matchline parcel from sheet 21"),
    ("21", "3", "21-3", True, (1236, 2348), "Cross-sheet matchline parcel from sheet 21"),
    ("21", "13", "21-13 / 12", True, (1512, 2286), "Cross-sheet matchline parcel; printed '21-13' over old '12'"),
    # Cemetery (not assessed / absent from 2026 roll)
    ("15", None, "Cem.", False, (2555, 455), "Cemetery (unassessed / not listed in 2026 tax roll)"),
]

# (seed_xy, reason)
DROPS = [
    ((2565, 1198), "Halldale Road ribbon"),
    ((1842, 643), "Whitten Hill Road ribbon (west leg)"),
    ((2234, 453), "Whitten Hill Road ribbon (east leg to Halldale Rd)"),
]


def _extract_faces(sheet: str):
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(sheet))
    H, W = im.shape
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
    out: dict[str, float | None] = {}
    for r in roll["records"]:
        pid = (r.get("parcelid") or "").upper()
        if pid:
            out[pid] = r.get("taxacres")
    return out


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
        if p["lot_canon"]:
            lbl = f"{int(p['owner_sheet'])}-{p['lot_canon']}" if p["owner_sheet"] != sheet else p["lot_canon"]
            pid = f"{int(p['owner_sheet'])}-{p['lot_canon']}"
            tac = taxac.get(pid.upper())
            tag = f"{lbl} ({p['calc_acres_utm']:.1f}" + (f"/{tac:.1f}ac)" if tac else "ac)")
        else:
            tag = f"{p['lot_raw']} ({p['calc_acres_utm']:.1f}ac)"
        tx = max(2, min(int(W * sc) - 120, cx - 35))
        ty = max(12, min(int(H * sc) - 6, cy + 4))
        cv2.putText(bl, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bl, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 0, 0) if p["owner_sheet"] != sheet else (0, 70, 0), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{sheet}_verified.png")
    cv2.imwrite(out_png, bl)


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
        if cid == 0 or cid not in all_big:
            raise RuntimeError(f"{SHEET}: seed {(sx, sy)} for {osh}-{lc} hit invalid cc={cid}")
        if cid in used:
            raise RuntimeError(f"{SHEET}: duplicate cc={cid} for {osh}-{lc}")
        used.add(cid)
        parts = _cc_to_polys(cc, cid, stats)
        if not parts:
            raise RuntimeError(f"{SHEET}: empty polygon for cc={cid} ({osh}-{lc})")
        poly = parts[0]
        ac = round(_utm_acres(poly, SHEET, tf), 3)
        rings = _poly_rings(poly)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": bool(is_part),
            "note": note,
            "rings": rings,
        })
        ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
        hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in r.coords] for r in poly.interiors]
        geoms_utm.append(Polygon(ext, hs))

    dropped: set[int] = set()
    for (sx, sy), reason in DROPS:
        cid = int(cc[sy, sx])
        if cid == 0 or cid not in all_big:
            raise RuntimeError(f"{SHEET}: drop seed {(sx, sy)} ({reason}) hit invalid cc={cid}")
        if cid in used:
            raise RuntimeError(f"{SHEET}: drop seed {(sx, sy)} collides with parcel cc={cid}")
        dropped.add(cid)

    unaccounted = sorted(all_big - used - dropped)
    if unaccounted:
        info = [(i, int(stats[i, cv2.CC_STAT_AREA]), [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 0] + stats[i, 2]), int(stats[i, 1] + stats[i, 3])]) for i in unaccounted]
        raise RuntimeError(f"{SHEET}: unaccounted faces >= {MIN_FACE_PX}px: {info}")

    # Validate geometry & internal overlaps
    invalid = sum(1 for g in geoms_utm if not g.is_valid or g.is_empty)
    overlaps = 0
    for i in range(len(geoms_utm)):
        for j in range(i + 1, len(geoms_utm)):
            inter = geoms_utm[i].intersection(geoms_utm[j])
            if not inter.is_empty and inter.area > 1.0:
                overlaps += 1
    if invalid or overlaps:
        raise RuntimeError(f"{SHEET}: invalid={invalid} overlaps={overlaps}")

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    with open(out_path, "w") as f:
        json.dump(out, f)
    _render_qa(im, parcels, SHEET, taxac)
    print(f"Sheet {SHEET}: {len(parcels)} parcels, {len(dropped)} dropped, invalid={invalid}, overlaps={overlaps}")
    for p in parcels:
        pid = f"{int(p['owner_sheet'])}-{p['lot_canon']}" if p["lot_canon"] else f"UNL({p['lot_raw']})"
        tac = taxac.get(pid.upper()) if p["lot_canon"] else None
        tstr = f"{tac:6.2f}" if tac is not None else "   -  "
        print(f"  {pid:12s} {'P' if p['is_partial'] else 'F'} calc={p['calc_acres_utm']:7.3f} tax={tstr}  {p['note']}")


if __name__ == "__main__":
    main()
