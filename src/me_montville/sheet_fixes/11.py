"""Reproducible verification and fix script for Montville, ME Tax Map 11.

Fixes applied relative to 11.raw_polys.json:
1. Seal the faded 11-4 / 11-9 dividing line from (2072, 1388) to (1797, 2396)
   (gray ~185-215 on the scan, below vectorize.py's ink threshold) so raw #0
   (101.517 ac) splits cleanly into lot 11-4 (with its Penney Rd driveway lane)
   and lot 11-9.
2. Recover lot 11-7 (50.695 ac, rep ~(362, 1544)), which vectorize.py dropped
   because buffer(0) yielded a 2-part MultiPolygon (32 px speck + 661,604 px main
   body). Keep the main Polygon part.
3. Drop outside-town Freedom (#2, 58.085 ac) and Penney/Halldale Rd ribbons.
4. Assign all cross-sheet partials (8-4-2, 8-6, 8-7-2, 10-6, 10-7-1, 10-7-2,
   15-1, 15-2) and the Sheepscot River corner of 11-7.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "11"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Anchor points (rect px) -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
# Every genuine face must match exactly one anchor; non-matching faces must be explicitly dropped.
ANCHORS = [
    (1704.0, 1608.0, "11", "4", "4", False, "split from raw #0 via faded line seal; retains Penney Rd driveway lane"),
    (2170.0, 1800.0, "11", "9", "9", False, "split from raw #0 via faded line seal; east of 11-4/11-9 line"),
    (1384.0, 1006.0, "11", "16", "16", False, "90.157 ac vs 80.0 roll (+12.7%)"),
    (3310.0, 1737.0, "11", "13", "13", True, "continues onto sheet 10 (#6)"),
    (2919.0, 2068.0, "15", "1", "15-1", True, "cross-sheet partial"),
    (1021.0, 472.0, "11", "5", "5", False, "37.019 ac vs 34.0 roll (+8.9%)"),
    (2415.0, 397.0, "11", "2-1", "11.2.1", False, "25.148 ac vs 25.0 roll (+0.6%)"),
    (683.0, 2085.0, "11", "8", "8", False, "23.564 ac vs 25.0 roll (-5.8%)"),
    (3192.0, 412.0, "11", "1", "1", False, "22.198 ac vs 21.0 roll (+5.7%)"),
    (3369.0, 1044.0, "10", "7-1", "10-7.1", True, "cross-sheet partial"),
    (2433.0, 977.0, "11", "3", "3", False, "17.592 ac vs 18.0 roll (-2.3%)"),
    (3016.0, 851.0, "11", "12", "12", False, "16.042 ac vs 15.28 roll (+5.0%)"),
    (2670.0, 672.0, "11", "2", "2", False, "13.852 ac vs 13.0 roll (+6.6%)"),
    (704.0, 1008.0, "11", "6", "6", False, "12.970 ac vs 25.0 roll (-48.1%; ghosted erasure lines inside face)"),
    (256.0, 2286.0, "15", "2", "15-2", True, "cross-sheet partial"),
    (2734.0, 1372.0, "11", "11", "11", False, "7.760 ac vs 8.5 roll (-8.7%)"),
    (2115.0, 79.0, "08", "7-2", "8-7.2", True, "cross-sheet partial"),
    (3400.0, 105.0, "08", "6", "8-6", True, "cross-sheet partial"),
    (2696.0, 182.0, "08", "4-2", "8-4.2", True, "cross-sheet partial"),
    (2115.0, 1169.0, "11", "15", "15", False, "7.414 ac vs 8.0 roll (-7.3%)"),
    (2488.0, 2175.0, "11", "14", "14", False, "6.506 ac vs 7.5 roll (-13.3%)"),
    (3505.0, 627.0, "10", "6", "10-6", True, "cross-sheet partial"),
    (2618.0, 1534.0, "11", "11-1", "11.1", False, "5.431 ac vs 4.25 roll (+27.8%)"),
    (609.0, 799.0, "11", "17", "17", False, "4.032 ac vs 14.0 roll (-71.2%; clean printed lot boundary)"),
    (2806.0, 1175.0, "11", "11-2", "11.2", False, "3.514 ac vs 4.25 roll (-17.3%)"),
    (2439.0, 1527.0, "11", "10", "10", False, "3.240 ac vs 3.0 roll (+8.0%)"),
    (361.0, 1544.0, "11", "7", "7", True, "recovered buffer(0) MultiPolygon main body; continues onto sheet 12"),
    (60.0, 2064.0, "11", "7", "p/o 7", True, "west of Sheepscot River, no parcel line from lot 7"),
    (3352.0, 816.0, "10", "7-2", "10-7.2", True, "cross-sheet partial (1.0 ac roll)"),
]

DROP_ANCHORS = [
    (284.0, 679.0, "outside town (Freedom)"),
    (2006.0, 534.0, "Penney Road ribbon"),
    (2265.0, 1236.0, "Penney Road ribbon text sliver"),
    (2290.0, 2314.0, "Halldale Road ribbon"),
    (3044.0, 1170.0, "Halldale Road ribbon"),
]


def _extract_faces(tf: dict) -> list[dict]:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    # Fix 1: seal the faded 11-4 / 11-9 line from (2072, 1388) to (1797, 2396)
    cv2.line(ink, (2072, 1388), (1797, 2396), 1, thickness=3)
    # Also bridge the tiny 3-px pinch between (2065, 1372) and (2072, 1388)
    cv2.line(ink, (2060, 1358), (2072, 1388), 1, thickness=3)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = (1 - ink_closed).astype(np.uint8) * 255
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean_white = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean_white[cc == i] = 255

    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX:
                continue
            approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
            if len(approx) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                    h_app = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                    if len(h_app) >= 3:
                        hr = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in h_app]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            poly = Polygon(ring, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            # Fix 2: keep largest valid Polygon part when buffer(0) yields MultiPolygon (recovers lot 11-7!)
            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            if poly.is_empty or poly.geom_type != "Polygon" or poly.area < MIN_FACE_PX:
                continue
            rings = (
                [[[round(x, 1), round(y, 1)] for x, y in poly.exterior.coords]]
                + [[[round(x, 1), round(y, 1)] for x, y in h.coords] for h in poly.interiors]
            )
            ext_u = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
            hs_u = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
            gu = Polygon(ext_u, hs_u)
            if not gu.is_valid:
                gu = gu.buffer(0)
            faces.append({"poly_px": poly, "geom_utm": gu, "rings": rings, "ac": gu.area / 4046.8564224})
    return faces


def _render_qa(parcels: list[dict], out_path: str) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    own_pal = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] == SHEET:
            col = own_pal[i % len(own_pal)]
            bcol = (0, 110, 0)
        else:
            col = (210, 200, 240)
            bcol = (0, 110, 210)
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(vis, [pts], True, bcol, 2)
    blended = cv2.addWeighted(overlay, 0.34, vis, 0.66, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        tag = f"{p['owner_sheet']}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        tcol = (0, 70, 0) if p["owner_sheet"] == SHEET else (0, 50, 150)
        cv2.putText(blended, tag, (max(4, cx - 34), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 34), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, tcol, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    faces = _extract_faces(tf)
    used = set()
    parcels = []
    utm_geoms = []

    for ax, ay, osh, lc, lraw, is_part, note in ANCHORS:
        pt = Point(ax, ay)
        hits = [i for i, f in enumerate(faces) if f["poly_px"].contains(pt)]
        assert len(hits) == 1, f"Anchor ({ax},{ay}) {osh}-{lc} matched {hits}"
        fi = hits[0]
        assert fi not in used, f"Face {fi} matched twice at {osh}-{lc}"
        used.add(fi)
        f = faces[fi]
        assert f["geom_utm"].is_valid and not f["geom_utm"].is_empty
        utm_geoms.append(f["geom_utm"])
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(f["ac"], 3),
            "is_partial": is_part,
            "note": note,
            "rings": f["rings"],
        })

    dropped = set()
    for ax, ay, reason in DROP_ANCHORS:
        pt = Point(ax, ay)
        hits = [i for i, f in enumerate(faces) if f["poly_px"].contains(pt)]
        assert len(hits) == 1, f"Drop anchor ({ax},{ay}) {reason} matched {hits}"
        dropped.add(hits[0])

    leftover = [i for i in range(len(faces)) if i not in used and i not in dropped]
    if leftover:
        for i in leftover:
            rp = faces[i]["poly_px"].representative_point()
            print(f"LEFTOVER face {i}: ac={faces[i]['ac']:.3f} rep=({rp.x:.1f},{rp.y:.1f})")
        raise AssertionError(f"Unaccounted faces on sheet {SHEET}: {leftover}")

    tree = STRtree(utm_geoms)
    overlaps = 0
    for i, g in enumerate(utm_geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            ov = g.intersection(utm_geoms[j]).area
            if ov > 1.0:
                overlaps += 1
                print(f"OVERLAP {parcels[i]['owner_sheet']}-{parcels[i]['lot_canon']} vs {parcels[j]['owner_sheet']}-{parcels[j]['lot_canon']}: {ov:.2f} m2")
    assert overlaps == 0, f"{overlaps} internal overlaps"

    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    _render_qa(parcels, qa_path)
    tot = sum(p["calc_acres_utm"] for p in parcels)
    print(f"Sheet {SHEET}: {len(parcels)} parcels, {tot:.3f} ac, invalid=0, overlaps=0")
    for lc in ["4", "9", "7", "13"]:
        s = sum(p["calc_acres_utm"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] == lc)
        print(f"  11-{lc}: {s:.3f} ac")


if __name__ == "__main__":
    main()
