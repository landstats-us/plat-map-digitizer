"""Reproducible verification and fix script for Montville, ME Tax Map 13.

Fixes applied relative to 13.raw_polys.json:
1. Recover lot 13-3 (0.745 ac vs 3.0 roll, rep ~(687.8, 1815.0)), which vectorize.py
   dropped because buffer(0) yielded a 2-part MultiPolygon (8 px speck + 9,728 px
   main body). Keep the main Polygon part.
2. Assign Frye Mountain State Game Management Area (#0 434.772 ac and #8 4.787 ac)
   to owner_sheet='13', lot_canon='99' (State of Maine IF&W, 2,725.0 ac across town).
3. Assign 13-4 (#1, 58.010 ac vs 65.0 roll, Maine IF&W).
4. Assign parcel-hooked 3.1.1 pieces (#3, #5, #9 -> 13-3-1-1, total 48.854 ac vs
   54.0 roll), parcel-hooked 3.1.2 pieces (#14, #17 -> 13-3-1-2, total 3.417 ac vs
   4.0 roll), stream-split 13-11 corner (#31 -> 13-11), 25'-wide ROW 13-3-1-1-2
   (#24), and cross-sheet partials (9-7, 9-8 [#25+#32], 9-11, 14-7-1, 19-1, 19-2,
   19-3, 20-1).
5. Drop road ribbons (N. Mtn. Valley Hwy. / Walker Ridge / Berry Rd / Bean Rd)
   and Bartlett Stream 25'-wide water ribbon (#26, #27, #30).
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

SHEET = "13"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

ANCHORS = [
    (2168.0, 1156.0, "13", "99", "Frye Mountain State Game Management Area", True, "State of Maine IF&W (2,725 ac across town); dashed Walker Ridge Rd crosses area"),
    (556.0, 234.0, "13", "99", "Frye Mt. State Game Mgt. Area", True, "west of N. Mtn. Valley Hwy., joins 09 'State' across seam"),
    (1522.0, 1807.0, "13", "4", "4", False, "Maine IF&W; 58.010 ac vs 65.0 roll (-10.8%)"),
    (272.0, 604.0, "13", "2-1", "2.1", True, "adjoins 09#7, 10#14, 14#4 (all printed 13-2)"),
    (268.0, 1719.0, "13", "3-1-1", "p/o 3.1.1", True, "west of Bartlett Stream, tied by parcel hook to 3.1.1"),
    (697.0, 1431.0, "13", "3-1-1", "3.1.1", True, "east of Bartlett Stream, west of N. Mtn. Valley Hwy."),
    (566.0, 1910.0, "13", "3-1-1", "p/o 3.1.1", True, "tied across streams to 3.1.1 by two vertical parcel hooks"),
    (215.0, 1288.0, "14", "7-1", "14-7.1", True, "cross-sheet partial (combined 14-7-1 + 14-7-1-2 = 127.6 vs 128.05 ac)"),
    (1280.0, 2171.0, "13", "5", "5", False, "10.180 ac vs 14.0 roll (-27.3%)"),
    (1560.0, 2287.0, "19", "1", "19-1", True, "cross-sheet partial"),
    (529.0, 420.0, "13", "1", "1", False, "2.807 ac vs 3.0 roll (-6.4%)"),
    (1004.0, 2245.0, "19", "2", "19-2", True, "cross-sheet partial"),
    (873.0, 2211.0, "13", "6", "6", False, "2.107 ac vs 2.85 roll (-26.1%; 13-6-1 1.0 ac post-2021 split not drawn separately)"),
    (660.0, 2156.0, "13", "3-1-2", "3.1.2", True, "east of stream, tied by parcel hook to west part"),
    (581.0, 2238.0, "13", "3-1-2", "p/o 3.1.2", True, "west of stream, tied by parcel hook to 3.1.2"),
    (800.0, 1846.0, "13", "11", "11", True, "1.777 ac (+#31 0.108 = 1.885 ac vs 4.0 roll, -52.9%)"),
    (870.0, 1713.0, "13", "11", "p/o 11", True, "NE corner of 13-11 cut by stream curve"),
    (892.0, 1933.0, "13", "9", "9", False, "1.640 ac vs 2.0 roll (-18.0%)"),
    (781.0, 2029.0, "13", "10", "10", False, "1.586 ac vs 2.0 roll (-20.7%)"),
    (896.0, 2080.0, "13", "12", "12", False, "1.096 ac vs 1.5 roll (-26.9%)"),
    (789.0, 2171.0, "13", "7", "7", False, "0.752 ac vs 1.0 roll (-24.8%)"),
    (687.0, 1815.0, "13", "3", "3", False, "recovered buffer(0) MultiPolygon main body; 0.745 ac vs 3.0 roll (-75.2%)"),
    (567.0, 63.0, "09", "7", "9-7", True, "cross-sheet partial"),
    (47.0, 2349.0, "20", "1", "20-1", True, "cross-sheet partial"),
    (636.0, 95.0, "13", "8", "8", False, "0.545 ac vs 1.0 roll (-45.5%)"),
    (183.0, 1624.0, "13", "3-1-1-2", "3.1.1.2", True, "25'-wide ROW strip; continues onto sheet 14 (#19,#21)"),
    (706.0, 150.0, "09", "8", "9-8", True, "cross-sheet partial"),
    (735.0, 19.0, "09", "8", "p/o 9-8", True, "top of 9-8 separated by '9-8' text"),
    (627.0, 55.0, "09", "11", "9-11", True, "cross-sheet partial"),
    (661.0, 2347.0, "19", "3", "19-3", True, "cross-sheet partial"),
]

DROP_ANCHORS = [
    (733.0, 1199.0, "N. Mtn. Valley Hwy. / Walker Ridge / Berry / Bean Rd ribbon"),
    (704.9, 2348.5, "Bean Road south ribbon (buffer(0) MultiPolygon)"),
    (483.0, 1856.0, "Bartlett Stream 25'-wide ribbon"),
    (533.0, 2206.0, "Bartlett Stream 25'-wide ribbon"),
    (53.0, 2305.0, "Bartlett Stream 25'-wide ribbon"),
    (1107.0, 2363.0, "Berry Rd. text sliver"),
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
        if p["owner_sheet"] == "13" and p["lot_canon"] == "99":
            col = (235, 220, 170)
            bcol = (180, 80, 0)
        elif p["owner_sheet"] == SHEET:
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
        tcol = (140, 50, 0) if (p["owner_sheet"] == "13" and p["lot_canon"] == "99") else ((0, 70, 0) if p["owner_sheet"] == SHEET else (0, 50, 150))
        cv2.putText(blended, tag, (max(4, cx - 34), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 34), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tcol, 1, cv2.LINE_AA)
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


if __name__ == "__main__":
    main()
