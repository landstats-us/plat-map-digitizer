"""Reproducible verification and fix script for Montville, ME Tax Map 10.

Fixes applied relative to 10.raw_polys.json:
1. Recover lot 10-5-2 (74.639 ac vs 75.0 roll, -0.5%), which vectorize.py dropped
   because buffer(0) yielded a 2-part MultiPolygon (65 px speck + 974,084 px main
   body). Keep the main Polygon part.
2. Drop top margin strip (#13, north of Montville town line neatline), road ribbons
   (Halldale Rd, North Mtn. Valley Hwy., Bragdon Rd), and tiny road-intersection
   sliver (rep ~(2926.7, 1991.5) near Taylor/Bragdon Rd).
3. Carefully assign Halfmoon Stream-split pieces (#18 -> 10-12; #28, #37, #40, #41 ->
   7-33-1-1; #30 -> 7-33-2-1), 10#5 -> 10-6 (matches 14#18 '10-6' across seam),
   10#24 -> 14-2 (south of 10-6/14-2 line across seam), and cross-sheet labels
   (9-2, 9-3, 9-5-1-2-1, 9-5-2, 7-31-2, 7-33-1-1, 7-33-2-1, 8-6, 11-13, 13-2-1,
   13-2-2, 13-2-2-1, 13-2-2-2, 14-1, 14-2, 14-3, 15-1, 10-13).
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

SHEET = "10"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

ANCHORS = [
    (758.0, 1208.0, "10", "6", "6", True, "continues onto sheet 11 (#21), 10 (#5), and sheet 14 (#18,#23)"),
    (1809.0, 1912.0, "10", "6", "p/o 6 (east of Halfmoon Stream)", True, "north of 10-6/14-2 line, connects to 14#18 '10-6' across seam"),
    (2660.0, 1192.0, "10", "4", "4", False, "66.536 ac vs 75.0 roll (-11.3%)"),
    (3198.0, 798.0, "10", "2", "2", True, "continues onto sheets 09 (#15) and 07 (#13)"),
    (2201.0, 1515.0, "10", "8", "8", False, "55.133 ac vs 50.0 roll (+10.3%)"),
    (997.0, 1997.0, "14", "2", "14-2", True, "cross-sheet partial"),
    (1797.0, 2257.0, "14", "2", "p/o 14-2", True, "south of 10-6/14-2 line along south seam adjoining 14-2"),
    (309.0, 2004.0, "11", "13", "11-13", True, "cross-sheet partial"),
    (2438.0, 536.0, "10", "3", "3", True, "continues onto sheet 07 (#33, #45)"),
    (288.0, 1398.0, "10", "7-1", "7.1", True, "continues onto sheet 11 (#9)"),
    (3361.0, 462.0, "10", "1", "1", True, "continues onto sheets 09 (#18) and 07 (#31)"),
    (1426.0, 371.0, "07", "33-2-1", "7-33.2.1", True, "cross-sheet partial"),
    (1744.0, 608.0, "07", "33-2-1", "p/o 7-33.2.1", True, "west of Halfmoon Stream inside 7-33-2-1"),
    (1732.0, 1164.0, "10", "12", "12", True, "east of Halfmoon Stream"),
    (1561.0, 1071.0, "10", "12", "p/o 12", True, "west of Halfmoon Stream (tied by parcel hooks)"),
    (2567.0, 2229.0, "10", "11", "11", True, "continues onto sheet 14 (#16)"),
    (3447.0, 2121.0, "13", "2-1", "13-2", True, "printed 13-2; not in 2026 roll, mapped to remainder 13-2-1"),
    (1721.0, 254.0, "07", "33-1-1", "7-33.1", True, "printed 7-33.1; not in 2026 roll, mapped to remainder 7-33-1-1"),
    (1962.0, 213.0, "07", "33-1-1", "p/o 7-33.1", True, "east of Halfmoon Stream inside 7-33-1-1"),
    (1873.0, 359.0, "07", "33-1-1", "p/o 7-33.1", True, "between 242' line and Halfmoon Stream"),
    (1835.0, 432.0, "07", "33-1-1", "p/o 7-33.1", True, "between 242' line and Halfmoon Stream"),
    (2081.0, 69.0, "07", "33-1-1", "p/o 7-33.1", True, "tiny corner north of Halfmoon Stream"),
    (3218.0, 1848.0, "13", "2-2", "2.2", False, "7.592 ac vs 20.0 roll (-62.0%; 13-2-2 includes area pre-2021 or survey change)"),
    (3229.0, 2047.0, "13", "2-2-2", "13-2.2.2", False, "7.039 ac vs 4.91 roll (+43.4%)"),
    (3535.0, 1581.0, "09", "5-1-2-1", "9-5.1.2", True, "printed 9-5.1.2; adjoins 09 5.1.2.1 across seam"),
    (3024.0, 2241.0, "13", "2-2-1", "13-2.2.1", True, "continues onto sheet 14 (#22)"),
    (161.0, 181.0, "10", "5-1", "5.1", True, "continues onto sheet 07 (#63); 2.423+0.5~2.92 vs 3.0 roll"),
    (2781.0, 2329.0, "14", "1", "14-1", True, "cross-sheet partial south of Isthmus Rd"),
    (119.0, 2325.0, "15", "1", "15-1", True, "cross-sheet partial"),
    (3568.0, 154.0, "09", "2", "9-2", True, "printed 9-2; continues onto sheet 07 (#55), not in 2026 roll"),
    (315.0, 2363.0, "14", "3", "14-3", True, "cross-sheet partial"),
    (16.0, 137.0, "08", "6", "8-6", True, "cross-sheet partial west of Halldale Rd"),
    (3580.0, 1769.0, "09", "5-2", "9-5.2", True, "arrow-split upper half of 9-5.2 corner"),
    (3578.0, 1829.0, "09", "5-2", "9-5.2", True, "arrow-split lower half of 9-5.2 corner"),
    (3562.0, 296.0, "09", "3", "9-3", True, "cross-sheet partial east of 9-3/10-1 line"),
    (3401.0, 69.0, "07", "31-2", "7-31", True, "printed 7-31; adjoins 07#38 (7-31-2) west of Hwy"),
    (408.0, 2380.0, "10", "13", "13", True, "printed 13 / 10-13 on sheet 14 (#17); not in 2026 roll"),
    (1090.0, 702.0, "10", "5-2", "5.2", False, "recovered buffer(0) MultiPolygon main body; 74.639 ac vs 75.0 roll (-0.5%)"),
]

DROP_ANCHORS = [
    (1799.0, 25.0, "top margin strip north of Montville town line neatline"),
    (2998.0, 2103.0, "Bragdon Road ribbon"),
    (3520.0, 156.0, "North Mtn. Valley Hwy. ribbon"),
    (3463.0, 113.0, "North Mtn. Valley Hwy. ribbon text sliver"),
    (34.0, 185.0, "Halldale Road ribbon"),
    (2926.7, 1991.5, "tiny Taylor/Bragdon Rd intersection sliver"),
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
