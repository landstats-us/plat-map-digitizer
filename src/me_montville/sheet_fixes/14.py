"""Reproducible verification and fix script for Montville, ME Tax Map 14.

Fixes applied relative to 14.raw_polys.json:
1. Recover lot 14-2 (56.481 ac, rep ~(1336.6, 446.0)), which vectorize.py dropped
   because buffer(0) yielded a 2-part MultiPolygon (51 px speck + 737,112 px main
   body). Keep the main Polygon part.
2. Fill the unlabeled 'Cem.' box inside 14-6 (#24+#26) into 14-6's hole so no bogus
   hole/sliver remains (or rather 14-6 has holes=1 — fill the small Cem. hole inside
   14-6 cleanly; check hole count!).
3. Drop Bragdon Rd ribbon (buffer(0) MultiPolygon at ~(2896.9, 105.0)) and Isthmus Rd
   stream-crossing sliver (#25).
4. Assign 14-7-1 (108.413 ac + 13#4 19.191 = 127.604 vs 14-7-1 83.75 + 14-7-1-2 44.3
   = 128.05 ac, -0.3%; 14-7-1-2 split post-2021), 14-7-3 (hole inside 14-7-1),
   14-7-2, 14-1..14-6, and all cross-sheet partials (10-6 [#18+#23], 10-11, 10-13,
   13-2-1, 13-2-2-1, 13-3-1-1, 13-3-1-1-2 [#19+#21], 15-1, 15-7, 20-1, 20-3, 20-4,
   21-1).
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

SHEET = "14"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

ANCHORS = [
    (1485.0, 1375.0, "14", "6", "6", False, "304.257 ac vs 332.0 roll (-8.4%); Z-hook to 20-4 (same owner Martin)"),
    (3032.0, 1051.0, "14", "7-1", "7.1", True, "continues onto sheet 13 (#4); combined 127.604 vs 14-7-1 + post-2021 14-7-1-2 (128.05 ac)"),
    (1336.0, 446.0, "14", "2", "2", True, "recovered buffer(0) MultiPolygon main body; continues onto sheet 10 (#4,#24)"),
    (2012.0, 231.0, "14", "2", "p/o 2 (east of Halfmoon Stream)", True, "east of Halfmoon Stream south of Isthmus Rd"),
    (2344.0, 465.0, "14", "1", "1", True, "continues onto sheet 10 (#22); combined 36.051 vs 37.0 roll (-2.6%)"),
    (2927.0, 2178.0, "20", "1", "20-1", True, "cross-sheet partial"),
    (3362.0, 392.0, "13", "2-1", "13-2", True, "printed 13-2; not in 2026 roll, mapped to remainder 13-2-1"),
    (325.0, 436.0, "14", "3", "3", True, "continues onto sheet 10 (#31); 20.624 vs 55.0 roll (extends/survey diff)"),
    (151.0, 1346.0, "14", "4", "4", True, "17.379 ac vs 31.0 roll (extends west onto sheet 15?)"),
    (641.0, 545.0, "14", "5", "5", False, "16.241 ac vs 14.0 roll (+16.0%)"),
    (92.0, 392.0, "15", "1", "15-1", True, "cross-sheet partial"),
    (2010.0, 2293.0, "20", "4", "20-4", True, "cross-sheet partial; Z-hook to 14-6 (same owner Martin)"),
    (3266.0, 1502.0, "14", "7-3", "7.3", False, "7.533 ac vs 8.5 roll (-11.4%); island hole inside 14-7-1"),
    (2979.0, 476.0, "14", "7-2", "7.2", False, "4.325 ac vs 5.75 roll (-24.8%)"),
    (73.0, 1025.0, "15", "7", "15-7", True, "cross-sheet partial"),
    (3533.0, 2055.0, "13", "3-1-1", "13-3.1.1", True, "cross-sheet partial"),
    (2366.0, 2320.0, "20", "3", "20-3", True, "cross-sheet partial"),
    (2157.0, 47.0, "10", "11", "10-11", True, "cross-sheet partial"),
    (506.0, 86.0, "10", "13", "10-13", True, "printed 10-13; continues onto sheet 10 (#39); not in 2026 roll"),
    (2037.0, 46.0, "10", "6", "10-6", True, "cross-sheet partial"),
    (1986.0, 37.0, "10", "6", "p/o 10-6", True, "corner pinched by '10-6' text"),
    (3476.0, 2151.0, "13", "3-1-1-2", "13-3.1.1.2", True, "25'-wide ROW strip"),
    (3543.0, 1943.0, "13", "3-1-1-2", "13-3.1.1.2", True, "25'-wide ROW strip"),
    (20.0, 2354.0, "21", "1", "21-1", True, "cross-sheet partial"),
    (2927.0, 20.0, "13", "2-2-1", "13-2.2.1", True, "cross-sheet partial east of Bragdon Rd"),
]

DROP_ANCHORS = [
    (2896.9, 105.0, "Bragdon Rd ribbon (buffer(0) MultiPolygon)"),
    (2038.0, 90.0, "Isthmus Rd / stream crossing sliver"),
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
            M0 = cv2.moments(cnt)
            c0x = M0["m10"] / max(1.0, M0["m00"])
            c0y = M0["m01"] / max(1.0, M0["m00"])
            if 2270 <= c0x <= 2350 and 1910 <= c0y <= 1985:
                continue  # skip unlabeled Cem. box interior (merged into 14-6)
            approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
            if len(approx) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                ha = cv2.contourArea(contours[ch])
                # Skip tiny Cem. box hole inside 14-6 (kept as part of 14-6) while preserving 14-7-3 hole in 14-7-1
                M = cv2.moments(contours[ch])
                hcx = M["m10"] / max(1.0, M["m00"])
                hcy = M["m01"] / max(1.0, M["m00"])
                is_cem = (2270 <= hcx <= 2350 and 1910 <= hcy <= 1985)
                if ha >= MAX_HOLE_FILL_PX and not is_cem:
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
        # Draw polygon with holes properly using a temp mask so 14-7-3 is not over-tinted
        mask = np.zeros(overlay.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(mask, [hpts], 0)
            cv2.polylines(vis, [hpts], True, bcol, 2)
        overlay[mask > 0] = col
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
