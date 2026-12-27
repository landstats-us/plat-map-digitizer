"""Reproducible verification and fix script for Montville, ME Tax Map 09.

Fixes applied relative to 09.raw_polys.json:
1. Recover lot 9-10-2 (2.866 ac, rep ~(519.6, 904.0)), which vectorize.py dropped
   because buffer(0) yielded a 3-part MultiPolygon (two tiny specks + 37,410 px main
   body). Keep the main Polygon part. (Dimensions 235.7'+437.2', 266.9', 675.6',
   1305.9' match ~2.87 ac on the 2021 map vs 8.96 ac in the 2026 tax roll.)
2. Reconstruct lot 9-5-1-1-1 (printed '5.1.1.1', raw #27 was only a 0.074-ac corner
   sliver because heavy printed text broke the small interior): fill its exact
   7-vertex boundary verified against the 6x scan grid [(664,1756), (724,1704),
   (729,1714), (734,1726), (735,1736), (731,1745), (702,1781)] white with a 2-px
   black border so vectorization extracts it cleanly without overlaps.
3. Keep #22 (0.629 ac, lot 9-6, falsely flagged likely_road=True due to narrow
   triangular shape along Bragdon Rd).
4. Assign Frye Mountain State Game Management Area (#0, 432.187 ac) and 'State'
   (#24, 0.497 ac, adjoining 13#8 across south seam) to owner_sheet='13',
   lot_canon='99' (State of Maine IF&W, 2,725.0 ac across town).
5. Assign all cross-sheet partials (6-21, 6-21-1, 6-22-1, 6-22-2, 6-23, 10-1,
   10-2, 13-2-1 [printed '13-2']).
6. Drop N. Mtn. Valley Hwy. ribbon (#11), Bragdon Rd ribbon (#23), and tiny
   bottom-edge text sliver (buffer(0) MultiPolygon at ~(142, 2392.5)).
Note: 9-5-1-1-1ON is a building-only account on 9-5-1-1-1 (1596 N Mtn Valley Hwy).
      9-10-1 (3.1 ac, 1665 N Mtn Valley Hwy) is not separately drawn on the 2021 map;
      printed '10-1' (#18, 2.625 ac) connects directly across seam to 10#9 ('10-1',
      22.255 ac, Piotti & Redwine).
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

SHEET = "09"
INK_THRESH = 222
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Exact ink-line outer boundary of lot 9-5-1-1-1 (verified against 6x pixel grid)
LOT_5111_PTS = np.array(
    [[664, 1756], [724, 1704], [729, 1714], [734, 1726], [735, 1736], [731, 1745], [702, 1781]],
    dtype=np.int32,
)

ANCHORS = [
    (2351.0, 1201.0, "13", "99", "Frye Mountain State Game Management Area", True, "State of Maine IF&W (2,725 ac across town); dashed Narrow Gauge Rd crosses/borders"),
    (388.0, 2314.0, "13", "99", "State", True, "adjoins 13#8 (Frye Mt. State Game Mgt. Area) across south seam"),
    (986.0, 615.0, "09", "1", "1", False, "60.788 ac vs 47.0 roll (+29.3%; combined 9-1 + 9-10-2 = 63.65 vs 55.96 ac, +13.8%)"),
    (519.0, 904.0, "09", "10-2", "10.2", False, "recovered buffer(0) MultiPolygon main body; 2.866 ac matches printed dims vs 8.96 roll (-68.0%)"),
    (255.0, 1476.0, "09", "5-1-2-1", "5.1.2.1", True, "continues onto sheet 10 (#19); combined 30.785 vs 47.0 roll (-34.5%)"),
    (1439.0, 301.0, "06", "22-1", "6-22.1", True, "cross-sheet partial (15.389 vs 14.9 roll, +3.3%)"),
    (1783.0, 175.0, "06", "22-2", "6-22.2", True, "cross-sheet partial"),
    (178.0, 225.0, "06", "21", "6-21", True, "cross-sheet partial"),
    (720.0, 1263.0, "09", "9", "9", False, "10.010 ac vs 2.33 roll (+329.6%; dashed Narrow Gauge Rd crosses parcel, no solid split line)"),
    (125.0, 2112.0, "13", "2-1", "13-2", True, "printed 13-2; not in 2026 roll, adjoins 10#14, 14#4, 13#2 (mapped to remainder 13-2-1)"),
    (348.0, 410.0, "06", "21-1", "6-21.1", False, "8.883 ac vs 10.0 roll (-11.2%)"),
    (588.0, 2091.0, "09", "7", "7", True, "continues onto sheet 13 (#21); combined 8.122 vs 9.3 roll (-12.7%)"),
    (814.0, 2026.0, "09", "8", "8", True, "continues onto sheet 13 (#25,#32); combined 7.424 vs 6.49 roll (+14.4%)"),
    (571.0, 1686.0, "09", "5-1-2-2", "5.1.2.2", False, "5.817 ac vs 7.0 roll (-16.9%)"),
    (176.0, 657.0, "09", "3", "3", True, "continues onto sheet 10 (#34); combined 5.226 vs 3.0 roll (+74.2%)"),
    (306.0, 971.0, "09", "4", "4", False, "4.407 ac vs 3.0 roll (+46.9%)"),
    (58.0, 1091.0, "10", "2", "10-2", True, "cross-sheet partial"),
    (271.0, 1990.0, "09", "12", "12", False, "3.135 ac vs 5.0 roll (-37.3%)"),
    (82.0, 125.0, "06", "23", "6-23", True, "cross-sheet partial"),
    (52.0, 692.0, "10", "1", "10-1", True, "cross-sheet partial adjoining 10#9 ('10-1') across seam"),
    (629.0, 1815.0, "09", "5-1-1", "5.1.1", False, "1.731 ac vs 2.0 roll (-13.5%)"),
    (63.0, 1746.0, "09", "5-2", "5.2", True, "Town of Montville; continues onto sheet 10 (#33,#38); combined 1.407 vs 1.0 roll"),
    (438.0, 2015.0, "09", "14", "14", False, "1.154 ac vs 1.0 roll (+15.4%)"),
    (161.0, 1959.0, "09", "6", "6", False, "0.629 ac vs 1.0 roll (-37.1%); flagged likely_road=True falsely in raw_polys"),
    (669.0, 2272.0, "09", "11", "11", True, "continues onto sheet 13 (#23/#28); combined 1.087 vs 2.75 roll"),
    (71.0, 1910.0, "09", "15", "15", False, "0.127 ac vs 0.2 roll (-36.5%)"),
    (705.0, 1740.0, "09", "5-1-1-1", "5.1.1.1", False, "reconstructed from 7-vertex ink boundary (text broke raw #27 to 0.074 ac); ~0.16-0.21 ac vs 1.0 roll; sub-acct 9-5-1-1-1ON"),
]

DROP_ANCHORS = [
    (587.0, 1324.0, "North Mountain Valley Highway ribbon"),
    (262.0, 2108.0, "Bragdon Road ribbon"),
    (142.0, 2392.5, "bottom-edge sliver (buffer(0) MultiPolygon)"),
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

    # Fix 2: fill interior of 5.1.1.1 white and stroke its exact outer ink border black
    cv2.fillPoly(ink, [LOT_5111_PTS], 0)
    cv2.polylines(ink, [LOT_5111_PTS], True, 1, thickness=2)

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
            # Fix 1: keep largest valid Polygon part when buffer(0) yields MultiPolygon (recovers lot 9-10-2!)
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
        tag = f"{p['owner_sheet']}-{p['lot_canon']} ({p['calc_acres_utm']:.2f})" if p["calc_acres_utm"] < 1 else f"{p['owner_sheet']}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        tcol = (140, 50, 0) if (p["owner_sheet"] == "13" and p["lot_canon"] == "99") else ((0, 70, 0) if p["owner_sheet"] == SHEET else (0, 50, 150))
        cv2.putText(blended, tag, (max(4, cx - 34), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 34), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.37, tcol, 1, cv2.LINE_AA)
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
    for lc in ["10-2", "5-1-1-1", "5-1-1", "9"]:
        s = sum(p["calc_acres_utm"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] == lc)
        print(f"  09-{lc}: {s:.3f} ac")


if __name__ == "__main__":
    main()
