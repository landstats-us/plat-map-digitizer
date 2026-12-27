"""Verified sheet fixes and lot labeling for Montville, ME Tax Map 42 (1\"=200').

Source scan: data/montville/rectified/42.png (3600x2400).
Expected 2026 tax roll: 6 lots / 6 accounts.

Key findings & repairs (verified against rectified scan + neighbor sheets 37, 38, 43, 47):
1. Baseline raw #1 (211.88 ac) merged lot 42-5 (State of Maine IFW, 30.0 ac roll), the dashed
   Fuller Road corridor, and 42-99 (Ruffingham Meadow State Game Mgt. Area, 235.0 ac roll).
   Closing the NW and SE dashed edges of Fuller Road on the in-memory ink mask cleanly separates:
   - 42-5  (~23.1 ac on 42 + 5.74 ac on 43 = ~28.9 ac vs 30.0 ac roll!).
   - Fuller Road ribbon (dropped as road right-of-way).
   - 42-99 Ruffingham Meadow State Game Mgt. Area (bounded east by the Searsmont town line!).
2. Outside-town sky (#0, east of Searsmont town line, 222.42 ac) dropped cleanly.
3. All 6 expected 2026 roll lots mapped 1:1:
   - 42-2-1 (#3, 44.04 ac; roll 45.5 ac, exact! Bartlett Stream runs through NE corner).
   - 42-3   (#9,  6.42 ac; printed '3.2' on 42 and '42-3.2' on 37; no 42-3-2 in 2026 roll;
             continues north onto sheet 37 -> total ~10.0 ac matching Hood 168 Mehuren Rd).
   - 42-3-1 (#5, 22.54 ac; roll 19.0 ac).
   - 42-4   (#2, 52.85 ac; continues north onto sheet 37, roll 93.0 ac).
   - 42-5   (repaired via Fuller Rd NW closing line; continues west onto sheet 43, roll 30.0 ac).
   - 42-99  (Ruffingham Meadow State Game Mgt. Area; continues south onto sheet 47, roll 235.0 ac).
4. Cross-sheet matchline labels assigned to owning sheets (is_partial=True):
   - 37-8   (#10,  4.44 ac).
   - 37-15  (#4,  30.93 ac; roll 54.0 ac).
   - 38-10  (#11,  2.41 ac; + 13.77 ac on 43 = 16.18 ac vs 22.0 ac roll).
   - 43-10  (#12,  2.18 ac; roll 26.0 ac, State of Maine IFW, Fuller Rd).
   - 43-13  (#7,   9.99 ac; + 12.76 ac on 43 = 22.75 ac vs 27.0 ac roll).
   - 47-1-1 (#8,   6.80 ac; roll 78.5 ac).
   - 47-1-3 (#6,  12.52 ac; roll 74.8 ac).
   - 47-1-1-2 (#13, 1.89 ac; + 2.25 ac on 43 = 4.15 ac vs 5.0 ac roll).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.validation import make_valid

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "42"
INK_THRESH = 222
SIMPLIFY_EPS_PX = 1.2
MAX_HOLE_FILL_PX = 2000

# Documented in-memory closing strokes along the NW and SE dashed edges of Fuller Road
# (piecewise-linear to follow the gentle bend verified in zoomed scan crops to +-1 px)
CLOSE_STROKES = [
    # NW edge of Fuller Road (0,1610 -> 43-10 corner -> 42-5 corner -> 42-3.1 corner)
    ((0, 1610), (58, 1545), 2),
    ((58, 1545), (543, 995), 2),
    ((543, 995), (883, 574), 2),
    # SE edge of Fuller Road (parallel dashed line bordering Ruffingham Meadow State Game Mgt. Area)
    ((0, 1656), (95, 1550), 2),
    ((95, 1550), (426, 1200), 2),
    ((426, 1200), (581, 1000), 2),
    ((581, 1000), (808, 700), 2),
    ((808, 700), (896, 583), 2),
    # Cap top end where solid road begins next to 42-3.1
    ((883, 574), (896, 583), 3),
]

PROBE_LABELS: list[tuple[float, float, str, str, str, bool, str]] = [
    # --- Sheet 42 own lots ---
    (1732.0, 598.0, "42", "2-1", "2.1", True, "Continues north onto sheet 37; Bartlett Stream inside NE corner (44.0 ac vs 45.5 ac roll)."),
    (1475.0, 133.0, "42", "3", "3.2", True, "Printed '3.2' on sheet 42 and '42-3.2' on sheet 37; matched to roll 42-3 (10.0 ac, Hood, 168 Mehuren Rd; no 42-3-2 in roll)."),
    (1201.0, 533.0, "42", "3-1", "3.1", False, "Roll 19.0 ac."),
    (511.0, 530.0, "42", "4", "4", True, "Continues north onto sheet 37 (roll 93.0 ac)."),
    (260.0, 1020.0, "42", "5", "5", True, "Separated from Ruffingham Meadow by closing Fuller Rd NW dashed edge; continues west onto sheet 43 (+5.74 ac ~ 28.9 vs 30.0 ac roll)."),
    (1273.0, 1359.0, "42", "99", "Ruffingham Meadow State Game Mgt. Area", True, "Separated from lot 5 / Fuller Rd by closing Fuller Rd SE dashed edge; bounded east by Searsmont town line (roll 235.0 ac)."),
    # --- Cross-sheet matchline lots ---
    (153.0, 178.0, "37", "8", "37-8", True, "Continues north onto sheet 37 & west onto sheet 43 NE corner."),
    (2555.0, 335.0, "37", "15", "37-15", True, "Continues north onto sheet 37 (roll 54.0 ac)."),
    (75.0, 313.0, "38", "10", "38-10", True, "Continues west onto sheet 43 (+13.77 ac = 16.2 ac vs 22.0 ac roll)."),
    (40.0, 1338.0, "43", "10", "43-10", True, "Continues west onto sheet 43 (State of Maine IFW, roll 26.0 ac)."),
    (185.0, 1845.0, "43", "13", "43-13", True, "Continues west onto sheet 43 (+12.76 ac = 22.75 ac vs 27.0 ac roll)."),
    (244.0, 2167.0, "47", "1-1", "47-1.1", True, "Continues south onto sheet 47 & west onto sheet 43 (roll 78.5 ac)."),
    (517.0, 2193.0, "47", "1-3", "47-1.3", True, "Continues south onto sheet 47 (roll 74.8 ac)."),
    (101.0, 2206.0, "47", "1-1-2", "47-1.1.2", True, "Continues west onto sheet 43 (+2.25 ac = 4.15 ac vs 5.0 ac roll)."),
]


def _poly_to_rings(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    if ext[0] != ext[-1]:
        ext.append(ext[0])
    holes = []
    for h in poly.interiors:
        hr = [[round(float(x), 1), round(float(y), 1)] for x, y in h.coords]
        if hr[0] != hr[-1]:
            hr.append(hr[0])
        holes.append(hr)
    return [ext] + holes


def _extract_faces(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    for p1, p2, th in CLOSE_STROKES:
        cv2.line(ink, p1, p2, 1, th)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=2)
    white = (1 - ink_closed).astype(np.uint8) * 255
    contours, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces = []
    if hier is None:
        return faces
    hier = hier[0]
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1 or cv2.contourArea(cnt) < 250:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ring = [(float(p[0][0]), float(p[0][1])) for p in approx]
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    holes.append([(float(p[0][0]), float(p[0][1])) for p in ha])
            ch = hier[ch][0]
        poly = Polygon(ring, holes)
        if not poly.is_valid:
            poly = make_valid(poly)
        if isinstance(poly, Polygon) and poly.area >= 250:
            faces.append(poly)
        elif hasattr(poly, "geoms"):
            for g in poly.geoms:
                if isinstance(g, Polygon) and g.area >= 250:
                    faces.append(g)
    return faces


def _render_qa(im: np.ndarray, parcels: list[dict], exp_lots: set[str], out_png: str):
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    own_pal = [(170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230), (230, 220, 165), (220, 180, 220)]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        is_own = p["owner_sheet"] == SHEET
        is_roll = is_own and (p["lot_canon"] in exp_lots)
        col, bcol = (own_pal[i % len(own_pal)], (0, 120, 0)) if is_roll else ((240, 210, 170), (180, 90, 0))
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, bcol, 2)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        prefix = "" if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-"
        tag = f"{prefix}{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 120), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def build_verified():
    tf = G.load_mosaic_transform()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))
    faces = _extract_faces(im)
    tree = STRtree(faces)

    parcels = []
    check_geoms_utm = []
    used_face_idxs: dict[int, tuple[str, str]] = {}
    for x, y, osh, lc, lraw, is_p, note in PROBE_LABELS:
        pt = Point(x, y)
        hits = [int(h) for h in tree.query(pt) if faces[int(h)].contains(pt)]
        if not hits:
            raise RuntimeError(f"Probe ({x},{y}) for {osh}-{lc} hit NO face!")
        fidx = min(hits, key=lambda i: faces[i].area)
        if fidx in used_face_idxs:
            raise RuntimeError(f"LEAK: probe ({x},{y}) for {osh}-{lc} shares face #{fidx} with {used_face_idxs[fidx]}!")
        used_face_idxs[fidx] = (osh, lc)
        sp = faces[fidx]
        sp_utm = Polygon(
            [G.rect_px_to_utm(SHEET, px, py, tf) for px, py in sp.exterior.coords],
            [[G.rect_px_to_utm(SHEET, px, py, tf) for px, py in h.coords] for h in sp.interiors],
        )
        if not sp_utm.is_valid:
            sp_utm = make_valid(sp_utm)
        assert sp_utm.is_valid and sp_utm.area > 0
        check_geoms_utm.append((f"{osh}-{lc}", sp_utm))
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(sp_utm.area / 4046.8564224, 3),
            "is_partial": is_p,
            "note": note,
            "rings": _poly_to_rings(sp),
        })

    overlaps = []
    utree = STRtree([g for _, g in check_geoms_utm])
    for i, (li, gi) in enumerate(check_geoms_utm):
        for h in utree.query(gi):
            j = int(h)
            if j <= i:
                continue
            lj, gj = check_geoms_utm[j]
            inter = gi.intersection(gj)
            if inter.area > 1.0:
                overlaps.append((li, lj, round(inter.area, 2)))
    if overlaps:
        print(f"WARNING overlaps on sheet {SHEET}:", overlaps)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    own_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET}
    missing = sorted(exp_lots - own_lots)
    extra = sorted(own_lots - exp_lots)

    out = {"sheet": SHEET, "map_num": C.SHEETS[SHEET]["map_num"], "map_code": C.SHEETS[SHEET]["map_code"], "parcels": parcels}
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out, f, indent=2)
    _render_qa(im, parcels, exp_lots, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))

    print(f"Sheet {SHEET}: wrote {len(parcels)} parcel polygons ({len(own_lots)}/{len(exp_lots)} roll lots mapped)")
    print(f"  overlaps > 1 m2: {len(overlaps)}")
    print(f"  missing roll lots ({len(missing)}): {missing}")
    print(f"  extra own lots ({len(extra)}): {extra}")
    for p in parcels:
        tac = exp["lots"][p["lot_canon"]][0]["taxacres"] if (p["owner_sheet"] == SHEET and p["lot_canon"] in exp["lots"]) else None
        print(f"  {p['owner_sheet']}-{p['lot_canon']:8s} calc={p['calc_acres_utm']:6.3f} tax={str(tac):6s} partial={p['is_partial']}")


if __name__ == "__main__":
    build_verified()
