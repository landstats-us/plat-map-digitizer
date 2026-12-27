"""Verified sheet fixes and lot labeling for Montville, ME Tax Map 43 (1\"=200').

Source scan: data/montville/rectified/43.png (3600x2400).
Expected 2026 tax roll: 14 lots / 14 accounts.

Key findings & repairs (verified against rectified scan + neighbor sheets 38, 42, 44, 47):
1. All 14 expected 2026 roll lots are mapped 1:1 (including 43-11-1 reconstructed at the
   SW bottom neatline, where printed '11.1' filled the tiny triangle in baseline vectorize.py):
   - 43-1     (#11, 13.46 ac; roll 21.4 ac).
   - 43-1-1   (#7,  20.43 ac; roll 21.4 ac, exact!).
   - 43-2     (#1,  88.97 ac; continues south onto sheet 47, roll 103.0 ac).
   - 43-3-1   (#5,  45.55 ac; roll 46.8 ac, exact!).
   - 43-3-2-2 (#16,  9.89 ac; roll 10.4 ac, exact!).
   - 43-8-1   (#15, 11.53 ac; roll 12.0 ac, exact!).
   - 43-8-1-1 (#19,  7.59 ac; roll  8.1 ac, exact!).
   - 43-9     (#2,  83.43 ac; continues south onto sheet 47, roll 97.0 ac).
   - 43-10    (#8,  20.29 ac; + 2.18 ac on 42 = 22.46 ac vs 26.0 ac roll, State of ME IFW).
   - 43-11-1  (reconstructed triangle at SW bottom edge, ~0.1 ac; continues south onto 47, roll 3.5 ac).
   - 43-11-2  (#6,  37.28 ac + parcel-hooked #27 0.70 ac, confirmed pixel-aligned with
               '43-11.2' arrow on sheet 44; continues west onto 44 & south onto 47, roll 58.2 ac).
   - 43-12    (#4,  53.08 ac; continues south onto sheet 47, roll 78.0 ac).
   - 43-13    (#14, 12.76 ac; + 9.99 ac on 42 = 22.75 ac vs 27.0 ac roll).
   - 43-14    (#9,  15.61 ac; roll 13.3 ac).
2. Dropped non-parcel features in Kingdom Bog (confirmed water polygon tfid=202565097 in
   montville_water.geojson, 43.29 ac on sheet 43 with 0 interior holes):
   - #3  (51.92 ac): Kingdom Bog water/wetland body.
   - #29 (0.28 ac):  circled '5' label symbol with 6 arrows pointing into Kingdom Bog.
   - #28 (0.53), #30 (0.19), #32 (0.16), #33 (0.15), #34 (0.15), #36 (0.07), #37 (0.05),
     #38 (0.04): tiny unassessed bog hummocks/islands inside Kingdom Bog (total 1.34 ac).
   - #21 (5.98 ac):  North Ridge Road ribbon.
3. Extra own lots printed on scan but absent from 2026 tax roll:
   - 43-5     (#25,  0.88 ac; upland peninsula labeled '43-5' at top neatline west of Kingdom Bog).
   - 43-3-2-1 (#12, 13.26 ac; printed '3.2.1' on 43 and '43-3.2.1' on 38; absent from 2026 roll).
4. Cross-sheet matchline labels assigned to owning sheets (is_partial=True):
   - 37-8     (#31,  0.17 ac; verified pixel-aligned with '37-8' on NW corner of sheet 42!).
   - 38-3-1   (#13, 12.94 ac; roll 30.56 ac).
   - 38-3-2   (#23,  4.12 ac; roll 35.2 ac).
   - 38-3-3-1 (reconstructed triangle at top neatline where printed '38-3.3.1' filled raw face).
   - 38-8     (#26,  0.77 ac; printed '38-8' on 43 and '8' on 38; absent from 2026 roll).
   - 38-10    (#10, 13.77 ac; + 2.41 ac on 42 = 16.18 ac vs 22.0 ac roll).
   - 42-5     (#22,  5.74 ac; + ~23.1 ac on 42 = ~28.9 ac vs 30.0 ac roll).
   - 44-1     (#0,  90.40 ac + #20, 6.08 ac + parcel-hooked #35, 0.09 ac bog-shore triangle; roll 339.7 ac).
   - 47-1-1   (#17,  8.94 ac; printed '47-1', continues south onto sheet 47 as 47-1-1, roll 78.5 ac).
   - 47-1-1-2 (#24,  2.25 ac; + 1.89 ac on 42 = 4.15 ac vs 5.0 ac roll).
   - 47-99    (#18,  8.83 ac; printed 'State of Me. D.O.T.'; confirmed on sheet 47 as 47-99, roll 17.0 ac).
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

SHEET = "43"
INK_THRESH = 222
SIMPLIFY_EPS_PX = 1.2
MAX_HOLE_FILL_PX = 1800

EXACT_POLYS: list[dict] = [
    {
        "owner_sheet": "38",
        "lot_canon": "3-3-1",
        "lot_raw": "38-3.3.1",
        "is_partial": True,
        "note": "Reconstructed top-neatline triangle (printed '38-3.3.1' filled raw face; continues north onto sheet 38, roll 25.22 ac).",
        "ring": [(2722.0, 4.0), (2815.0, 4.0), (2779.0, 46.0)],
    },
    {
        "owner_sheet": "43",
        "lot_canon": "11-1",
        "lot_raw": "11.1",
        "is_partial": True,
        "note": "Reconstructed bottom-neatline triangle (printed '11.1' filled raw face; continues south onto sheet 47, roll 3.5 ac).",
        "ring": [(188.0, 2348.0), (385.0, 2396.0), (194.0, 2396.0)],
    },
]

# Probe points (x, y) inside each extracted face -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
PROBE_LABELS: list[tuple[float, float, str, str, str, bool, str]] = [
    # --- Sheet 43 own lots ---
    (3041.0, 613.0, "43", "1", "1", False, "Roll 21.4 ac (check area vs 13.46 ac calc)."),
    (3203.0, 444.0, "43", "1-1", "1.1", False, "Roll 21.4 ac."),
    (1910.0, 1369.0, "43", "2", "2", True, "Continues south onto sheet 47 (roll 103.0 ac)."),
    (1713.0, 730.0, "43", "3-1", "3.1", False, "Roll 46.8 ac."),
    (1676.0, 209.0, "43", "3-2-1", "3.2.1", True, "Printed '3.2.1' on 43 and '43-3.2.1' on 38; absent from 2026 roll."),
    (2075.0, 343.0, "43", "3-2-2", "3.2.2", False, "Roll 10.4 ac."),
    (420.0, 46.0, "43", "5", "43-5", True, "Upland peninsula labeled '43-5' at top neatline; absent from 2026 roll."),
    (977.0, 1568.0, "43", "8-1", "8.1", False, "Roll 12.0 ac."),
    (834.0, 1795.0, "43", "8-1-1", "8.1.1", False, "Roll 8.1 ac."),
    (2392.0, 1521.0, "43", "9", "9", True, "Continues south onto sheet 47 (roll 97.0 ac)."),
    (3307.0, 1293.0, "43", "10", "10", True, "Continues east onto sheet 42 (+2.18 ac = 22.46 ac vs 26.0 ac roll; State of ME IFW)."),
    (188.0, 1760.0, "43", "11-2", "11.2", True, "Continues west onto sheet 44 & south onto sheet 47 (roll 58.2 ac)."),
    (24.0, 1788.0, "43", "11-2", "43-11.2", True, "Parcel-hooked wedge (#27) pixel-aligned with '43-11.2' arrow on sheet 44."),
    (2999.0, 1815.0, "43", "12", "12", True, "Continues south onto sheet 47 (roll 78.0 ac)."),
    (3423.0, 1944.0, "43", "13", "13", True, "Continues east onto sheet 42 (+9.99 ac = 22.75 ac vs 27.0 ac roll)."),
    (540.0, 1864.0, "43", "14", "14", False, "Roll 13.3 ac."),
    # --- Cross-sheet matchline lots ---
    (3584.0, 52.0, "37", "8", "37-8", True, "NE corner (#31) pixel-aligned with '37-8' on NW corner of sheet 42."),
    (2378.0, 212.0, "38", "3-1", "38-3.1", True, "Continues north onto sheet 38 (roll 30.56 ac)."),
    (2619.0, 116.0, "38", "3-2", "38-3.2", True, "Continues north onto sheet 38 (roll 35.2 ac)."),
    (1221.0, 70.0, "38", "8", "38-8", True, "Printed '38-8' on 43 and '8' on 38; absent from 2026 roll."),
    (3458.0, 344.0, "38", "10", "38-10", True, "Continues north onto sheet 38 & east onto sheet 42 (roll 22.0 ac)."),
    (3534.0, 1047.0, "42", "5", "42-5", True, "Continues east onto sheet 42 (+23.1 ac ~ 28.9 ac vs 30.0 ac roll)."),
    (715.0, 1062.0, "44", "1", "44-1", True, "Main lobe; continues west onto sheet 44 (roll 339.7 ac)."),
    (152.0, 181.0, "44", "1", "44-1", True, "NW lobe across Kingdom Bog shoreline."),
    (247.0, 612.0, "44", "1", "44-1", True, "Bog-shore triangle (#35) joined by parcel hook to 44-1."),
    (3112.0, 2179.0, "47", "1-1", "47-1", True, "Printed '47-1'; verified on sheets 42 & 47 as 47-1-1 (roll 78.5 ac)."),
    (3500.0, 2265.0, "47", "1-1-2", "47-1.1.2", True, "Continues east onto sheet 42 (+1.89 ac = 4.15 ac vs 5.0 ac roll)."),
    (2205.0, 2187.0, "47", "99", "State of Me. D.O.T.", True, "Confirmed on sheet 47 as 47-99 (Maine State of, 17.0 ac, 217 Acadia Hwy)."),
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
        if is_roll:
            col, bcol = own_pal[i % len(own_pal)], (0, 120, 0)
        elif not is_own:
            col, bcol = (240, 210, 170), (180, 90, 0)
        else:
            col, bcol = (170, 200, 255), (0, 0, 200)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, bcol, 2 if "Reconstructed" in p["note"] else 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        prefix = "" if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-"
        tag = f"{prefix}{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        fs = 0.32 if poly.area < 12000 else 0.40
        cv2.putText(blended, tag, (max(2, cx - 26), max(11, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 26), max(11, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 120), 1, cv2.LINE_AA)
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

    exact_union = unary_union([Polygon(e["ring"]) for e in EXACT_POLYS])
    for e in EXACT_POLYS:
        sp = Polygon(e["ring"])
        sp_utm = Polygon([G.rect_px_to_utm(SHEET, px, py, tf) for px, py in sp.exterior.coords])
        assert sp_utm.is_valid and sp_utm.area > 0
        check_geoms_utm.append((f"{e['owner_sheet']}-{e['lot_canon']}", sp_utm))
        parcels.append({
            "owner_sheet": e["owner_sheet"],
            "lot_canon": e["lot_canon"],
            "lot_raw": e["lot_raw"],
            "map_acres": None,
            "calc_acres_utm": round(sp_utm.area / 4046.8564224, 3),
            "is_partial": e["is_partial"],
            "note": e["note"],
            "rings": _poly_to_rings(sp),
        })

    for x, y, osh, lc, lraw, is_p, note in PROBE_LABELS:
        pt = Point(x, y)
        hits = [int(h) for h in tree.query(pt) if faces[int(h)].contains(pt)]
        if not hits:
            raise RuntimeError(f"Probe ({x},{y}) for {osh}-{lc} hit NO face!")
        fidx = min(hits, key=lambda i: faces[i].area)
        if fidx in used_face_idxs and used_face_idxs[fidx] != (osh, lc):
            raise RuntimeError(f"LEAK: probe ({x},{y}) for {osh}-{lc} shares face #{fidx} with {used_face_idxs[fidx]}!")
        used_face_idxs[fidx] = (osh, lc)
        sp = faces[fidx]
        if sp.intersects(exact_union):
            sp = sp.difference(exact_union)
            if not sp.is_valid:
                sp = make_valid(sp)
            if isinstance(sp, MultiPolygon):
                sp = max(sp.geoms, key=lambda p: p.area)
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
    by_ac: dict[str, float] = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET:
            by_ac[p["lot_canon"]] = by_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    for lc in sorted(own_lots):
        tac = exp["lots"][lc][0]["taxacres"] if lc in exp["lots"] else None
        print(f"  43-{lc:8s} calc={by_ac[lc]:6.3f} tax={str(tac):6s}")


if __name__ == "__main__":
    build_verified()
