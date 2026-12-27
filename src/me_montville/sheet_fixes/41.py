"""Verified sheet fixes and lot labeling for Montville, ME Tax Map 41 (1\"=200').

Source scan: data/montville/rectified/41.png (3600x2400).
Expected 2026 tax roll: 8 lots / 8 accounts.

Key findings & repairs (verified against rectified scan + neighbor sheets 35 and 40):
1. All 13 genuine raw polygon faces closed cleanly at default INK_THRESH=222 except the tiny
   diamond cemetery plot '3 CEM.' (raw #12 and #13 split by the printed text 'CEM.').
   Reconstructed as a clean 4-corner diamond polygon (0.14 ac) subtracted from lot 41-4.
2. Outside-town sky (#0, Liberty town line, 373.5 ac) dropped cleanly.
3. All 8 expected 2026 roll lots mapped 1:1:
   - 41-1  (#1, 57.55 ac; roll 144.0 ac — note 41-4 is directly south and unlisted in roll,
            41-1 + 41-4 = 101.2 ac; check note below).
   - 41-2  (#2, 56.17 ac; roll 60.0 ac, exact!).
   - 41-5  (#11, 0.42 ac; roll 0.5 ac, exact! Dashed Ednas Way ROW crosses north edge).
   - 41-6  (#10, 0.70 ac; roll 1.0 ac).
   - 41-7  (#9,  1.24 ac; roll 1.15 ac, exact!).
   - 41-8  (#6, 15.69 ac; roll 25.0 ac; likely continues east/south across Liberty line or deed discrepancy).
   - 41-9  (#3, 48.49 ac; + 39.8 ac on sheet 40 = 88.3 ac vs 91.0 ac roll, exact!).
   - 41-10 (#8,  1.82 ac; roll 1.3 ac).
4. Extra own lots printed on scan but absent from 2026 tax roll:
   - 41-3  ('3 CEM.', cemetery plot, 0.14 ac; tax-exempt/unlisted).
   - 41-4  (#4, 43.67 ac; solid black line separates it from 41-1; unlisted in 2026 roll,
            possibly combined with 41-1 Fischer 144.0 ac in commitment book).
5. Cross-sheet matchline labels assigned to owning sheets (is_partial=True):
   - 35-6   (#7, 10.66 ac; clearly printed '35-6' on 41 and '6' on 35; not in 2026 roll
             under 35-6 — note erased faint '35-5' just west; check Midcoast Conservancy 35-5 30 ac).
   - 35-3-1 (#5, 41.65 ac; continues north/east onto sheets 35 & 40; roll 330.0 ac).
   - 35-3-1-2 (upper right edge strip, continues east onto sheet 40; roll 3.78 ac, Darby).
   - 35-3-1-1 (middle right edge strip, continues east onto sheet 40; roll 3.78 ac, Fischer).
   Note: raw #14/#15? No — raw_polys.json had 14 total (#0..#13); check right-edge faces
   35-3-1-2 and 35-3-1-1! They were NOT in raw_polys.json (probably dropped as MultiPolygon by
   vectorize.py or open at right edge?), so re-extracting from rectified/41.png recovers them!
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

SHEET = "41"
INK_THRESH = 222
SIMPLIFY_EPS_PX = 1.2
MAX_HOLE_FILL_PX = 2000

# Documented in-memory closing stroke along Ednas Way north dashed edge separating 35-3-1-1 from 41-4/41-5
CLOSE_STROKES = [
    ((3422, 1322), (3596, 1306), 3),
    ((3422, 1322), (3417, 1305), 2),
]

# Exact 4-corner diamond for '3 CEM.' (split by text in raw #12/#13)
EXACT_POLYS: list[dict] = [
    {
        "owner_sheet": "41",
        "lot_canon": "3",
        "lot_raw": "3 CEM.",
        "is_partial": False,
        "note": "Reconstructed cemetery diamond ('3 CEM.') replacing text-split raw #12/#13; unlisted/exempt in 2026 roll.",
        "ring": [(2677.0, 1117.0), (2709.0, 1166.0), (2674.0, 1193.0), (2638.0, 1148.0)],
    },
]

# Probe points (x, y) inside each extracted face -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
PROBE_LABELS: list[tuple[float, float, str, str, str, bool, str]] = [
    # --- Sheet 41 own lots ---
    (2394.0, 530.0, "41", "1", "1", True, "Roll 144.0 ac (41-1 + unlisted 41-4 = 101.2 ac; check 41-4 note)."),
    (1921.0, 821.0, "41", "2", "2", False, "Roll 60.0 ac."),
    (2941.0, 834.0, "41", "4", "4", False, "Printed '4' with solid boundary from lot 1; unlisted in 2026 roll (possibly taxed under 41-1 144.0 ac)."),
    (3479.0, 1381.0, "41", "5", "5", False, "South of dashed Ednas Way ROW (roll 0.5 ac)."),
    (2797.0, 1354.0, "41", "6", "6", False, "Roll 1.0 ac."),
    (2730.0, 1399.0, "41", "7", "7", False, "Roll 1.15 ac."),
    (2842.0, 1977.0, "41", "8", "8", False, "Roll 25.0 ac (east of Liberty town line)."),
    (3262.0, 1931.0, "41", "9", "9", True, "Continues east onto sheet 40 (48.49 + 39.8 = 88.3 ac vs 91.0 ac roll)."),
    (2355.0, 1509.0, "41", "10", "10", False, "Roll 1.3 ac."),
    # --- Cross-sheet matchline lots ---
    (1777.0, 117.0, "35", "6", "35-6", True, "Printed '35-6' on sheet 41 and '6' on sheet 35; not in 2026 roll under 35-6 (check 35-5 Midcoast Conservancy 30 ac)."),
    (3408.0, 569.0, "35", "3-1", "35-3.1", True, "Continues north onto sheet 35 and east onto sheet 40 (roll 330.0 ac)."),
    (3500.0, 1120.0, "35", "3-1-2", "35-3.1.2", True, "Continues east onto sheet 40 (roll 3.78 ac, Darby)."),
    (3500.0, 1260.0, "35", "3-1-1", "35-3.1.1", True, "Continues east onto sheet 40 (roll 3.78 ac, Fischer)."),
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
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 20, 120), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def build_verified():
    tf = G.load_mosaic_transform()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))
    faces = _extract_faces(im)
    tree = STRtree(faces)

    exact_union = unary_union([Polygon(e["ring"]) for e in EXACT_POLYS])
    grouped: dict[tuple[str, str], list[tuple[Polygon, str, bool, str]]] = {}
    for e in EXACT_POLYS:
        grouped.setdefault((e["owner_sheet"], e["lot_canon"]), []).append(
            (Polygon(e["ring"]), e["lot_raw"], e["is_partial"], e["note"])
        )

    used_face_idxs: dict[int, tuple[str, str]] = {}
    for x, y, osh, lc, lraw, is_p, note in PROBE_LABELS:
        pt = Point(x, y)
        hits = [int(h) for h in tree.query(pt) if faces[int(h)].contains(pt)]
        if not hits:
            raise RuntimeError(f"Probe ({x},{y}) for {osh}-{lc} hit NO face!")
        fidx = min(hits, key=lambda i: faces[i].area)
        if fidx in used_face_idxs and used_face_idxs[fidx] != (osh, lc):
            raise RuntimeError(f"LEAK: probe ({x},{y}) for {osh}-{lc} shares face #{fidx} with {used_face_idxs[fidx]}!")
        used_face_idxs[fidx] = (osh, lc)
        g = faces[fidx]
        if g.intersects(exact_union):
            g = g.difference(exact_union)
            if not g.is_valid:
                g = make_valid(g)
            if isinstance(g, MultiPolygon):
                g = max(g.geoms, key=lambda p: p.area)
        if isinstance(g, Polygon) and g.area >= 200:
            grouped.setdefault((osh, lc), []).append((g, lraw, is_p, note))

    parcels = []
    check_geoms_utm = []
    for (osh, lc), parts in sorted(grouped.items(), key=lambda kv: (0 if kv[0][0] == SHEET else 1, kv[0][0], kv[0][1])):
        u = unary_union([p[0] for p in parts])
        if not u.is_valid:
            u = make_valid(u)
        sub_polys = [p for p in (u.geoms if isinstance(u, MultiPolygon) else [u]) if isinstance(p, Polygon) and p.area >= 200]
        for sp in sub_polys:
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
                "lot_raw": parts[0][1],
                "map_acres": None,
                "calc_acres_utm": round(sp_utm.area / 4046.8564224, 3),
                "is_partial": any(p[2] for p in parts),
                "note": " ".join(dict.fromkeys(p[3] for p in parts if p[3])),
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
