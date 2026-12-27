"""Reproducible verification and fix script for Montville, ME Tax Map 30.

Fixes applied:
1. Re-extract rectified/30.png keeping MultiPolygon parts from make_valid() instead of
   vectorize.py's silent drop — this rescues lot 30-2-1 (9.713 ac vs 10.25 ac roll, -5.2%).
2. Drop Morrill/Searsmont outside-town sky, Barrett Rd ribbon, and Howes Rd ribbon.
3. Assign unlabeled 11.88-ac parcel east of Thompson Brook (no Z-hook across straight
   north boundary to 24-12) to owner_sheet='30', lot_canon='1' (combined 94.33 ac on
   sheet 30 + sheet 24 partials = ~99.2 ac vs 113.7 ac roll).
4. Assign tiny Thompson Brook meander loop (0.12 ac) at top border to 24-12 so dissolving
   closes the hole cleanly.
5. Label all cross-sheet matchline parcels (24-11, 24-12, 31-1-1, 31-1-2, 31-20, 31-21, 37-12-2).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "30"
INK_THRESH = 222
CLOSE_IT = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

RULES = [
    (2500, 1200, "DROP", None, "Morrill/Searsmont sky", False, "Outside-town sky (Morrill / Searsmont)."),
    (715, 1538, "DROP", None, "Barrett Rd", False, "Road ROW ribbon."),
    (175, 500, "DROP", None, "Howes Rd", False, "Road ROW ribbon."),
    # Sheet 30 parcels
    (854, 484, "30", "1", "1", True,
     "Main west body (82.45 ac) of 30-1; combined with east-of-brook 11.88 ac = 94.33 ac on sheet 30 (+ sheet 24 partials; roll = 113.7 ac)."),
    (1716, 486, "30", "1", "p/o 1 (east of Thompson Brook)", True,
     "Unlabeled 11.88-ac parcel east of Thompson Brook, south of straight 24-12/30-1 boundary, west of Morrill line."),
    (717, 1289, "30", "2", "2", True,
     "Main polygon of 30-2 (58.46 ac vs 54.3 ac roll, +7.7%)."),
    (270, 895, "30", "2-1", "2.1", False,
     "Rescued MultiPolygon dropped by vectorize.py (731' x 628.19' x 730.9'; 9.71 ac vs 10.25 ac roll, -5.2%)."),
    (42, 1259, "30", "2-2", "2.2", True,
     "East part of 30-2-2 (3.02 ac); joins sheet 31 p/o 30-2-2 (0.58 ac) = 3.60 ac vs 10.2 ac roll (-64.7%; visually complete bounded by Howes Rd & Barrett Rd)."),
    (487, 1890, "30", "3", "3", True,
     "Sheet 30 lot 3 (42.37 ac vs 51.8 ac roll, -18.2%)."),
    (250, 2222, "30", "4", "4", True,
     "North part of 30-4 (8.32 ac vs 27.0 ac roll; continues south onto sheet 36, which has 0 roll lots)."),
    # Cross-sheet matchline partials
    (154, 172, "24", "11", "24-11", True, "Cross-sheet partial owned by sheet 24 lot 11."),
    (1515, 130, "24", "12", "24-12", True, "Cross-sheet partial owned by sheet 24 lot 12 (west of Thompson Brook)."),
    (1991, 166, "24", "12", "24-12", True, "Cross-sheet partial owned by sheet 24 lot 12 (east of Thompson Brook, Z-hooked)."),
    (1948, 34, "24", "12", "p/o 24-12 (brook loop)", True, "Tiny Thompson Brook meander loop inside 24-12 at top border."),
    (45, 716, "31", "1-1", "31-1.1", True, "Cross-sheet partial owned by sheet 31 lot 1-1."),
    (97, 404, "31", "1-2", "31-1.2", True, "Cross-sheet partial owned by sheet 31 lot 1-2."),
    (43, 1766, "31", "20", "31-20", True, "Cross-sheet partial owned by sheet 31 lot 20."),
    (36, 2197, "31", "21", "31-21", True, "Cross-sheet partial owned by sheet 31 lot 21."),
    (530, 2334, "37", "12-2", "37-12.2", True, "Cross-sheet partial owned by sheet 37 lot 12-2."),
]


def _utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + hs


def _extract_polys(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1; ink[-4:, :] = 1; ink[:, :4] = 1; ink[:, -4:] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=CLOSE_IT)
    white = (1 - ink).astype(np.uint8) * 255
    nw, lbw, stw, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    cw = np.zeros_like(white)
    for i in range(1, nw):
        if stw[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            cw[lbw == i] = 255
    cnts, hier = cv2.findContours(cw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys: list[Polygon] = []
    if hier is not None:
        h0 = hier[0]
        for idx, c in enumerate(cnts):
            if h0[idx][3] != -1 or cv2.contourArea(c) < MIN_FACE_PX:
                continue
            app = cv2.approxPolyDP(c, SIMPLIFY_EPS_PX, True)
            if len(app) < 3:
                continue
            ring = [(float(p[0][0]), float(p[0][1])) for p in app]
            holes = []
            ch = h0[idx][2]
            while ch != -1:
                if cv2.contourArea(cnts[ch]) >= MAX_HOLE_FILL_PX:
                    ha = cv2.approxPolyDP(cnts[ch], SIMPLIFY_EPS_PX, True)
                    if len(ha) >= 3:
                        holes.append([(float(p[0][0]), float(p[0][1])) for p in ha])
                ch = h0[ch][0]
            g = Polygon(ring, holes)
            if not g.is_valid:
                g = make_valid(g)
            parts = [g] if isinstance(g, Polygon) else [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]
            for part in parts:
                if part.area >= MIN_FACE_PX:
                    polys.append(part)
    polys.sort(key=lambda g: -g.area)
    return polys


def _sort_key(p: dict):
    own = p["owner_sheet"] != SHEET
    parts = [(0, int(s), "") if s.isdigit() else (1, 0, s) for s in (p["lot_canon"] or "").split("-")]
    return (1 if own else 0, p["owner_sheet"], parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


def _render_qa(im_bgr: np.ndarray, parcels: list[dict], counts: dict, qa_path: str) -> None:
    sc = 0.5
    H, W = im_bgr.shape[:2]
    vis = cv2.resize(im_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    ov = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] == "2-1":
            col = (255, 175, 40)      # blue = rescued MultiPolygon
        elif p["owner_sheet"] == SHEET:
            col = (120, 220, 120)     # green = owning sheet
        else:
            col = (180, 200, 255)     # peach = cross-sheet partial
        cv2.fillPoly(ov, [pts], col)
        for h in p["rings"][1:]:
            cv2.fillPoly(ov, [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0), 1)
    vis = cv2.addWeighted(ov, 0.32, vis, 0.68, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        tx, ty = max(4, min(vis.shape[1] - 90, cx - 28)), max(34, min(vis.shape[0] - 8, cy + 4))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 160), 1, cv2.LINE_AA)
    banner = (
        f"Sheet {SHEET} verified: polys={counts['polys']} own={counts['own_sheet_polys']} "
        f"cross={counts['cross_sheet_polys']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"invalid={counts['invalid']} overlaps={counts['overlaps']} (green=own, blue=rescued 2-1, peach=cross)"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (255, 255, 255), -1)
    cv2.putText(vis, banner, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 120), 2, cv2.LINE_AA)
    cv2.imwrite(qa_path, vis)


def main() -> None:
    tf = G.load_mosaic_transform()
    im_bgr = cv2.imread(C.rect_path(SHEET))
    im_gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())

    polys = _extract_polys(im_gray)
    used_rules = set()
    parcels = []
    dropped = 0
    for idx, g in enumerate(polys):
        hits = [ri for ri, r in enumerate(RULES) if g.contains(Point(r[0], r[1]))]
        if len(hits) != 1:
            rp = g.representative_point()
            raise RuntimeError(f"Sheet {SHEET} poly #{idx} (area={g.area:.0f}, rep=({rp.x:.1f},{rp.y:.1f}), bounds={g.bounds}) matched rules {hits}")
        ri = hits[0]
        used_rules.add(ri)
        _, _, osh, lc, lr, isp, note = RULES[ri]
        if osh == "DROP":
            dropped += 1
            continue
        rp = g.representative_point()
        ac = round(_utm_acres(g, tf), 3)
        parcels.append({
            "id": 0,
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": bool(isp),
            "in_roll_2026": bool(osh == SHEET and lc in exp_lots),
            "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
            "note": note,
            "rings": _poly_rings(g),
        })
    unused = [RULES[i][4] for i in range(len(RULES)) if i not in used_rules]
    if unused:
        raise RuntimeError(f"Sheet {SHEET} unused rules: {unused}")

    parcels.sort(key=_sort_key)
    for i, p in enumerate(parcels):
        p["id"] = i

    spolys = [Polygon(p["rings"][0], p["rings"][1:]) for p in parcels]
    invalid = sum(1 for g in spolys if not g.is_valid)
    overlaps = 0
    for i in range(len(spolys)):
        for j in range(i + 1, len(spolys)):
            if spolys[i].intersects(spolys[j]) and spolys[i].intersection(spolys[j]).area > 1.0:
                overlaps += 1
    assert invalid == 0 and overlaps == 0, f"invalid={invalid} overlaps={overlaps}"

    matched = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] in exp_lots}
    missing = [{"lot": lt, "reason": "Unmapped."} for lt in sorted(exp_lots - matched)]

    counts = {
        "polys": len(parcels),
        "dropped_non_parcels": dropped,
        "own_sheet_polys": sum(1 for p in parcels if p["owner_sheet"] == SHEET),
        "cross_sheet_polys": sum(1 for p in parcels if p["owner_sheet"] != SHEET),
        "in_roll_2026_uniq": len(matched),
        "expected_roll_2026": len(exp_lots),
        "invalid": invalid,
        "overlaps": overlaps,
    }
    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
        "missing_roll_lots": missing,
        "counts": counts,
    }
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out, f, indent=2)
    _render_qa(im_bgr, parcels, counts, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))

    by_lot = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET:
            by_lot[p["lot_canon"]] = by_lot.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    print(f"Sheet {SHEET} VERIFIED: polys={counts['polys']} (own={counts['own_sheet_polys']}, cross={counts['cross_sheet_polys']}, dropped={dropped}) roll26={len(matched)}/{len(exp_lots)} invalid={invalid} overlaps={overlaps} missing={[m['lot'] for m in missing]}")
    for lt in sorted(exp_lots):
        ta = sum(r["taxacres"] or 0 for r in exp["lots"][lt])
        print(f"  {SHEET}-{lt:6s}: calc={by_lot.get(lt,0):7.3f} ac  tax={ta:7.2f} ac")


if __name__ == "__main__":
    main()
