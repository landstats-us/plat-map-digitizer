"""Reproducible verification and fix script for Montville, ME Tax Map 29.

Fixes applied:
1. Re-extract rectified/29.png keeping MultiPolygon parts from make_valid() instead of
   vectorize.py's silent drop — this rescues the south lobe of lot 29-3 (25.974 ac,
   Z-hooked across the stream to main lot 29-3, raising sheet-29 lot 3 to 189.3 ac;
   combined with sheet 35 partials = ~211 ac vs 207.0 ac roll).
2. Drop Palermo outside-town sky (#0) and both Peavey Town Road ROW ribbons (split by
   the Z-hook stroke across the road).
3. Assign Z-hooked east parcel (11.450 ac between Peavey Town Rd and Sheepscot Stream)
   to owner_sheet='29', lot_canon='3' (explicit Z-hook crosses Peavey Town Rd to 29-3).
4. Assign north triangle (0.578 ac, faint erased '6'/'23-1' between Palermo line,
   Peavey Town Rd, and Sheepscot Stream) to owner_sheet='29', lot_canon='6' (p/o 6).
5. Label all cross-sheet matchline parcels (28-4, 34-2, 35-2, 35-8, 35-9).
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

SHEET = "29"
INK_THRESH = 222
CLOSE_IT = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (seed_x, seed_y, action/owner_sheet, lot_canon, lot_raw, is_partial, note)
RULES = [
    (800, 1200, "DROP", None, "Palermo sky", False, "Outside-town sky (Palermo)."),
    (2730, 1750, "DROP", None, "Peavey Town Rd", False, "Road ROW ribbon (south of Z-hook)."),
    (2880, 650, "DROP", None, "Peavey Town Rd", False, "Road ROW ribbon (north of Z-hook)."),
    # Sheet 29 parcels
    (2150, 1300, "29", "3", "3", True,
     "Main west body (151.9 ac) of 29-3; combined with Z-hooked east (11.5 ac) & south (26.0 ac) lobes = 189.3 ac on sheet 29 (continues south onto sheet 35; roll = 207.0 ac)."),
    (3035, 1080, "29", "3", "p/o 3 (Z-hooked)", True,
     "Explicit Z-hook across Peavey Town Rd links this 11.45-ac strip (east of road, west of Sheepscot Stream) to lot 29-3."),
    (2500, 1985, "29", "3", "p/o 3 (rescued)", True,
     "Rescued MultiPolygon dropped by vectorize.py; explicit Z-hook across stream links this 25.97-ac south lobe to lot 29-3 (faint erased '35-4' legacy text west of it)."),
    (2895, 470, "29", "6", "6", True,
     "Main polygon of 29-6 (2.07 ac); combined with north triangle p/o 6 (0.58 ac) = 2.65 ac vs 4.0 ac roll (-33.7%; likely understated/stream-margin variance)."),
    (2634, 230, "29", "6", "p/o 6", True,
     "North triangle between Palermo town line, Peavey Town Rd, and Sheepscot Stream (faint erased '6'/'23-1'; sheet 23 has 0 roll lots)."),
    (3390, 1000, "29", "9", "9", True,
     "West part of 29-9 (59.0 ac); joins sheet 28 p/o 29-9 (58.3 ac) = 117.3 ac vs 136.0 ac roll (-13.8%)."),
    (3135, 1890, "29", "10", "10", True,
     "Main part of 29-10 (40.0 ac); joins sheet 35 p/o 29-10 (9.7 ac) = 49.7 ac vs 52.0 ac roll (-4.4%)."),
    # Cross-sheet matchline partials
    (3225, 300, "28", "4", "28-4", True, "Cross-sheet partial owned by sheet 28 lot 4 (faint erased '22-17' legacy text)."),
    (3540, 2200, "34", "2", "34-2", True, "Cross-sheet partial owned by sheet 34 lot 2."),
    (2700, 2180, "35", "2", "35-2", True, "Cross-sheet partial owned by sheet 35 lot 2."),
    (1338, 2380, "35", "8", "35-8", True, "Cross-sheet partial owned by sheet 35 lot 8 (leader arrow points into corner triangle)."),
    (1020, 2070, "35", "9", "35-9", True, "Cross-sheet partial owned by sheet 35 lot 9."),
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
        if "rescued" in (p["lot_raw"] or ""):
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
        if p["lot_raw"] and "p/o" in p["lot_raw"]:
            lbl = f"{lbl}*"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        tx, ty = max(4, min(vis.shape[1] - 90, cx - 28)), max(34, min(vis.shape[0] - 8, cy + 4))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 160), 1, cv2.LINE_AA)
    banner = (
        f"Sheet {SHEET} verified: polys={counts['polys']} own={counts['own_sheet_polys']} "
        f"cross={counts['cross_sheet_polys']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"invalid={counts['invalid']} overlaps={counts['overlaps']} (green=own, blue=rescued, peach=cross)"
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
