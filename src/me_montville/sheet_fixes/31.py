"""Reproducible verification and fix script for Montville, ME Tax Map 31.

Fixes applied:
1. Re-extract rectified/31.png keeping MultiPolygon parts from make_valid() instead of
   vectorize.py's silent drop — rescues 31-22-1 (30.53 ac), 25-20 (20.64 ac), 25-22-1
   (1.62 ac), and 32-88-1-2 slivers (0.39 + 0.12 ac).
2. Split leaked/merged polygon #13 (20.57 ac) cleanly along the printed 24/17 boundary
   line ((2860,747) -> (3190,598)) into lot 31-24 (~10.3 ac vs 9.8 ac roll) and
   west body of lot 31-17 (~10.3 ac; combined with Z-hooked east parcel 2.95 ac =
   ~13.2 ac vs 13.0 ac roll).
3. Drop road ROW ribbons (North Ridge Rd, Center Rd north/mid/south, Howes/Barrett Rd).
4. Keep Cemetery ('Cem.') carved out of 31-7 as lot_canon=None, lot_raw='Cem.'.
5. Assign all Z-hooked parcels across Barlett/Bartlett Stream:
   - 31-1-1: east (23.67 ac) + west of stream (5.33 ac) = 29.00 ac vs 30.0 ac roll.
   - 31-17: west (10.3 ac) + east of stream (2.95 ac) = 13.25 ac vs 13.0 ac roll.
   - 31-16: west (18.96 ac) + east of stream (7.11 ac) = 26.07 ac vs 25.5 ac roll.
   - 31-15: east (13.52 ac) + west of stream (5.94 ac) = 19.46 ac vs 17.0 ac roll.
   - 37-2: west (6.32 ac) + east of stream (3.83 ac) = 10.15 ac (continues south onto 37).
6. Document unmapped roll lot 31-17-1 (2.0 ac, DIBENEDETTO, deed B4962P221 2023-12-15)
   as a post-2021 split from parent lot 31-17 (same deed/sale date).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "31"
INK_THRESH = 222
CLOSE_IT = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

RULES = [
    # Road ROW ribbons (DROP)
    (1034, 1126, "DROP", None, "North Ridge Rd", False, "Road ROW ribbon."),
    (2795, 421, "DROP", None, "Center Rd (N)", False, "Road ROW ribbon."),
    (3211, 1706, "DROP", None, "Center/Howes/Barrett Rd", False, "Road ROW ribbon (rescued MultiPolygon)."),
    (2877, 981, "DROP", None, "Center Rd (mid)", False, "Road ROW ribbon (rescued MultiPolygon)."),
    (2896, 1174, "DROP", None, "Center Rd sliver", False, "Tiny road ROW sliver."),
    # Cemetery carved out of lot 7
    (1295, 526, "31", None, "Cem.", False, "Cemetery ('Cem.') carved out of lot 31-7; non-taxable."),
    # Sheet 31 parcels (owning)
    (3420, 828, "31", "1-1", "1.1", True, "Main east body (23.67 ac) of 31-1-1; joins Z-hooked west-of-stream (5.33 ac) + sheet 30 p/o 1-1 (2.53 ac) = 31.53 ac vs 30.0 ac roll."),
    (3525, 1300, "31", "1-1", "p/o 1.1 (Z-hooked)", True, "East/south strip (5.33 ac) Z-hooked across stream to 31-1-1."),
    (3465, 290, "31", "1-2", "1.2", True, "West part (4.33 ac) of 31-1-2; joins sheet 30 p/o 1-2 (3.44 ac) + sheet 24 = 18.0 ac roll."),
    (3209, 134, "31", "2", "2", True, "South part (3.69 ac) of 31-2 (continues north onto sheet 25; roll = 7.0 ac)."),
    (3169, 315, "31", "3", "3", True, "South part (12.75 ac) of 31-3 (continues north onto sheet 25; roll = 20.25 ac)."),
    (2340, 387, "31", "4-1", "4.1", False, "Sheet 31 lot 4-1 (30.17 ac vs 32.25 ac roll, -6.4%)."),
    (2714, 519, "31", "4-1-2", "4.1.2", False, "Sheet 31 lot 4-1-2 (312' x 460'; 3.08 ac vs 2.75 ac roll, +11.9%)."),
    (1990, 610, "31", "5", "5", True, "Sheet 31 lot 5 (36.20 ac vs 42.25 ac roll, -14.3%; continues slightly onto sheet 25)."),
    (1626, 751, "31", "6", "6", False, "Sheet 31 lot 6 (12.88 ac vs 11.0 ac roll, +17.1%)."),
    (876, 537, "31", "7", "7", False, "Sheet 31 lot 7 (42.43 ac vs 39.5 ac roll, +7.4%)."),
    (395, 744, "31", "8", "8", False, "Sheet 31 lot 8 (28.16 ac vs 30.4 ac roll, -7.4%)."),
    (411, 1211, "31", "9", "9", True, "Main part (22.11 ac) of 31-9; joins sheet 32 p/o 31-9 (2.27 ac) = 24.38 ac vs 30.65 ac roll (-20.4%)."),
    (383, 1478, "31", "9-1", "9.1", True, "Main part (14.43 ac) of 31-9-1; joins sheet 32 p/o 31-9-1 (4.00 ac) = 18.43 ac vs 17.2 ac roll (+7.1%)."),
    (759, 1210, "31", "10", "10", False, "Sheet 31 lot 10 (8.92 ac vs 10.0 ac roll, -10.8%)."),
    (1516, 1742, "31", "11", "11", False, "Sheet 31 lot 11 (39.42 ac vs 50.7 ac roll, -22.3%)."),
    (1075, 1133, "31", "12", "12", False, "Sheet 31 lot 12 (0.28 ac vs 0.30 ac roll, -5.3%)."),
    (1558, 1351, "31", "13", "13", False, "Sheet 31 lot 13 (20.51 ac vs 21.0 ac roll, -2.3%)."),
    (1704, 1085, "31", "14", "14", False, "Sheet 31 lot 14 (24.52 ac vs 25.0 ac roll, -1.9%)."),
    (2821, 2127, "31", "15", "15", True, "East body (13.52 ac) of 31-15; joins Z-hooked west-of-stream (5.94 ac) = 19.46 ac vs 17.0 ac roll (+14.5%)."),
    (2651, 1987, "31", "15", "p/o 15 (Z-hooked)", True, "West-of-stream part (5.94 ac) explicitly Z-hooked across Bartlett Stream to 31-15."),
    (2682, 1410, "31", "16", "16", True, "West body (18.96 ac) of 31-16; joins Z-hooked east-of-stream (7.11 ac) = 26.07 ac vs 25.5 ac roll (+2.2%)."),
    (3089, 1688, "31", "16", "p/o 16 (Z-hooked)", True, "East-of-stream part (7.11 ac) explicitly Z-hooked across Bartlett Stream to 31-16."),
    (2980, 950, "31", "17", "17", True, "Split from leaked #13 along printed 24/17 line (~10.3 ac); joins Z-hooked east-of-stream (2.95 ac) = ~13.3 ac vs 13.0 ac roll. Post-2021 split 31-17-1 (2.0 ac, 2023-12-15) shares deed B4962P221."),
    (3249, 1393, "31", "17", "p/o 17 (Z-hooked)", True, "East-of-stream part (2.95 ac) explicitly Z-hooked across Barlett Stream to 31-17."),
    (3527, 1583, "31", "18", "18", False, "Sheet 31 lot 18 (0.16 ac vs 0.23 ac roll, -30.0%; tiny corner lot on Barrett Rd)."),
    (3427, 1641, "31", "19", "19", False, "Sheet 31 lot 19 (0.22 ac vs 0.34 ac roll, -36.8%; tiny corner lot on Barrett Rd)."),
    (3398, 1793, "31", "20", "20", True, "Main part (8.74 ac) of 31-20; joins sheet 30 p/o 31-20 (1.71 ac) = 10.45 ac vs 10.1 ac roll (+3.4%)."),
    (3315, 2153, "31", "21", "21", True, "Main part (20.24 ac) of 31-21; joins sheet 30 p/o 31-21 (2.21 ac) = 22.46 ac vs 28.8 ac roll (-22.0%)."),
    (1138, 1952, "31", "22-1", "22.1", False, "Rescued MultiPolygon dropped by vectorize.py (30.53 ac vs 37.8 ac roll, -19.2%)."),
    (962, 1632, "31", "22-2", "22.2", False, "Sheet 31 lot 22-2 (397.8'x242.6'x303.84'x280.42'; 1.79 ac vs 2.0 ac roll, -10.5%)."),
    (335, 1843, "31", "23", "23", True, "Main part (30.78 ac) of 31-23; joins sheet 32 p/o 31-23 (18.12 ac) = 48.90 ac vs 48.0 ac roll (+1.9%)."),
    (2980, 500, "31", "24", "24", False, "Split from leaked #13 along printed 24/17 line (~10.3 ac vs 9.8 ac roll)."),
    (2865, 1323, "31", "25", "25", False, "Sheet 31 lot 25 (3.43 ac vs 3.0 ac roll, +14.3%)."),
    (2276, 1505, "31", "26", "26", False, "Sheet 31 lot 26 (30.61 ac vs 42.0 ac roll, -27.1%; visually complete narrow strip between 13 and 14)."),
    (2438, 1100, "31", "27", "27", False, "Sheet 31 lot 27 (24.17 ac vs 19.0 ac roll, +27.2%; visually complete polygon)."),
    # Cross-sheet matchline partials
    (3544, 56, "24", "10", "24-10", True, "Cross-sheet partial owned by sheet 24 lot 10."),
    (3382, 66, "24", "11", "24-11", True, "Cross-sheet partial owned by sheet 24 lot 11."),
    (1184, 169, "25", "20", "25-20", True, "Cross-sheet partial owned by sheet 25 lot 20 (rescued MultiPolygon)."),
    (1575, 18, "25", "21", "25-21", True, "Cross-sheet partial labeled 25-21 (not a separate account in 2026 roll)."),
    (2083, 53, "25", "22-1", "25-22.1", True, "Cross-sheet partial owned by sheet 25 lot 22-1 (rescued MultiPolygon)."),
    (2237, 57, "25", "22-1", "25-22.1", True, "Cross-sheet partial owned by sheet 25 lot 22-1."),
    (1986, 136, "25", "22-2", "25-22.2", True, "Cross-sheet partial owned by sheet 25 lot 22-2."),
    (3575, 1492, "30", "2-2", "30-2.2", True, "Cross-sheet partial owned by sheet 30 lot 2-2."),
    (44, 418, "32", "88-1-1", "32-88.1.1", True, "Cross-sheet partial owned by sheet 32 lot 88-1-1."),
    (22, 547, "32", "88-1-2", "32-88.1.2", True, "Cross-sheet partial owned by sheet 32 lot 88-1-2 (rescued MultiPolygon)."),
    (67, 459, "32", "88-1-2", "p/o 32-88.1.2", True, "Tiny east corner of 32-88-1-2 (rescued MultiPolygon; split by label ink)."),
    (122, 197, "32", "88-2", "32-88.2", True, "Cross-sheet partial owned by sheet 32 lot 88-2."),
    (131, 2118, "32", "94", "32-94", True, "Cross-sheet partial owned by sheet 32 lot 94."),
    (2166, 2192, "37", "2", "37-2", True, "Cross-sheet partial owned by sheet 37 lot 2."),
    (2573, 2316, "37", "2", "p/o 37-2 (Z-hooked)", True, "East-of-stream part (3.83 ac) explicitly Z-hooked across Bartlett Stream to 37-2."),
    (854, 2139, "37", "3", "37-3", True, "Cross-sheet partial owned by sheet 37 lot 3."),
    (1772, 2271, "37", "21", "37-21", True, "Cross-sheet partial owned by sheet 37 lot 21."),
]

# Split line for leaked polygon #13 (24 vs 17), matching the printed ink boundary
SPLIT_24_17 = LineString([(2865.0, 749.0), (3195.0, 596.0)])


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
    # Seal the 1-px pinch/slit at Center Rd / 24-17 boundary cleanly before closing
    cv2.line(ink, (2870, 745), (3185, 601), 1, 2)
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
    # Fallback shapely split if 24 and 17 still share one polygon
    final = []
    for g in polys:
        if g.contains(Point(2980, 500)) and g.contains(Point(2980, 950)):
            res = split(g, SPLIT_24_17)
            for part in res.geoms:
                if isinstance(part, Polygon) and part.area >= MIN_FACE_PX:
                    final.append(part)
        else:
            final.append(g)
    final.sort(key=lambda g: -g.area)
    return final


def _sort_key(p: dict):
    own = p["owner_sheet"] != SHEET
    if p["lot_canon"] is None:
        return (2, p["owner_sheet"], [], 0, p["rep_pt"][1], p["rep_pt"][0])
    parts = [(0, int(s), "") if s.isdigit() else (1, 0, s) for s in p["lot_canon"].split("-")]
    return (1 if own else 0, p["owner_sheet"], parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


def _render_qa(im_bgr: np.ndarray, parcels: list[dict], counts: dict, qa_path: str) -> None:
    sc = 0.5
    H, W = im_bgr.shape[:2]
    vis = cv2.resize(im_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    ov = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in ("24", "17") and p["owner_sheet"] == SHEET and "Z-hooked" not in (p["lot_raw"] or ""):
            col = (255, 175, 40)      # blue = split 24/17
        elif "Rescued" in (p["note"] or ""):
            col = (80, 220, 255)      # yellow = rescued MultiPolygon
        elif p["lot_canon"] is None:
            col = (180, 180, 180)     # gray = Cem.
        elif p["owner_sheet"] == SHEET:
            col = (120, 220, 120)     # green = own sheet
        else:
            col = (180, 200, 255)     # peach = cross-sheet
        cv2.fillPoly(ov, [pts], col)
        for h in p["rings"][1:]:
            cv2.fillPoly(ov, [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0), 1)
    vis = cv2.addWeighted(ov, 0.32, vis, 0.68, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["lot_canon"] is None:
            lbl = p["lot_raw"]
        elif p["owner_sheet"] == SHEET:
            lbl = p["lot_canon"]
        else:
            lbl = f"{p['owner_sheet']}-{p['lot_canon']}"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        tx, ty = max(4, min(vis.shape[1] - 85, cx - 22)), max(34, min(vis.shape[0] - 8, cy + 4))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 160), 1, cv2.LINE_AA)
    banner = (
        f"Sheet {SHEET} verified: polys={counts['polys']} own={counts['own_sheet_polys']} "
        f"cross={counts['cross_sheet_polys']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"invalid={counts['invalid']} overlaps={counts['overlaps']} (blue=split 24/17, yellow=rescued, peach=cross)"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (255, 255, 255), -1)
    cv2.putText(vis, banner, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 120), 2, cv2.LINE_AA)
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
            "in_roll_2026": bool(osh == SHEET and lc and lc in exp_lots),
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
    missing = [
        {
            "lot": lt,
            "reason": (
                "Post-2021 split from lot 31-17 (DIBENEDETTO, ROSEMARIE & V, 2.0 ac, deed B4962P221 2023-12-15 / B4955P98; same sale date and deed as 31-17); not yet drawn on the 2021 tax map."
                if lt == "17-1" else "Unmapped."
            ),
        }
        for lt in sorted(exp_lots - matched)
    ]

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
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            by_lot[p["lot_canon"]] = by_lot.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    print(f"Sheet {SHEET} VERIFIED: polys={counts['polys']} (own={counts['own_sheet_polys']}, cross={counts['cross_sheet_polys']}, dropped={dropped}) roll26={len(matched)}/{len(exp_lots)} invalid={invalid} overlaps={overlaps} missing={[m['lot'] for m in missing]}")
    for lt in sorted(exp_lots):
        ta = sum(r["taxacres"] or 0 for r in exp["lots"][lt])
        ca = by_lot.get(lt, 0)
        flag = "  <-- >25%" if ta > 0 and ca > 0 and abs(ca / ta - 1.0) > 0.25 else ""
        print(f"  {SHEET}-{lt:6s}: calc={ca:7.3f} ac  tax={ta:7.2f} ac{flag}")


if __name__ == "__main__":
    main()
