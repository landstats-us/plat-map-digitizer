"""Reproducible verification and fix script for Montville, ME Tax Map 28.

Fixes applied:
1. Re-extract rectified/28.png keeping MultiPolygon parts from make_valid() instead of
   vectorize.py's silent drop — rescues lot 28-13-2-2 (2.08 ac vs 2.4 ac roll, -13.2%).
2. Split leaked/merged polygon #0 (100.24 ac) cleanly along the printed straight boundary
   line ((1210, 607) -> (1776, 1051)) into lot 28-3 (~33.8 ac vs 37.0 ac roll, -8.6%) and
   lot 28-8-1 (~66.4 ac vs 67.3 ac roll, -1.3%).
3. Drop road ROW ribbons (Twitchell Hill Rd, South Mountain Valley Hwy).
4. Keep printed 2021 labels 28-9A (1.53 ac) and 28-10-1 (0.93 ac) with audit notes that
   they are not separate 2026 roll accounts (likely combined with 28-9 / 28-10).
5. Document post-2021 splits 28-7-1 (29.1 ac, 2022-11-14, B4863P52) and 28-7-2
   (12.0 ac, 2024-12-11, B5064P19) carved from parent lot 28-7 (18.9 ac; total = 60.0 ac
   vs 52.19 ac on 2021 map).
6. Label all cross-sheet matchline parcels (22-14, 22-16, 27-5-1, 27-17-1, 29-9,
   34-1-1-1, 34-1-1-2, 34-1-2, 34-2, 34-6-1).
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

SHEET = "28"
INK_THRESH = 222
CLOSE_IT = 2
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

SPLIT_3_81 = LineString([(1205.0, 603.0), (1780.0, 1054.0)])

RULES = [
    # Road ROW ribbons (DROP)
    (1526, 2140, "DROP", None, "Twitchell Hill Rd", False, "Road ROW ribbon."),
    (3450, 2234, "DROP", None, "South Mountain Valley Hwy", False, "Road ROW ribbon."),
    # Sheet 28 parcels (owning)
    (2951, 249, "28", "1-1", "1.1", True, "South part (19.75 ac) of 28-1-1; continues north onto sheet 22 (roll = 26.5 ac, -25.5%)."),
    (3016, 42, "28", "1-2", "1.2", True, "South corner (0.59 ac) of 28-1-2; continues north onto sheet 22 (roll = 8.5 ac)."),
    (1914, 194, "28", "2", "2", True, "South part (19.45 ac) of 28-2; continues north onto sheet 22 (roll = 35.0 ac, -44.4%)."),
    (1550, 460, "28", "3", "3", False, "Split from leaked #0 along printed 3/8.1 line (~33.8 ac vs 37.0 ac roll, -8.6%)."),
    (605, 568, "28", "4", "4", True, "East part (73.87 ac) of 28-4; joins sheet 29 p/o 28-4 (26.62 ac) = 100.49 ac vs 155.0 ac roll (-35.2%; check sheet 22/adjacent)."),
    (779, 1859, "28", "6", "6", True, "Sheet 28 lot 6 (88.60 ac vs 94.0 ac roll, -5.7%)."),
    (2304, 1954, "28", "7", "7", False, "2021 pre-split extent of 28-7 (52.19 ac). Post-2021 splits 28-7-1 (29.1 ac, 2022-11-14, B4863P52) & 28-7-2 (12.0 ac, 2024-12-11, B5064P19) share parent 28-7 (18.9 ac); combined roll = 60.0 ac (-13.0%)."),
    (1450, 1200, "28", "8-1", "8.1", False, "Split from leaked #0 along printed 3/8.1 line (~66.4 ac vs 67.3 ac roll, -1.3%)."),
    (1654, 1925, "28", "8-2", "8.2", False, "Sheet 28 lot 8-2 (360'x323'x360'x283'; 2.30 ac vs 2.5 ac roll, -7.8%)."),
    (3511, 2054, "28", "9", "9", True, "Sheet 28 lot 9 (1.53 ac on sheet 28 + sheet 27 p/o 28-9 0.5 ac = ~2.0 ac vs 6.75 ac roll; note printed 9A nearby)."),
    (3358, 1905, "28", "9-1", "9.1", False, "Sheet 28 lot 9-1 (2.77 ac vs 3.28 ac roll, -15.5%)."),
    (3534, 1710, "28", "9A", "9A", False, "Printed 9A on 2021 map (1.53 ac); not a separate account in 2026 roll (likely combined with 28-9 or 28-10)."),
    (3573, 1924, "28", "10", "10", True, "Sheet 28 lot 10 (0.47 ac on sheet 28 + sheet 27 p/o 28-10 1.3 ac = ~1.77 ac vs 1.5 ac roll, +18.0%)."),
    (3487, 1908, "28", "10-1", "10.1", False, "Printed 10.1 on 2021 map (0.93 ac); not a separate account in 2026 roll (likely combined with 28-9 or 28-10)."),
    (2991, 877, "28", "11", "11", True, "Sheet 28 lot 11 (63.58 ac vs 71.0 ac roll, -10.5%; continues slightly east onto sheet 27)."),
    (3260, 1696, "28", "12", "12", False, "Sheet 28 lot 12 (11.27 ac vs 13.0 ac roll, -13.3%)."),
    (2266, 980, "28", "13-1", "13.1", False, "Sheet 28 lot 13-1 (38.95 ac vs 47.0 ac roll, -17.1%)."),
    (2778, 1419, "28", "13-2-1", "13.2.1", False, "Sheet 28 lot 13-2-1 (29.49 ac vs 31.6 ac roll, -6.7%)."),
    (3166, 1455, "28", "13-2-2", "13.2.2", False, "Rescued MultiPolygon dropped by vectorize.py (includes NE flag wing where old divider was erased; 2.08 ac vs 2.4 ac roll, -13.2%)."),
    # Cross-sheet matchline partials
    (2564, 104, "22", "14", "22-14", True, "Cross-sheet partial owned by sheet 22 lot 14."),
    (1231, 243, "22", "16", "22-16", True, "Cross-sheet partial owned by sheet 22 lot 16 (faint erased '22-16' west of line)."),
    (3340, 510, "27", "5-1", "27-5", True, "Cross-sheet partial labeled 27-5; joins sheet 27 #2 (71.8 ac) = ~97.4 ac vs 99.0 ac roll 27-5-1 (subdivided into 5-1 & 5-2)."),
    (3587, 1605, "27", "5-1", "27-5", True, "Tiny east-edge corner (0.06 ac) with arrow from 27-5 (subdivided into 5-1 & 5-2)."),
    (3583, 2161, "27", "17-1", "27-17.1", True, "Tiny east-edge corner (0.09 ac) with arrow from 27-17.1 (subdivided into 27-17-1-1 & 27-17-1-2)."),
    (560, 1341, "29", "9", "29-9", True, "Cross-sheet partial owned by sheet 29 lot 9 (58.30 ac + sheet 29 58.98 ac = 117.28 ac vs 136.0 ac roll)."),
    (3030, 2073, "34", "1-1-1", "34-1.1.1", True, "Cross-sheet partial owned by sheet 34 lot 1-1-1."),
    (2628, 2227, "34", "1-1-2", "34-1.1.2", True, "Cross-sheet partial owned by sheet 34 lot 1-1-2."),
    (1897, 2329, "34", "1-2", "34-1.2", True, "Cross-sheet partial owned by sheet 34 lot 1-2."),
    (89, 2233, "34", "2", "34-2", True, "Cross-sheet partial owned by sheet 34 lot 2."),
    (3486, 2305, "34", "6-1", "34-6.1", True, "Cross-sheet partial owned by sheet 34 lot 6-1."),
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
    # Seal the 1-px pinch/slit along the printed 3 / 8.1 line
    cv2.line(ink, (1210, 607), (1776, 1051), 1, 2)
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
    # Fallback shapely split if 3 and 8.1 remain merged
    final = []
    for g in polys:
        if g.contains(Point(1550, 460)) and g.contains(Point(1450, 1200)):
            res = split(g, SPLIT_3_81)
            for part in res.geoms:
                if isinstance(part, Polygon) and part.area >= MIN_FACE_PX:
                    final.append(part)
        else:
            final.append(g)
    final.sort(key=lambda g: -g.area)
    return final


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
        if p["lot_canon"] in ("3", "8-1", "13-2-2") and p["owner_sheet"] == SHEET:
            col = (255, 175, 40)      # blue = split 3/8.1 & rescued 13-2-2
        elif p["owner_sheet"] == SHEET and not p["in_roll_2026"]:
            col = (80, 220, 255)      # yellow = extra printed not in roll (9A, 10.1)
        elif p["owner_sheet"] == SHEET:
            col = (120, 220, 120)     # green = own sheet roll match
        else:
            col = (180, 200, 255)     # peach = cross-sheet
        cv2.fillPoly(ov, [pts], col)
        for h in p["rings"][1:]:
            cv2.fillPoly(ov, [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0), 1)
    vis = cv2.addWeighted(ov, 0.32, vis, 0.68, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        tx, ty = max(4, min(vis.shape[1] - 85, cx - 22)), max(34, min(vis.shape[0] - 8, cy + 4))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 160), 1, cv2.LINE_AA)
    banner = (
        f"Sheet {SHEET} verified: polys={counts['polys']} own={counts['own_sheet_polys']} "
        f"cross={counts['cross_sheet_polys']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"invalid={counts['invalid']} overlaps={counts['overlaps']} (blue=fixed 3/8-1/13-2-2, yellow=9A/10-1)"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (255, 255, 255), -1)
    cv2.putText(vis, banner, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 0, 120), 2, cv2.LINE_AA)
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
    reasons = {
        "7-1": "Post-2021 split from lot 28-7 (LECKER, DONALD J & SUOMI LECKER, 29.1 ac, sale 2022-11-14, deed B4863P52); not yet drawn on the 2021 tax map.",
        "7-2": "Post-2021 split from lot 28-7 (NEWELL, MAISIE, 12.0 ac, sale 2024-12-11, deed B5064P19); not yet drawn on the 2021 tax map.",
    }
    missing = [{"lot": lt, "reason": reasons.get(lt, "Unmapped.")} for lt in sorted(exp_lots - matched)]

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
        ca = by_lot.get(lt, 0)
        flag = "  <-- >25%" if ta > 0 and ca > 0 and abs(ca / ta - 1.0) > 0.25 else ""
        print(f"  {SHEET}-{lt:6s}: calc={ca:7.3f} ac  tax={ta:7.2f} ac{flag}")


if __name__ == "__main__":
    main()
