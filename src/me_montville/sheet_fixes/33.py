"""Reproducible verification and fix script for Montville, ME Tax Map 33.

No geometry leaks or dropped MultiPolygons on sheet 33 (18/18 raw polygons clean).
Key cross-sheet & consolidation decisions (verified against town-wide roll acreages):
- Kingdom Land LLC lot 33-1 (roll = 1,033.0 ac across sheets 27, 32, 33, 38, 39):
  Includes #0 (199.0 ac), #1 (191.7 ac, east/south of stream), #5 (29.1 ac, labeled 33-1),
  #8 (11.0 ac, pencil '6' explicitly Z-hooked across stream to #0), and #6 + #11
  (25.7 + 8.5 = 34.2 ac, pencil '5' Z-hooked across stream to #11). Combined across
  sheets 27 (24.3) + 32 (287.3) + 33 (465.0) + 38 (200.1) + 39 (58.2) = 1,034.9 ac
  (+0.18% vs 1,033.0 ac roll!).
- Monte lot 33-2 (roll = 75.0 ac):
  Includes #3 (45.1 ac) + Z-hooked #10 (9.6 ac) = 54.7 ac on sheet 33 (+ sheet 34 #12
  11.6 ac = 66.3 ac vs 75.0 ac roll, -11.6%).
- Monte lot 39-4 (cross-sheet): #4 (41.5 ac) + Z-hooked #14 (1.2 ac) + #9 (9.8 ac,
  matches sheet 39 #9 '4' directly south).
- Subdivided cross-sheet labels kept with explicit notes: 27-11 -> 27-11-1, 27-18 ->
  27-18-1, 27-17.1 -> 27-17-1 (subdivided as 17-1-1 / 17-1-2), 34-1 -> 34-1 (subdivided
  as 1-1-1 / 1-1-2 / 1-2).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "33"

RULES = [
    # Sheet 33 lot 1 (Kingdom Land LLC, 1,033.0 ac across sheets 27/32/33/38/39)
    (1877, 1159, "33", "1", "1", True, "Main central polygon of 33-1 (199.0 ac). Town-wide 33-1 sum = 1,034.9 ac vs 1,033.0 ac roll (+0.2%)."),
    (3025, 1384, "33", "1", "p/o 1", True, "East/south section of 33-1 (191.7 ac, east of stream/bog boundary)."),
    (3085, 2032, "33", "1", "33-1", True, "SE labeled corner of 33-1 (29.1 ac)."),
    (944, 375, "33", "1", "p/o 1 (old lot 6, Z-hooked)", True, "Handwritten '6' explicitly Z-hooked across stream to 33-1 (#0); consolidated into Kingdom Land LLC 33-1."),
    (858, 792, "33", "1", "p/o 1 (old lot 5)", True, "Handwritten '5' consolidated into Kingdom Land LLC 33-1 (confirmed by town-wide sum 1,034.9 vs 1,033.0 ac)."),
    (1200, 1083, "33", "1", "p/o 1 (old lot 5, Z-hooked)", True, "Explicitly Z-hooked across stream to old lot 5 (#6), west of dashed Stagecoach Rd; consolidated into 33-1."),
    # Sheet 33 lot 2 (Monte, Charles & Andrina, 75.0 ac)
    (338, 995, "33", "2", "2", True, "Main body of 33-2 (45.1 ac); + Z-hooked 9.6 ac + sheet 34 #12 (11.6 ac) = 66.3 ac vs 75.0 ac roll (-11.6%)."),
    (816, 1562, "33", "2", "p/o 2 (Z-hooked)", True, "Explicitly Z-hooked across stream to lot 33-2 (9.57 ac)."),
    # Cross-sheet matchline partials
    (3198, 361, "27", "11-1", "27-11", True, "Cross-sheet partial labeled 27-11; subdivided in 2026 roll as 27-11-1 (202 ac) and 27-11-2 (2 ac)."),
    (884, 61, "27", "17", "27-17", True, "Cross-sheet partial owned by sheet 27 lot 17."),
    (645, 134, "27", "17-1", "27-17.1", True, "Cross-sheet partial labeled 27-17.1; subdivided in 2026 roll as 27-17-1-1 (18 ac) and 27-17-1-2 (2 ac)."),
    (1014, 24, "27", "18-1", "27-18", True, "Cross-sheet partial labeled 27-18 (arrow points here directly south of sheet 27 lot 18.1 = 27-18-1, 67.5 ac)."),
    (3554, 518, "32", "95", "32-95", True, "Cross-sheet partial owned by sheet 32 lot 95."),
    (380, 371, "34", "1", "34-1", True, "Cross-sheet partial labeled 34-1; subdivided in 2026 roll as 34-1-1-1 / 34-1-1-2 / 34-1-2."),
    (42, 118, "34", "6-1", "34-6.1", True, "Cross-sheet partial owned by sheet 34 lot 6-1."),
    (324, 1783, "39", "4", "39-4", True, "Cross-sheet partial owned by sheet 39 lot 4 (Monte, 150 ac)."),
    (723, 1859, "39", "4", "p/o 39-4 (Z-hooked)", True, "Explicitly Z-hooked across stream to 39-4 (1.24 ac)."),
    (607, 2202, "39", "4", "p/o 39-4", True, "South continuation into sheet 39 #9 labeled '4' (39-4, 9.81 ac)."),
]


def _sort_key(p: dict):
    own = p["owner_sheet"] != SHEET
    parts = [(0, int(s), "") if s.isdigit() else (1, 0, s) for s in p["lot_canon"].split("-")]
    return (1 if own else 0, p["owner_sheet"], parts, 1 if p["is_partial"] else 0, p["rep_pt"][1], p["rep_pt"][0])


def _render_qa(im_bgr: np.ndarray, parcels: list[dict], counts: dict, qa_path: str) -> None:
    sc = 0.5
    H, W = im_bgr.shape[:2]
    vis = cv2.resize(im_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    ov = vis.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] == SHEET and p["lot_canon"] == "1":
            col = (120, 220, 120)     # green = 33-1
        elif p["owner_sheet"] == SHEET:
            col = (240, 210, 110)     # teal = 33-2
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
        tx, ty = max(4, min(vis.shape[1] - 90, cx - 28)), max(34, min(vis.shape[0] - 8, cy + 4))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 160), 1, cv2.LINE_AA)
    banner = (
        f"Sheet {SHEET} verified: polys={counts['polys']} own={counts['own_sheet_polys']} "
        f"cross={counts['cross_sheet_polys']} roll26={counts['in_roll_2026_uniq']}/{counts['expected_roll_2026']} "
        f"invalid={counts['invalid']} overlaps={counts['overlaps']} (green=33-1, teal=33-2, peach=cross)"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (255, 255, 255), -1)
    cv2.putText(vis, banner, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 120), 2, cv2.LINE_AA)
    cv2.imwrite(qa_path, vis)


def main() -> None:
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    im_bgr = cv2.imread(C.rect_path(SHEET))

    used_rules = set()
    parcels = []
    for p in raw["polys"]:
        g = Polygon(p["rings"][0], p["rings"][1:])
        hits = [ri for ri, r in enumerate(RULES) if g.contains(Point(r[0], r[1]))]
        if len(hits) != 1:
            raise RuntimeError(f"Sheet {SHEET} raw #{p['id']} matched rules {hits}")
        ri = hits[0]
        used_rules.add(ri)
        _, _, osh, lc, lr, isp, note = RULES[ri]
        parcels.append({
            "id": 0,
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(isp),
            "in_roll_2026": bool(osh == SHEET and lc in exp_lots),
            "rep_pt": list(p["rep_pt"]),
            "note": note,
            "rings": p["rings"],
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
        "dropped_non_parcels": 0,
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
    print(f"Sheet {SHEET} VERIFIED: polys={counts['polys']} (own={counts['own_sheet_polys']}, cross={counts['cross_sheet_polys']}, dropped=0) roll26={len(matched)}/{len(exp_lots)} invalid={invalid} overlaps={overlaps} missing={[m['lot'] for m in missing]}")
    for lt in sorted(exp_lots):
        ta = sum(r["taxacres"] or 0 for r in exp["lots"][lt])
        print(f"  {SHEET}-{lt:6s}: calc={by_lot.get(lt,0):7.3f} ac  tax={ta:7.2f} ac")


if __name__ == "__main__":
    main()
