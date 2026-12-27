"""Reproducible verification and fix script for Montville, ME Tax Map 36.

Sheet 36 is a corner sheet whose eastern side is Searsmont (outside Montville).
It has 0 sheet-36-owned tax-roll accounts and 3 cross-sheet partial parcels:
  - raw #1 (11.709 ac) -> 37-12-2 (Whispering Pines MHP; Z-hook across dashed 307.43' line)
  - raw #2 ( 8.028 ac) -> 30-4
  - raw #3 ( 0.431 ac) -> 37-12-1-1 (printed '37-12.1'; 2026 roll splits 12-1 into 12-1-1 & 12-1-2)
  - raw #0 (636.585 ac) -> dropped (Searsmont / outside Montville)
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "36"
MAP_NUM = "36"
MAP_CODE = "036"

LABELS: dict[int, tuple[str, str, str, bool, str]] = {
    1: ("37", "12-2", "37-12.2", True, "Z-hook across dashed 307.43' line links both sides; Whispering Pines MHP parent lot"),
    2: ("30", "4", "30-4", True, ""),
    3: ("37", "12-1-1", "37-12.1", True, "Map prints 37-12.1; 2026 roll splits 12-1 into 37-12-1-1 (59.4 ac) and 37-12-1-2 (4.2 ac)"),
}


def _load_roll_acres() -> dict[str, float | None]:
    roll = json.load(open(C.TAX_ROLL_JSON))
    out: dict[str, float | None] = {}
    for r in roll["records"]:
        pid = r.get("parcelid")
        if pid:
            out[pid.upper()] = r.get("taxacres")
    return out


def _utm_acres(rings: list, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    holes = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _validate_and_render(parcels: list[dict], roll_ac: dict[str, float | None]) -> None:
    geoms = []
    for p in parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        if not g.is_valid or g.is_empty:
            raise AssertionError(f"Invalid/empty polygon: {p}")
        geoms.append(g)
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            inter = geoms[i].intersection(geoms[j])
            if not inter.is_empty and inter.area > 1.0:
                raise AssertionError(f"Overlap {inter.area:.1f} px^2 between {parcels[i]['lot_canon']} and {parcels[j]['lot_canon']}")

    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [(170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230)]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (230, 200, 230) if p["owner_sheet"] != SHEET else palette[i % len(palette)]
        cv2.fillPoly(overlay, [pts], col)
        edge_col = (160, 0, 160) if p["owner_sheet"] != SHEET else (160, 60, 0)
        cv2.polylines(vis, [pts], True, edge_col, 2)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for i, p in enumerate(parcels):
        rp = geoms[i].representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{p['owner_sheet']}-{p['lot_canon']}*" if p["is_partial"] else p["lot_canon"]
        tag = f"{lbl} ({p['calc_acres_utm']:.2f}ac)"
        cv2.putText(blended, tag, (max(4, cx - 38), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 38), max(16, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 0, 120), 1, cv2.LINE_AA)
    cv2.putText(blended, f"Map {SHEET} verified: {len(parcels)} parcels (0 owned, 3 cross-sheet partials); rest is Searsmont", (20, 1175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{SHEET}_verified.png"), blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    roll_ac = _load_roll_acres()
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    parcels = []
    for p in raw["polys"]:
        pid = p["id"]
        if pid not in LABELS:
            continue
        osh, lc, lraw, is_part, note = LABELS[pid]
        ac_utm = round(_utm_acres(p["rings"], tf), 3)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": ac_utm,
            "is_partial": is_part,
            "note": note,
            "rings": p["rings"],
        })
    _validate_and_render(parcels, roll_ac)
    out = {"sheet": SHEET, "map_num": MAP_NUM, "map_code": MAP_CODE, "parcels": parcels}
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out, f)
    print(f"Sheet {SHEET}: wrote {len(parcels)} parcels (0 invalid, 0 overlaps)")
    for p in parcels:
        tac = roll_ac.get(f"{int(p['owner_sheet'])}-{p['lot_canon']}".upper())
        print(f"  {p['owner_sheet']}-{p['lot_canon']:10s} partial={str(p['is_partial']):5s} utm={p['calc_acres_utm']:6.3f} tax={tac}")


if __name__ == "__main__":
    main()
