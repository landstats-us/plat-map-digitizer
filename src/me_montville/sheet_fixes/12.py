"""Reproducible verification and fix script for Montville, ME Tax Map 12.

Map 12 is a tiny corner of Montville along the Freedom town line (0 native tax-roll lots).
All 6 genuine polygons are cross-sheet partials belonging to maps 11, 15, and 16.
Raw poly #0 (633.088 ac, Freedom) is dropped as outside town.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "12"
DROPS = {
    0: "outside town (Freedom)",
}
# raw_id -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
LABELS = {
    1: ("15", "2", "15-2", True, "cross-sheet partial, north of 16-1 line"),
    2: ("16", "1", "16-1", True, "cross-sheet partial, south of 15-2 line"),
    3: ("11", "7", "11-7", True, "cross-sheet partial"),
    4: ("15", "2", "p/o 15-2", True, "cross-sheet partial NE of 15-2/16-1 line, south of Sheepscot River"),
    5: ("16", "1", "p/o 16-1", True, "cross-sheet partial SW of 15-2/16-1 line, north of Sheepscot River"),
    6: ("15", "2", "p/o 15-2", True, "cross-sheet partial NE of 15-2/16-1 line, south of Sheepscot River"),
}


def _poly_utm(rings: list, tf: dict) -> Polygon:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in rings[0]]
    holes = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in rings[1:]]
    p = Polygon(ext, holes)
    return p if p.is_valid else p.buffer(0)


def _render_qa(parcels: list[dict], out_path: str) -> None:
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = {
        "11": (180, 225, 180),
        "15": (225, 200, 165),
        "16": (210, 185, 230),
    }
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = palette.get(p["owner_sheet"], (200, 220, 220))
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (0, 110, 200), 2)
    blended = cv2.addWeighted(overlay, 0.38, vis, 0.62, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        tag = f"{p['owner_sheet']}-{p['lot_canon']} ({p['calc_acres_utm']:.2f})"
        cv2.putText(blended, tag, (max(4, cx - 38), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(4, cx - 38), max(14, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 50, 140), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    raw_ids = {p["id"] for p in raw["polys"]}
    assert raw_ids == set(LABELS) | set(DROPS), f"Unaccounted IDs: {raw_ids ^ (set(LABELS) | set(DROPS))}"

    parcels = []
    utm_geoms = []
    for p in raw["polys"]:
        pid = p["id"]
        if pid in DROPS:
            continue
        osh, lc, lraw, is_part, note = LABELS[pid]
        g = _poly_utm(p["rings"], tf)
        assert g.is_valid and not g.is_empty, f"Invalid geom for raw #{pid}"
        utm_geoms.append(g)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": None,
            "calc_acres_utm": round(g.area / 4046.8564224, 3),
            "is_partial": is_part,
            "note": note,
            "rings": p["rings"],
        })

    # Verify 0 invalid, 0 overlaps > 1 m2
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


if __name__ == "__main__":
    main()
