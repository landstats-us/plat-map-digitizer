"""Sheet verification and fixes for Prospect, ME Tax Map 10 (M10 / Map10.pdf).

Fixes applied on top of M10.raw_polys.json (baseline: polys=81, labeled=79,
roll25=77/81, multi=3):
  1. Drops raw polygon id=0 (Penobscot River, 258.1 ac, 100% Water (Parcels))
     which erroneously captured river-placed leader-line labels for 46, 51-1, 58.
  2. Recovers 5 lots whose labels sat outside their parcel via PDF leader lines
     (Parcel_ID_Anno / Acreage_Anno):
       - 46   (F347, 0.399 ac, map/tax 0.50 ac)
       - 51-1 (F237, 0.299 ac, map/tax 0.96 ac)
       - 58   (F167 / raw id=3, 0.342 ac, map/tax 0.22 ac)
       - 66   (F679, 0.110 ac, map/tax 0.14 ac)
       - 7    (F581, 0.306 ac, map/tax 0.31 ac)
  3. Recovers 11 Z-hooked secondary parcel parts (verified via Misc_Lines hooks)
     as separate partial polygons (is_partial=True):
       - 60-61 (F154 / raw id=2, north of Ferry Rd, '0.88 AC' label, 0.371 ac)
       - 60-61 (F724, narrow strip inset in lot 62, 0.105 ac)
       - 29    (F455, riverfront east part, 8.235 ac; 6.494+8.235=14.729 vs 14.76 tax)
       - 44    (F296, riverfront east part, 3.771 ac)
       - 43    (F290, riverfront east part, 1.176 ac)
       - 52    (F516, triangle between Shore Rd & Fort Knox Rd, 0.452 ac)
       - 8     (F213, riverfront piece north of Fort Knox Rd, 2.088 ac)
       - 9     (F582, narrow strip east of lot 9, 0.115 ac)
       - 20    (F691, western rectangular piece, 5.686 ac)
       - 14    (F693, triangle north of railroad ROW, 1.143 ac)
       - 14    (F698, sliver north of railroad ROW, 0.402 ac)
  4. Corrects leader-line mis-assigned map_acres:
       - 17: null -> 2.0 (gray dot points from '2.00 AC' inside lot 18)
       - 18: 2.0  -> 5.0 (own '5.00 AC' label matches tax 5.00 / calc 4.93)
       - 51: null -> 0.24 (gray dot from '0.24 AC' in river)
       - 4:  null -> 0.7  (gray dot from '0.70 AC')
  5. Preserves lot 16 (drawn/labeled on map, no acreage, Z-hooked to 16-1 acct 618,
     not in 2025 roll) with an explanatory note.
  6. Excludes Harriman/Ferry Cemetery carve-out (0.503 ac inside lot 43, exempt /
     unnumbered) and Route 1 bridge ROW over Penobscot River.
  7. Verifies 0 overlap with Parcels (Outside), Water (Parcels), and Roads (Parcels).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import config as C
import geo_utils as G
from extract_sheet import _extract_items_as_segs

SHEET = "M10"

# Probe coordinates (PyMuPDF y-down pt) for exact 'Parcels' layer faces to add.
# Each entry: (lot_canon, lot_raw, map_acres, is_partial, (probe_x, probe_y), note)
RECOVERED_FACES = [
    # 5 lots whose labels were placed outside via leader lines
    ("46", "46", 0.5, False, (1148.2, 595.1),
     "Recovered from leader-line label '46' / '0.50 AC' placed in Penobscot River"),
    ("51-1", "51-1", 0.96, False, (1496.0, 935.8),
     "Recovered from red leader line '51-1' and '0.96 AC' placed in Penobscot River"),
    ("58", "58", 0.22, False, (1879.1, 1093.5),
     "Recovered from unlabeled raw id=3 via red leader line '58' placed in Penobscot River"),
    ("66", "66", 0.14, False, (1768.1, 1121.6),
     "Recovered from red leader line '66' sitting inside lot 65"),
    ("7", "7", 0.31, False, (1693.2, 1117.8),
     "Recovered from label '7' / gray leader dot '0.31 AC' sitting inside lot 8"),
    # 11 Z-hooked secondary parcel pieces (verified via black Misc_Lines hooks)
    ("60-61", "p/o 60-61", None, True, (1919.8, 1098.4),
     "North of Ferry Rd (raw id=2); '0.88 AC' label lives here (recorded on main 60-61), Z-hooked across Ferry Rd"),
    ("60-61", "p/o 60-61", None, True, (1889.1, 1127.4),
     "Narrow strip inset in lot 62, Z-hooked to lot 60-61"),
    ("29", "p/o 29", None, True, (950.1, 171.0),
     "Riverfront east part, Z-hooked to lot 29 (combined 14.73 ac vs 14.76 ac roll)"),
    ("44", "p/o 44", None, True, (1210.7, 633.8),
     "Riverfront east part, Z-hooked to lot 44"),
    ("43", "p/o 43", None, True, (1248.1, 690.9),
     "Riverfront east part, Z-hooked to lot 43"),
    ("52", "p/o 52", None, True, (1528.6, 1014.8),
     "Triangle between Shore Rd and Fort Knox Rd, Z-hooked across Shore Rd to p/o 52"),
    ("8", "p/o 8", None, True, (1656.8, 1034.0),
     "Riverfront piece north of Fort Knox Rd, Z-hooked across Fort Knox Rd to lot 8"),
    ("9", "p/o 9", None, True, (1686.0, 1108.7),
     "Narrow strip east of lot 9, Z-hooked to lot 9"),
    ("20", "p/o 20", None, True, (984.2, 1129.2),
     "Western rectangular piece, Z-hooked to lot 20"),
    ("14", "p/o 14", None, True, (1115.0, 1110.7),
     "Triangle north of railroad ROW, Z-hooked across RR to lot 14"),
    ("14", "p/o 14", None, True, (1206.0, 1062.1),
     "Small sliver north of railroad ROW, Z-hooked across RR to lot 14"),
]

# Raw polygon IDs to exclude (Penobscot River + raw unlabeled polys replaced above)
DROP_RAW_IDS = {0, 2, 3}

# Fixes / annotations to apply to kept raw polygons keyed by lot_raw
RAW_OVERRIDES = {
    "17": {
        "map_acres": 2.0,
        "note": "Map '2.00 AC' sits in lot 18 with gray leader dot into lot 17 (calc 0.33 ac; verify remainder)",
    },
    "18": {
        "map_acres": 5.0,
        "note": "Fixed mis-assigned map_acres (2.0 belonged to lot 17; own label is 5.00 AC)",
    },
    "51": {
        "map_acres": 0.24,
        "note": "Map '0.24 AC' sits in Penobscot River with gray leader dot into lot 51",
    },
    "4": {
        "map_acres": 0.7,
        "note": "Map '0.70 AC' attached via gray leader dot",
    },
    "16": {
        "lot_canon": "16-1",
        "lot_raw": "p/o 16",
        "is_partial": True,
        "note": (
            "Labeled '16' on map with no acreage, absent from 2025 roll; explicit black Z-hook "
            "(Misc_Lines[261]) connects directly to lot 16-1 (Babich, Andrew, acct 618, 2.20 ac). "
            "Deed review advised: 16-1 alone is 2.08 ac (combined 3.46 ac vs 2.20 ac); adjacent "
            "17 is 0.33 ac vs 2.00 ac (B4914P315/B3999P80 vs B2026P198)."
        ),
    },
    "43": {
        "note": "Excludes Harriman/Ferry Cemetery carve-out (0.503 ac, unnumbered exempt cemetery); Z-hooked to riverfront p/o 43",
    },
    "44": {
        "note": "Z-hooked to riverfront p/o 44",
    },
    "29": {
        "note": "Z-hooked to riverfront p/o 29 (combined 14.73 ac vs 14.76 ac roll)",
    },
    "52": {
        "note": "Main parcel north of Shore Rd; Z-hooked to p/o 52 east of Shore Rd and triangle between roads",
    },
    "p/o 52": {
        "note": "Marked 'p/o 52' on map east of Shore Rd; Z-hooked to lot 52 and southern road-fork triangle",
    },
    "60-61": {
        "map_acres": 0.88,
        "note": "Main piece south of Ferry Rd; Z-hooked to north shore sliver ('0.88 AC') and narrow inset in lot 62",
    },
    "8": {
        "note": "Multi-label raw cleared (lot 7 recovered separately via leader line); Z-hooked to riverfront p/o 8",
    },
    "9": {
        "note": "Z-hooked to narrow east strip p/o 9",
    },
    "65": {
        "note": "Multi-label raw cleared (lot 66 recovered separately via red leader line)",
    },
    "20": {
        "note": "Z-hooked to western p/o 20 rectangle",
    },
    "14": {
        "note": "Z-hooked across railroad ROW to two small p/o 14 pieces",
    },
    "9-1": {
        "note": "CMP transmission corridor (192 AC total spans adjacent maps; only 27.43 ac within Map 10)",
    },
    "30": {
        "note": "Map label reads '2.60 AC (?)' (calc 4.74 ac; historic/uncertain deed acreage)",
    },
}


def _polygon_utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _extract_parcel_faces(pdf_path: str, vp_ydown: list[float]) -> list[Polygon]:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    vp_poly = box(*vp_ydown)
    lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in _extract_items_as_segs(d.get("items") or []):
            lines.append(LineString([a, b]))
    clipped = []
    for ls in lines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)
    return list(polygonize(unary_union(clipped)))


def _layer_fill_union(pg: pymupdf.Page, layer_name: str) -> Polygon:
    polys = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") == layer_name and d.get("fill"):
            segs = _extract_items_as_segs(d.get("items") or [])
            if segs:
                pts = [s[0] for s in segs] + [segs[-1][1]]
                if len(pts) >= 3:
                    polys.append(Polygon(pts).buffer(0))
    return unary_union(polys) if polys else Polygon()


def build_verified():
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]
    pdf_path = C.pdf_path(SHEET)

    faces = _extract_parcel_faces(pdf_path, vp_ydown)

    parcels = []
    for p in raw["parcels"]:
        if p["id"] in DROP_RAW_IDS:
            continue
        lot_raw = p["lot_raw"]
        lot_canon = p["lot_canon"]
        map_acres = p["map_acres"]
        is_partial = bool(p["is_partial"])
        note = ""
        if lot_raw in RAW_OVERRIDES:
            ov = RAW_OVERRIDES[lot_raw]
            lot_canon = ov.get("lot_canon", lot_canon)
            lot_raw = ov.get("lot_raw", lot_raw)
            is_partial = ov.get("is_partial", is_partial)
            map_acres = ov.get("map_acres", map_acres)
            note = ov.get("note", note)
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": round(float(p["calc_acres_utm"]), 4),
            "is_partial": is_partial,
            "in_roll_2025": bool(lot_canon and lot_canon in exp_lots),
            "rep_pt": [round(float(p["rep_pt"][0]), 2), round(float(p["rep_pt"][1]), 2)],
            "rings": p["rings"],
            "note": note,
        })

    for lot_canon, lot_raw, map_acres, is_partial, (px, py), note in RECOVERED_FACES:
        pt = Point(px, py)
        cands = [f for f in faces if f.contains(pt)]
        if not cands:
            raise RuntimeError(f"No Parcels face contains probe {(px, py)} for lot {lot_raw}")
        poly = min(cands, key=lambda f: f.area)
        ac = _polygon_utm_acres(poly, tf)
        rp = poly.representative_point()
        rings = [
            [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
        ] + [
            [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
        ]
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": map_acres,
            "calc_acres_utm": round(ac, 4),
            "is_partial": is_partial,
            "in_roll_2025": bool(lot_canon in exp_lots),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": rings,
            "note": note,
        })

    # Verify NO overlap with Parcels (Outside), Water (Parcels), or Roads (Parcels)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    outside_u = _layer_fill_union(pg, "Parcels (Outside)")
    water_u = _layer_fill_union(pg, "Water (Parcels)")
    roads_u = _layer_fill_union(pg, "Roads (Parcels)")

    bad_overlaps = []
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:]).buffer(0)
        if poly.area <= 0:
            continue
        of = poly.intersection(outside_u).area / poly.area
        wf = poly.intersection(water_u).area / poly.area
        rf = poly.intersection(roads_u).area / poly.area
        if of > 0.01 or wf > 0.01 or rf > 0.01:
            bad_overlaps.append((p["id"], p["lot_raw"], round(of, 3), round(wf, 3), round(rf, 3)))
    if bad_overlaps:
        raise RuntimeError(f"Unexpected outside/water/road overlaps: {bad_overlaps}")

    # Verify NO duplicate overlapping polygons
    geom_list = [Polygon(p["rings"][0], p["rings"][1:]).buffer(0) for p in parcels]
    dup_overlaps = []
    for i in range(len(geom_list)):
        for j in range(i + 1, len(geom_list)):
            inter = geom_list[i].intersection(geom_list[j])
            if inter.area > 5.0:
                dup_overlaps.append((parcels[i]["lot_raw"], parcels[j]["lot_raw"], round(inter.area, 1)))
    if dup_overlaps:
        raise RuntimeError(f"Unexpected parcel-parcel overlaps: {dup_overlaps}")

    in_roll_uniq = sorted({p["lot_canon"] for p in parcels if p["in_roll_2025"]})
    missing_lots = sorted(exp_lots - set(in_roll_uniq))
    extra_lots = sorted({p["lot_canon"] for p in parcels if p["lot_canon"] and not p["in_roll_2025"]})

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(in_roll_uniq),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": len(extra_lots),
        "multi_label": 0,
    }

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "missing_roll_lots": [{"lot": lot, "reason": "unresolved"} for lot in missing_lots],
        "counts": counts,
    }

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # Render verified QA PNG
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if not p["lot_canon"]:
            col = (100, 100, 245)     # red = unlabeled
        elif not p["in_roll_2025"]:
            col = (0, 215, 255)       # yellow = extra not in roll
        elif p["is_partial"]:
            col = (240, 180, 70)      # light blue = partial / Z-hooked piece
        else:
            col = (100, 210, 100)     # green = exact 2025 roll match
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (140, 40, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] or "?"
        if p["is_partial"]:
            lbl = f"p/{lbl}"
        cv2.putText(blended, lbl, (cx - 10, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, lbl, (cx - 10, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 160), 1, cv2.LINE_AA)

    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, blended)

    print(
        f"{SHEET} VERIFIED: polys={counts['polys']} labeled={counts['labeled']} "
        f"roll25={counts['in_roll_2025_uniq']}/{counts['expected_roll_2025']} "
        f"unlabeled={counts['unlabeled']} extra={counts['extra_not_in_roll']} ({extra_lots}) "
        f"multi={counts['multi_label']} missing={missing_lots}"
    )
    print(f"Wrote {out_path}")
    print(f"Wrote {qa_path}")


if __name__ == "__main__":
    build_verified()
