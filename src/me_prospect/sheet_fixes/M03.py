"""M03 (Map3.pdf) verification & fix script for Prospect, ME tax-map digitization.

Reads data/prospect/work/M03.raw_polys.json and M03.expected_roll.json, re-polygonizes
the 'Parcels' vector layer from Map3.pdf to recover 7 genuine in-map parcel faces missed
by extract_sheet.py, reassigns historic/hooked '36-3' to '36-1', writes
data/prospect/work/M03.verified.json, and renders qa/prospect/M03_verified.png.

Key findings on M03:
  1. extract_sheet.py bug: PO_OTHER_MAP_RE uses re.I, so lowercase in-map 'p/o 19-1'
     and 'p/o 10-1' labels (14 pt, white fill, parcel-hooked across P/O 10-9-1) were
     misclassified as outside-map 'P/O M-L' labels and dropped.
       - p/o 19-1: 13.3737 ac (with 19-1 north 6.93 ac = 20.30 ac vs 20.0 ac taxed, 1.02x!)
       - p/o 10-1:  1.8133 ac (with 10-1 north 16.85 ac = 18.66 ac vs 13.0 ac taxed)
  2. Four parcel-hooked unlabelled in-map white polygons were dropped by extract_sheet.py:
       - p/o 19 (2.3024 ac): south of P/O 10-9-1, black Misc_Lines hook to lot 19.
       - p/o 25 (1.3973 ac): east of Blanket Ln / west of 24-2, hook across Blanket Ln to lot 25.
       - p/o 1  (0.6872 ac): between S. Branch Marsh River & Fort Knox Rd, chained hooks to 1 and south p/o 1.
       - p/o 1  (4.4994 ac): south of Fort Knox Rd / west of Carley Brook, chained hooks to 1 and p/o 1.
  3. One unhooked 0.5381 ac white parcel-layer sliver east of Carley Brook and west of the
     straight lot 32/34 deed line is assigned as p/o 1 (possible CMP/lot 32 boundary overlap).
  4. Lot '36-3' (6.96 ac, no acreage label, absent from 2025 roll) is connected by a parcel
     hook across the 645' line to '36-1' (6.93 ac, Timothy Rego, 13.6 ac taxed; sum = 13.89 ac, 1.02x).
     Reassigned lot_canon='36-1', lot_raw='36-3', is_partial=True, in_roll_2025=True.
  5. Note: Map 3 also has 3 multi-part lots already extracted cleanly:
       - lot 1 (State of Maine, 266 ac): 3 raw parts + 4 recovered (incl. 29.70 ac Marsh River /
         Colson Stream buffer face#35 tied by 3 Misc_Lines hooks) = 7 parts on Map 3.
       - lot 10 (Sawtelle, 20 ac): 2 parts (10, p/o 10 across P/O 10-9-1 CMP corridor).
       - lot 41 (Clements, 83 ac): 2 parts (41, p/o 41 across Carley Brook).
     Unlotted white face#141 (13.31 ac) south of Fort Knox Rd is Aroostook Railroad ROW (excluded).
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C  # noqa: E402
import geo_utils as G  # noqa: E402
from extract_sheet import _extract_items_as_segs  # noqa: E402

SHEET = "M03"

# Seed points inside the 7 genuinely in-map white 'Parcels' faces missed by extract_sheet.py.
RECOVERED_FACES = [
    {
        "seed": (1703.28, 771.55),
        "lot_canon": "19-1",
        "lot_raw": "p/o 19-1",
        "is_partial": True,
        "note": (
            "Recovered in-map 'p/o 19-1' (14 pt red label, missed because PO_OTHER_MAP_RE "
            "uses re.I); parcel-hooked across P/O 10-9-1 RR to 19-1. "
            "6.93 + 13.37 = 20.30 ac vs 20.0 ac taxed (1.02x)."
        ),
    },
    {
        "seed": (1961.42, 705.30),
        "lot_canon": "10-1",
        "lot_raw": "p/o 10-1",
        "is_partial": True,
        "note": (
            "Recovered in-map 'p/o 10-1' (14 pt vertical red label, missed because "
            "PO_OTHER_MAP_RE uses re.I); parcel-hooked across P/O 10-9-1 RR to 10-1. "
            "16.85 + 1.81 = 18.66 ac vs 13.0 ac taxed."
        ),
    },
    {
        "seed": (1218.0, 886.8),
        "lot_canon": "19",
        "lot_raw": None,
        "is_partial": True,
        "note": (
            "Recovered unlabelled white parcel-layer wedge south of P/O 10-9-1 RR; "
            "Misc_Lines parcel hook directly ties it across RR to lot 19 (4.67 ac taxed)."
        ),
    },
    {
        "seed": (1278.8, 1503.0),
        "lot_canon": "25",
        "lot_raw": None,
        "is_partial": True,
        "note": (
            "Recovered unlabelled white parcel-layer triangle east of Blanket Ln / west "
            "of 24-2 / north of Stockton Springs; parcel hook across Blanket Ln ties it to lot 25."
        ),
    },
    {
        "seed": (679.8, 668.4),
        "lot_canon": "1",
        "lot_raw": None,
        "is_partial": True,
        "note": (
            "Recovered unlabelled white parcel-layer tract between S. Branch Marsh River "
            "and Fort Knox Rd (Rt 174); chained parcel hooks tie it to lot 1 and south p/o 1."
        ),
    },
    {
        "seed": (698.0, 715.2),
        "lot_canon": "1",
        "lot_raw": None,
        "is_partial": True,
        "note": (
            "Recovered unlabelled white parcel-layer tract south of Fort Knox Rd (Rt 174) "
            "and west/north of Carley Brook; chained parcel hooks tie it to lot 1 and p/o 1."
        ),
    },
    {
        "seed": (748.3, 948.5),
        "lot_canon": "1",
        "lot_raw": None,
        "is_partial": True,
        "note": (
            "Recovered unhooked white parcel-layer sliver (0.54 ac) east of Carley Brook "
            "and west of the straight deed line of lots 32/34; assigned p/o 1 "
            "(possible CMP/lot 32 boundary overlap)."
        ),
    },
    {
        "seed": (860.0, 260.0),
        "lot_canon": "1",
        "lot_raw": "p/o 1 (Marsh River buffer)",
        "is_partial": True,
        "note": (
            "Recovered white Marsh River / Colson Stream buffer corridor (face#35, 29.70 ac, "
            "0% Water fill); tied to lot 1 by 3 Misc_Lines parcel hooks and independently "
            "labeled P/O 3-1 on Map 6."
        ),
    },
]

# Extra notes for multi-part or high-discrepancy existing parcels.
EXISTING_NOTES = {
    "1": "Multi-part State of Maine parcel (266 ac total across Map 3 [7 parts, 121.63 ac], Map 6, Map 8, Map 9, Map 11 [98.69 ac], and Map 12).",
    "10": "Multi-part parcel split by P/O 10-9-1 CMP corridor; 9.87 + 16.28 = 26.15 ac vs 20.0 ac taxed (1.31x).",
    "41": "Multi-part parcel split by Carley Brook; 43.46 + 46.81 = 90.27 ac vs 83.0 ac taxed (1.09x).",
    "3": "Clean single-label vector polygon; GIS 15.21 ac vs 8.40 ac taxed (1.81x, historic acreage diff).",
    "15": "Clean single-label vector polygon; GIS 1.16 ac vs 0.61 ac taxed (1.91x, historic acreage diff).",
    "11": "Clean single-label vector polygon; GIS 27.22 ac vs 19.0 ac taxed (1.43x, historic acreage diff).",
    "43": "Clean single-label vector polygon; GIS 1.28 ac vs 1.90 ac taxed (0.68x, historic acreage diff).",
    "17-1": "44.39 ac on Map 3 (Map 4's 'P/O 3-17-1' 27.00 ac lies completely inside M03); 132.0 ac roll figure appears historic/pre-subdivision.",
    "19": "Part of Harriman cluster; GIS 11.29 ac + 2.30 ac hooked wedge = 13.59 ac vs 4.67 ac taxed.",
    "12": "0 ac / $0 value CMP corridor parcel (extends onto Maps 4, 9, 10).",
    "10-2": "0 ac / $0 value CMP corridor parcel.",
    "32": "0 ac / $0 value CMP corridor parcel (extends onto Map 12).",
}


def _polygonize_parcels_layer(pdf_path: str, vp_ydown: list[float]) -> list[Polygon]:
    vp_poly = box(*vp_ydown)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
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


def _poly_area_acres_utm(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    rings = [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
    for h in poly.interiors:
        rings.append([[round(x, 2), round(y, 2)] for x, y in h.coords])
    return rings


def _render_qa(pdf_path: str, parcels: list[dict], out_png: str, recovered_ids: set[int]):
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["id"] in recovered_ids:
            col = (255, 200, 0)      # cyan-blue = recovered missing face!
        elif p["lot_raw"] == "36-3":
            col = (0, 200, 255)      # orange-gold = reassigned 36-3 -> 36-1!
        elif p["is_partial"]:
            col = (140, 230, 140)    # light green = partial / p/o in-roll
        elif p["in_roll_2025"]:
            col = (90, 200, 90)      # green = exact roll match
        else:
            col = (100, 100, 240)    # red = extra / not in roll
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.polylines(img, [hpts], True, (160, 60, 0), 1)

    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = p["lot_canon"] or "?"
        if p["id"] in recovered_ids:
            lbl = f"+{lbl}"
        elif p["lot_raw"] == "36-3":
            lbl = f"{lbl}*"
        cv2.putText(
            blended, lbl, (cx - 12, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160), 1, cv2.LINE_AA,
        )
    # Compact legend in open Stockton Springs space at bottom-right of map frame
    lx, ly = 1390, 1160
    cv2.rectangle(blended, (lx - 10, ly - 22), (lx + 260, ly + 96), (255, 255, 255), -1)
    cv2.rectangle(blended, (lx - 10, ly - 22), (lx + 260, ly + 96), (120, 120, 120), 1)
    cv2.putText(blended, "M03 VERIFIED LEGEND", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    items = [
        ((90, 200, 90), "Exact 2025 roll match"),
        ((140, 230, 140), "p/o partial (in roll)"),
        ((255, 200, 0), "+ Recovered missed face (7)"),
        ((0, 200, 255), "* Reassigned 36-3 -> 36-1"),
    ]
    for i, (col, text) in enumerate(items):
        yy = ly + 22 + i * 20
        cv2.rectangle(blended, (lx, yy - 12), (lx + 16, yy + 2), col, -1)
        cv2.rectangle(blended, (lx, yy - 12), (lx + 16, yy + 2), (80, 80, 80), 1)
        cv2.putText(blended, text, (lx + 24, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.imwrite(out_png, blended)


def main():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    pdf_path = C.pdf_path(SHEET)

    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = set(exp["lots"].keys())

    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]

    verified_parcels = []
    for p in raw["parcels"]:
        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        is_partial = bool(p["is_partial"])
        note = None

        if lot_raw == "36-3":
            lot_canon = "36-1"
            is_partial = True
            note = (
                "Map label '36-3' (no acreage; absent from 2025 roll); parcel-hooked "
                "across 645' line to 36-1 (Timothy Rego). "
                "6.93 + 6.96 = 13.89 ac vs 13.6 ac taxed (1.02x)."
            )
        elif lot_canon in EXISTING_NOTES:
            note = EXISTING_NOTES[lot_canon]

        in_roll = bool(lot_canon and lot_canon in exp_lots)
        verified_parcels.append({
            "id": len(verified_parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": is_partial,
            "in_roll_2025": in_roll,
            "rep_pt": p["rep_pt"],
            "rings": p["rings"],
            "note": note,
        })

    # Recover the 7 missed white in-map parcel faces.
    faces = _polygonize_parcels_layer(pdf_path, vp_ydown)
    existing_polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in verified_parcels]
    recovered_ids = set()

    for spec in RECOVERED_FACES:
        pt = Point(*spec["seed"])
        hits = [f for f in faces if f.contains(pt)]
        if len(hits) != 1:
            raise RuntimeError(f"Expected exactly 1 face for seed {spec['seed']} ({spec['lot_canon']}), got {len(hits)}")
        f = hits[0]
        rp = f.representative_point()
        # Sanity check: must not duplicate an existing polygon.
        if any(ep.contains(rp) and abs(ep.area - f.area) < 1.0 for ep in existing_polys):
            raise RuntimeError(f"Recovered face for {spec['seed']} duplicates an existing polygon!")
        ac = _poly_area_acres_utm(f, tf)
        pid = len(verified_parcels)
        recovered_ids.add(pid)
        verified_parcels.append({
            "id": pid,
            "lot_canon": spec["lot_canon"],
            "lot_raw": spec["lot_raw"],
            "map_acres": None,
            "calc_acres_utm": round(ac, 4),
            "is_partial": spec["is_partial"],
            "in_roll_2025": spec["lot_canon"] in exp_lots,
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": _poly_to_rings(f),
            "note": spec["note"],
        })
        existing_polys.append(f)

    matched_lots = {p["lot_canon"] for p in verified_parcels if p["in_roll_2025"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_roll_lots = [{"lot": lt, "reason": "unmapped"} for lt in missing_lots]
    extra_not_in_roll = sum(1 for p in verified_parcels if p["lot_canon"] and not p["in_roll_2025"])
    unlabeled = sum(1 for p in verified_parcels if not p["lot_canon"])

    counts = {
        "polys": len(verified_parcels),
        "labeled": sum(1 for p in verified_parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(matched_lots),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": unlabeled,
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
    }

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": verified_parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": counts,
    }
    with open(out_json, "w") as f:
        json.dump(out, f)

    _render_qa(pdf_path, verified_parcels, out_png, recovered_ids)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_png}")
    print("Counts:", counts)
    print("Recovered 7 faces:")
    for pid in sorted(recovered_ids):
        p = verified_parcels[pid]
        print(f"  id={p['id']:2d} canon={p['lot_canon']:>5s} raw={str(p['lot_raw']):>8s} ac={p['calc_acres_utm']:7.4f} rep={p['rep_pt']}")


if __name__ == "__main__":
    main()
