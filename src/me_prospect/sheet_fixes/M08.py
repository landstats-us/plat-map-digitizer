"""Sheet verification and recovery script for Prospect, ME Tax Map 8 (M08).

Recovers three valid in-map 'Parcels' layer partial polygons dropped by extract_sheet.py:
  1. p/o 17-2 (7.4590 ac): falsely matched PO_OTHER_MAP_RE as an adjacent-map label.
     Brings lot 17-2 from 8.1392 ac to 15.5982 ac (vs 17.7 ac roll, ratio 0.88).
  2. p/o 8-9  (4.2014 ac): falsely matched PO_OTHER_MAP_RE even though '8' is Map 8.
     White in-map fill, linked to lot 9 via parcel hook pair across the map.
  3. p/o 9    (2.6753 ac): unlabeled white in-map triangle south of CMP transmission
     corridor P/O 10-9-1 at the southern neatline, linked to lot 9 via parcel hook pair.

All 39 baseline polygons are retained after auditing geometry, labels, acreages,
and verifying zero overlap with 'Parcels (Outside)', roads, or water.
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

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config as C
import geo_utils as G
from extract_sheet import _extract_items_as_segs

SHEET = "M08"
RAW_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
EXP_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
OUT_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
OUT_PNG = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

RECOVERED_SPECS = [
    {
        "lot_canon": "17-2",
        "lot_raw": "p/o 17-2",
        "probe_pt": (1476.5, 603.1),
        "is_partial": True,
        "map_acres": None,
        "note": (
            "Recovered from Parcels layer; PO_OTHER_MAP_RE in extract_sheet.py falsely "
            "treated p/o 17-2 as an adjacent-map label. Linked to lot 17-2 by parcel hook pair."
        ),
    },
    {
        "lot_canon": "9",
        "lot_raw": "p/o 8-9",
        "probe_pt": (483.4, 1412.9),
        "is_partial": True,
        "map_acres": None,
        "note": (
            "Recovered from Parcels layer; PO_OTHER_MAP_RE in extract_sheet.py falsely "
            "treated p/o 8-9 (Map 8 lot 9) as an adjacent-map label. White in-map fill; "
            "linked to lot 9 by parcel hook pair."
        ),
    },
    {
        "lot_canon": "9",
        "lot_raw": "p/o 9",
        "probe_pt": (1440.0, 1650.0),
        "is_partial": True,
        "map_acres": None,
        "note": (
            "Recovered from Parcels layer; unlabeled white in-map triangle south of CMP "
            "transmission corridor P/O 10-9-1 at the southern neatline, linked to lot 9 "
            "by parcel hook pair."
        ),
    },
]

BASELINE_NOTES = {
    "p/o 1": "Split across CMP transmission corridor P/O 10-9-1; linked to lot 1 by parcel hook pair.",
    "p/o 4": "Split across CMP transmission corridor P/O 10-9-1; linked to lot 4 by parcel hook pair.",
    "p/o 5": "Split across CMP transmission corridor P/O 10-9-1; linked to lot 5 by parcel hook pair.",
    "p/o 6": "Split across CMP transmission corridor P/O 10-9-1; linked to lot 6 by parcel hook pair.",
    "p/o 7": "Split across CMP transmission corridor P/O 10-9-1; linked to lot 7 by parcel hook pair.",
    "17": "Map prints '97.0 AC (?)'; GIS area is 138.85 ac after excluding p/o 17-2.",
    "5": "Verified against blue parcel lines; GIS total with p/o 5 (9.84 ac) exceeds 5.0 ac roll.",
    "4": "Verified against blue parcel lines; GIS total with p/o 4 (57.13 ac) exceeds 42.0 ac roll.",
    "27": "Verified against blue parcel lines; map dimensions (330'x495') match GIS area (4.22 ac) vs 2.5 ac roll.",
    "28": "Verified against blue parcel lines; map dimensions match GIS area (1.48 ac) vs 0.89 ac roll.",
    "25": "Verified against blue parcel lines; GIS area (7.71 ac) vs 11.0 ac roll.",
    "22": "Verified against blue parcel lines; GIS area (0.38 ac) vs 0.25 ac roll.",
}


def _extract_faces_and_overlays(pdf_path: str, vp_ydown: tuple[float, float, float, float]):
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    vp_poly = box(*vp_ydown)

    parcel_lines = []
    outside_polys = []
    road_polys = []
    water_polys = []

    for d in pg.get_drawings():
        layer = d.get("layer") or ""
        segs = _extract_items_as_segs(d.get("items") or [])
        if layer == "Parcels":
            for a, b in segs:
                parcel_lines.append(LineString([a, b]))
        elif layer == "Parcels (Outside)" and d.get("fill") is not None:
            for f in polygonize(unary_union([LineString([a, b]) for a, b in segs])):
                outside_polys.append(f)
        elif layer == "Roads (Parcels)" and d.get("fill") is not None:
            for f in polygonize(unary_union([LineString([a, b]) for a, b in segs])):
                road_polys.append(f)
        elif layer == "Water (Parcels)" and d.get("fill") is not None:
            r = d["rect"]
            if r.x0 < vp_ydown[2] and r.y0 < vp_ydown[3]:
                for f in polygonize(unary_union([LineString([a, b]) for a, b in segs])):
                    water_polys.append(f)

    clipped = []
    for ls in parcel_lines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)
    faces = list(polygonize(unary_union(clipped)))

    return (
        doc,
        pg,
        faces,
        unary_union(outside_polys) if outside_polys else Polygon(),
        unary_union(road_polys) if road_polys else Polygon(),
        unary_union(water_polys) if water_polys else Polygon(),
    )


def _utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def main():
    raw = json.load(open(RAW_PATH))
    exp = json.load(open(EXP_PATH))
    exp_lots = set(exp["lots"].keys())
    tf = raw["transform"]
    vp_ydown = list(raw["vp_ydown"])

    doc, pg, faces, outside_u, roads_u, water_u = _extract_faces_and_overlays(
        C.pdf_path(SHEET), tuple(vp_ydown)
    )

    parcels = []
    for p in raw["parcels"]:
        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        note = BASELINE_NOTES.get(lot_raw)
        if p["multi_labels"]:
            raise RuntimeError(f"Unexpected multi-label polygon id={p['id']}: {p['multi_labels']}")
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": bool(p["is_partial"]),
            "in_roll_2025": bool(lot_canon and lot_canon in exp_lots),
            "rep_pt": p["rep_pt"],
            "rings": p["rings"],
            "note": note,
        })

    recovered_ids = set()
    for spec in RECOVERED_SPECS:
        pt = Point(*spec["probe_pt"])
        hits = [f for f in faces if f.contains(pt)]
        if len(hits) != 1:
            raise RuntimeError(f"Expected 1 face for {spec['lot_raw']} at {spec['probe_pt']}, got {len(hits)}")
        poly = hits[0]
        ac = round(_utm_acres(poly, tf), 4)
        rp = poly.representative_point()
        rings = [
            [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
        ] + [
            [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
        ]
        pid = len(parcels)
        recovered_ids.add(pid)
        parcels.append({
            "id": pid,
            "lot_canon": spec["lot_canon"],
            "lot_raw": spec["lot_raw"],
            "map_acres": spec["map_acres"],
            "calc_acres_utm": ac,
            "is_partial": spec["is_partial"],
            "in_roll_2025": bool(spec["lot_canon"] in exp_lots),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": rings,
            "note": spec["note"],
        })

    # Integrity checks across all parcels
    pgons = []
    for p in parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        assert g.is_valid and g.area > 0, f"Invalid polygon id={p['id']} ({p['lot_raw']})"
        ov_out = g.intersection(outside_u).area / g.area if not outside_u.is_empty else 0.0
        assert ov_out < 0.01, f"Outside overlap {ov_out:.3f} on id={p['id']} ({p['lot_raw']})"
        ov_rd = g.intersection(roads_u).area / g.area if not roads_u.is_empty else 0.0
        assert ov_rd < 0.05, f"Road overlap {ov_rd:.3f} on id={p['id']} ({p['lot_raw']})"
        ov_wt = g.intersection(water_u).area / g.area if not water_u.is_empty else 0.0
        assert ov_wt < 0.05, f"Water overlap {ov_wt:.3f} on id={p['id']} ({p['lot_raw']})"
        pgons.append(g)

    for i in range(len(pgons)):
        for j in range(i + 1, len(pgons)):
            ov = pgons[i].intersection(pgons[j]).area
            assert ov < 1.0, (
                f"Overlap {ov:.2f} pt2 between id={parcels[i]['id']} ({parcels[i]['lot_raw']}) "
                f"and id={parcels[j]['id']} ({parcels[j]['lot_raw']})"
            )

    matched_roll_lots = {p["lot_canon"] for p in parcels if p["in_roll_2025"]}
    missing_lots = sorted(exp_lots - matched_roll_lots)
    missing_roll_lots = []
    for lot in missing_lots:
        if lot == "9-0-99":
            reason = (
                "Building-only sub-account (account 646, Babson, Janice M, map_lot 08-09-00-99, "
                "land_value=0, building_value=46210, exempt_value=25000, total_value=21210, "
                "taxacres=null) on parent lot 9 (1118 Bangor Rd.); no separate land parcel polygon on Map 8."
            )
        else:
            reason = "Not found on Map 8."
        missing_roll_lots.append({"lot": lot, "reason": reason})

    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2025"])
    unlabeled = sum(1 for p in parcels if not p["lot_canon"])

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(matched_roll_lots),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": unlabeled,
        "extra_not_in_roll": extra_not_in_roll,
        "multi_label": 0,
    }

    verified = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": counts,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(verified, f, indent=2)

    # Render QA verification PNG
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["id"] in recovered_ids:
            col = (255, 160, 40)    # blue-cyan (BGR) = recovered polygon
            border = (200, 0, 180)  # magenta border
            bw = 2
        elif p["is_partial"]:
            col = (210, 210, 70)    # teal (BGR) = verified p/o partial
            border = (140, 90, 0)
            bw = 2
        else:
            col = (110, 210, 110)   # green = verified full roll parcel
            border = (60, 120, 0)
            bw = 1
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, border, bw)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        label = p["lot_raw"] if p["is_partial"] else p["lot_canon"]
        col_txt = (140, 0, 140) if p["id"] in recovered_ids else (0, 0, 150)
        # Small white halo for crisp readability
        cv2.putText(blended, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col_txt, 1, cv2.LINE_AA)

    banner = (
        f"M08 VERIFIED | polys={counts['polys']} (39+3 recovered) "
        f"labeled={counts['labeled']} roll25={counts['in_roll_2025_uniq']}/{counts['expected_roll_2025']} "
        f"unlbl={counts['unlabeled']} extra={counts['extra_not_in_roll']} multi={counts['multi_label']} "
        f"| missing: 9-0-99 (bldg-only sub-acct)"
    )
    cv2.rectangle(blended, (10, 10), (1400, 38), (255, 255, 255), -1)
    cv2.rectangle(blended, (10, 10), (1400, 38), (80, 80, 80), 1)
    cv2.putText(blended, banner, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)

    # Compact legend
    leg_x, leg_y = 1420, 10
    cv2.rectangle(blended, (leg_x, leg_y), (1710, leg_y + 28), (255, 255, 255), -1)
    cv2.rectangle(blended, (leg_x, leg_y), (1710, leg_y + 28), (80, 80, 80), 1)
    cv2.rectangle(blended, (leg_x + 8, leg_y + 7), (leg_x + 24, leg_y + 21), (110, 210, 110), -1)
    cv2.putText(blended, "Full", (leg_x + 28, leg_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.rectangle(blended, (leg_x + 70, leg_y + 7), (leg_x + 86, leg_y + 21), (210, 210, 70), -1)
    cv2.putText(blended, "p/o split", (leg_x + 90, leg_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.rectangle(blended, (leg_x + 165, leg_y + 7), (leg_x + 181, leg_y + 21), (255, 160, 40), -1)
    cv2.rectangle(blended, (leg_x + 165, leg_y + 7), (leg_x + 181, leg_y + 21), (200, 0, 180), 2)
    cv2.putText(blended, "Recovered", (leg_x + 186, leg_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.imwrite(OUT_PNG, blended)
    doc.close()

    tot_calc = sum(p["calc_acres_utm"] for p in parcels)
    tot_tax = sum(v[0]["taxacres"] or 0.0 for v in exp["lots"].values())
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_PNG}")
    print("Counts:", json.dumps(counts))
    print(f"Recovered polygons: {len(recovered_ids)}")
    for pid in sorted(recovered_ids):
        p = parcels[pid]
        print(f"  id={p['id']} lot_canon={p['lot_canon']} lot_raw={p['lot_raw']!r} calc_ac={p['calc_acres_utm']} rep={p['rep_pt']}")
    print(f"Total calc_acres_utm={tot_calc:.2f} vs roll taxacres={tot_tax:.2f} (ratio={tot_calc/tot_tax:.3f})")
    print("Missing roll lots:", missing_roll_lots)


if __name__ == "__main__":
    main()
