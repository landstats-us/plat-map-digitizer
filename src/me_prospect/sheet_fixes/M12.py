"""Verified extraction fixes for Prospect, ME tax map M12 (Map12.pdf, 1"=200' village inset).

Fixes vs M12.raw_polys.json baseline (polys=32, labeled=32, roll25=32/33, multi=0):
  * Union the parcel-hooked outer L-shaped strip (0.2863 ac) into lot `18-1`
    (Central Maine Power, 0.50 ac). In M12.raw_polys.json, `18-1` captured only the
    inner 100'x100' square (0.2298 ac); a black parcel hook (Misc_Lines) connects it
    to the outer L-shaped face. Unioning the unrounded vector faces yields a clean
    150'x150' single Polygon with UTM area 0.5161 ac (vs 0.50 ac map/tax, +3.2%).
  * Include `Maple Grove Cemetery` (4.1950 ac) as an unlabeled non-roll polygon
    (`lot_canon=null`, `lot_raw="MAPLE GROVE CEMETERY"`, `in_roll_2025=false`): it is
    a fully closed, white, in-map `Parcels` polygon bounded by lots 2, 3, 5, 1-2,
    P/O 10-9-1, and Bangor Rd., labeled only in black text with no lot number and
    no 2025 Commitment Book account (tax-exempt cemetery).
  * Keep all other 31 valid Map 12 polygons. None are `p/o` partials, none are
    multi-label, and no `Parcels (Outside)` / roads / streams / railroad corridor
    (`9-8` on Map 9) slip in.
  * Remaining 1 missing 2025 roll lot (out of 33):
      - `8-4` (acct 96, 12-08-04, Central Maine Power, 4.0 tax ac, total_value=56650,
        situs_addr=null, deed_ref=null): not drawn or labeled anywhere on Map12.pdf
        or as `12-8-4`/`P/O 12-8-4` on any other sheet (Map1..Map12); unrecoverable
        from PDF vectors.
"""
from __future__ import annotations

import json
import os
import re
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

SHEET = "M12"

# Point inside the outer L-shaped parcel-hooked strip of lot 18-1 (face ~0.2863 ac)
HOOK_18_1_PT = (1531.2, 547.0)
# Point inside Maple Grove Cemetery (closed in-map Parcels face, ~4.1950 ac)
CEMETERY_PT = (1216.0, 990.0)

PARCEL_NOTES = {
    "1": "Map 12 full lot; UTM 7.61 ac vs 7.0 ac map/tax (+8.7%).",
    "1-2": "Map 12 full lot; UTM 5.40 ac vs 6.0 ac map/tax (-10.0%).",
    "1-3": "Map 12 full lot along Hawes Stream; UTM 5.15 ac vs 5.5 ac map/tax (-6.3%).",
    "2": "Map 12 full lot (Town Marsh School House); UTM 0.40 ac vs 0.34 ac map/tax (+18.0%).",
    "3": "Map 12 full lot; UTM 1.62 ac vs 1.5 ac map/tax (+8.2%).",
    "4": "Map 12 full lot (Town Veterans Memorial); UTM 0.41 ac vs 0.36 ac map/tax (+14.2%).",
    "5": (
        "Map 12 full lot; UTM 13.70 ac vs 8.0 ac map/tax (+71.3%). Verified single closed "
        "Parcels polygon with no internal Parcels or Misc_Lines divider; excludes Maple Grove Cemetery."
    ),
    "6": "Map 12 full lot; UTM 0.67 ac vs 0.7 ac map/tax (-4.9%).",
    "7": "Map 12 full lot; UTM 1.98 ac vs 2.0 ac map/tax (-1.2%); matches printed 208'x416'.",
    "8": "Map 12 full lot; UTM 2.32 ac vs 2.0 ac map/tax (+15.9%).",
    "8-1": "Map 12 full lot along Colson Stream; UTM 20.14 ac vs 17.7 ac map / 17.66 ac tax (+14.0%).",
    "8-2": "Map 12 full lot along Hawes Stream; UTM 2.41 ac vs 2.0 ac map/tax (+20.3%).",
    "8-3": "Map 12 full lot; UTM 5.60 ac vs 5.5 ac map/tax (+1.8%).",
    "9": "Map 12 full lot (Town Fire Station & Office); UTM 0.41 ac vs 0.34 ac map/tax (+21.9%).",
    "10": "Map 12 full lot (Town Annex); UTM 1.01 ac vs 1.0 ac map/tax (+1.3%).",
    "11": "Map 12 full lot; UTM 0.23 ac vs 0.25 ac map/tax (-8.4%); matches printed 100'x100' (perim 401.1').",
    "12": "Map 12 full lot; UTM 1.56 ac vs 1.3 ac map/tax (+19.9%).",
    "13": "Map 12 full lot; UTM 1.76 ac vs 1.5 ac map/tax (+17.2%).",
    "13-2": "Map 12 full lot; UTM 1.12 ac vs 1.0 ac map/tax (+12.3%).",
    "14": "Map 12 full lot; UTM 3.05 ac vs 3.2 ac map/tax (-4.7%).",
    "15": (
        "Map 12 full lot (Prospect Community Club); UTM 0.32 ac vs 0.19 ac map/tax (+70.7%). "
        "Perimeter 503.2' closely matches printed 66'+188.61'+92.15'+139.01'=485.8' (assessed/deed variance)."
    ),
    "16": "Map 12 full lot; UTM 1.63 ac vs 2.0 ac map/tax (-18.6%).",
    "16-1": "Map 12 full lot; UTM 4.05 ac vs 3.3 ac map/tax (+22.7%).",
    "18": "Map 12 full lot; UTM 20.08 ac vs 21.4 ac map/tax (-6.2%).",
    "18-1": (
        "FIX: unioned inner 100'x100' square (0.2298 ac) with parcel-hooked outer L-shaped strip "
        "(0.2863 ac) from unrounded Map12.pdf Parcels vectors -> 150.0'x150.0' square, UTM 0.5161 ac "
        "vs 0.50 ac map/tax (+3.2%)."
    ),
    "18-2": "Map 12 full lot; UTM 9.44 ac vs 9.6 ac map/tax (-1.7%).",
    "20": "Map 12 full lot; UTM 2.51 ac vs 3.4 ac map/tax (-26.3%). Exact closed ArcGIS Pro polygon.",
    "22": "Map 12 full lot (Town Rec Field); UTM 0.37 ac vs 0.5 ac map/tax (-26.0%). Exact closed ArcGIS Pro polygon.",
    "23": "Map 12 full lot; UTM 1.52 ac vs 1.0 ac map/tax (+51.6%). Exact closed ArcGIS Pro polygon.",
    "24": "Map 12 full lot; UTM 1.79 ac vs 1.8 ac map/tax (-0.3%).",
    "25": "Map 12 full lot; UTM 0.88 ac vs 0.8 ac map/tax (+9.5%).",
    "26": "Map 12 full lot; UTM 0.38 ac vs 0.34 ac map/tax (+12.7%).",
}

MISSING_ROLL_LOTS = [
    {
        "lot": "8-4",
        "reason": (
            "Acct 96 (12-08-04, Central Maine Power, 4.0 tax ac, land_value=56650, "
            "building_value=0, exempt_value=0, total_value=56650, situs_addr=null, deed_ref=null): "
            "not drawn or labeled anywhere on Map12.pdf and not referenced as 12-8-4 or P/O 12-8-4 "
            "on any other sheet (Map1..Map12). All 32 red in-map labels are extracted, there are 0 "
            "dangling Parcels endpoints inside the viewport, and every unlabeled face >= 0.1 ac is "
            "accounted for (Maple Grove Cemetery, cross-ticked railroad ROW, P/O 10-9-1 CMP corridor, "
            "outside yellow parcels, and the 18-1 outer hook strip). Likely an unmapped utility parcel/easement."
        ),
    },
]


def _lot_sort_key(lot: str | None) -> tuple:
    if not lot:
        return (1, [])
    parts = []
    for p in lot.split("-"):
        m = re.match(r"^(\d+)([A-Z]*)$", p.upper())
        if m:
            parts.append((int(m.group(1)), m.group(2)))
        else:
            parts.append((999999, p))
    return (0, parts)


def _extract_items_as_segs(items):
    out = []
    for it in items:
        kind = it[0]
        if kind == "l":
            a, b = it[1], it[2]
            if ((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5 > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif kind == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for k in range(1, 9):
                t = k / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if ((x - prev[0]) ** 2 + (y - prev[1]) ** 2) ** 0.5 > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
    return out


def _parcel_faces(page: pymupdf.Page, vp_ydown: list[float]) -> list[Polygon]:
    vp_poly = box(*vp_ydown)
    plines = []
    for d in page.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in _extract_items_as_segs(d.get("items") or []):
            plines.append(LineString([a, b]))
    clipped = []
    for ls in plines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)
    return list(polygonize(unary_union(clipped)))


def _utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    return [
        [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
    ] + [
        [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
    ]


def build_verified():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = set(exp["lots"].keys())
    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    faces = _parcel_faces(pg, vp_ydown)

    # Find exact unrounded faces for 18-1 inner, 18-1 outer hook strip, and Maple Grove Cemetery
    raw_18_1 = next(p for p in raw["parcels"] if p["lot_canon"] == "18-1")
    f_18_1_inner = next(f for f in faces if f.contains(Point(*raw_18_1["rep_pt"])))
    f_18_1_outer = next(f for f in faces if f.contains(Point(*HOOK_18_1_PT)))
    poly_18_1 = unary_union([f_18_1_inner, f_18_1_outer])
    assert isinstance(poly_18_1, Polygon), f"Expected Polygon union for 18-1, got {poly_18_1.geom_type}"

    f_cemetery = next(f for f in faces if f.contains(Point(*CEMETERY_PT)))

    parcels = []
    for p in raw["parcels"]:
        lot = p["lot_canon"]
        if lot == "18-1":
            rp = poly_18_1.representative_point()
            rings = _poly_rings(poly_18_1)
            calc_ac = round(_utm_acres(poly_18_1, tf), 4)
            rep_pt = [round(rp.x, 2), round(rp.y, 2)]
        else:
            rings = p["rings"]
            calc_ac = p["calc_acres_utm"]
            rep_pt = p["rep_pt"]
        parcels.append({
            "id": 0,  # reassigned after sorting
            "lot_canon": lot,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": calc_ac,
            "is_partial": bool(p["is_partial"]),
            "in_roll_2025": bool(lot and lot in exp_lots),
            "rep_pt": rep_pt,
            "rings": rings,
            "note": PARCEL_NOTES.get(lot, ""),
        })

    # Add Maple Grove Cemetery (unlabeled in-map exempt cemetery)
    cem_rp = f_cemetery.representative_point()
    cem_ac = round(_utm_acres(f_cemetery, tf), 4)
    parcels.append({
        "id": 0,
        "lot_canon": None,
        "lot_raw": "MAPLE GROVE CEMETERY",
        "map_acres": None,
        "calc_acres_utm": cem_ac,
        "is_partial": False,
        "in_roll_2025": False,
        "rep_pt": [round(cem_rp.x, 2), round(cem_rp.y, 2)],
        "rings": _poly_rings(f_cemetery),
        "note": (
            f"Tax-exempt cemetery drawn on Map 12 as a closed white Parcels polygon "
            f"(UTM {cem_ac:.2f} ac) with no lot number or 2025 Commitment Book account."
        ),
    })

    parcels.sort(key=lambda p: _lot_sort_key(p["lot_canon"]))
    for i, p in enumerate(parcels):
        p["id"] = i

    labeled_lots = [p["lot_canon"] for p in parcels if p["lot_canon"]]
    in_roll_uniq = {l for l in labeled_lots if l in exp_lots}
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2025"])
    unlabeled = sum(1 for p in parcels if not p["lot_canon"])

    # Sanity check: missing_roll_lots matches exp_lots - in_roll_uniq
    missing_set = {m["lot"] for m in MISSING_ROLL_LOTS}
    actual_missing = exp_lots - in_roll_uniq
    assert missing_set == actual_missing, f"Missing mismatch: {missing_set} vs {actual_missing}"

    counts = {
        "polys": len(parcels),
        "labeled": len(labeled_lots),
        "in_roll_2025_uniq": len(in_roll_uniq),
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
        "missing_roll_lots": MISSING_ROLL_LOTS,
        "counts": counts,
    }

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(verified, f, indent=2)

    # Render QA verification image
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] == "18-1":
            col = (255, 190, 50)     # cyan-blue highlight = fixed unioned parcel
        elif p["in_roll_2025"]:
            col = (110, 210, 110)    # green = exact 2025 roll match
        elif p["lot_canon"] is None:
            col = (210, 160, 210)    # lavender = unlabeled exempt cemetery
        else:
            col = (90, 220, 255)     # yellow = labeled, not in roll
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["lot_canon"]:
            lbl = p["lot_canon"]
            cv2.putText(blended, lbl, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
        else:
            cv2.putText(blended, "CEM", (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 0, 110), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)

    print(f"{SHEET} verified: {counts}")
    print(f"  18-1 fixed UTM acres: {next(p['calc_acres_utm'] for p in parcels if p['lot_canon']=='18-1'):.4f} (raw 0.2298 -> map 0.50)")
    print(f"  Maple Grove Cemetery UTM acres: {cem_ac:.4f}")
    print(f"  missing_roll_lots: {[m['lot'] for m in MISSING_ROLL_LOTS]}")


if __name__ == "__main__":
    build_verified()
