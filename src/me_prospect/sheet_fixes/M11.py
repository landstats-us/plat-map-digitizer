"""Per-sheet audit & fix script for Prospect, ME Tax Map 11 (M11 / Map11.pdf).

Fixes applied relative to M11.raw_polys.json (baseline: polys=41, labeled=40, roll25=40/42):
  1. Add missing `p/o 16-25-42` (polygonized face 498, 23.688 ac, is_partial=True).
     extract_sheet.py skipped it because PO_OTHER_MAP_RE used re.I and misclassified
     lowercase in-map `p/o 16-25-42` as an outside-map label.
  2. Relabel previously unlabeled raw polygon id=36 (face 568, 1.946 ac) as
     `p/o 16-25-42` (is_partial=True). A black parcel hook (Z) crosses Hill Top Lane
     connecting this strip directly to main 16-25-42. Combined area of all 3 parts:
     85.681 + 23.688 + 1.946 = 111.314 ac vs 110.7 AC on map/roll (ratio 1.006).
  3. Mark main `16-25-42` (raw id=13, 85.681 ac) as is_partial=True since it is
     1 of 3 polygons comprising lot 16-25-42.
  4. Reassign `0.22 AC` map_acres from face 568 to lot `15` (raw id=35, 0.234 ac);
     the gray `0.22 AC` label sits just north of lot 15 with a leader line pointing in.
  5. Merge lot `22` (raw id=6 / face 401, 12.561 ac) with the 3 adjacent narrow
     vertical strips connected by parcel hooks (Z) across the 100' frontage lines:
     faces 398 (12.291 ac), 536 (15.688 ac), and 397 (20.285 ac). Merged polygon
     is a single hole-free Polygon of 60.826 ac vs 61.0 AC on map/roll (ratio 0.997).
  6. Document 2 missing 2025 roll lots (both -00-99 sub-accounts with no separate
     polygon on Map 11): 13-0-99 (sub-account on lot 13) and 34-0-99 (sub-account
     on lot 34; lot 34 dims 429'x247' ~= 2.43 ac, UTM 2.213 ac vs 1.0+1.5=2.5 ac).

Note: `transform` and `vp_ydown` are preserved verbatim from M11.raw_polys.json.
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
import extract_sheet as E  # noqa: E402
import geo_utils as G  # noqa: E402

SHEET = "M11"
RAW_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
EXP_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
OUT_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
OUT_PNG = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

# Discrepancy notes for parcels whose UTM area differs materially from map/roll acreage
# due to known town map/assessment labels (verified visually against Map11.pdf).
KNOWN_NOTES = {
    "9": "Map/roll lists 0.04 AC; polygon is visually comparable to adjacent lots 10 (0.70 AC) and 12 (0.80 AC) (~0.58 ac UTM). Geometry exact.",
    "18": "Map labels '2.00 AC (?)'; UTM is 7.763 ac. Adjacent lot 18-1 is '15.9 AC (?)' (UTM 7.381 ac); combined 15.144 ac vs 17.9 ac. Geometry exact.",
    "18-1": "Map labels '15.9 AC (?)'; UTM is 7.381 ac. Adjacent lot 18 is '2.00 AC (?)' (UTM 7.763 ac); combined 15.144 ac vs 17.9 ac. Geometry exact.",
    "25-1": "Map labels '0 AC (?)'; roll taxacres=null, value=$0. Triangular lot (397' x 521') behind lots 26-28 (~1.771 ac UTM). Geometry exact.",
    "27": "Map labels '6.00 AC (?)', roll lists 4.0 ac; map dims 70'/148'/189'/210' give ~0.91 ac (UTM 0.918 ac). Geometry exact.",
    "34": "Map/roll lists 1.00 AC on 11-34; sub-account 11-34-00-99 (1.50 AC, same owner) sits on this parcel. Dims 429' x 247' ~= 2.43 ac (UTM 2.213 ac vs 2.50 ac combined).",
    "13": "Parent lot for sub-account 11-13-00-99 (French, James, 12 Quarry Rd., taxacres=null, value=$0). Map/roll 13.0 ac vs UTM 16.809 ac.",
    "35": "Map/roll lists 31.0 AC; UTM is 44.961 ac. Fully bounded by lots 33, 34, 36, 36-1, Bowden Point Rd, and Penobscot River with no internal parcel lines.",
}


def _polygonize_parcels_layer(vp_ydown: list[float]) -> list[Polygon]:
    vp_poly = box(*vp_ydown)
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    parcel_lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in E._extract_items_as_segs(d.get("items") or []):
            parcel_lines.append(LineString([a, b]))
    clipped = []
    for ls in parcel_lines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)
    return list(polygonize(unary_union(clipped)))


def _find_smallest_face(faces: list[Polygon], pt: tuple[float, float]) -> tuple[int, Polygon]:
    p = Point(*pt)
    cands = [(i, f) for i, f in enumerate(faces) if f.contains(p)]
    if not cands:
        raise RuntimeError(f"No polygonized face contains point {pt}")
    return min(cands, key=lambda t: t[1].area)


def _utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _prune_spikes(ring: list[list[float]]) -> list[list[float]]:
    if len(ring) < 5:
        return ring
    pts = list(ring[:-1])
    changed = True
    while changed and len(pts) >= 4:
        changed = False
        n = len(pts)
        for i in range(n):
            a = pts[(i - 1) % n]
            b = pts[i]
            c = pts[(i + 1) % n]
            d1 = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            d2 = ((c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2) ** 0.5
            d3 = ((c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2) ** 0.5
            if d1 > 2.0 and d2 > 2.0 and d3 < 1.0:
                del pts[i]
                changed = True
                break
    return pts + [pts[0]]


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    rings = [_prune_spikes([[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords])]
    for h in poly.interiors:
        rings.append(_prune_spikes([[round(x, 2), round(y, 2)] for x, y in h.coords]))
    return rings


def _render_verified_png(parcels: list[dict], out_path: str) -> None:
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["is_partial"]:
            col = (230, 195, 60)      # cyan/teal = partial multi-part parcel (16-25-42)
            edge = (150, 90, 0)
            lw = 2
        elif p["lot_canon"] == "22":
            col = (80, 215, 160)      # bright mint-green = merged hooked parcel 22
            edge = (0, 120, 40)
            lw = 2
        elif p["in_roll_2025"]:
            col = (110, 210, 110)     # green = exact 2025 roll match
            edge = (140, 60, 0)
            lw = 1
        else:
            col = (120, 120, 240)
            edge = (0, 0, 180)
            lw = 2
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, edge, lw)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lbl = f"p/o {p['lot_canon']}" if p["is_partial"] else str(p["lot_canon"])
        tx = max(6, cx - int(len(lbl) * 3.2))
        cv2.putText(blended, lbl, (tx, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, lbl, (tx, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 170), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, blended)


def build_verified() -> dict:
    raw = json.load(open(RAW_JSON))
    exp = json.load(open(EXP_JSON))
    exp_lots = set(exp["lots"].keys())

    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]
    faces = _polygonize_parcels_layer(vp_ydown)

    # Identify exact faces by interior reference points (never rely on unstable face indices)
    _, f22_main = _find_smallest_face(faces, (1028.69, 436.35))
    _, f22_s1 = _find_smallest_face(faces, (1050.8, 395.7))   # face 398, 12.291 ac
    _, f22_s2 = _find_smallest_face(faces, (1082.2, 387.6))   # face 536, 15.688 ac
    _, f22_s3 = _find_smallest_face(faces, (1114.8, 344.5))   # face 397, 20.285 ac
    merged_22 = unary_union([f22_main, f22_s1, f22_s2, f22_s3])
    assert merged_22.geom_type == "Polygon" and len(merged_22.interiors) == 0, (
        f"Unexpected merged lot 22 geometry: {merged_22.geom_type}, interiors={len(merged_22.interiors)}"
    )

    _, f_po_162542 = _find_smallest_face(faces, (713.9, 331.3))  # face 498, 'p/o 16-25-42', 23.688 ac

    parcels: list[dict] = []
    for p in raw["parcels"]:
        lc = p["lot_canon"]
        lr = p["lot_raw"]
        ma = p["map_acres"]
        ua = p["calc_acres_utm"]
        is_part = bool(p["is_partial"])
        rp = p["rep_pt"]
        rings = p["rings"]
        note = None

        if p["id"] == 6 and lc == "22":
            # Merge with the 3 adjacent parcel-hooked strips
            rp_pt = merged_22.representative_point()
            rp = [round(rp_pt.x, 2), round(rp_pt.y, 2)]
            rings = _poly_to_rings(merged_22)
            ua = round(_utm_acres(merged_22, tf), 4)
            note = (
                "Merged main lot 22 (12.561 ac) with 3 adjacent narrow strips connected by parcel hooks (Z) "
                "across the 100' frontage lines (12.291 + 15.688 + 20.285 ac). Total 60.826 ac vs 61.0 AC map/roll (ratio 0.997)."
            )
        elif p["id"] == 13 and lc == "16-25-42":
            is_part = True
            note = (
                "Main polygon (1 of 3) of lot 16-25-42. Combined with p/o 16-25-42 (23.688 ac) and "
                "parcel-hooked strip north of lot 15 (1.946 ac) = 111.314 ac vs 110.7 AC map/roll (ratio 1.006)."
            )
        elif p["id"] == 35 and lc == "15":
            ma = 0.22
            note = "Reassigned map_acres=0.22 AC from leader-line label positioned just north of lot 15."
        elif p["id"] == 36 and lc is None:
            lc = "16-25-42"
            lr = "p/o 16-25-42"
            ma = None
            is_part = True
            note = (
                "Relabeled previously unlabeled raw polygon id=36 (1.946 ac) as p/o 16-25-42; "
                "a black parcel hook (Z) crosses Hill Top Lane connecting it to main 16-25-42. "
                "The '0.22 AC' label inside this face has a leader line pointing into lot 15."
            )
        elif lc in KNOWN_NOTES:
            note = KNOWN_NOTES[lc]

        parcels.append({
            "id": len(parcels),
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": ma,
            "calc_acres_utm": ua,
            "is_partial": is_part,
            "in_roll_2025": bool(lc and lc in exp_lots),
            "rep_pt": rp,
            "rings": rings,
            "note": note,
        })

    # Add missing p/o 16-25-42 polygon (face 498)
    rp_po = f_po_162542.representative_point()
    parcels.append({
        "id": len(parcels),
        "lot_canon": "16-25-42",
        "lot_raw": "p/o 16-25-42",
        "map_acres": None,
        "calc_acres_utm": round(_utm_acres(f_po_162542, tf), 4),
        "is_partial": True,
        "in_roll_2025": True,
        "rep_pt": [round(rp_po.x, 2), round(rp_po.y, 2)],
        "rings": _poly_to_rings(f_po_162542),
        "note": (
            "Added missing in-map 'p/o 16-25-42' polygon (face 498, 23.688 ac) on the bay north of lots 16-38 and west of 18/18-1. "
            "extract_sheet.py skipped it because PO_OTHER_MAP_RE used re.I and misclassified lowercase 'p/o 16-25-42' as an outside-map label."
        ),
    })

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2025"]}
    missing_lots = sorted(exp_lots - matched_lots)
    missing_roll_lots = []
    for ml in missing_lots:
        if ml == "13-0-99":
            reason = (
                "Sub-account 11-13-00-99 (acct 191, French, James, 12 Quarry Rd., taxacres=null, value=$0) "
                "attached to parent lot 13 (11-13, 12 Quarry Rd., 13.0 ac); no separate polygon on Map 11."
            )
        elif ml == "34-0-99":
            reason = (
                "Sub-account 11-34-00-99 (acct 599, WORCESTER, BRUCE, 265 Bowden Point Rd., taxacres=1.5, value=$291,380) "
                "attached to parent lot 34 (11-34, 259 Bowden Point Rd., 1.0 ac); lot 34 dims 429'x247' ~= 2.43 ac "
                "(UTM 2.213 ac vs 2.50 ac combined), no dividing line on Map 11."
            )
        else:
            reason = "Not found on Map 11."
        missing_roll_lots.append({"lot": ml, "reason": reason})

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(matched_lots),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2025"]),
        "multi_label": 0,
    }

    out = {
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
        json.dump(out, f)

    _render_verified_png(parcels, OUT_PNG)
    return out


if __name__ == "__main__":
    res = build_verified()
    c = res["counts"]
    print(
        f"{SHEET} verified: polys={c['polys']} labeled={c['labeled']} "
        f"roll25={c['in_roll_2025_uniq']}/{c['expected_roll_2025']} "
        f"unlabeled={c['unlabeled']} extra={c['extra_not_in_roll']} multi={c['multi_label']}"
    )
    ac_162542 = sum(p["calc_acres_utm"] for p in res["parcels"] if p["lot_canon"] == "16-25-42")
    ac_22 = sum(p["calc_acres_utm"] for p in res["parcels"] if p["lot_canon"] == "22")
    print(f"  16-25-42 total ({sum(1 for p in res['parcels'] if p['lot_canon']=='16-25-42')} parts): {ac_162542:.4f} ac (map/roll 110.7)")
    print(f"  22 merged: {ac_22:.4f} ac (map/roll 61.0)")
    print(f"  missing_roll_lots: {[m['lot'] for m in res['missing_roll_lots']]}")
