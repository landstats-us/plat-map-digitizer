"""Verified sheet fixes for Prospect, ME Tax Map 6 (M06, Map6.pdf).

Audit findings (2026-12-27):
- Baseline raw extraction: 32 polygons, 32/32 labeled, 32/32 2025 tax roll match,
  0 multi-label, 0 unmatched red text spans, 0 p/o (partial) in-map labels.
- GeoPDF transform scale: 1.692911 m/pt = 399.90 ft/in (legend: 400 ft/in),
  fit_max_resid_m = 0.2793 m; survey edge checks match within ~0.5%.
- Visual & parcel-hook audit caught TWO unmerged parcel-hook continuations:
    1. Lot 3-1 (39.8 AC): black parcel hook (Misc_Lines w=0.8 across the 894' line)
       joins the 290'x894' unlabeled white strip (5.45 ac) to the west of lot 3-1.
       Merged calc_acres_utm: 33.64 + 5.45 = 39.09 ac (ratio 0.98 vs 39.8 ac).
    2. Lot 7-2 (21.9 AC (?)): black parcel hook (Misc_Lines w=0.8 across the 900' line)
       joins the unlabeled white quadrilateral (13.48 ac) directly north of lot 7-2.
       Merged calc_acres_utm: 14.86 + 13.48 = 28.34 ac (ratio 1.29 vs 21.91 ac; map
       labels 7-1, 7-2, and 7-2-1 with "(?)" flagging uncertain deed acreage).
- All 32 raw polygons have pure white [255,255,255] map background (no Parcels (Outside),
  no Roads (Parcels), no Water (Parcels)). The two remaining unlabeled white faces inside
  the viewport (13.54 ac and 0.45 ac) are railroad right-of-way corridors along Route 1A.
- Remaining area-ratio outliers reflect map/deed acreage discrepancies rather than missing
  or erroneous polygons:
    - 7-2-1: 7.49 ac calc vs 15.0 AC (?) map (591.5' x 551.8' box = 7.49 ac exact).
    - 6: 33.39 ac calc vs 45.0 AC map (closed parcel; north edge abuts yellow P/O 8-7).
    - 17: 8.80 ac calc vs 12.25 AC roll / 12.3 AC map (bounded by Rt 1A, Colson Stream, RR).
    - 7-1: 131.60 ac calc vs 167.08 AC roll / 167 AC (?) map.
    - 8: 104.30 ac calc vs 81.6 AC map; 8-1: 9.67 ac calc vs 7.87 AC map.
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

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import geo_utils as G

SHEET = "M06"

# Unlabeled white sub-faces explicitly joined by black PARCEL HOOK symbols on Map6.pdf.
HOOK_MERGES = [
    {
        "lot_canon": "3-1",
        "probe_pt": (459.0, 1055.9),
        "note": "Merged 5.45 ac unlabeled strip (290'x894') west of 3-1 via parcel hook across 894' line (33.64 -> 39.09 ac vs 39.8 ac map/roll).",
    },
    {
        "lot_canon": "7-2",
        "probe_pt": (1014.6, 586.8),
        "note": "Merged 13.48 ac unlabeled quad north of 7-2 via parcel hook across 900' line (14.86 -> 28.34 ac vs 21.9 AC (?) map / 21.91 ac roll).",
    },
]

STATIC_NOTES = {
    "6": "Closed in-map polygon bounded north by yellow P/O 8-7; 33.39 ac calc vs 45.0 ac map/roll (deed/map discrepancy).",
    "7-1": "Map labels '167 AC (?)'; 131.60 ac calc vs 167.08 ac roll.",
    "7-2-1": "Map labels '15.0 AC (?)'; measured ~591.5'x551.8' box = 7.49 ac exact (deed/map discrepancy).",
    "8": "Closed polygon bounded by Hawes Bridge Rd, N Searsport Rd, and yellow P/O 2-1; 104.30 ac calc vs 81.6 ac map/roll.",
    "8-1": "Closed polygon bounded by N Searsport Rd (1145' frontage), 900' north line, and 8-4; 9.67 ac calc vs 7.87 ac map/roll.",
    "17": "Closed polygon bounded by Rt 1A, Colson Stream, 17-1, and RR ROW; 8.80 ac calc vs 12.3 ac map / 12.25 ac roll.",
}


def _polygon_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_utm, holes_utm).area) / 4046.8564224


def _load_parcels_faces(pdf_path: str, vp_ydown: tuple[float, float, float, float]) -> list[Polygon]:
    vp_poly = box(*vp_ydown)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    parcel_lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "Parcels":
            continue
        for a, b in ES._extract_items_as_segs(d.get("items") or []):
            parcel_lines.append(LineString([a, b]))
    clipped_lines = []
    for ls in parcel_lines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped_lines.append(g)
    clipped_lines.append(vp_poly.exterior)
    return list(polygonize(unary_union(clipped_lines)))


def build_verified() -> dict:
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = set(exp["lots"].keys())

    tf = raw["transform"]
    vp_ydown = raw["vp_ydown"]
    faces = _load_parcels_faces(C.pdf_path(SHEET), tuple(vp_ydown))

    hook_by_lot = {h["lot_canon"]: h for h in HOOK_MERGES}
    merged_lots = set()

    # Use raw polygon geometry (exact rounded rings) EXCEPT for hook-merged lots,
    # where we union the exact full-precision face + raw polygon so edges weld cleanly.
    parcels_out = []
    geoms_check = []
    for p in raw["parcels"]:
        lot = p["lot_canon"]
        note = STATIC_NOTES.get(lot, "")
        geom = Polygon(p["rings"][0], p["rings"][1:])
        if not geom.is_valid:
            geom = geom.buffer(0)

        if lot in hook_by_lot:
            h = hook_by_lot[lot]
            probe = Point(*h["probe_pt"])
            hits = [f for f in faces if f.contains(probe)]
            if len(hits) != 1:
                raise RuntimeError(f"Expected 1 face at {h['probe_pt']} for {lot}, got {len(hits)}")
            hook_face = hits[0]
            # Find matching full-precision base face (highest overlap) and any microscopic seam slivers
            base_face = max(faces, key=lambda f: f.intersection(geom).area if f.intersects(geom) else 0.0)
            slivers = [
                f for f in faces
                if f is not base_face and f is not hook_face and f.area < 1.0
                and f.touches(base_face) and f.touches(hook_face)
            ]
            merged = unary_union([base_face, hook_face] + slivers).buffer(0)
            if merged.geom_type != "Polygon":
                raise RuntimeError(f"Merged {lot} is {merged.geom_type}, expected single Polygon")
            geom = merged
            calc_ac = round(_polygon_utm_acres(geom, tf), 4)
            rp = geom.representative_point()
            rep_pt = [round(rp.x, 2), round(rp.y, 2)]
            rings = (
                [[[round(x, 2), round(y, 2)] for x, y in geom.exterior.coords]]
                + [[[round(x, 2), round(y, 2)] for x, y in hole.coords] for hole in geom.interiors]
            )
            note = h["note"]
            merged_lots.add(lot)
        else:
            calc_ac = p["calc_acres_utm"]
            rep_pt = p["rep_pt"]
            rings = p["rings"]

        in_roll = bool(lot and lot in exp_lots)
        parcels_out.append({
            "id": p["id"],
            "lot_canon": lot,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": calc_ac,
            "is_partial": bool(p["is_partial"]),
            "in_roll_2025": in_roll,
            "rep_pt": rep_pt,
            "rings": rings,
            "note": note,
        })
        geoms_check.append((lot, Polygon(rings[0], rings[1:]).buffer(0)))

    # Sort cleanly by lot_canon numeric parts for readability and reassign sequential ids
    def _lot_sort_key(rec):
        if not rec["lot_canon"]:
            return (9999,)
        out = []
        for tok in rec["lot_canon"].split("-"):
            digits = "".join(ch for ch in tok if ch.isdigit())
            alpha = "".join(ch for ch in tok if ch.isalpha())
            out.append(int(digits) if digits else 0)
            if alpha:
                out.append(alpha)
        return tuple(out)

    parcels_out.sort(key=_lot_sort_key)
    for idx, rec in enumerate(parcels_out):
        rec["id"] = idx

    # Verify zero significant overlaps among the 32 verified parcels
    overlaps = []
    for i in range(len(geoms_check)):
        li, gi = geoms_check[i]
        for j in range(i + 1, len(geoms_check)):
            lj, gj = geoms_check[j]
            if not gi.intersects(gj):
                continue
            area = gi.intersection(gj).area
            if area > 1.0:
                overlaps.append((li, lj, round(area, 2)))
    if overlaps:
        raise RuntimeError(f"Unexpected parcel overlaps on {SHEET}: {overlaps}")

    seen_roll = {p["lot_canon"] for p in parcels_out if p["in_roll_2025"]}
    missing_lots = sorted(exp_lots - seen_roll)
    missing_roll_lots = [{"lot": l, "reason": ""} for l in missing_lots]

    counts = {
        "polys": len(parcels_out),
        "labeled": sum(1 for p in parcels_out if p["lot_canon"]),
        "in_roll_2025_uniq": len(seen_roll),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": sum(1 for p in parcels_out if not p["lot_canon"]),
        "extra_not_in_roll": sum(1 for p in parcels_out if p["lot_canon"] and not p["in_roll_2025"]),
        "multi_label": 0,
    }

    verified = {
        "sheet": raw["sheet"],
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "vp_ydown": vp_ydown,
        "parcels": parcels_out,
        "missing_roll_lots": missing_roll_lots,
        "counts": counts,
    }

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(verified, f)

    _render_qa(verified, merged_lots)
    return verified


def _render_qa(verified: dict, merged_lots: set[str]) -> None:
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in verified["parcels"]:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_canon"] in merged_lots:
            fill_col = (200, 210, 60)   # cyan-teal = parcel-hook merged!
            edge_col = (140, 0, 140)    # magenta border
            edge_w = 2
        elif p["in_roll_2025"]:
            fill_col = (110, 210, 110)  # green = exact 2025 roll match
            edge_col = (160, 60, 0)
            edge_w = 1
        else:
            fill_col = (90, 220, 255)
            edge_col = (0, 120, 200)
            edge_w = 1
        cv2.fillPoly(overlay, [pts], fill_col)
        cv2.polylines(img, [pts], True, edge_col, edge_w)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in verified["parcels"]:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lot = p["lot_canon"] or "?"
        tag = f"{lot} ({p['calc_acres_utm']:.1f}ac)"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        tx = max(4, cx - tw // 2)
        ty = max(th + 4, cy + th // 2)
        cv2.putText(blended, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
        col_txt = (130, 0, 130) if lot in merged_lots else (0, 0, 160)
        cv2.putText(blended, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_txt, 1, cv2.LINE_AA)

    c = verified["counts"]
    banner = (
        f"M06 VERIFIED | polys={c['polys']} labeled={c['labeled']} "
        f"roll25={c['in_roll_2025_uniq']}/{c['expected_roll_2025']} "
        f"unlabeled={c['unlabeled']} extra={c['extra_not_in_roll']} multi={c['multi_label']} | "
        f"teal/magenta = parcel-hook merged (3-1, 7-2)"
    )
    cv2.rectangle(blended, (64, 10), (1460, 40), (255, 255, 255), -1)
    cv2.rectangle(blended, (64, 10), (1460, 40), (60, 60, 60), 1)
    cv2.putText(blended, banner, (74, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)


if __name__ == "__main__":
    v = build_verified()
    print(f"Wrote {SHEET}.verified.json and {SHEET}_verified.png")
    print("counts:", v["counts"])
    for p in v["parcels"]:
        if p["note"]:
            print(f"  {p['lot_canon']:>6}: calc={p['calc_acres_utm']:6.2f} map={p['map_acres']} | {p['note']}")
