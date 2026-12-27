"""Verified extraction fixes for Prospect, ME tax map M07 (Map7.pdf).

Fixes vs M07.raw_polys.json baseline (polys=9, labeled=9, roll25=8/10, multi=0):
  * Drop false-positive polygon `5-44-1-1` (raw id=2, 2.83 ac): it lies 100% inside
    the yellow-tinted `Parcels (Outside)` layer and its red label is wrapped across
    two lines ('P/O' / '5-44-1-1'), so extract_sheet.py's single-span PO_OTHER_MAP_RE
    did not exclude it. It belongs to Map 5, not Map 7.
  * Keep all 8 valid Map 7 polygons (1, 4, 5, 6, 6-1, 7, 7-1, 8). None are `p/o`
    partials on Map 7, none are multi-label, and none overlap `Parcels (Outside)` or
    `Water (Parcels)`.
  * Remaining 2 missing 2025 roll lots (out of 10):
      - `2` (acct 489, 07-02, Searsport Water & District, Clark Rd., 10.0 ac, exempt
        total_value=0, deed B441P335): not drawn or labeled anywhere on Map7.pdf or
        as P/O 7-2 on any other sheet (Map1..Map12); unrecoverable from PDF vectors.
      - `6-0-99` (acct 650, 07-06-00-99, Fletcher, Morgan D & FLETCHER, JASON R,
        land_value=0, building_value=92690, taxacres=null): improvement-only
        sub-account on parent lot 6 (no separate land polygon on the tax map).
"""
from __future__ import annotations

import json
import os
import re
import sys

import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C  # noqa: E402

SHEET = "M07"

PARCEL_NOTES = {
    "1": "Map 7 full lot along Halfmoon Pond; UTM 26.33 ac vs 20.0 ac map/tax (+31.7%).",
    "4": "Map 7 full lot; UTM 276.85 ac vs 255.0 ac map/tax (+8.6%).",
    "5": "Map 7 full lot; UTM 10.25 ac vs 11.0 ac map/tax (-6.8%); edges match printed 544.5'x825'.",
    "6": "Map 7 full lot; UTM 21.44 ac vs 16.0 ac map/tax (+34.0%); exact ArcGIS Pro polygon.",
    "6-1": "Map 7 full triangular lot; UTM 2.08 ac vs 1.78 ac map/tax (+17.1%); edges match printed 814'/198'.",
    "7": "Map 7 full lot; UTM 50.62 ac vs 67.6 ac map / 67.59 ac tax (-25.1%); edges match printed 1725'/436'/718'/1270.5'/198'/814'.",
    "7-1": "Map 7 full lot; UTM 26.97 ac vs 28.0 ac map/tax (-3.7%).",
    "8": "Map 7 full lot; UTM 31.31 ac vs 31.0 ac map/tax (+1.0%).",
}

MISSING_ROLL_LOTS = [
    {
        "lot": "2",
        "reason": (
            "Acct 489 (07-02, Searsport Water & District, Clark Rd., 10.0 tax ac, "
            "land_value=38980, exempt_value=38980, total_value=0, deed B441P335): "
            "not drawn or labeled anywhere on Map7.pdf and not referenced as P/O 7-2 "
            "on any other sheet (Map1..Map12). No polygon exists to recover."
        ),
    },
    {
        "lot": "6-0-99",
        "reason": (
            "Acct 650 (07-06-00-99, Fletcher, Morgan D & FLETCHER, JASON R, "
            "is_sub_acct=true, parent_lot='6', land_value=0, building_value=92690, "
            "taxacres=null, mailing 200 Ward Rd): improvement/building-only sub-account "
            "on parent lot 6 (202 Ward Rd.); no separate land polygon on the tax map."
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


def _outside_union(page: pymupdf.Page):
    polys = []
    for d in page.get_drawings():
        if (d.get("layer") or "") != "Parcels (Outside)" or d.get("fill") is None:
            continue
        segs = []
        for it in d.get("items") or []:
            k = it[0]
            if k == "l":
                a, b = it[1], it[2]
                if ((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5 > 0.02:
                    segs.append(LineString([(a.x, a.y), (b.x, b.y)]))
            elif k == "c":
                pts = [it[1], it[2], it[3], it[4]]
                prev = (pts[0].x, pts[0].y)
                for j in range(1, 9):
                    t = j / 8.0
                    u = 1.0 - t
                    x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                    y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                    if ((x - prev[0]) ** 2 + (y - prev[1]) ** 2) ** 0.5 > 0.02:
                        segs.append(LineString([prev, (x, y)]))
                    prev = (x, y)
            elif k == "re":
                r = it[1]
                c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                for j in range(4):
                    segs.append(LineString([c[j], c[(j + 1) % 4]]))
            elif k == "qu":
                q = it[1]
                c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
                for j in range(4):
                    segs.append(LineString([c[j], c[(j + 1) % 4]]))
        if segs:
            for f in polygonize(unary_union(segs)):
                if f.area > 50:
                    polys.append(f)
    return unary_union(polys) if polys else None


def _render_qa(page: pymupdf.Page, parcels: list[dict], counts: dict, out_path: str) -> None:
    sc = 0.75
    pix = page.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2025"]:
            col = (100, 210, 100)  # green = verified 2025 roll match
        elif p["lot_canon"]:
            col = (90, 220, 255)   # yellow = labeled, not in roll
        else:
            col = (120, 120, 240)  # red = unlabeled
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (150, 40, 0), 2)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    # Clear annotations for each parcel (offset 6-1 slightly right so it doesn't collide with 7)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        lot = p["lot_canon"] or "?"
        if lot == "6-1":
            label_xy = (cx + 2, cy - 2)
        else:
            label_xy = (cx - 18, cy - 4)
        cv2.putText(blended, lot, label_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, lot, label_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 170), 1, cv2.LINE_AA)
        sub = f"{p['calc_acres_utm']:.1f}/{p['map_acres']}ac" if p["map_acres"] is not None else f"{p['calc_acres_utm']:.1f}ac"
        sub_xy = (label_xy[0] - 8, label_xy[1] + 14)
        cv2.putText(blended, sub, sub_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, sub, sub_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.34, (30, 30, 30), 1, cv2.LINE_AA)

    # Mark dropped outside-map parcel 5-44-1-1 cleanly with a subtle X note
    dx, dy = int(2001.5 * sc), int(1410.0 * sc)
    cv2.putText(blended, "[DROPPED: P/O 5-44-1-1]", (dx - 88, dy + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(blended, "[DROPPED: P/O 5-44-1-1]", (dx - 88, dy + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 180), 1, cv2.LINE_AA)

    banner = (
        f"M07 VERIFIED | polys={counts['polys']} labeled={counts['labeled']} "
        f"roll25={counts['in_roll_2025_uniq']}/{counts['expected_roll_2025']} "
        f"unlabeled={counts['unlabeled']} extra={counts['extra_not_in_roll']} multi={counts['multi_label']} "
        f"| dropped=P/O 5-44-1-1 | missing=2 (unmapped), 6-0-99 (bldg sub-acct)"
    )
    (tw, _), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(blended, (10, 10), (min(blended.shape[1] - 10, 26 + tw), 38), (255, 255, 255), -1)
    cv2.rectangle(blended, (10, 10), (min(blended.shape[1] - 10, 26 + tw), 38), (40, 40, 40), 1)
    cv2.putText(blended, banner, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, blended)


def build_verified() -> dict:
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = set(exp["lots"].keys())

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    outside_u = _outside_union(pg)

    kept = []
    dropped = []
    for p in raw["parcels"]:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        ov_out = (poly.intersection(outside_u).area / poly.area) if (outside_u is not None and poly.area > 0) else 0.0
        # Drop any parcel belonging to Parcels (Outside) (catches P/O 5-44-1-1 wrapped label)
        if p["lot_canon"] == "5-44-1-1" or ov_out > 0.5:
            dropped.append((p["lot_canon"], round(ov_out, 3)))
            continue
        kept.append(p)

    # Sort naturally by lot number and build clean verified schema
    kept.sort(key=lambda p: _lot_sort_key(p["lot_canon"]))
    parcels = []
    for idx, p in enumerate(kept):
        lot = p["lot_canon"]
        parcels.append({
            "id": idx,
            "lot_canon": lot,
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": False,
            "in_roll_2025": bool(lot and lot in exp_lots),
            "rep_pt": p["rep_pt"],
            "rings": p["rings"],
            "note": PARCEL_NOTES.get(lot, ""),
        })

    matched_lots = {p["lot_canon"] for p in parcels if p["in_roll_2025"]}
    missing_lots = sorted(exp_lots - matched_lots, key=_lot_sort_key)
    documented_missing = [m["lot"] for m in MISSING_ROLL_LOTS]
    assert missing_lots == sorted(documented_missing, key=_lot_sort_key), (
        f"Missing lot mismatch: actual={missing_lots} documented={documented_missing}"
    )

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"]),
        "in_roll_2025_uniq": len(matched_lots),
        "expected_roll_2025": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
        "extra_not_in_roll": sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2025"]),
        "multi_label": 0,
    }

    verified = {
        "sheet": raw["sheet"],
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": raw["transform"],
        "vp_ydown": raw["vp_ydown"],
        "parcels": parcels,
        "missing_roll_lots": MISSING_ROLL_LOTS,
        "counts": counts,
    }

    with open(out_json, "w") as f:
        json.dump(verified, f, indent=2)

    _render_qa(pg, parcels, counts, out_png)

    print(
        f"{SHEET}: dropped={dropped} | polys={counts['polys']} labeled={counts['labeled']} "
        f"roll25={counts['in_roll_2025_uniq']}/{counts['expected_roll_2025']} "
        f"unlabeled={counts['unlabeled']} extra={counts['extra_not_in_roll']} multi={counts['multi_label']}"
    )
    return verified


if __name__ == "__main__":
    build_verified()
