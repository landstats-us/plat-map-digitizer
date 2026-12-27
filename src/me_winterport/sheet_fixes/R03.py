"""Sheet-specific verified extractor & labeler for Winterport, ME tax map R03 (Wint-03.pdf).

Fixes over generic extract_sheet.py / label_sheet.py:
  1. Do NOT clip real black parcel/road lines inside the north-arrow bbox (only red strokes).
  2. Keep curved road arcs (black w>=0.62) whose total polyline length >= 5.0 pt (not just max_seg >= 5.0).
  3. Keep real parcel/road lines near bottom-left/bottom-right corners that fall outside actual
     title-block/credit text (recovers lots 9, 7, 22, 23).
  4. Node with exact float union + 0.02 pt overshoot snapping instead of set_precision(0.02),
     which previously rounded diagonal T-junctions off their target segments and left leaks.
  5. Apply a tiny set of audited, exact-coordinate vector gap closures (Perkins Rd corner gap,
     lot 79/83 corner gap, bottom-left lot 22/R2-95 match line, lot 9/7 road/match line).
  6. Assign exact lot_canon matching 2023-2024 commitment book using local glm-ocr + audited
     leader-line / rotated-text / OCR-disambiguation overrides. Drop road corridors, streams,
     marsh blobs, and unlabeled slivers.
"""
from __future__ import annotations
import json
import math
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R03"

# Audited exact-coordinate gap closures (PDF rotated display coordinates, pt).
# Each entry is (description, (x1, y1), (x2, y2)).
MANUAL_CLOSURES: list[tuple[str, tuple[float, float], tuple[float, float]]] = [
    # Perkins Rd / North Rd junction closing lot 105 vs lot 127
    ("Perkins Rd W edge at lot 105/127", (667.16, 339.68), (670.42, 342.52)),
    ("Perkins Rd/North Rd S-corner seal", (662.60, 335.84), (667.78, 345.64)),
    # Lot 81 / 79 369' dividing line (extends slightly to hit both North Rd and 153')
    ("Lot 81/79 369' divider close", (206.80, 227.60), (191.50, 267.00)),
    # Lot 79 / 83 boundary line gap at 153' / 177' corner
    ("Lot 79/83 153'-177' corner", (192.32, 265.28), (195.80, 265.52)),
    # Lot 22 bottom-left edge gap into Monroe Rd curve (near Part of Map R2 Lot 95)
    ("Lot 22 bottom edge to Monroe Rd", (344.60, 720.44), (354.32, 718.04)),
    # Lot 22/23 south-west match line connector
    ("Lot 22/R2-95 west corner", (328.23, 730.80), (332.96, 726.80)),
    # Lot 9/7 top-left gap at North Rd / lot 13 corner (1.9 pt)
    ("Lot 9 NW corner gap", (1051.88, 630.56), (1053.68, 629.96)),
    # Lot 7 northeast corner gap along North Rd
    ("Lot 7 NE edge to North Rd", (1161.92, 641.00), (1163.72, 642.20)),
    ("Lot 7 N tip to North Rd", (1163.72, 635.84), (1163.72, 642.20)),
    ("Lot 7 NW corner to North Rd", (1134.32, 620.48), (1131.44, 618.32)),
    # Lot 7 east edge closing down to bottom-right parcel line
    ("Lot 7 E edge to bottom line", (1180.76, 712.52), (1180.82, 712.67)),
]

# Explicit non-parcel point markers to DROP (roads, ROW corridors, streams, marsh,
# R-2 edge remnants, title/scale slivers, unlabeled interior gaps).
DROP_AT_POINTS: list[tuple[str, tuple[float, float]]] = [
    ("Perkins Rd / North Rd corridor", (734.6, 169.8)),
    ("Thurlow Brook / marsh strip", (252.8, 417.1)),
    ("Rabbit Hill Rd / pipeline corridor", (437.0, 579.0)),
    ("Part of Map R2 Lot 97/95 remnant", (287.0, 710.0)),
]

# Audited manual label overrides keyed by a point strictly inside the target polygon:
# (lot_canon, lot_raw, (x, y), is_partial, note)
POINT_OVERRIDES: list[tuple[str, str, tuple[float, float], bool, str]] = [
    # Leader-line lot 105.1 (1.5 AC rectangle on west side of lot 105)
    ("105-1", "105.1", (586.4, 270.3), False, "leader-line lot 105.1"),
    # Lot 27.1 (OCR dropped .1 and returned "27")
    ("27-1", "27.1", (462.5, 625.0), False, "OCR fix: printed 27.1"),
    # Lot 105, 111, 125, 127
    ("105", "105", (623.1, 263.9), False, "verified visually"),
    ("111", "111", (635.0, 140.0), False, "verified visually"),
    ("125", "125", (740.0, 220.0), False, "verified visually"),
    ("127", "127", (700.6, 329.1), False, "verified visually"),
    # Lot 79, 81, 83
    ("81", "81", (185.0, 235.0), False, "verified visually"),
    ("79", "79", (242.6, 258.5), False, "verified visually"),
    ("83", "83", (211.0, 299.5), False, "verified visually"),
    # Bottom-left lots 22 and 23 (recovered by keeping bottom parcel lines)
    ("22", "22", (287.4, 628.8), True, "south edge meets R-2 match line"),
    ("23", "23", (359.5, 659.1), False, "recovered bottom road line"),
    # Bottom-right lots 9 and 7 (recovered by keeping bottom parcel line under title area)
    ("9", "9", (1105.5, 676.6), False, "recovered bottom parcel line"),
    ("7", "7", (1162.6, 673.5), False, "recovered bottom parcel line"),
    # Map-printed lots not present under these keys in 2023-2024 roll
    ("104", "104", (559.1, 234.0), False, "on map, not in 2023-2024 roll"),
    ("107", "107", (627.9, 292.6), False, "on map, not in 2023-2024 roll"),
    ("109", "109", (650.0, 316.0), False, "on map, not in 2023-2024 roll"),
    ("65", "65", (587.4, 313.0), False, "on map, not in 2023-2024 roll"),
    ("33", "33", (297.0, 500.5), False, "on map, not in 2023-2024 roll"),
]

# Lots in 2023-2024 commitment book that are genuinely absent from Wint-03.pdf (Apr 1, 2023)
KNOWN_MISSING_REASONS: dict[str, str] = {
    "22-1": "sub-lot created/split in 2023-2024 tax roll (18.0 ac, Monroe Rd); not drawn on Apr 1, 2023 Wint-03.pdf",
    "67-1": "sub-lot created/split in 2023-2024 tax roll (38.67 ac, 272 North Rd); not drawn on Apr 1, 2023 Wint-03.pdf",
    "69-1": "sub-lot created/split in 2023-2024 tax roll (4.0 ac, 280 North Rd); not drawn on Apr 1, 2023 Wint-03.pdf",
}


def _in_title_text_only(r: pymupdf.Rect, pw: float, ph: float) -> bool:
    """Tighter exclusion that skips ONLY legend/credit/scale text, NOT parcel lines near corners."""
    # Bottom legend strip: "LEGEND: PARCEL NUMBER ..."
    if r.y0 > 725 and 480 < r.x0 < 880 and max(r.width, r.height) < 30:
        return True
    # Bottom-left credit glyphs (keep long parcel/road lines!)
    if r.y0 > 730 and r.x1 < 440 and max(r.width, r.height) < 18:
        return True
    # Bottom-right title block text (keep long parcel lines like 1097.8,747.4 -> 1194.1,707.1!)
    if r.y0 > 700 and r.x0 > 880 and max(r.width, r.height) < 35:
        return True
    # Outer corner crop ticks
    if (r.x0 < 25 or r.x1 > pw - 25) and (r.y0 < 25 or r.y1 > ph - 25) and max(r.width, r.height) < 60:
        return True
    return False


def _extract_faces(snap_tol: float = 1.5, dash_gap: float = 18.0, town_gap: float = 32.0, min_area_pt2: float = 12.0):
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height

    bdy: list[LineString] = []
    town: list[LineString] = []
    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if _in_title_text_only(r, pw, ph):
            continue
        if ck in ("red", "gray", "magenta", "green"):
            continue
        if ck == "blue":
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if max(r.width, r.height) >= 8.0:
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
            continue
        if ck == "black":
            if w < 0.35:
                continue
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]
            mx = max(lens)
            tot = sum(lens)
            if w >= 1.1:
                if len(segs) <= 3 and (mx >= 12.0 or (len(segs) == 1 and mx >= 1.8)):
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        town.append(ls)
                        bdy.append(ls)
                continue
            if w >= 0.62:
                # Keep curved road arcs (total length >= 5.0 pt), not just single long segments
                if mx >= 5.0 or tot >= 5.0:
                    for p1, p2 in segs:
                        bdy.append(LineString([p1, p2]))
                continue
            if len(segs) >= 4 and mx < 3.5 and max(r.width, r.height) < 5.0:
                continue
            for p1, p2 in segs:
                bdy.append(LineString([p1, p2]))

    # Bridge wide dashed town lines first
    if town:
        u = unary_union(town)
        tn = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        for _ in range(3):
            br = ES._bridge_collinear_dashes(tn, max_gap=town_gap, max_perp=1.2, max_angle_deg=10.0)
            if len(br) == len(tn):
                break
            u2 = unary_union(br)
            tn = [g for g in (u2.geoms if hasattr(u2, "geoms") else [u2]) if isinstance(g, LineString) and g.length > 0.05]
        bdy.extend(tn)

    # Add audited exact-coordinate gap closures
    for _desc, a, b in MANUAL_CLOSURES:
        bdy.append(LineString([a, b]))

    # Iteratively bridge collinear exploded dashes
    cur = list(bdy)
    for _ in range(3):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        br = ES._bridge_collinear_dashes(noded, max_gap=dash_gap, max_perp=1.0, max_angle_deg=12.0)
        if len(br) == len(noded):
            cur = noded
            break
        cur = br

    # Exact-float overshoot snapping (no set_precision rounding off diagonal lines!)
    for _ in range(4):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        deg = Counter()
        for ls in noded:
            deg[(ls.coords[0][0], ls.coords[0][1])] += 1
            deg[(ls.coords[-1][0], ls.coords[-1][1])] += 1
        tree = STRtree(noded)
        extras = []
        for idx, ls in enumerate(noded):
            for ei in (0, -1):
                pt = ls.coords[ei]
                if deg[(pt[0], pt[1])] != 1:
                    continue
                p = Point(pt)
                best_d = snap_tol + 1e-6
                best_q = None
                for ci in tree.query(p.buffer(snap_tol)):
                    if ci == idx:
                        continue
                    d = p.distance(noded[ci])
                    if 0.0 < d <= best_d:
                        best_d = d
                        _, q = nearest_points(p, noded[ci])
                        best_q = (q.x, q.y)
                if best_q is not None:
                    dx, dy = best_q[0] - pt[0], best_q[1] - pt[1]
                    ln = math.hypot(dx, dy)
                    if ln > 1e-6:
                        ov = (best_q[0] + dx / ln * 0.02, best_q[1] + dy / ln * 0.02)
                        extras.append(LineString([pt, ov]))
        if not extras:
            cur = noded
            break
        cur = noded + extras

    u = unary_union(cur)
    faces = [p for p in polygonize(u) if p.area >= min_area_pt2 and not p.is_empty]
    return faces, pg


def _load_or_run_ocr(ocr_cache_path: str | None) -> list[dict]:
    if ocr_cache_path and os.path.exists(ocr_cache_path):
        return json.load(open(ocr_cache_path))
    roll_lut = LS._build_roll_lookup(SHEET)
    mask, _pw, _ph, _north = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
    crops = LS._extract_label_crops(mask, scale=4.0, is_urban=False)
    ocr_res = LS._ocr_crops_montage(crops)
    items = []
    for c, (txt, conf) in zip(crops, ocr_res):
        norm = LS._norm_ocr_lot(txt)
        in_roll = bool(norm and (norm in roll_lut or norm.replace(".", "-") in roll_lut))
        items.append({"cx": c["cx"], "cy": c["cy"], "bbox_pt": c["bbox_pt"], "raw": txt, "norm": norm, "conf": conf, "in_roll": in_roll})
    return items


def build(ocr_cache_path: str | None = None):
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    roll_lots = set(exp["lots"].keys())
    roll_lut = LS._build_roll_lookup(SHEET)
    ft_per_pt = raw["ft_per_pt"]

    faces, pg = _extract_faces()
    ocr_items = _load_or_run_ocr(ocr_cache_path)

    # First assign OCR candidates to containing faces
    tree = STRtree(faces)
    poly_cands: dict[int, list[dict]] = defaultdict(list)
    for it in ocr_items:
        norm = it.get("norm")
        if not norm:
            continue
        if not it.get("in_roll") and norm.isdigit() and int(norm) > 500:
            continue
        pt = Point(it["cx"], it["cy"])
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            poly_cands[min(hits, key=lambda i: faces[i].area)].append(it)

    assigned: dict[int, dict] = {}
    for pi, cands in poly_cands.items():
        cands.sort(key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["norm"] else 0), reverse=True)
        best = cands[0]
        norm = best["norm"]
        canon = None
        if norm in roll_lut:
            canon = roll_lut[norm][0][0]
        elif norm.replace(".", "-") in roll_lut:
            canon = roll_lut[norm.replace(".", "-")][0][0]
        assigned[pi] = {
            "lot_canon": canon or norm.replace(".", "-"),
            "lot_raw": best["raw"],
            "in_roll_2023": bool(canon is not None),
            "is_partial": False,
            "note": "glm-ocr verified",
        }

    # Apply explicit manual point overrides
    override_polys = set()
    for lot_canon, lot_raw, (x, y), is_partial, note in POINT_OVERRIDES:
        pt = Point(x, y)
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if not hits:
            print(f"[WARN] {SHEET} override {lot_canon} at ({x},{y}) hit NO polygon!")
            continue
        pi = min(hits, key=lambda i: faces[i].area)
        override_polys.add(pi)
        assigned[pi] = {
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "in_roll_2023": lot_canon in roll_lots,
            "is_partial": is_partial,
            "note": note,
        }

    # Determine explicit drops (roads/brooks/remnants) + drop unlabeled non-parcel faces
    drop_polys = set()
    for _desc, (x, y) in DROP_AT_POINTS:
        pt = Point(x, y)
        for i in tree.query(pt):
            if faces[int(i)].contains(pt) and int(i) not in override_polys:
                drop_polys.add(int(i))

    # Build final parcels list: keep all labeled parcels; drop road corridors, water, and unlabeled slivers
    parcels = []
    for i, poly in enumerate(faces):
        if i in drop_polys:
            continue
        area_ac = poly.area * (ft_per_pt ** 2) / 43560.0
        meta = assigned.get(i)
        if meta is None:
            # Drop unlabeled roads/streams/tiny slivers
            continue
        rp = poly.representative_point()
        rings = [
            [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
        ] + [
            [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
        ]
        parcels.append({
            "id": len(parcels),
            "lot_canon": meta["lot_canon"],
            "lot_raw": meta["lot_raw"],
            "rings": rings,
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(area_ac, 4),
            "in_roll_2023": meta["in_roll_2023"],
            "is_partial": meta["is_partial"],
            "note": meta["note"],
        })

    # Audit counts & missing roll lots
    found_in_roll = {p["lot_canon"] for p in parcels if p["in_roll_2023"]}
    missing_lots = sorted(roll_lots - found_in_roll)
    missing_roll_lots = [
        {"lot": m, "reason": KNOWN_MISSING_REASONS.get(m, "not matched on sheet")}
        for m in missing_lots
    ]
    lot_counts = Counter(p["lot_canon"] for p in parcels if p["lot_canon"])
    dups = {k: v for k, v in lot_counts.items() if v > 1}
    extra_not_in_roll = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2023"])
    unlabeled = sum(1 for p in parcels if not p["lot_canon"])

    out = {
        "sheet": SHEET,
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "ft_per_pt": raw["ft_per_pt"],
        "m_per_pt": raw["m_per_pt"],
        "north_arrow": raw["north_arrow"],
        "town_lines": raw["town_lines"],
        "road_lines": raw["road_lines"],
        "water_lines": raw["water_lines"],
        "gray_lines": raw["gray_lines"],
        "parcels": parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": {
            "polys": len(parcels),
            "labeled": len(parcels) - unlabeled,
            "in_roll_2023": len(found_in_roll),
            "expected_roll_2023": len(roll_lots),
            "unlabeled": unlabeled,
            "extra_not_in_roll": extra_not_in_roll,
        },
    }

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    # Render QA verified overlay
    qa_sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qa_sc, qa_sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    ov = img.copy()
    for p in parcels:
        pts = np.array([[x * qa_sc, y * qa_sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (95, 205, 95) if not p["is_partial"] else (180, 215, 95)
        elif p["lot_canon"]:
            col = (80, 195, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(ov, [pts], col)
        for h in p["rings"][1:]:
            cv2.fillPoly(ov, [np.array([[x * qa_sc, y * qa_sc] for x, y in h], dtype=np.int32)], (255, 255, 255))
        cv2.polylines(img, [pts], True, (110, 40, 0), 1)
    bl = cv2.addWeighted(ov, 0.30, img, 0.70, 0)
    for p in parcels:
        if p["lot_canon"]:
            cx, cy = int(p["rep_pt"][0] * qa_sc), int(p["rep_pt"][1] * qa_sc)
            cv2.putText(bl, p["lot_canon"], (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 170), 1, cv2.LINE_AA)
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, bl)

    print(f"{SHEET} verified: {out['counts']} dups={dups}")
    print(f"  missing ({len(missing_lots)}): {missing_lots}")
    print(f"  extra not in roll ({extra_not_in_roll}): {sorted(p['lot_canon'] for p in parcels if p['lot_canon'] and not p['in_roll_2023'])}")
    print(f"  unlabeled dropped: {len(faces) - len(parcels)} (explicit drop={len(drop_polys)})")
    # Print any unlabeled face >= 0.5 ac for audit
    big_unlab = []
    for i, poly in enumerate(faces):
        if i in drop_polys or i in assigned:
            continue
        ac = poly.area * (ft_per_pt ** 2) / 43560.0
        if ac >= 0.5:
            rp = poly.representative_point()
            big_unlab.append((round(ac, 2), [round(rp.x, 1), round(rp.y, 1)]))
    print(f"  unlabeled >=0.5 ac dropped ({len(big_unlab)}): {big_unlab}")
    return out


if __name__ == "__main__":
    cache = sys.argv[1] if len(sys.argv) > 1 else None
    build(ocr_cache_path=cache)
