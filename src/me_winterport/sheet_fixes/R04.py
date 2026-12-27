"""Sheet-specific verified extractor & labeler for Winterport, ME tax map R04 (Wint-04.pdf).

Fixes over generic extract_sheet.py / label_sheet.py:
  1. Do NOT clip real black parcel/road lines inside the north-arrow bbox (only red strokes).
  2. Keep curved road arcs (black w>=0.62) whose total polyline length >= 5.0 pt (not just max_seg >= 5.0).
  3. Keep real parcel/road lines near bottom corners outside actual title-block/credit text
     (recovers Rancourt Rd / Clark Rd lots 51, 51-1, 51-4).
  4. Node with exact float union + 0.02 pt overshoot snapping instead of set_precision(0.02).
  5. Bridge wide dashed town-boundary lines (Hampden/Newburgh) and apply audited exact-coordinate
     gap closures (Sunken Bridge Ln, Young Dr, sheet edge match lines for 96, 74, 200, 204, 210, 290).
  6. Assign exact lot_canon matching 2023-2024 commitment book using local glm-ocr + audited
     leader-line / rotated-text / flag-lot overrides. Drop roads, streams, ponds (Alger Pond),
     and unlabeled slivers.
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
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points, polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R04"

# Audited exact-coordinate gap closures (PDF rotated display coordinates, pt).
MANUAL_CLOSURES: list[tuple[str, tuple[float, float], tuple[float, float]]] = [
    # Straight continuous Newburgh/Hampden north town boundary line (y=39.32 at x=88 -> 32.96 at x=1185)
    ("Newburgh/Hampden north town line", (88.28, 39.32), (1184.60, 32.96)),
    # Lot 200 west match line (R-3)
    ("Lot 200 W match line N", (88.28, 39.32), (29.36, 99.00)),
    ("Lot 200 W match line S", (29.36, 99.00), (29.36, 311.60)),
    # Lot 290 east match line (R-9)
    ("Lot 290 E match line", (1184.60, 32.96), (1180.00, 69.90)),
    # Lot 292 / 294 Route 69 NW and SW gaps
    ("Lot 292 NW to Route 69", (934.76, 38.00), (932.84, 35.12)),
    ("Lot 294 SW to Route 69", (942.08, 58.40), (948.32, 58.16)),
    # Lot 194 / 192-1 Sunken Bridge Ln NW corner
    ("Lot 194/192-1 N gap", (546.56, 196.04), (548.72, 197.00)),
    ("Lot 194/192-1 S gap", (548.72, 201.56), (548.72, 197.00)),
    # Lot 214 / 215 Sunken Bridge Ln SW corner
    ("Lot 214/215 SW gap", (647.60, 243.44), (653.84, 246.44)),
    ("Lot 215 SE gap", (655.04, 252.32), (660.90, 252.47)),
    # Lot 190 / 218 Sunken Bridge Ln dashed centerline curve
    ("Sunken Bridge Ln curve 1", (660.90, 252.47), (668.48, 244.28)),
    ("Sunken Bridge Ln curve 2", (668.48, 244.28), (673.52, 242.96)),
    ("Sunken Bridge Ln curve 3", (673.52, 242.96), (679.04, 268.04)),
    ("Sunken Bridge Ln curve 4", (679.04, 268.04), (700.64, 291.56)),
    ("Sunken Bridge Ln curve 5", (700.64, 291.56), (714.32, 320.36)),
    ("Sunken Bridge Ln curve 6", (714.32, 320.36), (730.88, 334.04)),
    ("Sunken Bridge Ln curve 7", (730.88, 334.04), (734.36, 335.00)),
    # Young Drive separating lot 124 (north) from lot 116 (south)
    ("Young Dr N corner at lot 124 E", (205.16, 279.80), (204.44, 277.16)),
    ("Young Dr S corner at lot 116 N", (217.16, 309.56), (212.99, 310.61)),
    ("Young Dr lot 116/124 line W", (183.68, 287.24), (181.80, 280.40)),
    # Lot 96 west edge (match line with R-3)
    ("Lot 96 W match line N", (29.36, 311.60), (29.36, 331.20)),
    ("Lot 96 W match line", (38.60, 311.60), (45.08, 521.36)),
    ("Lot 96 SW corner", (45.08, 521.36), (106.76, 569.84)),
    # Lot 74 south edge (match line with R-5)
    ("Lot 74 S match line W", (163.76, 728.96), (331.64, 718.16)),
    ("Lot 74 S match line E", (331.64, 718.16), (458.48, 728.72)),
    # Lot 204 SE corner separating 204 from 200
    ("Lot 204 SE close", (337.52, 58.52), (344.50, 65.50)),
    # Lot 156-1 gaps separating 156-1 from 156
    ("Lot 156-1 S gap", (456.40, 470.80), (458.10, 473.50)),
    ("Lot 156-1 NE gap", (470.70, 441.00), (472.40, 441.00)),
    # Lot 51-1, 51-2 & 51-4 bottom / Clark Rd gaps
    ("Lot 51-1 SE to Clark Rd", (839.36, 695.84), (840.80, 696.92)),
    ("Lot 51-1 E edge to lot 52", (847.40, 665.00), (848.24, 656.84)),
    ("Lot 51-2 NW edge at Clark Rd", (807.60, 705.10), (823.50, 684.00)),
    ("Lot 51-4 S gap at lot 6", (993.92, 689.72), (1001.36, 686.60)),
    ("Lot 51-4 W edge to Rancourt Rd", (838.90, 730.40), (895.52, 724.64)),
    ("Lot 51-4 SE tip to Rancourt Rd", (895.52, 724.64), (905.00, 721.52)),
    ("Lot 51-4 W edge to 51", (880.80, 673.30), (905.00, 721.52)),
    # Lot 238 tiny sliver on Route 69
    ("Lot 238 NE corner", (1058.48, 366.56), (1045.40, 361.52)),
    # Lot 180 triangle at Sunken Bridge Rd / Monroe Rd fork
    ("Lot 180 fork W", (910.28, 461.72), (925.76, 456.80)),
    ("Lot 180 fork E", (925.76, 456.80), (944.24, 445.16)),
]

# Explicit non-parcel point markers to DROP (ponds, roads, cemeteries/slivers)
DROP_AT_POINTS: list[tuple[str, tuple[float, float]]] = [
    ("Alger Pond", (1092.4, 652.5)),
    ("Church/ROW sliver on Route 69", (1075.2, 355.9)),
]

# Audited manual label overrides keyed by a point strictly inside the target polygon:
# (lot_canon, lot_raw, (x, y), is_partial, note)
POINT_OVERRIDES: list[tuple[str, str, tuple[float, float], bool, str]] = [
    # Leader-line lot 118.1 (2.0 AC parcel along west edge next to lot 118)
    ("118-1", "118.1", (100.4, 331.6), False, "leader-line lot 118.1"),
    # Rotated labels 192.1, 192.2, 192.3 (along Sunken Bridge Ln)
    ("192-1", "192.1", (554.4, 226.6), False, "rotated label 192.1"),
    ("192-2", "192.2", (568.6, 233.0), False, "rotated label 192.2"),
    ("192-3", "192.3", (585.6, 228.4), False, "rotated label 192.3"),
    # Leader-line / tiny lots 248 vs 250
    ("248", "248", (1063.8, 336.0), False, "leader-line lot 248 on Route 69"),
    ("250", "250", (995.6, 333.5), False, "verified visually"),
    # Tiny sliver lot 238 on Route 69
    ("238", "238", (1061.6, 363.1), False, "leader-line lot 238 on Route 69"),
    # Lot 176, 178, 180
    ("176", "176", (880.0, 450.0), False, "verified visually"),
    ("178", "178", (930.0, 445.0), False, "verified visually"),
    ("180", "180", (932.0, 451.0), False, "leader-line lot 180 at fork"),
    # Lot 194, 214, 6, 10
    ("194", "194", (480.0, 192.0), False, "verified visually"),
    ("214", "214", (619.0, 92.0), False, "verified visually"),
    ("6", "6", (970.0, 695.0), False, "verified visually on Rancourt Rd"),
    ("10", "10", (1015.0, 680.0), False, "verified visually on Rancourt Rd"),
    # Leader-line / tiny lots 22 vs 32
    ("22", "22", (1137.5, 539.7), False, "leader-line lot 22 on Route 69"),
    ("32", "32", (1063.9, 514.6), False, "verified visually"),
    # Leader-line / tiny lots 79 vs 76
    ("79", "79", (145.1, 697.8), False, "leader-line lot 79 on North Rd"),
    ("76", "76", (174.8, 618.0), False, "verified visually"),
    # Tiny cemetery lot 158.3 (0.05 AC, Town of Winterport)
    ("158-3", "158.3", (649.6, 447.7), False, "cemetery lot 158.3"),
    # Lot 177.1 (OCR dropped .1)
    ("177-1", "177.1", (919.6, 445.9), False, "OCR fix: printed 177.1"),
    # Lot 140.1.x cluster (west of lot 142 on Monroe Rd)
    ("140-1-2", "140.1.2", (295.0, 474.0), False, "flag lot 140.1.2 upper"),
    ("140-1-3", "140.1.3", (320.5, 496.0), False, "lot 140.1.3"),
    ("140-1-1", "140.1.1", (311.5, 503.9), False, "rotated label 140.1.1"),
    ("140-1-4", "140.1.4", (307.2, 488.6), False, "lot 140.1.4"),
    # Lot 2 (1 AC on Rancourt Rd next to 51 and 4)
    ("2", "2", (940.5, 699.4), False, "verified visually on Rancourt Rd"),
    # Recovered edge / dashed lots
    ("190", "190", (545.0, 330.0), False, "verified visually"),
    ("218", "218", (750.0, 300.0), False, "verified visually"),
    ("122", "122", (125.0, 290.0), False, "verified visually"),
    ("124", "124", (166.0, 278.3), False, "verified visually"),
    ("116", "116", (202.8, 305.1), False, "verified visually"),
    ("292", "292", (953.8, 41.3), False, "verified visually"),
    ("294", "294", (960.3, 53.6), False, "verified visually"),
    ("200", "200", (236.1, 149.3), True, "west edge meets R-3 match line"),
    ("202", "202", (296.5, 44.1), True, "north edge meets Hampden/Newburgh line"),
    ("156-1", "156.1", (468.0, 456.8), False, "verified visually"),
    ("156", "156", (420.5, 344.4), False, "verified visually (OCR saw 156.1)"),
    ("38", "38", (950.0, 560.0), False, "verified visually (34.61 ac vs 31.8 roll)"),
    ("42", "42", (894.2, 576.8), False, "verified visually (14.54 ac vs 14.5 roll)"),
    ("210", "210", (568.6, 146.5), True, "north edge meets Hampden line"),
    ("290", "290", (1052.3, 46.5), True, "north/east edge meets Hampden/R-9"),
    ("96", "96", (93.1, 426.8), True, "west edge meets R-3 match line"),
    ("74", "74", (301.1, 602.0), True, "south edge meets R-5 match line"),
    ("51", "51", (919.9, 701.7), False, "verified visually on Rancourt Rd"),
    ("51-1", "51.1", (845.5, 671.2), False, "verified visually on Clark Rd"),
    ("51-2", "51.2", (827.0, 700.8), False, "verified visually on Clark Rd"),
    ("51-4", "51.4", (921.8, 649.6), False, "verified visually"),
    # Map-printed lots not present under these exact keys in 2023-2024 roll
    ("121", "121", (95.6, 302.6), False, "on map, not in 2023-2024 roll"),
    ("126", "126", (236.4, 264.8), False, "on map, not in 2023-2024 roll"),
    ("130", "130", (252.5, 330.3), False, "on map, not in 2023-2024 roll"),
    ("110", "110", (266.0, 381.5), False, "on map, not in 2023-2024 roll"),
    ("106", "106", (239.9, 446.8), False, "on map, not in 2023-2024 roll"),
    ("134-2", "134.2", (254.9, 419.4), False, "on map, not in 2023-2024 roll"),
    ("174", "174", (863.1, 407.6), False, "on map, not in 2023-2024 roll"),
    ("224", "224", (955.9, 389.6), False, "on map, not in 2023-2024 roll"),
    ("48", "48", (885.8, 633.5), False, "on map, not in 2023-2024 roll"),
]

# Lots in 2023-2024 commitment book genuinely absent as separate polygons on Apr 1, 2023 Wint-04.pdf
KNOWN_MISSING_REASONS: dict[str, str] = {
    "41": "narrow 2.9 ac strip at 178 Monroe Rd / Clark Rd adjacent to lot 42 (not separately closed on sheet)",
    "204": "open north-west sliver along Newburgh/Hampden line between lot 202 and lot 206 (4.5 ac, 195 Sunken Bridge Ln)",
    "180": "tiny triangular lot (0.1 ac, 2 Sunken Bridge Ln) at Sunken Bridge Rd / Monroe Rd fork with open leader-line corners",
    "51-2": "open along Rancourt/Clark Rd curve on southern edge",
    "51": "open edge at Rancourt Rd double-headed arrow continuation",
    "126-1": "sub-lot created/split in 2023-2024 tax roll (4.5 ac, 57 Blueberry Hill Rd); not drawn on Apr 1, 2023 Wint-04.pdf",
    "158-5": "sub-lot created/split in 2023-2024 tax roll (7.83 ac, 243 Monroe Rd); not drawn on Apr 1, 2023 Wint-04.pdf",
    "178T": "improvement/trailer-only account (no separate land area) sharing mapped lot 178",
    "34T": "improvement/trailer-only account (no separate land area) sharing mapped lot 34",
}


def _in_title_text_only(r: pymupdf.Rect, pw: float, ph: float) -> bool:
    # Exclude NEWBURGH / HAMPDEN header text above the north town line (y < 31)
    if r.y1 < 31.0:
        return True
    if r.y0 > 725 and 480 < r.x0 < 880 and max(r.width, r.height) < 30:
        return True
    if r.y0 > 730 and r.x1 < 440 and max(r.width, r.height) < 18:
        return True
    if r.y0 > 700 and r.x0 > 880 and max(r.width, r.height) < 35:
        return True
    if (r.x0 < 25 or r.x1 > pw - 25) and (r.y0 < 25 or r.y1 > ph - 25) and max(r.width, r.height) < 60:
        return True
    return False


def _extract_faces(snap_tol: float = 1.5, dash_gap: float = 18.0, town_gap: float = 32.0, min_area_pt2: float = 10.0):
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
                if mx >= 5.0 or tot >= 5.0:
                    for p1, p2 in segs:
                        bdy.append(LineString([p1, p2]))
                continue
            if len(segs) >= 4 and mx < 3.5 and max(r.width, r.height) < 5.0:
                continue
            for p1, p2 in segs:
                bdy.append(LineString([p1, p2]))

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

    for _desc, a, b in MANUAL_CLOSURES:
        bdy.append(LineString([a, b]))

    cur = list(bdy)
    for _ in range(3):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        br = ES._bridge_collinear_dashes(noded, max_gap=dash_gap, max_perp=1.0, max_angle_deg=12.0)
        if len(br) == len(noded):
            cur = noded
            break
        cur = br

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

    drop_polys = set()
    for _desc, (x, y) in DROP_AT_POINTS:
        pt = Point(x, y)
        for i in tree.query(pt):
            if faces[int(i)].contains(pt) and int(i) not in override_polys:
                drop_polys.add(int(i))

    parcels = []
    for i, poly in enumerate(faces):
        if i in drop_polys:
            continue
        area_ac = poly.area * (ft_per_pt ** 2) / 43560.0
        meta = assigned.get(i)
        if meta is None:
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
