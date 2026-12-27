"""Reproducible vector extraction, gap-closing, OCR labeling, and verification
for Winterport, ME tax map sheet R01 (Wint-01.pdf).

Improvements over generic extract_sheet.py:
  1. Preserves curved Bezier segments for w=0.72 road edges (e.g. Bonnie Way
     cul-de-sac, Stream Rd, Kendall Rd) and w=0.48 parcel arcs instead of
     dropping drawings with max_seg < 5.0 pt.
  2. Uses shapely.union_all(..., grid_size=0.15) after snapping so diagonal
     T-junctions never un-split.
  3. Bridges remaining cartographer gaps and closes sheet-edge match lines
     (tagging match-line-clipped parcels as is_partial=True).
  4. Drops non-parcel faces (hatched ponds/marsh, road corridors, adjacent-map
     slivers, tiny unlabeled artifacts).
  5. Labels via local glm-ocr on pure-red glyph crops, cross-checks against
     R01.expected_roll.json (including acreage checks), and applies visually
     verified overrides.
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
from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R01"

# Explicit line bridges in visual PDF pt coordinates (1224x792):
#   (p1, p2, comment)
EXTRA_BRIDGES: list[tuple[tuple[float, float], tuple[float, float], str]] = [
    # R01-95 ("FARM") top R-2 match line (continues onto R02 as "Part of Map R1 Lot 95")
    ((312.4, 25.3), (605.6, 38.7), "R-2 top match line closing R01-95"),
    # R01-39 & R01-37 MONROE dashed town line
    ((614.6, 483.7), (703.6, 563.4), "MONROE dashed town line closing R01-39"),
    ((718.3, 577.3), (734.0, 592.4), "MONROE dashed town line closing R01-37"),
    # R01-87 SW dashed boundary (691.41')
    ((303.6, 235.4), (308.0, 240.9), "R01-87 NW corner connecting to Stream Rd"),
    ((322.3, 258.1), (336.3, 274.9), "Dashed SW line closing R01-87"),
    ((333.2, 271.4), (357.4, 298.9), "Dashed SW line closing R01-87 SE corner"),
    # R01-149 (18 Kendall Rd, 0.23 ac) dashed rectangle
    ((737.1, 326.0), (743.7, 325.3), "R01-149 north dashed edge"),
    ((737.2, 331.3), (737.2, 333.9), "R01-149 west dashed edge"),
    ((737.4, 339.1), (740.1, 338.8), "R01-149 south dashed edge"),
    # R01-133-6 cul-de-sac edge closing 133.6 (1.83 ac)
    ((645.8, 305.0), (647.9, 310.3), "R01-133-6 Bonnie Way cul-de-sac arc"),
    ((647.9, 310.3), (647.5, 318.3), "R01-133-6 Bonnie Way east edge"),
]

# Polygons to drop (matched by interior point (x, y) in PDF pt)
DROP_POINTS: list[tuple[float, float, str]] = [
    (972.6, 597.5, "Letter 'O' inside FRANKFORT map label"),
    (93.9, 196.2, "Letter inside MONROE map label"),
    (94.3, 170.7, "Letter inside MONROE map label"),
    (589.3, 478.1, "Letter inside MONROE map label"),
    (608.3, 494.9, "Letter inside MONROE map label"),
]

# Visually verified manual label overrides keyed by interior point (x, y) in PDF pt:
#   (x, y, lot_canon, lot_raw, is_partial, note)
MANUAL_LABELS: list[tuple[float, float, str, str, bool, str]] = [
    # Lot 39 / 37 / 87 newly closed via town-line bridges
    (650.0, 520.0, "39", "39", False, "Closed along MONROE dashed town line; visually verified"),
    (701.7, 551.0, "37", "37", False, "Closed along MONROE dashed town line; visually verified"),
    (734.9, 582.1, "35", "35", False, "Visually verified 35 (4.59 ac)"),
    (367.9, 274.6, "83", "83", False, "Visually verified 83 (3.0 ac)"),
    (354.6, 261.3, "85", "85", False, "Visually verified 85 (2.8 ac)"),
    (330.0, 245.0, "87", "87", False, "Closed along SW dashed boundary; visually verified (5.2 ac)"),
    # Fix 130 / 131 / 133-1 / 134 / 133-6 / 141
    (594.5, 336.0, "130", "130", False, "Visually verified 130 (2.22 ac)"),
    (616.3, 334.5, "131", "131", False, "Visually verified 131 (2.22 ac)"),
    (633.9, 334.5, "133-1", "133.1", False, "OCR missed label due to dot/leader line; visually verified"),
    (662.0, 302.0, "133-6", "133.6", False, "Closed along Bonnie Way cul-de-sac arc; visually verified"),
    (691.7, 356.7, "138", "138", False, "OCR missed label due to dot/leader line; visually verified"),
    (721.3, 344.0, "141", "141", False, "Reassigned from 138 stolen via leader line; visually verified"),
    (754.5, 382.1, "147", "147", False, "Rotated red label missed by OCR; visually verified"),
    (750.0, 371.3, "148", "148", False, "OCR read '48.'; printed 148 on map (not in 2023 roll)"),
    (740.5, 332.6, "149", "149", False, "OCR misread rotated 149 as 184; visually verified 149 (18 Kendall Rd)"),
    # Stream Rd / Tibbetts Bridge cluster
    (1064.8, 534.5, "205", "205", False, "OCR missed 205; visually verified"),
    (1077.7, 532.3, "207", "207", False, "OCR missed 207; visually verified"),
    (1084.6, 522.5, "209", "209", False, "Rotated red label missed by OCR; visually verified"),
    (995.9, 519.5, "197", "197", False, "OCR misread 197 as 79; visually verified"),
    (1012.0, 520.0, "199", "199", False, "OCR assigned 197.1 via leader; visually verified 199 (3.69 ac)"),
    (916.1, 496.4, "23", "23", False, "OCR misread 23 as 232; visually verified"),
    (1004.0, 551.0, "13", "13", False, "Visually verified 13 (0.25 ac, 580 Stream Rd)"),
    # Lot 67 / 69.1 / 69.2 swap
    (507.7, 345.1, "69-2", "69.2", False, "OCR stolen by lot 67; visually verified 69.2 (0.64 ac)"),
    (530.9, 383.8, "67", "67", False, "OCR stolen by 69.2; visually verified 67 (8.74 ac)"),
    (456.5, 401.8, "69-1", "69.1", False, "Visually verified 69.1 (1 ac, subd #10)"),
    # Land-hooked brook/stream split parts (secondary polygons kept with clear notes)
    (944.9, 362.8, "195", "195", True, "Land-hooked north/west part of R01-195 across Littlefield Brook"),
    (1018.6, 470.9, "195", "195", True, "Land-hooked south part of R01-195 across brook"),
    (161.5, 138.5, "93", "93", True, "Land-hooked north part of R01-93 across brook"),
    (303.0, 203.4, "89", "89", True, "Land-hooked east part of R01-89 across brook"),
    (275.2, 140.3, "95", "95", True, "Land-hooked NE sliver of R01-95 across brook"),
    (955.9, 563.3, "21", "21", True, "Land-hooked SE part of lot 21 (586 Stream Rd); roll lot R01-17"),
]

# Parcels known to be clipped by sheet match line / edge (lot_canon -> note)
PARTIAL_LOTS: dict[str, str] = {
    "95": "Clipped by top R-2 match line; remainder printed on R02 as 'Part of Map R1 Lot 95'",
}

# Explanations for 2023-2024 roll lots without a separate drawable parcel polygon
MISSING_REASONS: dict[str, str] = {
    "5T": "Building/mobile home account (taxacres=null) on R01-5",
    "73T": "Building/mobile home account (taxacres=null) on R01-73",
    "138-T": "Building/mobile home account (taxacres=null) on R01-138",
    "139-T": "Building/mobile home account (taxacres=null) on R01-139",
    "167A": "Building/improvement account (taxacres=null) on R01-167",
    "167T": "Building/mobile home account (taxacres=null) on R01-167",
    "171-T": "Building/mobile home account (taxacres=null) on R01-171",
    "184-TA": "Building/mobile home account (taxacres=null) on R01-184",
    "193-T": "Building/mobile home account (taxacres=null) on R01-193",
    "197T": "Building/mobile home account (taxacres=null) on R01-197",
    "197-1": "Tiny 0.1 ac sliver between R01-197 and R01-199; open/unclosed road frontage wedge",
    "211-T": "Building/mobile home account (0.92 ac) on R01-211",
    "211A": "Building/improvement account (taxacres=null) on R01-211",
    "17": "2023 roll lists R01-17 at 586 Stream Rd (23.93 ac); map prints lot 21 (18.5+2.8 ac) at 586/594 Stream Rd",
    "43-1": "1.13 ac lot at 13 Fisher Rd; no separate lot 43.1 boundary drawn on 2023 map",
}


def _cluster_dangles(lines: list[LineString], tol: float = 0.40) -> list[LineString]:
    """Snap pairs of dangling endpoints within `tol` pt to their midpoint so
    Bezier-to-Line joins never crack during grid-snapped union."""
    deg = Counter()
    for ls in lines:
        deg[ES._pt_key(ls.coords[0], 2)] += 1
        deg[ES._pt_key(ls.coords[-1], 2)] += 1
    dangs = []
    pts = []
    for i, ls in enumerate(lines):
        for ei in (0, -1):
            p = ls.coords[ei]
            if deg[ES._pt_key(p, 2)] == 1:
                dangs.append((i, ei, p))
                pts.append(Point(p))
    if len(dangs) < 2:
        return lines
    tree = STRtree(pts)
    moves = {}
    used = set()
    pairs = []
    for a in range(len(dangs)):
        pa = dangs[a][2]
        for b in tree.query(pts[a].buffer(tol)):
            b = int(b)
            if b <= a:
                continue
            pb = dangs[b][2]
            d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if 1e-6 < d <= tol:
                pairs.append((d, a, b))
    pairs.sort()
    for d, a, b in pairs:
        if a in used or b in used:
            continue
        used.add(a); used.add(b)
        pa, pb = dangs[a][2], dangs[b][2]
        mid = ((pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0)
        moves[(dangs[a][0], dangs[a][1])] = mid
        moves[(dangs[b][0], dangs[b][1])] = mid
    if not moves:
        return lines
    out = []
    for i, ls in enumerate(lines):
        c = list(ls.coords)
        if (i, 0) in moves:
            c[0] = moves[(i, 0)]
        if (i, -1) in moves:
            c[-1] = moves[(i, -1)]
        out.append(LineString(c))
    return out


def extract_lines(pg: pymupdf.Page, north: dict | None):
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    bdy_lines = []
    town_lines = []
    road_lines = []
    water_lines = []
    gray_lines = []
    red_glyph_boxes = []

    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if ES._in_margin_or_title(r, pw, ph):
            continue
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue

        if ck == "red":
            if w <= 0.6 and max(r.width, r.height) < 35:
                red_glyph_boxes.append([round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)])
            continue

        if ck == "gray":
            for p1, p2 in ES._extract_items_as_segs(d.get("items") or [], rot):
                gray_lines.append(LineString([p1, p2]))
            continue

        if ck == "blue":
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if max(r.width, r.height) >= 8.0:
                for p1, p2 in segs:
                    ls = LineString([p1, p2])
                    water_lines.append(ls)
                    bdy_lines.append(ls)
            continue

        if ck == "black":
            if w < 0.35:
                continue
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]
            max_seg = max(lens)
            tot_len = sum(lens)
            if w >= 1.1:
                if len(segs) <= 3 and (max_seg >= 12.0 or (len(segs) == 1 and max_seg >= 1.8)):
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        town_lines.append(ls)
                        bdy_lines.append(ls)
                continue
            if w >= 0.62:
                # Preserve curved Bezier road/cul-de-sac arcs split into short segments!
                if tot_len >= 4.0 or max_seg >= 2.0:
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        road_lines.append(ls)
                        bdy_lines.append(ls)
                continue
            # w=0.48 parcel lines: preserve curved Bezier arcs too!
            if len(segs) >= 4 and tot_len < 12.0 and max_seg < 2.0:
                continue
            for p1, p2 in segs:
                bdy_lines.append(LineString([p1, p2]))

    for p1, p2, _ in EXTRA_BRIDGES:
        bdy_lines.append(LineString([p1, p2]))

    noded_town = ES._node_and_snap(town_lines, snap_tol=0.8, drop_isolated_len=8.0, max_iters=1, bridge_dashes=True, max_gap=7.5)
    town_lines = [ls for ls in noded_town if ls.length >= 12.0]

    noded = ES._node_and_snap(bdy_lines, snap_tol=1.5, bridge_dashes=True, max_gap=10.0)
    noded = _cluster_dangles(noded, tol=0.45)
    u = union_all(noded, grid_size=0.15)
    noded_final = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
    return noded_final, town_lines, road_lines, water_lines, gray_lines, red_glyph_boxes


def run(use_ocr: bool = True, render_qa: bool = True):
    C.ensure_dirs()
    info = C.SHEETS[SHEET]
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    ft_per_pt = ES._read_measure_ft_per_pt(doc, pg)
    m_per_pt = ft_per_pt * C.M_PER_FT
    north = ES._detect_north_arrow(pg)

    noded, town_lines, road_lines, water_lines, gray_lines, red_glyph_boxes = extract_lines(pg, north)
    from shapely.ops import polygonize
    faces = list(polygonize(noded))

    # Build gray hatch buffer (to drop hatched ponds/marsh blobs)
    gray_buf = unary_union([ls.buffer(2.5) for ls in gray_lines]) if gray_lines else None
    red_pts = [Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in red_glyph_boxes]
    red_tree = STRtree(red_pts) if red_pts else None

    def count_red(poly: Polygon) -> int:
        if red_tree is None:
            return 0
        return sum(1 for i in red_tree.query(poly) if poly.contains(red_pts[int(i)]))

    kept_polys: list[Polygon] = []
    kept_meta: list[dict] = []
    dropped_log = []
    for poly in faces:
        if poly.is_empty or poly.area < 12.0:
            continue
        area_ac = poly.area * (ft_per_pt ** 2) / 43560.0
        rp = poly.representative_point()

        if any(poly.contains(Point(x, y)) for x, y, _ in DROP_POINTS):
            reason = next(r for x, y, r in DROP_POINTS if poly.contains(Point(x, y)))
            dropped_log.append(("manual", round(area_ac, 2), (round(rp.x, 1), round(rp.y, 1)), reason))
            continue

        # Hatched gray pond/marsh/river channel blobs with no red lot label
        n_red = count_red(poly)
        if gray_buf is not None:
            ov = poly.intersection(gray_buf).area / poly.area
            if ov > 0.35 and n_red == 0 and area_ac < 15.0:
                dropped_log.append(("hatched_water", round(area_ac, 2), (round(rp.x, 1), round(rp.y, 1)), round(ov, 2)))
                continue

        # Road corridor / narrow ROW strip
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 4:
            e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            short_pt, long_pt = min(e1, e2), max(e1, e2)
        else:
            short_pt, long_pt = 0.0, 0.0
        short_ft = short_pt * ft_per_pt
        aspect = long_pt / max(0.05, short_pt)
        compact = (4 * math.pi * poly.area) / max(0.01, poly.length ** 2)

        if short_ft < 85.0 and aspect > 5.0 and compact < 0.20 and n_red == 0:
            dropped_log.append(("road_strip", round(area_ac, 2), (round(rp.x, 1), round(rp.y, 1)), f"w={short_ft:.0f}ft"))
            continue

        # Tiny unlabeled sliver
        if area_ac < 0.08 and n_red == 0:
            dropped_log.append(("tiny_sliver", round(area_ac, 3), (round(rp.x, 1), round(rp.y, 1)), ""))
            continue

        kept_polys.append(poly)
        kept_meta.append({"area_ac": area_ac, "rp": rp, "n_red": n_red})

    # Load expected roll
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]
    roll_lut = LS._build_roll_lookup(SHEET)

    # OCR pure-red crops via local glm-ocr
    poly_tree = STRtree(kept_polys)
    assigned: dict[int, dict] = {}
    used_lots = Counter()

    if use_ocr:
        mask, pw, ph, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
        crops = LS._extract_label_crops(mask, scale=4.0, is_urban=False)
        ocr_res = LS._ocr_crops_montage(crops)
        labels = []
        for c, (txt, conf) in zip(crops, ocr_res):
            norm = LS._norm_ocr_lot(txt)
            if not norm:
                continue
            in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
            if not in_roll and norm.isdigit() and int(norm) > 500:
                continue
            labels.append({
                "cx": c["cx"], "cy": c["cy"], "ocr_raw": txt,
                "lot_norm": norm, "conf": conf, "in_roll": in_roll,
            })

        cands = defaultdict(list)
        unassigned = []
        for lbl in labels:
            pt = Point(lbl["cx"], lbl["cy"])
            hits = [int(i) for i in poly_tree.query(pt) if kept_polys[int(i)].contains(pt)]
            if hits:
                best_i = min(hits, key=lambda i: kept_polys[i].area)
                cands[best_i].append(lbl)
            else:
                unassigned.append(lbl)

        for pi, cl in cands.items():
            cl.sort(key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["lot_norm"] else 0), reverse=True)
            best = cl[0]
            canon = None
            if best["lot_norm"] in roll_lut:
                canon = roll_lut[best["lot_norm"]][0][0]
            elif best["lot_norm"].replace(".", "-") in roll_lut:
                canon = roll_lut[best["lot_norm"].replace(".", "-")][0][0]
            assigned[pi] = {
                "lot_canon": canon or best["lot_norm"].replace(".", "-"),
                "lot_raw": best["ocr_raw"],
                "in_roll": best["in_roll"],
                "is_partial": False,
                "note": "",
            }
            used_lots[assigned[pi]["lot_canon"]] += 1

        # Leader-line fallback for unassigned in-roll labels
        for lbl in unassigned:
            if not lbl["in_roll"]:
                continue
            canon = roll_lut[lbl["lot_norm"]][0][0] if lbl["lot_norm"] in roll_lut else roll_lut[lbl["lot_norm"].replace(".", "-")][0][0]
            if canon in used_lots:
                continue
            pt = Point(lbl["cx"], lbl["cy"])
            best_pi, best_d = None, 12.0
            for ci in poly_tree.query(pt.buffer(best_d)):
                ci = int(ci)
                if ci in assigned:
                    continue
                d = kept_polys[ci].distance(pt)
                if d < best_d:
                    best_d = d
                    best_pi = ci
            if best_pi is not None:
                assigned[best_pi] = {
                    "lot_canon": canon, "lot_raw": lbl["ocr_raw"],
                    "in_roll": True, "is_partial": False, "note": "via_leader",
                }
                used_lots[canon] += 1

    # Apply visually verified manual overrides
    for x, y, lc, lr, is_p, note in MANUAL_LABELS:
        pt = Point(x, y)
        hits = [i for i, poly in enumerate(kept_polys) if poly.contains(pt)]
        if hits:
            pi = min(hits, key=lambda i: kept_polys[i].area)
            assigned[pi] = {
                "lot_canon": lc,
                "lot_raw": lr,
                "in_roll": lc in exp_lots,
                "is_partial": is_p,
                "note": note,
            }

    parcels = []
    for i, poly in enumerate(kept_polys):
        rp = kept_meta[i]["rp"]
        area_ac = kept_meta[i]["area_ac"]
        info_a = assigned.get(i)
        lc = info_a["lot_canon"] if info_a else None
        lr = info_a["lot_raw"] if info_a else None
        in_roll = bool(lc and lc in exp_lots)
        is_part = bool(info_a and info_a.get("is_partial")) or (lc in PARTIAL_LOTS)
        note = info_a.get("note", "") if info_a else ""
        if lc in PARTIAL_LOTS and PARTIAL_LOTS[lc] not in note:
            note = (note + "; " if note else "") + PARTIAL_LOTS[lc]

        parcels.append({
            "id": i,
            "lot_canon": lc,
            "lot_raw": lr,
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(area_ac, 4),
            "in_roll_2023": in_roll,
            "is_partial": is_part,
            "note": note,
        })

    found_in_roll = {p["lot_canon"] for p in parcels if p["in_roll_2023"]}
    missing_lots = sorted(set(exp_lots.keys()) - found_in_roll)
    n_labeled = sum(1 for p in parcels if p["lot_canon"])
    n_in_roll = len(found_in_roll)
    n_unlabeled = sum(1 for p in parcels if not p["lot_canon"])
    n_extra = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2023"])

    out = {
        "sheet": SHEET,
        "map_code": info["map_code"],
        "kind": info["kind"],
        "ft_per_pt": round(ft_per_pt, 6),
        "m_per_pt": round(m_per_pt, 6),
        "north_arrow": north,
        "town_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in town_lines],
        "road_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in road_lines],
        "water_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in water_lines],
        "gray_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in gray_lines],
        "parcels": parcels,
        "missing_roll_lots": [{"lot": m, "reason": MISSING_REASONS.get(m, "Not separately delineated on 2023 map")} for m in missing_lots],
        "counts": {
            "polys": len(parcels),
            "labeled": n_labeled,
            "in_roll_2023": n_in_roll,
            "expected_roll_2023": len(exp_lots),
            "unlabeled": n_unlabeled,
            "extra_not_in_roll": n_extra,
        },
    }

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    if render_qa:
        qa_sc = 2.0
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(qa_sc, qa_sc))
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
        ov = img.copy()
        for p in parcels:
            pts = np.array([[x * qa_sc, y * qa_sc] for x, y in p["rings"][0]], dtype=np.int32)
            if p["in_roll_2023"]:
                col = (110, 210, 110) if not p["is_partial"] else (180, 220, 100)
            elif p["lot_canon"]:
                col = (90, 200, 255)
            else:
                col = (120, 120, 240)
            cv2.fillPoly(ov, [pts], col)
            cv2.polylines(img, [pts], True, (140, 40, 0), 1)
        blended = cv2.addWeighted(ov, 0.28, img, 0.72, 0)
        for p in parcels:
            cx, cy = int(p["rep_pt"][0] * qa_sc), int(p["rep_pt"][1] * qa_sc)
            txt = p["lot_canon"] if p["lot_canon"] else f"?{p['id']}"
            col = (0, 0, 180) if p["lot_canon"] else (0, 0, 255)
            cv2.putText(blended, txt, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(C.QA_DIR, f"{SHEET}_verified.png"), blended)

    print(f"{SHEET}: {out['counts']} (dropped={len(dropped_log)})")
    if dropped_log:
        print("  dropped:", dropped_log[:15])
    # Diagnostics
    unlab = [(p["id"], p["calc_acres_raw"], p["rep_pt"]) for p in parcels if not p["lot_canon"]]
    extra = [(p["id"], p["lot_canon"], p["lot_raw"], p["calc_acres_raw"], p["rep_pt"]) for p in parcels if p["lot_canon"] and not p["in_roll_2023"]]
    dups = [k for k, v in Counter(p["lot_canon"] for p in parcels if p["lot_canon"]).items() if v > 1]
    print(f"  unlabeled ({len(unlab)}):", unlab)
    print(f"  extra ({len(extra)}):", extra)
    print(f"  dups ({len(dups)}):", [(d, [(p['id'], p['calc_acres_raw'], p['rep_pt']) for p in parcels if p['lot_canon']==d]) for d in dups])
    print(f"  missing ({len(missing_lots)}):", [(m, exp_lots[m][0]['taxacres'], exp_lots[m][0]['situs_addr']) for m in missing_lots])
    # Acreage sanity checks
    mism = []
    for p in parcels:
        if p["in_roll_2023"]:
            ta = sum((r["taxacres"] or 0) for r in exp_lots[p["lot_canon"]])
            if ta > 0.5 and abs(p["calc_acres_raw"] - ta) / max(ta, 0.1) > 0.55 and abs(p["calc_acres_raw"] - ta) > 1.5:
                mism.append((p["id"], p["lot_canon"], round(p["calc_acres_raw"], 2), round(ta, 2), p["rep_pt"]))
    print(f"  acre_mismatch ({len(mism)}):", mism)


if __name__ == "__main__":
    run()
