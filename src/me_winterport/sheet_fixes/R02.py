"""Reproducible vector extraction, gap-closing, OCR labeling, and verification
for Winterport, ME tax map sheet R02 (Wint-02.pdf).

Preserves R02's distinct /Measure scale (12.58059 ft/pt vs 12.1914 ft/pt on R01).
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
from shapely.ops import polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R02"

# Explicit line bridges in visual PDF pt coordinates (1224x792):
#   (p1, p2, comment)
EXTRA_BRIDGES: list[tuple[tuple[float, float], tuple[float, float], str]] = [
    # Cartographer open gap between R02-14.1 and R02-16 south corner
    ((773.84, 587.12), (783.75, 582.10), "Gap between R02-14.1 and R02-16"),
    # R02-102 corner dash gaps
    ((402.3, 580.2), (403.8, 581.5), "R02-102 SW corner dash"),
    ((420.1, 565.0), (422.0, 571.9), "R02-102 SE corner dash"),
    # R02-78 NW gap at Monroe Rd
    ((659.0, 88.7), (663.9, 96.3), "R02-78 NW gap at Monroe Rd"),
    # R02-42 NE gap at Goshen Rd
    ((620.5, 662.5), (656.0, 646.0), "R02-42 NE gap at Goshen Rd"),
    # R02-7 bottom R-1 match line to R-5 corner
    ((1041.6, 680.2), (1116.0, 672.2), "R-1 match line bottom of R02-7"),
    # R02-108 / R02-120 dashed divider
    ((162.2, 389.7), (216.0, 462.2), "R02-108/120 dashed line NW segment"),
    ((216.0, 462.2), (222.3, 458.9), "R02-108/120 bend"),
    ((222.3, 458.9), (291.2, 517.4), "R02-108/120 dashed line SE segment"),
    ((291.2, 517.4), (296.5, 522.0), "R02-108/120 SE tail to R-1"),
    # Top R-3 match line across R02-95 and R02-97
    ((228.3, 129.3), (269.2, 129.3), "R-3 match line dash on R02-95"),
    ((109.1, 129.3), (228.3, 129.3), "R-3 match line top edge of R02-97"),
    # Bottom R-1 match line (right section: R02-14, R02-12, R02-7)
    ((891.0, 680.1), (932.1, 680.1), "R-1 match line bottom of R02-14/12"),
    ((932.1, 680.1), (966.9, 680.2), "R-1 match line bottom of R02-12"),
    ((966.9, 680.2), (1041.6, 680.2), "R-1 match line bottom of R02-7"),
    # Bottom R-1 match line (left-center section: R02-44, 43, 42, 32, 30)
    ((602.2, 772.8), (614.5, 768.6), "R-1 match line bottom of R02-44"),
    ((614.5, 768.6), (628.8, 763.6), "R-1 match line bottom of R02-43"),
    ((628.8, 763.6), (653.4, 755.1), "R-1 match line bottom of R02-42"),
    ((653.4, 755.1), (726.0, 736.2), "R-1 match line bottom of R02-32"),
    ((726.0, 736.2), (731.2, 733.8), "R-1 match line bottom of Kendall Rd"),
    ((731.2, 733.8), (801.1, 708.6), "R-1 match line bottom of R02-30"),
    # East R-5 match line (R02-72, R02-5, R02-7)
    ((1136.0, 321.1), (1147.0, 405.3), "R-5 match line east edge of R02-72"),
    ((1147.0, 409.4), (1145.4, 525.1), "R-5 match line east edge of R02-5"),
    ((1145.4, 525.1), (1143.6, 544.2), "R-5 match line stream crossing"),
    ((1143.6, 544.2), (1132.6, 620.2), "R-5 match line east edge of R02-7"),
]

DROP_POINTS: list[tuple[float, float, str]] = [
    (586.7, 90.5, "Cemetery (+) north of Monroe Rd (in R-3)"),
    (93.4, 399.6, "Letter inside MONROE map label"),
    (93.7, 375.0, "Letter inside MONROE map label"),
    (1139.1, 491.1, "Sliver outside R-5 match line east of R02-5"),
    (798.8, 556.4, "Goshen Rd ROW corridor"),
    (729.7, 704.8, "Kendall Rd ROW corridor"),
    (221.6, 291.9, "Monroe Rd ROW corridor"),
    (662.3, 90.5, "Monroe Rd ROW triangle"),
]

MANUAL_LABELS: list[tuple[float, float, str, str, bool, str]] = [
    # West Monroe Rd cluster
    (129.4, 432.2, "110-1", "110.1", False, "OCR misread 110.1 as 7; visually verified"),
    (144.0, 436.0, "108-1", "108.1", False, "Rotated red label missed by OCR; visually verified"),
    (113.9, 290.3, "110", "110", False, "OCR stole 95 via leader; visually verified 110 (23.73 ac)"),
    (255.0, 160.0, "95", "95", True, "Closed along R-3 match line; visually verified 95 (19.56 ac)"),
    (155.0, 215.0, "97", "97", True, "Closed along R-3 match line; visually verified 97 (105.18 ac)"),
    (200.0, 385.0, "108", "108", False, "Split from 120 along dashed boundary; visually verified"),
    (175.0, 525.0, "120", "120", False, "Split from 108 along dashed boundary; visually verified"),
    # North Monroe Rd cluster
    (767.2, 105.2, "77-1", "77.1", False, "OCR misread 77.1 as 77; visually verified"),
    (360.0, 135.0, "92", "92", False, "Closed after dangle clustering; visually verified"),
    (432.3, 142.6, "89-1", "89.1", True, "Land-hooked west part of R02-89-1"),
    # South Goshen Rd cluster
    (670.0, 645.0, "36", "36", False, "OCR missed 36; visually verified"),
    (653.5, 658.2, "37", "37", False, "Visually verified 37 (0.74 ac)"),
    (591.5, 534.1, "52", "52", False, "Visually verified 52 (25.7 ac)"),
    (734.9, 635.6, "26", "26", False, "Visually verified 26 (2.2 ac)"),
    (770.4, 614.0, "14-1", "14.1", False, "Visually verified 14.1 (TG, 13.0 ac)"),
    (850.0, 580.0, "14", "14", False, "Separated from 62 after dangle clustering; visually verified"),
    (815.0, 430.0, "62", "62", False, "Separated from 14 after dangle clustering; visually verified"),
    (806.5, 472.0, "62", "62", True, "West brook-split slice of R02-62"),
    (752.2, 454.4, "58", "58.1", False, "Printed 58.1 (10.0 ac) = second account of R02-58 in 2023 roll"),
    # East Goshen Rd / R-5 cluster
    (1000.3, 257.3, "72", "72", True, "Land-hooked west part (70.74 ac) of R02-72 (total 159.66 ac)"),
    (1038.0, 394.5, "70-1", "70.1", True, "Land-hooked brook sliver of R02-70-1 (3.5+0.4=3.9 ac)"),
    (1044.5, 427.1, "69", "69", True, "Land-hooked brook sliver of R02-69 (4.3+0.7=5.0 ac)"),
    (1065.0, 620.0, "7", "7", True, "Closed along R-1/R-5 match lines; visually verified"),
    (1104.1, 589.1, "6", "6", True, "Land-hooked south part of R02-6 (10.2+9.8=20.0 ac)"),
    (1128.9, 586.4, "5", "5", True, "Land-hooked south part of R02-5 across brook"),
    (805.8, 623.7, "28", "28", True, "Land-hooked brook sliver of lot 28 (not in 2023 roll)"),
    (813.9, 663.2, "30", "30", True, "Land-hooked east sliver of R02-30 across brook"),
    (765.3, 716.9, "30", "30", True, "South match-line sliver of R02-30"),
]

PARTIAL_LOTS: dict[str, str] = {
    "95": "Clipped by top R-3 match line",
    "97": "Clipped by top R-3 match line and left MONROE town line",
    "72": "Clipped by east R-5 match line; split by brook (70.74+88.92=159.66 ac)",
    "5": "Clipped by east R-5 match line",
    "7": "Clipped by bottom R-1 and east R-5 match lines",
}

MISSING_REASONS: dict[str, str] = {
    "107": "Zero-value/null-acreage account ('MONROE') with no parcel drawn on map",
    "95-ON": "Building/mobile home account (taxacres=null) on R02-95",
}


def _cluster_dangles(lines: list[LineString], tol: float = 0.45) -> list[LineString]:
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
                if tot_len >= 4.0 or max_seg >= 2.0:
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        road_lines.append(ls)
                        bdy_lines.append(ls)
                continue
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
    faces = list(polygonize(noded))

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

        n_red = count_red(poly)
        if gray_buf is not None:
            ov = poly.intersection(gray_buf).area / poly.area
            if ov > 0.35 and n_red == 0 and area_ac < 15.0:
                dropped_log.append(("hatched_water", round(area_ac, 2), (round(rp.x, 1), round(rp.y, 1)), round(ov, 2)))
                continue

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

        if area_ac < 0.08 and n_red == 0:
            dropped_log.append(("tiny_sliver", round(area_ac, 3), (round(rp.x, 1), round(rp.y, 1)), ""))
            continue

        kept_polys.append(poly)
        kept_meta.append({"area_ac": area_ac, "rp": rp, "n_red": n_red})

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]
    roll_lut = LS._build_roll_lookup(SHEET)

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
    unlab = [(p["id"], p["calc_acres_raw"], p["rep_pt"]) for p in parcels if not p["lot_canon"]]
    extra = [(p["id"], p["lot_canon"], p["lot_raw"], p["calc_acres_raw"], p["rep_pt"]) for p in parcels if p["lot_canon"] and not p["in_roll_2023"]]
    dups = [k for k, v in Counter(p["lot_canon"] for p in parcels if p["lot_canon"]).items() if v > 1]
    print(f"  unlabeled ({len(unlab)}):", unlab)
    print(f"  extra ({len(extra)}):", extra)
    print(f"  dups ({len(dups)}):", [(d, [(p['id'], p['calc_acres_raw'], p['rep_pt']) for p in parcels if p['lot_canon']==d]) for d in dups])
    print(f"  missing ({len(missing_lots)}):", [(m, exp_lots[m][0]['taxacres'], exp_lots[m][0]['situs_addr']) for m in missing_lots])
    mism = []
    for p in parcels:
        if p["in_roll_2023"]:
            ta = sum((r["taxacres"] or 0) for r in exp_lots[p["lot_canon"]])
            if ta > 0.5 and abs(p["calc_acres_raw"] - ta) / max(ta, 0.1) > 0.55 and abs(p["calc_acres_raw"] - ta) > 1.5:
                mism.append((p["id"], p["lot_canon"], round(p["calc_acres_raw"], 2), round(ta, 2), p["rep_pt"]))
    print(f"  acre_mismatch ({len(mism)}):", mism)


if __name__ == "__main__":
    run()
