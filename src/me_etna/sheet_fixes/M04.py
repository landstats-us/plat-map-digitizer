"""Reproducible verification & extraction script for Etna, ME Tax Map M04
(Map-4-2022.pdf, Perry Land Surveying, June 17, 2022).

Fixes relative to raw extract_sheet.py output:
1. Includes short connecting black w=1.02 line segments (diag < 25 pt) whose
   endpoints meet diag >= 25 pt parcel-line vertices (plus the 12.2 pt & 3.1 pt
   corner segments at lot 33 NW and lot 17 NE). This cleanly closes:
     - lots 8, 8-1, and 7 across Fickett Rd (10.4 & 11.5 pt elbow segments)
     - lot 33 north of Dixmont Rd (12.2 & 3.1 pt NW corner segments)
     - lots 43, 46, and Pine Grove Lane ROW (21.3 & 7.2 pt segments)
     - lot 9-6 / 9 / Page Rd seam (22.5 pt segment)
2. Subtracts the exact vectorized union of adjacent-sheet saturated fill masks
   (olive = M03, green = M02, magenta = M06) from polygonized faces instead of
   centroid/fraction dropping. This recovers huge lot 1 (242.6 ac) clipped
   cleanly along the M03/M04 line while excluding M02/M03/M06 overlap strips
   (including M02's P/O MAP 4 LOT 25 and Map 2 lots 42..48).
3. Dissolves lot 20 across the internal black w=1.02 stream line and follows
   the parcel Z-hook connecting lot 54's two faces.
4. Assigns every face via verified interior anchor points (eliminating OCR
   misreads 31->51, 82->52, 28-2->26-2, 30-1->39-1, 8-7->9-7 and missed labels
   1, 9, 9-6, 14, 21, 22-1, 22-2, 22-3, 23, 33, 34, 39, 46, 49, 50, 53).
5. Explicitly excludes all road ROWs (I-95, West Plymouth Rd, Center Ln,
   Plymouth Rd, Dixmont Rd, Fickett Rd, Page Rd, Pine Grove Ln), Town of Carmel
   margin, M03/M05/M06 corner lot 28, and the 5-pt M03 olive-mask offset sliver.
6. Asserts every non-mask face >= 0.15 ac is accounted for (assigned or in the
   explicitly verified exclusion list), checks calc_acres (via transforms["M04"])
   against 2022 taxacres, writes data/etna/work/M04.verified.json, and renders
   qa/etna/M04_verified.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, union_all
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_ETNA_DIR = os.path.dirname(SCRIPT_DIR)
if ME_ETNA_DIR not in sys.path:
    sys.path.insert(0, ME_ETNA_DIR)

import config as C
import geo_utils as G

SHEET = "M04"
MAP_NUM = "4"
MAP_CODE = "04"

# Verified interior anchor points in upright PDF pt (2592 x 1728 frame).
# Format: (lot_canon, lot_raw, x_pt, y_pt, note)
PARCEL_ANCHORS: list[tuple[str, str, float, float, str]] = [
    ("1", "1", 385.0, 1050.0, "Huge western lot labeled 1 on M04; absent from 2022/2026 roll (003-001 HARTT is 314 ac on Fickett Rd)"),
    ("3", "3", 520.8, 776.0, "Z-hooked across Fickett Rd to lot 5; 3+5=135.9 ac vs 004-003 129.0 ac"),
    ("4", "4", 492.0, 487.1, "Carves out 4-1 (5.0 ac) & driveway to Page Rd; 4B is leased cell tower improvement on 4/4-1"),
    ("4-1", "4-1", 373.1, 430.0, "US Cellular 5.0 ac parcel inside lot 4"),
    ("5", "5", 740.5, 959.2, "Z-hooked across Fickett Rd to lot 3; no 004-005 in 2022/2026 roll (likely taxed under 004-003 129.0 ac)"),
    ("6", "6", 778.4, 1453.5, ""),
    ("7", "7", 1003.8, 808.8, "Z-hooked across Fickett Rd to 8-1; 2022 roll acct 368 combines 004-007 & 008-1 (94.0 ac); split in 2026 to 4-7 (73.8 ac) & 4-8-1 (20.2 ac)"),
    ("8", "8", 950.8, 419.0, "Closed across Fickett Rd elbow by short w=1.02 segments"),
    ("8-1", "8-1", 1069.7, 353.6, "Z-hooked across Fickett Rd to 7; 2022 roll acct 368 combines 004-007 & 008-1 (94.0 ac); 2026 roll 4-8-1 (20.2 ac)"),
    ("9", "9", 420.4, 128.8, "OCR missed label 9 in raw extract"),
    ("9-1", "9-1", 467.5, 210.9, ""),
    ("9-2", "9-2", 569.8, 168.3, ""),
    ("9-3", "9-3", 441.3, 94.3, ""),
    ("9-4", "9-4", 406.7, 221.1, ""),
    ("9-5", "9-5", 397.3, 83.8, ""),
    ("9-6", "9-6", 477.9, 117.1, "OCR missed vertical label 9-6; drafted 100x350 ft = 0.80 ac vs roll 1.6 ac"),
    ("9-7", "9-7", 660.6, 158.6, "OCR misread 8-7 in raw extract"),
    ("10", "10", 604.5, 135.4, ""),
    ("11", "11", 450.3, 55.2, ""),
    ("12", "12", 774.1, 466.0, "12A (2.7 ac, same owner/addr) is not drawn separately on Map 4"),
    ("12-1", "12-1", 849.6, 220.8, ""),
    ("13-1", "13-1", 707.8, 105.8, ""),
    ("13-2", "13-2", 597.0, 85.0, ""),
    ("14", "14", 1471.1, 280.4, "OCR missed label 14 in raw extract"),
    ("15", "15", 1560.0, 279.2, "15-1 (4.28 ac 2022 / 3.66 ac 2026) not drawn separately on Map 4; 2026 roll 4-15 is 1.88 ac"),
    ("16", "16", 1379.4, 405.9, ""),
    ("17", "17", 1356.9, 679.5, ""),
    ("18", "18", 1754.1, 358.2, "Z-hook spans internal wetland/stream; full polygon intact"),
    ("20", "20", 1860.5, 274.8, "North portion of 200x280 ft lot cut by stream line; dissolved with south sliver"),
    ("20", "20", 1848.4, 299.3, "South portion of 200x280 ft lot cut by stream line; dissolved with north portion"),
    ("21", "21", 1978.3, 322.5, "OCR missed label 21 in raw extract"),
    ("22", "22", 2178.5, 360.3, ""),
    ("22-1", "22-1", 2220.5, 357.7, "OCR missed vertical label 22-1 in raw extract"),
    ("22-2", "22-2", 2100.8, 300.0, "OCR missed vertical label 22-2 in raw extract"),
    ("22-3", "22-3", 2118.7, 399.1, "OCR missed label 22-3 in raw extract"),
    ("23", "23", 2063.3, 364.6, "OCR missed label 23 in raw extract"),
    ("24", "24", 2187.2, 577.5, ""),
    ("25", "25", 2126.5, 1162.8, "P/O MAP 4 LOT 25 south of M04/M02 line is inside green M02 mask and excluded here (owned by M02)"),
    ("26", "26", 2028.0, 323.1, ""),
    ("26-1", "26-1", 1905.5, 279.6, ""),
    ("26-2", "26-2", 1942.4, 421.1, "OCR misread 28-2 in raw extract"),
    ("27", "27", 1941.9, 865.9, ""),
    ("28", "28", 1937.3, 1157.5, ""),
    ("33", "33", 1727.5, 682.5, "Closed at NW corner by 12.2 pt & 3.1 pt w=1.02 segments"),
    ("34", "34", 1507.8, 799.1, "OCR missed label 34 in raw extract"),
    ("35", "35", 1806.4, 1128.1, ""),
    ("35-1", "35-1", 1668.7, 1192.8, ""),
    ("36", "36", 1526.8, 1405.3, ""),
    ("36-1", "36-1", 1361.5, 1024.0, ""),
    ("37", "37", 1573.2, 1447.3, ""),
    ("38", "38", 1567.8, 1473.4, ""),
    ("39", "39", 1622.8, 1462.0, "OCR missed label 39 in raw extract"),
    ("39-1", "39-1", 1630.6, 1412.0, "OCR misread 30-1 in raw extract"),
    ("41", "41", 1372.1, 1335.3, "Pine Grove Ln subdivision lot (1)"),
    ("42", "42", 1440.4, 1379.5, "Pine Grove Ln subdivision lot (2)"),
    ("43", "43", 1334.4, 1335.3, "Pine Grove Ln subdivision lot (3); closed by 21.3 pt w=1.02 segment"),
    ("44", "44", 1412.4, 1444.3, "Pine Grove Ln subdivision lot (4)"),
    ("45", "45", 1279.4, 1333.8, "Pine Grove Ln subdivision merged lots (5)+(7)"),
    ("46", "46", 1355.1, 1436.2, "Pine Grove Ln subdivision lot (6); closed by 7.2 pt w=1.02 segment"),
    ("48", "48", 1269.3, 1429.0, "Pine Grove Ln subdivision lot (8); drafted 596.12x473.16 ft = 6.47 ac (roll 4.79 ac, ~half wetland)"),
    ("49", "49", 1225.4, 1330.8, "Pine Grove Ln subdivision lot (9); OCR missed label 49"),
    ("50", "50", 1195.5, 1424.9, "Pine Grove Ln subdivision lot (10); OCR missed label 50"),
    ("51", "51", 1189.5, 1328.8, "Pine Grove Ln subdivision lot (11); OCR misread 31"),
    ("52", "52", 1141.5, 1440.7, "Pine Grove Ln subdivision lot (12); OCR misread 82"),
    ("53", "53", 1153.5, 1327.8, "Pine Grove Ln subdivision lot (13); OCR missed label 53"),
    ("54", "54", 1035.6, 1440.7, "Z-hooked north to unlabeled 44.0 ac lobe; dissolved into single polygon"),
    ("54", "54", 1003.8, 1180.5, "Unlabeled north lobe Z-hooked to lot 54; dissolved into single polygon"),
]

# Explicitly verified non-parcel faces >= 0.15 ac to exclude (anchor pt + reason)
EXCLUDED_ANCHORS: list[tuple[float, float, str]] = [
    (2287.1, 786.9, "Road ROWs (I-95 incl. unenclosed label '30', Dixmont Rd, Plymouth Rd, Center Ln, Page Rd) + Town of Carmel margin"),
    (163.2, 82.2, "Adjacent-sheet lot 28 (NW corner, west of M03/M04 line & north of olive M03 mask; M05/M06)"),
    (1381.9, 1351.0, "Pine Grove Lane ROW"),
    (705.4, 779.3, "Fickett Road ROW (NE of Z-hook)"),
    (614.7, 844.0, "Fickett Road ROW (SW of Z-hook)"),
    (500.5, 83.9, "West Plymouth Road ROW (west)"),
    (1049.8, 131.7, "West Plymouth Road ROW (east)"),
    (950.2, 604.1, "Fickett Road ROW (between lots 8/8-1 and 7)"),
    (1125.8, 359.2, "Fickett Road / I-95 ROW sliver east of 8-1"),
    (1127.9, 254.2, "I-95 ROW sliver north of Fickett Road"),
    (179.7, 1400.8, "5-pt M03 olive-mask alignment sliver west of M03/M04 dashed boundary"),
    (449.6, 238.7, "Page Road ROW (West Plymouth Rd to lot 4-1 driveway)"),
]

# Known 2022 roll accounts on Map 4 with no drawn parcel polygon on Map-4-2022.pdf
UNMAPPED_ROLL_NOTES = {
    "4B": "acct 1011 (SBA 2012 TC ASSETS, LLC): leased cell tower improvement-only sub-account (lv=0, bv=221360, taxacres=None) on lot 4/4-1",
    "12A": "acct 981 (HODGE, JEFFREY & KIM, 2.7 ac): same owner/address (464 W Plymouth Rd) as lot 12; not drafted separately on Map 4",
    "15-1": "acct 412 (WINCHESTER, JANET C & CARTER, 4.28 ac 2022 / 3.66 ac 2026, Dixmont Rd): not drafted separately on Map 4",
    "30": "acct 811 (MAINE, STATE OF, 10.0 ac, Dixmont Rd): label '30' sits inside unenclosed I-95 highway ROW east of Dixmont Rd with no parcel boundary drawn",
}


def _round_col(c):
    if not c or len(c) < 3:
        return None
    return tuple(round(float(x), 2) for x in c[:3])


def _extract_segs_rot(items, rm: pymupdf.Matrix):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1] * rm, it[2] * rm
            if math.hypot(b.x - a.x, b.y - a.y) > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1] * rm, it[2] * rm, it[3] * rm, it[4] * rm]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif k == "re":
            r = it[1] * rm
            cs = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            cs = [(p.x, p.y) for p in (q.ul * rm, q.ur * rm, q.lr * rm, q.ll * rm)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
    return out


def _snap_dangles(ls_list: list[LineString], max_gap: float = 2.0) -> list[LineString]:
    deg = Counter()
    for ls in ls_list:
        cs = list(ls.coords)
        deg[(round(cs[0][0], 1), round(cs[0][1], 1))] += 1
        deg[(round(cs[-1][0], 1), round(cs[-1][1], 1))] += 1
    tree = STRtree(ls_list)
    bridges = []
    for i, ls in enumerate(ls_list):
        cs = list(ls.coords)
        for pt_xy in (cs[0], cs[-1]):
            if deg[(round(pt_xy[0], 1), round(pt_xy[1], 1))] != 1:
                continue
            p = Point(pt_xy)
            best_d, best_q = max_gap + 1.0, None
            for j in tree.query(p.buffer(max_gap)):
                j = int(j)
                if j == i:
                    continue
                d = ls_list[j].distance(p)
                if 0.001 < d < best_d:
                    best_d = d
                    best_q = nearest_points(p, ls_list[j])[1]
            if best_q is not None:
                bridges.append(LineString([p, best_q]))
    return ls_list + bridges


def _round_ring(coords) -> list[list[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in coords]


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    return [_round_ring(poly.exterior.coords)] + [_round_ring(h.coords) for h in poly.interiors]


def _calc_acres_utm(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    g = G.clean_polygonal(Polygon(ext, holes))
    return (g.area / 4046.8564224) if g is not None else 0.0


def build_m04():
    C.ensure_dirs()
    pdf_p = C.pdf_path(SHEET)
    doc = pymupdf.open(pdf_p)
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = C.FRAME_RECT_PT
    frame_poly = box(fx0, fy0, fx1, fy1)
    ac_per_pt2 = (C.M_PER_PT ** 2) / 4046.8564224

    mask_polys = []
    long_paths = []
    short_paths = []
    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
            continue
        col = _round_col(d.get("color"))
        fill = _round_col(d.get("fill"))
        w = round(d.get("width") or 0, 2)
        segs = _extract_segs_rot(d.get("items") or [], rm)
        if not segs:
            continue

        if fill is not None and (max(fill) - min(fill)) >= 0.25:
            pts = [segs[0][0]] + [s[1] for s in segs]
            if len(pts) >= 3:
                mp = Polygon(pts)
                if not mp.is_valid:
                    mp = mp.buffer(0)
                if not mp.is_empty:
                    mask_polys.append(mp)
            continue
        if fill is not None:
            continue

        if col == (0.0, 0.0, 0.0) and w == 1.02:
            diag = math.hypot(r.width, r.height)
            if diag >= 25.0:
                long_paths.append((diag, r, segs))
            else:
                short_paths.append((diag, r, segs))

    mask_union = unary_union(mask_polys).buffer(0)

    # Index vertices of diag >= 25 pt parcel paths to detect short connecting segments
    long_pts = [p for _, _, segs in long_paths for s in segs for p in s]
    pt_geoms = [Point(p) for p in long_pts]
    pt_tree = STRtree(pt_geoms)

    parcel_lines = [LineString([a, b]) for _, _, segs in long_paths for a, b in segs]
    added_short = 0
    for diag, r, segs in short_paths:
        if diag < 0.5 or len(segs) > 2:
            continue
        p0, p1 = Point(segs[0][0]), Point(segs[-1][1])
        d0 = min((p0.distance(pt_geoms[int(i)]) for i in pt_tree.query(p0.buffer(0.5))), default=99.0)
        d1 = min((p1.distance(pt_geoms[int(i)]) for i in pt_tree.query(p1.buffer(0.5))), default=99.0)
        if (
            (d0 < 0.5 and d1 < 0.5)
            or (len(segs) == 1 and diag >= 10.0 and (d0 < 0.5 or d1 < 0.5))
            or (len(segs) == 1 and 2.5 <= diag < 5.0 and (d0 < 0.5 or d1 < 0.5))
        ):
            added_short += 1
            for a, b in segs:
                parcel_lines.append(LineString([a, b]))

    clipped = []
    for ls in parcel_lines:
        inter = ls.intersection(frame_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame_poly.exterior)
    noded = union_all(_snap_dangles(clipped, max_gap=2.0), grid_size=0.05)
    faces = list(polygonize(noded))

    # Subtract exact adjacent-sheet colored masks (olive=M03, green=M02, magenta=M06)
    non_mask: list[Polygon] = []
    for f in faces:
        if f.area * ac_per_pt2 < 0.05:
            continue
        diff = f.difference(mask_union).buffer(0)
        if diff.is_empty:
            continue
        for g in (diff.geoms if hasattr(diff, "geoms") else [diff]):
            if isinstance(g, Polygon) and g.area * ac_per_pt2 >= 0.05:
                non_mask.append(g)

    tree = STRtree(non_mask)

    # Match verified parcel anchors
    used_face_idx: dict[int, str] = {}
    parts_by_lot: dict[str, dict] = {}
    for lot_canon, lot_raw, ax, ay, note in PARCEL_ANCHORS:
        pt = Point(ax, ay)
        hits = [int(i) for i in tree.query(pt) if non_mask[int(i)].contains(pt)]
        if not hits:
            raise RuntimeError(f"Anchor for lot {lot_canon} at ({ax}, {ay}) hit NO face!")
        idx = min(hits, key=lambda i: non_mask[i].area)
        if idx in used_face_idx:
            raise RuntimeError(f"Face {idx} double-assigned to {used_face_idx[idx]} and {lot_canon}!")
        used_face_idx[idx] = lot_canon
        entry = parts_by_lot.setdefault(lot_canon, {"lot_raw": lot_raw, "polys": [], "notes": []})
        entry["polys"].append(non_mask[idx])
        if note and note not in entry["notes"]:
            entry["notes"].append(note)

    # Verify explicitly excluded faces
    excluded_idx: dict[int, str] = {}
    for ex, ey, reason in EXCLUDED_ANCHORS:
        pt = Point(ex, ey)
        hits = [int(i) for i in tree.query(pt) if non_mask[int(i)].contains(pt)]
        if not hits:
            raise RuntimeError(f"Excluded anchor ({ex}, {ey}) [{reason}] hit NO face!")
        idx = min(hits, key=lambda i: non_mask[i].area)
        if idx in used_face_idx:
            raise RuntimeError(f"Excluded anchor ({ex}, {ey}) conflicts with parcel {used_face_idx[idx]}!")
        excluded_idx[idx] = reason

    # Ensure zero unexplained faces >= 0.15 ac remain
    unexplained = []
    for i, g in enumerate(non_mask):
        if i in used_face_idx or i in excluded_idx:
            continue
        ac = g.area * ac_per_pt2
        if ac >= 0.15:
            rp = g.representative_point()
            unexplained.append((i, ac, round(rp.x, 1), round(rp.y, 1)))
    if unexplained:
        raise RuntimeError(f"Unexplained non-mask faces >= 0.15 ac: {unexplained}")

    # Build final parcels (dissolving multi-part lots like 20 and 54)
    def _sort_key(lot: str):
        out = []
        for p in lot.split("-"):
            digits = "".join(c for c in p if c.isdigit())
            suf = "".join(c for c in p if not c.isdigit())
            out.append((int(digits) if digits else 0, suf))
        return out

    parcels = []
    parcel_geoms: list[tuple[str, Polygon]] = []
    for lot_canon in sorted(parts_by_lot.keys(), key=_sort_key):
        entry = parts_by_lot[lot_canon]
        merged = unary_union(entry["polys"]).buffer(0)
        note = "; ".join(entry["notes"])
        if isinstance(merged, Polygon):
            polys = [merged]
            is_partial = False
        elif isinstance(merged, MultiPolygon):
            polys = sorted(merged.geoms, key=lambda g: -g.area)
            is_partial = len(polys) > 1
        else:
            raise RuntimeError(f"Unexpected merged geometry for lot {lot_canon}: {type(merged)}")
        for poly in polys:
            parcels.append({
                "lot_canon": lot_canon,
                "lot_raw": entry["lot_raw"],
                "map_acres": None,
                "is_partial": is_partial,
                "note": note,
                "rings": _poly_to_rings(poly),
            })
            parcel_geoms.append((lot_canon, poly))

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    # Compare against 2022 expected roll & transforms["M04"]
    transforms = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))
    tf = transforms[SHEET]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]

    calc_by_lot: dict[str, float] = {}
    for lc, poly in parcel_geoms:
        calc_by_lot[lc] = calc_by_lot.get(lc, 0.0) + _calc_acres_utm(poly, tf)

    matched = sorted(set(calc_by_lot) & set(exp_lots), key=_sort_key)
    missing_roll = sorted(set(exp_lots) - set(calc_by_lot), key=_sort_key)
    extra_lots = sorted(set(calc_by_lot) - set(exp_lots), key=_sort_key)

    ratios = []
    outliers = []
    for lc in matched:
        recs = exp_lots[lc]
        tac = recs[0].get("taxacres")
        cac = calc_by_lot[lc]
        if tac and tac > 0:
            r = cac / tac
            ratios.append(r)
            if r < 0.75 or r > 1.25:
                outliers.append((lc, cac, tac, r))

    # Render qa/etna/M04_verified.png
    qsc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    # Shade excluded non-mask faces (roads/margin/offset) lightly in gray
    for idx in excluded_idx:
        g = non_mask[idx]
        if g.area * ac_per_pt2 > 200:
            continue
        pts = np.array([[x * qsc, y * qsc] for x, y in g.exterior.coords], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (180, 180, 180))

    for lc, poly in parcel_geoms:
        pts = np.array([[x * qsc, y * qsc] for x, y in poly.exterior.coords], dtype=np.int32)
        if lc in exp_lots:
            tac = exp_lots[lc][0].get("taxacres")
            cac = calc_by_lot[lc]
            if tac and tac > 0 and (cac / tac < 0.75 or cac / tac > 1.25):
                col = (90, 210, 255)  # yellow = area ratio outside +/-25%
            else:
                col = (100, 210, 100)  # green = roll match within +/-25%
        else:
            col = (255, 190, 100)  # blue-ish = mapped label not standalone 2022 roll acct (1, 5, 8-1)
        cv2.fillPoly(overlay, [pts], col)
        for h in poly.interiors:
            hpts = np.array([[x * qsc, y * qsc] for x, y in h.coords], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 50, 0), 1)

    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)
    for lc, poly in parcel_geoms:
        rp = poly.representative_point()
        cx, cy = int(rp.x * qsc), int(rp.y * qsc)
        cac = calc_by_lot[lc]
        lbl = f"{lc} ({cac:.1f})" if cac >= 10 else lc
        fs = 0.38 if cac < 2 else 0.46
        cv2.putText(blended, lbl, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 150), 1, cv2.LINE_AA)

    # Mark the 4 major Z-hook locations from PDF (excluding M06/border)
    for hx, hy, hlbl in [
        (637.5, 828.0, "H:3-5"),
        (1068.3, 493.6, "H:7-8-1"),
        (1728.6, 291.7, "H:18"),
        (1026.5, 1285.1, "H:54"),
    ]:
        cv2.circle(blended, (int(hx * qsc), int(hy * qsc)), 7, (255, 0, 255), 2)
        cv2.putText(blended, hlbl, (int(hx * qsc) + 8, int(hy * qsc) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 0, 180), 1, cv2.LINE_AA)

    summary = f"M04 Verified: {len(parcels)} parcels | roll22={len(matched)}/{len(exp_lots)} | extra={extra_lots} | missing={missing_roll}"
    cv2.rectangle(blended, (8, 8), (880, 34), (255, 255, 255), -1)
    cv2.putText(blended, summary, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)

    # Print detailed QA summary
    r_arr = np.asarray(ratios, dtype=np.float64)
    within25 = int(np.sum((r_arr >= 0.75) & (r_arr <= 1.25)))
    print(f"Wrote {out_json} and {out_png}")
    print(f"Added short connecting w=1.02 paths: {added_short}")
    print(f"Final parcels: {len(parcels)} (unique lots: {len(calc_by_lot)}, labeled: {sum(1 for p in parcels if p['lot_canon'])})")
    print(f"Total mapped area (UTM 19N): {sum(calc_by_lot.values()):.2f} ac")
    print(f"Roll 2022 matched: {len(matched)}/{len(exp_lots)}")
    print(f"Missing 2022 roll ({len(missing_roll)}):")
    for m in missing_roll:
        print(f"  - {m}: {UNMAPPED_ROLL_NOTES.get(m, 'unmapped')}")
    print(f"Extra mapped (not standalone 2022 roll) ({len(extra_lots)}):")
    for e in extra_lots:
        print(f"  - {e}: {calc_by_lot[e]:.3f} ac | {parts_by_lot[e]['notes'][0] if parts_by_lot[e]['notes'] else ''}")
    print(
        f"Area ratio (n={len(r_arr)}): med={np.median(r_arr):.4f} "
        f"p10={np.percentile(r_arr,10):.4f} p90={np.percentile(r_arr,90):.4f} "
        f"within +/-25%: {within25}/{len(r_arr)} ({100*within25/len(r_arr):.1f}%)"
    )
    print(f"Area ratio outliers (<0.75 or >1.25) ({len(outliers)}):")
    for lc, cac, tac, r in outliers:
        print(f"  - {lc:6s}: calc={cac:7.3f} ac  tax={tac:7.3f} ac  ratio={r:.3f}")
    print("\nCombined multi-lot checks:")
    print(f"  3 + 5  = {calc_by_lot['3']:.3f} + {calc_by_lot['5']:.3f} = {calc_by_lot['3']+calc_by_lot['5']:.3f} ac vs 004-003 tax=129.0 ac (ratio={(calc_by_lot['3']+calc_by_lot['5'])/129.0:.3f})")
    print(f"  7 + 8-1= {calc_by_lot['7']:.3f} + {calc_by_lot['8-1']:.3f} = {calc_by_lot['7']+calc_by_lot['8-1']:.3f} ac vs 004-007&008-1 tax=94.0 ac (ratio={(calc_by_lot['7']+calc_by_lot['8-1'])/94.0:.3f})")
    print("\nAll lot areas vs 2022 taxacres:")
    for lc in sorted(calc_by_lot, key=_sort_key):
        tac = exp_lots[lc][0].get("taxacres") if lc in exp_lots else None
        r = f"{calc_by_lot[lc]/tac:.3f}" if (tac and tac > 0) else "  -  "
        t_s = f"{tac:7.2f}" if tac is not None else "   None"
        print(f"  {lc:6s}: calc={calc_by_lot[lc]:7.3f}  tax={t_s}  ratio={r}")


if __name__ == "__main__":
    build_m04()
