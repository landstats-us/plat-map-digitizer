"""Reproducible extraction, repair, labeling, and verification for Montville, ME map sheet 26.

Fixes applied over raw vectorize.py output:
  1. Keeps all MultiPolygon parts produced by shapely buffer(0) instead of silently
     dropping geom_type != "Polygon" (recovers 26-3-1).
  2. Adds exact pixel-verified MANUAL_POLYS for tiny lots bisected by printed label arrows
     or thick closing kernels: 26-9-2 (40'x40' lot), 26-91, 32-44, 32-45, 32-46, 32-84,
     and 32-85 — subtracting any overlapping raw contours cleanly for zero internal overlap.
  3. Drops 'TOWN OF MONTVILLE' top header banner, Ledge Pond water & narrow shoreline
     sliver, South Mountain Valley Hwy, Hidden Valley Rd, Martin Rd, Blessing Dr ribbons,
     and tiny text/border artifacts.
  4. Maps all Ledge Pond cottage lots (26-47..55, 26-86..100 — confirmed owner_sheet='26'
     via map 32 matchline labels '26-47' and '26-86') and cross-sheet matchline partials
     (20-6-1, 20-6-2, 20-13-1, 25-5, 27-10, 27-11, 32-44..46, 32-84..85, 32-88-2,
     32-91-2, 32-92).
"""
from __future__ import annotations
import json
import os
import sys
from collections import Counter
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "26"
INK_THRESH = 222
CLOSE_ITER = 2
MIN_FACE_PX = 250
MIN_PART_PX = 200
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# Exact pixel-verified polygons where printed label arrows bisect tiny lots
# (owner_sheet, lot_canon, lot_raw, is_partial, note, coords)
MANUAL_POLYS = [
    ("26", "9-2", "9.2", False, "40'x40' lot bisected by printed arrow; digitized from scan corners",
     [(1126, 483), (1145, 498), (1132, 516), (1112, 501), (1126, 483)]),
    ("26", "18", "18", True, "Tiny corner lot inside 26-6 with arrow labeled '18'; digitized from scan corners",
     [(445, 1022), (469, 1007), (484, 1027), (463, 1042), (445, 1022)]),
    ("26", "91", "91", False, "Digits '91' bridged across tiny wedge; combined with 92 & 93 on roll (0.6 ac, Blessing RE Trust)",
     [(964, 2295), (982, 2277), (1054, 2341), (1050, 2345), (964, 2295)]),
    ("32", "44", "32-44", True, "Cross-sheet tiny corner from map 32 bisected by printed arrow",
     [(1012, 2390), (1026, 2376), (1034, 2390), (1012, 2390)]),
    ("32", "45-46", "32-45", True, "Cross-sheet tiny lot from map 32; dissolves into Z-hooked 32-45-46 (roll acct 129, 0.75 ac, Blessing RE Trust)",
     [(1026, 2376), (1056, 2358), (1067, 2390), (1034, 2390), (1026, 2376)]),
    ("32", "45-46", "32-46", True, "Cross-sheet tiny lot from map 32; dissolves into Z-hooked 32-45-46 (roll acct 129, 0.75 ac, Blessing RE Trust)",
     [(1056, 2358), (1103, 2343), (1130, 2390), (1067, 2390), (1056, 2358)]),
    ("32", "84", "32-84", True, "Cross-sheet tiny corner from map 32 bisected by printed arrow",
     [(799, 2390), (806, 2383), (812, 2390), (799, 2390)]),
    ("32", "85", "32-85", True, "Cross-sheet tiny lot from map 32 bisected by printed arrow",
     [(800, 2390), (822, 2362), (848, 2390), (800, 2390)]),
]

DROP_POINTS = [
    (1800, 25, "Top 'TOWN OF MONTVILLE' header banner above north neatline"),
    (1350, 2305, "Ledge Pond water"),
    (1295, 2332, "Ledge Pond narrow shoreline sliver east of lots 49-55"),
    (964, 657, "South Mountain Valley Highway & Martin Road ribbon"),
    (2926, 1259, "Hidden Valley Road ribbon"),
    (1082, 2342, "Blessing Drive road ribbon (SW)"),
    (1174, 2232, "Blessing Drive road ribbon (NE)"),
    (810, 2366, "Ledge Pond Road stub"),
]

# Also drop any raw fragment wholly inside/overlapping manual polygons' bounding areas (handled cleanly below)

LABELS = [
    # Sheet 26 main lots
    (3069, 304, "26", "1", "1", True, "Continues onto map 21"),
    (2526, 105, "26", "2-1", "26-2.1", True, "Continues onto map 21"),
    (2638, 106, "26", "2-2", "26-2.2", True, "Continues onto map 21"),
    (2724, 142, "26", "2-3", "26-2.3", True, "Continues onto map 21"),
    (2638, 542, "26", "2-4", "26-2.4", True, "Continues onto map 21"),
    (2150, 400, "26", "3-1", "3.1", True, "Recovered MultiPolygon dropped by vectorize.py; continues onto map 21"),
    (1892, 70, "26", "3-1", "3.1", True, "Tiny corner of 26-3-1 sliced off by '20' label underline"),
    (1917, 74, "26", "3-1", "3.1", True, "Tiny corner of 26-3-1 sliced off by '20' label underline"),
    (1749, 464, "26", "3-2-1", "3.2.1", False, ""),
    (1976, 278, "26", "3-2-2", "3.2.2", False, ""),
    (1361, 392, "26", "4", "4", False, ""),
    (691, 574, "26", "5", "5", True, "Continues onto map 27 as '26-5'"),
    (423, 965, "26", "6", "6", False, ""),
    (629, 876, "26", "7", "7", False, ""),
    (770, 820, "26", "8", "8", False, ""),
    (562, 1424, "26", "9-1-1", "9.1.1", False, "Roll also has building sub-acct 26-9-1-1-ON"),
    (186, 1274, "26", "9-1-2", "9.1.2", False, "SW lot south of South Mountain Valley Hwy (2.8 ac vs roll 26-9-1-2 2.2 ac)"),
    (943, 940, "26", "9-3", "9.3", False, ""),
    (2784, 1192, "26", "10-1", "10.1", False, ""),
    (2362, 1202, "26", "10-2", "10.2", False, ""),
    (2929, 988, "26", "11", "11", False, ""),
    (3248, 1524, "26", "12-1", "12.1", True, "Continues onto map 25 as '26-12'"),
    (3257, 882, "26", "12-2", "12.2", False, ""),
    (1822, 1457, "26", "13", "13", False, ""),
    (1921, 1678, "26", "14", "14", False, ""),
    (2328, 1914, "26", "15", "15", True, "Continues onto map 32 as '26-15'"),
    (3016, 2104, "26", "16", "16", True, "Continues onto map 32 as '26-16'"),
    (1452, 2001, "26", "17", "17", False, ""),
    (430, 874, "26", "18", "18", True, "Main lot 26-18 (0.60 ac vs roll 0.33 ac); tiny corner inside lot 6 also labeled 18"),
    (517, 937, "26", "19", "19", False, ""),
    # Ledge Pond cottage lots (owner_sheet='26' verified via map 32 matchline labels '26-47' and '26-86')
    # West triangle (south -> north; digit strokes split 86/87/88 into NW + SE halves)
    (842, 2359, "26", "86", "86", True, "Ledge Pond lot 86 (NW half); continues onto map 32 as '26-86'"),
    (868, 2380, "26", "86", "86", True, "Ledge Pond lot 86 (SE half); continues onto map 32 as '26-86'"),
    (861, 2348, "26", "87", "87", True, "Ledge Pond lot 87 (NW half)"),
    (893, 2376, "26", "87", "87", True, "Ledge Pond lot 87 (SE half)"),
    (882, 2328, "26", "88", "88", True, "Ledge Pond lot 88 (NW half)"),
    (919, 2370, "26", "88", "88", True, "Ledge Pond lot 88 (SE half)"),
    (918, 2321, "26", "89", "89", False, "Ledge Pond lot 89"),
    # Center island
    (983, 2346, "26", "90", "90", False, "Ledge Pond lot 90; roll 26-90 (0.28 ac, Blessing)"),
    # NW side of Blessing Dr (SW -> NE; 91 is manual; 92..100 split by digit strokes)
    (1013, 2286, "26", "92", "92", True, "Ledge Pond lot 92 (NW half); combined with 91 & 93 on roll (0.6 ac, Blessing RE Trust)"),
    (1051, 2322, "26", "92", "92", True, "Ledge Pond lot 92 (SE half); combined with 91 & 93 on roll"),
    (1033, 2268, "26", "93", "93", True, "Ledge Pond lot 93 (NW half); combined with 91 & 92 on roll"),
    (1070, 2302, "26", "93", "93", True, "Ledge Pond lot 93 (SE half); combined with 91 & 92 on roll"),
    (1050, 2250, "26", "94", "94", True, "Ledge Pond lot 94 (NW half)"),
    (1092, 2288, "26", "94", "94", True, "Ledge Pond lot 94 (SE half)"),
    (1067, 2230, "26", "95", "95", True, "Ledge Pond lot 95 (NW half)"),
    (1105, 2265, "26", "95", "95", True, "Ledge Pond lot 95 (SE half)"),
    (1080, 2208, "26", "96", "96", True, "Ledge Pond lot 96 (NW half)"),
    (1119, 2244, "26", "96", "96", True, "Ledge Pond lot 96 (SE half)"),
    (1100, 2192, "26", "97", "97", True, "Ledge Pond lot 97 (NW half)"),
    (1136, 2224, "26", "97", "97", True, "Ledge Pond lot 97 (SE half)"),
    (1122, 2174, "26", "98", "98", True, "Ledge Pond lot 98 (NW half)"),
    (1154, 2204, "26", "98", "98", True, "Ledge Pond lot 98 (SE half)"),
    (1143, 2158, "26", "99", "99", True, "Ledge Pond lot 99 (NW half)"),
    (1173, 2186, "26", "99", "99", True, "Ledge Pond lot 99 (SE half)"),
    (1157, 2128, "26", "100", "100", True, "Ledge Pond lot 100 (NW half)"),
    (1188, 2164, "26", "100", "100", True, "Ledge Pond lot 100 (SE half)"),
    # SE side of Blessing Dr (SW -> NE; 47..55 split by digit strokes)
    (1124, 2348, "26", "47", "47", True, "Ledge Pond lot 47 (NW half); combined with 48 on roll '032-047 & 048'; continues onto map 32 as '26-47'"),
    (1138, 2376, "26", "47", "47", True, "Ledge Pond lot 47 (SE half); continues onto map 32 as '26-47'"),
    (1147, 2315, "26", "48", "48", True, "Ledge Pond lot 48 (NW half); combined with 47 on roll '032-047 & 048'"),
    (1167, 2374, "26", "48", "48", True, "Ledge Pond lot 48 (SE half); combined with 47 on roll '032-047 & 048'"),
    (1165, 2304, "26", "49", "49", True, "Ledge Pond lot 49 (NW half)"),
    (1186, 2355, "26", "49", "49", True, "Ledge Pond lot 49 (SE half)"),
    (1179, 2276, "26", "50", "50", True, "Ledge Pond lot 50 (NW half)"),
    (1212, 2353, "26", "50", "50", True, "Ledge Pond lot 50 (SE half)"),
    (1197, 2258, "26", "51", "51", True, "Ledge Pond lot 51 (NW half)"),
    (1220, 2308, "26", "51", "51", True, "Ledge Pond lot 51 (SE half)"),
    (1210, 2226, "26", "52", "52", True, "Ledge Pond lot 52 (NW half)"),
    (1245, 2302, "26", "52", "52", True, "Ledge Pond lot 52 (SE half)"),
    (1231, 2208, "26", "53", "53", True, "Ledge Pond lot 53 (NW half)"),
    (1264, 2286, "26", "53", "53", True, "Ledge Pond lot 53 (SE half)"),
    (1247, 2186, "26", "54", "54", True, "Ledge Pond lot 54 (NW half)"),
    (1278, 2259, "26", "54", "54", True, "Ledge Pond lot 54 (SE half)"),
    (1268, 2176, "26", "55", "55", True, "Ledge Pond lot 55 (NW half); roll lists '032-055' (1.4 ac, Fuller)"),
    (1297, 2252, "26", "55", "55", True, "Ledge Pond lot 55 (SE half); roll lists '032-055' (1.4 ac, Fuller)"),
    # Cross-sheet matchline partials (outside Ledge Pond)
    (973, 232, "20", "6-1", "20-6.1", True, "Cross-sheet matchline parcel from map 20"),
    (1157, 328, "20", "6-2", "20-6.2", True, "Cross-sheet matchline parcel from map 20"),
    (1744, 77, "20", "13-1", "20-13", True, "Printed '20-13' on map 26; matches '13.1' (roll 20-13-1) on map 20"),
    (3415, 512, "25", "5", "25-5", True, "Cross-sheet matchline parcel from map 25"),
    (136, 1006, "27", "10", "27-10", True, "Cross-sheet matchline parcel from map 27"),
    (184, 1884, "27", "11-1", "27-11", True, "Printed '27-11' on map 26; matches roll 27-11-1"),
    (3446, 2096, "32", "88-2", "32-88.2", True, "Cross-sheet matchline parcel from map 32"),
    (1696, 2214, "32", "91-2", "32-91.2", True, "Cross-sheet matchline parcel from map 32"),
    (502, 2242, "32", "92", "32-92", True, "Cross-sheet matchline parcel from map 32 (north of stream)"),
    (611, 2329, "32", "92", "32-92", True, "Cross-sheet matchline parcel from map 32 (south of stream)"),
]


def _poly_rings_px(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    holes = [[[round(float(x), 1), round(float(y), 1)] for x, y in r.coords] for r in poly.interiors]
    return [ext] + holes


def _poly_utm(poly: Polygon, tf: dict) -> Polygon:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in r.coords] for r in poly.interiors]
    return G.clean_polygonal(Polygon(ext, holes))


def _extract_polys(im_gray: np.ndarray) -> list[Polygon]:
    ink = (im_gray < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=CLOSE_ITER)
    white = (1 - ink_closed).astype(np.uint8) * 255
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean_white = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean_white[cc == i] = 255

    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys: list[Polygon] = []
    if hier is None:
        return polys
    hier = hier[0]
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ring = [(float(p[0][0]), float(p[0][1])) for p in approx]
        ring.append(ring[0])
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    hr = [(float(p[0][0]), float(p[0][1])) for p in ha]
                    hr.append(hr[0])
                    holes.append(hr)
            ch = hier[ch][0]
        g = G.clean_polygonal(Polygon(ring, holes))
        if g is None:
            continue
        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        for pt in parts:
            if isinstance(pt, Polygon) and pt.area >= MIN_PART_PX:
                polys.append(pt)
    polys.sort(key=lambda p: -p.area)
    return polys


def _index_roll(roll: dict) -> dict[str, list[dict]]:
    out = {}
    for r in roll["records"]:
        if r.get("map_lot"):
            out.setdefault(r["parcelid"].upper(), []).append(r)
    return out


def _render_qa(im_gray: np.ndarray, parcels: list[dict], out_path: str):
    H, W = im_gray.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im_gray, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    pal = [
        (165, 225, 165), (225, 195, 155), (190, 180, 230), (160, 220, 230),
        (230, 220, 155), (220, 175, 220), (170, 230, 195), (225, 180, 180),
    ]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (210, 210, 250) if p["owner_sheet"] != SHEET else ((215, 215, 215) if p["lot_canon"] is None else pal[i % len(pal)])
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(vis, [pts], True, (150, 50, 0) if p["owner_sheet"] == SHEET else (120, 0, 140), 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["calc_acres_utm"] < 0.25:
            lbl = p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}"
            tag = lbl
            fs = 0.26
        else:
            lbl = (p["lot_canon"] if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}") if p["lot_canon"] else (p["lot_raw"] or "UNK")
            if p["is_partial"]:
                lbl += "*"
            tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
            fs = 0.36
        cv2.putText(blended, tag, (max(2, cx - 22), max(12, cy + 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 22), max(12, cy + 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 150) if p["owner_sheet"] == SHEET else (120, 0, 140), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main():
    C.ensure_dirs()
    tf = G.load_mosaic_transform()
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid = _index_roll(roll)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    im_gray = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im_gray is None:
        raise FileNotFoundError(C.rect_path(SHEET))

    polys = _extract_polys(im_gray)
    # Clip any raw polygons overlapping manual polygons so manual polys replace them cleanly
    # Note: manual polygons overlap check — clip any manual poly against earlier manual polys
    raw_manual = []
    seen_manual = []
    for owner_sh, lc, lr, is_part, note, coords in MANUAL_POLYS:
        mp = G.clean_polygonal(Polygon(coords))
        if seen_manual:
            mu = unary_union(seen_manual)
            if mp.intersects(mu):
                mp = G.clean_polygonal(mp.difference(mu))
        if mp is not None and mp.area > 0:
            seen_manual.append(mp)
            raw_manual.append((owner_sh, lc, lr, is_part, note, mp))
    manual_geoms = seen_manual
    manual_union = unary_union(manual_geoms) if manual_geoms else None
    cleaned_raw = []
    for p in polys:
        if manual_union is not None and p.intersects(manual_union):
            # If mostly replaced by manual poly, skip; otherwise subtract cleanly
            inter_a = p.intersection(manual_union).area
            if inter_a > 0.6 * p.area:
                continue
            g = G.clean_polygonal(p.difference(manual_union))
            if g is None or g.area < MIN_PART_PX:
                continue
            for pt in (g.geoms if hasattr(g, "geoms") else [g]):
                if isinstance(pt, Polygon) and pt.area >= MIN_PART_PX:
                    cleaned_raw.append(pt)
        else:
            cleaned_raw.append(p)
    polys = cleaned_raw

    used_idx: dict[int, tuple] = {}
    dropped_idx: set[int] = set()

    for x, y, owner_sh, lc, lr, is_part, note in LABELS:
        pt = Point(x, y)
        hits = [i for i, p in enumerate(polys) if p.contains(pt)]
        if len(hits) != 1:
            print(f"MISS LABEL {owner_sh}-{lc} @{x},{y} matched {len(hits)} polys: {hits}")
            continue
        idx = hits[0]
        if idx in used_idx:
            print(f"DOUBLE Poly {idx}: {used_idx[idx][:4]} vs {(owner_sh, lc)} @{x},{y}")
            continue
        used_idx[idx] = (owner_sh, lc, lr, is_part, note)

    for x, y, reason in DROP_POINTS:
        pt = Point(x, y)
        hits = [i for i, p in enumerate(polys) if p.contains(pt)]
        if not hits:
            continue
        idx = hits[0]
        if idx in used_idx:
            print(f"DROP HIT LABELED @{x},{y} ({reason}) -> poly {idx} {used_idx[idx][:4]}")
            continue
        dropped_idx.add(idx)

    unmapped = []
    for i, p in enumerate(polys):
        if i not in used_idx and i not in dropped_idx:
            rp = p.representative_point()
            unmapped.append((i, round(p.area), [round(v) for v in p.bounds], (round(rp.x, 1), round(rp.y, 1))))
    if unmapped:
        print(f"UNMAPPED Sheet {SHEET} ({len(unmapped)}):")
        for u in sorted(unmapped, key=lambda t: (t[3][1], t[3][0])):
            print(" ", u)
        raise SystemExit(1)

    parcels = []
    utm_geoms = []
    for i, p in enumerate(polys):
        if i not in used_idx:
            continue
        owner_sh, lc, lr, is_part, note = used_idx[i]
        ug = _poly_utm(p, tf)
        parcels.append({
            "owner_sheet": owner_sh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": round(ug.area / 4046.8564224, 3),
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings_px(p),
        })
        utm_geoms.append(ug)

    for owner_sh, lc, lr, is_part, note, p in raw_manual:
        ug = _poly_utm(p, tf)
        parcels.append({
            "owner_sheet": owner_sh,
            "lot_canon": lc,
            "lot_raw": lr,
            "map_acres": None,
            "calc_acres_utm": round(ug.area / 4046.8564224, 3),
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings_px(p),
        })
        utm_geoms.append(ug)

    # Report any overlaps explicitly
    invalid = sum(1 for g in utm_geoms if not g.is_valid or g.is_empty)
    tree = STRtree(utm_geoms)
    ov_cnt = 0
    max_ov = 0.0
    for i, g in enumerate(utm_geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 0.5:
                ov_cnt += 1
                max_ov = max(max_ov, inter.area)
                print(f"  OVERLAP {parcels[i]['owner_sheet']}-{parcels[i]['lot_canon']} vs {parcels[j]['owner_sheet']}-{parcels[j]['lot_canon']}: {inter.area:.2f} m2")

    out_json = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    with open(os.path.join(C.WORK_DIR, f"{SHEET}.verified.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    _render_qa(im_gray, parcels, os.path.join(C.QA_DIR, f"{SHEET}_verified.png"))

    own_by_lot = Counter()
    own_ac = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            own_by_lot[p["lot_canon"]] += 1
            own_ac[p["lot_canon"]] = own_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    exp_lots = set(exp["lots"].keys())
    missing = sorted(exp_lots - set(own_by_lot.keys()))
    extra = sorted(set(own_by_lot.keys()) - exp_lots)
    print(f"Sheet {SHEET}: {len(parcels)} parcels, invalid={invalid}, overlaps={ov_cnt} (max={max_ov:.2f} m2)")
    print(f"  expected lots covered: {len(exp_lots - set(missing))}/{len(exp_lots)} | missing={missing} | extra={extra}")
    for lot in sorted(own_ac.keys()):
        tac = sum((r["taxacres"] or 0) for r in exp["lots"].get(lot, []))
        print(f"    {SHEET}-{lot:10s} calc={own_ac[lot]:7.3f} ac  tax={tac:7.2f} ac  parts={own_by_lot[lot]}")
    for p in parcels:
        if p["owner_sheet"] != SHEET and p["lot_canon"]:
            pid = f"{int(p['owner_sheet'])}-{p['lot_canon']}".upper()
            recs = by_pid.get(pid, [])
            tac = sum((r["taxacres"] or 0) for r in recs) if recs else None
            print(f"    X {p['owner_sheet']}-{p['lot_canon']:8s} calc={p['calc_acres_utm']:7.3f} ac  roll_tac={tac}")


if __name__ == "__main__":
    main()
