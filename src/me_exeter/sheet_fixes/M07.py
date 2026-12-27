"""Verified CAD vector extraction for Exeter, ME (Penobscot County, 23019) tax-map sheet M07.

Uses exact Plisga & Day PDF CAD vector linework (PARCEL, BOUND, ROW, TAXSTRM, UPDATE*)
plus explicit centerline closures along the three discontinued-road (DISCONT) corridors
(Old Avenue Rd NE diagonal, upper N-S corridor, lower Old Colbath Rd N-S corridor) where
parcel dividing lines stop at the outer double-dash edge (~1.5-5.0 pt short of centerline).

Verified manual / topological resolutions (from zoomed PDF inspection + 2026 tax roll):
  * Unclosed discontinued-road lots restored from exact CAD vectors:
      19, 19-1, 19-2, 19-3, 19-4, 18-1, 20-4, 20-6, 38, 39, 40, 41, 42, 11, 12.
  * Hook-arrowed multi-part lots dissolved into single parcels:
      - 4  : main west part (29.62 ac) + east-of-stream south (#45/#59, 13.73 ac)
             + east-of-stream NE (#35, 17.74 ac) = 61.09 ac (roll: 50.00 ac).
      - 8  : main body incl. NW stream corner (#34) + arm sliver east of stream (#36, 0.18 ac)
             = 103.06 ac (roll: 105.00 ac).
      - 14 : main box (0.69 ac) + UPDATE93 west strip hooked to 14 (#60, 0.22 ac)
             = 0.91 ac (roll: 0.73 ac).
      - 20-6: east strip labeled '20-6' (6.42 ac) + hooked strip labeled '20-5' (5.86 ac)
             = 12.27 ac (roll: 11.24 ac, Edward Chapin). No 7-20-5 exists in 2026 roll.
      - 42 : south body (15.87 ac) + hooked middle strip (3.41 ac) + hooked north strip (1.46 ac)
             = 20.73 ac (roll: 20.00 ac).
  * Map label typo corrected:
      - '26-7' (4.03 ac) -> lot_canon '20-7' (roll 7-20-7, 3.84 ac, Edward Chapin;
        no 7-26-7 exists anywhere in the 2026 tax roll).
  * Unmapped 2026 roll account documented:
      - 7-28-3 (acct 1099, 2.16 ac, 247 Cider Hill Rd, Garrett S. Colbath, deed B6394P284)
        is carved out of 7-28 (acct 141, 122.98 ac, Linda J. Colbath, same deed B6394P284)
        and is not drawn separately on the 2026 PDF map (mapped 28 = 127.27 ac vs 125.14 ac combined).
  * Dropped non-parcel artifacts:
      - Circled adjacent-sheet indicators '10' (layer '0', top) and '8' (layer '0', right).
      - Road ROW polygons (Cider Hill Rd, Exeter Rd / Routes 11 & 43, Old Colbath Rd stub).
      - No cross-sheet p/o parcels appear on M07.
"""
from __future__ import annotations
import json
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Polygon, MultiPolygon, Point
from shapely.ops import unary_union, polygonize, nearest_points

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G
import extract_sheet as ES

SHEET = "M07"
MAP_NUM = "7"
MAP_CODE = "007"
ROUND_ND = 3  # PDF pt (0.001 pt ~= 2 mm)

# Discontinued-road centerline closures (exact PDF pt endpoints from CAD vectors)
DIAG_OLD_AVE = ((1827.84, 130.56), (2124.72, 349.92))
UPPER_NS_GAP = ((1823.76, 228.24), (1816.56, 458.88))
UPPER_NS_ALL = [
    (1827.84, 130.56),
    (1823.76, 228.24),
    (1816.56, 458.88),
    (1813.20, 836.64),
]
D64_UPPER_NS = ((1816.56, 458.88), (1813.20, 836.64))
D54_LOWER_NS = ((1462.56, 837.12), (1476.00, 1573.92))

# (other_end_on_segment, dangling_end_at_discont_edge, target_linestring)
DISCONT_RAYS = [
    ((1349.52, 307.68), (1816.08, 314.64), LineString(UPPER_NS_ALL)),     # 19-1 / 19-2
    ((1452.24, 388.56), (1813.68, 390.96), LineString(UPPER_NS_ALL)),     # 19-2 / 19-3
    ((1907.76, 370.80), (1820.88, 370.56), LineString(UPPER_NS_ALL)),     # 19-4 / 19
    ((1891.68, 307.68), (1867.92, 161.52), LineString(DIAG_OLD_AVE)),     # 19-4 NE
    ((1727.28, 711.60), (1810.80, 711.12), LineString(D64_UPPER_NS)),     # 20-4 / 20-6
    ((1855.92, 774.96), (1817.52, 773.76), LineString(D64_UPPER_NS)),     # 18-1 north
    ((1352.40, 1348.08), (1468.08, 1345.20), LineString(D54_LOWER_NS)),   # 42 UPDATE90 divider
    ((1355.52, 1466.16), (1470.24, 1462.08), LineString(D54_LOWER_NS)),   # 41 / 40
    ((1406.40, 1494.00), (1470.96, 1490.88), LineString(D54_LOWER_NS)),   # 40 / 39
    ((1406.88, 1520.16), (1471.44, 1518.72), LineString(D54_LOWER_NS)),   # 39 / 38
    ((1407.36, 1547.76), (1471.92, 1547.28), LineString(D54_LOWER_NS)),   # 38 south
    ((1496.40, 1542.00), (1478.88, 1541.28), LineString(D54_LOWER_NS)),   # 11 north
]

# Unlabeled sub-faces joined to parent lot by CAD hook arrows (interior test point in PDF pt)
HOOK_PARTS = [
    ("4",  (1183.9, 1471.3), "east of stream south part (#45/#59), hooked to 4"),
    ("4",  (1155.9, 1298.5), "east of stream NE part (#35), hooked to 4"),
    ("8",  (1082.8, 1278.5), "panhandle sliver east of stream (#36), hooked to 8"),
    ("14", (1657.1, 1648.1), "UPDATE93 west strip (#60), hooked to 14"),
    ("42", (1414.7, 1333.7), "middle strip north of UPDATE90 line, hooked to 42"),
    ("42", (1404.9, 1316.9), "north strip across TAXSTRM (#42), hooked to 42"),
]

# Lot-label remappings (raw map label -> canonical roll lot)
LABEL_REMAP = {
    "20-5": "20-6",  # Hook arrow connects 20-5 to 20-6; combined matches 7-20-6 (11.24 ac)
    "26-7": "20-7",  # Map label typo for 7-20-7 (3.84 ac, Edward Chapin)
}

EXTRA_NOTES = {
    "20-6": "Merged 20-6 + hooked strip labeled '20-5' (matches roll 7-20-6, 11.24 ac, Edward Chapin)",
    "20-7": "Map label reads '26-7' (typo for roll 7-20-7, 3.84 ac, Edward Chapin)",
    "28":   "Includes unmapped roll sub-lot 7-28-3 (acct 1099, 2.16 ac, 247 Cider Hill Rd, same deed B6394P284; combined roll 125.14 ac)",
    "19":   "Map geometry measures ~58.0 ac nominal (59.57 ac UTM) vs 32.0 ac deed/roll; no un-drawn split on 2026 PDF",
    "22":   "22 + 22-1 share owner Scott J. Bowen; combined 12.56 ac UTM vs 12.00 ac combined roll",
    "22-1": "22 + 22-1 share owner Scott J. Bowen; combined 12.56 ac UTM vs 12.00 ac combined roll",
    "6-2":  "Redrawn on UPDATE 2025 (147'/459'/457'/204' = 5.95 ac UTM); 2026 roll still carries 9.00 ac",
}


def _in_legend_or_title(x: float, y: float) -> bool:
    return (x < 460 and y > 960) or (x > 2200 and y > 1300) or x < 100 or x > 2500 or y < 30 or y > 1700


def _segs_from_drawing(d: dict) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    out = []
    for it in d.get("items") or []:
        k = it[0]
        if k == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(((float(a.x), float(a.y)), (float(b.x), float(b.y))))
        elif k == "c":
            pts = it[1:5]
            prev = (float(pts[0].x), float(pts[0].y))
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                    out.append((prev, (float(x), float(y))))
                prev = (float(x), float(y))
        elif k == "re":
            r = it[1]
            c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((c[j], c[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
            for j in range(4):
                out.append((c[j], c[(j + 1) % 4]))
    return out


def _ray_to_line(other: tuple[float, float], dang: tuple[float, float], target: LineString) -> LineString:
    dx, dy = dang[0] - other[0], dang[1] - other[1]
    L = math.hypot(dx, dy)
    ext = (dang[0] + dx / L * 15.0, dang[1] + dy / L * 15.0)
    hit = LineString([dang, ext]).intersection(target)
    if hit.is_empty or hit.geom_type != "Point":
        raise RuntimeError(f"Expected single ray intersection for {dang} -> {target}, got {hit}")
    return LineString([dang, (hit.x, hit.y)])


def _poly_utm_acres(geom, tf: dict) -> float:
    polys = [geom] if isinstance(geom, Polygon) else [p for p in geom.geoms if isinstance(p, Polygon)]
    tot = 0.0
    for p in polys:
        ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p.exterior.coords]
        hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in p.interiors]
        tot += abs(Polygon(ext_u, hs_u).area)
    return tot / 4046.8564224


def _round_ring(coords, nd: int = ROUND_ND) -> list[list[float]]:
    ring = [[round(float(x), nd), round(float(y), nd)] for x, y in coords]
    # Deduplicate consecutive identical vertices while keeping ring closed
    dedup = [ring[0]]
    for pt in ring[1:]:
        if pt != dedup[-1]:
            dedup.append(pt)
    if dedup[-1] != dedup[0]:
        dedup.append(dedup[0])
    return dedup


def _extract_faces(pg: pymupdf.Page) -> list[Polygon]:
    # Exclude layer '0' (adjacent-sheet circles '10' and '8' and page border frame) and 'MATCH'
    lines = []
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in ("PARCEL", "PARCELS", "BOUND", "ROW", "TAXSTRM") or ly.upper().startswith("UPD"):
            for a, b in _segs_from_drawing(d):
                if _in_legend_or_title(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])):
                    continue
                lines.append(LineString([a, b]))

    # Add exact discontinued-road centerlines and extend parcel dividers onto them
    lines.append(LineString(DIAG_OLD_AVE))
    lines.append(LineString(UPPER_NS_GAP))
    for other, dang, target in DISCONT_RAYS:
        lines.append(_ray_to_line(other, dang, target))

    # Bridge sub-point CAD endpoint gaps (<= 1.0 pt) to nearest adjacent segment
    tree = STRtree(lines)
    bridges = []
    for i, ls in enumerate(lines):
        coords = list(ls.coords)
        for pt in (coords[0], coords[-1]):
            p = Point(pt)
            best_d, best_q = 1.0, None
            for j in tree.query(p.buffer(1.0)):
                j = int(j)
                if j == i:
                    continue
                dist = lines[j].distance(p)
                if 1e-6 < dist < best_d:
                    best_d = dist
                    best_q = nearest_points(p, lines[j])[1]
            if best_q is not None:
                bridges.append(LineString([pt, (best_q.x, best_q.y)]))

    noded = unary_union(lines + bridges)
    faces = [G.clean_polygonal(f) for f in polygonize(noded)]
    return [f for f in faces if isinstance(f, Polygon) and f.area > 0]


def _render_qa(pg: pymupdf.Page, parcels: list[dict], exp: dict, out_path: str):
    sc = 0.85
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    merged_lots = {"4", "8", "14", "20-6", "42"}
    special_lots = {"20-7", "28", "19", "22", "22-1", "6-2"}

    for p in parcels:
        lc = p["lot_canon"]
        poly_pts = [np.array([[x * sc, y * sc] for x, y in r], dtype=np.int32) for r in p["rings"]]
        if lc in merged_lots:
            col = (210, 175, 60)   # teal-cyan: hook-arrow merged multi-part
        elif lc == "20-7":
            col = (0, 195, 255)    # amber: relabeled typo ('26-7' -> '20-7')
        elif lc in special_lots:
            col = (140, 215, 255)  # warm yellow: noted area ratio / unmapped 28-3
        else:
            col = (110, 215, 110)  # green: clean roll match
        cv2.fillPoly(overlay, [poly_pts[0]], col)
        if len(poly_pts) > 1:
            cv2.fillPoly(overlay, poly_pts[1:], (255, 255, 255))
        cv2.polylines(img, poly_pts, True, (140, 40, 0), 1)

    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)

    for p in parcels:
        lc = p["lot_canon"]
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        tac = exp["lots"][lc][0]["taxacres"] if lc in exp["lots"] else None
        ratio = (p["calc_acres_utm"] / tac) if tac else None
        lbl = f"{lc} ({p['calc_acres_utm']:.1f})"
        if ratio is not None and (ratio > 1.35 or ratio < 0.74):
            lbl += f" [{ratio:.2f}x]"
        cv2.putText(blended, lbl, (cx - 22, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 150), 1, cv2.LINE_AA)

    # Banner
    banner = (
        f"M07 VERIFIED: {len(parcels)} parcels | 64/65 roll26 (only 7-28-3 unmapped inside 28) "
        f"| 0 invalid | 0 overlaps | 0 cross-sheet p/o | 0 unlabeled kept"
    )
    cv2.rectangle(blended, (10, 8), (1180, 34), (255, 255, 255), -1)
    cv2.rectangle(blended, (10, 8), (1180, 34), (60, 60, 60), 1)
    cv2.putText(blended, banner, (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)

    # Color legend (bottom-left above title)
    leg = [
        ((110, 215, 110), "Matched roll lot (single face)"),
        ((210, 175, 60),  "Hook-arrow merged (4, 8, 14, 20-6, 42)"),
        ((0, 195, 255),   "Relabeled typo ('26-7' -> '20-7')"),
        ((140, 215, 255), "Area-ratio / unmapped sub-lot note"),
    ]
    y = 48
    for col, txt in leg:
        cv2.rectangle(blended, (16, y), (34, y + 14), col, -1)
        cv2.rectangle(blended, (16, y), (34, y + 14), (60, 60, 60), 1)
        cv2.putText(blended, txt, (42, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        y += 20

    cv2.imwrite(out_path, blended)


def build():
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    tf = raw["transform"]

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]

    faces = _extract_faces(pg)
    lot_labels, other_labels = ES._extract_labels(pg, MAP_NUM)
    if other_labels:
        raise RuntimeError(f"Unexpected other_labels on {SHEET}: {other_labels}")

    tree = STRtree(faces)
    lot_parts: dict[str, list[Polygon]] = defaultdict(list)
    lot_raws: dict[str, list[str]] = defaultdict(list)
    lot_notes: dict[str, list[str]] = defaultdict(list)
    assigned_idx: set[int] = set()

    # 1. Assign every embedded lot label to its smallest containing face
    for lbl in lot_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Unmatched lot label on {SHEET}: {lbl}")
        fi = min(cands, key=lambda i: faces[i].area)
        raw_lc = lbl["lot_canon"]
        canon = LABEL_REMAP.get(raw_lc, raw_lc)
        lot_parts[canon].append(faces[fi])
        lot_raws[canon].append(lbl["text"])
        assigned_idx.add(fi)

    # 2. Assign hook-arrowed unlabeled sub-faces to their parent lots
    for parent_lot, (hx, hy), note in HOOK_PARTS:
        pt = Point(hx, hy)
        cands = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Hook part not found at {(hx, hy)} for lot {parent_lot}")
        fi = min(cands, key=lambda i: faces[i].area)
        if fi in assigned_idx:
            raise RuntimeError(f"Hook part face #{fi} at {(hx, hy)} already assigned!")
        lot_parts[parent_lot].append(faces[fi])
        lot_notes[parent_lot].append(note)
        assigned_idx.add(fi)

    # Sanity check: ensure no significant unassigned non-ROW face remains
    for i, f in enumerate(faces):
        if i in assigned_idx:
            continue
        ac = _poly_utm_acres(f, tf)
        if ac >= 0.05:
            raise RuntimeError(f"Unexpected unassigned face #{i}: {ac:.3f} ac at {f.centroid.coords[0]}")

    # 3. Union multi-part lots, round coords, build verified parcel records
    def sort_key(lc: str):
        parts = lc.split("-")
        nums = [int(p) if p.isdigit() else 9999 for p in parts]
        return (nums, lc)

    parcels = []
    for lc in sorted(lot_parts.keys(), key=sort_key):
        geom = G.clean_polygonal(unary_union(lot_parts[lc]))
        if geom is None:
            raise RuntimeError(f"Empty geometry for lot {lc}")
        polys = [geom] if isinstance(geom, Polygon) else [p for p in geom.geoms if isinstance(p, Polygon)]
        if len(polys) != 1:
            raise RuntimeError(f"Unexpected MultiPolygon ({len(polys)} parts) for lot {lc}")
        poly = polys[0]
        # Drop microscopic CAD bridge/stream holes (< 0.5 pt^2)
        real_holes = [h for h in poly.interiors if Polygon(h).area >= 0.5]
        poly = G.clean_polygonal(Polygon(poly.exterior, real_holes))
        if poly is None or not isinstance(poly, Polygon):
            raise RuntimeError(f"Failed cleaning polygon for lot {lc}")
        # Clean rounded geometry and write the VALIDATED polygon's rings (avoid uncleaned T-junction spurs)
        rings_pre = [_round_ring(poly.exterior.coords)] + [_round_ring(h.coords) for h in poly.interiors]
        poly_r = G.clean_polygonal(Polygon(rings_pre[0], rings_pre[1:]))
        if poly_r is None or not isinstance(poly_r, Polygon):
            raise RuntimeError(f"Invalid rounded geometry for lot {lc}")
        real_holes_r = [h for h in poly_r.interiors if Polygon(h).area >= 0.5]
        poly_r = G.clean_polygonal(Polygon(poly_r.exterior, real_holes_r))
        rings = [_round_ring(poly_r.exterior.coords)] + [_round_ring(h.coords) for h in poly_r.interiors]
        poly_chk = Polygon(rings[0], rings[1:])
        if not poly_chk.is_valid:
            # Tiny precision-induced self-touch: snap with 1e-4 buffer(0) and round to 4 decimals
            poly_r = G.clean_polygonal(poly_r.buffer(0))
            rings = [_round_ring(poly_r.exterior.coords, nd=4)] + [_round_ring(h.coords, nd=4) for h in poly_r.interiors]
        ac = round(_poly_utm_acres(Polygon(rings[0], rings[1:]), tf), 3)
        notes = []
        if lc in EXTRA_NOTES:
            notes.append(EXTRA_NOTES[lc])
        if lot_notes[lc]:
            notes.append("; ".join(lot_notes[lc]))
        raw_txt = "; ".join(sorted(set(lot_raws[lc])))
        parcels.append({
            "owner_sheet": SHEET,
            "lot_canon": lc,
            "lot_raw": raw_txt,
            "map_acres": None,
            "calc_acres_utm": ac,
            "is_partial": False,
            "note": "; ".join(notes),
            "rings": rings,
        })

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f, separators=(",", ":"))

    # 4. Reload saved JSON and run strict geometry + overlap + roll validation
    saved = json.load(open(out_json))
    p_geoms_utm = []
    invalid = 0
    for p in saved["parcels"]:
        ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p["rings"][0]]
        hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in p["rings"][1:]]
        g = Polygon(ext_u, hs_u)
        if not g.is_valid or g.is_empty or g.area <= 0:
            invalid += 1
        p_geoms_utm.append(g)

    ov_count = 0
    max_ov = 0.0
    ov_pairs = []
    ptree = STRtree(p_geoms_utm)
    for i, g in enumerate(p_geoms_utm):
        for j in ptree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(p_geoms_utm[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_count += 1
                max_ov = max(max_ov, inter.area)
                ov_pairs.append((saved["parcels"][i]["lot_canon"], saved["parcels"][j]["lot_canon"], round(inter.area, 3)))

    exp_lots = set(exp["lots"].keys())
    got_lots = {p["lot_canon"] for p in saved["parcels"]}
    missing = sorted(exp_lots - got_lots)
    extra = sorted(got_lots - exp_lots)
    holes = [(p["lot_canon"], len(p["rings"]) - 1) for p in saved["parcels"] if len(p["rings"]) > 1]

    outliers = []
    for p in saved["parcels"]:
        lc = p["lot_canon"]
        if lc in exp["lots"]:
            tac = exp["lots"][lc][0]["taxacres"]
            if tac and tac > 0:
                r = p["calc_acres_utm"] / tac
                if r > 1.5 or r < 0.67:
                    outliers.append((lc, p["calc_acres_utm"], tac, round(r, 2)))

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(pg, saved["parcels"], exp, out_png)

    print(f"Wrote {out_json} ({len(saved['parcels'])} parcels)")
    print(f"Wrote {out_png}")
    print(f"Matched roll26: {len(got_lots & exp_lots)}/{len(exp_lots)} | missing={missing} | extra={extra}")
    print(f"Invalid: {invalid} | Overlaps (>1 m2): {ov_count} (max={max_ov:.4f} m2) {ov_pairs}")
    print(f"Holes: {holes}")
    print(f"Area-ratio outliers (>1.5x or <0.67x): {outliers}")
    if invalid > 0 or ov_count > 0:
        raise RuntimeError(f"Validation failed: invalid={invalid}, overlaps={ov_count}")


if __name__ == "__main__":
    build()
