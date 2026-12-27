"""Sheet-specific extraction, gap-closing, tie-hook merging, and glm-ocr verification
for Winterport, ME tax map U06 (Wint-u6.pdf).

U06 spans 3 cutout boxes on R-10 (Garden Dr, Perry Dr, Cove Rd/Riverview Heights)
and has north_arrow = 38.002°. Preserves exact ft_per_pt, m_per_pt, north_arrow,
town_lines, road_lines, water_lines, and gray_lines verbatim from
data/winterport/work/U06.raw_polys.json.

Fixes over generic extract_sheet.py:
  1. Keeps black w=0.72 curve polylines (tot_len >= 1.0) so Garden Dr / U.S. Route 1A
     fillet curves close Lots 110, 2, 20, and 86 with exact original PDF vertices.
  2. Bridges the 59.6 pt Penobscot River shoreline gap at Lot 72
     (1194.08, 235.28) -> (1194.08, 294.92) -> closes Lot 72 (10.91 ac vs roll 11.0 ac).
  3. Closes Lot 11's south boundary along the dashed north edge of Perry Dr
     (straight continuation from southwest corner of Lot 12 to the south end of
     Lot 11's west boundary line at (88.28, 611.84)).
  4. Replaces coarse set_precision(0.02) with iterative collinear dash bridging,
     endpoint-to-segment snapping (1.5 pt), and exact union-find endpoint clustering
     (0.6 pt) to close all sub-0.2 pt floating-point gaps (Lots 56, 50, 42, 46, 30, 24).
  5. Merges visually verified double-headed tie-hook dashed strips north of Lots
     12, 14, 16, 18, and 24 back into their parent lots.
  6. Drops non-parcel strips (diagonal EASEMENT between Lots 38 & 42, PIPELINE /
     road ROW corridors, tiny unlabeled slivers).
  7. Runs local glm-ocr on crisp pure-red vector crops and writes U06.verified.json
     plus qa/winterport/U06_verified.png.
"""
from __future__ import annotations
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize, snap, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "U06"


def _cluster_snap_endpoints(lines: list[LineString], tol: float = 0.6) -> list[LineString]:
    deg = Counter()
    for ls in lines:
        deg[ls.coords[0]] += 1
        deg[ls.coords[-1]] += 1
    pts = list({pt for pt, c in deg.items() if c == 1})
    if len(pts) < 2:
        return lines
    parent = list(range(len(pts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    pgeoms = [Point(p) for p in pts]
    tree = STRtree(pgeoms)
    for i, pg in enumerate(pgeoms):
        for j in tree.query(pg.buffer(tol)):
            j = int(j)
            if j <= i:
                continue
            if pg.distance(pgeoms[j]) <= tol:
                union(i, j)

    clusters = defaultdict(list)
    for i in range(len(pts)):
        clusters[find(i)].append(pts[i])

    remap = {}
    for members in clusters.values():
        if len(members) > 1:
            cx = sum(p[0] for p in members) / len(members)
            cy = sum(p[1] for p in members) / len(members)
            for p in members:
                remap[p] = (cx, cy)

    if not remap:
        return lines
    out = []
    for ls in lines:
        c = list(ls.coords)
        if c[0] in remap:
            c[0] = remap[c[0]]
        if c[-1] in remap:
            c[-1] = remap[c[-1]]
        if len(c) >= 2:
            nls = LineString(c)
            if nls.length > 0.05:
                out.append(nls)
    return out


def _node_and_close(lines: list[LineString], snap_tol: float = 1.5, max_gap: float = 8.0) -> list[LineString]:
    cur = list(lines)
    for _ in range(2):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        bridged = ES._bridge_collinear_dashes(noded, max_gap=max_gap)
        if len(bridged) == len(noded):
            cur = noded
            break
        cur = bridged

    for _ in range(5):
        u0 = unary_union(cur)
        u = unary_union(snap(u0, u0, 0.45))
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        noded = _cluster_snap_endpoints(noded, tol=0.6)
        u = unary_union(noded)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        deg = Counter()
        for ls in noded:
            deg[ls.coords[0]] += 1
            deg[ls.coords[-1]] += 1
        tree = STRtree(noded)
        moved = {}
        for idx, ls in enumerate(noded):
            c = list(ls.coords)
            changed = False
            for end_i in (0, -1):
                pt = c[end_i]
                if deg[pt] != 1:
                    continue
                p = Point(pt)
                best_d = snap_tol + 1e-6
                best_q = None
                for ci in tree.query(p.buffer(snap_tol)):
                    ci = int(ci)
                    if ci == idx:
                        continue
                    t = noded[ci]
                    d = p.distance(t)
                    if 0.0 < d <= best_d:
                        best_d = d
                        _, q = nearest_points(p, t)
                        best_q = (q.x, q.y)
                if best_q is not None:
                    c[end_i] = best_q
                    changed = True
            if changed:
                moved[idx] = LineString(c)
        if not moved:
            cur = noded
            break
        cur = [moved.get(i, noded[i]) for i in range(len(noded))]

    cur = _cluster_snap_endpoints(cur, tol=0.6)
    u = unary_union(cur)
    noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
             if isinstance(g, LineString) and g.length > 0.05]
    cur = ES._bridge_collinear_dashes(noded, max_gap=max_gap)
    u = unary_union(cur)
    u = unary_union(snap(u, u, 0.45))
    cur = _cluster_snap_endpoints([g for g in (u.geoms if hasattr(u, "geoms") else [u])
                                   if isinstance(g, LineString) and g.length > 0.05], tol=0.6)
    u = unary_union(cur)
    return [g for g in (u.geoms if hasattr(u, "geoms") else [u])
            if isinstance(g, LineString) and g.length > 0.05]


def _split_pinch(poly: Polygon, tol: float = 0.25) -> list[Polygon]:
    """Split figure-8 polygons caused by near-coincident vertices (e.g. 84/87, 48/70, 24)."""
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    if n < 6:
        return [poly]
    for i in range(n):
        for j in range(i + 3, n):
            if i == 0 and j == n - 1:
                continue
            if math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]) <= tol:
                r1 = coords[i:j + 1]
                r2 = coords[j:] + coords[:i + 1]
                out = []
                for r in (r1, r2):
                    if len(r) >= 4:
                        p = Polygon(r).buffer(0)
                        geoms = list(p.geoms) if hasattr(p, "geoms") else [p]
                        for g in geoms:
                            if isinstance(g, Polygon) and g.area >= 40.0:
                                out.extend(_split_pinch(g, tol=tol))
                if len(out) >= 2:
                    return out
    return [poly]


def _extract_raw_faces(pg: pymupdf.Page) -> list[Polygon]:
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    north = ES._detect_north_arrow(pg)
    bdy = []
    lot11_west_south = None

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
        if ck == "blue":
            # Keep Penobscot River shoreline (right side x > 1050), skip tiny pond tuft on Lot 48 north edge
            if max(r.width, r.height) >= 8.0 and r.x1 > 1050:
                for p1, p2 in ES._extract_items_as_segs(d.get("items") or [], rot):
                    bdy.append(LineString([p1, p2]))
            continue
        if ck != "black" or w < 0.35:
            continue
        segs = ES._extract_items_as_segs(d.get("items") or [], rot)
        if not segs:
            continue
        max_seg = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
        tot_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
        if w >= 1.1:
            if len(segs) <= 3 and (max_seg >= 12.0 or (len(segs) == 1 and max_seg >= 1.8)):
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
        elif w >= 0.62:
            if tot_len >= 1.0:
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
        else:
            # Keep smooth curved road fillets (e.g. Perry Dr north curve at Lot 4: 6 segs of 1.4pt)
            if len(segs) >= 10 and max_seg < 3.5:
                continue
            for p1, p2 in segs:
                bdy.append(LineString([p1, p2]))
                # Locate Lot 11's west boundary south endpoint (around (88.3, 611.8))
                for p in (p1, p2):
                    if 82 <= p[0] <= 95 and 605 <= p[1] <= 618:
                        lot11_west_south = p

    # Bridge the exact 59.6 pt Penobscot River shoreline gap at Lot 72
    bdy.append(LineString([(1194.1, 235.3), (1194.1, 294.9)]))

    # Close Lot 11's south boundary along the dashed north edge of Perry Dr
    # Find the exact southwest corner of Lot 12 along Perry Dr north edge (~x=125..138, y=600..612)
    lot12_sw = None
    best_x = 1e9
    for ls in bdy:
        for p in (ls.coords[0], ls.coords[-1]):
            if 125 <= p[0] <= 145 and 595 <= p[1] <= 615 and p[0] < best_x:
                best_x = p[0]
                lot12_sw = p
    if lot11_west_south and lot12_sw:
        bdy.append(LineString([lot11_west_south, lot12_sw]))
    else:
        bdy.append(LineString([(88.3, 611.8), (133.5, 604.9)]))

    noded = _node_and_close(bdy, snap_tol=1.5, max_gap=8.0)
    faces = []
    for p in polygonize(noded):
        if p.is_valid and p.area >= 40.0:
            faces.extend(_split_pinch(p, tol=0.25))
    return faces


def _ocr_faces(pdf_path: str, faces: list[Polygon], roll_lut: dict, scale: float = 4.0):
    mask, _, _, _ = LS._render_red_glyph_mask(pdf_path, scale=scale)
    crops = LS._extract_label_crops(mask, scale=scale, is_urban=True)
    ocr_res = LS._ocr_crops_montage(crops)

    labels = []
    for c, (txt, conf) in zip(crops, ocr_res):
        norm = LS._norm_ocr_lot(txt)
        if not norm:
            continue
        if len(norm) == 1 and conf < 40:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        if not in_roll and norm.isdigit() and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"],
            "cy": c["cy"],
            "bbox_pt": c["bbox_pt"],
            "ocr_raw": txt,
            "lot_norm": norm,
            "conf": round(conf, 1),
            "in_roll": in_roll,
        })

    tree = STRtree(faces)
    poly_cands = defaultdict(list)
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: faces[i].area)
            poly_cands[best_i].append(lbl)

    assigned = {}
    for pi, cands in poly_cands.items():
        cands.sort(
            key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["lot_norm"] else 0),
            reverse=True,
        )
        assigned[pi] = cands[0]
    return assigned, labels


def _canon_from_label(lbl: dict | None, roll_lut: dict) -> str | None:
    if not lbl:
        return None
    n = lbl["lot_norm"]
    if n in roll_lut:
        return roll_lut[n][0][0]
    if n.replace(".", "-") in roll_lut:
        return roll_lut[n.replace(".", "-")][0][0]
    return n.replace(".", "-")


def _ring_list(poly: Polygon) -> list[list[list[float]]]:
    rings = [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
    for hole in poly.interiors:
        rings.append([[round(x, 2), round(y, 2)] for x, y in hole.coords])
    return rings


def main():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = exp["lots"]
    ft_per_pt = raw["ft_per_pt"]
    roll_lut = LS._build_roll_lookup(SHEET)

    pdf_path = C.pdf_path(SHEET)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]

    faces = _extract_raw_faces(pg)
    assigned, all_labels = _ocr_faces(pdf_path, faces, roll_lut, scale=4.0)

    ocr_fixes = []
    lot_polys: dict[str, list[Polygon]] = defaultdict(list)
    lot_raws: dict[str, list[str]] = defaultdict(list)
    lot_notes: dict[str, list[str]] = defaultdict(list)
    dropped = []
    unlabeled_pending = []

    by_canon = {}
    for i, poly in enumerate(faces):
        canon = _canon_from_label(assigned.get(i), roll_lut)
        if canon:
            by_canon[canon] = poly

    for i, poly in enumerate(faces):
        lbl = assigned.get(i)
        canon = _canon_from_label(lbl, roll_lut)
        rp = poly.representative_point()
        ac = poly.area * (ft_per_pt ** 2) / 43560.0
        if canon is not None:
            lot_polys[canon].append(poly)
            lot_raws[canon].append(lbl["ocr_raw"])
            if canon == "72":
                lot_notes[canon].append("bridged 59.6pt Penobscot River shoreline gap on east edge")
            elif canon == "11":
                lot_notes[canon].append("closed south edge along dashed Perry Dr cul-de-sac line")
            elif canon == "85":
                lot_notes[canon].append("tax-exempt church (+ symbol on map); not in 2023 tax commitment book")
            elif canon == "1":
                lot_notes[canon].append("tiny corner lot (25'x41.84') on U.S. Route 1A; not in 2023 tax commitment book")
            elif canon == "98":
                lot_notes[canon].append("labeled 98 on map U-6 bottom-right; not listed under U06 in 2023/2025/2027 tax rolls")
        else:
            unlabeled_pending.append((i, poly, ac, rp))

    # Classify unlabeled faces:
    #   * Diagonal EASEMENT strip between Lots 38 and 42 -> drop
    #   * Dashed tie-hook strips north of Lots 12, 14, 16, 18, 24 -> merge into parent lot!
    #   * Garden Dr north strips (subdivision circles (3),(4),(5)) -> tie-hooked across Garden Dr
    #     to Lots 108, 106, 104 (stored as separate is_partial=True polygons so Garden Dr ROW stays open)
    #   * Tiny slivers / ROW -> drop
    unlabeled_kept = []
    garden_north_parts = []
    for i, poly, ac, rp in unlabeled_pending:
        # Diagonal EASEMENT strip between 38 and 42
        if 220 <= rp.x <= 360 and 65 <= rp.y <= 170 and ac < 0.75:
            dropped.append((i, round(ac, 4), [round(rp.x, 1), round(rp.y, 1)], "EASEMENT strip between Lots 38 and 42"))
            continue
        # Garden Drive north tie-hook strips across the road from Lots 108 (3), 106 (4), 104 (5)
        if 490 <= rp.x <= 615 and 595 <= rp.y <= 645 and 0.35 <= ac <= 0.75:
            garden_north_parts.append(("108", poly, ac, rp, "north parcel (3) across Garden Dr, tied by double-headed tie-hook arrow to Lot 108"))
            ocr_fixes.append(f"tie-hook across Garden Dr: unlabeled strip (3) ({ac:.3f}ac) -> Lot 108 (is_partial=True)")
            continue
        if 615 < rp.x <= 685 and 595 <= rp.y <= 640 and 0.30 <= ac <= 0.60:
            garden_north_parts.append(("106", poly, ac, rp, "north parcel (4) across Garden Dr, tied by double-headed tie-hook arrow to Lot 106"))
            ocr_fixes.append(f"tie-hook across Garden Dr: unlabeled strip (4) ({ac:.3f}ac) -> Lot 106 (is_partial=True)")
            continue
        if 685 < rp.x <= 755 and 585 <= rp.y <= 630 and 0.35 <= ac <= 0.75:
            garden_north_parts.append(("104", poly, ac, rp, "north parcel (5) across Garden Dr, tied by double-headed tie-hook arrow to Lot 104"))
            ocr_fixes.append(f"tie-hook across Garden Dr: unlabeled strip (5) ({ac:.3f}ac) -> Lot 104 (is_partial=True)")
            continue
        # Dashed tie-hook strips along north edge of Perry Dr lots (y ~ 400..470, x ~ 115..495)
        if 115 <= rp.x <= 495 and 395 <= rp.y <= 475 and ac < 0.35:
            best_parent = None
            best_len = 0.0
            for cand_lot in ("12", "14", "16", "18", "24"):
                if cand_lot in by_canon:
                    inter_len = poly.boundary.intersection(by_canon[cand_lot].boundary).length
                    if inter_len > best_len:
                        best_len = inter_len
                        best_parent = cand_lot
            if best_parent and best_len >= 10.0:
                lot_polys[best_parent].append(poly)
                lot_notes[best_parent].append(f"merged dashed tie-hook strip north of Lot {best_parent}")
                ocr_fixes.append(f"tie-hook merge: unlabeled strip ({ac:.3f}ac at [{rp.x:.1f},{rp.y:.1f}]) -> Lot {best_parent}")
                continue
        if ac < 0.08:
            dropped.append((i, round(ac, 4), [round(rp.x, 1), round(rp.y, 1)], "tiny unlabeled sliver"))
            continue
        # Check if narrow strip along Perry Dr / Garden Dr / Riverview Heights ROW
        mrr = poly.minimum_rotated_rectangle
        mc = list(mrr.exterior.coords)
        e1 = math.hypot(mc[1][0] - mc[0][0], mc[1][1] - mc[0][1])
        e2 = math.hypot(mc[2][0] - mc[1][0], mc[2][1] - mc[1][1])
        short_ft = min(e1, e2) * ft_per_pt
        aspect = max(e1, e2) / max(0.05, min(e1, e2))
        if short_ft < 65.0 and aspect > 5.0:
            dropped.append((i, round(ac, 4), [round(rp.x, 1), round(rp.y, 1)], "narrow ROW/easement corridor"))
            continue
        unlabeled_kept.append((i, poly, ac, rp))

    def _lot_sort_key(k: str):
        m = re.match(r"^(\d+)(?:[-.](\d+))?(.*)$", k)
        if not m:
            return (99999, 0, k)
        return (int(m.group(1)), int(m.group(2) or 0), m.group(3))

    parcels = []
    for k in sorted(lot_polys.keys(), key=_lot_sort_key):
        merged = unary_union(lot_polys[k])
        if merged.geom_type == "MultiPolygon":
            merged = max(merged.geoms, key=lambda g: g.area)
        merged = merged.buffer(0)
        if merged.geom_type == "MultiPolygon":
            merged = max(merged.geoms, key=lambda g: g.area)
        rp = merged.representative_point()
        ac = merged.area * (ft_per_pt ** 2) / 43560.0
        in_roll = k in exp_lots
        note = "; ".join(dict.fromkeys(lot_notes[k])) if lot_notes[k] else ""
        parcels.append({
            "id": len(parcels),
            "lot_canon": k,
            "lot_raw": ",".join(dict.fromkeys(lot_raws[k])) if lot_raws[k] else "",
            "rings": _ring_list(merged),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": in_roll,
            "is_partial": False,
            "note": note,
        })

    for parent_lot, poly, ac, rp, note in garden_north_parts:
        parcels.append({
            "id": len(parcels),
            "lot_canon": parent_lot,
            "lot_raw": "",
            "rings": _ring_list(poly),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": parent_lot in exp_lots,
            "is_partial": True,
            "note": note,
        })

    for i, poly, ac, rp in unlabeled_kept:
        parcels.append({
            "id": len(parcels),
            "lot_canon": None,
            "lot_raw": "",
            "rings": _ring_list(poly),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": False,
            "is_partial": False,
            "note": "unlabeled polygon",
        })

    present_in_roll = {p["lot_canon"] for p in parcels if p["in_roll_2023"] and p["lot_canon"]}
    missing_lots = sorted(set(exp_lots.keys()) - present_in_roll, key=_lot_sort_key)
    missing_reasons = {
        "40": "24 Cove Rd (1.4 ac, owner April A. Mahon, adjacent to Lot 38); not separately drawn or labeled on Wint-u6.pdf",
        "48-1": "17 The Landing (3.75 ac); north of The Landing Lane cutout on R-10, not drawn on Wint-u6.pdf",
        "48T": "taxable trailer/structure on leased land inside Lot 48 (19 Keppel Point Rd, no land acreage)",
        "87A": "taxable trailer/structure on leased land inside Lot 87 (1491 B N Main St, no land acreage; absent in 2025/2027 rolls)",
    }
    missing_roll_lots = [
        {"lot": m, "reason": missing_reasons.get(m, "not separately drawn on map")}
        for m in missing_lots
    ]

    counts = {
        "polys": len(parcels),
        "labeled": sum(1 for p in parcels if p["lot_canon"] is not None),
        "in_roll_2023": sum(1 for p in parcels if p["in_roll_2023"]),
        "expected_roll_2023": len(exp_lots),
        "unlabeled": sum(1 for p in parcels if p["lot_canon"] is None),
        "extra_not_in_roll": sum(1 for p in parcels if p["lot_canon"] is not None and not p["in_roll_2023"]),
    }

    # Preserve exact metadata & reference layers from raw_polys.json!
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
        "counts": counts,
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
            col = (100, 210, 100)
        elif p["lot_canon"]:
            col = (80, 200, 255)
        else:
            col = (100, 100, 240)
        cv2.fillPoly(ov, [pts], col)
        cv2.polylines(img, [pts], True, (150, 40, 0), 1)
    bl = cv2.addWeighted(ov, 0.28, img, 0.72, 0)
    for p in parcels:
        if p["lot_canon"]:
            cx, cy = int(p["rep_pt"][0] * qa_sc), int(p["rep_pt"][1] * qa_sc)
            cv2.putText(bl, p["lot_canon"], (cx - 12, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bl, p["lot_canon"], (cx - 12, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 170), 1, cv2.LINE_AA)
    banner = (
        f"U06 VERIFIED | polys={counts['polys']} labeled={counts['labeled']} "
        f"in_roll={counts['in_roll_2023']}/{counts['expected_roll_2023']} "
        f"unlbl={counts['unlabeled']} extra={counts['extra_not_in_roll']} "
        f"missing={[m['lot'] for m in missing_roll_lots]}"
    )
    cv2.rectangle(bl, (0, 0), (1750, 28), (255, 255, 255), -1)
    cv2.putText(bl, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 1, cv2.LINE_AA)
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, bl)

    print(f"=== {SHEET} VERIFIED ===")
    print("counts:", counts)
    print("ocr_fixes / merges:")
    for fx in ocr_fixes:
        print(" ", fx)
    print("dropped non-parcel faces:", len(dropped))
    for d in dropped:
        print(" ", d)
    print("missing_roll_lots:", missing_roll_lots)
    print("\nAll parcels (calc_ac vs roll_ac):")
    for p in parcels:
        lot = p["lot_canon"] or "UNLBL"
        recs = exp_lots.get(lot, [])
        roll_ac = recs[0]["taxacres"] if recs else None
        diff = f"{p['calc_acres_raw'] - roll_ac:+.2f}" if isinstance(roll_ac, (int, float)) else "  n/a"
        flag = "  <-- CHECK" if isinstance(roll_ac, (int, float)) and abs(p["calc_acres_raw"] - roll_ac) > 0.35 else ""
        if p["note"]:
            flag += f"  [{p['note']}]"
        print(f"  {p['id']:2d} {lot:>6s} raw={p['lot_raw']:>8s} ac={p['calc_acres_raw']:7.3f} roll={str(roll_ac):>6s} diff={diff}{flag}")


if __name__ == "__main__":
    main()
