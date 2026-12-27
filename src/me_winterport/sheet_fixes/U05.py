"""Sheet-specific extraction, gap-closing, tie-hook merging, and glm-ocr verification
for Winterport, ME tax map U05 (Wint-u5.pdf).

Preserves exact ft_per_pt, m_per_pt, north_arrow, town_lines, road_lines, water_lines,
and gray_lines from data/winterport/work/U05.raw_polys.json.

Fixes over generic extract_sheet.py:
  1. Keeps black w=0.72 curve polylines (tot_len >= 1.0) so Rob Clark Ln cul-de-sac
     circle (Lots 18.1, 17) and road fillet at Lot 9 close with original PDF curves.
  2. Recovers Lot 27's bottom border (black w=0.48, rect=[66.3, 732.0, 257.4, 789.3])
     that was clipped by _in_margin_or_title(), and bridges the 11.5 pt bottom-left
     corner gap (54.8, 789.3) -> (66.3, 789.3).
  3. Excludes interior blue brook/pond lines from parcel polygonization (U05 has no
     river boundary; double-headed tie-hooks show Lots 97 and 91 cross the brook).
  4. Replaces coarse set_precision(0.02) with iterative collinear dash bridging,
     endpoint-to-segment snapping (1.5 pt), and exact union-find endpoint clustering
     (0.6 pt) to close all sub-0.2 pt floating-point gaps (Lots 105, 59, 49, 47, 41).
  5. Merges visually verified double-headed tie-hook sub-parcels:
       * Lot 111 -> Lot 109 (0.61 + 0.31 = 0.92 ac vs roll 0.93 ac)
       * Lot 103 -> Lot 105 (0.54 + 4.11 = 4.65 ac vs roll 4.64 ac)
       * Any unlabeled dashed tie-hook wedge adjoining Lot 33 / Lot 38
  6. Drops non-parcel strips (R/W between Lots 69 & 71, Irish Lane, Artic Lane,
     Rob Clark Ln cul-de-sac / roadway slivers).
  7. Runs local glm-ocr on crisp pure-red vector crops and writes U05.verified.json
     plus qa/winterport/U05_verified.png.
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "U05"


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
    # 1. Collinear dash bridging
    for _ in range(2):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
                 if isinstance(g, LineString) and g.length > 0.05]
        bridged = ES._bridge_collinear_dashes(noded, max_gap=max_gap)
        if len(bridged) == len(noded):
            cur = noded
            break
        cur = bridged

    # 2. Iterative union-find endpoint clustering + segment-interior snapping
    for _ in range(5):
        cur = _cluster_snap_endpoints(cur, tol=0.6)
        u = unary_union(cur)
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

    # 3. Final cluster + collinear bridge + cluster + union
    cur = _cluster_snap_endpoints(cur, tol=0.6)
    u = unary_union(cur)
    noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
             if isinstance(g, LineString) and g.length > 0.05]
    cur = ES._bridge_collinear_dashes(noded, max_gap=max_gap)
    cur = _cluster_snap_endpoints(cur, tol=0.6)
    u = unary_union(cur)
    return [g for g in (u.geoms if hasattr(u, "geoms") else [u])
            if isinstance(g, LineString) and g.length > 0.05]


def _split_pinch(poly: Polygon, tol: float = 0.25) -> list[Polygon]:
    """Split figure-8 polygons caused by near-coincident vertices (e.g. Lots 107 & 111)."""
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

    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        # Recover Lot 27's bottom border clipped by _in_margin_or_title (credit block)
        is_lot27_bottom = (
            ck == "black" and w == 0.48 and r.x0 >= 60 and r.x1 <= 265 and r.y0 >= 730 and r.y1 <= 795
        )
        if ES._in_margin_or_title(r, pw, ph) and not is_lot27_bottom:
            continue
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue
        # Skip blue lines on U05 (interior dashed brook and small pond; not parcel boundaries)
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
            # Keep curved road fillets & cul-de-sac circle segments (w=0.72, short chord segs)
            if tot_len >= 1.0:
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
        else:
            if len(segs) >= 4 and max_seg < 3.5:
                continue
            for p1, p2 in segs:
                bdy.append(LineString([p1, p2]))

    # Bridge exact 11.5 pt bottom-left corner gap of Lot 27
    bdy.append(LineString([(54.8, 789.3), (66.3, 789.3)]))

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


def _is_non_parcel_unlabeled(poly: Polygon, ft_per_pt: float) -> tuple[bool, str]:
    ac = poly.area * (ft_per_pt ** 2) / 43560.0
    rp = poly.representative_point()
    # Rob Clark Ln cul-de-sac / road wedge / Irish Ln / Artic Ln / R/W strip
    if rp.x >= 360 and rp.x <= 405 and rp.y >= 330 and rp.y <= 475:
        return True, "R/W strip between Lots 69 and 71"
    if rp.y <= 140 and rp.x >= 560 and rp.x <= 700 and ac < 0.25:
        return True, "Artic Lane / Irish Lane ROW"
    if rp.y >= 610 and rp.y <= 665 and rp.x >= 590 and rp.x <= 685 and ac < 0.35:
        return True, "Rob Clark Ln cul-de-sac ROW"
    if ac < 0.08:
        return True, "tiny unlabeled sliver"
    return False, ""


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

    # First pass: inspect raw OCR assignments
    ocr_fixes = []
    lot_polys: dict[str, list[Polygon]] = defaultdict(list)
    lot_raws: dict[str, list[str]] = defaultdict(list)
    lot_notes: dict[str, list[str]] = defaultdict(list)
    dropped = []
    unlabeled_kept = []

    # Tie-hook merge map: printed sub-lot label -> canonical roll parent lot
    # Visually verified double-headed tie-hook arrows on Wint-u5.pdf:
    #   * 111 <-> 109 (0.61 + 0.31 = 0.92 ac vs roll 0.93 ac)
    #   * 103 <-> 105 (0.54 + 4.11 = 4.65 ac vs roll 4.64 ac)
    tie_hook_merge = {
        "111": ("109", "merged Lot 111 into Lot 109 via double-headed tie-hook arrow"),
        "103": ("105", "merged Lot 103 into Lot 105 via double-headed tie-hook arrow"),
    }

    # Build initial labeled list
    labeled_faces = []
    for i, poly in enumerate(faces):
        lbl = assigned.get(i)
        canon = _canon_from_label(lbl, roll_lut)
        rp = poly.representative_point()
        ac = poly.area * (ft_per_pt ** 2) / 43560.0
        labeled_faces.append((i, poly, lbl, canon, rp, ac))

    # Assign unlabeled dashed tie-hook wedges to their adjacent parent lot
    # (Specifically: dashed wedge at bottom of Lot 33, dashed cul-de-sac arc on Lot 38 / 18.1)
    by_canon = {canon: poly for _, poly, _, canon, _, _ in labeled_faces if canon}

    for i, poly, lbl, canon, rp, ac in labeled_faces:
        if canon is not None:
            # Handle tie-hook merges
            if canon in tie_hook_merge:
                parent, note = tie_hook_merge[canon]
                lot_polys[parent].append(poly)
                lot_raws[parent].append(lbl["ocr_raw"])
                lot_notes[parent].append(note)
                ocr_fixes.append(f"tie-hook merge: {canon} (raw={lbl['ocr_raw']!r}, {ac:.3f}ac) -> {parent}")
                continue
            lot_polys[canon].append(poly)
            lot_raws[canon].append(lbl["ocr_raw"])
        else:
            drop, reason = _is_non_parcel_unlabeled(poly, ft_per_pt)
            if drop:
                dropped.append((i, round(ac, 4), [round(rp.x, 1), round(rp.y, 1)], reason))
                continue
            # Check specific visually verified unlabeled tie-hook wedges
            # Wedge along south dashed line of Lot 33 (between 29/31/33 and Rob Clark Ln)
            if rp.x >= 390 and rp.x <= 505 and rp.y >= 605 and rp.y <= 635 and ac < 0.25:
                lot_polys["33"].append(poly)
                lot_notes["33"].append("merged dashed tie-hook wedge south of Lot 33")
                continue
            # Tiny dashed circle wedge above Rob Clark Ln cul-de-sac touching Lot 38
            if rp.x >= 600 and rp.x <= 665 and rp.y >= 605 and rp.y <= 645 and ac < 0.25:
                if "38" in by_canon and poly.buffer(0.5).intersects(by_canon["38"]):
                    lot_polys["38"].append(poly)
                    lot_notes["38"].append("merged dashed tie-hook cul-de-sac arc into Lot 38")
                    continue
                dropped.append((i, round(ac, 4), [round(rp.x, 1), round(rp.y, 1)], "cul-de-sac ROW wedge"))
                continue
            # Any remaining unlabeled face: check if it touches a unique lot with larger deficit
            unlabeled_kept.append((i, poly, ac, rp))

    # Build final parcels list sorted cleanly by numeric lot
    def _lot_sort_key(k: str):
        import re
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
        if k == "27":
            note = (note + "; " if note else "") + "recovered bottom border from credit-block region + bridged 11.5pt bottom-left gap"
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
        "73-T": "taxable trailer/structure on leased land inside Lot 73 (240 Lebanon Rd, no land acreage; absent in 2025/2027 rolls)",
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
        f"U05 VERIFIED | polys={counts['polys']} labeled={counts['labeled']} "
        f"in_roll={counts['in_roll_2023']}/{counts['expected_roll_2023']} "
        f"unlbl={counts['unlabeled']} extra={counts['extra_not_in_roll']} "
        f"missing={[m['lot'] for m in missing_roll_lots]}"
    )
    cv2.rectangle(bl, (0, 0), (1600, 28), (255, 255, 255), -1)
    cv2.putText(bl, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, bl)

    # Print full report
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
