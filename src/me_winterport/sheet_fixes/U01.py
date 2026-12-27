"""Verified extraction and labeling for Winterport, ME tax map sheet U01 (Wint-u1.pdf).

Fixes vs. baseline extract_sheet.py / label_sheet.py:
  1. Keeps ALL black w=0.72 segments (including curved Bezier road arcs such as the
     Fox Run Court cul-de-sac, S Main / Parsonage corner, and Marine / Parsonage
     corner that baseline dropped due to max_seg < 5.0 pt).
  2. Uses exact Union-Find endpoint clustering + collinear dash bridging + exact-split
     segment snapping instead of set_precision(..., 0.02), which broke diagonal
     T-junctions on the rotated (-24.0 deg) urban sheet.
  3. Bridges the dashed w=0.24 U-1/U-2 match line across the north edge of lot 69
     (x=977.36..1194.08, y=63.08..60.08) so lot 69 closes to the Penobscot River.
  4. Runs local glm-ocr on crisp pure-red vector crops and applies verified manual
     overrides/drops for non-parcel polygons (ponds/marshes, Cross St paper ROW) and
     subtle OCR/lot edge cases.
  5. Preserves exact ft_per_pt, m_per_pt, north_arrow, town_lines, road_lines,
     water_lines, and gray_lines from U01.raw_polys.json for georeferencing.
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
from shapely.ops import polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "U01"

# Verified manual lot overrides keyed by approximate (x, y) representative point in PDF pts
# (used only where OCR misses or misreads a label, or where a label lies outside a part).
LOT_OVERRIDES: list[tuple[tuple[float, float], str, str, str]] = [
    ((162.5, 127.1), "11", "11", "OCR fixed: '101' -> 11 (R.S.U. #22, 50 Mountain View Dr)"),
    ((861.6, 311.9), "111", "111", "OCR fixed: '11.' -> 111 (58 Mechanic St)"),
    ((388.6, 572.2), "167", "167", "part of 167 east of brook (ownership hook)"),
    ((550.7, 575.9), "165", "165", "part of 165 north of brook (ownership hook)"),
    ((325.4, 648.0), "169", "169", "part of 169 south of pond (ownership hook)"),
    ((971.2, 64.0), "67", "67", "tiny north tip of 67 across brook (ownership hook)"),
]
# Non-parcel polygons to drop by representative point (pond/marsh cutouts, paper ROWs, slivers).
DROP_AT: list[tuple[tuple[float, float], str]] = [
    ((492.5, 648.6), "hatched pond inside lot 165"),
    ((427.5, 639.3), "hatched pond inside lot 165"),
    ((320.2, 619.8), "hatched pond inside lot 169"),
    ((959.0, 563.5), "Cross Street paper ROW corridor"),
    ((943.9, 87.5), "brook/marsh strip north of lot 65"),
]
# Partial-lot notes keyed by lot_canon.
PARTIAL_LOTS: dict[str, str] = {
    "69": "partial on U01; continues onto U02 (labeled 'Part of Map U1 Lot 69')",
}
LOT_NOTES: dict[str, str] = {
    "87": "printed as 87 on map (1.255 ac); corresponds to 2023 roll U01-089 (1.24 ac, SMITH FAM PROP HOLDINGS LLC, 126 HOLMES ST) — no 89 printed on map",
    "88": "printed as 88 on map (0.215 ac); not separately listed in 2023 roll (combined with 86+90 = 0.708 ac vs roll U01-086 = 0.72 ac)",
    "90": "printed as 90 on map (0.364 ac); not separately listed in 2023 roll (combined with 86+88 = 0.708 ac vs roll U01-086 = 0.72 ac)",
    "110-2": "printed as 110.2 (0.36 AC) on map; not listed in 2023/2025/2027 tax rolls",
    "9": "printed as 9 on map (1.147 ac); not listed in 2023 tax roll",
}
MISSING_REASONS: dict[str, str] = {
    "45A": "0.00 ac building/exempt record (COLUMBIAN HALL, 447 S MAIN ST) on lot 45 — no separate polygon on map",
    "89": "no '89' printed on map; corresponds to printed map lot 87 (1.255 ac vs roll 1.24 ac, SMITH FAM PROP HOLDINGS LLC, 126 HOLMES ST)",
    "145-1": "0.04 ac record (BOWDEN, STANLEY & LEE ANN, PARSONAGE) not drawn as a separate closed polygon on U-1",
}


def _clean_node(
    lines: list[LineString],
    cluster_tol: float = 0.85,
    snap_tol: float = 1.6,
    bridge_gap: float = 7.5,
) -> list[LineString]:
    cur = list(lines)
    u = unary_union(cur)
    cur = [
        g for g in (u.geoms if hasattr(u, "geoms") else [u])
        if isinstance(g, LineString) and g.length > 0.05
    ]

    # Bridge collinear exploded dashes (exact tangent alignment)
    for _ in range(2):
        bridged = ES._bridge_collinear_dashes(cur, max_gap=bridge_gap)
        if len(bridged) == len(cur):
            break
        u = unary_union(bridged)
        cur = [
            g for g in (u.geoms if hasattr(u, "geoms") else [u])
            if isinstance(g, LineString) and g.length > 0.05
        ]

    def _cluster_endpoints(segs: list[LineString], tol: float) -> list[LineString]:
        deg = Counter()
        for ls in segs:
            deg[ls.coords[0]] += 1
            deg[ls.coords[-1]] += 1
        pts = [p for p, c in deg.items() if c == 1]
        if len(pts) < 2:
            return segs
        pgeoms = [Point(p) for p in pts]
        tree = STRtree(pgeoms)
        parent = list(range(len(pts)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, pg in enumerate(pgeoms):
            for j in tree.query(pg.buffer(tol)):
                j = int(j)
                if j > i and pg.distance(pgeoms[j]) <= tol:
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[ra] = rb

        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(pts)):
            groups[find(i)].append(i)
        remap = {}
        for members in groups.values():
            if len(members) < 2:
                continue
            cx = sum(pts[i][0] for i in members) / len(members)
            cy = sum(pts[i][1] for i in members) / len(members)
            for i in members:
                remap[pts[i]] = (cx, cy)
        if not remap:
            return segs
        out = []
        for ls in segs:
            c = list(ls.coords)
            if c[0] in remap:
                c[0] = remap[c[0]]
            if c[-1] in remap:
                c[-1] = remap[c[-1]]
            if len(c) >= 2:
                ls2 = LineString(c)
                if ls2.length > 0.05:
                    out.append(ls2)
        return out

    def _snap_to_segments(segs: list[LineString], tol: float) -> tuple[list[LineString], bool]:
        deg = Counter()
        for ls in segs:
            deg[ls.coords[0]] += 1
            deg[ls.coords[-1]] += 1
        splits: dict[int, list[tuple[float, tuple[float, float]]]] = {}
        new_ends: dict[tuple[int, int], tuple[float, float]] = {}
        tree = STRtree(segs)
        for idx, ls in enumerate(segs):
            c = ls.coords
            for end_i in (0, -1):
                pt = c[end_i]
                if deg[pt] != 1:
                    continue
                p = Point(pt)
                best = None
                for ci in tree.query(p.buffer(tol)):
                    ci = int(ci)
                    if ci == idx:
                        continue
                    t = segs[ci]
                    d = p.distance(t)
                    if d <= tol and (best is None or d < best[0]):
                        proj = t.project(p)
                        q = t.interpolate(proj)
                        best = (d, ci, proj, (q.x, q.y))
                if best is not None:
                    _, ci, proj, qxy = best
                    new_ends[(idx, end_i)] = qxy
                    if 0.0 < proj < segs[ci].length:
                        splits.setdefault(ci, []).append((proj, qxy))
        if not new_ends:
            return segs, False

        out = []
        for idx, ls in enumerate(segs):
            c = list(ls.coords)
            if (idx, 0) in new_ends:
                c[0] = new_ends[(idx, 0)]
            if (idx, -1) in new_ends:
                c[-1] = new_ends[(idx, -1)]
            ls2 = LineString(c)
            if idx not in splits:
                if ls2.length > 0.05:
                    out.append(ls2)
                continue
            pts_along = sorted(splits[idx], key=lambda x: x[0])
            coords_with_d = [(ls.project(Point(xy)), xy) for xy in c]
            coords_with_d[0] = (0.0, c[0])
            coords_with_d[-1] = (ls.length, c[-1])
            all_v = sorted(coords_with_d + pts_along, key=lambda x: x[0])
            split_keys = {qxy for _, qxy in pts_along}
            seg_c = [all_v[0][1]]
            for _, xy in all_v[1:]:
                if math.hypot(xy[0] - seg_c[-1][0], xy[1] - seg_c[-1][1]) < 1e-9:
                    continue
                seg_c.append(xy)
                if xy in split_keys and len(seg_c) >= 2:
                    sub = LineString(seg_c)
                    if sub.length > 0.05:
                        out.append(sub)
                    seg_c = [xy]
            if len(seg_c) >= 2:
                sub = LineString(seg_c)
                if sub.length > 0.05:
                    out.append(sub)
        return out, True

    for _ in range(5):
        cur = _cluster_endpoints(cur, cluster_tol)
        u = unary_union(cur)
        cur = [
            g for g in (u.geoms if hasattr(u, "geoms") else [u])
            if isinstance(g, LineString) and g.length > 0.05
        ]
        cur, changed = _snap_to_segments(cur, snap_tol)
        if not changed:
            break

    cur = _cluster_endpoints(cur, 0.35)
    u = unary_union(cur)
    cur = [
        g for g in (u.geoms if hasattr(u, "geoms") else [u])
        if isinstance(g, LineString) and g.length > 0.05
    ]

    # Weld ALL endpoints (not just deg==1) within 0.05 pt so floating-point cracks
    # on diagonal intersections collapse to the exact same IEEE tuple, then unary_union
    # to eliminate any duplicate overlapping edges (which polygonize treats as cut edges).
    pts = list({p for ls in cur for p in (ls.coords[0], ls.coords[-1])})
    if len(pts) >= 2:
        pgeoms = [Point(p) for p in pts]
        tree = STRtree(pgeoms)
        parent = list(range(len(pts)))

        def _find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, pg in enumerate(pgeoms):
            for j in tree.query(pg.buffer(0.05)):
                j = int(j)
                if j > i and pg.distance(pgeoms[j]) <= 0.05:
                    ra, rb = _find(i), _find(j)
                    if ra != rb:
                        parent[ra] = rb

        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(pts)):
            groups[_find(i)].append(i)
        remap = {}
        for members in groups.values():
            if len(members) < 2:
                continue
            cx = sum(pts[i][0] for i in members) / len(members)
            cy = sum(pts[i][1] for i in members) / len(members)
            for i in members:
                remap[pts[i]] = (cx, cy)
        if remap:
            welded = []
            for ls in cur:
                c = list(ls.coords)
                if c[0] in remap:
                    c[0] = remap[c[0]]
                if c[-1] in remap:
                    c[-1] = remap[c[-1]]
                if len(c) >= 2:
                    ls2 = LineString(c)
                    if ls2.length > 0.01:
                        welded.append(ls2)
            cur = welded

    u = unary_union(cur)
    return [
        g for g in (u.geoms if hasattr(u, "geoms") else [u])
        if isinstance(g, LineString) and g.length > 0.01
    ]


def _extract_lines(pg: pymupdf.Page, north: dict | None) -> list[LineString]:
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    bdy: list[LineString] = []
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
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if max(r.width, r.height) >= 8.0:
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
        elif ck == "black" and w >= 0.35:
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            max_seg = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
            if w >= 1.1:
                if len(segs) <= 3 and (max_seg >= 12.0 or (len(segs) == 1 and max_seg >= 1.8)):
                    for p1, p2 in segs:
                        bdy.append(LineString([p1, p2]))
            elif w >= 0.62:
                # Keep ALL w=0.72 segments including curved Bezier road arcs!
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
            else:
                if len(segs) >= 4 and max_seg < 3.5:
                    continue
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))

    # Bridge the dashed w=0.24 U-1/U-2 match line along the north edge of lot 69
    # (y=63.08 from x=977.36 across to the Penobscot River shoreline at (1194.08, 60.08)).
    bdy.append(LineString([(977.36, 63.08), (1190.80, 63.08), (1194.08, 60.08)]))
    # Close the 3.22 pt drafting gap at the 4-way corner of lots 109 / 110.1 / 127 / 129.
    bdy.append(LineString([(748.76, 292.64), (750.9909, 290.3134)]))
    return bdy


def _render_verified_qa(pg: pymupdf.Page, parcels: list[dict], out_path: str, scale: float = 2.0):
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * scale, y * scale] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (110, 210, 110)   # green = verified in 2023 roll
        elif p["lot_canon"]:
            col = (80, 200, 255)    # yellow = labeled on map, not in 2023 roll
        else:
            col = (120, 120, 240)   # red = unlabeled
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * scale, y * scale] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 45, 0), 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        txt = p["lot_canon"] or f"?{p['id']}"
        cx, cy = int(p["rep_pt"][0] * scale), int(p["rep_pt"][1] * scale)
        cv2.putText(
            blended, txt, (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            blended, txt, (cx - 10, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1, cv2.LINE_AA,
        )
    cv2.imwrite(out_path, blended)


def build(dump_only: bool = False):
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    roll_lut = LS._build_roll_lookup(SHEET)
    ft_per_pt = raw["ft_per_pt"]

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    north = raw["north_arrow"]

    bdy = _extract_lines(pg, north)
    noded = _clean_node(bdy)
    faces = [f for f in polygonize(noded) if not f.is_empty and f.area >= 80.0]

    # OCR pure-red parcel numbers via local glm-ocr
    mask, _, _, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
    crops = LS._extract_label_crops(mask, scale=4.0, is_urban=True)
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
            "lot_norm": norm, "conf": round(conf, 1), "in_roll": in_roll,
        })

    # Match labels to faces
    tree = STRtree(faces)
    face_cands: dict[int, list[dict]] = defaultdict(list)
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: faces[i].area)
            face_cands[best_i].append(lbl)

    assigned = {}
    for fi, cands in face_cands.items():
        cands.sort(key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["lot_norm"] else 0), reverse=True)
        assigned[fi] = cands[0]

    # Drop explicit non-parcel polygons & apply verified overrides
    parcels = []
    dropped = []
    for fi, poly in enumerate(faces):
        rp = poly.representative_point()
        ac = poly.area * (ft_per_pt ** 2) / 43560.0

        drop_reason = None
        for xy, rsn in DROP_AT:
            if poly.contains(Point(xy)) or rp.distance(Point(xy)) < 6.0:
                drop_reason = rsn
                break
        if drop_reason:
            dropped.append((fi, round(rp.x, 1), round(rp.y, 1), round(ac, 3), drop_reason))
            continue

        lbl = assigned.get(fi)
        lot_canon = None
        lot_raw = None
        note = ""
        if lbl:
            if lbl["lot_norm"] in roll_lut:
                lot_canon = roll_lut[lbl["lot_norm"]][0][0]
            elif lbl["lot_norm"].replace(".", "-") in roll_lut:
                lot_canon = roll_lut[lbl["lot_norm"].replace(".", "-")][0][0]
            else:
                lot_canon = lbl["lot_norm"].replace(".", "-")
            lot_raw = lbl["ocr_raw"]

        for xy, ov_canon, ov_raw, ov_note in LOT_OVERRIDES:
            if poly.contains(Point(xy)):
                if lot_canon != ov_canon:
                    note = ov_note or (f"OCR fixed: {lot_raw!r} -> {ov_canon}" if lot_raw else f"Assigned: {ov_canon}")
                lot_canon = ov_canon
                lot_raw = ov_raw
                break

        in_roll = bool(lot_canon and lot_canon in exp_lots)
        is_partial = bool(lot_canon and lot_canon in PARTIAL_LOTS)
        if lot_canon in LOT_NOTES and not note:
            note = LOT_NOTES[lot_canon]
        elif is_partial and not note:
            note = PARTIAL_LOTS[lot_canon]

        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "rings": [
                [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
            ] + [
                [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
            ],
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": in_roll,
            "is_partial": is_partial,
            "note": note,
        })

    if dump_only:
        print(f"=== {SHEET}: {len(parcels)} parcels, {len(dropped)} dropped ===")
        for p in sorted(parcels, key=lambda x: (x["in_roll_2023"], x["lot_canon"] or "")):
            print(
                f"  id={p['id']:3d} rep=({p['rep_pt'][0]:6.1f},{p['rep_pt'][1]:6.1f}) "
                f"ac={p['calc_acres_raw']:6.3f} canon={str(p['lot_canon']):8s} "
                f"raw={str(p['lot_raw']):8s} roll={p['in_roll_2023']}"
            )
        in_r = {p["lot_canon"] for p in parcels if p["in_roll_2023"]}
        print("MISSING ROLL:", sorted(exp_lots - in_r))
        return

    in_roll_lots = {p["lot_canon"] for p in parcels if p["in_roll_2023"]}
    missing = [
        {"lot": lot, "reason": MISSING_REASONS.get(lot, "not drawn as separate polygon on map")}
        for lot in sorted(exp_lots - in_roll_lots)
    ]
    n_labeled = sum(1 for p in parcels if p["lot_canon"])
    n_unlabeled = len(parcels) - n_labeled
    n_extra = sum(1 for p in parcels if p["lot_canon"] and not p["in_roll_2023"])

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
        "missing_roll_lots": missing,
        "counts": {
            "polys": len(parcels),
            "labeled": n_labeled,
            "in_roll_2023": len(in_roll_lots),
            "expected_roll_2023": len(exp_lots),
            "unlabeled": n_unlabeled,
            "extra_not_in_roll": n_extra,
        },
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f)

    qa_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_verified_qa(pg, parcels, qa_png)

    c = out["counts"]
    print(
        f"{SHEET}: polys={c['polys']} labeled={c['labeled']} "
        f"in_roll={c['in_roll_2023']}/{c['expected_roll_2023']} "
        f"unlabeled={c['unlabeled']} extra={c['extra_not_in_roll']} dropped={len(dropped)}"
    )
    if missing:
        print(f"  missing ({len(missing)}): {missing}")


if __name__ == "__main__":
    build(dump_only="--dump" in sys.argv)
