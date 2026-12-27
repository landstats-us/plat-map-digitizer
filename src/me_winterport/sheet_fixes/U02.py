"""Verified extraction and labeling for Winterport, ME tax map sheet U02 (Wint-u2.pdf).

Fixes vs. baseline extract_sheet.py / label_sheet.py:
  1. Keeps ALL black w=0.72 segments (including curved Bezier road arcs along Park Drive
     that baseline dropped due to max_seg < 5.0 pt).
  2. Uses exact Union-Find endpoint clustering + collinear dash bridging + exact-split
     segment snapping instead of set_precision(..., 0.02), which broke diagonal
     T-junctions on the rotated (-26.0 deg) urban sheet (recovering lots 4, 6, 8, 16,
     30, 58, 60, 80, and 114).
  3. Runs local glm-ocr on crisp pure-red vector crops and applies verified manual
     overrides/drops for non-parcel polygons (cove/stream strips, ROW strips).
  4. Preserves exact ft_per_pt, m_per_pt, north_arrow, town_lines, road_lines,
     water_lines, and gray_lines from U02.raw_polys.json for georeferencing.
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
from shapely.ops import polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "U02"

LOT_OVERRIDES: list[tuple[tuple[float, float], str, str, str]] = [
    ((950.7, 248.8), "72", "72", "leader-line dot label '72' above Sampson St (0.06 ac, Rogers)"),
    ((326.8, 267.5), "28", "28", "part of 28 south of Park Drive (ownership hook)"),
    ((293.3, 181.2), "28", "28", "NW strip of 28 north of brook"),
    ((348.1, 166.2), "28", "28", "N strip of 28 east of brook"),
    ((433.1, 273.8), "28", "28", "part of 28 south of Park Drive / east of brook (ownership hook)"),
    ((482.8, 278.8), "30", "30", "part of 30 west of brook / south of Park Drive (ownership hook)"),
    ((619.6, 342.3), "26", "26", "part of Abbott Park (26) east of brook (ownership hook)"),
    ((669.1, 397.0), "24", "24", "part of 24 west of brook (ownership hook)"),
    ((753.1, 399.6), "24", "24", "tiny E corner of 24 across brook (ownership hook)"),
    ((746.9, 664.2), "120", "120", "part of 120 south of brook (ownership hook)"),
    ((774.9, 637.7), "120", "120", "tiny NE corner of 120 across brook (ownership hook)"),
    ((898.9, 432.1), "108", "108", "south corner of 108 across brook (ownership hook)"),
    ((882.3, 446.1), "110", "110", "east tip of 110 across brook (ownership hook)"),
]
DROP_AT: list[tuple[tuple[float, float], str]] = [
    ((428.3, 197.2), "Park Drive road ROW corridor"),
    ((463.3, 219.0), "Park Drive / brook sliver"),
    ((476.6, 174.9), "tiny sliver north of Park Drive"),
    ((921.4, 506.7), "Penobscot River cove/stream between lots 110 and 112"),
    ((876.7, 402.7), "stream/marsh sliver south of Steamboat Ave"),
    ((890.8, 431.6), "stream/marsh strip east of lot 110"),
]
PARTIAL_LOTS: dict[str, str] = {}
LOT_NOTES: dict[str, str] = {
    "52": "printed as 52 on map (0.344 ac); not listed in 2023/2025/2027 tax rolls",
    "70": "printed as 70 on map (0.099 ac); not listed in 2023/2025/2027 tax rolls",
    "106": "printed as 106 on map (3.922 ac); not listed in 2023/2025/2027 tax rolls (roll U02-104 lists 6.92 ac)",
    "112": "printed as 112 on map (1.622 ac); not listed in 2023/2025/2027 tax rolls",
    "118": "printed as 118 (2.48 AC) on map (1.528 ac); not listed in 2023/2025/2027 tax rolls (roll U02-116 lists 5.48 ac)",
}
MISSING_REASONS: dict[str, str] = {
    "28B": "0.00 ac unit/building record on lot 28 (8 Park Drive, WINTERPORT ASSOCIATES) — no separate polygon on map",
    "28C": "0.00 ac unit/building record on lot 28 (10 Park Drive, WINTERPORT ASSOCIATES) — no separate polygon on map",
    "28D": "0.00 ac unit/building record on lot 28 (7 Park Drive, WINTERPORT ASSOCIATES) — no separate polygon on map",
    "28E": "0.00 ac unit/building record on lot 28 (9 Park Drive, WINTERPORT ASSOCIATES) — no separate polygon on map",
    "28F": "0.00 ac unit/building record on lot 28 (11 Park Drive, WINTERPORT ASSOCIATES) — no separate polygon on map",
    "30A": "0.00 ac unit/building record on lot 30 (4 Park Drive, WINTERPORT ASSOCIATES) — no separate polygon on map",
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
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
            else:
                if len(segs) >= 4 and max_seg < 3.5:
                    continue
                for p1, p2 in segs:
                    bdy.append(LineString([p1, p2]))
    return bdy


def _render_verified_qa(pg: pymupdf.Page, parcels: list[dict], out_path: str, scale: float = 2.0):
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * scale, y * scale] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (80, 200, 255)
        else:
            col = (120, 120, 240)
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
