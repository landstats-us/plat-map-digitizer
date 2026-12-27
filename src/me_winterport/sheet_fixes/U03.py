"""Verified extraction & label-fix pipeline for Winterport tax map U-3 (Wint-u3.pdf).

Fixes vs default extract_sheet.py / label_sheet.py:
  1. Keeps curved road-corner polylines (w=0.72 with total length >= 5.0 pt) that
     were dropped by the default max_seg >= 5.0 filter.
  2. Clusters AutoCAD PDF-export endpoints within 0.6 pt (Union-Find centroid)
     instead of set_precision(..., 0.02), which broke T-junction noding and
     left ~30 village lots open (67, 69, 70, 71, 72, 77, 79, 83, 27.1, 145, 225,
     193, 279, 303, 319, etc.).
  3. Extends remaining true dangles within 1.5 pt by 0.15 pt past target segments
     so GEOS unary_union computes exact crossings (polygonize drops the 0.15 pt stubs).
  4. Adds a 90-deg CCW rotated OCR pass on tall vertical red crops for vertical
     lot numbers (213, 215, 221, 231, 233, 235, 293, 295, 147, 153, etc.).
  5. Applies visually verified merges (surveyor hook <-> arrows), drops ponds and
     unlabeled sliver, and fixes remaining OCR/hyphenation discrepancies.

Writes:
  data/winterport/work/U03.verified.json
  qa/winterport/U03_verified.png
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
from shapely.ops import nearest_points, polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "U03"


def _cluster_endpoints(lines: list[LineString], tol: float = 0.6) -> list[LineString]:
    pts = []
    for ls in lines:
        pts.append((ls.coords[0][0], ls.coords[0][1]))
        pts.append((ls.coords[-1][0], ls.coords[-1][1]))
    n = len(pts)
    if n == 0:
        return lines
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    geoms = [Point(p) for p in pts]
    tree = STRtree(geoms)
    for i in range(n):
        p = geoms[i]
        for j in tree.query(p.buffer(tol)):
            j = int(j)
            if j <= i:
                continue
            if p.distance(geoms[j]) <= tol:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    new_pt: dict[int, tuple[float, float]] = {}
    for g in groups.values():
        cx = sum(pts[k][0] for k in g) / len(g)
        cy = sum(pts[k][1] for k in g) / len(g)
        for k in g:
            new_pt[k] = (cx, cy)

    out = []
    for i, ls in enumerate(lines):
        c = list(ls.coords)
        c[0] = new_pt[2 * i]
        c[-1] = new_pt[2 * i + 1]
        if len(c) == 2 and math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]) < 1e-4:
            continue
        out.append(LineString(c))
    return out


def _extract_vectors(sheet: str):
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    ft_per_pt = ES._read_measure_ft_per_pt(doc, pg)
    north = ES._detect_north_arrow(pg)

    bdy_lines: list[LineString] = []
    town_lines: list[LineString] = []
    road_lines: list[LineString] = []
    water_lines: list[LineString] = []
    gray_lines: list[LineString] = []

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
            continue
        if ck == "gray":
            for p1, p2 in ES._extract_items_as_segs(d.get("items") or [], rot):
                gray_lines.append(LineString([p1, p2]))
            continue
        if ck == "blue":
            if max(r.width, r.height) >= 8.0:
                for p1, p2 in ES._extract_items_as_segs(d.get("items") or [], rot):
                    ls = LineString([p1, p2])
                    water_lines.append(ls)
                    bdy_lines.append(ls)
            continue
        if ck == "black" and w >= 0.35:
            segs = ES._extract_items_as_segs(d.get("items") or [], rot)
            if not segs:
                continue
            lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]
            mx, tot = max(lens), sum(lens)
            if w >= 1.1:
                if len(segs) <= 3 and (mx >= 12.0 or (len(segs) == 1 and mx >= 1.8)):
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        town_lines.append(ls)
                        bdy_lines.append(ls)
            elif w >= 0.62:
                # Keep curved street-corner arcs (exploded into 1.6-2.8 pt chords)
                if tot >= 5.0:
                    for p1, p2 in segs:
                        ls = LineString([p1, p2])
                        road_lines.append(ls)
                        bdy_lines.append(ls)
            else:
                if len(segs) >= 4 and mx < 3.5:
                    continue
                for p1, p2 in segs:
                    bdy_lines.append(LineString([p1, p2]))

    # Close west sheet-edge clip of lot 49.1 (printed 49.1 / 2.18 AC; Lebanon Rd to Whig St)
    bdy_lines.append(LineString([(29.4, 272.2), (29.4, 358.2)]))
    bdy_lines.append(LineString([(29.4, 272.2), (47.0, 272.5)]))
    bdy_lines.append(LineString([(29.4, 358.2), (32.4, 360.2)]))

    # Clean town_lines
    noded_town = ES._node_and_snap(
        town_lines, snap_tol=0.8, drop_isolated_len=8.0, max_iters=1, bridge_dashes=True, max_gap=7.5
    )
    town_out = [ls for ls in noded_town if ls.length >= 12.0]

    # Cluster endpoints -> bridge collinear dashes -> cluster -> exact overshoot T-snap
    cur = _cluster_endpoints(bdy_lines, tol=0.6)
    for _ in range(2):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        bridged = ES._bridge_collinear_dashes(noded, max_gap=7.5)
        if len(bridged) == len(noded):
            cur = noded
            break
        cur = bridged

    cur = _cluster_endpoints(cur, tol=0.6)
    for _ in range(2):
        u = unary_union(cur)
        noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if isinstance(g, LineString) and g.length > 0.05]
        deg = Counter()
        for ls in noded:
            deg[ES._pt_key(ls.coords[0], 3)] += 1
            deg[ES._pt_key(ls.coords[-1], 3)] += 1
        tree = STRtree(noded)
        extended = []
        changed = 0
        for idx, ls in enumerate(noded):
            c = list(ls.coords)
            for end_i in (0, -1):
                pt = c[end_i]
                if deg[ES._pt_key(pt, 3)] != 1:
                    continue
                p = Point(pt)
                best_d = 1.500001
                best_q = None
                for ci in tree.query(p.buffer(1.5)):
                    ci = int(ci)
                    if ci == idx:
                        continue
                    t = noded[ci]
                    if (
                        ES._pt_key(t.coords[0], 3) == ES._pt_key(pt, 3)
                        or ES._pt_key(t.coords[-1], 3) == ES._pt_key(pt, 3)
                    ):
                        continue
                    d = p.distance(t)
                    if d <= best_d:
                        best_d = d
                        _, q = nearest_points(p, t)
                        best_q = (q.x, q.y)
                if best_q is not None:
                    if best_d > 1e-3:
                        dx, dy = best_q[0] - pt[0], best_q[1] - pt[1]
                        L = math.hypot(dx, dy)
                        c[end_i] = (best_q[0] + dx / L * 0.15, best_q[1] + dy / L * 0.15)
                    else:
                        prev = c[1] if end_i == 0 else c[-2]
                        dx, dy = pt[0] - prev[0], pt[1] - prev[1]
                        L = math.hypot(dx, dy)
                        if L > 1e-6:
                            c[end_i] = (pt[0] + dx / L * 0.15, pt[1] + dy / L * 0.15)
                    changed += 1
            extended.append(LineString(c))
        cur = extended
        if not changed:
            break

    u2 = unary_union(cur)
    noded_final = [
        g for g in (u2.geoms if hasattr(u2, "geoms") else [u2]) if isinstance(g, LineString) and g.length > 0.05
    ]
    faces = [f for f in polygonize(noded_final) if not f.is_empty and f.area >= 40.0]

    return {
        "doc": doc,
        "page": pg,
        "ft_per_pt": ft_per_pt,
        "north_arrow": north,
        "town_lines": town_out,
        "road_lines": road_lines,
        "water_lines": water_lines,
        "gray_lines": gray_lines,
        "faces": faces,
    }


def _extract_crops_with_vertical(mask: np.ndarray, scale: float = 4.0) -> list[dict]:
    crops = LS._extract_label_crops(mask, scale=scale, is_urban=True)
    kx = int(round(0.6 * scale))
    ky = int(round(2.6 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(2, kx), max(3, ky)))
    dil = cv2.dilate((mask > 80).astype(np.uint8) * 255, kernel, iterations=1)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    for i in range(1, n_lbl):
        x, y, w, h, _ = stats[i]
        w_pt, h_pt = w / scale, h / scale
        if w_pt < 3.2 or w_pt > 14.0 or h_pt < 9.0 or h_pt > 36.0:
            continue
        if h_pt / max(0.1, w_pt) < 1.35 or h_pt / max(0.1, w_pt) > 5.5:
            continue
        pad = int(round(1.8 * scale))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        raw_crop = mask[y0:y1, x0:x1]
        if int((raw_crop > 80).sum()) < 15:
            continue
        rot_ccw = cv2.rotate(raw_crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        crops.append({
            "cx": round((x + w / 2.0) / scale, 2),
            "cy": round((y + h / 2.0) / scale, 2),
            "bbox_pt": [round(x0 / scale, 2), round(y0 / scale, 2), round(x1 / scale, 2), round(y1 / scale, 2)],
            "h_pt": round(w_pt, 2),
            "w_pt": round(h_pt, 2),
            "crop": rot_ccw,
            "rotated": True,
        })
    return crops


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
    holes = [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + holes


def _find_face(faces: list[Polygon], x: float, y: float) -> int:
    pt = Point(x, y)
    hits = [i for i, f in enumerate(faces) if f.contains(pt)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return min(hits, key=lambda i: faces[i].area)
    raise RuntimeError(f"No face found containing anchor point ({x}, {y})")


def build():
    info = C.SHEETS[SHEET]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]
    roll_lut = LS._build_roll_lookup(SHEET)

    vec = _extract_vectors(SHEET)
    faces: list[Polygon] = vec["faces"]
    ft_per_pt = vec["ft_per_pt"]

    # OCR pass (horizontal + 90-deg CCW vertical)
    mask, _, _, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
    crops = _extract_crops_with_vertical(mask, scale=4.0)
    ocr_res = LS._ocr_crops_montage(crops)

    labels = []
    for c, (txt, conf) in zip(crops, ocr_res):
        norm = LS._norm_ocr_lot(txt)
        if not norm:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        if not in_roll and re.match(r"^\d+$", norm) and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"],
            "cy": c["cy"],
            "ocr_raw": txt,
            "lot_norm": norm,
            "in_roll": in_roll,
            "rot": bool(c.get("rotated")),
            "digits": len(re.sub(r"\D", "", norm)),
        })

    tree = STRtree(faces)
    poly_cands: dict[int, list[dict]] = defaultdict(list)
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if hits:
            poly_cands[min(hits, key=lambda i: faces[i].area)].append(lbl)

    # Initial OCR assignments
    raw_canon: dict[int, str | None] = {}
    raw_ocr_str: dict[int, str | None] = {}
    for i in range(len(faces)):
        cands = poly_cands.get(i, [])
        if not cands:
            raw_canon[i] = None
            raw_ocr_str[i] = None
            continue
        cands.sort(
            key=lambda l: (1 if l["in_roll"] else 0, l["digits"], 1 if "." in l["lot_norm"] else 0, 0 if l["rot"] else 1),
            reverse=True,
        )
        top = cands[0]
        ln = top["lot_norm"]
        if ln in roll_lut:
            canon = roll_lut[ln][0][0]
        elif ln.replace(".", "-") in roll_lut:
            canon = roll_lut[ln.replace(".", "-")][0][0]
        else:
            canon = ln.replace(".", "-")
        raw_canon[i] = canon
        raw_ocr_str[i] = top["ocr_raw"]

    # Visually verified drops (ponds inside 49.2 & 49.3 + unlabeled narrow triangle between 291.1 & 293)
    drop_anchors = [
        (336.8, 508.9, "Pond inside lot 49.2 (blue outline, no parcel number)"),
        (287.6, 386.0, "Pond inside lot 49.3 (blue outline, no parcel number)"),
        (912.0, 530.3, "Unlabeled narrow gap sliver (0.0485 ac) between lots 291.1 and 293"),
    ]
    drop_ids = {_find_face(faces, x, y) for x, y, _ in drop_anchors}

    # Visually verified merges (surveyor <-> hook symbols on Wint-u3.pdf)
    merge_specs = [
        # (lot_canon, lot_raw, anchor_list, note)
        (
            "153",
            "153",
            [(1083.6, 399.8), (1113.3, 401.3)],
            "Merged two pieces connected by surveyor hook <-> on map (0.215 ac vs roll 0.21 ac)",
        ),
        (
            "241",
            "241/243",
            [(862.8, 243.6), (881.2, 233.4)],
            "Merged L-strip labeled 241 (red arrow) with hooked lot 243 (<->) (0.250 ac vs roll 0.26 ac)",
        ),
        (
            "295",
            "293/295",
            [(925.5, 529.5), (945.0, 528.7)],
            "Merged vertical lots 293 and 295 connected by surveyor hook <-> (0.340 ac vs roll 0.33 ac)",
        ),
    ]
    merged_consumed: set[int] = set()
    merged_polys: list[dict] = []
    for canon, raw_lbl, anchors, note in merge_specs:
        idxs = [_find_face(faces, ax, ay) for ax, ay in anchors]
        merged_consumed.update(idxs)
        u = unary_union([faces[idx] for idx in idxs])
        poly = u if isinstance(u, Polygon) else max(u.geoms, key=lambda g: g.area)
        merged_polys.append({
            "poly": poly,
            "lot_canon": canon,
            "lot_raw": raw_lbl,
            "note": note,
            "is_partial": False,
        })

    # Visually verified OCR / label overrides keyed by interior anchor point
    label_overrides = [
        (168.3, 539.8, "27-1", "27.1", "OCR truncated '27.1' to '27.'; matches roll U03-027-001 (0.75 ac)"),
        (869.7, 279.5, "231", "231", "Vertical label '231' misread as '3.'; drawn lot 231, absent from 2023 roll"),
        (850.3, 626.3, "317-1", "317.1", "OCR truncated '317.1' to '317.'; drawn lot 317.1, absent from 2023 roll"),
        (777.9, 486.7, "13", "13", "Drawn lot 13 with surveyor hook <-> to lot 11; absent as separate lot in 2023 roll"),
        (193.3, 426.9, "33", "33", "Drawn lot 33 on map; absent from 2023 roll (appears in 2025-2026 roll, 0.85 ac)"),
        (409.3, 479.2, "39", "39", "Drawn lot 39 on map; absent from 2023 roll"),
        (370.4, 450.3, "49-2", "49.2", "Drawn lot 49.2 (3.44 ac printed) on map; absent from 2023 roll"),
        (271.5, 426.6, "49-3", "49.3", "Drawn lot 49.3 (5.46 ac printed) on map; absent from 2023 roll (appears in 2025-2026 roll)"),
        (1053.7, 297.4, "207", "207", "Drawn lot 207 on map; absent from 2023 roll"),
        (862.3, 663.5, "317", "317", "Drawn lot 317 on map; absent from 2023 roll"),
        (75.0, 320.0, "49-1", "49.1", "Printed 49.1 (2.18 AC) on Wint-u3.pdf; west edge clipped at sheet border (roll 3.18 ac)"),
    ]
    override_by_id: dict[int, tuple[str, str, str]] = {}
    for ax, ay, canon, raw_lbl, note in label_overrides:
        override_by_id[_find_face(faces, ax, ay)] = (canon, raw_lbl, note)

    # Assemble final parcels
    final_items = []
    for i, poly in enumerate(faces):
        if i in drop_ids or i in merged_consumed:
            continue
        if i in override_by_id:
            canon, raw_lbl, note = override_by_id[i]
        else:
            canon = raw_canon[i]
            raw_lbl = raw_ocr_str[i]
            note = None
        is_partial = False
        if canon == "49-1":
            is_partial = True
        if canon == "319":
            note = "PDF shoreline/match extent is 0.63 ac vs 2.3 ac in roll (extends/includes riverfront/U-2)"
            is_partial = True
        final_items.append({
            "poly": poly,
            "lot_canon": canon,
            "lot_raw": raw_lbl,
            "note": note,
            "is_partial": is_partial,
        })
    final_items.extend(merged_polys)

    # Sort deterministically by (in_roll desc, lot_canon)
    def _sort_key(it):
        lc = it["lot_canon"] or ""
        m = re.match(r"^(\d+)(?:-(\d+))?(.*)$", lc)
        if m:
            return (0, int(m.group(1)), int(m.group(2) or 0), m.group(3))
        return (1, 99999, 0, lc)

    final_items.sort(key=_sort_key)

    parcels = []
    in_roll_set = set()
    extra_not_in_roll = []
    unlabeled = 0
    for pid, it in enumerate(final_items):
        poly: Polygon = it["poly"]
        rp = poly.representative_point()
        ac = poly.area * (ft_per_pt ** 2) / 43560.0
        lc = it["lot_canon"]
        in_roll = bool(lc and lc in exp_lots)
        if lc is None:
            unlabeled += 1
        elif in_roll:
            in_roll_set.add(lc)
        else:
            extra_not_in_roll.append(lc)
        parcels.append({
            "id": pid,
            "lot_canon": lc,
            "lot_raw": it["lot_raw"],
            "rings": _poly_to_rings(poly),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": in_roll,
            "is_partial": bool(it["is_partial"]),
            "note": it["note"],
        })

    # Verify zero duplicate lot_canon!
    lc_counts = Counter(p["lot_canon"] for p in parcels if p["lot_canon"])
    dups = {k: v for k, v in lc_counts.items() if v > 1}
    assert not dups, f"Duplicate lot_canon detected on U03: {dups}"

    missing_reasons = {
        "49-1": "Open west edge on Wint-u3.pdf (printed 49.1 / 2.18 AC extends off-sheet into R-12 with no closing line)",
        "49-T": "Tenant/mobile-home account at 103 Whig St (no separate parcel polygon drawn on map)",
        "55T": "Tenant/mobile-home account at 105 Lebanon Rd (no separate parcel polygon drawn on map)",
        "319A": "Winterport Sewerage District facility at 34 Sampson St on/inside town lot 319 (no separate parcel polygon drawn)",
    }
    missing_roll_lots = [
        {"lot": lot, "reason": missing_reasons.get(lot, "Not drawn as a separate parcel on Wint-u3.pdf")}
        for lot in sorted(set(exp_lots.keys()) - in_roll_set)
    ]

    out = {
        "sheet": SHEET,
        "map_code": info["map_code"],
        "kind": info["kind"],
        "ft_per_pt": round(ft_per_pt, 6),
        "m_per_pt": round(ft_per_pt * C.M_PER_FT, 6),
        "north_arrow": vec["north_arrow"],
        "town_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in vec["town_lines"]],
        "road_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in vec["road_lines"]],
        "water_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in vec["water_lines"]],
        "gray_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in vec["gray_lines"]],
        "parcels": parcels,
        "missing_roll_lots": missing_roll_lots,
        "counts": {
            "polys": len(parcels),
            "labeled": len(parcels) - unlabeled,
            "in_roll_2023": len(in_roll_set),
            "expected_roll_2023": len(exp_lots),
            "unlabeled": unlabeled,
            "extra_not_in_roll": len(extra_not_in_roll),
        },
    }

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f)

    # Render QA overlay
    pg = vec["page"]
    sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (90, 200, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        for hole in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hole], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (140, 40, 0), 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        if p["lot_canon"]:
            cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 180), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)

    print(f"{SHEET} VERIFIED:", out["counts"])
    print("  extra_not_in_roll:", extra_not_in_roll)
    print("  missing_roll_lots:", [m["lot"] for m in missing_roll_lots])


if __name__ == "__main__":
    build()
