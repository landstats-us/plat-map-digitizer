"""Verified CAD extraction and QA fixes for Exeter, ME tax-map sheet M02.

Fixes over raw raster extraction (54 polys, 50/65 roll26):
  1. Closes the dashed MATCH line across the top of cross-sheet partials p/o 5-2-1
     and p/o 5-2 (owner sheet M05) and trims/extends the UPDATE90 divider line to exact
     intersections on both ends (eliminating top gap and bottom tail into lot 7-1).
  2. Connects the dashed double-line DISCONT segments for discontinued Londry (Landry)
     Road between Stetson Rd ROW and Brown Rd ROW (capping both ends), recovering all 8
     previously leaked eastern lots: 8-8, 15, 16, 17, 18-2, 20, 21, and 23. Drops the
     resulting 7.97 ac discontinued road corridor polygon (matching active ROW convention
     and matching all 7 abutting large parcels within +/-2.2% of tax acres).
  3. Merges the 22.2 ac western annex into lot 23-1 by removing the superseded divider
     segment and the UPDATE 2025 hook arrow crossing between them (112.2 + 22.2 = 134.4 ac
     vs 136.0 tax acres; leaves lot 14 at 84.5 ac vs 84.0 tax acres).
  4. Removes the UPDATE 2026 circle and leader line for lot 10-2-1 and assigns label
     10-2-1 to the 0.83 ac frontage parcel indicated by the leader (instead of lot 11,
     where the label text sits across Stetson Rd).
  5. Normalizes label aliases to match the 2026 tax commitment book:
     - 5A   -> lot_canon "5-A"   (002-005-A)
     - 10-A -> lot_canon "10-0A" (002-010-00A)
     - p/o 5-2-1 -> owner_sheet "M05", lot_canon "2-1", is_partial=True
     - p/o 5-2   -> owner_sheet "M05", lot_canon "2",   is_partial=True
     - P/O 20    -> owner_sheet "M02", lot_canon "20",  is_partial=True
       (2-20-2, 12.3 ac, sold 2026-03-27 after Jan 2026 map revision)
  6. Excludes outer page frame layer "0" and checks/removes any residual internal
     overlaps (> 0.01 m^2) and invalid geometries.

Unmapped 2026 roll accounts on M02 (not separate polygons on the Jan 2026 map):
  - 2-6-4 (44.86 ac, Rugan, same deed/date as 2-6): unmapped split combined inside lot 6
    (43.03 ac vs 2.14 + 44.86 = 47.00 ac).
  - 2-7-4 (2.48 ac, Daigle, deed 2025-08-22 same as 2-7-3): unmapped split combined inside
    lot 7-3 (31.39 ac vs 27.52 + 2.48 = 30.00 ac).
  - 2-20-2 (12.3 ac, Perkins Logan, sale 2026-03-27): post-Jan-2026 split out of lot 20
    (20 + P/O 20 = 163.88 + 13.34 = 177.22 ac vs 163.7 + 12.3 = 176.0 ac).
  - 2-23-1-ON (Fred Beem, 0 ac, $0) and 2-23-ON (Michael White, 0 ac, $3,750):
    building/structure-on-leased-land sub-accounts joined as secondary_accounts in clip_merge.
"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G
from extract_sheet import (
    APPROX_EPS_PX,
    BDY_LAYERS,
    MIN_FACE_PX2,
    MIN_HOLE_PX2,
    RASTER_SC,
    _extract_labels,
    _extract_poly_list,
    _extract_segs,
    _in_legend_or_title,
)

SHEET = "M02"
MAP_NUM = "2"
MAP_CODE = "002"

# Exact CAD geometry anchors (PDF points)
MATCH_TOP_A = (682.80, 222.00)
MATCH_TOP_B = (948.24, 227.76)
UPD90_BOT_A = (685.20, 366.96)
UPD90_BOT_B = (947.28, 426.72)
UPD90_DIV_TOP = (838.08, 228.48)
UPD90_DIV_BOT = (804.96, 397.44)

ANNEX_DIV_A = (1390.08, 1240.56)
ANNEX_DIV_B = (1389.36, 1455.60)
ANNEX_HOOK_BOX = (1374.0, 1343.0, 1405.0, 1353.0)

LOT_10_2_1_LEADER_PT = (798.48, 1131.12)
LOT_10_2_1_LEADER_BOX = (795.0, 1128.0, 822.0, 1147.0)

LONDRY_CORRIDOR_PT = (1500.0, 1019.0)


def _line_intersection(p1, p2, p3, p4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        raise RuntimeError("Parallel lines in intersection")
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _near_pt(p, q, tol: float = 0.5) -> bool:
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= tol


def _seg_matches_pair(a, b, p, q, tol: float = 0.5) -> bool:
    return (_near_pt(a, p, tol) and _near_pt(b, q, tol)) or (
        _near_pt(a, q, tol) and _near_pt(b, p, tol)
    )


def _seg_in_box(a, b, box) -> bool:
    x0, y0, x1, y1 = box
    return (
        x0 <= min(a[0], b[0])
        and max(a[0], b[0]) <= x1
        and y0 <= min(a[1], b[1])
        and max(a[1], b[1]) <= y1
    )


def _poly_acres_utm(poly: Polygon, tf: dict) -> float:
    ext_u = [G.pdf_pt_to_utm(px, py, tf) for px, py in poly.exterior.coords]
    hs_u = [[G.pdf_pt_to_utm(px, py, tf) for px, py in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_u, hs_u).area) / 4046.8564224


def _poly_utm_geom(poly: Polygon, tf: dict):
    ext_u = [G.pdf_pt_to_utm(px, py, tf) for px, py in poly.exterior.coords]
    hs_u = [[G.pdf_pt_to_utm(px, py, tf) for px, py in h.coords] for h in poly.interiors]
    return G.clean_polygonal(Polygon(ext_u, hs_u))


def _extract_faces(pg: pymupdf.Page, tf: dict, sc: float = RASTER_SC) -> list[Polygon]:
    W = int(math.ceil(pg.rect.width * sc))
    H = int(math.ceil(pg.rect.height * sc))
    ink = np.zeros((H, W), dtype=np.uint8)

    def draw_seg(a, b):
        cv2.line(
            ink,
            (int(round(a[0] * sc)), int(round(a[1] * sc))),
            (int(round(b[0] * sc)), int(round(b[1] * sc))),
            255,
            2,
        )

    skipped_annex_div = 0
    skipped_hook = 0
    skipped_leader = 0
    skipped_upd90_div = 0

    discont_south = []
    discont_north = []

    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        segs = _extract_segs(d.get("items") or [])
        if not segs:
            continue

        if ly == "DISCONT":
            for a, b in segs:
                if a[0] < 500 or b[0] < 500:
                    continue
                if a[0] > b[0]:
                    a, b = b, a
                # Split Londry Rd dashes into south vs north edge by known CAD centerline offset
                # At any x, south edge is ~6-7 pt greater in y than north edge.
                discont_south.append((a, b))
            continue

        if ly == "0":
            continue

        if ly in BDY_LAYERS or ly.upper().startswith("UPD"):
            for a, b in segs:
                cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                if _in_legend_or_title(cx, cy):
                    continue
                if ly == "UPDATE 2025" and _seg_in_box(a, b, ANNEX_HOOK_BOX):
                    skipped_hook += 1
                    continue
                if ly == "UPDATE 2026" and _seg_in_box(a, b, LOT_10_2_1_LEADER_BOX):
                    skipped_leader += 1
                    continue
                if ly == "UPDATE93" and _seg_matches_pair(a, b, ANNEX_DIV_A, ANNEX_DIV_B, tol=0.5):
                    skipped_annex_div += 1
                    continue
                if ly == "UPDATE90" and _seg_matches_pair(a, b, UPD90_DIV_TOP, UPD90_DIV_BOT, tol=0.5):
                    skipped_upd90_div += 1
                    continue
                draw_seg(a, b)

    # Separate Londry Rd DISCONT dashes into south vs north polylines cleanly by x-grouping
    # Every dash pair at nearly the same x has higher-y = south edge, lower-y = north edge.
    discont_all = sorted(discont_south, key=lambda s: (round(s[0][0] / 5.0), s[0][1]))
    discont_south = []
    discont_north = []
    i = 0
    while i < len(discont_all):
        if i + 1 < len(discont_all) and abs(discont_all[i][0][0] - discont_all[i + 1][0][0]) < 8.0:
            s0, s1 = sorted([discont_all[i], discont_all[i + 1]], key=lambda s: 0.5 * (s[0][1] + s[1][1]))
            discont_north.append(s0)
            discont_south.append(s1)
            i += 2
        else:
            raise RuntimeError(f"Unpaired DISCONT segment at {discont_all[i]}")

    for chain in (discont_north, discont_south):
        chain.sort(key=lambda s: s[0][0])
        prev_b = None
        for a, b in chain:
            if prev_b is not None:
                draw_seg(prev_b, a)
            draw_seg(a, b)
            prev_b = b
    # Cap both ends of discontinued Londry Rd across Stetson Rd and Brown Rd ROW mouths
    draw_seg(discont_north[0][0], discont_south[0][0])
    draw_seg(discont_north[-1][1], discont_south[-1][1])

    # Close dashed MATCH line across top of p/o 5-2-1 and p/o 5-2
    draw_seg(MATCH_TOP_A, MATCH_TOP_B)

    # Exact trimmed UPDATE90 divider between p/o 5-2-1 and p/o 5-2
    div_n = _line_intersection(UPD90_DIV_TOP, UPD90_DIV_BOT, MATCH_TOP_A, MATCH_TOP_B)
    div_s = _line_intersection(UPD90_DIV_TOP, UPD90_DIV_BOT, UPD90_BOT_A, UPD90_BOT_B)
    draw_seg(div_n, div_s)

    print(
        f"Skipped: annex_div={skipped_annex_div}, hook={skipped_hook}, "
        f"leader={skipped_leader}, upd90_div={skipped_upd90_div}; "
        f"DISCONT chains: north={len(discont_north)}, south={len(discont_south)}"
    )
    if skipped_annex_div != 1:
        raise RuntimeError(f"Expected 1 annex divider segment, got {skipped_annex_div}")
    if skipped_upd90_div != 1:
        raise RuntimeError(f"Expected 1 UPDATE90 divider segment, got {skipped_upd90_div}")
    if len(discont_north) != 25 or len(discont_south) != 25:
        raise RuntimeError(
            f"Expected 25 north/south DISCONT dashes, got {len(discont_north)}/{len(discont_south)}"
        )

    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    white = 255 - ink_c
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), connectivity=4)

    polys: list[Polygon] = []
    for cid in range(1, n_cc):
        area = stats[cid, cv2.CC_STAT_AREA]
        if area < MIN_FACE_PX2 or area > 0.35 * W * H:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:
            continue
        m = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        m[1 : bh + 1, 1 : bw + 1] = (cc[y : y + bh, x : x + bw] == cid).astype(np.uint8)
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None or not cnts:
            continue
        hier = hier[0]
        ox, oy = x - 1, y - 1
        for ci, cnt in enumerate(cnts):
            if hier[ci][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX2:
                continue
            ap = cv2.approxPolyDP(cnt, APPROX_EPS_PX, True)
            if len(ap) < 3:
                continue
            ext = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            base = Polygon(ext, holes)
            for poly in _extract_poly_list(base.buffer(0.5 / sc, join_style=2)):
                if _poly_acres_utm(poly, tf) >= 0.02:
                    polys.append(poly)
    return polys


def _clean_internal_overlaps(items: list[dict], tf: dict) -> tuple[list[dict], int, float]:
    """Subtract any residual overlaps between parcels in PDF-pt space (keeping smaller lot intact)."""
    order = sorted(range(len(items)), key=lambda i: items[i]["geom"].area)
    kept_geoms = []
    kept_idx = []
    fixed_pairs = 0
    max_fixed = 0.0
    for idx in order:
        g = G.clean_polygonal(items[idx]["geom"])
        if g is None:
            raise RuntimeError(f"Empty geometry before overlap check: {items[idx]}")
        if kept_geoms:
            tree = STRtree(kept_geoms)
            ov = []
            for h in tree.query(g):
                h = int(h)
                if kept_geoms[h].intersects(g):
                    inter = kept_geoms[h].intersection(g)
                    if inter.area > 0:
                        ov.append(kept_geoms[h])
                        inter_utm = _poly_utm_geom(inter, tf) if isinstance(inter, Polygon) else None
                        if inter_utm is not None and inter_utm.area > 0.01:
                            fixed_pairs += 1
                            max_fixed = max(max_fixed, inter_utm.area)
            if ov:
                g = G.clean_polygonal(g.difference(unary_union(ov)))
        if g is None or g.area <= 0:
            raise RuntimeError(f"Geometry collapsed after overlap removal: {items[idx]}")
        items[idx]["geom"] = g
        kept_geoms.append(g)
        kept_idx.append(idx)
    return items, fixed_pairs, max_fixed


def _check_topology(items: list[dict], tf: dict):
    invalid = 0
    utm_geoms = []
    for it in items:
        g = it["geom"]
        if g is None or g.is_empty or not g.is_valid:
            invalid += 1
        ug = _poly_utm_geom(g, tf)
        if ug is None or ug.is_empty or not ug.is_valid:
            invalid += 1
        utm_geoms.append(ug)
    tree = STRtree(utm_geoms)
    ov_gt_1m2 = 0
    max_ov = 0.0
    for i, g in enumerate(utm_geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_gt_1m2 += 1
                max_ov = max(max_ov, inter.area)
    return invalid, ov_gt_1m2, max_ov


def _ring_coords(ring) -> list[list[float]]:
    pts = [[round(float(x), 2), round(float(y), 2)] for x, y in ring.coords]
    if pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    return pts


def _render_qa(pg: pymupdf.Page, parcels: list[dict], exp_lots: dict, out_png: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        ext = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        holes = [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32) for h in p["rings"][1:]]
        if p["owner_sheet"] != SHEET or p["is_partial"]:
            col = (0, 175, 255)  # orange: partial / cross-sheet p/o
        elif p["lot_canon"] and p["lot_canon"] in exp_lots:
            col = (95, 210, 95)  # green: matched 2026 roll
        elif p["lot_canon"]:
            col = (90, 220, 255)  # yellow: labeled, not in roll
        else:
            col = (110, 110, 240)  # red: unlabeled
        cv2.fillPoly(overlay, [ext], col)
        for hp in holes:
            cv2.fillPoly(overlay, [hp], (255, 255, 255))
        cv2.polylines(img, [ext], True, (150, 50, 0), 1)
        for hp in holes:
            cv2.polylines(img, [hp], True, (150, 50, 0), 1)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"{p['owner_sheet']}:{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["is_partial"]:
            tag = f"p/o {p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNK ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 22, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 165), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cv2.imwrite(out_png, blended)


def main():
    raw_meta = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    tf = raw_meta["transform"]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = exp["lots"]

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]

    polys = _extract_faces(pg, tf)
    lot_labels, other_labels = _extract_labels(pg, MAP_NUM)

    # Suppress 10-2-1 text anchor (sits inside lot 11 across Stetson Rd); re-anchor at leader circle
    filtered_lots = []
    for lbl in lot_labels:
        if lbl["lot_canon"] == "10-2-1":
            continue
        filtered_lots.append(lbl)
    filtered_lots.append({
        "text": "10-2-1",
        "lot_canon": "10-2-1",
        "is_po": False,
        "cx": LOT_10_2_1_LEADER_PT[0],
        "cy": LOT_10_2_1_LEADER_PT[1],
        "size": 12.6,
        "note": "Assigned via UPDATE 2026 leader line (label text sits inside lot 11 across Stetson Rd)",
    })

    all_labels = []
    for lbl in filtered_lots:
        all_labels.append({**lbl, "owner_sheet": SHEET})
    for oth in other_labels:
        if "owner_map" in oth:
            all_labels.append({
                "text": oth["text"],
                "owner_sheet": f"M{int(oth['owner_map']):02d}",
                "lot_canon": oth["lot_canon"],
                "is_po": True,
                "cx": oth["cx"],
                "cy": oth["cy"],
                "note": f"Cross-sheet partial owned by M{int(oth['owner_map']):02d}",
            })
        elif oth["text"] == "10-A":
            all_labels.append({
                "text": "10-A",
                "owner_sheet": SHEET,
                "lot_canon": "10-0A",
                "is_po": False,
                "cx": oth["cx"],
                "cy": oth["cy"],
                "note": "Map label '10-A' normalized to 2026 roll lot '10-0A' (002-010-00A)",
            })
        else:
            raise RuntimeError(f"Unexpected other_label: {oth}")

    tree = STRtree(polys)
    hits = {i: [] for i in range(len(polys))}
    for lbl in all_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if polys[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Unmatched label after fixes: {lbl}")
        hits[min(cands, key=lambda i: polys[i].area)].append(lbl)

    items = []
    dropped = []
    londry_pt = Point(*LONDRY_CORRIDOR_PT)
    for i, poly in enumerate(polys):
        lls = hits[i]
        if len(lls) > 1:
            raise RuntimeError(f"Unexpected multi-label polygon #{i}: {lls}")
        if not lls:
            if poly.contains(londry_pt):
                ac = _poly_acres_utm(poly, tf)
                dropped.append(f"discontinued Londry Rd corridor ({ac:.3f} ac)")
                continue
            rp = poly.representative_point()
            raise RuntimeError(f"Unexpected unlabeled polygon #{i} at ({rp.x:.1f}, {rp.y:.1f}), {_poly_acres_utm(poly, tf):.3f} ac")

        lbl = lls[0]
        osh = lbl["owner_sheet"]
        lc = lbl["lot_canon"]
        lr = lbl["text"]
        is_po = bool(lbl.get("is_po", False))
        note = lbl.get("note", "")

        if osh == SHEET and lc == "5A":
            lc = "5-A"
            note = "Map label '5A' normalized to 2026 roll lot '5-A' (002-005-A)"
        elif osh == "M05" and lc == "2" and is_po:
            # Geometrically overlaps M05's '2-A' UPDATE93 south continuation by 16.83 ac
            # and sits 101 m away from M05's 4.72 ac lot '2' (5.0 ac roll).
            lc = "2-A"
            note = "Cross-sheet partial labeled 'p/o 5-2' on M02; continues M05 lot '2-A' (UPDATE93)"
        elif osh == SHEET and lc == "23-1":
            note = "Includes 22.2 ac western annex tied by UPDATE 2025 hook arrow"
        elif osh == SHEET and lc == "20" and is_po:
            note = "Detached north part labeled 'P/O 20' on Jan 2026 map (2-20-2 sold 2026-03-27 post-revision)"

        items.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lr,
            "is_partial": is_po,
            "note": note,
            "geom": poly,
        })

    items, fixed_ov, max_fixed = _clean_internal_overlaps(items, tf)
    invalid, ov_gt_1m2, max_ov = _check_topology(items, tf)
    if invalid != 0 or ov_gt_1m2 != 0:
        raise RuntimeError(f"Topology failure: invalid={invalid}, overlaps>1m2={ov_gt_1m2} (max={max_ov:.2f} m2)")

    parcels = []
    for it in items:
        poly_list = _extract_poly_list(it["geom"])
        for part_i, poly in enumerate(poly_list):
            rings = [_ring_coords(poly.exterior)] + [_ring_coords(h) for h in poly.interiors]
            ac = round(_poly_acres_utm(poly, tf), 3)
            note = it["note"]
            if len(poly_list) > 1:
                note = f"{note}; part {part_i + 1}/{len(poly_list)}".strip("; ")
            parcels.append({
                "owner_sheet": it["owner_sheet"],
                "lot_canon": it["lot_canon"],
                "lot_raw": it["lot_raw"],
                "map_acres": None,
                "calc_acres_utm": ac,
                "is_partial": it["is_partial"],
                "note": note,
                "rings": rings,
            })

    parcels.sort(key=lambda p: (p["owner_sheet"], p["lot_canon"] or "ZZZ", -p["calc_acres_utm"]))

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(pg, parcels, exp_lots, out_png)

    # Diagnostics
    m02_lots_area = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            m02_lots_area[p["lot_canon"]] = m02_lots_area.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]

    matched = sorted(set(m02_lots_area.keys()) & set(exp_lots.keys()))
    missing = sorted(set(exp_lots.keys()) - set(m02_lots_area.keys()))
    extra = sorted(set(m02_lots_area.keys()) - set(exp_lots.keys()))

    print(f"Wrote {out_json} ({len(parcels)} parcels)")
    print(f"Wrote {out_png}")
    print(f"Dropped: {dropped}")
    print(f"Residual overlaps cleaned: {fixed_ov} pairs (max={max_fixed:.2f} m2)")
    print(f"Topology check: invalid={invalid}, overlaps>1m2={ov_gt_1m2} (max={max_ov:.2f} m2)")
    print(f"Matched 2026 roll lots: {len(matched)}/{len(exp_lots)}")
    print(f"Missing 2026 roll lots ({len(missing)}): {missing}")
    print(f"Extra M02-owned lots not in roll ({len(extra)}): {extra}")

    cross = [p for p in parcels if p["owner_sheet"] != SHEET]
    print(f"Cross-sheet p/o partials ({len(cross)}):")
    for p in cross:
        print(f"  {p['owner_sheet']}-{p['lot_canon']} ({p['lot_raw']}): {p['calc_acres_utm']:.3f} ac")

    same_po = [p for p in parcels if p["owner_sheet"] == SHEET and p["is_partial"]]
    if same_po:
        print(f"Same-sheet partials ({len(same_po)}):")
        for p in same_po:
            print(f"  {p['owner_sheet']}-{p['lot_canon']} ({p['lot_raw']}): {p['calc_acres_utm']:.3f} ac")

    print("\nArea-ratio outliers (summed per M02 lot, <0.67 or >1.50):")
    for lc in matched:
        recs = [r for r in exp_lots[lc] if not r.get("is_sub_acct")]
        tac = sum(r["taxacres"] for r in recs if r.get("taxacres"))
        if tac > 0:
            calc = m02_lots_area[lc]
            ratio = calc / tac
            if ratio < 0.67 or ratio > 1.50:
                print(f"  {lc:8s} calc={calc:7.3f} tax={tac:7.3f} ratio={ratio:.3f}")

    print("\nAll M02 lots with |ratio-1| > 0.15:")
    for lc in matched:
        recs = [r for r in exp_lots[lc] if not r.get("is_sub_acct")]
        tac = sum(r["taxacres"] for r in recs if r.get("taxacres"))
        if tac > 0:
            calc = m02_lots_area[lc]
            ratio = calc / tac
            if ratio < 0.85 or ratio > 1.18:
                print(f"  {lc:8s} calc={calc:7.3f} tax={tac:7.3f} ratio={ratio:.3f}")


if __name__ == "__main__":
    main()
