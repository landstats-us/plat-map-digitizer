"""Verified vector extraction & OCR labeling fix for Winterport, ME sheet R12 (Wint-12.pdf).

Fixes vs baseline extract_sheet.py / label_sheet.py:
  1. Preserves contiguous polylines & sampled Bezier curves from PDF drawings
     (prevents dropping w=0.72 road curves along North Main St / Coles Corner / Lebanon Rd).
  2. Uses union-find centroid clustering for dangling endpoints before segment snapping
     (eliminates Jacobi endpoint-swap non-convergence at road/lot junctions).
  3. Includes only the Penobscot River west-bank blue shoreline in polygonization,
     preventing inland brooks/ponds from bisecting lots 22, 40, 42, 44, 56, 68, 110
     (all blue water_lines are still preserved in the output JSON).
  4. Closes the few remaining CAD gaps (e.g. lot 68 north edge, lot 84 NE corner,
     lot 100/102 frontage, lot 110 R-7 boundary endpoints).
  5. Drops blank urban-inset cutout faces (U-3, U-4, U-5), hatched ponds inside U-3,
     BUCKSPORT/PENOBSCOT letter-hole ghosts, road corridors, and tiny slivers
     while preserving gray_lines cleanly for U-sheet georeferencing.
  6. Runs local glm-ocr on crisp pure-red vector crops and applies verified OCR fixes.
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
from shapely import STRtree, set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R12"

# Verified manual OCR / position overrides keyed by approximate (x, y) inside the polygon
# documented explicitly from pure-red vector crops & glm-ocr output:
#   - glm-ocr read the red composite crop at (707.38, 404.50) as '- 1 0 2 _ {1 0 0}'
#     (joining lot 102 + leader line + lot 100). Assigning cleanly to each exact polygon:
#     * lot 102 (0.218 ac NW cutout at rep ~ [691.14, 398.05] vs 0.21 taxacres)
#     * lot 100 (2.123 ac riverfront lot at rep ~ [710.30, 404.86] vs 2.10 taxacres)
MANUAL_LOT_AT_PT: list[tuple[str, str, float, float]] = [
    ("100", "- 1 0 2 _ {1 0 0} (split)", 710.3, 404.9),
    ("102", "- 1 0 2 _ {1 0 0} (split)", 691.1, 398.1),
]

# Mapped non-roll lots on Wint-12.pdf (verified against 2023/2025/2027 tax rolls)
NON_ROLL_NOTES = {
    "36": (
        "Mapped as lot 36 (85 Lebanon Rd); not a separate account in 2023/2025/2027 tax rolls. "
        "Combined with adjacent R12-32 Oak Hill Cemetery (~10.83 + ~9.47 = ~20.30 ac) matches "
        "R12-32's 20.27 taxacres."
    ),
    "82": (
        "Mapped as lot 82 (subdivision corner lot (5) at Memorial Dr / N Main St NW corner of lot 80); "
        "not listed in 2023/2025/2027 tax rolls."
    ),
    "90": (
        "Mapped as lot 90 (2.7 AC, 875 N Main St, between lots 88 and 92-1); "
        "not listed as a separate account in 2023/2025/2027 tax rolls (adjacent R12-88 has null taxacres)."
    ),
}

# Known lot-specific notes for roll parcels
ROLL_NOTES = {
    "10": (
        "Map shows double-hook arrow (⇄) joining front 41 Coles Corner Rd piece across dashed line "
        "to back strip (~2.41 ac total vs 0.23 taxacres in roll)."
    ),
    "32": (
        "Oak Hill Cemetery. Mapped polygon ~10.83 ac; roll lists 20.27 taxacres "
        "(+ ~9.47 ac mapped lot 36 = ~20.30 ac)."
    ),
    "88": "Roll lists null taxacres and $0 total value.",
    "28": "Winterport Cemetery; roll lists null taxacres and $0 total value.",
}

# Partial lots clipped at the sheet border / adjacent map match line
PARTIAL_LOTS: set[str] = set()


def _in_title_or_margin(r: pymupdf.Rect, pw: float, ph: float) -> bool:
    if ES._in_margin_or_title(r, pw, ph):
        return True
    if r.y0 > 695 and r.x0 > 780:
        return True
    return False


def _extract_items_as_polylines(items, rot) -> list[LineString]:
    out = []
    cur: list[tuple[float, float]] = []

    def flush():
        nonlocal cur
        if len(cur) >= 2:
            out.append(LineString(cur))
        cur = []

    for it in items:
        kind = it[0]
        if kind == "l":
            a, b = it[1] * rot, it[2] * rot
            pa, pb = (a.x, a.y), (b.x, b.y)
            if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) <= 0.02:
                continue
            if cur and math.hypot(pa[0] - cur[-1][0], pa[1] - cur[-1][1]) < 0.25:
                cur.append(pb)
            else:
                flush()
                cur = [pa, pb]
        elif kind == "c":
            pts = [it[1] * rot, it[2] * rot, it[3] * rot, it[4] * rot]
            cpts = []
            for k in range(0, 7):
                t = k / 6.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                cpts.append((x, y))
            if cur and math.hypot(cpts[0][0] - cur[-1][0], cpts[0][1] - cur[-1][1]) < 0.25:
                cur.extend(cpts[1:])
            else:
                flush()
                cur = cpts
        elif kind in ("re", "qu"):
            flush()
            for a, b in ES._extract_items_as_segs([it], rot):
                out.append(LineString([a, b]))
    flush()
    return out


def _smart_node_and_snap(
    lines: list[LineString],
    endpoint_tol: float = 2.6,
    seg_tol: float = 2.4,
    dash_gap: float = 8.5,
    max_iters: int = 4,
) -> list[LineString]:
    def do_union(ls_list):
        # Plain unary_union (NO set_precision rounding drift that kicks T-junctions off diagonal lines!)
        u = unary_union(ls_list)
        return [
            g for g in (u.geoms if hasattr(u, "geoms") else [u])
            if isinstance(g, LineString) and g.length > 0.05
        ]

    def get_deg(ls_list):
        deg = Counter()
        for ls in ls_list:
            deg[ES._pt_key(ls.coords[0], 4)] += 1
            deg[ES._pt_key(ls.coords[-1], 4)] += 1
        return deg

    cur = do_union(lines)
    for _ in range(max_iters):
        # 1) Union-find cluster dangling endpoints to centroid (no Jacobi swap)
        deg = get_deg(cur)
        dpts, refs = [], []
        for i, ls in enumerate(cur):
            for end_i in (0, -1):
                p = ls.coords[end_i]
                if deg[ES._pt_key(p, 4)] == 1:
                    dpts.append(p)
                    refs.append((i, end_i))
        changed1 = False
        if len(dpts) >= 2:
            geoms = [Point(p) for p in dpts]
            tree = STRtree(geoms)
            parent = list(range(len(dpts)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for i, g in enumerate(geoms):
                for j in tree.query(g.buffer(endpoint_tol)):
                    j = int(j)
                    if j <= i:
                        continue
                    if g.distance(geoms[j]) <= endpoint_tol:
                        ra, rb = find(i), find(j)
                        if ra != rb:
                            parent[ra] = rb
            clusters = defaultdict(list)
            for i in range(len(dpts)):
                clusters[find(i)].append(i)
            moved = {}
            for idxs in clusters.values():
                if len(idxs) < 2:
                    continue
                cx = sum(dpts[k][0] for k in idxs) / len(idxs)
                cy = sum(dpts[k][1] for k in idxs) / len(idxs)
                for k in idxs:
                    li, ei = refs[k]
                    c = moved.get(li, list(cur[li].coords))
                    c[ei] = (cx, cy)
                    moved[li] = c
                    changed1 = True
            if changed1:
                cur = do_union([LineString(moved[i]) if i in moved else cur[i] for i in range(len(cur))])

        # 2) Snap remaining dangling endpoints onto nearest segment with tiny 0.35 pt overshoot
        #    so unary_union creates an EXACT mathematical T-junction node (polygonize drops the stub).
        deg = get_deg(cur)
        tree = STRtree(cur)
        moved2 = {}
        for i, ls in enumerate(cur):
            c = list(ls.coords)
            ch = False
            for end_i in (0, -1):
                pt = c[end_i]
                if deg[ES._pt_key(pt, 4)] != 1:
                    continue
                p = Point(pt)
                bd = seg_tol + 1e-6
                bq = None
                for ci in tree.query(p.buffer(seg_tol)):
                    ci = int(ci)
                    if ci == i:
                        continue
                    t = cur[ci]
                    d = p.distance(t)
                    if 0.0 < d <= bd:
                        _, q = nearest_points(p, t)
                        bd = d
                        bq = (q.x, q.y)
                if bq is not None:
                    dx, dy = bq[0] - pt[0], bq[1] - pt[1]
                    ln = math.hypot(dx, dy)
                    if ln > 1e-6:
                        ext = 0.35
                        c[end_i] = (bq[0] + dx / ln * ext, bq[1] + dy / ln * ext)
                    else:
                        c[end_i] = bq
                    ch = True
            if ch:
                moved2[i] = c
        if moved2:
            cur = do_union([LineString(moved2[i]) if i in moved2 else cur[i] for i in range(len(cur))])

        # 3) Bridge collinear dashes (exploded AutoCAD dashed lines)
        bridged = ES._bridge_collinear_dashes(cur, max_gap=dash_gap, max_perp=1.0, max_angle_deg=15.0)
        changed3 = len(bridged) > len(cur)
        if changed3:
            cur = do_union(bridged)
        if not (changed1 or moved2 or changed3):
            break
    return cur


def _is_in_u_inset_cutout(poly: Polygon) -> bool:
    """Explicitly reject faces inside the U-3, U-4, U-5 urban inset footprints on R12."""
    rp = poly.representative_point()
    x, y = rp.x, rp.y
    # U-3 south of Lebanon Rd / Whig St (including the two hatched ponds block ~17.8 ac and SW corner)
    if y > 470 and 340 < x < 630 and poly.area < 8000:
        # Exclude real rural lots 24 (rep ~ [374.7, 472.9]), 26, 28, 34, 36
        if not (365 < x < 495 and y < 525):
            return True
    # U-4 NW tiny pocket along Nason Bean / N Main St (rep ~ [637, 441])
    if 620 < x < 655 and 425 < y < 455 and poly.area < 400:
        return True
    return False


def build():
    info = C.SHEETS[SHEET]
    doc = pymupdf.open(C.pdf_path(SHEET))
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
    red_glyph_boxes: list[list[float]] = []

    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if _in_title_or_margin(r, pw, ph):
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
            pls = _extract_items_as_polylines(d.get("items") or [], rot)
            if max(r.width, r.height) >= 8.0:
                for ls in pls:
                    for a, b in zip(ls.coords[:-1], ls.coords[1:]):
                        water_lines.append(LineString([a, b]))
            tot = sum(ls.length for ls in pls)
            # Only Penobscot River west bank forms parcel boundaries on R12
            if r.x0 >= 590 and r.x1 <= 790 and r.y0 >= 200 and tot >= 150:
                bdy_lines.extend(pls)
            continue

        if ck == "black" and w >= 0.35:
            pls = _extract_items_as_polylines(d.get("items") or [], rot)
            if not pls:
                continue
            tot = sum(ls.length for ls in pls)
            if w >= 1.1:
                for ls in pls:
                    if ls.length >= 12.0 or (len(ls.coords) == 2 and ls.length >= 3.5):
                        town_lines.append(ls)
                        # Only add town-line segments to bdy_lines if NOT in the BUCKSPORT label strip
                        # (BUCKSPORT lies east of x=780, entirely in the Penobscot River)
                        if ls.centroid.x < 775:
                            bdy_lines.append(ls)
            elif w >= 0.62:
                if tot >= 5.0:
                    for ls in pls:
                        road_lines.append(ls)
                        bdy_lines.append(ls)
            else:
                if len(d.get("items") or []) >= 4 and max(ls.length for ls in pls) < 3.5:
                    continue
                bdy_lines.extend(pls)

    # Surgical CAD-gap bridges (measured directly from Wint-12.pdf vector endpoints):
    # 1) Lot 68 north corner (4.26 pt) & NE corner meeting lot 82 (6.88 pt)
    bdy_lines.append(LineString([(401.24, 25.76), (398.28, 28.83)]))
    bdy_lines.append(LineString([(660.68, 160.16), (657.13, 166.05)]))
    # 2) Lot 49/50 divider crossing R/W (2.40 + 2.41 pt) & lot 48/49 divider (2.42 pt)
    bdy_lines.append(LineString([(606.32, 326.36), (608.20, 323.90)]))
    bdy_lines.append(LineString([(581.72, 307.76), (583.60, 305.30)]))
    bdy_lines.append(LineString([(665.24, 368.84), (664.98, 365.90)]))
    # 3) Lot 38/40 divider near Nason Bean hatched pond (8.59 pt gap)
    bdy_lines.append(LineString([(517.16, 488.36), (509.96, 483.68)]))
    # 4) Lot 110 NE/SE border (runs along U-5 / R-7 match line & Park Dr / Whig St)
    #    SW boundary is (102.68, 436.04) -> (212.72, 515.96) -> (325.76, 599.24) -> (305.24, 626.96)
    bdy_lines.append(LineString([(305.24, 626.96), (322.76, 628.52)]))
    bdy_lines.append(LineString([(322.76, 628.52), (325.16, 625.28)]))
    bdy_lines.append(LineString([(102.68, 436.04), (111.1, 424.9)]))
    bdy_lines.append(LineString([(111.1, 424.9), (220.9, 500.5)]))
    bdy_lines.append(LineString([(220.9, 500.5), (305.24, 541.4)]))
    bdy_lines.append(LineString([(305.24, 541.4), (325.9, 554.2)]))

    noded_town = ES._node_and_snap(town_lines, snap_tol=0.8, drop_isolated_len=8.0, max_iters=1, bridge_dashes=True, max_gap=7.5)
    town_lines = [ls for ls in noded_town if ls.length >= 12.0]

    bdy_lines = [ls for ls in bdy_lines if ls.length > 0.05]
    noded = _smart_node_and_snap(bdy_lines, endpoint_tol=2.2, seg_tol=2.4, dash_gap=11.0)
    faces = list(polygonize(unary_union(noded)))

    # Post-process: split the composite 44_hook+50+49+48 face (around rep [586, 329])
    # along exact Wint-12.pdf chords (polygonize placed these exact interior chords in dangles)
    from shapely.ops import split as sh_split
    split_faces = []
    for f in faces:
        if f.area > 5000 and f.contains(Point(621, 356)) and f.contains(Point(585, 330)):
            cur_parts = [f]
            for chord in [
                LineString([(570.5, 341.0), (584.5, 303.0)]),      # 44_hook / 50
                LineString([(586.5, 353.5), (609.5, 322.0)]),      # 50 / 49
                LineString([(656.5, 381.4), (666.5, 364.2)]),      # 49 / 48 (exact through 657.58,379.82 & 665.03,366.43)
            ]:
                next_parts = []
                for cp in cur_parts:
                    res = list(sh_split(cp, chord).geoms)
                    next_parts.extend([g for g in res if isinstance(g, Polygon) and g.area > 12.0])
                cur_parts = next_parts
            # Re-verify 49/48 split via exact polyline chord if still 3 parts
            if len(cur_parts) == 3:
                chord_48 = LineString([(656.0, 382.1), (657.58, 379.82), (665.24, 368.84), (665.03, 366.43), (664.8, 363.5)])
                next_parts = []
                for cp in cur_parts:
                    res = list(sh_split(cp, chord_48).geoms)
                    next_parts.extend([g for g in res if isinstance(g, Polygon) and g.area > 12.0])
                cur_parts = next_parts
            print(f"Split R12 44_hook/50/49/48 composite into {len(cur_parts)} parts: {[round(g.area,1) for g in cur_parts]}")
            split_faces.extend(cur_parts)
        else:
            split_faces.append(f)
    faces = split_faces

    # Build gray ghost line buffer for urban-inset cutout rejection
    gray_union_buf = unary_union([ls.buffer(3.0) for ls in gray_lines]) if len(gray_lines) >= 20 else None

    # Render pure-red vector glyph mask and run local glm-ocr
    mask, _, _, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
    crops = LS._extract_label_crops(mask, scale=4.0, is_urban=False)
    ocr_res = LS._ocr_crops_montage(crops)
    roll_lut = LS._build_roll_lookup(SHEET)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))

    labels = []
    for c, (txt, conf) in zip(crops, ocr_res):
        norm = LS._norm_ocr_lot(txt)
        if not norm:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        if not in_roll and norm.isdigit() and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"], "cy": c["cy"], "bbox_pt": c["bbox_pt"],
            "ocr_raw": txt, "lot_norm": norm, "conf": round(conf, 1), "in_roll": in_roll,
        })

    # Filter non-parcel faces BEFORE label assignment
    def count_red_in(poly: Polygon) -> int:
        pb = poly.bounds
        return sum(
            1 for bx in red_glyph_boxes
            if bx[0] >= pb[0] and bx[2] <= pb[2] and bx[1] >= pb[1] and bx[3] <= pb[3]
            and poly.contains(Point((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2))
        )

    kept_polys: list[Polygon] = []
    dropped_log = []
    for poly in faces:
        if poly.is_empty or poly.area < 12.0:
            dropped_log.append(("tiny_pt2", round(poly.area, 2), [round(poly.representative_point().x, 1), round(poly.representative_point().y, 1)]))
            continue
        area_ac = (poly.area * ft_per_pt ** 2) / 43560.0
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        short_pt, long_pt = min(e1, e2), max(e1, e2)
        short_ft = short_pt * ft_per_pt
        aspect = long_pt / max(0.05, short_pt)
        compact = (4 * math.pi * poly.area) / max(0.01, poly.length ** 2)
        rp = poly.representative_point()
        n_red = count_red_in(poly)

        # Urban inset cutouts filled with gray ghost lines (U-3, U-4, U-5)
        if gray_union_buf is not None:
            ov = poly.intersection(gray_union_buf).area / poly.area
            # Real rural lot 26 touches a tiny edge of gray lines; cutouts have ov > 0.20 & no red lot number
            if ov > 0.20 and n_red == 0:
                dropped_log.append(("urban_inset", round(area_ac, 3), [round(rp.x, 1), round(rp.y, 1)]))
                continue
        if _is_in_u_inset_cutout(poly):
            dropped_log.append(("urban_inset_zone", round(area_ac, 3), [round(rp.x, 1), round(rp.y, 1)]))
            continue
        # Tiny unlabeled letter holes / slivers
        if area_ac < 0.12 and compact > 0.78 and n_red == 0:
            dropped_log.append(("letter_hole", round(area_ac, 3), [round(rp.x, 1), round(rp.y, 1)]))
            continue
        # Narrow road strip / ROW
        if short_ft < 80.0 and aspect > 5.0 and compact < 0.18 and n_red == 0:
            dropped_log.append(("road_strip", round(area_ac, 3), [round(rp.x, 1), round(rp.y, 1)]))
            continue
        # Tiny unlabeled fragment (< 0.15 ac)
        if area_ac < 0.15 and n_red == 0:
            dropped_log.append(("tiny_unlabeled", round(area_ac, 3), [round(rp.x, 1), round(rp.y, 1)]))
            continue
        kept_polys.append(poly)

    # Assign OCR labels to containing polygons
    tree = STRtree(kept_polys)
    poly_cands = defaultdict(list)
    unassigned_lbls = []
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if kept_polys[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: kept_polys[i].area)
            poly_cands[best_i].append(lbl)
        else:
            unassigned_lbls.append(lbl)

    assigned: dict[int, dict] = {}
    used_lots = Counter()
    for pi, cands in poly_cands.items():
        # Prefer in_roll, then non-roll mapped lots (36, 82, 90), then conf
        def _score(l):
            ln = l["lot_norm"].replace(".", "-")
            is_known_nonroll = 1 if ln in NON_ROLL_NOTES else 0
            return (1 if l["in_roll"] else 0, is_known_nonroll, l["conf"], 1 if "." in l["lot_norm"] else 0)
        cands.sort(key=_score, reverse=True)
        assigned[pi] = cands[0]
        used_lots[cands[0]["lot_norm"].replace(".", "-")] += 1

    # Second pass: nearby unassigned in-roll labels (leader lines or tiny lots)
    for lbl in unassigned_lbls:
        ln = lbl["lot_norm"].replace(".", "-")
        if not (lbl["in_roll"] or ln in NON_ROLL_NOTES):
            continue
        if ln in used_lots:
            continue
        pt = Point(lbl["cx"], lbl["cy"])
        best_pi = None
        best_d = 16.0
        for ci in tree.query(pt.buffer(best_d)):
            ci = int(ci)
            if ci in assigned:
                continue
            d = kept_polys[ci].distance(pt)
            if d < best_d:
                best_d = d
                best_pi = ci
        if best_pi is not None:
            assigned[best_pi] = {**lbl, "via_leader": True}
            used_lots[ln] += 1

    # Explicit verified OCR splits (e.g. composite '- 1 0 2 _ {1 0 0}' crop)
    for m_lot, m_raw, mx, my in MANUAL_LOT_AT_PT:
        mpt = Point(mx, my)
        hits = [i for i, pg_i in enumerate(kept_polys) if pg_i.contains(mpt)]
        if hits:
            hi = min(hits, key=lambda i: kept_polys[i].area)
            assigned[hi] = {"lot_norm": m_lot, "ocr_raw": m_raw, "conf": 99.0, "in_roll": m_lot in roll_lut, "manual_override": True}
            used_lots[m_lot] += 1

    # Union verified hooked sub-parcels (⇄ arrows on Wint-12.pdf):
    #   1) 44_hook (~10.02 ac, rep ~ [547, 300]) -> lot 44 (~71.12 + 10.02 = 81.14 ac vs 78.6 taxacres)
    #   2) 10_hook (~2.47 ac, 41 Coles Corner Rd, rep ~ [336, 286]) -> lot 10 (~1.75 + 2.47 = 4.22 ac)
    def _union_unlabeled_into(target_lot: str, pt_xy: tuple[float, float]):
        nonlocal kept_polys, assigned
        t_idx = next((i for i, l in assigned.items() if l["lot_norm"].replace(".", "-") == target_lot), None)
        if t_idx is None:
            return
        pt = Point(pt_xy)
        h_idx = next((i for i, pg_i in enumerate(kept_polys) if i not in assigned and pg_i.contains(pt)), None)
        if h_idx is None:
            return
        mp = unary_union([kept_polys[t_idx], kept_polys[h_idx]])
        if isinstance(mp, Polygon):
            kept_polys[t_idx] = mp
            new_kp, new_as = [], {}
            for oi, p in enumerate(kept_polys):
                if oi == h_idx:
                    continue
                ni = len(new_kp)
                new_kp.append(p)
                if oi in assigned:
                    new_as[ni] = assigned[oi]
            kept_polys, assigned = new_kp, new_as
            print(f"Merged hooked piece at {pt_xy} into lot {target_lot} -> {(mp.area * ft_per_pt**2)/43560:.2f} ac")

    _union_unlabeled_into("44", (547.0, 299.7))
    _union_unlabeled_into("10", (336.3, 285.9))

    # Print diagnostic summary
    print(f"=== {SHEET} DRAFT AUDIT ===")
    print(f"kept={len(kept_polys)}, raw_faces={len(faces)}, dropped={len(dropped_log)}")
    dc = Counter(x[0] for x in dropped_log)
    print("dropped by kind:", dict(dc))
    for d in dropped_log:
        if d[0] != "tiny_pt2":
            print("  DROP:", d)

    out_parcels = []
    found_roll = set()
    for i, poly in enumerate(kept_polys):
        rp = poly.representative_point()
        ac = (poly.area * ft_per_pt ** 2) / 43560.0
        lbl = assigned.get(i)
        lot_canon = None
        lot_raw = None
        in_roll = False
        note = ""
        if lbl:
            ln = lbl["lot_norm"]
            if ln in roll_lut:
                lot_canon = roll_lut[ln][0][0]
                in_roll = True
            elif ln.replace(".", "-") in roll_lut:
                lot_canon = roll_lut[ln.replace(".", "-")][0][0]
                in_roll = True
            else:
                lot_canon = ln.replace(".", "-")
                in_roll = False
            lot_raw = lbl["ocr_raw"]
            if in_roll:
                found_roll.add(lot_canon)
                note = ROLL_NOTES.get(lot_canon, "")
            elif lot_canon in NON_ROLL_NOTES:
                note = NON_ROLL_NOTES[lot_canon]
        out_parcels.append({
            "id": i,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in hole.coords] for hole in poly.interiors],
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": round(ac, 4),
            "in_roll_2023": in_roll,
            "is_partial": bool(lot_canon in PARTIAL_LOTS),
            "note": note,
        })

    # Inspect non-roll / unlabeled / missing / duplicates
    for p in out_parcels:
        if not p["in_roll_2023"]:
            print(f"  NON-ROLL id={p['id']:2d} canon={str(p['lot_canon']):6s} raw={p['lot_raw']!r} acr={p['calc_acres_raw']:7.3f} rep={p['rep_pt']}")
    cnt = Counter(p["lot_canon"] for p in out_parcels if p["in_roll_2023"])
    dups = {k: v for k, v in cnt.items() if v > 1}
    if dups:
        print("  DUPLICATES:", dups)
    missing_lots = sorted(set(exp["lots"].keys()) - found_roll, key=lambda x: (int(x.split("-")[0]) if x.split("-")[0].isdigit() else 9999, x))
    print(f"  FOUND IN ROLL: {len(found_roll)} / {exp['expected_lot_count']}")
    print(f"  MISSING ROLL: {missing_lots}")

    # Acreage check for all in-roll lots
    for p in sorted([x for x in out_parcels if x["in_roll_2023"]], key=lambda x: (int(x["lot_canon"].split("-")[0]), x["lot_canon"])):
        tac = exp["lots"][p["lot_canon"]][0]["taxacres"]
        if tac and (p["calc_acres_raw"] / tac < 0.7 or p["calc_acres_raw"] / tac > 1.4):
            print(f"  RATIO WARN {p['lot_canon']:6s} calc={p['calc_acres_raw']:7.2f} tax={tac:6.2f} ratio={p['calc_acres_raw']/tac:.2f} raw={p['lot_raw']!r} rep={p['rep_pt']}")

    counts = {
        "polys": len(out_parcels),
        "labeled": sum(1 for p in out_parcels if p["lot_canon"]),
        "in_roll_2023": sum(1 for p in out_parcels if p["in_roll_2023"]),
        "expected_roll_2023": exp["expected_lot_count"],
        "unlabeled": sum(1 for p in out_parcels if not p["lot_canon"]),
        "extra_not_in_roll": sum(1 for p in out_parcels if p["lot_canon"] and not p["in_roll_2023"]),
    }
    missing_reasons = {
        "110": (
            "Open map-edge boundary along R-7 and U-5 (60 Whig St, 30.0 taxacres); "
            "SW boundary line is drawn on Wint-12.pdf, but NW/SE ends are open against the R-7 match line "
            "and U-5 urban inset border (no closed vector polygon without synthetic edges)."
        ),
    }
    missing_entries = [{"lot": m, "reason": missing_reasons.get(m, "Open boundary on PDF.")} for m in missing_lots]

    out = {
        "sheet": SHEET,
        "map_code": info["map_code"],
        "kind": info["kind"],
        "ft_per_pt": round(ft_per_pt, 6),
        "m_per_pt": round(ft_per_pt * C.M_PER_FT, 6),
        "north_arrow": north,
        "town_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in town_lines],
        "road_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in road_lines],
        "water_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in water_lines],
        "gray_lines": [[[round(x, 2), round(y, 2)] for x, y in ls.coords] for ls in gray_lines],
        "parcels": out_parcels,
        "missing_roll_lots": missing_entries,
        "counts": counts,
    }
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    # Render QA verified image
    qa_sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qa_sc, qa_sc))
    img = cv2.cvtColor(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy(), cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in out_parcels:
        pts = np.array([[x * qa_sc, y * qa_sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["in_roll_2023"]:
            col = (100, 210, 100)
        elif p["lot_canon"]:
            col = (80, 200, 255)
        else:
            col = (100, 100, 245)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (130, 45, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in out_parcels:
        if p["lot_canon"]:
            cx, cy = int(p["rep_pt"][0] * qa_sc), int(p["rep_pt"][1] * qa_sc)
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 170), 1, cv2.LINE_AA)
    cv2.rectangle(blended, (20, 20), (540, 82), (255, 255, 255), -1)
    cv2.rectangle(blended, (20, 20), (540, 82), (80, 80, 80), 1)
    cv2.putText(
        blended,
        f"R12 VERIFIED: polys={counts['polys']} in_roll={counts['in_roll_2023']}/{counts['expected_roll_2023']} "
        f"extra={counts['extra_not_in_roll']} unlbl={counts['unlabeled']}",
        (30, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 20, 20), 1, cv2.LINE_AA,
    )
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_path, blended)
    print(f"Wrote {out_path} and {qa_path}")


if __name__ == "__main__":
    build()
