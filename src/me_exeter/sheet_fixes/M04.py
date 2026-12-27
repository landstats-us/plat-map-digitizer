"""Build verified CAD-vector parcel polygons for Exeter, ME Map 4 (M04, 2026).

Uses exact Plisga & Day CAD linework with Shapely polygonize (no raster stair-stepping):
  - Includes PARCEL, PARCELS, BOUND, MATCH, ROW, 0, and all UPDATE* layers.
  - Excludes MAPTXT, PID, EASEMENT, and the 5 continuity-hook arrows accidentally drafted
    on UPDATE* layers (at 31-1, 13-1/13-2, and 7/7-3).
  - Selectively includes TAXSTRM only where it forms an actual parcel boundary:
      * chain west of 34-7 clipped at the UPDATE 2013 south line (y <= 161.76)
      * main river chain east of Matteson Rd separating lot 42 from 17/15/9
      * north and south banks of the double-line river near lot 9 (dropping the 0.83 ac
        river-bed sliver between them, while keeping the 6.42 ac south-bank lobe hooked
        to lot 42)
    Excludes the flowage TAXSTRM across lots 30 and 29, the stream loops across lot 34,
    and the tiny pond loop inside lot 15.
  - Splits raw multi-label lot 26/27 along the exact centerline of the DISCONT double-dashed
    road line from Chamberlain Meeting House Rd to Old County Rd.
  - Closes exact CAD endpoint gaps:
      * East MATCH line for lot 42: (1960.80, 100.32) -> (1955.04, 650.16)
      * 21/21-1/21-2 north extensions (~3.6 pt) up to Old County Rd north PARCEL line
      * 13-1/13-2 UPDATE 2013 line (~3.0 pt) east to the EASEMENT-centerline PARCEL line
      * 13/13-2 NW corner (~2.9 pt) snap to PARCEL line
      * 22/23 SE corner (~0.6 pt) snap to south PARCEL line
      * 35 SW corner (~5.3 pt) extend west to Matteson Rd east ROW line
      * 34-7/TAXSTRM, 17/15/9/TAXSTRM tiny sub-pt endpoint snaps
  - Unions continuity-hook-linked same-lot fragments into MultiPolygons / single Polygons:
      * 1-1: main lot + south strip added in UPDATE93 (west of UPDATE99 line)
      * 1-2: main lot + UPDATE99 west strip (both parts north & south of UPDATE93 line)
      * 13-2: east main lot + west lobe south of UPDATE 2013 line (across EASEMENT)
      * 42: main lot north of river + 3 hook-linked south-bank lobes (#16, #26, #36)
      * 7: main lot (with narrow corridor between 7-1 & 7-3) + NE corner triangle
  - Assigns embedded lot labels with:
      * 28A -> 28-A (roll 4-28-A, 3.3 ac)
      * 37 -> tiny 0.095 ac corner square at NE corner of 34-7 (leader line)
      * 28-1 -> unlabeled 1.034 ac cemetery cross (†) lot (Town of Exeter, 1.0 ac)
  - Drops road ROW strips (Exeter Rd, Chamberlain Meeting House Rd, Matteson Rd) and the
    0.83 ac double-line river-bed sliver north of lot 9.
"""
from __future__ import annotations
import json
import math
import os
import re
import sys

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, set_precision
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, nearest_points, polygonize, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_EXETER_DIR = os.path.dirname(SCRIPT_DIR)
if ME_EXETER_DIR not in sys.path:
    sys.path.insert(0, ME_EXETER_DIR)

import config as C
import geo_utils as G

SHEET = "M04"
MAP_NUM = "4"
MAP_CODE = "004"

BDY_BASE = {"PARCEL", "PARCELS", "BOUND", "ROW", "0"}
LOT_ID_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)*)$", re.I)


def _norm_lot(s: str) -> str:
    parts = []
    for p in re.split(r"[-.]", s.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _in_legend_or_title(x: float, y: float) -> bool:
    if x < 460 and y > 960:
        return True
    if x > 2200 and y > 1300:
        return True
    if x < 100 or x > 2500 or y < 30 or y > 1700:
        return True
    return False


def _extract_segs(items) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                    out.append((prev, (x, y)))
                prev = (x, y)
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


def _is_misplaced_hook(ly: str, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Filter continuity-hook arrows accidentally placed on UPDATE* CAD layers."""
    ln = math.hypot(b[0] - a[0], b[1] - a[1])
    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    if ly == "UPDATE 2025":
        # Hook arrow crossing south line of lot 31-1 into lot 31
        if 805 <= mx <= 816 and 158 <= my <= 191 and abs(a[1] - b[1]) > 1.0:
            return True
    elif ly == "UPDATE 2013":
        # Hook arrow crossing EASEMENT between 13-2 east and west lobes
        if min(a[1], b[1]) > 1150:
            return True
    elif ly == "UPDATE99":
        # 4 hook arrows around lot 7 / 7-3 (all short segments < 17 pt in that box)
        if 2030 <= mx <= 2100 and 1244 <= my <= 1340 and ln < 17.0:
            return True
    return False


def _line_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        raise ValueError("Parallel lines in intersection")
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _poly_acres_utm(geom, tf: dict) -> float:
    polys = [geom] if isinstance(geom, Polygon) else [g for g in geom.geoms if isinstance(g, Polygon)]
    tot = 0.0
    for p in polys:
        ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p.exterior.coords]
        hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in p.interiors]
        tot += abs(Polygon(ext_u, hs_u).area)
    return tot / 4046.8564224


def _extract_pdf_labels(pg: pymupdf.Page) -> list[dict]:
    labels = []
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp["text"].strip()
                if not txt:
                    continue
                bb = sp["bbox"]
                cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if _in_legend_or_title(cx, cy):
                    continue
                if sp["font"] == "ArialMT" and 10.5 <= sp["size"] <= 14.5:
                    if txt.lower() in ("legend", "sheet", "exeter"):
                        continue
                    m = LOT_ID_RE.match(txt)
                    if m:
                        lc = _norm_lot(m.group(1))
                        if lc == "28A":
                            lc = "28-A"
                        labels.append({"text": txt, "lot_canon": lc, "cx": cx, "cy": cy})
    return labels


def _build_vector_lines(pg: pymupdf.Page) -> tuple[list[LineString], LineString]:
    lines: list[LineString] = []
    tax_segs: list[LineString] = []
    discont_26_27: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        segs = _extract_segs(d.get("items") or [])
        if ly == "TAXSTRM":
            for a, b in segs:
                if not _in_legend_or_title(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])):
                    tax_segs.append(LineString([a, b]))
        elif ly == "DISCONT":
            for a, b in segs:
                if min(a[1], b[1]) < 830 and not _in_legend_or_title(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])):
                    discont_26_27.append((a, b))
        elif ly == "MATCH":
            for a, b in segs:
                if min(a[1], b[1]) > 1600 and not _in_legend_or_title(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])):
                    lines.append(LineString([a, b]))
        elif ly in BDY_BASE or ly.upper().startswith("UPD"):
            for a, b in segs:
                if _in_legend_or_title(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])):
                    continue
                if _is_misplaced_hook(ly, a, b):
                    continue
                lines.append(LineString([a, b]))

    # 1. Replace dashed east MATCH line with one continuous segment closing lot 42
    match_east = LineString([(1960.80, 100.32), (1955.04, 650.16)])
    lines.append(match_east)

    # 2. Selectively add TAXSTRM chains that form actual parcel boundaries
    merged_tax = linemerge(unary_union(tax_segs))
    tax_chains = list(merged_tax.geoms) if hasattr(merged_tax, "geoms") else [merged_tax]
    tax_42_river = None
    for ch in tax_chains:
        bx0, by0, bx1, by1 = ch.bounds
        # Skip flowage in lots 30 & 29 (x < 910) and tiny pond in lot 15 (len < 60)
        if bx1 < 910 or ch.length < 60:
            continue
        # Chain west of 34-7 / 34-1 / 34: keep only the part forming 34-7's west edge (y <= 161.76)
        if bx0 < 1150 and by0 < 100:
            coords = list(ch.coords)
            # Ensure north-to-south order
            if coords[0][1] > coords[-1][1]:
                coords.reverse()
            clipped = []
            for idx, pt in enumerate(coords):
                if pt[1] <= 161.76:
                    clipped.append(pt)
                else:
                    if clipped:
                        p_prev = clipped[-1]
                        t = (161.76 - p_prev[1]) / (pt[1] - p_prev[1])
                        ix = p_prev[0] + t * (pt[0] - p_prev[0])
                        clipped.append((ix, 161.76))
                    break
            if len(clipped) >= 2:
                lines.append(LineString(clipped))
            continue
        # Main east-west river (1209.8, 277.2) -> (1764.2, 641.5) and double-line east fork to MATCH / lot 9
        if bx0 > 1200 and by0 > 270:
            lines.append(ch)
            if bx0 < 1300:
                tax_42_river = ch

    # 3. Split 26 / 27 along the exact centerline of the DISCONT double-dashed road line
    # Separate the two parallel edges by x-offset relative to their common slope.
    pts_w, pts_e = [], []
    # Rough fit from all endpoints
    all_pts = [p for s in discont_26_27 for p in s]
    ys = np.array([p[1] for p in all_pts])
    xs = np.array([p[0] for p in all_pts])
    m, c = np.polyfit(ys, xs, 1)
    for p in all_pts:
        dx = p[0] - (m * p[1] + c)
        (pts_e if dx >= 0 else pts_w).append(p)
    # Centerline is the average fit x(y) = m*y + c
    y_top, y_bot = 590.0, 880.0
    cl_a = (float(m * y_top + c), y_top)
    cl_b = (float(m * y_bot + c), y_bot)
    # Intersect with Chamberlain Meeting House Rd south ROW (approx passing near (1068.48, 653.52)-(1056, 616))
    # Find the exact ROW/PARCEL segments crossed at north and south ends
    old_rd_n = ((634.08, 858.72), (1235.52, 867.36))
    split_s = _line_intersection(cl_a, cl_b, old_rd_n[0], old_rd_n[1])
    # North end: find the nearest ROW segment crossing the centerline in y=590..660
    cl_line = LineString([cl_a, cl_b])
    n_hits = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") == "ROW":
            for a, b in _extract_segs(d.get("items") or []):
                if min(a[1], b[1]) < 660 and max(a[1], b[1]) > 580 and min(a[0], b[0]) < 1075:
                    ls = LineString([a, b])
                    if ls.intersects(cl_line):
                        ip = ls.intersection(cl_line)
                        if isinstance(ip, Point):
                            n_hits.append((ip.y, (ip.x, ip.y)))
    # Choose the westernmost/southernmost ROW edge (Wait: south/west side of Chamberlain Rd is the lot 26/27 edge)
    n_hits.sort(key=lambda t: t[0], reverse=True)
    split_n = n_hits[0][1]
    lines.append(LineString([split_n, split_s]))

    # 4. Exact CAD endpoint closures
    # 4a. 21 / 21-1 and 21-1 / 21-2 north extensions (~3.6 pt) to Old County Rd north PARCEL line
    p21_top = _line_intersection((1062.72, 1177.92), (1069.44, 868.56), old_rd_n[0], old_rd_n[1])
    p211_top = _line_intersection((1101.12, 959.52), (1101.36, 869.04), old_rd_n[0], old_rd_n[1])
    lines.append(LineString([(1069.44, 868.56), p21_top]))
    lines.append(LineString([(1101.36, 869.04), p211_top]))

    # 4b. 13-1 / 13-2 UPDATE 2013 line (~3.0 pt) extended east to PARCEL centerline
    p13_int = _line_intersection((1612.80, 1104.48), (1704.00, 1119.36), (1743.60, 1019.52), (1702.80, 1131.36))
    lines.append(LineString([(1704.00, 1119.36), p13_int]))

    # 4c. 13 / 13-2 NW corner (1636.08, 1272.00) extended (~2.9 pt) to PARCEL (1654.08, 1232.16)-(1638.72, 1273.20)
    p13_nw = _line_intersection((1695.60, 1301.76), (1636.08, 1272.00), (1654.08, 1232.16), (1638.72, 1273.20))
    lines.append(LineString([(1636.08, 1272.00), p13_nw]))

    # 4d. 22 / 23 SE corner (1063.68, 1297.68) snap (~0.59 pt) to south line (1004.75,1297.25)-(1064.24,1297.25)
    p22_se = _line_intersection((1066.56, 1177.92), (1063.68, 1297.68), (630.25, 1295.0), (1243.2, 1299.6))
    lines.append(LineString([(1063.68, 1297.68), p22_se]))

    # 4e. Lot 35 SW corner (1215.12, 282.48) extend west (~5.3 pt) to Matteson Rd east ROW line
    p35_sw = _line_intersection((1238.40, 283.20), (1215.12, 282.48), (1212.48, 90.72), (1207.44, 450.96))
    lines.append(LineString([(1215.12, 282.48), p35_sw]))

    # 4f. Bridge every tiny PDF drafting rounding gap (0 < d <= 0.35 pt, max observed 0.194 pt).
    lines.append(LineString([(1952.40, 733.68), (1952.40, 733.90)]))
    if tax_42_river is not None:
        for pt_a, pt_b in [
            ((1603.68, 806.16), (1600.56, 514.56)),
            ((1710.24, 991.44), (1710.24, 626.88)),
        ]:
            dx, dy = pt_b[0] - pt_a[0], pt_b[1] - pt_a[1]
            ln = math.hypot(dx, dy)
            lines.append(LineString([pt_b, (pt_b[0] + dx / ln * 1.0, pt_b[1] + dy / ln * 1.0)]))

    ltree = STRtree(lines)
    bridges: list[LineString] = []
    for i, ls in enumerate(lines):
        coords = list(ls.coords)
        for pt in (coords[0], coords[-1]):
            P = Point(pt)
            best_d = 999.0
            best_q = None
            for j in ltree.query(P.buffer(0.4)):
                j = int(j)
                if j == i:
                    continue
                d = lines[j].distance(P)
                if d < best_d:
                    best_d = d
                    best_q = nearest_points(P, lines[j])[1]
            if 1e-6 < best_d <= 0.35 and best_q is not None:
                bridges.append(LineString([pt, (best_q.x, best_q.y)]))
    lines.extend(bridges)
    return lines, match_east


def _is_road_or_sliver(poly: Polygon, ac: float, has_label: bool) -> str | None:
    """Classify unlabeled polygons that should be dropped (ROW corridors or stream sliver)."""
    if has_label:
        return None
    rp = poly.representative_point()
    # River-bed sliver between double-line TAXSTRM banks north of lot 9 (~0.83 ac)
    if 1760 <= rp.x <= 1960 and 585 <= rp.y <= 685 and ac < 1.5:
        # Double-check narrowness: perimeter^2 / area is huge for a river channel
        comp = (poly.length ** 2) / max(poly.area, 1e-6)
        if comp > 100.0:
            return "river_bed_sliver"
    # Tiny sliver right at SW corner of lot 35 where stream cuts across corner
    if 1205 <= rp.x <= 1220 and 272 <= rp.y <= 286 and ac < 0.05:
        return "lot35_corner_sliver"
    # Narrow road ROW strips (Exeter Rd, Chamberlain Meeting House Rd, Matteson Rd)
    comp = (poly.length ** 2) / max(poly.area, 1e-6)
    if comp > 120.0 and ac < 30.0:
        return "road_row"
    if ac < 0.02:
        return "tiny_artifact"
    return None


def _clean_ring(coords, nd: int = 2) -> list[list[float]]:
    pts = [[round(float(x), nd), round(float(y), nd)] for x, y in coords]
    # Remove consecutive duplicate vertices
    dedup = []
    for p in pts:
        if not dedup or p != dedup[-1]:
            dedup.append(p)
    if len(dedup) >= 2 and dedup[0] == dedup[-1]:
        dedup.pop()
    # Remove zero-area backtrack spikes (a -> b -> a)
    changed = True
    while changed and len(dedup) >= 3:
        changed = False
        n = len(dedup)
        for i in range(n):
            if dedup[(i - 1) % n] == dedup[(i + 1) % n]:
                # drop i and i+1
                kill = {i, (i + 1) % n}
                dedup = [dedup[k] for k in range(n) if k not in kill]
                changed = True
                break
    if len(dedup) < 3:
        return []
    dedup.append(dedup[0])
    return dedup


def _build_verified() -> dict:
    tfs = G.load_transforms()
    tf = tfs[SHEET]
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))

    lines, _ = _build_vector_lines(pg)
    noded = unary_union(lines)
    faces = [f for f in polygonize(noded) if f.area > 1.0]

    # Snap/extract embedded labels
    labels = _extract_pdf_labels(pg)
    tree = STRtree(faces)
    face_labels: dict[int, list[dict]] = {i: [] for i in range(len(faces))}
    unmatched_labels = []
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if faces[int(i)].contains(pt)]
        if cands:
            face_labels[min(cands, key=lambda i: faces[i].area)].append(lbl)
        else:
            unmatched_labels.append(lbl)

    # Check lot 37 (label sits in 34-7 with leader line pointing into tiny 0.095 ac corner square)
    # Reassign "37" from 34-7 to the corner square at (1194..1205, 90..101).
    corner_37_idx = None
    for i, f in enumerate(faces):
        ac = _poly_acres_utm(f, tf)
        rp = f.representative_point()
        if 1193 <= rp.x <= 1206 and 90 <= rp.y <= 102 and 0.05 < ac < 0.2:
            corner_37_idx = i
            break
    if corner_37_idx is None:
        raise RuntimeError("Could not find lot 37 corner polygon")
    for i, lls in face_labels.items():
        if any(l["lot_canon"] == "37" for l in lls) and i != corner_37_idx:
            moved = [l for l in lls if l["lot_canon"] == "37"]
            face_labels[i] = [l for l in lls if l["lot_canon"] != "37"]
            face_labels[corner_37_idx].extend(moved)

    # Special face assignments for unlabeled real parcels & hook-arrow-linked fragments:
    assigned: dict[str, list[tuple[Polygon, str]]] = {}
    dropped_log = []

    def _add(lot: str, poly: Polygon, note: str = ""):
        assigned.setdefault(lot, []).append((poly, note))

    for i, f in enumerate(faces):
        ac = _poly_acres_utm(f, tf)
        rp = f.representative_point()
        lls = face_labels[i]

        # Tiny SW corner triangle of lot 35 cut off by TAXSTRM [3]: union into 35 for clean rectangle
        if 1207 <= rp.x <= 1218 and 274 <= rp.y <= 284 and ac < 0.05 and not lls:
            _add("35", f, "SW corner across TAXSTRM restored to rectangular lot 35")
            continue

        # Normal labeled faces
        if lls:
            if len(lls) > 1:
                raise RuntimeError(f"Unexpected multi-label face #{i} ({ac:.2f} ac) at ({rp.x:.1f},{rp.y:.1f}): {lls}")
            lc = lls[0]["lot_canon"]
            note = ""
            if lc == "28-A":
                note = "normalized label '28A' -> '28-A'"
            elif lc == "37":
                note = "leader line points to 0.095 ac corner lot at NE corner of 34-7"
            elif lc == "26":
                note = "split from 26/27 along DISCONT road centerline"
            elif lc == "27":
                note = "split from 26/27 along DISCONT road centerline"
            elif lc in ("21", "21-1", "21-2"):
                note = "closed top edge (~3.6 pt) to Old County Rd north PARCEL line"
            elif lc == "13-1":
                note = "closed UPDATE 2013 south line (~3.0 pt) east to EASEMENT centerline"
            elif lc == "13-2":
                note = "main east lobe of 13-2"
            elif lc == "7":
                note = "NE corner triangle hooked across 7-3" if ac < 2.0 else "main lot 7 (includes narrow corridor between 7-1 & 7-3)"
            elif lc == "7-3":
                note = "UPDATE99 hook arrows excluded"
            elif lc == "31-1":
                note = "UPDATE 2025 hook arrow excluded"
            elif lc == "34":
                note = "includes TAXSTRM-cut east lobes along Matteson Rd (hook arrow)"
            elif lc == "15":
                note = "excludes tiny TAXSTRM pond loop (0.087 ac) so lot is solid"
            elif lc in ("29", "30"):
                note = "excludes flowage TAXSTRM so lot is whole"
            elif lc == "42":
                note = "closed east MATCH line (1960.8,100.3)-(1955.0,650.2)"
            elif lc == "19-3":
                note = "includes north strip across discontinued Old County Rd (hook arrow)"
            _add(lc, f, note)
            continue

        # Unlabeled faces: classify real parcels & hook-linked lobes vs ROW/stream slivers
        # 1. Lot 28-1: Town of Exeter cemetery (cross symbol †)
        if 1370 <= rp.x <= 1415 and 780 <= rp.y <= 835 and 0.5 < ac < 1.5:
            _add("28-1", f, "cemetery symbol (†); Town of Exeter lot 28-1 (1.0 ac)")
            continue
        # 2. Lot 1-1 south strip (UPDATE93, west of UPDATE99 line, hooked to 1-1)
        if 625 <= rp.x <= 972 and 1468 <= rp.y <= 1508 and 10.0 < ac < 16.0:
            _add("1-1", f, "south strip (UPDATE93) linked to 1-1 by hook arrow")
            continue
        # 3. Lot 1-2 west strip (UPDATE99, north part #77 and south part #78, hooked to 1-2)
        if 968 <= rp.x <= 1005 and 1471 <= rp.y <= 1629 and 0.8 < ac < 5.0:
            _add("1-2", f, "west strip (UPDATE99) linked to 1-2 by hook arrow")
            continue
        # 4. Lot 13-2 west lobe south of UPDATE 2013 line (hooked across EASEMENT)
        if 1600 <= rp.x <= 1720 and 1104 <= rp.y <= 1235 and 8.0 < ac < 16.0:
            _add("13-2", f, "west lobe south of UPDATE 2013 linked to 13-2 by hook arrow across EASEMENT")
            continue
        # 5. Lot 42 hook-linked lobes south of TAXSTRM river: #16 (12.6 ac), #26 (3.5 ac), #36 (6.4 ac)
        if 1200 <= rp.x <= 1315 and 275 <= rp.y <= 470 and 10.0 < ac < 16.0:
            _add("42", f, "south-bank lobe (#16) east of Matteson Rd linked to 42 by hook arrow")
            continue
        if 1295 <= rp.x <= 1412 and 464 <= rp.y <= 503 and 2.0 < ac < 5.0:
            _add("42", f, "south-bank lobe (#26) north of lot 28 linked to 42 by hook arrow")
            continue
        if 1708 <= rp.x <= 1850 and 592 <= rp.y <= 678 and 4.0 < ac < 9.0:
            _add("42", f, "south-bank lobe (#36) north of lot 9 linked to 42 by hook arrow")
            continue

        # 6. Check if river-bed sliver or road ROW strip or artifact
        drop_reason = _is_road_or_sliver(f, ac, False)
        if drop_reason:
            dropped_log.append((drop_reason, round(ac, 3), round(rp.x, 1), round(rp.y, 1)))
            continue

        # Fail loudly if any unexpected unlabeled polygon survives!
        raise RuntimeError(f"Unclassified unlabeled face #{i}: ac={ac:.3f} rep=({rp.x:.1f},{rp.y:.1f}) comp={(f.length**2)/f.area:.1f}")

    if unmatched_labels:
        raise RuntimeError(f"Unmatched lot labels: {unmatched_labels}")

    # Emit verified parcel dicts (one dict per Polygon part so rings=[ext, hole1, ...] matches schema;
    # clip_merge.py automatically dissolves same-(owner_sheet, lot_canon) parts into one MultiPolygon)
    raw_by_lot = {l["lot_canon"]: l["text"] for l in labels}
    parcels = []
    for lc in sorted(assigned.keys()):
        items = assigned[lc]
        # Buffer(0) cleans any degenerate hairline loops/spikes from CAD snap precision
        raw_u = unary_union([p for p, _ in items])
        geom_u = G.clean_polygonal(raw_u)
        if geom_u is None:
            continue
        # Remove tiny degenerate sliver holes (< 1.0 pt^2) left by sub-pt drafting double-lines
        raw_parts = [geom_u] if isinstance(geom_u, Polygon) else [g for g in geom_u.geoms if isinstance(g, Polygon) and g.area > 1.0]
        parts = []
        for rp_poly in raw_parts:
            good_holes = [h for h in rp_poly.interiors if Polygon(h).area >= 1.0]
            clean_p = G.clean_polygonal(set_precision(Polygon(rp_poly.exterior, good_holes), 0.01))
            if clean_p is None:
                continue
            for cp in ([clean_p] if isinstance(clean_p, Polygon) else list(clean_p.geoms)):
                if isinstance(cp, Polygon) and cp.area > 1.0:
                    # Drop any tiny sliver hole introduced by rounding, then validate strictly
                    gh2 = [h for h in cp.interiors if Polygon(h).area >= 1.0]
                    cp2 = G.clean_polygonal(set_precision(Polygon(cp.exterior, gh2), 0.01))
                    if cp2 is None:
                        continue
                    for rcp in ([cp2] if isinstance(cp2, Polygon) else list(cp2.geoms)):
                        if isinstance(rcp, Polygon) and rcp.area > 1.0:
                            parts.append(rcp)
        is_multi = len(parts) > 1
        notes_uniq = []
        for _, n in items:
            if n and n not in notes_uniq:
                notes_uniq.append(n)
        note_str = "; ".join(notes_uniq)
        lot_raw = raw_by_lot.get(lc)
        if lc == "28-1":
            lot_raw = None
        for idx, part in enumerate(parts):
            ac = _poly_acres_utm(part, tf)
            rings = [[[round(x, 2), round(y, 2)] for x, y in part.exterior.coords]]
            for h in part.interiors:
                rings.append([[round(x, 2), round(y, 2)] for x, y in h.coords])
            pnote = note_str
            if is_multi:
                pnote = f"part {idx+1}/{len(parts)}; {pnote}" if pnote else f"part {idx+1}/{len(parts)}"
            parcels.append({
                "owner_sheet": SHEET,
                "lot_canon": lc,
                "lot_raw": lot_raw,
                "map_acres": None,
                "calc_acres_utm": round(ac, 3),
                "is_partial": is_multi,
                "note": pnote,
                "rings": rings,
            })

    # Verify geometry validity and pairwise internal overlaps in UTM!
    utm_geoms = []
    invalid_cnt = 0
    for p in parcels:
        ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p["rings"][0]]
        hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in p["rings"][1:]]
        g = Polygon(ext_u, hs_u)
        if not g.is_valid:
            invalid_cnt += 1
        utm_geoms.append(g)

    ov_pairs = []
    utree = STRtree(utm_geoms)
    for i, gi in enumerate(utm_geoms):
        for j in utree.query(gi):
            j = int(j)
            if j <= i:
                continue
            if gi.intersects(utm_geoms[j]):
                a = gi.intersection(utm_geoms[j]).area
                if a > 1.0:
                    ov_pairs.append((parcels[i]["lot_canon"], parcels[j]["lot_canon"], round(a, 2)))

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f)

    # Render QA image
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        ext_px = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (90, 210, 255) if p["is_partial"] else (110, 215, 110)
        cv2.fillPoly(overlay, [ext_px], col)
        for h in p["rings"][1:]:
            h_px = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [h_px], (255, 255, 255))
        cv2.polylines(img, [ext_px], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 170), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)

    # Summary stats
    exp_lots = exp["lots"]
    parent_lots = {k for k, v in exp_lots.items() if not v[0]["is_sub_acct"]}
    sub_lots = {k for k, v in exp_lots.items() if v[0]["is_sub_acct"]}
    by_lot_ac: dict[str, float] = {}
    for p in parcels:
        by_lot_ac[p["lot_canon"]] = by_lot_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    uniq_lots = set(by_lot_ac.keys())
    matched_parents = uniq_lots & parent_lots
    missing_parents = sorted(parent_lots - uniq_lots)
    extra_lots = sorted(uniq_lots - parent_lots)

    print(f"Wrote {out_json} and {out_png}")
    print(f"  parcel records (parts): {len(parcels)}, unique lots: {len(uniq_lots)}")
    print(f"  parent roll lots matched: {len(matched_parents)}/{len(parent_lots)} (+ {len(sub_lots)} -ON sub-accounts = {len(exp_lots)} total roll accounts)")
    print(f"  missing parent lots: {missing_parents}")
    print(f"  extra (non-roll) lots: {extra_lots}")
    print(f"  -ON sub-accounts: {sorted(sub_lots)}")
    print(f"  invalid geometries: {invalid_cnt}")
    print(f"  internal overlaps > 1 m^2: {len(ov_pairs)} {ov_pairs[:10]}")
    print(f"  dropped unlabeled faces ({len(dropped_log)}): {dropped_log}")

    print("\n=== AREA RATIO OUTLIERS (>1.50x or <0.67x) ===")
    for lc in sorted(matched_parents):
        tac = exp_lots[lc][0]["taxacres"]
        if tac and tac > 0:
            r = by_lot_ac[lc] / tac
            if r > 1.50 or r < 0.67:
                print(f"  {lc:6s}: calc={by_lot_ac[lc]:7.3f} tac={tac:7.3f} ratio={r:.3f}")

    print("\n=== KEY EDITED LOTS (calc vs taxacres) ===")
    for lc in ["1-1", "1-2", "7", "7-1", "7-2", "7-3", "9", "13", "13-1", "13-2", "14", "14-1", "15", "17", "19-3", "21", "21-1", "21-2", "26", "27", "28-1", "28-A", "29", "30", "31", "31-1", "34", "34-5", "34-6", "34-7", "35", "37", "42"]:
        if lc in by_lot_ac and lc in exp_lots:
            tac = exp_lots[lc][0]["taxacres"]
            nparts = sum(1 for p in parcels if p["lot_canon"] == lc)
            r = f"{by_lot_ac[lc]/tac:.3f}" if tac else "N/A"
            print(f"  {lc:6s}: parts={nparts} calc={by_lot_ac[lc]:7.3f} tac={str(tac):>6s} ratio={r}")

    return out


if __name__ == "__main__":
    _build_verified()
