"""Stage 1: Extract exact ArcGIS Pro GeoPDF transforms, INDEX sheet tiles,
and noded vector parcel polygons + embedded labels from all 5 Haynesville maps.

Key details verified from the 2026 Haynesville CAI Technologies GeoPDFs:
- Each PDF carries an Esri ArcGIS Pro 3.5 /VP /Measure /Subtype /GEO viewport
  in NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet (corner residuals <= 0.30 m).
- Active parcels are bounded by:
  * ParcelLines (black solid w=0.85/1.45, plus black dashed w=0.85 lot/lease lines)
  * Town Boundary (black w=3.4)
  * WaterLines and WaterPolys (river/stream banks bounding riparian lots)
  * IndexDisplay sheet tile polygons from 2026_Tax_Map_INDEX.pdf
  * On Map 2, Bell Field River Road (MiscLines w=0.85 dashed) separates 11 from 11-4/11-5.
- Tiny CAD T-junction undershoots (0.001-0.5 m) are closed by bridging dangling
  endpoints to the nearest line segment within 0.8 m (2.0 m on Map 3), preserving
  all true CAD vertices.
- Lot labels are embedded Arial-BoldMT text; displaced labels use ParcelText /
  TaxmapText leader polylines anchored to a small filled black dot inside the lot.
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter, defaultdict
import numpy as np
import pymupdf
from shapely import set_precision, union_all
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import nearest_points, polygonize, unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def extract_index_tiles() -> tuple[dict, dict, Polygon]:
    """Parse INDEX GeoPDF transform, 5 IndexDisplay sheet tiles, and TownPoly."""
    itr = G.parse_geopdf_transform(C.INDEX_PDF, "Production_Index")
    icoeff = np.array(itr["pt_to_utm"], dtype=np.float64)
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]

    raw_tiles = []
    town_polys = []
    for d in pg.get_drawings():
        ly = d.get("layer")
        if ly == "IndexDisplay":
            pls = G.drawing_items_to_polylines(d, icoeff)
            ps = [Polygon(np.vstack([a, a[0]])).buffer(0) for a in pls if len(a) >= 3]
            if ps:
                u = unary_union(ps)
                if u.area > 1000.0:
                    raw_tiles.append(u)
        elif ly == "TownPoly" and d.get("type") == "s":
            pls = G.drawing_items_to_polylines(d, icoeff)
            for a in pls:
                if len(a) >= 4:
                    p = Polygon(np.vstack([a, a[0]])).buffer(0)
                    if p.area > 1e6:
                        town_polys.append(p)

    # Match large Arial-BoldMT sheet numbers ("1".."5") to tiles
    tiles = {}
    used = set()
    candidates = []
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                t = s["text"].strip()
                if s["font"] == "Arial-BoldMT" and t in C.ALL_SHEETS and s["size"] >= 40.0:
                    bb = s["bbox"]
                    pt = Point(*G.apply_affine([[(bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0]], icoeff)[0])
                    candidates.append((t, pt))
    # Sort so smaller inset tiles claim their polygon first
    for t, pt in candidates:
        if t in tiles:
            continue
        hits = [(u.area, idx, u) for idx, u in enumerate(raw_tiles) if idx not in used and u.contains(pt)]
        if not hits:
            continue
        hits.sort(key=lambda x: x[0])
        _, idx, u = hits[0]
        used.add(idx)
        tiles[t] = u

    doc.close()
    if set(tiles.keys()) != set(C.ALL_SHEETS):
        raise RuntimeError(f"Expected tiles {C.ALL_SHEETS}, got {sorted(tiles.keys())}")
    town_poly = max(town_polys, key=lambda p: p.area) if town_polys else unary_union(list(tiles.values()))
    return itr, tiles, town_poly


def _extract_dots_and_leaders(pg, coeff) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[Point]]:
    """Return leader polylines (label_end, dot_end) in UTM and anchor dots."""
    dots = []
    raw_leaders = []
    # 1. Filled black circular dots in ParcelText/TaxmapText
    for d in pg.get_drawings():
        ly = d.get("layer")
        if ly not in ("ParcelText", "TaxmapText"):
            continue
        if d.get("type") == "f":
            fill = tuple(round(c, 2) for c in d["fill"]) if d.get("fill") else None
            r = d["rect"]
            if fill == (0.0, 0.0, 0.0) and r.width <= 6.0 and r.height <= 6.0:
                cx, cy = (r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0
                dots.append(Point(*G.apply_affine([[cx, cy]], coeff)[0]))
        elif d.get("type") == "s" and ly == "ParcelText":
            w = round(d.get("width") or 0, 2)
            col = tuple(round(c, 2) for c in d["color"]) if d.get("color") else None
            if col == (0.0, 0.0, 0.0) and w in (0.52, 0.65, 0.66) and len(d["items"]) >= 2:
                for a in G.drawing_items_to_polylines(d, coeff, close_if_flagged=False):
                    if len(a) >= 2:
                        raw_leaders.append((a[0], a[-1]))
    # 2. ESRIDefaultMarker '!' dots (used on Map 2!)
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                if "Marker" in s["font"] and s["text"].strip() == "!":
                    bb = s["bbox"]
                    cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                    dots.append(Point(*G.apply_affine([[cx, cy]], coeff)[0]))
    # Orient each ParcelText elbow leader as (label_end, dot_end)
    m_per_pt = float(np.hypot(coeff[0, 0], coeff[0, 1]))
    dot_tol_m = max(4.0, 6.0 * m_per_pt)
    verified = []
    for p0, p1 in raw_leaders:
        pt0, pt1 = Point(p0), Point(p1)
        d0 = min((pt0.distance(dt) for dt in dots), default=1e9)
        d1 = min((pt1.distance(dt) for dt in dots), default=1e9)
        if min(d0, d1) <= dot_tol_m:
            verified.append((p0, p1) if d1 <= d0 else (p1, p0))
    return verified, dots


def _bridge_dangling_endpoints(lines: list[LineString], clip_zone: Polygon, bridge_tol: float) -> list[LineString]:
    """Close small CAD T-junction undershoots (<= bridge_tol) on line endpoints."""
    # Pre-node with gentle grid to remove exact/sub-cm duplicates
    noded = unary_union([g for g in (set_precision(l, 0.05) for l in lines) if not g.is_empty and g.length > 0])
    segs = [g for g in (noded.geoms if hasattr(noded, "geoms") else [noded]) if g.geom_type == "LineString" and g.length > 0]

    deg = Counter()
    key_to_pt: dict[tuple[float, float], tuple[float, float]] = {}
    end_to_segs: dict[tuple[float, float], set[int]] = defaultdict(set)
    for si, s in enumerate(segs):
        for p in (s.coords[0], s.coords[-1]):
            k = (round(p[0], 3), round(p[1], 3))
            deg[k] += 1
            key_to_pt[k] = (p[0], p[1])
            end_to_segs[k].add(si)

    tree = STRtree(segs)
    bridges = []
    for k, cnt in deg.items():
        if cnt != 1:
            continue
        raw_p = key_to_pt[k]
        pt = Point(raw_p)
        if not clip_zone.contains(pt):
            continue
        best_d = 1e9
        best_q = None
        for si in tree.query(pt.buffer(bridge_tol)):
            if si in end_to_segs[k]:
                continue
            q = nearest_points(pt, segs[si])[1]
            d = pt.distance(q)
            if d < best_d:
                best_d = d
                best_q = q
        if best_q is not None and 1e-6 < best_d <= bridge_tol:
            bridges.append(LineString([raw_p, (best_q.x, best_q.y)]))
    return segs + bridges


def _is_lot_token(txt: str) -> bool:
    t = txt.strip().upper()
    return bool(re.fullmatch(r"\d+[A-Z]?(?:-\d+[A-Z]?){0,2}", t))


def _bbox_dist(ubb: tuple[float, float, float, float], pt: np.ndarray) -> float:
    dx = max(ubb[0] - pt[0], 0.0, pt[0] - ubb[2])
    dy = max(ubb[1] - pt[1], 0.0, pt[1] - ubb[3])
    return float(np.hypot(dx, dy))


def extract_sheet(sheet: str, tile: Polygon, tr: dict) -> dict:
    doc = pymupdf.open(C.raw_pdf_path(sheet))
    pg = doc[0]
    coeff = np.array(tr["pt_to_utm"], dtype=np.float64)
    m_per_pt = float(np.hypot(coeff[0, 0], coeff[0, 1]))
    bx0, by0, bx1, by1 = tr["vp_bbox_mupdf"]

    lines: list[LineString] = []
    road_lines_utm: list[LineString] = []
    water_polys_raw: list[LineString] = []

    for d in pg.get_drawings():
        r = d["rect"]
        if r.x1 < bx0 or r.x0 > bx1 or r.y1 < by0 or r.y0 > by1:
            continue
        ly = d.get("layer")
        col = tuple(round(c, 2) for c in d["color"]) if d.get("color") else None
        is_dashed = bool(d.get("dashes")) and "[]" not in d["dashes"]
        w = round(d.get("width") or 0, 2)

        if ly == "ParcelLines" and col == (0.0, 0.0, 0.0):
            if (w in (0.85, 1.45) and not is_dashed) or (w == 0.85 and is_dashed):
                for a in G.drawing_items_to_polylines(d, coeff):
                    ls = LineString(a)
                    if ls.length > 0.1:
                        lines.append(ls)
        elif ly == "Town Boundary" and col == (0.0, 0.0, 0.0):
            for a in G.drawing_items_to_polylines(d, coeff):
                ls = LineString(a)
                if ls.length > 0.1:
                    lines.append(ls)
        elif ly in ("WaterLines", "WaterPolys"):
            for a in G.drawing_items_to_polylines(d, coeff):
                ls = LineString(a)
                if ls.length > 0.1:
                    lines.append(ls)
                    if ly == "WaterPolys":
                        water_polys_raw.append(ls)
        elif ly == "MiscLines" and col == (0.0, 0.0, 0.0) and w == 0.85 and is_dashed and "[ 17.99" in str(d.get("dashes")):
            for a in G.drawing_items_to_polylines(d, coeff):
                ls = LineString(a)
                if ls.length > 0.1:
                    road_lines_utm.append(ls)

    # On Map 1, lot 4-2 is a tiny 3-sided dashed (L) leased box right along the Map 1/Map 2 tile
    # boundary whose 4th side crosses slightly onto Map 2; close it so 4-2 captures its ~0.35 ac box
    # instead of leaking its leader line into the 1,568 ac P/O 2-8 parcel.
    if sheet == "1":
        for d in pg.get_drawings():
            if d.get("layer") == "ParcelLines" and d.get("type") == "s":
                is_dashed = bool(d.get("dashes")) and "[]" not in d["dashes"]
                w = round(d.get("width") or 0, 2)
                if is_dashed and w == 0.85 and len(d["items"]) == 3:
                    for a in G.drawing_items_to_polylines(d, coeff, close_if_flagged=False):
                        ls = LineString(a)
                        if 100.0 < ls.length < 250.0 and ls.distance(Point(582110.0, 5072892.0)) < 30.0:
                            lines.append(LineString([a[-1], a[0]]))

    # On Map 2, Bell Field River Road is dashed MiscLines separating lots 11, 11-4, and 11-5
    # and the West Branch Mattawamkeag River WaterPoly closes ~15m south of Forkstown town line;
    # extend its northern apex straight to the north tile boundary to separate 11-2 from 11-4.
    if sheet == "2":
        lines.extend(road_lines_utm)
        lines.append(LineString([(576785.0, 5079410.0), (576785.0, 5079450.0)]))

    # Add exact IndexDisplay tile boundary so sheet-edge parcels close cleanly
    tb = tile.boundary
    if tb.geom_type == "LineString":
        lines.append(tb)
    else:
        lines.extend(list(tb.geoms))

    # Bridge tiny CAD undershoots and node cleanly with GEOS snap-rounding
    # Map 4 uses grid=0.25m to cleanly close the lot 13 / 13-1 intersection at the river bank
    gs = 0.25 if sheet == "4" else 0.05
    noded = union_all(lines, grid_size=gs)
    segs = [g for g in (noded.geoms if hasattr(noded, "geoms") else [noded]) if g.geom_type == "LineString" and g.length > 0]
    bridged = _bridge_dangling_endpoints(segs, tile.buffer(15.0), 2.0)
    raw_polys = list(polygonize(union_all(bridged, grid_size=gs)))

    # Keep only polygons whose representative point falls inside this sheet's tile
    polys: list[Polygon] = []
    for p in raw_polys:
        if p.area < 2.0:
            continue
        clipped = p.intersection(tile)
        if clipped.is_empty:
            continue
        for sub in (clipped.geoms if hasattr(clipped, "geoms") else [clipped]):
            if sub.geom_type == "Polygon" and sub.area >= 2.0:
                if tile.contains(sub.representative_point()):
                    polys.append(sub)

    # Identify verified dot-anchored leader lines
    leaders, dots = _extract_dots_and_leaders(pg, coeff)

    # Extract embedded bold black lot labels inside this sheet's tile
    lot_tokens = []
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                t = s["text"].strip().upper()
                if s["font"] == "Arial-BoldMT" and s["color"] == 0 and _is_lot_token(t):
                    bb = s["bbox"]
                    # Reject anything outside main map frame
                    cx_pt, cy_pt = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                    if not (bx0 <= cx_pt <= bx1 and by0 <= cy_pt <= by1):
                        continue
                    pt_u = G.apply_affine([[cx_pt, cy_pt]], coeff)[0]
                    pt = Point(pt_u)
                    if not tile.contains(pt):
                        continue
                    b0 = G.apply_affine([[bb[0], bb[1]]], coeff)[0]
                    b1 = G.apply_affine([[bb[2], bb[3]]], coeff)[0]
                    ubb = (min(b0[0], b1[0]), min(b0[1], b1[1]), max(b0[0], b1[0]), max(b0[1], b1[1]))
                    lot_tokens.append({
                        "raw": t,
                        "lot": G.normalize_lot(t),
                        "pt": pt,
                        "ubb": ubb,
                        "size": round(s["size"], 2),
                    })

    # Pass 1: assign via verified dot-anchored leader lines
    poly_labels: dict[int, list[dict]] = defaultdict(list)
    tok_used = [False] * len(lot_tokens)
    leader_used = set()
    leader_tol_m = max(10.0, 12.0 * m_per_pt)

    for ti, tok in enumerate(lot_tokens):
        best = None
        for li, (lbl_pt, dot_pt) in enumerate(leaders):
            if li in leader_used:
                continue
            dl = _bbox_dist(tok["ubb"], lbl_pt)
            if dl <= leader_tol_m and (best is None or dl < best[0]):
                best = (dl, li, Point(dot_pt))
        if best is not None:
            _, li, dot_pt = best
            for pi, p in enumerate(polys):
                if p.contains(dot_pt):
                    poly_labels[pi].append({**tok, "via": "leader"})
                    tok_used[ti] = True
                    leader_used.add(li)
                    break

    # Pass 2: direct containment for remaining tokens
    unassigned = []
    for ti, tok in enumerate(lot_tokens):
        if tok_used[ti]:
            continue
        hit = None
        for pi, p in enumerate(polys):
            if p.contains(tok["pt"]):
                hit = pi
                break
        if hit is not None:
            poly_labels[hit].append({**tok, "via": "inside"})
            tok_used[ti] = True
        else:
            unassigned.append(tok)

    # Extract P/O cross-sheet parcel references (e.g. 'P/O 2-8', 'P/O 4-1', 'P/O 3-17')
    po_labels = []
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            txt = " ".join(s["text"].strip() for s in l.get("spans", []) if s["text"].strip())
            m_po = re.search(r"P/O\s+(\d+)-(\d+[A-Z]?(?:-\d+[A-Z]?)*)", txt.upper())
            if m_po:
                bb = l["bbox"]
                cx_pt, cy_pt = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if bx0 <= cx_pt <= bx1 and by0 <= cy_pt <= by1:
                    pt = Point(G.apply_affine([[cx_pt, cy_pt]], coeff)[0])
                    if tile.contains(pt):
                        po_labels.append({
                            "raw": txt,
                            "target_map": str(int(m_po.group(1))),
                            "target_lot": G.normalize_lot(m_po.group(2)),
                            "pt": pt,
                        })
    for po in po_labels:
        for pi, p in enumerate(polys):
            if p.contains(po["pt"]):
                if not poly_labels.get(pi):
                    poly_labels[pi].append({
                        "raw": f"P/O {po['target_map']}-{po['target_lot']}",
                        "lot": po["target_lot"],
                        "target_map": po["target_map"],
                        "via": "po",
                    })
                break

    # Also capture '8-M' style municipal tokens on Map 2 (hyphen before M)
    for b in pg.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                t = s["text"].strip().upper()
                if s["font"] == "Arial-BoldMT" and s["color"] == 0 and re.fullmatch(r"\d+-M", t):
                    bb = s["bbox"]
                    cx_pt, cy_pt = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                    if bx0 <= cx_pt <= bx1 and by0 <= cy_pt <= by1:
                        pt = Point(G.apply_affine([[cx_pt, cy_pt]], coeff)[0])
                        if tile.contains(pt):
                            for pi, p in enumerate(polys):
                                if p.contains(pt) and not poly_labels.get(pi):
                                    poly_labels[pi].append({"raw": t, "lot": t.replace("-", ""), "via": "inside"})
                                    break

    doc.close()

    # Check if any polygons are river/water channels (zero label, narrow/elongated touching WaterPolys)
    # Build water polygons mask for diagnostics only
    wp_polys = []
    for ls in water_polys_raw:
        if ls.is_closed and len(ls.coords) >= 4:
            p = Polygon(ls).buffer(0)
            if p.area > 50:
                wp_polys.append(p)
    water_u = unary_union(wp_polys) if wp_polys else Polygon()

    # Check if any multi-label polygons remain
    out_polys = []
    for pi, p in enumerate(polys):
        lbls = poly_labels.get(pi, [])
        is_water = False
        if not lbls and not water_u.is_empty:
            if p.intersection(water_u).area / p.area > 0.6:
                is_water = True
        out_polys.append({
            "poly_idx": pi,
            "sheet": sheet,
            "area_acres": round(p.area * C.ACRES_PER_M2, 4),
            "labels": [
                {k: v for k, v in l.items() if k in ("raw", "lot", "via", "target_map")}
                for l in lbls
            ],
            "is_water_hint": is_water,
            "geometry_utm": mapping(p),
        })

    n_lbl1 = sum(1 for r in out_polys if len(r["labels"]) == 1)
    n_multi = sum(1 for r in out_polys if len(r["labels"]) > 1)
    n_unlbl = sum(1 for r in out_polys if len(r["labels"]) == 0)
    print(
        f"Map {sheet}: resid={tr['max_resid_m']:.3f}m scale=1\"={tr['ft_per_in']:.1f}ft | "
        f"polys={len(out_polys):3d} (sum={sum(r['area_acres'] for r in out_polys):.1f}/{tile.area*C.ACRES_PER_M2:.1f}ac) | "
        f"tokens={len(lot_tokens):3d} leaders={len(leaders):2d}(dots={len(dots):2d}) | "
        f"lbl1={n_lbl1:3d} multi={n_multi} unlbl={n_unlbl} unassigned={len(unassigned)}"
    )
    for r in out_polys:
        if len(r["labels"]) > 1:
            print(f"   MULTI idx={r['poly_idx']} {r['area_acres']:.2f}ac: {[x['raw'] + ('*' if x['via']=='leader' else '') for x in r['labels']]}")
    if unassigned:
        print(f"   UNASSIGNED: {[t['raw'] for t in unassigned]}")

    return {
        "sheet": sheet,
        "tile_area_acres": round(tile.area * C.ACRES_PER_M2, 2),
        "n_polys": len(out_polys),
        "n_tokens": len(lot_tokens),
        "n_leaders_verified": len(leaders),
        "n_lbl1": n_lbl1,
        "n_multi": n_multi,
        "n_unlbl": n_unlbl,
        "unassigned_tokens": [{"raw": t["raw"], "lot": t["lot"], "x": round(t["pt"].x, 1), "y": round(t["pt"].y, 1)} for t in unassigned],
        "polygons": out_polys,
    }


def main() -> None:
    C.ensure_dirs()
    itr, tiles, town_poly = extract_index_tiles()
    print(f"INDEX: max_resid={itr['max_resid_m']:.3f}m TownPoly={town_poly.area*C.ACRES_PER_M2:.1f} ac")

    georef = {"index": itr}
    tiles_json = {"town_poly_utm": mapping(town_poly), "tiles": {}}
    for sh in C.ALL_SHEETS:
        tr = G.parse_geopdf_transform(C.raw_pdf_path(sh), "Production")
        georef[sh] = tr
        tiles_json["tiles"][sh] = {
            "sheet": sh,
            "area_acres": round(tiles[sh].area * C.ACRES_PER_M2, 2),
            "geometry_utm": mapping(tiles[sh]),
        }
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(georef, f, indent=2)
    with open(C.TILES_JSON, "w") as f:
        json.dump(tiles_json, f)

    extracted = {"sheets": {}}
    for sh in C.ALL_SHEETS:
        extracted["sheets"][sh] = extract_sheet(sh, tiles[sh], georef[sh])
    with open(C.EXTRACTED_JSON, "w") as f:
        json.dump(extracted, f)
    print(f"Wrote {C.EXTRACTED_JSON}")


if __name__ == "__main__":
    main()
