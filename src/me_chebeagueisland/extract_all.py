"""Stage 1: Extract georeferenced vector parcel polygons and embedded text labels
from all 10 Chebeague Island ArcGIS Pro GeoPDF tax maps (I01-I07, I09-I11).

Each PDF carries an Esri ArcGIS Pro /VP '11x17Map' GeoPDF viewport in
NAD_1983_StatePlane_Maine_West_FIPS_1802_Feet (sub-foot corner residuals).
We:
  1. Fit the exact affine transform from PDF points to StatePlane feet using /VP.
  2. Extract 'Tax Parcels' fill/fill-stroke polygons inside the main map frame.
  3. Drop any 'Tax Parcels' polygon that duplicates the 'Roads' ROW layer.
  4. Filter to the active sheet by excluding polygons mostly covered by the
     opaque grey 'TaxMaps' neighbor-sheet layer.
  5. Assign embedded vector labels (bold black lot numbers, black I1..I11 map
     prefixes, green deeded acres) using containment first, then leader lines
     in 'taxmapanno'.
  6. Save StatePlane-projected-to-WGS84 raw extracted parcels to extracted_raw.json.
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
import numpy as np
import pymupdf
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import transform as shp_transform, unary_union
import config as C
from parse_tax_roll import normalize_map_label

_ROAD_WORDS = {
    "ROAD", "RD", "STREET", "ST", "LANE", "LN", "DRIVE", "DR", "WAY", "AVENUE", "AVE",
    "SHORE", "SOUTH", "NORTH", "EAST", "WEST", "JENKS", "JOHN", "SMALL", "COTTAGE",
    "SCHOOL", "HOUSE", "DEER", "POINT", "LANDING", "CASCO", "BAY", "ASHLEY", "WALDO",
    "FIREHOUSE", "WALKER", "CAPPS", "SOULE", "BEN", "WEBBER", "WILLOW", "LESSING",
    "DIVISION", "CLASSIFIED", "OPEN", "SPACE", "R/W", "TRANSMISSION", "LINE", "HOOK",
    "ROW", "TAX", "PARCELS", "ROADS", "LEGEND", "INDEX", "MAP", "FEET",
}


def get_geopdf_transform(page, doc):
    txt = doc.xref_object(page.xref)
    m = re.search(
        r"/BBox\s*\[\s*([-\d.eE+\s]+?)\s*\].*?"
        r"/Name\s*<FEFF00310031007800310037004D00610070>.*?"
        r"/GPTS\s*\[\s*([-\d.eE+\s]+?)\s*\].*?"
        r"/LPTS\s*\[\s*([-\d.eE+\s]+?)\s*\].*?"
        r"/WKT\s*\(([^)]*(?:\([^)]*\)[^)]*)*)\)",
        txt,
        re.S,
    )
    if not m:
        raise ValueError("GeoPDF 11x17Map /VP metadata not found")
    bbox = [float(x) for x in m.group(1).split()]
    gpts = [float(x) for x in m.group(2).split()]
    lpts = [float(x) for x in m.group(3).split()]
    wkt = m.group(4)
    x0, y0, x1, y1 = bbox
    tr_to_sp = Transformer.from_crs("EPSG:4326", wkt, always_xy=True)
    tr_to_wgs = Transformer.from_crs(wkt, "EPSG:4326", always_xy=True)
    h = page.rect.height
    src, dst = [], []
    for i in range(4):
        lx, ly = lpts[2 * i], lpts[2 * i + 1]
        lat, lon = gpts[2 * i], gpts[2 * i + 1]
        px = x0 + lx * (x1 - x0)
        py = h - (y0 + ly * (y1 - y0))
        e, n = tr_to_sp.transform(lon, lat)
        src.append([px, py, 1.0])
        dst.append([e, n])
    src = np.array(src)
    dst = np.array(dst)
    mat, _, _, _ = np.linalg.lstsq(src, dst, rcond=None)
    resid = np.linalg.norm(src @ mat - dst, axis=1)
    pdf_bbox = (x0, h - y1, x1, h - y0)
    return pdf_bbox, wkt, mat, resid, tr_to_wgs


def xform_pt(pt, mat):
    return (
        float(pt[0] * mat[0, 0] + pt[1] * mat[1, 0] + mat[2, 0]),
        float(pt[0] * mat[0, 1] + pt[1] * mat[1, 1] + mat[2, 1]),
    )


def drawing_to_rings(d) -> list[list[tuple[float, float]]]:
    rings, cur = [], []

    def flush():
        nonlocal cur
        if len(cur) >= 3:
            if abs(cur[0][0] - cur[-1][0]) > 1e-4 or abs(cur[0][1] - cur[-1][1]) > 1e-4:
                cur.append(cur[0])
            if len(cur) >= 4:
                rings.append(cur)
        cur = []

    for item in d["items"]:
        op = item[0]
        if op == "l":
            p0, p1 = (item[1].x, item[1].y), (item[2].x, item[2].y)
            if not cur:
                cur = [p0, p1]
            elif abs(cur[-1][0] - p0[0]) < 1e-3 and abs(cur[-1][1] - p0[1]) < 1e-3:
                cur.append(p1)
            else:
                flush()
                cur = [p0, p1]
        elif op == "re":
            r = item[1]
            flush()
            rings.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
        elif op == "c":
            p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
            pts = [
                (
                    (1 - t) ** 3 * p0.x + 3 * (1 - t) ** 2 * t * p1.x + 3 * (1 - t) * t ** 2 * p2.x + t ** 3 * p3.x,
                    (1 - t) ** 3 * p0.y + 3 * (1 - t) ** 2 * t * p1.y + 3 * (1 - t) * t ** 2 * p2.y + t ** 3 * p3.y,
                )
                for t in np.linspace(0.0, 1.0, 9)
            ]
            if not cur:
                cur = pts
            elif abs(cur[-1][0] - pts[0][0]) < 1e-3 and abs(cur[-1][1] - pts[0][1]) < 1e-3:
                cur.extend(pts[1:])
            else:
                flush()
                cur = pts
        elif op == "qu":
            q = item[1]
            flush()
            rings.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)])
    flush()
    return rings


def drawing_to_geom_sp(d, mat):
    rings = drawing_to_rings(d)
    polys = []
    for r in rings:
        p = Polygon([xform_pt(pt, mat) for pt in r])
        if not p.is_valid:
            p = p.buffer(0)
        if p.area > 0.1:
            polys.append(p)
    if not polys:
        return None
    polys.sort(key=lambda g: g.area, reverse=True)
    res = polys[0]
    for p in polys[1:]:
        res = res.symmetric_difference(p)
    if not res.is_valid:
        res = res.buffer(0)
    return res if res.area > 0.1 else None


def _build_leader_polylines(leader_segs_pt):
    """Chain touching segments in PDF pt space into polylines (endpoints -> list of paths)."""
    # Keep raw segments as polylines too; ArcGIS usually emits 1 or 2 segments per leader
    return leader_segs_pt


def _bbox_dist_pt(bbox, pt) -> float:
    x0, y0, x1, y1 = bbox
    px, py = pt
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return float(np.hypot(dx, dy))


def _is_valid_note_token(tok: str) -> bool:
    return tok.strip().upper() in {"CCLT", "CEM", "CEMETERY", "WHARF", "LANDING", "ROW"}


def is_valid_lot_token(tok: str) -> bool:
    t = tok.strip().upper()
    if not t or t in _ROAD_WORDS:
        return False
    if t.endswith("'") or re.fullmatch(r"I\d+", t):
        return False
    if re.fullmatch(r"\d+[A-Z]?(?:-(?:\d+[A-Z]?|[A-Z]+))?", t):
        return True
    if re.fullmatch(r"[A-Z]-\d+", t):  # neighbor town lot like A-2
        return True
    return False


def extract_sheet(sheet: str) -> dict:
    pdf_path = C.raw_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    pdf_bbox, _wkt, mat, resid, tr_to_wgs = get_geopdf_transform(page, doc)
    bx0, by0, bx1, by1 = pdf_bbox

    tp_raw = []
    roads = []
    grey_tm = []
    leader_segs_pt = []

    for d in page.get_drawings():
        r = d["rect"]
        if r.x1 < bx0 or r.x0 > bx1 or r.y1 < by0 or r.y0 > by1:
            continue
        ly = d.get("layer")
        if ly == "Tax Parcels" and d["type"] in ("f", "fs"):
            g = drawing_to_geom_sp(d, mat)
            if g is not None and g.area > 0.5:
                tp_raw.append({"seqno": d.get("seqno"), "type": d["type"], "geom": g})
        elif ly == "Roads" and d["type"] in ("f", "fs"):
            g = drawing_to_geom_sp(d, mat)
            if g is not None and g.area > 0.5:
                roads.append(g)
        elif ly == "TaxMaps" and d["type"] in ("f", "fs") and d.get("fill") and (d.get("fill_opacity") or 0.0) > 0.5:
            g = drawing_to_geom_sp(d, mat)
            if g is not None and g.area > 0.5:
                grey_tm.append(g)
        elif ly == "taxmapanno" and d["type"] == "s":
            # Collect full polyline chains in PDF pt space
            cur = []
            for item in d["items"]:
                if item[0] == "l":
                    p0 = (item[1].x, item[1].y)
                    p1 = (item[2].x, item[2].y)
                    if not cur:
                        cur = [p0, p1]
                    elif np.hypot(cur[-1][0] - p0[0], cur[-1][1] - p0[1]) < 0.2:
                        cur.append(p1)
                    else:
                        if len(cur) >= 2:
                            leader_segs_pt.append((cur[0], cur[-1]))
                        cur = [p0, p1]
            if len(cur) >= 2:
                leader_segs_pt.append((cur[0], cur[-1]))

    grey_u = unary_union(grey_tm) if grey_tm else Polygon()
    roads_u = unary_union(roads) if roads else Polygon()

    # Filter out Road ROW duplicate polygons and neighbor-sheet greyed parcels
    active = []
    dropped_roads = 0
    dropped_grey = 0
    for item in tp_raw:
        g = item["geom"]
        # Check if this Tax Parcels polygon matches Roads ROW layer
        is_road = False
        for rg in roads:
            if g.intersects(rg):
                inter = g.intersection(rg).area
                union = g.union(rg).area
                if union > 0 and inter / union > 0.85:
                    is_road = True
                    break
        if not is_road and not roads_u.is_empty and g.area > 43560.0 * 2.0:
            if g.intersection(roads_u).area / g.area > 0.85:
                is_road = True
        if is_road:
            dropped_roads += 1
            continue
        if g.difference(grey_u).area <= 0.5 * g.area:
            dropped_grey += 1
            continue
        active.append(item)

    # Extract embedded vector text labels inside main frame
    lot_tokens = []
    map_tokens = []
    acre_tokens = []
    blue_tokens = []

    tdict = page.get_text("dict")
    for b in tdict["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                txt = s["text"].strip()
                if not txt:
                    continue
                sx0, sy0, sx1, sy1 = s["bbox"]
                cx, cy = (sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0
                if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
                    continue
                font = s["font"]
                color = s["color"]
                size = s["size"]
                if font == "Arial-BoldMT" and color == 0x000000:
                    # Sometimes two adjacent lot labels appear in one span like '12 13'
                    parts = txt.split()
                    if len(parts) == 1:
                        if is_valid_lot_token(parts[0]):
                            lot_tokens.append({
                                "text": parts[0].upper(),
                                "pt_sp": xform_pt((cx, cy), mat),
                                "bbox_pt": (sx0, sy0, sx1, sy1),
                                "size": round(size, 2),
                            })
                    else:
                        total_len = sum(len(p) for p in parts) + (len(parts) - 1)
                        cursor = 0
                        for p in parts:
                            mid_frac = (cursor + len(p) / 2.0) / total_len
                            tx = sx0 + mid_frac * (sx1 - sx0)
                            f0 = cursor / total_len
                            f1 = (cursor + len(p)) / total_len
                            cursor += len(p) + 1
                            if is_valid_lot_token(p):
                                lot_tokens.append({
                                    "text": p.upper(),
                                    "pt_sp": xform_pt((tx, cy), mat),
                                    "bbox_pt": (sx0 + f0 * (sx1 - sx0), sy0, sx0 + f1 * (sx1 - sx0), sy1),
                                    "size": round(size, 2),
                                })
                elif font == "ArialMT" and color == 0x000000 and re.fullmatch(r"I\d+", txt.upper()):
                    map_tokens.append({
                        "text": f"I{int(txt[1:]):02d}",
                        "pt_sp": xform_pt((cx, cy), mat),
                        "bbox_pt": (sx0, sy0, sx1, sy1),
                        "size": round(size, 2),
                    })
                elif font == "ArialMT" and color == 0x38A800:
                    m_ac = re.fullmatch(r"([\d,]+\.?\d*)", txt)
                    if m_ac:
                        acre_tokens.append({
                            "val": float(m_ac.group(1).replace(",", "")),
                            "pt_sp": xform_pt((cx, cy), mat),
                            "bbox_pt": (sx0, sy0, sx1, sy1),
                        })
                elif color == 0x0070FF and "CLASSIFIED" not in txt.upper() and "OPEN" not in txt.upper() and "SPACE" not in txt.upper():
                    blue_tokens.append({
                        "text": txt,
                        "pt_sp": xform_pt((cx, cy), mat),
                    })

    # Keep only lot tokens that belong to this active sheet (ignore neighbor grey-sheet labels)
    # Assign lot tokens: FIRST check taxmapanno leader lines attached to each label's bbox!
    # (ArcGIS often places a small lot's label overlapping a larger neighbor lot or water,
    # with a thin grey leader line terminating strictly inside the true lot polygon.)
    poly_lots = defaultdict(list)
    poly_maps = defaultdict(list)
    poly_acres = defaultdict(list)
    poly_notes = defaultdict(list)
    unassigned_lots = []
    leader_matches = 0
    used_leaders = set()

    # Check non-lot bold notes (e.g. CCLT)
    for b in tdict["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                t = s["text"].strip().upper()
                if s["font"] == "Arial-BoldMT" and _is_valid_note_token(t):
                    sx0, sy0, sx1, sy1 = s["bbox"]
                    pt = Point(*xform_pt(((sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0), mat))
                    for idx, item in enumerate(active):
                        if item["geom"].contains(pt):
                            poly_notes[idx].append(t)
                            break

    # Pass 1: leader-line assignment (matching either endpoint within 3.5 pt of label bbox)
    tok_assigned = [False] * len(lot_tokens)
    for ti, tok in enumerate(lot_tokens):
        bbox = tok["bbox_pt"]
        # Skip labels clearly anchored over a grey neighbor sheet whose center is deep inside grey
        pt_c = Point(*tok["pt_sp"])
        best_l = None
        best_score = 999.0
        for li, (p0, p1) in enumerate(leader_segs_pt):
            if li in used_leaders:
                continue
            d0 = _bbox_dist_pt(bbox, p0)
            d1 = _bbox_dist_pt(bbox, p1)
            dm = min(d0, d1)
            if dm <= 4.0:
                far_pt_pt = p1 if d0 <= d1 else p0
                far_sp = Point(*xform_pt(far_pt_pt, mat))
                target_idx = None
                for idx, item in enumerate(active):
                    if item["geom"].contains(far_sp):
                        target_idx = idx
                        break
                if target_idx is not None and dm < best_score:
                    best_score = dm
                    best_l = (li, target_idx)
        if best_l is not None:
            li, target_idx = best_l
            used_leaders.add(li)
            poly_lots[target_idx].append({**tok, "via": "leader"})
            tok_assigned[ti] = True
            leader_matches += 1

    # Pass 2: strict containment for remaining lot tokens
    for ti, tok in enumerate(lot_tokens):
        if tok_assigned[ti]:
            continue
        pt = Point(*tok["pt_sp"])
        hit = None
        for idx, item in enumerate(active):
            if item["geom"].contains(pt):
                hit = idx
                break
        if hit is not None:
            poly_lots[hit].append(tok)
            tok_assigned[ti] = True
        else:
            inside_grey = grey_u.contains(pt) if not grey_u.is_empty else False
            if not inside_grey:
                nearest_m = min(
                    map_tokens,
                    key=lambda m: pt.distance(Point(*m["pt_sp"])),
                    default=None,
                )
                if nearest_m is None or nearest_m["text"] == sheet or pt.distance(Point(*nearest_m["pt_sp"])) > 60.0:
                    unassigned_lots.append(tok)

    for tok in map_tokens:
        pt = Point(*tok["pt_sp"])
        for idx, item in enumerate(active):
            if item["geom"].contains(pt):
                poly_maps[idx].append(tok)
                break

    for tok in acre_tokens:
        pt = Point(*tok["pt_sp"])
        for idx, item in enumerate(active):
            if item["geom"].contains(pt):
                poly_acres[idx].append(tok)
                break

    # No separate Pass 3 leader loop needed; already matched via exact bbox distance above
    still_unassigned = unassigned_lots

    # Also match green acre labels sitting just outside tiny lots via nearest same-sheet lot token
    for tok in acre_tokens:
        pt = Point(*tok["pt_sp"])
        if any(item["geom"].contains(pt) for item in active):
            continue
        if not grey_u.is_empty and grey_u.contains(pt):
            continue
        best_idx = None
        best_d = 45.0
        for idx, item in enumerate(active):
            d = item["geom"].distance(pt)
            if d < best_d and poly_lots.get(idx):
                best_d = d
                best_idx = idx
        if best_idx is not None and not poly_acres.get(best_idx):
            poly_acres[best_idx].append({**tok, "via": "near"})

    # Convert active polygons to GeoJSON in EPSG:4326
    out_polys = []
    for idx, item in enumerate(active):
        g_sp = item["geom"]
        g_wgs = shp_transform(tr_to_wgs.transform, g_sp)
        if not g_wgs.is_valid:
            g_wgs = g_wgs.buffer(0)
        lots = poly_lots.get(idx, [])
        maps = poly_maps.get(idx, [])
        acres = poly_acres.get(idx, [])
        out_polys.append({
            "sheet": sheet,
            "seqno": item["seqno"],
            "geom_area_sqft": round(g_sp.area, 2),
            "geom_area_acres": round(g_sp.area / 43560.0, 4),
            "lot_labels": [t["text"] for t in lots],
            "lot_labels_via": [t.get("via", "inside") for t in lots],
            "map_labels": [m["text"] for m in maps],
            "note_labels": poly_notes.get(idx, []),
            "taxacres_candidates": [a["val"] for a in acres],
            "centroid_wgs": [round(g_wgs.centroid.x, 7), round(g_wgs.centroid.y, 7)],
            "geometry": mapping(g_wgs),
        })

    # Summary
    n_lbl = sum(1 for p in out_polys if len(p["lot_labels"]) == 1)
    n_multi = sum(1 for p in out_polys if len(p["lot_labels"]) > 1)
    n_unlbl = sum(1 for p in out_polys if len(p["lot_labels"]) == 0)
    print(
        f"{sheet}: resid={max(resid):.2f}ft tp={len(tp_raw)} drop_road={dropped_roads} "
        f"drop_grey={dropped_grey} active={len(out_polys)} | lbl1={n_lbl} multi={n_multi} "
        f"unlbl={n_unlbl} leader={leader_matches} unassigned_tok={len(still_unassigned)}"
    )
    if n_multi:
        for p in out_polys:
            if len(p["lot_labels"]) > 1:
                print(f"    MULTI seq={p['seqno']} ac={p['geom_area_acres']:.3f} labels={p['lot_labels']} via={p['lot_labels_via']}")
    if still_unassigned:
        print(f"    UNASSIGNED ({len(still_unassigned)}):", [(t["text"], round(t["pt_sp"][0]), round(t["pt_sp"][1])) for t in still_unassigned[:20]])

    return {
        "sheet": sheet,
        "geopdf_resid_ft_max": round(float(max(resid)), 3),
        "dropped_roads": dropped_roads,
        "dropped_grey": dropped_grey,
        "n_active": len(out_polys),
        "unassigned_tokens": [
            {
                "text": t["text"],
                "lon": round(tr_to_wgs.transform(*t["pt_sp"])[0], 7),
                "lat": round(tr_to_wgs.transform(*t["pt_sp"])[1], 7),
            }
            for t in still_unassigned
        ],
        "parcels": out_polys,
    }


def main():
    C.ensure_dirs()
    result = {"sheets": {}}
    for sh in C.ALL_SHEETS:
        result["sheets"][sh] = extract_sheet(sh)
    with open(C.EXTRACTED_JSON, "w") as f:
        json.dump(result, f)
    print(f"Wrote {C.EXTRACTED_JSON}")


if __name__ == "__main__":
    main()
