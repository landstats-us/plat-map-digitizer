"""Extract pure vector parcel polygons + Tahoma-Bold lot labels from all 22 Frenchville Tax Map PDFs."""
from __future__ import annotations
from collections import defaultdict
import json
import os
import re
import numpy as np
import pymupdf
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, snap, unary_union
import config as C
from geo_utils import geodesic_area_acres, to_geo, write_geojsonl

# Matches '1', '12', '1 A', '1A', '22 H-1', '16 G-1', '60 C', '118', etc.
LOT_LABEL_RE = re.compile(r"^(\d{1,3})(?:\s*([A-Z](?:-\d+)?))?$")
# Excluded pure strings that could match bold font accidentally
EXCLUDE_SUBSTR = ("book", "page", "map", "lot", "tax", "scale", "feet", "ave", "rd", "st", "route", "rte", "sad", "school", "town", "river", "brook", "park", "island", "inc", "llc", "trust")


def _is_lot_brown(c) -> bool:
    return bool(c) and abs(c[0] - 0.659) < 0.025 and abs(c[1] - 0.439) < 0.025 and abs(c[2]) < 0.025


def _load_zones() -> dict[str, object]:
    with open(C.SHEET_ZONES_GEOJSON) as f:
        d = json.load(f)
    return {ft["properties"]["sheet"]: shape(ft["geometry"]) for ft in d["features"]}


def _load_georef() -> dict:
    with open(C.GEOREF_JSON) as f:
        return json.load(f)


def _extend_line(ls: LineString, ext_m: float = 5.0) -> LineString:
    coords = list(ls.coords)
    if len(coords) < 2:
        return ls
    dx0, dy0 = coords[0][0] - coords[1][0], coords[0][1] - coords[1][1]
    L0 = (dx0 * dx0 + dy0 * dy0) ** 0.5
    p_start = (coords[0][0] + dx0 / L0 * ext_m, coords[0][1] + dy0 / L0 * ext_m) if L0 > 1e-6 else coords[0]
    dx1, dy1 = coords[-1][0] - coords[-2][0], coords[-1][1] - coords[-2][1]
    L1 = (dx1 * dx1 + dy1 * dy1) ** 0.5
    p_end = (coords[-1][0] + dx1 / L1 * ext_m, coords[-1][1] + dy1 / L1 * ext_m) if L1 > 1e-6 else coords[-1]
    return LineString([p_start] + coords + [p_end])


def _extract_annot_split_lines_utm(pdf_path: str, aff6: list[float], sheet_id: str) -> list[LineString]:
    """Extract official town-assessor post-2023 split Line annotations (gold, black, and Sheet 8 red 60C box)."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    out = []
    ext_m = 6.0 if sheet_id in C.INSET_SHEETS else 20.0
    for a in (pg.annots() or []):
        if a.type[1] != "Line":
            continue
        verts = a.vertices
        if not verts or len(verts) != 2:
            continue
        if verts[0][0] > 2310 or verts[1][0] > 2310:
            continue
        L_pt = ((verts[1][0] - verts[0][0]) ** 2 + (verts[1][1] - verts[0][1]) ** 2) ** 0.5
        if L_pt < 20.0:
            continue
        col = a.colors.get("stroke") or []
        if len(col) != 3:
            continue
        is_gold = col[0] > 0.9 and 0.65 < col[1] < 0.9 and col[2] < 0.15
        is_black = col[0] < 0.1 and col[1] < 0.1 and col[2] < 0.1
        is_s8_red = (sheet_id == "8" and col[0] > 0.8 and col[1] < 0.25 and L_pt > 45.0)
        if not (is_gold or is_black or is_s8_red):
            continue
        le = a.line_ends or (0, 0)
        if le and (le[0] != 0 or le[1] != 0):
            continue
        if sheet_id == "8" and is_black and L_pt < 80.0:
            continue
        if sheet_id in ("2", "6", "7"):
            continue
        ls = affine_transform(LineString([(verts[0][0], -verts[0][1]), (verts[1][0], -verts[1][1])]), aff6)
        out.append(_extend_line(ls, ext_m=ext_m))
    doc.close()
    return out


def _extract_sheet8_black_split_lines_utm(pdf_path: str, aff6: list[float]) -> list[LineString]:
    """Sheet 8 separates lots 59 / 59C / 60 with solid black w=1.0 vector lines."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    out = []
    for d in pg.get_drawings():
        c = d.get("color")
        w = d.get("width") or 0
        dash = d.get("dashes") or ""
        if c and all(x < 0.05 for x in c) and 0.8 <= w <= 1.2 and dash in ("[] 0", "") and not d.get("fill"):
            for it in d["items"]:
                if it[0] == "l":
                    p0, p1 = it[1], it[2]
                    if 1150 <= p0.x <= 1560 and 1080 <= p0.y <= 1360 and 1150 <= p1.x <= 1560 and 1080 <= p1.y <= 1360:
                        ls = affine_transform(LineString([(p0.x, -p0.y), (p1.x, -p1.y)]), aff6)
                        if ls.length > 15.0:
                            out.append(_extend_line(ls, ext_m=8.0))
    doc.close()
    return out


def _extract_lot_lines_utm(pdf_path: str, aff6: list[float], sheet_id: str = "") -> list[LineString]:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    lines = []
    # Check if w=2.0 exists; always prefer w=2.0 to avoid duplicate double-stroke
    drawings = pg.get_drawings()
    has_w2 = any(_is_lot_brown(d.get("color")) and abs((d.get("width") or 0) - 2.0) < 0.25 for d in drawings)
    for d in drawings:
        if not _is_lot_brown(d.get("color")):
            continue
        if has_w2 and abs((d.get("width") or 0) - 2.0) >= 0.25:
            continue
        for it in d["items"]:
            kind = it[0]
            if kind == "l":
                p0, p1 = it[1], it[2]
                lines.append(LineString([(p0.x, -p0.y), (p1.x, -p1.y)]))
            elif kind == "c":
                p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
                seg = []
                for k in range(5):
                    t = k / 4.0
                    mt = 1.0 - t
                    seg.append((
                        mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x,
                        -(mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y),
                    ))
                lines.append(LineString(seg))
            elif kind == "qu":
                # PyMuPDF Quad stores (ul, ur, ll, lr); ring order is ul -> ur -> lr -> ll -> ul
                q = it[1]
                ring = [
                    (q.ul.x, -q.ul.y),
                    (q.ur.x, -q.ur.y),
                    (q.lr.x, -q.lr.y),
                    (q.ll.x, -q.ll.y),
                    (q.ul.x, -q.ul.y),
                ]
                lines.append(LineString(ring))
            elif kind == "re":
                r = it[1]
                ring = [(r.x0, -r.y0), (r.x1, -r.y0), (r.x1, -r.y1), (r.x0, -r.y1), (r.x0, -r.y0)]
                lines.append(LineString(ring))
    doc.close()
    return [affine_transform(ls, aff6) for ls in lines if ls.length > 0.01]


def _extract_closed_polys_utm(pdf_path: str, aff6: list[float], zone_utm) -> list[Polygon]:
    """Extract individual closed brown w=2.0 drawings as polygons (handles nested lots without gaps)."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    drawings = pg.get_drawings()
    has_w2 = any(_is_lot_brown(d.get("color")) and abs((d.get("width") or 0) - 2.0) < 0.25 for d in drawings)
    zone_buf = zone_utm.buffer(30.0)
    polys = []
    for d in drawings:
        if not _is_lot_brown(d.get("color")):
            continue
        if has_w2 and abs((d.get("width") or 0) - 2.0) >= 0.25:
            continue
        its = d["items"]
        if len(its) == 1 and its[0][0] == "qu":
            q = its[0][1]
            ring = [(q.ul.x, -q.ul.y), (q.ur.x, -q.ur.y), (q.lr.x, -q.lr.y), (q.ll.x, -q.ll.y), (q.ul.x, -q.ul.y)]
            p = affine_transform(Polygon(ring), aff6)
            if p.is_valid and p.area > 4.0 and p.intersects(zone_buf):
                polys.append(p)
            continue
        if len(its) == 1 and its[0][0] == "re":
            r = its[0][1]
            ring = [(r.x0, -r.y0), (r.x1, -r.y0), (r.x1, -r.y1), (r.x0, -r.y1), (r.x0, -r.y0)]
            p = affine_transform(Polygon(ring), aff6)
            if p.is_valid and p.area > 4.0 and p.intersects(zone_buf):
                polys.append(p)
            continue
        # Walk chained subpaths
        subpaths = []
        cur = []
        for it in its:
            if it[0] == "l":
                a = (it[1].x, -it[1].y)
                b = (it[2].x, -it[2].y)
                if not cur or abs(a[0] - cur[-1][0]) > 0.5 or abs(a[1] - cur[-1][1]) > 0.5:
                    if cur:
                        subpaths.append(cur)
                    cur = [a]
                cur.append(b)
            elif it[0] == "c":
                p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
                a = (p0.x, -p0.y)
                if not cur or abs(a[0] - cur[-1][0]) > 0.5 or abs(a[1] - cur[-1][1]) > 0.5:
                    if cur:
                        subpaths.append(cur)
                    cur = [a]
                for k in range(1, 5):
                    t = k / 4.0
                    mt = 1.0 - t
                    cur.append((
                        mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x,
                        -(mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y),
                    ))
        if cur:
            subpaths.append(cur)
        for sp in subpaths:
            if len(sp) >= 4 and abs(sp[0][0] - sp[-1][0]) < 1.0 and abs(sp[0][1] - sp[-1][1]) < 1.0:
                sp[-1] = sp[0]
                p = affine_transform(Polygon(sp), aff6)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty and p.area > 4.0 and p.intersects(zone_buf):
                    if p.geom_type == "Polygon":
                        polys.append(p)
                    elif p.geom_type == "MultiPolygon":
                        polys.extend([g for g in p.geoms if g.area > 4.0])
    doc.close()
    return polys


def _is_lot_font(font_name: str, size: float) -> bool:
    fl = (font_name or "").lower()
    if "tempus" in fl:  # corner tick numbers
        return False
    if "bold" in fl:
        return True
    # Catch PDF-markup / FreeText lot labels like 09-015E (Tahoma 18pt) or 10-022B (Tahoma 10pt)
    if "tahoma" in fl and size >= 9.5:
        return True
    return False


def _extract_lot_labels_utm(pdf_path: str, aff6: list[float], zone_utm, sheet_id: str, book_pids: set[str]) -> list[dict]:
    """Extract bold black lot labels (plus FreeText markup labels matching book) inside the sheet zone."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    raw_labels = []
    zone_buf = zone_utm.buffer(25.0)
    for blk in pg.get_text("dict")["blocks"]:
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            cand_spans = []
            for sp in ln["spans"]:
                font = sp["font"] or ""
                if not _is_lot_font(font, sp["size"]):
                    continue
                if sp["color"] != 0:
                    continue
                txt = sp["text"].strip()
                if not txt:
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                if x0 > 2315.0 or y0 > 1690.0 or y0 < 20.0 or x0 < 50.0:
                    continue
                is_bold = "bold" in font.lower()
                cand_spans.append((txt, sp["size"], x0, y0, x1, y1, is_bold))
            if not cand_spans:
                continue
            joined = re.sub(r"\s+", " ", " ".join(s[0] for s in cand_spans)).strip()
            cand_groups = []
            if len(cand_spans) > 1 and LOT_LABEL_RE.match(joined.upper().strip(".,")):
                x0 = min(s[2] for s in cand_spans)
                y0 = min(s[3] for s in cand_spans)
                x1 = max(s[4] for s in cand_spans)
                y1 = max(s[5] for s in cand_spans)
                cand_groups.append((joined.strip(".,"), cand_spans[0][1], (x0 + x1) * 0.5, -(y0 + y1) * 0.5, any(s[6] for s in cand_spans)))
            else:
                for txt, sz, x0, y0, x1, y1, is_bold in cand_spans:
                    if txt.lower() in EXCLUDE_SUBSTR:
                        continue
                    t_clean = txt.strip(".,").upper()
                    m = LOT_LABEL_RE.match(t_clean)
                    if not m:
                        continue
                    num = int(m.group(1))
                    if num == 0 or num > 250:
                        continue
                    cand_groups.append((t_clean, sz, (x0 + x1) * 0.5, -(y0 + y1) * 0.5, is_bold))

            for txt, sz, cx, cy, is_bold in cand_groups:
                pt = affine_transform(Point(cx, cy), aff6)
                if not zone_buf.contains(pt):
                    continue
                m = LOT_LABEL_RE.match(txt.upper())
                if not m:
                    continue
                num = int(m.group(1))
                suff = (m.group(2) or "").strip()
                norm_lot = f"{num} {suff}" if suff else str(num)
                pid = C.canonical_parcelid(sheet_id, norm_lot)
                # Non-bold spans (e.g. Tahoma regular) only accepted if size>=16 OR exact match in book_pids!
                if not is_bold and sz < 16.0 and pid not in book_pids:
                    continue
                raw_labels.append({
                    "raw": txt,
                    "lot": norm_lot,
                    "parcelid": pid,
                    "pt": pt,
                    "size": round(sz, 1),
                    "is_bold": is_bold,
                    "in_book": pid in book_pids,
                    "inside_zone": zone_utm.contains(pt),
                })
    doc.close()

    # Deduplicate identical labels sitting within 5m of each other (prefer bold)
    raw_labels.sort(key=lambda l: (not l["is_bold"], not l["in_book"], -l["size"]))
    dedup = []
    for lbl in raw_labels:
        if any(d["lot"] == lbl["lot"] and d["pt"].distance(lbl["pt"]) < 5.0 for d in dedup):
            continue
        dedup.append(lbl)
    return dedup


def _extract_zone_boundary_lines(zone_utm) -> list[LineString]:
    if zone_utm.geom_type == "Polygon":
        polys = [zone_utm]
    elif zone_utm.geom_type == "MultiPolygon":
        polys = list(zone_utm.geoms)
    else:
        polys = [g for g in zone_utm.geoms if g.geom_type == "Polygon"]
    out = []
    for p in polys:
        out.append(LineString(p.exterior.coords))
        for ring in p.interiors:
            out.append(LineString(ring.coords))
    return out


def extract_sheet(sheet_id: str, zones: dict, georef: dict, book_by_map: dict[str, set[str]]) -> dict:
    pdf_path = C.sheet_pdf_path(sheet_id)
    aff6 = georef["sheets"][sheet_id]["affine_pdf_flip_to_utm"]
    zone_utm = zones[sheet_id]
    zone_buf = zone_utm.buffer(30.0)

    # 1. Extract brown lot lines + official post-2023 split annotations in UTM
    mc = C.map_code(sheet_id)
    book_pids = book_by_map.get(mc, set())
    lot_lines = [ls for ls in _extract_lot_lines_utm(pdf_path, aff6, sheet_id) if ls.intersects(zone_buf)]
    annot_lines = _extract_annot_split_lines_utm(pdf_path, aff6, sheet_id)
    if sheet_id == "8":
        annot_lines.extend(_extract_sheet8_black_split_lines_utm(pdf_path, aff6))
    z_lines = _extract_zone_boundary_lines(zone_utm)

    # 2. Polygonize union of lot lines + annotation split lines + zone boundary
    all_lines = unary_union(lot_lines + annot_lines + z_lines)
    raw_polys = list(polygonize(all_lines))

    # Keep only polygons mostly inside zone_utm (exclude neighbor sheets outside the zone boundary)
    in_polys = []
    for p in raw_polys:
        if p.area < 4.0:  # < 4 m^2 (~43 sq ft) sliver
            continue
        rp = p.representative_point()
        if not zone_utm.contains(rp):
            ov = p.intersection(zone_utm).area / p.area
            if ov < 0.5:
                continue
            p = p.intersection(zone_utm)
            if p.area < 4.0:
                continue
        in_polys.append(p)

    # 3. Extract bold + book-matching FreeText lot labels inside zone_utm
    labels = _extract_lot_labels_utm(pdf_path, aff6, zone_utm, sheet_id, book_pids)
    labels = [l for l in labels if l["inside_zone"]]

    # 4. Assign labels to polygons
    poly_labels: dict[int, list[dict]] = defaultdict(list)
    unassigned_labels = []
    for lbl in labels:
        hit = None
        for i, p in enumerate(in_polys):
            if p.contains(lbl["pt"]):
                hit = i
                break
        if hit is not None:
            poly_labels[hit].append(lbl)
        else:
            best_i, best_d = None, 8.0
            for i, p in enumerate(in_polys):
                d = p.distance(lbl["pt"])
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i is not None:
                poly_labels[best_i].append(lbl)
            else:
                unassigned_labels.append(lbl)

    # 4b. Spillover reassignment:
    #     - For multi-label polygons, reassign any label whose taxacres strongly disagrees with the polygon
    #       (<= 10 ac) to an adjacent unlabeled polygon (<= 65m, area ratio 0.3..3.5x).
    #     - Also fix single-label tiny lots (< 2 ac) sitting on a giant (>10x) polygon with an unlabeled match nearby.
    book_acres = book_by_map.get("_acres", {})
    for i in list(poly_labels.keys()):
        ls = poly_labels[i]
        in_bk = [l for l in ls if l["in_book"]]
        cand_ls = list(in_bk or ls)
        p_area_ac = in_polys[i].area / 4046.8564224
        n_uniq = len(set(l["lot"] for l in cand_ls))
        if n_uniq == 1:
            tac0 = book_acres.get(cand_ls[0]["parcelid"])
            if tac0 is None or tac0 > 2.0 or p_area_ac / max(0.05, tac0) < 10.0:
                continue
        cand_ls.sort(key=lambda l: -(book_acres.get(l["parcelid"]) or 0.0))
        kept = []
        for idx_l, lbl in enumerate(cand_ls):
            tac = book_acres.get(lbl["parcelid"])
            # Keep largest matching lot on parent polygon if its size agrees reasonably
            if n_uniq > 1 and idx_l == 0 and (tac is None or p_area_ac / max(0.05, tac) <= 4.0):
                kept.append(lbl)
                continue
            if tac is None or tac > 10.0 or (n_uniq > 1 and abs(p_area_ac - tac) / max(0.05, tac) < 0.25):
                kept.append(lbl)
                continue
            best_j, best_score = None, 1e9
            for j, pu in enumerate(in_polys):
                if poly_labels.get(j):
                    continue
                uac = pu.area / 4046.8564224
                ratio = uac / max(0.02, tac)
                if not (0.3 <= ratio <= 3.5):
                    continue
                dist = pu.distance(lbl["pt"])
                if dist > 65.0:
                    continue
                score = dist + 20.0 * abs(np.log(max(0.05, ratio)))
                if score < best_score:
                    best_score = score
                    best_j = j
            if best_j is not None:
                poly_labels[best_j].append(lbl)
            else:
                kept.append(lbl)
        poly_labels[i] = kept

    # 5. Group polygons by assigned lot; filter stray non-book numbers inside a valid lot
    #    and for remaining multi-label polygons prefer the LARGEST-taxacres book lot (never alphabetical!).
    by_lot: dict[str, list] = defaultdict(list)
    unlabeled_polys = []
    multi_label_polys = []
    for i, p in enumerate(in_polys):
        ls = poly_labels.get(i, [])
        if not ls:
            unlabeled_polys.append(p)
            continue
        in_book_ls = [l for l in ls if l["in_book"]]
        if in_book_ls:
            ls = in_book_ls
        ls_sorted = sorted(ls, key=lambda l: (-(book_acres.get(l["parcelid"]) or -1.0), l["lot"]))
        uniq_ordered = []
        for l in ls_sorted:
            if l["lot"] not in uniq_ordered:
                uniq_ordered.append(l["lot"])
        if len(uniq_ordered) == 1:
            by_lot[uniq_ordered[0]].append((p, ls_sorted[0]["raw"], False))
        else:
            multi_label_polys.append((p, uniq_ordered, [l["pt"] for l in ls_sorted]))
            by_lot[uniq_ordered[0]].append((p, "/".join(uniq_ordered), True))

    # Build output GeoJSONL features in UTM (clip_merge will merge & reproject to 4326)
    feats = []
    for lot, items in sorted(by_lot.items()):
        geom = unary_union([it[0] for it in items])
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.geom_type == "Polygon":
            geom = MultiPolygon([geom])
        elif geom.geom_type != "MultiPolygon":
            polys = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
            if not polys:
                continue
            geom = MultiPolygon(polys)
        pid = C.canonical_parcelid(sheet_id, lot)
        raw_str = items[0][1]
        is_multi = any(it[2] for it in items)
        feats.append({
            "type": "Feature",
            "properties": {
                "sheet": sheet_id,
                "map": sheet_id,
                "lot": lot,
                "parcelid": pid,
                "label_raw": raw_str,
                "multi_label": is_multi,
                "area_utm_ac": round(geom.area / 4046.8564224, 3),
                "source_page": C.sheet_page_num(sheet_id),
            },
            "geometry": mapping(geom),
        })

    # Write unlabeled polygons separately for QA inspection (roads, rivers, missed lots!)
    unl_feats = [{
        "type": "Feature",
        "properties": {"sheet": sheet_id, "area_utm_ac": round(p.area / 4046.8564224, 3)},
        "geometry": mapping(p),
    } for p in unlabeled_polys]

    os.makedirs(C.SHEETS_DIR, exist_ok=True)
    write_geojsonl(os.path.join(C.SHEETS_DIR, f"sheet_{sheet_id}.geojsonl"), feats)
    write_geojsonl(os.path.join(C.SHEETS_DIR, f"sheet_{sheet_id}_unlabeled.geojsonl"), unl_feats)

    mc = C.map_code(sheet_id)
    extracted_pids = set(ft["properties"]["parcelid"] for ft in feats)
    book_pids = book_by_map.get(mc, set())
    matched = extracted_pids & book_pids
    missing = sorted(book_pids - extracted_pids)
    extra = sorted(extracted_pids - book_pids)

    stats = {
        "sheet": sheet_id,
        "zone_ac": round(zone_utm.area / 4046.8564224, 1),
        "raw_polys": len(in_polys),
        "labels": len(labels),
        "lots_extracted": len(feats),
        "unlabeled_polys": len(unlabeled_polys),
        "unlabeled_ac": round(sum(p.area for p in unlabeled_polys) / 4046.8564224, 1),
        "labeled_ac": round(sum(ft["properties"]["area_utm_ac"] for ft in feats), 1),
        "multi_label_polys": len(multi_label_polys),
        "multi_label_details": [ml[1] for ml in multi_label_polys],
        "unassigned_labels": [u["lot"] for u in unassigned_labels],
        "book_lots": len(book_pids),
        "book_matched": len(matched),
        "missing_from_map": missing,
        "extra_on_map": extra,
    }
    return stats


def run():
    zones = _load_zones()
    georef = _load_georef()
    with open(C.TAX_ROLL_JSON) as f:
        tr = json.load(f)
    book_by_map: dict[str, set[str]] = defaultdict(set)
    book_acres: dict[str, float] = {}
    for r in tr["records"]:
        if r["parcelid"]:
            mc = r["parcelid"].split("-")[0]
            book_by_map[mc].add(r["parcelid"])
            if r["taxacres"] is not None:
                book_acres[r["parcelid"]] = float(r["taxacres"])
    book_by_map["_acres"] = book_acres

    all_stats = []
    tot_book = tot_match = tot_ext = tot_multi = 0
    for sid in C.SHEETS:
        st = extract_sheet(sid, zones, georef, book_by_map)
        all_stats.append(st)
        tot_book += st["book_lots"]
        tot_match += st["book_matched"]
        tot_ext += st["lots_extracted"]
        tot_multi += st["multi_label_polys"]
        print(
            f"Sheet {sid:>2s}: zone={st['zone_ac']:6.1f}ac raw={st['raw_polys']:3d} "
            f"ext={st['lots_extracted']:3d} ({st['labeled_ac']:6.1f}ac) "
            f"unl={st['unlabeled_polys']:3d} ({st['unlabeled_ac']:5.1f}ac) "
            f"multi={st['multi_label_polys']:2d} "
            f"book={st['book_matched']:3d}/{st['book_lots']:3d} "
            f"miss={len(st['missing_from_map']):2d} extra={len(st['extra_on_map']):2d}"
        )
        if st["multi_label_details"]:
            print(f"    MULTI: {st['multi_label_details']}")
        if st["missing_from_map"]:
            print(f"    MISS : {st['missing_from_map'][:12]}")
        if st["extra_on_map"]:
            print(f"    EXTRA: {st['extra_on_map'][:12]}")
        if st["unassigned_labels"]:
            print(f"    UNASSIGNED_LBL: {st['unassigned_labels']}")

    print(f"\nTOTAL: extracted={tot_ext} lots, book_matched={tot_match}/{tot_book} ({100*tot_match/max(1,tot_book):.1f}%), multi_label_polys={tot_multi}")
    with open(os.path.join(C.WORK_DIR, "extract_summary.json"), "w") as f:
        json.dump(all_stats, f, indent=2)


if __name__ == "__main__":
    run()
