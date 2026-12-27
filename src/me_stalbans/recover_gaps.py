"""World-space gap recovery for St. Albans, ME cross-sheet & dashed-matchline parcels.

Reads output/stalbans/parcels.geojsonl (clean inset-first per-sheet pass) and recovers
all remaining land polygons inside (cousub_utm - claimed_union - tiger_water) by
polygonizing the combined EPSG:26919 line network from all 32 sheets' raw vectors
(boundary_048 + roads + shoreline + town_bdy + raw_048 dash chains) plus cousub_utm.boundary
and tiger_water.boundary.

Also removes tiny circular north-arrow holes (compact >= 0.92, area < 3500 m2).
Labels recovered gap polygons using transformed floating lw=0.48 label strokes from
the owning sheet(s) via local glm-ocr (<= 4 workers, SHA1 cached), reconciles the full
2026 commitment book, and enforces the strict WGS84 7-dp zero-overlap guard.
"""
from __future__ import annotations
import concurrent.futures
import json
import math
import os
import re
from collections import Counter
from shapely import STRtree, make_valid
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
from shapely.ops import polygonize, unary_union
import config as C
import geo_utils as G
from label_sheet import (
    _clean_lot_text,
    _cluster_strokes,
    _load_roll_by_map,
    _lot_score,
    _ocr_image,
    _render_stroke_cluster,
    canonical_lot_alias,
)
from clip_merge import _build_roll_lookup, _pick_primary_and_secondary, _zero_overlap_guard_geo


def _apply_tf_list(pts, tf: dict):
    cx, cy, th, tx, ty, m_per_pt = tf["cx"], tf["cy"], tf["theta_rad"], tf["tx"], tf["ty"], tf["m_per_pt"]
    ca, sa = math.cos(th), math.sin(th)
    return [
        (
            (x - cx) * m_per_pt * ca - (-(y - cy) * m_per_pt) * sa + tx,
            (x - cx) * m_per_pt * sa + (-(y - cy) * m_per_pt) * ca + ty,
        )
        for x, y in pts
    ]


def _clean_poly(g, min_area_m2: float = 150.0) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    polys = []
    if isinstance(g, Polygon):
        polys = [g]
    elif isinstance(g, MultiPolygon):
        polys = list(g.geoms)
    elif hasattr(g, "geoms"):
        for sub in g.geoms:
            if isinstance(sub, Polygon):
                polys.append(sub)
            elif isinstance(sub, MultiPolygon):
                polys.extend(sub.geoms)
    kept = []
    for p in polys:
        if p.area < min_area_m2:
            continue
        ints = []
        for ring in p.interiors:
            hp = Polygon(ring)
            a = hp.area
            comp = (4.0 * math.pi * a / (hp.length * hp.length)) if (a > 0 and hp.length > 0) else 0.0
            # Drop non-parcel sliver holes AND circular north-arrow glyph holes (< 3500 m2, compact >= 0.90)
            if a < 200.0 or comp < 0.25 or (a < 3500.0 and comp >= 0.90):
                continue
            ints.append(ring)
        p2 = Polygon(p.exterior, ints)
        if not p2.is_valid:
            p2 = make_valid(p2)
        if isinstance(p2, Polygon) and p2.area >= min_area_m2:
            kept.append(p2)
        elif isinstance(p2, MultiPolygon):
            kept.extend([sub for sub in p2.geoms if sub.area >= min_area_m2])
    return MultiPolygon(kept) if kept else None


def _is_tiny_circle_or_glyph(pts: list) -> bool:
    if len(pts) < 4:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    max_dim = max(max(xs) - min(xs), max(ys) - min(ys))
    if max_dim <= 9.0:
        return True
    # North arrow circle (~14-20 pt diameter, closed!)
    if max_dim <= 24.0 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1.0:
        p = Polygon(pts)
        if p.is_valid and p.area > 0 and p.length > 0:
            comp = 4.0 * math.pi * p.area / (p.length * p.length)
            if comp >= 0.85:
                return True
    return False


def _bridge_world_dangles(lines: list[LineString], max_snap_m: float = 4.0, max_ray_m: float = 28.0) -> list[LineString]:
    if not lines:
        return []
    tree = STRtree(lines)
    n_counts = {}
    def _key(xy):
        return (round(xy[0], 0), round(xy[1], 0))
    for ls in lines:
        c = ls.coords
        for p in (c[0], c[-1]):
            k = _key(p)
            n_counts[k] = n_counts.get(k, 0) + 1

    bridges = []
    eps = []
    for i, ls in enumerate(lines):
        if ls.length < 18.0:
            continue
        c = list(ls.coords)
        for end_idx in (0, -1):
            p = c[end_idx]
            if n_counts.get(_key(p), 0) > 1:
                continue
            pt = Point(p)
            best_d = max_snap_m
            best_q = None
            for j in tree.query(pt.buffer(max_snap_m)):
                if j == i:
                    continue
                other = lines[j]
                if other.length < 10.0:
                    continue
                d = other.distance(pt)
                if 0.05 < d <= best_d:
                    best_d = d
                    best_q = other.interpolate(other.project(pt))
            if best_q is not None:
                bridges.append(LineString([p, (best_q.x, best_q.y)]))
                continue
            prev = c[1] if end_idx == 0 else c[-2]
            dx, dy = p[0] - prev[0], p[1] - prev[1]
            ln = math.hypot(dx, dy)
            if ln >= 1.0:
                ux, uy = dx / ln, dy / ln
                eps.append((p[0], p[1], i, ux, uy))
                # Forward ray to nearest wall within max_ray_m
                bd, bq = max_ray_m, None
                for j in tree.query(pt.buffer(max_ray_m)):
                    if j == i:
                        continue
                    other = lines[j]
                    if other.length < 20.0:
                        continue
                    d = other.distance(pt)
                    if 0.05 < d <= bd:
                        q = other.interpolate(other.project(pt))
                        vx, vy = q.x - p[0], q.y - p[1]
                        vl = math.hypot(vx, vy)
                        if vl > 0 and (vx * ux + vy * uy) / vl > 0.70:
                            bd, bq = d, q
                if bq is not None:
                    bridges.append(LineString([p, (bq.x, bq.y)]))

    # Collinear endpoint-to-endpoint bridge (<= 65 m, dot > 0.94) to seal wide dashed matchlines
    if eps:
        ep_pts = [Point(e[0], e[1]) for e in eps]
        ep_tree = STRtree(ep_pts)
        used = set()
        for a, (ax, ay, ai, aux, auy) in enumerate(eps):
            if a in used:
                continue
            best, best_d = None, 65.0
            for b in ep_tree.query(Point(ax, ay).buffer(65.0)):
                if b <= a or b in used:
                    continue
                bx, by, bi, bux, buy = eps[b]
                if bi == ai:
                    continue
                d = math.hypot(bx - ax, by - ay)
                if d < 0.5 or d > best_d:
                    continue
                vx, vy = (bx - ax) / d, (by - ay) / d
                if (aux * vx + auy * vy) > 0.94 and (bux * (-vx) + buy * (-vy)) > 0.94:
                    best_d = d
                    best = b
            if best is not None:
                used.add(a)
                used.add(best)
                bridges.append(LineString([(ax, ay), (eps[best][0], eps[best][1])]))
    return bridges


def main():
    tf_all = json.load(open(C.TRANSFORMS_JSON))["sheets"]
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_work(cousub_geo)
    roll_by_map = _load_roll_by_map()
    roll, by_key, alias_to_canon = _build_roll_lookup()

    wpath = os.path.join(C.REF_DIR, "tiger_water.geojson")
    wgeoms = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(wpath))["features"]] if os.path.exists(wpath) else []
    water_utm = unary_union(wgeoms) if wgeoms else None

    # 1. Load existing 1,922 clean features and strip any tiny north-arrow circular holes!
    existing = G.read_geojsonl(C.PARCELS_GEOJSONL)
    items = []
    cleaned_holes = 0
    for ft in existing:
        p = ft["properties"]
        gu = G.to_work(shape(ft["geometry"]))
        before_h = sum(len(poly.interiors) for poly in (gu.geoms if hasattr(gu, "geoms") else [gu]) if isinstance(poly, Polygon))
        gu2 = _clean_poly(gu, min_area_m2=120.0)
        if gu2 is None:
            continue
        after_h = sum(len(poly.interiors) for poly in gu2.geoms)
        cleaned_holes += max(0, before_h - after_h)
        items.append({
            "sheet": p["map"],
            "lot": p.get("lot"),
            "label_raw": p.get("label_raw"),
            "label_verified": bool(p.get("label_verified", False)),
            "source_sheets": p.get("source_sheets") or [f"MAP-{p['map']}"],
            "geom_utm": gu2,
            "geom_geo": G.to_geo(gu2),
            "is_recovered": False,
        })
    print(f"Loaded {len(items)} existing parcels (removed {cleaned_holes} sliver/north-arrow circular holes)")

    claimed_union = unary_union([it["geom_utm"] for it in items])

    # 2. Collect ALL rural sheets' structural lines in EPSG:26919 + boundary edges of claimed_union!
    world_lines: list[LineString] = []
    road_lines_w: list[LineString] = []
    sheet_strokes_pdf: dict[str, list] = {}
    all_stroke_records = []  # (sheet, mid_utm, strokes_pdf)

    # Prefer rural sheets for big gap fills (plus insets' roads/shorelines to seal edges cleanly)
    for s in C.RURAL_SHEETS + C.INSET_SHEETS:
        raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_raw.json")))
        tf = tf_all[s]
        for pts in raw["boundary_048"]:
            if _is_tiny_circle_or_glyph(pts):
                continue
            wp = _apply_tf_list(pts, tf)
            ls = LineString(wp)
            if ls.length >= 4.0 and ls.is_valid:
                world_lines.append(ls)
        for pts in raw["roads"]:
            wp = _apply_tf_list(pts, tf)
            ls = LineString(wp)
            if ls.length >= 4.0 and ls.is_valid:
                world_lines.append(ls)
                road_lines_w.append(ls)
        for pts in raw.get("shoreline", []):
            wp = _apply_tf_list(pts, tf)
            ls = LineString(wp)
            if ls.length >= 4.0 and ls.is_valid:
                world_lines.append(ls)
        for pts in raw.get("town_bdy", []):
            wp = _apply_tf_list(pts, tf)
            ls = LineString(wp)
            if ls.length >= 8.0 and ls.is_valid:
                world_lines.append(ls)
        # Keep ALL 32 sheets' floating label strokes (rural + insets!) for OCR inside gap polygons
        pdata = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_polys.json")))
        for st in pdata["label_strokes_pt"]:
            wst = _apply_tf_list(st, tf)
            mx = sum(q[0] for q in wst) / len(wst)
            my = sum(q[1] for q in wst) / len(wst)
            all_stroke_records.append((s, Point(mx, my), st))

    # Add town boundary + water boundaries + claimed parcel boundaries to seal every gap!
    def _add_bdy(g):
        if g is None or g.is_empty:
            return
        b = g.boundary
        if isinstance(b, LineString):
            world_lines.append(b)
        elif hasattr(b, "geoms"):
            for sub in b.geoms:
                if isinstance(sub, LineString) and sub.length >= 2.0:
                    world_lines.append(sub)

    _add_bdy(cousub_utm)
    _add_bdy(water_utm)
    # Clip world_lines to cousub_utm.buffer(200) to avoid giant outer artifacts
    cbuf = cousub_utm.buffer(200.0)
    world_lines = [ls for ls in world_lines if ls.intersects(cbuf)]

    print(f"World-space polygonizing {len(world_lines)} lines across all 32 sheets...", flush=True)
    bridges = _bridge_world_dangles(world_lines, max_snap_m=4.0, max_ray_m=28.0)
    print(f"  added {len(bridges)} world-space bridges", flush=True)
    # Include existing parcel boundaries inside the union so gaps partition cleanly
    _add_bdy(claimed_union)
    u = unary_union(world_lines + bridges)
    raw_gap_polys = list(polygonize(u))
    print(f"  polygonize produced {len(raw_gap_polys)} total faces", flush=True)

    road_buf = unary_union(road_lines_w).buffer(4.0) if road_lines_w else None

    # Keep only faces NOT already claimed (< 50% covered by claimed_union) and NOT permanent water!
    gap_cands = []
    for p in raw_gap_polys:
        if p.area < 400.0:  # >= 0.1 ac
            continue
        pc = _clean_poly(p.intersection(cousub_utm), min_area_m2=400.0)
        if pc is None:
            continue
        ov = pc.intersection(claimed_union)
        if not ov.is_empty and ov.area / pc.area >= 0.25:
            # Subtract claimed area and keep meaningful unclaimed chunk (>= 0.15 ac = 600 m2)!
            pc = _clean_poly(pc.difference(claimed_union), min_area_m2=600.0)
            if pc is None:
                continue
        if water_utm is not None and not water_utm.is_empty:
            wi = pc.intersection(water_utm)
            if not wi.is_empty:
                if wi.area / pc.area >= 0.55:
                    continue
                if wi.area >= 5000.0:
                    pc = _clean_poly(pc.difference(water_utm), min_area_m2=600.0)
                    if pc is None:
                        continue
        # Filter road corridors (thin strips hugging roads)
        for sub in pc.geoms:
            if sub.area < 500.0:
                continue
            half_w = sub.area / max(1e-6, sub.length / 2.0)
            if road_buf is not None:
                rf = sub.boundary.intersection(road_buf).length / max(1e-6, sub.length)
                if rf >= 0.50 and half_w <= 18.0:
                    continue
                if rf >= 0.70 and half_w <= 28.0:
                    continue
            # Also drop ultra-thin boundary slivers (half_w < 5 m and area < 2000 m2)
            if sub.area < 2000.0 and half_w < 5.0:
                continue
            gap_cands.append(sub)

    print(f"  kept {len(gap_cands)} unclaimed gap polygons ({sum(p.area for p in gap_cands)/G.SQM_PER_ACRE:.1f} ac)", flush=True)

    # 3. Assign candidate rural sheet & run glm-ocr on floating strokes inside each gap polygon!
    st_pts = [r[1] for r in all_stroke_records]
    st_tree = STRtree(st_pts) if st_pts else None

    tasks = []  # (gi, sheet, ci, img, ns, bh)
    gap_meta = []
    for gi, gp in enumerate(gap_cands):
        hits_by_sheet: dict[str, list] = {}
        if st_tree is not None:
            inner = gp.buffer(-3.0) if gp.area > 4000.0 else gp
            if inner.is_empty:
                inner = gp
            for idx in st_tree.query(gp):
                s, pt, st_pdf = all_stroke_records[int(idx)]
                if inner.contains(pt):
                    hits_by_sheet.setdefault(s, []).append(st_pdf)
        area_ac = gp.area / G.SQM_PER_ACRE
        # Cluster strokes per sheet and enqueue OCR
        blobs = []
        for s, s_strokes in hits_by_sheet.items():
            clusters = _cluster_strokes(s_strokes, gap_x=4.8, gap_y=2.4)
            for ci, cl in enumerate(clusters):
                cs = [s_strokes[k] for k in cl]
                xs = [pt[0] for st in cs for pt in st]
                ys = [pt[1] for st in cs for pt in st]
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                if max(bw, bh) < 1.8 or bw > 48.0 or bh > 24.0 or bh < 2.2:
                    continue
                if len(cs) == 1 and bh < 1.4:
                    continue
                if bw / max(0.5, bh) > 7.5:
                    continue
                im = _render_stroke_cluster(cs)
                blobs.append({"sheet": s, "ci": ci, "ns": len(cs), "bh": bh})
                tasks.append((gi, s, ci, im, len(cs), bh))
        # Default sheet = sheet with most floating strokes inside, else nearest existing parcel
        best_s = max(hits_by_sheet.items(), key=lambda kv: len(kv[1]))[0] if hits_by_sheet else None
        gap_meta.append({"geom": gp, "area_ac": area_ac, "blobs": blobs, "default_sheet": best_s})

    prompt = "Transcribe the exact text (digits, optional hyphen and letter) visible in this image. Output only the characters, with no extra words."
    ocr_res = {}
    if tasks:
        print(f"  running glm-ocr on {len(tasks)} stroke clusters inside gap polygons...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            futs = {ex.submit(_ocr_image, t[3], prompt): t for t in tasks}
            for fut in concurrent.futures.as_completed(futs):
                gi, s, ci, _, _, _ = futs[fut]
                rt = fut.result()
                ocr_res[(gi, s, ci)] = (rt, _clean_lot_text(rt))

    # Nearest existing parcel fallback sheet lookup for unlabeled slivers
    ex_geoms = [it["geom_utm"] for it in items]
    ex_tree = STRtree(ex_geoms)

    # Track already-claimed canonical keys from existing items so gap polygons prefer UNLINKED roll keys!
    existing_keys = set()
    for it in items:
        if it["lot"]:
            existing_keys.add(f"{it['sheet']}-{it['lot']}")
            existing_keys.add(f"{it['sheet']}-{canonical_lot_alias(it['lot'])}")

    recovered_items = []
    n_rec_verified = 0
    for gi, gm in enumerate(gap_meta):
        gp = gm["geom"]
        best = None
        for b in gm["blobs"]:
            s, ci = b["sheet"], b["ci"]
            rt, cl = ocr_res.get((gi, s, ci), ("", None))
            if not cl:
                continue
            lot_map = roll_by_map.get(s, {})
            sc = _lot_score(cl, gm["area_ac"], lot_map, True, b["ns"])
            # Bonus if that (sheet, lot) is NOT already claimed by an existing polygon!
            if (cl in lot_map or canonical_lot_alias(cl) in lot_map) and f"{s}-{cl}" not in existing_keys and f"{s}-{canonical_lot_alias(cl)}" not in existing_keys:
                sc += 8.0
            if best is None or sc > best[0]:
                best = (sc, s, cl, rt)
        if best:
            _, s_win, lot_win, rt_win = best
            lot_map = roll_by_map.get(s_win, {})
            ver = bool(lot_win in lot_map or canonical_lot_alias(lot_win) in lot_map)
            if ver:
                n_rec_verified += 1
        else:
            s_win = gm["default_sheet"]
            if not s_win:
                # Pick nearest existing rural parcel's sheet
                nearest_i = ex_tree.nearest(gp.representative_point())
                s_win = items[int(nearest_i)]["sheet"]
            lot_win, rt_win, ver = None, None, False

        gu = _clean_poly(gp, min_area_m2=400.0)
        if gu is None:
            continue
        recovered_items.append({
            "sheet": s_win,
            "lot": lot_win,
            "label_raw": rt_win,
            "label_verified": ver,
            "source_sheets": [f"MAP-{s_win}", "world_gap_recovery"],
            "geom_utm": gu,
            "geom_geo": G.to_geo(gu),
            "is_recovered": True,
        })

    print(f"  recovered {len(recovered_items)} gap polygons ({n_rec_verified} verified in 2026 roll)")

    # 4. Combine existing + recovered, run strict WGS84 7-dp zero-overlap guard, join tax roll!
    # Keep existing items FIRST so they ALWAYS win any boundary rounding overlap against recovered gaps!
    all_items = items + recovered_items
    all_items = _zero_overlap_guard_geo(all_items)
    for it in all_items:
        it["area_ac"] = G.geodesic_area_acres(it["geom_geo"])

    def _resolve_ck(s: str, lot: str | None) -> str | None:
        if not lot:
            return None
        ck = f"{s}-{lot}"
        if ck in by_key:
            return ck
        al = f"{s}-{canonical_lot_alias(lot)}"
        return alias_to_canon.get(al, ck)

    key_groups: dict[str, list[int]] = {}
    for idx, it in enumerate(all_items):
        if it["lot"]:
            ck = _resolve_ck(it["sheet"], it["lot"])
            it["_ck"] = ck
            key_groups.setdefault(ck, []).append(idx)
        else:
            it["_ck"] = None

    for ck, idxs in key_groups.items():
        if len(idxs) > 1 and ck in by_key:
            exp_ac = by_key[ck][0].get("taxacres")
            if exp_ac and exp_ac > 0:
                idxs.sort(key=lambda i: abs(math.log(max(1e-4, all_items[i]["area_ac"] / exp_ac))))
            else:
                idxs.sort(key=lambda i: -all_items[i]["area_ac"])

    used_parcelids: Counter[str] = Counter()
    claimed_primary: set[int] = set()
    primary_idx_for_ck = {ck: idxs[0] for ck, idxs in key_groups.items()}

    # Carry label_cands from per-sheet labeled JSONs (matched via centroid containment)
    sheet_cands: dict[str, list[tuple[Polygon, list[dict]]]] = {}
    for s in C.ALL_SHEETS:
        ld = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{s}_labeled.json")))
        tf = tf_all[s]
        c_list = []
        for p in ld["polygons"]:
            if not p.get("label_cands"):
                continue
            ext = _apply_tf_list(p["exterior_pt"], tf)
            rp = Polygon(ext).representative_point()
            c_list.append((rp, p["label_cands"]))
        sheet_cands[s] = c_list

    features = []
    for idx, it in enumerate(all_items):
        s = it["sheet"]
        lot = it["lot"]
        calc_ac = round(it["area_ac"], 3)
        ck = it["_ck"]

        primary_rec = None
        sec_recs = []
        match_type = "unmatched"
        note = "Recovered via world-space cross-sheet gap closure" if it.get("is_recovered") else None

        if ck and ck in by_key and primary_idx_for_ck.get(ck) == idx:
            lot = ck.split("-", 1)[1]
            primary_rec, sec_recs = _pick_primary_and_secondary(by_key[ck], claimed_primary)
            if primary_rec is not None:
                match_type = "exact"
            else:
                match_type = "multi_lot_part"
                sec_recs = by_key[ck]
                note = f"Part of multi-lot acct {by_key[ck][0]['account']} ({by_key[ck][0]['map_lot_raw']})"
        elif ck and ck in by_key and primary_idx_for_ck.get(ck) != idx:
            note = f"Duplicate map label {ck}; kept primary on closer-area polygon"

        if lot:
            base_pid = f"M{s}-{lot}"
            used_parcelids[base_pid] += 1
            pid = base_pid if used_parcelids[base_pid] == 1 else f"{base_pid}~P{used_parcelids[base_pid]}"
        else:
            base_pid = f"M{s}-UNL"
            used_parcelids[base_pid] += 1
            pid = f"{base_pid}-{used_parcelids[base_pid]:03d}"

        tax_ac = primary_rec["taxacres"] if primary_rec else None
        area_ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        sec_json = [
            {
                "account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "owner": r["owner"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "is_on_leased": r.get("is_on_leased", False),
            }
            for r in sec_recs
        ] if sec_recs else None

        props = {
            "parcelid": pid,
            "map": s,
            "lot": lot,
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_type,
            "tax_account": primary_rec["account"] if primary_rec else None,
            "map_lot_raw": primary_rec["map_lot_raw"] if primary_rec else (sec_recs[0]["map_lot_raw"] if sec_recs else None),
            "owner": primary_rec["owner"] if primary_rec else (sec_recs[0]["owner"] if sec_recs else None),
            "mailing_addr": primary_rec["mailing_addr"] if primary_rec else None,
            "situs_addr": primary_rec["situs_addr"] if primary_rec else None,
            "land_value": primary_rec["land_value"] if primary_rec else None,
            "building_value": primary_rec["building_value"] if primary_rec else None,
            "exempt_value": primary_rec["exempt_value"] if primary_rec else None,
            "total_value": primary_rec["total_value"] if primary_rec else None,
            "tax_amount": primary_rec["tax_amount"] if primary_rec else None,
            "exemptions": primary_rec["exemptions"] if (primary_rec and primary_rec["exemptions"]) else None,
            "deed_ref": primary_rec["deed_ref"] if primary_rec else None,
            "secondary_accounts": sec_json,
            "source_sheets": it["source_sheets"],
            "label_raw": it["label_raw"],
            "label_verified": it["label_verified"],
            "note": note,
            "source_page": 1,
            "source_url": C.SHEETS[s]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        features.append(G.feature(it["geom_geo"], props))

    # Post-pass: attach unlinked accounts whose exact lot number appears inside label_cands
    # of a single unsplit multi-lot polygon on the SAME sheet (e.g. private ROW/easement/stream)!
    n_unsplit_attached = 0
    for ft in features:
        p = ft["properties"]
        s = p["map"]
        gu = G.to_work(shape(ft["geometry"]))
        cands_set = set()
        for rp, clist in sheet_cands.get(s, []):
            if gu.contains(rp):
                for c in clist:
                    if c.get("clean"):
                        cands_set.add(c["clean"])
                        cands_set.add(canonical_lot_alias(c["clean"]))
        if not cands_set:
            continue
        sec_list = list(p["secondary_accounts"] or [])
        sec_accts = {x["account"] for x in sec_list}
        for cl in sorted(cands_set):
            ck = _resolve_ck(s, cl)
            if not ck or ck not in by_key:
                continue
            for r in by_key[ck]:
                if r["account"] in claimed_primary or r["account"] in sec_accts:
                    continue
                tac = r.get("taxacres") or 0.0
                # Sanity guard: polygon should be reasonably big enough to contain this unsplit lot
                if tac > 0 and p["calcacres"] < max(0.08, 0.55 * tac):
                    continue
                sec_list.append({
                    "account": r["account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "total_value": r["total_value"],
                    "tax_amount": r["tax_amount"],
                    "taxacres": r["taxacres"],
                    "is_on_leased": r.get("is_on_leased", False),
                    "link_reason": "unsplit_multi_lot_face",
                })
                claimed_primary.add(r["account"])
                sec_accts.add(r["account"])
                n_unsplit_attached += 1
        if sec_list:
            p["secondary_accounts"] = sec_list
            if p["tax_roll_match"] == "unmatched":
                p["note"] = (p["note"] + "; " if p["note"] else "") + "Unsplit multi-lot face"

    # Strip any microscopic post-rounding interior pinhole (< 200 m2 or compact < 0.25)
    pinholes_stripped = 0
    for ft in features:
        g = shape(ft["geometry"])
        gu = G.to_work(g)
        polys = list(gu.geoms) if hasattr(gu, "geoms") else [gu]
        changed = False
        new_polys = []
        for poly in polys:
            if not isinstance(poly, Polygon):
                continue
            kept_ints = []
            for ring in poly.interiors:
                hp = Polygon(ring)
                a = hp.area
                comp = (4.0 * math.pi * a / (hp.length * hp.length)) if (a > 0 and hp.length > 0) else 0.0
                if a < 200.0 or comp < 0.25:
                    changed = True
                    pinholes_stripped += 1
                else:
                    kept_ints.append(ring)
            new_polys.append(Polygon(poly.exterior, kept_ints))
        if changed and new_polys:
            ft["geometry"] = G.feature(G.round_geom_7dp(G.to_geo(MultiPolygon(new_polys))), {})["geometry"]
    print(f"  attached {n_unsplit_attached} unsplit multi-lot secondary accounts; stripped {pinholes_stripped} pinholes")

    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    for s in C.ALL_SHEETS:
        sub = [ft for ft in features if ft["properties"]["map"] == s]
        G.write_geojsonl(os.path.join(C.PARCELS_BY_SHEET_DIR, f"MAP-{s}.geojsonl"), sub)
    print(f"Wrote {len(features)} features ({sum(f['properties']['calcacres'] for f in features):.1f} ac) to {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
