"""Merge labeled per-sheet polygons across all 29 Van Buren sheets with zero overlap & tax-roll join.

Priority order:
  1. Small/detailed subdivision insets (3A, 12B, 18B, 18C)
  2. Urban 1"=100' sheets (12A, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25)
  3. Rural 1"=500' sheets (1..11)

Enforces:
  * Exact clip to TIGER town boundary (vanburen_boundary.geojson)
  * Zero pairwise overlap (lower-priority sheets differenced against accepted union)
  * Multi-part lot merging (same sheet + same lot_norm separated by brook/road, or match-line splits)
  * Interior-hole sliver guard (fills thin accidental inter-sheet sliver gaps while keeping real ROWs)
  * Exact join to 2023-24 TRIO Real Estate Tax Commitment Book (tax_roll.json)
Outputs output/vanburen/parcels.geojsonl and output/vanburen/sheets/sheet_<S>.geojsonl.
"""
from __future__ import annotations
import json
import math
import os
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G

PRIORITY_SHEETS = [
    "3A", "12B", "18B", "18C",
    "12A", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11",
]


def _ensure_multi(g, min_area: float = 0.5):
    from shapely import make_valid
    g = make_valid(g).buffer(0)
    if g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return MultiPolygon([g]) if g.area > min_area else None
    if g.geom_type == "MultiPolygon":
        ps = [p for p in g.geoms if p.area > min_area]
        return MultiPolygon(ps) if ps else None
    if g.geom_type == "GeometryCollection":
        polys = [x for x in g.geoms if x.geom_type == "Polygon" and x.area > min_area]
        if not polys:
            return None
        return MultiPolygon(polys)
    return None


def _drop_tiny_parts(g, min_m2: float = 20.0):
    mp = _ensure_multi(g)
    if mp is None:
        return None
    kept = [p for p in mp.geoms if p.area >= min_m2]
    if not kept:
        return None
    return MultiPolygon(kept)


def _group_tax_roll(records: list[dict]) -> dict[str, list[dict]]:
    by_pid: dict[str, list[dict]] = {}
    for r in records:
        pid = r.get("parcelid")
        if pid:
            by_pid.setdefault(pid, []).append(r)
    for pid, lst in by_pid.items():
        lst.sort(key=lambda r: (-(r.get("total_value") or 0), -(r.get("taxacres") or 0), r.get("tax_account") or 0))
    return by_pid


def _merge_within_sheet(feats: list[dict], sheet: str, tr_by_pid: dict[str, list[dict]]) -> list[dict]:
    """Merge multi-part polygons carrying the same valid lot_norm on a single sheet."""
    is_rural = sheet in C.RURAL_SHEETS
    by_lot: dict[str, list[tuple[dict, object]]] = {}
    unlabeled: list[tuple[dict, object]] = []

    for ft in feats:
        p = ft["properties"]
        g = _ensure_multi(shape(ft["geometry"]))
        if g is None:
            continue
        lot = p.get("lot_norm")
        if lot:
            by_lot.setdefault(lot, []).append((p, g))
        else:
            unlabeled.append((p, g))

    merged: list[dict] = []
    max_gap_m = 250.0 if is_rural else 55.0

    for lot, items in by_lot.items():
        pid = f"{sheet}-{lot}"
        in_roll = pid in tr_by_pid
        roll_ac = sum((r.get("taxacres") or 0.0) for r in tr_by_pid[pid]) if in_roll else None
        if len(items) == 1:
            p0, g0 = items[0]
            merged.append({
                "sheet": sheet, "lot": lot, "parcelid": pid, "in_roll": in_roll,
                "ocr_raw": p0.get("ocr_raw"), "road_ov": p0.get("road_ov", 0.0),
                "geom": g0, "n_parts": 1, "confidence": "high" if in_roll else "medium",
                "notes": None,
            })
            continue

        # Sort biggest first; cluster pieces within max_gap_m or if combined area matches roll_ac better
        items.sort(key=lambda x: -x[1].area)
        tot_ac = sum(x[1].area for x in items) / G.SQM_PER_ACRE
        if in_roll and roll_ac and roll_ac > 0:
            big_ac = items[0][1].area / G.SQM_PER_ACRE
            err_tot = abs(math.log(max(tot_ac, 0.001) / roll_ac))
            err_big = abs(math.log(max(big_ac, 0.001) / roll_ac))
            if err_tot <= err_big + 0.15:
                u = _ensure_multi(unary_union([x[1] for x in items]))
                merged.append({
                    "sheet": sheet, "lot": lot, "parcelid": pid, "in_roll": True,
                    "ocr_raw": items[0][0].get("ocr_raw"), "road_ov": items[0][0].get("road_ov", 0.0),
                    "geom": u, "n_parts": len(items), "confidence": "high",
                    "notes": f"merged {len(items)} parts on sheet {sheet}",
                })
                continue
        # Otherwise cluster spatially (adjacent pieces across a brook or road)
        clusters: list[list[tuple[dict, object]]] = []
        for p, g in items:
            placed = False
            for cl in clusters:
                if any(g.distance(g2) <= max_gap_m for _, g2 in cl):
                    cl.append((p, g))
                    placed = True
                    break
            if not placed:
                clusters.append([(p, g)])
        # Largest / closest-to-roll_ac cluster gets the parcelid; others kept as unmatched
        if in_roll and roll_ac and roll_ac > 0:
            clusters.sort(key=lambda cl: abs(math.log(max(sum(x[1].area for x in cl) / G.SQM_PER_ACRE, 0.001) / roll_ac)))
        else:
            clusters.sort(key=lambda cl: -sum(x[1].area for x in cl))
        for ci, cl in enumerate(clusters):
            u = _ensure_multi(unary_union([x[1] for x in cl]))
            if ci == 0:
                merged.append({
                    "sheet": sheet, "lot": lot, "parcelid": pid, "in_roll": in_roll,
                    "ocr_raw": cl[0][0].get("ocr_raw"), "road_ov": cl[0][0].get("road_ov", 0.0),
                    "geom": u, "n_parts": len(cl), "confidence": "high" if in_roll else "medium",
                    "notes": f"merged {len(cl)} parts" if len(cl) > 1 else None,
                })
            else:
                merged.append({
                    "sheet": sheet, "lot": None, "parcelid": f"{sheet}-UNM-{len(merged)}", "in_roll": False,
                    "ocr_raw": cl[0][0].get("ocr_raw"), "road_ov": cl[0][0].get("road_ov", 0.0),
                    "geom": u, "n_parts": len(cl), "confidence": "low",
                    "notes": f"duplicate OCR lot {lot} (kept primary)",
                })

    # Keep unlabeled non-road polygons (could be tax-exempt, cemetery, or cutout filled later by another sheet)
    for idx, (p, g) in enumerate(unlabeled):
        raw = (p.get("ocr_raw") or "").upper()
        # Drop explicit water/road labels and "Part of Tax Map" cutouts so parent/detail sheet takes them cleanly
        if any(k in raw for k in ("PART OF TAX MAP", "TAX MAP", "SEE TAX", "ST. JOHN", "ST JOHN", "RIVER", "BROOK", "STREET", "ROAD")):
            continue
        if p.get("road_ov", 0.0) >= 0.65:
            continue
        merged.append({
            "sheet": sheet, "lot": None, "parcelid": f"{sheet}-UNL-{idx}", "in_roll": False,
            "ocr_raw": p.get("ocr_raw"), "road_ov": p.get("road_ov", 0.0),
            "geom": g, "n_parts": 1, "confidence": "low",
            "notes": "unlabeled polygon (no OCR lot)",
        })
    return merged


def _build_props(item: dict, tr_by_pid: dict[str, list[dict]], geom_utm) -> dict:
    pid = item["parcelid"]
    calc_ac = round(geom_utm.area / G.SQM_PER_ACRE, 3)
    sheets = sorted(set(item.get("source_sheets") or [item["sheet"]]))
    base = {
        "parcelid": pid,
        "map": item["sheet"],
        "lot": item.get("lot"),
        "source_sheet": item["sheet"],
        "source_sheets": sheets,
        "calcacres": calc_ac,
        "raw_label": item.get("ocr_raw"),
        "confidence": item.get("confidence", "low"),
        "notes": item.get("notes"),
        "source_url": C.sheet_source_url(item["sheet"]),
        "tax_roll_url": C.COMMITMENT_URL,
    }
    recs = tr_by_pid.get(pid) if item.get("in_roll") else None
    if recs:
        r0 = recs[0]
        tax_ac = sum(r["taxacres"] for r in recs if r.get("taxacres") is not None) if any(r.get("taxacres") is not None for r in recs) else None
        # Sum numeric values across multiple accounts sharing one parcelid (e.g. mobile homes on leased land)
        land_v = sum(r.get("land_value") or 0 for r in recs)
        bldg_v = sum(r.get("building_value") or 0 for r in recs)
        ex_v = sum(r.get("exempt_value") or 0 for r in recs)
        tot_v = sum(r.get("total_value") or 0 for r in recs)
        tax_a = round(sum(r.get("tax_amount") or 0.0 for r in recs), 2)
        ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        base.update({
            "tax_roll_match": "exact",
            "tax_account": r0["tax_account"],
            "map_lot_raw": r0["map_lot_raw"],
            "owner": r0["owner"],
            "owner_list": r0["owner_list"],
            "owner_street": r0["owner_street"],
            "owner_city": r0["owner_city"],
            "owner_state": r0["owner_state"],
            "owner_zip": r0["owner_zip"],
            "mailing_addr": r0["mailing_addr"],
            "situs_addr": r0["situs_addr"],
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": ex_v,
            "total_value": tot_v,
            "tax_amount": tax_a,
            "exemptions": sorted(set(e for r in recs for e in (r.get("exemptions") or []))) or None,
            "deed_ref": r0["deed_ref"],
            "book": r0["book"],
            "page": r0["page"],
            "sale_date": r0["sale_date"],
            "taxacres": round(tax_ac, 3) if tax_ac is not None else None,
            "area_ratio": ratio,
            "secondary_accounts": [
                {"tax_account": r["tax_account"], "owner": r["owner"], "total_value": r["total_value"], "taxacres": r["taxacres"]}
                for r in recs[1:]
            ] or None,
        })
    else:
        base.update({
            "tax_roll_match": "unmatched",
            "tax_account": None, "map_lot_raw": None, "owner": None, "owner_list": None,
            "owner_street": None, "owner_city": None, "owner_state": None, "owner_zip": None,
            "mailing_addr": None, "situs_addr": None,
            "land_value": None, "building_value": None, "exempt_value": None, "total_value": None,
            "tax_amount": None, "exemptions": None, "deed_ref": None, "book": None, "page": None, "sale_date": None,
            "taxacres": None, "area_ratio": None, "secondary_accounts": None,
        })
    return base


def _fill_interior_slivers(accepted: list[dict], bnd) -> int:
    """Interior-hole sliver guard: fill thin accidental holes (<1500 m2, mean_w < 6m, compact < 0.25)
    into the adjacent parcel sharing the longest perimeter."""
    u = unary_union([x["geom"] for x in accepted]).buffer(0)
    polys = [u] if u.geom_type == "Polygon" else [g for g in u.geoms if g.geom_type == "Polygon"]
    slivers = []
    for pg in polys:
        for ring in pg.interiors:
            hp = Polygon(ring)
            a, p = hp.area, hp.length
            if a <= 0 or p <= 0:
                continue
            mw = 2.0 * a / p
            comp = 4.0 * math.pi * a / (p * p)
            if a < 1500.0 and mw < 6.0 and comp < 0.25:
                slivers.append(hp)
    if not slivers:
        return 0
    tree = STRtree([x["geom"] for x in accepted])
    filled = 0
    for sl in slivers:
        best_i = None
        best_len = 0.0
        for idx in tree.query(sl.buffer(0.5)):
            L = accepted[idx]["geom"].boundary.intersection(sl.boundary.buffer(0.5)).length
            if L > best_len:
                best_len = L
                best_i = idx
        if best_i is not None and best_len > 0:
            ng = _ensure_multi(unary_union([accepted[best_i]["geom"], sl]))
            if ng is not None:
                accepted[best_i]["geom"] = ng
                filled += 1
    return filled


def main():
    C.ensure_dirs()
    bnd = G.load_boundary_utm()
    tr = json.load(open(C.TAX_ROLL_JSON))
    tr_by_pid = _group_tax_roll(tr["records"])
    lab_dir = os.path.join(C.WORK_DIR, "labeled_polys")

    # Pass 1: merge within each sheet, then collect matched first (high priority), unlabeled last!
    sheet_items: dict[str, list[dict]] = {}
    for s in PRIORITY_SHEETS:
        feats = G.read_geojsonl(os.path.join(lab_dir, f"map_{s}.geojsonl"))
        sheet_items[s] = _merge_within_sheet(feats, s, tr_by_pid)
        # Export per-sheet GeoJSONL (EPSG:4326)
        s_out = []
        for it in sheet_items[s]:
            g = it["geom"]
            if g is None or g.is_empty:
                continue
            s_out.append({
                "type": "Feature",
                "properties": _build_props(it, tr_by_pid, g),
                "geometry": mapping(G.to_geo(g)),
            })
        G.write_geojsonl(C.sheet_polys_path(s), s_out)

    # Pass 2: cross-sheet zero-overlap assembly using fast STRtree spatial difference
    # (three waves: matched roll lots -> unmatched labeled lots -> uncovered unlabeled lots)
    accepted: list[dict] = []
    min_keep_m2 = 25.0

    def _subtract_existing(g, existing_geoms: list, tree_pair, min_m2: float):
        if not existing_geoms:
            return g
        tree, geoms = tree_pair
        hits = [geoms[i] for i in tree.query(g) if g.intersects(geoms[i])]
        if not hits:
            return g
        u_hit = unary_union(hits).buffer(0)
        return _drop_tiny_parts(g.difference(u_hit), min_m2)

    def run_wave(pred, rural_min: float, urban_min: float, post_rural: float, post_urban: float):
        # Rebuild STRtree once per sheet (tiny & O(n log n)!)
        for s in PRIORITY_SHEETS:
            is_rural = s in C.RURAL_SHEETS
            cur_geoms = [x["geom"] for x in accepted]
            tree_pair = (STRtree(cur_geoms), cur_geoms) if cur_geoms else None
            # Also track newly accepted within this sheet
            for it in sheet_items[s]:
                if not pred(it):
                    continue
                g = _drop_tiny_parts(it["geom"].intersection(bnd), rural_min if is_rural else urban_min)
                if g is None:
                    continue
                if tree_pair is not None:
                    g = _subtract_existing(g, cur_geoms, tree_pair, post_rural if is_rural else post_urban)
                    if g is None:
                        continue
                it["geom"] = g
                it["source_sheets"] = [s]
                accepted.append(it)

    run_wave(lambda it: bool(it["in_roll"]), min_keep_m2, min_keep_m2, 80.0, min_keep_m2)
    run_wave(lambda it: (not it["in_roll"]) and bool(it.get("lot")), 400.0, 60.0, 600.0, 80.0)
    # Only keep genuinely substantial uncovered unlabeled polygons (likely exempt/civic lots, NOT tiny road specks)
    run_wave(lambda it: (not it["in_roll"]) and (not it.get("lot")) and it.get("road_ov", 0.0) < 0.45,
             2000.0, 250.0, 2400.0, 300.0)

    def _run_zero_overlap(items: list[dict]) -> tuple[list[dict], int]:
        cleaned = []
        for it in items:
            g = _ensure_multi(it["geom"])
            if g is not None:
                it["geom"] = g
                cleaned.append(it)
        tree = STRtree([x["geom"] for x in cleaned])
        n_fixed = 0
        for i in range(len(cleaned)):
            gi = cleaned[i]["geom"]
            if gi is None:
                continue
            for j in tree.query(gi):
                if j <= i or cleaned[j]["geom"] is None:
                    continue
                gj = cleaned[j]["geom"]
                if gi.intersects(gj):
                    try:
                        inter = gi.intersection(gj)
                        if inter.area > 0.2:
                            ng = _ensure_multi(gj.difference(gi))
                            if ng is not None and ng.area >= 1.0:
                                cleaned[j]["geom"] = ng
                                n_fixed += 1
                            else:
                                cleaned[j]["geom"] = None
                    except Exception:
                        from shapely import make_valid
                        gi = _ensure_multi(make_valid(gi))
                        gj = _ensure_multi(make_valid(gj))
                        cleaned[i]["geom"] = gi
                        ng = _ensure_multi(gj.difference(gi)) if (gi and gj) else None
                        cleaned[j]["geom"] = ng if (ng and ng.area >= 1.0) else None
                        n_fixed += 1
        return [x for x in cleaned if x["geom"] is not None and not x["geom"].is_empty], n_fixed

    # First enforce zero overlap, THEN fill genuine interior sliver holes, THEN verify zero overlap once more
    accepted, n_fix1 = _run_zero_overlap(accepted)
    n_filled = 0
    for _pass in range(2):
        u = unary_union([x["geom"] for x in accepted]).buffer(0)
        polys_u = [u] if u.geom_type == "Polygon" else [g for g in u.geoms if g.geom_type == "Polygon"]
        slivers = []
        for pg in polys_u:
            for ring in pg.interiors:
                hp = Polygon(ring).buffer(0)
                a, p = hp.area, hp.length
                if a <= 0 or p <= 0:
                    continue
                mw = 2.0 * a / p
                comp = 4.0 * math.pi * a / (p * p)
                # Fill tiny pixel/linework gaps (< 80 m2) OR thin inter-sheet slivers (< 5000 m2, mw < 8m, comp < 0.25)
                if a < 80.0 or (a < 5000.0 and mw < 8.0 and comp < 0.25):
                    slivers.append(hp)
        if not slivers:
            break
        tree_s = STRtree([x["geom"] for x in accepted])
        pass_filled = 0
        for sl in slivers:
            best_i = None
            best_len = 0.0
            for idx in tree_s.query(sl.buffer(0.4)):
                try:
                    L = accepted[idx]["geom"].boundary.intersection(sl.boundary.buffer(0.4)).length
                except Exception:
                    L = 0.0
                if L > best_len:
                    best_len = L
                    best_i = idx
            if best_i is not None and best_len > 0:
                ng = _ensure_multi(unary_union([accepted[best_i]["geom"], sl]))
                if ng is not None:
                    accepted[best_i]["geom"] = ng
                    pass_filled += 1
        n_filled += pass_filled
        if pass_filled == 0:
            break
        accepted, _ = _run_zero_overlap(accepted)
    print(f"Interior-hole sliver guard filled {n_filled} slivers")

    final_items, n_fixed = _run_zero_overlap(accepted)
    print(f"Strict zero-overlap pass trimmed {n_fix1}+{n_fixed} pairs; final features: {len(final_items)}")

    out_feats = []
    from shapely import make_valid
    for it in final_items:
        g_utm = _ensure_multi(it["geom"].intersection(bnd))
        if g_utm is None or g_utm.area < 1.0:
            continue
        props = _build_props(it, tr_by_pid, g_utm)
        g_geo = G.to_geo(g_utm)
        if not g_geo.is_valid:
            g_geo = _ensure_multi(make_valid(g_geo), min_area=1e-12)
        else:
            g_geo = _ensure_multi(g_geo, min_area=1e-12)
        if g_geo is None or g_geo.is_empty:
            continue
        out_feats.append({"type": "Feature", "properties": props, "geometry": mapping(g_geo)})
    G.write_geojsonl(C.PARCELS_GEOJSONL, out_feats)
    n_m = sum(1 for f in out_feats if f["properties"]["tax_roll_match"] == "exact")
    tot_ac = sum(f["properties"]["calcacres"] for f in out_feats)
    print(f"Wrote {C.PARCELS_GEOJSONL}: {len(out_feats)} parcels ({n_m} matched), {tot_ac:.1f} ac")


if __name__ == "__main__":
    main()
