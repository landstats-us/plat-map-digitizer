"""Stage 4: Project all 7 digitized Lagrange sheets to NAD83 / UTM 19N using georef.json,
clip to TIGER 2024 town boundary (cosbidfp=2301937760), resolve cross-sheet and seam
overlaps (exact-roll-match first, labeled first, smallest first planar partition -> ZERO overlaps),
dissolve genuine multi-part lots sharing canonical (map, lot) into single MultiPolygons,
remove non-parcel interior holes (text counters / map symbols sliver guard),
join 2026 Commitment Book attributes, compute GRS80 geodesic areas, and write
output/lagrange/parcels.geojsonl + per-sheet GeoJSONLs.
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key


def _tx_ring_px_to_utm(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)[:, :2]
    hom = np.column_stack([arr, np.ones(len(arr))])
    utm = hom @ np.array(tr["px_to_utm"], dtype=np.float64)
    return utm.tolist()


def _clean_utm_poly(g, min_area_m2: float = 120.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_area_m2]
    return MultiPolygon(parts) if parts else None


def _build_tax_roll_index(tax_roll: dict):
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        ck = rec.get("canonical_key")
        lk = rec.get("loose_key")
        if ck:
            exact_idx.setdefault(ck, []).append(rec)
        if lk:
            loose_idx.setdefault(lk, []).append(rec)

    def sort_key(r):
        is_sec = 1 if (r.get("is_unit_only") or r.get("is_personal_only")) else 0
        has_land = 0 if ((r.get("land_value") or 0) > 0 or (r.get("tree_growth_value") or 0) > 0) else 1
        has_ac = 0 if (r.get("taxacres") or 0) > 0 else 1
        return (is_sec, has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx):
        for k in d:
            d[k].sort(key=sort_key)
    return exact_idx, loose_idx


def _lookup_tax_roll(map_s: str, lot: str | None, exact_idx: dict, loose_idx: dict):
    if not lot:
        return "unmatched", []
    ck = canonical_map_lot(map_s, lot)
    if ck and ck in exact_idx:
        return "exact", exact_idx[ck]
    lk = loose_lot_key(map_s, lot)
    if lk and lk in loose_idx:
        return "loose", loose_idx[lk]
    return "unmatched", []


def run():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    # Optional per-sheet polygon masks in town_ft (none needed beyond clean overlap partition)
    raw_items = []
    for s in C.ALL_SHEETS:
        poly_path = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        if not os.path.exists(poly_path):
            continue
        data = json.load(open(poly_path))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef["sheets"][s]

        for p in data["parcels"]:
            ext = _tx_ring_px_to_utm(p["rings"][0], tr)
            holes = [_tx_ring_px_to_utm(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
            except Exception:
                continue
            g = _clean_utm_poly(g)
            if g is None:
                continue
            g_clip = _clean_utm_poly(g.intersection(cousub_utm))
            if g_clip is None:
                continue
            if g_clip.area < 0.12 * g.area and g_clip.area < 800.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            tmap = str(lbl.get("map") or s)
            lot = lbl.get("lot")
            map_ac = lbl.get("acres")
            ck = canonical_map_lot(tmap, lot) if lot else None
            in_roll = bool(ck and ck in exact_idx)
            if not lot and map_ac is None and g_clip.area < 400.0:
                continue
            raw_items.append({
                "sheet": s,
                "owner_map": tmap,
                "src_id": p["id"],
                "geom_utm": g_clip,
                "orig_area": g_clip.area,
                "lot": lot,
                "canonical_key": ck,
                "in_roll": in_roll,
                "map_acres": map_ac,
                "label_raw": lbl.get("raw", ""),
                "label_verified": bool(lbl.get("verified", False)),
                "source_page": C.SHEETS[s]["page"],
                "source_url": C.SHEETS[s]["url"],
            })

    print(f"Pre-partition polygons: {len(raw_items)}", flush=True)

    # Disjoint planar partition: exact tax-roll match first, then labeled first, then smallest first.
    # This cleanly resolves cross-sheet overlaps without losing small village lots to huge tracts.
    raw_items.sort(key=lambda r: (0 if r["in_roll"] else (1 if r["lot"] else 2), r["orig_area"]))
    kept = []
    kept_geoms = []
    tree = None
    for item in raw_items:
        g = item["geom_utm"]
        if kept_geoms:
            if len(kept_geoms) % 50 == 0 or tree is None:
                tree = STRtree(kept_geoms)
            cand_idx = list(tree.query(g))
            hits = [kept_geoms[i] for i in cand_idx if kept_geoms[i].intersects(g)]
            rebuilt_len = (len(kept_geoms) // 50) * 50
            for i in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[i].intersects(g):
                    hits.append(kept_geoms[i])
            if hits:
                g = _clean_utm_poly(g.difference(unary_union(hits)), min_area_m2=120.0)
                if g is None or g.area < 120.0:
                    continue
                if g.area < 0.18 * item["orig_area"] and g.area < 800.0:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint polygons: {len(kept)}", flush=True)

    # Dissolve genuine multi-part lots sharing the same canonical_key — WITH a guard
    # preventing unrelated misread single-digit fragments (e.g. '7-1', '5-2') from being
    # merged into a distant parcel across the sheet.
    grouped: dict[str, list[dict]] = {}
    unlabeled_items: list[dict] = []
    for item in kept:
        if item["canonical_key"]:
            grouped.setdefault(item["canonical_key"], []).append(item)
        else:
            unlabeled_items.append(item)

    merged_items: list[dict] = []
    n_dissolved = 0
    n_split_dups = 0
    for ck, items in grouped.items():
        if len(items) > 1:
            recs = exact_idx.get(ck, [])
            roll_ac = max((r["taxacres"] or 0.0) for r in recs) if recs else 0.0
            items_by_area = sorted(items, key=lambda x: -x["geom_utm"].area)
            anchor = (
                min(items, key=lambda x: abs(np.log(max(1e-3, (x["geom_utm"].area / 4046.8564224) / roll_ac))))
                if roll_ac > 0
                else items_by_area[0]
            )
            to_merge = [anchor]
            extras = []
            cur_ac = anchor["geom_utm"].area / 4046.8564224
            for it in items:
                if it is anchor:
                    continue
                it_ac = it["geom_utm"].area / 4046.8564224
                dist = anchor["geom_utm"].distance(it["geom_utm"])
                is_po_tract = ck.startswith("2-1-")
                if is_po_tract or dist <= 250.0 or (roll_ac > 0 and (cur_ac + it_ac) <= 1.85 * roll_ac):
                    to_merge.append(it)
                    cur_ac += it_ac
                else:
                    extras.append(it)
            if len(to_merge) > 1:
                n_dissolved += 1
            geom = _clean_utm_poly(unary_union([it["geom_utm"] for it in to_merge]), min_area_m2=120.0)
            if geom is not None:
                m_sorted = sorted(to_merge, key=lambda x: -x["geom_utm"].area)
                map_ac = next((it["map_acres"] for it in m_sorted if it["map_acres"] is not None), None)
                merged_items.append({
                    "sheet": m_sorted[0]["owner_map"],
                    "lot": m_sorted[0]["lot"],
                    "canonical_key": ck,
                    "geom_utm": geom,
                    "map_acres": map_ac,
                    "label_raw": " | ".join(dict.fromkeys(it["label_raw"] for it in m_sorted if it["label_raw"])),
                    "label_verified": any(it["label_verified"] for it in m_sorted),
                    "n_parts": len(to_merge),
                    "source_page": m_sorted[0]["source_page"],
                    "source_url": m_sorted[0]["source_url"],
                })
            for ex in extras:
                n_split_dups += 1
                merged_items.append({**ex, "lot": None, "canonical_key": None, "n_parts": 1})
        else:
            it = items[0]
            merged_items.append({**it, "sheet": it["owner_map"], "n_parts": 1})

    for it in unlabeled_items:
        merged_items.append({**it, "n_parts": 1})

    print(
        f"After dissolving {n_dissolved} multi-part lots (unlinked {n_split_dups} spurious distant dups): "
        f"{len(merged_items)} parcel features",
        flush=True,
    )

    # Interior-hole sliver guard: remove spurious interior holes caused by closed text-digit
    # counters ('0', '6', '8', '9') or map symbols — keep ONLY holes containing another parcel
    # polygon (or genuinely huge unmapped lakes/blocks >= 5000 m2).
    all_u = [it["geom_utm"] for it in merged_items]
    u_tree = STRtree(all_u)
    holes_removed = 0
    for idx, it in enumerate(merged_items):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.5).intersects(all_u[j])
                    for j in u_tree.query(hp)
                )
                if has_parcel or hp.area >= 5000.0:
                    keep_h.append(h)
                else:
                    holes_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts), min_area_m2=120.0) or g
    print(f"Interior-hole sliver guard: removed {holes_removed} non-parcel interior holes", flush=True)

    # Final WGS84 export with strict zero-overlap disjointness:
    # round to 7 dp FIRST and difference against already-rounded WGS84 polygons
    # so PostGIS/Shapely geodesic overlap is literally 0 (> 1 m2).
    features = []
    unlabeled_seq: dict[str, int] = {}
    matched_accounts = set()
    by_sheet: dict[str, list[dict]] = {s: [] for s in C.ALL_SHEETS}

    merged_items.sort(
        key=lambda it: (
            0 if (it.get("canonical_key") and it["canonical_key"] in exact_idx) else (1 if it.get("lot") else 2),
            it["geom_utm"].area,
        )
    )
    wgs_kept = []
    wgs_tree = None

    for item in merged_items:
        s = item["sheet"]
        g_wgs = G.to_geo(item["geom_utm"])
        if not g_wgs.is_valid:
            g_wgs = g_wgs.buffer(0)
        g_geo = G.clean_wgs84(g_wgs.intersection(cousub_geo))
        if wgs_kept:
            import shapely as _shp
            for _pass in range(3):
                if len(wgs_kept) % 40 == 0 or wgs_tree is None:
                    wgs_tree = STRtree(wgs_kept)
                rebuilt = (len(wgs_kept) // 40) * 40
                cand = list(wgs_tree.query(g_geo))
                hits = [wgs_kept[i] for i in cand if wgs_kept[i].intersects(g_geo)]
                for i in range(rebuilt, len(wgs_kept)):
                    if wgs_kept[i].intersects(g_geo):
                        hits.append(wgs_kept[i])
                if not hits:
                    break
                u_hits = unary_union(hits) if _pass == 0 else unary_union([h.buffer(5e-7 * _pass) for h in hits])
                g_geo = G.clean_wgs84(_shp.difference(g_geo, u_hits, grid_size=1e-7))
                if G.to_multipolygon(g_geo) is None:
                    break
                ov = any(G.geodesic_area_m2(g_geo.intersection(h)) > 0.5 for h in hits if g_geo.intersects(h))
                if not ov:
                    break
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.03:
            continue
        wgs_kept.append(mp)
        lot = item["lot"]
        map_ac = item["map_acres"]

        match_kind, recs = _lookup_tax_roll(s, lot, exact_idx, loose_idx)
        primary = recs[0] if recs else None
        secondary = []
        for r in recs[1:]:
            secondary.append({
                "account": r["account"],
                "owner": r["owner"],
                "map_lot_raw": r["map_lot_raw"],
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "tree_growth_value": r["tree_growth_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "deed_ref": r["deed_ref"],
            })
        for r in recs:
            matched_accounts.add(r["account"])

        book_ac = primary["taxacres"] if primary else None
        tax_ac = book_ac if book_ac is not None else map_ac
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None

        if item.get("canonical_key"):
            parcelid = item["canonical_key"]
        elif lot:
            parcelid = f"{s}-{lot}"
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        props = {
            "parcelid": parcelid,
            "map": s,
            "lot": lot,
            "taxacres": tax_ac,
            "map_acres": map_ac,
            "calcacres": round(calc_ac, 3),
            "area_ratio": ratio,
            "tax_roll_match": match_kind,
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "owner": primary["owner"] if primary else None,
            "mailing_addr": primary["mailing_addr"] if primary else None,
            "situs_addr": primary["situs_addr"] if primary else None,
            "land_value": primary["land_value"] if primary else None,
            "building_value": primary["building_value"] if primary else None,
            "tree_growth_value": primary["tree_growth_value"] if primary else None,
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "secondary_accounts": secondary if secondary else None,
            "label_raw": item["label_raw"],
            "label_verified": item["label_verified"],
            "source_page": item["source_page"],
            "source_url": item["source_url"],
            "tax_roll_url": tax_roll["source_url"],
        }
        feat = {
            "type": "Feature",
            "properties": props,
            "geometry": mapping(mp),
        }
        features.append(feat)
        by_sheet.setdefault(s, []).append(feat)

    features.sort(key=lambda f: (int(f["properties"]["map"]) if f["properties"]["map"].isdigit() else 99, f["properties"]["parcelid"]))

    # Final strict zero-overlap verification & cleanup pass on the exact rounded WGS84 coords
    # (eliminates any sub-5 m2 diagonal-vertex precision-snap slivers across seam polygons).
    import shapely as _shp
    geoms_final = [shape(f["geometry"]) for f in features]
    for _cleanup in range(3):
        f_tree = STRtree(geoms_final)
        fixed = 0
        for i in range(len(geoms_final)):
            gi = geoms_final[i]
            for j in f_tree.query(gi):
                if j <= i:
                    continue
                gj = geoms_final[j]
                inter = G.to_multipolygon(gi.intersection(gj))
                if inter is not None and G.geodesic_area_m2(inter) > 0.5:
                    # Subtract from the larger polygon (protects smaller/village lots)
                    if geoms_final[i].area >= geoms_final[j].area:
                        victim, cutter = i, j
                    else:
                        victim, cutter = j, i
                    diff = G.to_multipolygon(G.clean_wgs84(_shp.make_valid(geoms_final[victim].difference(geoms_final[cutter].buffer(1e-6)))))
                    if diff is not None:
                        if not diff.is_valid:
                            diff = G.to_multipolygon(diff.buffer(0))
                        if diff is not None:
                            geoms_final[victim] = diff
                            features[victim]["geometry"] = mapping(diff)
                            features[victim]["properties"]["calcacres"] = round(G.geodesic_area_acres(diff), 3)
                            fixed += 1
                    gi = geoms_final[i]
        if fixed == 0:
            break
    # Rebuild per-sheet grouping from finalized features
    by_sheet = {s: [] for s in C.ALL_SHEETS}
    for ft in features:
        by_sheet.setdefault(ft["properties"]["map"], []).append(ft)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s in C.ALL_SHEETS:
        sfeats = sorted(by_sheet.get(s, []), key=lambda f: f["properties"]["parcelid"])
        G.write_geojsonl(sfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{s}.geojsonl"))

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL} | "
        f"tax-roll linked: {n_linked} parcels, {len(matched_accounts)}/{tax_roll['n_accounts']} accounts",
        flush=True,
    )


if __name__ == "__main__":
    run()
