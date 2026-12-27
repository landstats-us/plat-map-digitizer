"""Stage 4: project all 12 digitized Vienna, ME panels to EPSG:26919 using
georef.json, exclude waterbody interiors (Overture water polygons), resolve
cross-panel overlaps with a strict disjoint planar partition (labeled-first,
smallest-first), dissolve multi-part lots (including cross-sheet P/O pieces),
remove spurious non-parcel interior holes (text counters/symbols/slivers), join
2018 Real Estate Tax Commitment attributes (exact + loose + pond/subdivision
suffix-aware), enforce strict WGS84 zero-overlap and zero sliver-hole guards,
and write output/vienna/parcels.geojsonl + per-map GeoJSONLs.
"""
from __future__ import annotations
import json
import os
import re
import sys
import numpy as np
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key

OVERRIDES_JSON = os.path.join(C.WORK_DIR, "label_overrides.json")
DROP_JSON = os.path.join(C.WORK_DIR, "drop_polys.json")


def _tx_ring_px_to_utm(ring_px, M):
    arr = np.asarray(ring_px, dtype=np.float64)[:, :2]
    hom = np.column_stack([arr, np.ones(len(arr))])
    return (hom @ M).tolist()


def _clean_utm_poly(g, min_area_m2: float = 80.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_area_m2]
    return MultiPolygon(parts) if parts else None


def _suffix_base_key(canonical_key: str | None) -> str | None:
    """Strip trailing pond/subdivision letter tags from a canonical key:
    '6-44-G' -> '6-44', '9-20-E' -> '9-20', '11-23-P' -> '11-23',
    '11-8-1P' -> '11-8-1', '10-27-F' -> '10-27', '11-0-V25+26' -> None."""
    if not canonical_key or "-" not in canonical_key:
        return None
    m, rest = canonical_key.split("-", 1)
    parts = rest.split("-")
    if len(parts) >= 2 and re.fullmatch(r"[A-Z]+", parts[-1]):
        return f"{m}-" + "-".join(parts[:-1])
    if len(parts) >= 2 and re.fullmatch(r"\d+[A-Z]+", parts[-1]):
        num = re.match(r"(\d+)", parts[-1]).group(1)
        return f"{m}-" + "-".join(parts[:-1] + [num])
    return None


def _build_tax_roll_index(tax_roll: dict):
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    suffix_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        ck = rec.get("canonical_key")
        lk = loose_lot_key(rec["map"], rec["lot"]) if (rec.get("map") and rec.get("lot")) else None
        if ck:
            exact_idx.setdefault(ck, []).append(rec)
            sb = _suffix_base_key(ck)
            if sb:
                suffix_idx.setdefault(sb, []).append(rec)
        if lk:
            loose_idx.setdefault(lk, []).append(rec)

    def sort_key(r):
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx, suffix_idx):
        for k in d:
            d[k].sort(key=sort_key)
    return exact_idx, loose_idx, suffix_idx


def _lookup_tax_roll(
    map_s: str,
    lot: str | None,
    calc_ac: float,
    exact_idx: dict,
    loose_idx: dict,
    suffix_idx: dict,
    used_accts: set[int],
):
    if not lot:
        return "unmatched", []
    ck = canonical_map_lot(map_s, lot)
    if ck and ck in exact_idx:
        return "exact", exact_idx[ck]
    lk = loose_lot_key(map_s, lot)
    if lk and lk in loose_idx:
        return "loose", loose_idx[lk]
    # Pond/subdivision suffix fallback (only if unambiguous OR area matches well)
    if ck and ck in suffix_idx:
        cands = [r for r in suffix_idx[ck] if r["account"] not in used_accts]
        if len(cands) == 1:
            r = cands[0]
            ac = r.get("taxacres")
            if ac is None or ac <= 0 or (0.20 <= calc_ac / ac <= 5.0):
                return "suffix", [r]
        elif len(cands) > 1:
            scored = []
            for r in cands:
                ac = r.get("taxacres")
                if ac and ac > 0:
                    ratio = calc_ac / ac
                    if 0.35 <= ratio <= 2.8:
                        scored.append((abs(np.log(ratio)), r))
            if scored:
                scored.sort(key=lambda t: t[0])
                # Accept only if best is clearly closer than runner-up (or sole plausible)
                if len(scored) == 1 or scored[0][0] < 0.5 * scored[1][0]:
                    return "suffix", [scored[0][1]]
    return "unmatched", []


def _load_water_union_utm():
    water_fc = json.load(open(C.WATER_GEO))
    polys = []
    for ft in water_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        if g.geom_type in ("Polygon", "MultiPolygon"):
            mp = G.to_multipolygon(g)
            if mp is not None:
                for p in mp.geoms:
                    if p.area >= 3000.0:
                        polys.append(p)
    return unary_union(polys) if polys else None


def run(clip_mode: str = "buffer"):
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx, suffix_idx = _build_tax_roll_index(tax_roll)
    overrides = json.load(open(OVERRIDES_JSON)) if os.path.exists(OVERRIDES_JSON) else {}
    drop_set = set(json.load(open(DROP_JSON))) if os.path.exists(DROP_JSON) else set()
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()
    water_utm = _load_water_union_utm()

    if clip_mode == "exact":
        clip_poly_utm = cousub_utm
    elif clip_mode == "buffer":
        clip_poly_utm = cousub_utm.buffer(25.0)
    else:
        clip_poly_utm = None

    raw_items = []
    dropped_water = 0
    dropped_manual = 0

    for panel in C.ALL_PANELS:
        poly_path = os.path.join(C.WORK_DIR, f"panel_{panel}.polys.json")
        if not os.path.exists(poly_path) or panel not in georef:
            continue
        data = json.load(open(poly_path))
        lbl_path = os.path.join(C.WORK_DIR, f"panel_{panel}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        M = np.array(georef[panel]["px_to_utm"], dtype=np.float64)
        base_map = C.PANELS[panel]["map"]

        for p in data["parcels"]:
            key = f"{panel}:{p['id']}"
            if key in drop_set:
                dropped_manual += 1
                continue
            ext = _tx_ring_px_to_utm(p["rings"][0], M)
            holes = [_tx_ring_px_to_utm(hr, M) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
            except Exception:
                continue
            g = _clean_utm_poly(g)
            if g is None:
                continue

            lbl = dict(labels.get(str(p["id"]), {}))
            if key in overrides:
                ov = overrides[key]
                if ov.get("drop"):
                    dropped_manual += 1
                    continue
                lbl.update(ov)
                lbl["verified"] = True

            lot = lbl.get("lot")
            target_map = str(lbl.get("map") or base_map)
            if lot and lot.startswith("PO:M"):
                mp_po = re.fullmatch(r"PO:M(\d+)-L(.+)", lot)
                if mp_po:
                    target_map = mp_po.group(1)
                    lot = mp_po.group(2)

            if water_utm is not None and not lbl.get("verified"):
                inter = g.intersection(water_utm)
                if not inter.is_empty and inter.area / max(1.0, g.area) >= 0.70:
                    dropped_water += 1
                    continue

            if clip_poly_utm is not None:
                g_clip = _clean_utm_poly(g.intersection(clip_poly_utm))
                if g_clip is None:
                    continue
                if g_clip.area < 0.15 * g.area and g_clip.area < 600.0:
                    continue
            else:
                g_clip = g

            map_ac = lbl.get("acres")
            if not lot and map_ac is None and g_clip.area < 250.0:
                continue

            raw_items.append({
                "panel": panel,
                "map": target_map,
                "base_map": base_map,
                "src_id": p["id"],
                "key": key,
                "geom_utm": g_clip,
                "orig_area": g_clip.area,
                "lot": lot,
                "map_acres": map_ac,
                "label_raw": lbl.get("raw", ""),
                "label_verified": bool(lbl.get("verified", False)),
                "source_page": C.PANELS[panel]["page"],
                "source_url": C.PDF_URL,
            })

    print(
        f"Pre-partition polygons: {len(raw_items)} "
        f"(dropped_water={dropped_water}, dropped_manual={dropped_manual})",
        flush=True,
    )

    # Disjoint planar partition: verified-first, labeled-first, smallest-first
    raw_items.sort(
        key=lambda r: (
            0 if r["label_verified"] else 1,
            0 if r["lot"] else 1,
            r["orig_area"],
        )
    )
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
                g = _clean_utm_poly(g.difference(unary_union(hits)), min_area_m2=80.0)
                if g is None:
                    continue
                if g.area < 0.20 * item["orig_area"] and g.area < 600.0:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint polygons: {len(kept)}", flush=True)

    # Dissolve genuine multi-part lots sharing (map, lot) into single MultiPolygons
    grouped: dict[tuple[str, str], list[dict]] = {}
    unlabeled_items: list[dict] = []
    for item in kept:
        if item["lot"]:
            grouped.setdefault((item["map"], item["lot"]), []).append(item)
        else:
            unlabeled_items.append(item)

    merged_items: list[dict] = []
    n_dissolved = 0
    for (m, lot), items in grouped.items():
        if len(items) > 1:
            n_dissolved += 1
            geom = _clean_utm_poly(unary_union([it["geom_utm"] for it in items]), min_area_m2=80.0)
            if geom is None:
                continue
            by_a = sorted(items, key=lambda x: -x["geom_utm"].area)
            map_ac = next((it["map_acres"] for it in by_a if it["map_acres"] is not None), None)
            merged_items.append({
                "map": m,
                "lot": lot,
                "geom_utm": geom,
                "map_acres": map_ac,
                "label_raw": " | ".join(dict.fromkeys(it["label_raw"] for it in by_a if it["label_raw"])),
                "label_verified": any(it["label_verified"] for it in by_a),
                "source_panels": sorted({it["panel"] for it in by_a}),
                "source_keys": sorted(it["key"] for it in by_a),
                "source_page": by_a[0]["source_page"],
                "source_url": by_a[0]["source_url"],
            })
        else:
            it = items[0]
            merged_items.append({
                **it,
                "source_panels": [it["panel"]],
                "source_keys": [it["key"]],
            })

    for it in unlabeled_items:
        merged_items.append({
            **it,
            "source_panels": [it["panel"]],
            "source_keys": [it["key"]],
        })

    print(f"After dissolving {n_dissolved} multi-part lots: {len(merged_items)} parcel features", flush=True)

    # Interior-hole sliver guard (remove text counters, tiny symbols, and <250 m2 holes
    # unless they contain another parcel).
    all_u = [it["geom_utm"] for it in merged_items]
    u_tree = STRtree(all_u)
    holes_removed = 0
    for idx, it in enumerate(merged_items):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for poly in g.geoms:
            if not poly.interiors:
                new_parts.append(poly)
                continue
            keep_h = []
            for h in poly.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.5).intersects(all_u[j])
                    for j in u_tree.query(hp)
                )
                is_water = (
                    water_utm is not None
                    and hp.area >= 1500.0
                    and hp.intersection(water_utm).area / max(1.0, hp.area) >= 0.40
                )
                if hp.area >= 250.0 and (has_parcel or is_water or hp.area >= 5000.0):
                    keep_h.append(h)
                else:
                    holes_removed += 1
                    changed = True
            new_parts.append(Polygon(poly.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts), min_area_m2=80.0) or g
    print(f"Removed {holes_removed} non-parcel interior holes (text counters/symbols/slivers)", flush=True)

    # Convert to WGS84 and enforce strict zero-overlap after 7-dp precision snapping
    wgs_items = []
    for item in merged_items:
        g_geo = G.clean_wgs84(G.to_geo(item["geom_utm"]))
        if clip_mode == "exact":
            g_geo = G.clean_wgs84(g_geo.intersection(cousub_geo))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.025:
            continue
        wgs_items.append((item, mp, calc_ac))

    # Strict WGS84 overlap elimination (order: verified, labeled, smallest first)
    wgs_items.sort(key=lambda t: (0 if t[0]["label_verified"] else 1, 0 if t[0]["lot"] else 1, t[2]))
    final_items = []
    final_geoms = []
    wt = None
    wgs_trimmed = 0
    for item, mp, calc_ac in wgs_items:
        if final_geoms:
            if len(final_geoms) % 50 == 0 or wt is None:
                wt = STRtree(final_geoms)
            cand = list(wt.query(mp))
            rebuilt = (len(final_geoms) // 50) * 50
            hits = [final_geoms[i] for i in cand if final_geoms[i].intersects(mp)]
            for i in range(rebuilt, len(final_geoms)):
                if final_geoms[i].intersects(mp):
                    hits.append(final_geoms[i])
            if hits:
                u_hits = unary_union(hits)
                inter = mp.intersection(u_hits)
                if not inter.is_empty and G.geodesic_area_m2(inter) > 0.15:
                    diff = mp.difference(u_hits)
                    if not diff.is_valid:
                        diff = diff.buffer(0)
                    mp2 = G.to_multipolygon(diff)
                    if mp2 is None:
                        continue
                    # Re-check residual overlap without re-snapping onto neighbor
                    inter2 = mp2.intersection(u_hits)
                    if not inter2.is_empty and G.geodesic_area_m2(inter2) > 0.5:
                        mp2 = G.to_multipolygon(mp2.difference(u_hits.buffer(1e-7)))
                        if mp2 is None:
                            continue
                    mp = mp2
                    calc_ac = G.geodesic_area_acres(mp)
                    if calc_ac < 0.025:
                        continue
                    wgs_trimmed += 1
        # Final WGS84 sliver-hole guard (<220 m2)
        new_ps = []
        h_changed = False
        for poly in mp.geoms:
            if not poly.interiors:
                new_ps.append(poly)
                continue
            kh = [h for h in poly.interiors if G.geodesic_area_m2(Polygon(h)) >= 220.0]
            if len(kh) != len(poly.interiors):
                h_changed = True
            new_ps.append(Polygon(poly.exterior, kh))
        if h_changed:
            mp = G.to_multipolygon(G.clean_wgs84(MultiPolygon(new_ps))) or mp
            calc_ac = G.geodesic_area_acres(mp)
        final_items.append((item, mp, calc_ac))
        final_geoms.append(mp)
    print(f"WGS84 strict post-pass trimmed {wgs_trimmed} micro-overlaps", flush=True)

    # First pass exact/loose tax-roll matches, second pass suffix-stripped matches
    # so exact matches always reserve their accounts first.
    match_results = [None] * len(final_items)
    used_accts: set[int] = set()
    for i, (item, mp, calc_ac) in enumerate(final_items):
        mk, recs = _lookup_tax_roll(item["map"], item["lot"], calc_ac, exact_idx, loose_idx, {}, used_accts)
        if recs:
            match_results[i] = (mk, recs)
            for r in recs:
                used_accts.add(r["account"])
    for i, (item, mp, calc_ac) in enumerate(final_items):
        if match_results[i] is not None:
            continue
        mk, recs = _lookup_tax_roll(item["map"], item["lot"], calc_ac, {}, {}, suffix_idx, used_accts)
        match_results[i] = (mk, recs)
        if recs:
            for r in recs:
                used_accts.add(r["account"])

    features = []
    unlabeled_seq: dict[str, int] = {}
    by_map: dict[str, list[dict]] = {m: [] for m in C.ALL_MAPS}

    for (item, mp, calc_ac), (match_kind, recs) in zip(final_items, match_results):
        m = item["map"]
        lot = item["lot"]
        map_ac = item["map_acres"]
        primary = recs[0] if recs else None
        secondary = recs[1:] if len(recs) > 1 else []
        tax_ac = primary["taxacres"] if primary and primary["taxacres"] is not None else None
        ref_ac = tax_ac if (tax_ac is not None and tax_ac > 0) else map_ac
        ratio = round(calc_ac / ref_ac, 3) if (ref_ac is not None and ref_ac > 0) else None

        if lot:
            pid = f"{m}-{lot}"
        else:
            unlabeled_seq[m] = unlabeled_seq.get(m, 0) + 1
            pid = f"{m}-UNL{unlabeled_seq[m]:03d}"

        props = {
            "parcelid": pid,
            "map": m,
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
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "secondary_accounts": secondary if secondary else None,
            "source_panels": item["source_panels"],
            "label_raw": item["label_raw"],
            "label_verified": item["label_verified"],
            "source_page": item["source_page"],
            "source_url": item["source_url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(mp)}
        features.append(ft)
        by_map.setdefault(m, []).append(ft)

    seen = {}
    for ft in features:
        pid = ft["properties"]["parcelid"]
        if pid in seen:
            seen[pid] += 1
            ft["properties"]["parcelid"] = f"{pid}#{seen[pid]}"
        else:
            seen[pid] = 1

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for m, fts in by_map.items():
        G.write_geojsonl(fts, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{m}.geojsonl"))

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    with_lot = sum(1 for f in features if f["properties"]["lot"])
    print(f"Wrote {C.PARCELS_GEOJSONL}: {len(features)} features, {tot_ac:.1f} ac, lot={with_lot}, tax_linked={linked}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "buffer"
    run(clip_mode=mode)
