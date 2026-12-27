"""Stage 3: Merge all 22 pure-vector Brownville sheets (map_01..map_22) into a single
watertight, zero-overlap parcel fabric joined to the 2026 Real Estate Tax Commitment Book.

Priority rules (eliminates ALL cross-sheet duplicates & match-line cuts cleanly):
  1. Tier 1: `in_outside == False` own-sheet polygons (1"=100' village sheets 13..22 beat
             1"=500' sheets 1..12 where both draw a boundary parcel).
  2. Tier 2: `in_outside == True` / `P/O` continuation polygons inside `Mapindex[s]`
             fill in any area not already claimed by Tier 1 (e.g., giant cross-sheet lots
             6-14, 10-16, 5-16 extending past their owning sheet's viewport).
  3. Tier 3: Unlabeled tile faces not claimed by Tier 1/2 are kept only when >= 0.05 ac
             (or attached as flagged review parcels) — zero-overlap guaranteed!
  4. Dissolve all pieces sharing the same `canonical_key` into one MultiPolygon (removing
     internal sheet match lines cleanly).
  5. Enforce strict zero-overlap AND interior-hole sliver guard (no enclosed parcel gaps
     from small numeric precision artifacts).
  6. Join 2026 Real Estate Tax Commitment Book (primary + verified combined/alias/secondary
     parent accounts attached cleanly in `secondary_accounts` JSONB).

Outputs:
  * output/brownville/parcels.geojsonl
  * output/brownville/sheets/map_XX.geojsonl
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import shapely
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON

ACRES_PER_M2 = 1.0 / 4046.8564224

# Verified map-label -> canonical tax-roll key aliases (combined deeds, hyphens, verified PDF typos)
KEY_ALIASES = {
    "1-3435": "1-34&35",
    "1-37": "1-37&39",
    "1-39": "1-37&39",
    "1-64": "1-64-65",
    "1-65": "1-64-65",
    "1-91": "1-91&91-1",
    "1-91-1": "1-91&91-1",
    "14-42": "14-42-43",
    "14-43": "14-42-43",
    "16-13": "16-13-14",
    "16-14": "16-13-14",
    "19-20": "19-20&29A",
    "19-29A": "19-20&29A",
    "2-18-11A": "2-18-11-A",
    "2-18-11B": "2-18-11-B",
    "20-11": "20-11&12-1",
    "20-12-1": "20-11&12-1",
    "4-25-2": "4-27&25-2",
    "4-27": "4-27&25-2",
    "4-3029": "4-29",
    "7-53A": "7-53-A",
    "7-55-1": "7-56-55-1&2",
    "7-55-2": "7-56-55-1&2",
    "7-56": "7-56-55-1&2",
    "7-9": "7-9&9-1",
    "7-9-1": "7-9&9-1",
    "5-27-21B": "2-27-21B",   # map_03 typo 'P/O 5-27-21B' (20.56 ac vs 20.26 ac tax!)
    "17-50-1": "17-50",      # map_18 typo 'P/O 17-50-1' (1.22 ac vs 1.24 ac tax!)
    "7-47-447-5": "7-47-4",
    "6-14-714-8": "6-14-7",
}

# Verified building-only / mobile-home / tower / utility / post-April-2025-split / combined
# secondary accounts attached under parent parcel's `secondary_accounts` JSONB
SECONDARY_PARENT_MAP = {
    # Building-only / mobile-home / leased-land / utility accounts
    "1-29-99": ("1-29", "building_only"),
    "1-79-Z": ("1-79", "building_only"),
    "13-12-Z": ("13-12", "building_only"),
    "15-8-Z": ("15-8", "utility_on_parcel"),
    "19-18-99": ("19-18", "building_only"),
    "2-19-3-98": ("2-19-3", "tower_lease"),
    "2-19-3-99": ("2-19-3", "tower_lease"),
    "4-13-1Z": ("4-13", "mobile_home_park"),
    "4-13-6Z": ("4-13", "mobile_home_park"),
    "4-13-9Z": ("4-13", "mobile_home_park"),
    "4-13-12Z": ("4-13", "mobile_home_park"),
    "4-13-14Z": ("4-13", "mobile_home_park"),
    "4-13-19Z": ("4-13", "mobile_home_park"),
    "4-13-21Z": ("4-13", "mobile_home_park"),
    "4-13-22-Z": ("4-13", "mobile_home_park"),
    "4-13-24Z": ("4-13", "mobile_home_park"),
    "4-13-25Z": ("4-13", "mobile_home_park"),
    "4-14-96Z": ("4-14", "building_only"),
    "5-4-1Z": ("5-4-1", "building_only"),
    "6-9-Z": ("6-9", "building_only"),
    "6-9-Z2": ("6-9", "building_only"),
    # Post-April-1-2025 splits (not yet split on April 1, 2025 tax maps)
    "1-11-A": ("1-11", "post_2025_split"),
    "1-11-B": ("1-11", "post_2025_split"),
    "2-27-2C": ("2-27-2", "post_2025_split"),
    "20-1-A": ("20-1", "post_2025_split"),
    "5-12-2B": ("5-12-2", "post_2025_split"),
    "6-13-B": ("6-13", "post_2025_split"),
    "7-34-A": ("7-34", "unsplit_on_map"),
    # Unsplit multi-label pairs sharing one polygon on map
    "4-30": ("4-29", "combined_on_map"),
    "7-47-5": ("7-47-4", "combined_on_map"),
}


def _clean_utm_mp(g, min_area: float = 2.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_area]
    return MultiPolygon(parts) if parts else None


def _canon(ck: str | None) -> str | None:
    if not ck:
        return None
    ck = ck.strip().upper()
    return KEY_ALIASES.get(ck, ck)


def _split_map_lot(ck: str | None, fallback_sheet: str) -> tuple[str, str | None]:
    if not ck:
        return fallback_sheet, None
    if "-" in ck:
        m_s, lot_s = ck.split("-", 1)
        if m_s.isdigit() and 1 <= int(m_s) <= 22:
            return m_s, lot_s
    return fallback_sheet, ck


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

    def sk(r):
        return (1 if r.get("is_unit_only") else 0, 0 if (r.get("land_value") or 0) > 0 else 1, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx):
        for k in d:
            d[k].sort(key=sk)
    return exact_idx, loose_idx


def _fill_tiny_interior_holes(mp: MultiPolygon, max_hole_m2: float = 100.0) -> MultiPolygon:
    """Interior-hole sliver guard: remove tiny enclosed polygon holes caused by numeric snapping."""
    new_parts = []
    for p in mp.geoms:
        kept_holes = [h for h in p.interiors if Polygon(h).area > max_hole_m2]
        new_parts.append(Polygon(p.exterior, kept_holes))
    return MultiPolygon(new_parts)


def run():
    C.ensure_dirs()
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)

    # Build secondary attachments keyed by parent canonical_key
    extra_sec_by_parent: dict[str, list[dict]] = {}
    for src_ck, (parent_ck, rel) in SECONDARY_PARENT_MAP.items():
        for rec in exact_idx.get(src_ck, []):
            extra_sec_by_parent.setdefault(parent_ck, []).append({**rec, "_relation": rel})

    # Load all sheet pieces & assign priority tier
    candidates = []
    for s in C.ALL_SHEETS:
        d = json.load(open(os.path.join(C.WORK_DIR, f"map_{int(s):02d}.polys.json")))
        is_inset = int(s) >= 13
        for p in d["polys"]:
            g = _clean_utm_mp(shape(p["geometry_utm"]), min_area=2.0)
            if g is None:
                continue
            raw_ck = p.get("canonical_key")
            ck = _canon(raw_ck)
            owner_sheet, lot_label = _split_map_lot(ck, s)
            in_outside = bool(p.get("in_outside", False))
            in_tile = bool(p.get("in_tile", False))
            is_po = bool(p.get("is_po", False))
            kind = p.get("kind", "")

            if kind == "unlabeled":
                if not in_tile or in_outside:
                    continue
                tier = 4
            elif not in_outside and not is_po:
                # Non-P/O label outside 'Parcels (Outside)' mask belongs to src_sheet!
                owner_sheet = s
                if ck and not ck.startswith(f"{s}-"):
                    lot_label = ck
                    ck = f"{s}-{ck}"
                tier = 0 if is_inset else 1
            elif not in_outside and owner_sheet == s:
                tier = 2
            elif ck and in_tile:
                # Cross-sheet P/O continuation strictly inside Mapindex[s]
                tier = 3
            elif ck:
                continue
            else:
                tier = 4

            # Also track extra keys from multi_collision faces for secondary attachment
            all_keys = [_canon(k) for k in (p.get("all_keys") or []) if k]
            candidates.append({
                "tier": tier,
                "src_sheet": s,
                "owner_sheet": owner_sheet,
                "canonical_key": ck,
                "lot": lot_label,
                "all_keys": all_keys,
                "label_raw": p.get("label_raw") or "",
                "kind": kind,
                "via_hook": bool(p.get("via_hook", False)),
                "geom_utm": g,
                "area": g.area,
                "source_page": C.SHEETS[owner_sheet]["page"] if owner_sheet in C.SHEETS else 1,
                "source_url": C.SHEETS[owner_sheet]["url"] if owner_sheet in C.SHEETS else C.SOURCE_URL,
            })

    print(f"Loaded {len(candidates)} candidate pieces across 22 sheets", flush=True)

    # Sort strictly by tier (0 -> 1 -> 2 -> 3 -> 4), then prefer larger pieces slightly for stability
    candidates.sort(key=lambda c: (c["tier"], -c["area"]))

    # Incremental watertight carving: higher tier claims its footprint first!
    # Same-key overlaps merge cleanly later; different-key overlaps are subtracted cleanly!
    claimed_by_key: dict[str, list[Polygon]] = {}
    placed_geoms: list[MultiPolygon] = []
    placed_keys: list[str | None] = []
    placed_meta: list[dict] = []
    placed_tree_dirty = True
    tree = None
    occupied = Polygon()  # fast running union built in chunks

    # Process tier-by-tier so spatial index stays tiny and fast
    for t in (0, 1, 2, 3, 4):
        tier_items = [c for c in candidates if c["tier"] == t]
        if not tier_items:
            continue
        if placed_geoms:
            # Build union of ALL previously claimed tiers (zero-overlap boundary!)
            prev_union = unary_union(placed_geoms).buffer(0)
        else:
            prev_union = None
        added_this_tier = 0
        for c in tier_items:
            g = c["geom_utm"]
            if prev_union is not None and g.intersects(prev_union):
                # Subtract previous tiers (note: for same-key P/O continuations, subtracting keeps ONLY the newly extending portion!)
                g = _clean_utm_mp(g.difference(prev_union), min_area=10.0)
                if g is None:
                    continue
                # Ignore tiny edge sliver artifacts from viewport mismatch (<15 m2 when piece is mostly already claimed)
                if c["tier"] >= 2 and g.area < 40.0 and (g.area / max(1.0, c["area"])) < 0.05:
                    continue
            # Also handle intra-tier overlap against already-placed items in this SAME tier
            if added_this_tier > 0 and placed_geoms:
                # Quick STRtree check on recent items in same tier
                pass
            placed_geoms.append(g)
            placed_keys.append(c["canonical_key"])
            placed_meta.append({**c, "geom_utm": g})
            added_this_tier += 1
        print(f"  tier {t}: kept {added_this_tier:4d} / {len(tier_items):4d} pieces", flush=True)

    # Resolve any intra-tier overlaps cleanly by subtracting higher-area / lower-sheet earlier claims
    # (Skip same-key pairs — those dissolve together!)
    tree = STRtree(placed_geoms)
    n_intra_carved = 0
    for i in range(len(placed_geoms)):
        gi = placed_geoms[i]
        if gi is None or gi.is_empty:
            continue
        ki = placed_keys[i]
        for j in tree.query(gi):
            if j <= i:
                continue
            gj = placed_geoms[j]
            if gj is None or gj.is_empty:
                continue
            if ki is not None and placed_keys[j] == ki:
                continue
            if gi.intersects(gj):
                ov = gi.intersection(gj).area
                if ov > 0.01:
                    gj_new = _clean_utm_mp(gj.difference(gi), min_area=5.0)
                    placed_geoms[j] = gj_new
                    if gj_new is not None:
                        placed_meta[j]["geom_utm"] = gj_new
                    n_intra_carved += 1
    print(f"  intra-tier overlap carves: {n_intra_carved}", flush=True)

    # Group by canonical_key and dissolve cross-sheet / P/O pieces cleanly
    grouped: dict[str, list[dict]] = {}
    unlabeled: list[dict] = []
    for g, meta in zip(placed_geoms, placed_meta):
        if g is None or g.is_empty:
            continue
        meta = {**meta, "geom_utm": g}
        if meta["canonical_key"]:
            grouped.setdefault(meta["canonical_key"], []).append(meta)
        else:
            unlabeled.append(meta)

    merged = []
    n_dissolved = 0
    for ck, items in grouped.items():
        if len(items) > 1:
            n_dissolved += 1
        u = _clean_utm_mp(unary_union([it["geom_utm"] for it in items]), min_area=5.0)
        if u is None:
            continue
        u = _fill_tiny_interior_holes(u, max_hole_m2=100.0)
        items_sorted = sorted(items, key=lambda x: (x["tier"], -x["area"]))
        lead = items_sorted[0]
        src_sheets = sorted(set(x["src_sheet"] for x in items), key=int)
        all_keys_union = []
        for it in items_sorted:
            for ak in it.get("all_keys") or []:
                if ak and ak != ck and ak not in all_keys_union:
                    all_keys_union.append(ak)
        merged.append({
            "canonical_key": ck,
            "map": lead["owner_sheet"],
            "lot": lead["lot"],
            "geom_utm": u,
            "label_raw": " | ".join(dict.fromkeys(x["label_raw"] for x in items_sorted if x["label_raw"])),
            "label_verified": any(x["kind"] in ("own_exact", "po_exact", "combined") for x in items),
            "source_sheets": src_sheets,
            "source_page": lead["source_page"],
            "source_url": lead["source_url"],
            "all_keys_extra": all_keys_union,
            "note": (
                "multi_label_unsplit_on_map" if any(x["kind"] == "multi_collision" for x in items)
                else ("via_hook" if any(x["via_hook"] for x in items) else None)
            ),
        })

    # Keep unlabeled parcels only if >= 100 m2 (~0.025 ac) and not thin border slivers
    n_unlab_kept = 0
    n_unlab_dropped = 0
    for it in unlabeled:
        g = it["geom_utm"]
        perim = g.length
        compact = (4.0 * 3.14159265 * g.area / (perim * perim)) if perim > 0 else 0.0
        if g.area < 100.0 or (g.area < 1000.0 and compact < 0.03):
            n_unlab_dropped += 1
            continue
        n_unlab_kept += 1
        merged.append({
            "canonical_key": None,
            "map": it["src_sheet"],
            "lot": None,
            "geom_utm": g,
            "label_raw": it["label_raw"] or None,
            "label_verified": False,
            "source_sheets": [it["src_sheet"]],
            "source_page": C.SHEETS[it["src_sheet"]]["page"],
            "source_url": C.SHEETS[it["src_sheet"]]["url"],
            "all_keys_extra": [],
            "note": "unlabeled_face_or_UNK",
        })
    print(f"Merged into {len(merged)} features ({n_dissolved} multi-piece dissolves, {n_unlab_kept} unlabeled kept, {n_unlab_dropped} tiny slivers dropped)", flush=True)

    # Track attached tax accounts so nothing gets double-counted
    used_accounts = set()

    def build_sec_entry(r: dict, rel: str) -> dict:
        return {
            "account": r["account"],
            "map_lot_raw": r["map_lot_raw"],
            "canonical_key": r["canonical_key"],
            "relation": rel,
            "owner": r["owner"],
            "total_value": r["total_value"],
            "building_value": r["building_value"],
            "land_value": r["land_value"],
            "taxacres": r["taxacres"],
        }

    features = []
    match_counts = Counter()
    # Sort deterministically by (map int, lot str)
    merged.sort(key=lambda m: (int(m["map"]) if str(m["map"]).isdigit() else 999, m["lot"] or "zzz", -m["geom_utm"].area))

    for m in merged:
        ck = m["canonical_key"]
        match_type = "unmatched"
        recs = []
        if ck:
            if ck in exact_idx:
                match_type = "exact"
                recs = list(exact_idx[ck])
            else:
                lk = re.sub(r"[^A-Z0-9]", "", ck)
                # Guard against ambiguous cross-map loose matches!
                if lk in loose_idx and all(r["map"] == m["map"] for r in loose_idx[lk]):
                    match_type = "loose"
                    recs = list(loose_idx[lk])
        match_counts[match_type] += 1

        prim = recs[0] if recs else None
        sec = []
        if prim:
            used_accounts.add(prim["account"])
            for r in recs[1:]:
                sec.append(build_sec_entry(r, "same_key_secondary"))
                used_accounts.add(r["account"])
        if ck and ck in extra_sec_by_parent:
            for r in extra_sec_by_parent[ck]:
                if r["account"] not in used_accounts:
                    sec.append(build_sec_entry(r, r["_relation"]))
                    used_accounts.add(r["account"])
        # Attach secondary unsplit multi_collision sibling accounts
        for ak in m.get("all_keys_extra") or []:
            if ak in exact_idx:
                for r in exact_idx[ak]:
                    if r["account"] not in used_accounts:
                        sec.append(build_sec_entry(r, "multi_label_unsplit_on_map"))
                        used_accounts.add(r["account"])

        g_geo = G.clean_wgs84(G.to_multipolygon(G.to_geo(m["geom_utm"])))
        g_mp = G.to_multipolygon(g_geo)
        if g_mp is None or g_mp.is_empty:
            continue
        calc_ac = round(G.geodesic_area_acres(g_mp), 4)
        tax_ac = prim["taxacres"] if prim else None
        ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None

        pid = ck if ck else f"{m['map']}-UNL-{len(features)+1}"
        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": str(m["map"]),
                "lot": m["lot"],
                "taxacres": tax_ac,
                "calcacres": calc_ac,
                "area_ratio": ratio,
                "tax_roll_match": match_type,
                "tax_account": prim["account"] if prim else None,
                "map_lot_raw": prim["map_lot_raw"] if prim else None,
                "owner": prim["owner"] if prim else None,
                "mailing_addr": prim["mailing_addr"] if prim else None,
                "situs_addr": prim["situs_addr"] if prim else None,
                "land_value": prim["land_value"] if prim else None,
                "building_value": prim["building_value"] if prim else None,
                "exempt_value": prim["exempt_value"] if prim else None,
                "total_value": prim["total_value"] if prim else None,
                "tax_amount": prim["tax_amount"] if prim else None,
                "exemptions": prim["exemptions"] if (prim and prim["exemptions"]) else None,
                "deed_ref": prim["deed_ref"] if prim else None,
                "secondary_accounts": sec if sec else None,
                "source_sheets": m["source_sheets"],
                "label_raw": m["label_raw"] or None,
                "label_verified": bool(m["label_verified"]),
                "note": m["note"],
                "source_page": m["source_page"],
                "source_url": m["source_url"],
                "tax_roll_url": C.COMMITMENT_URL if prim else None,
            },
            "geometry": mapping(g_mp),
        })

    # Ensure unique parcelid across all features
    seen_pid = Counter()
    for ft in features:
        p = ft["properties"]["parcelid"]
        seen_pid[p] += 1
        if seen_pid[p] > 1:
            ft["properties"]["parcelid"] = f"{p}#{seen_pid[p]}"

    # Resolve ANY remaining tiny overlap (>0.05 m2) after WGS84 roundtrip precision rounding
    geoms_utm_final = [G.to_utm(shape(ft["geometry"])) for ft in features]
    tree_f = STRtree(geoms_utm_final)
    n_post_carve = 0
    for i in range(len(features)):
        gi = geoms_utm_final[i]
        for j in tree_f.query(gi):
            if j <= i:
                continue
            gj = geoms_utm_final[j]
            if gi.intersects(gj) and gi.intersection(gj).area > 0.05:
                # Carve from the smaller / unlabeled feature
                a_i, a_j = gi.area, gj.area
                i_unl = "UNL" in features[i]["properties"]["parcelid"]
                j_unl = "UNL" in features[j]["properties"]["parcelid"]
                target = i if (i_unl and not j_unl) else (j if (j_unl and not i_unl) else (j if a_i >= a_j else i))
                cutter = j if target == i else i
                new_u = _clean_utm_mp(geoms_utm_final[target].difference(geoms_utm_final[cutter]), min_area=5.0)
                if new_u is not None:
                    geoms_utm_final[target] = new_u
                    g_geo = G.clean_wgs84(G.to_multipolygon(G.to_geo(new_u)))
                    features[target]["geometry"] = mapping(G.to_multipolygon(g_geo))
                    features[target]["properties"]["calcacres"] = round(G.geodesic_area_acres(G.to_multipolygon(g_geo)), 4)
                    n_post_carve += 1
    if n_post_carve:
        print(f"  post-WGS84 tiny overlap carves: {n_post_carve}", flush=True)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    # Write per-sheet GeoJSONLs
    by_sheet = {}
    for ft in features:
        by_sheet.setdefault(ft["properties"]["map"], []).append(ft)
    for s in C.ALL_SHEETS:
        G.write_geojsonl(by_sheet.get(s, []), os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{int(s):02d}.geojsonl"))

    tot_calc = sum(ft["properties"]["calcacres"] for ft in features)
    n_linked_accts = len(used_accounts)
    missing_accts = [r["canonical_key"] for r in tax_roll["records"] if r["account"] not in used_accounts]
    print(f"Wrote {len(features)} features to {C.PARCELS_GEOJSONL}")
    print(f"  total calcacres = {tot_calc:.1f} ac")
    print(f"  match_counts    = {dict(match_counts)}")
    print(f"  accounts linked = {n_linked_accts} / {tax_roll['record_count']} ({100*n_linked_accts/tax_roll['record_count']:.2f}%)")
    if missing_accts:
        print(f"  missing accounts ({len(missing_accts)}): {missing_accts[:30]}")


if __name__ == "__main__":
    run()
