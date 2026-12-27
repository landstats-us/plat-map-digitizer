"""Stage 3: Merge extracted pure-vector Andover parcels (sheets 001..017 +
giant-lot IndexMap fallbacks), dissolve multi-part lots by canonical key,
remove interior seam-sliver holes while preserving real nested lots & ponds,
enforce strict zero-overlap (including final WGS84 7dp rounding guard),
join the 2026 JEO CAMA property cards (attaching -ON building-only accounts
under secondary_accounts JSONB), compute GRS80 geodesic areas, and write
output/andover/parcels.geojsonl + per-sheet GeoJSONLs.
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

# Verified aliases where April 1, 2026 PDF map label differs from JEO CAMA key
# (each verified directly against PDF sheet crops + tax_roll_2026.json non-existence)
KEY_ALIASES: dict[str, str] = {
    "3-16-1A0": "3-16-1-A",   # verify_003.png prints '16-1A0 / 10 Ac' (Occam Investments, $204,450)
    "3-16-ON": "3-16-2",      # verify_003.png prints '16-ON / 1.84 Ac' (Bryant, $33,355)
    "9-14-15": "9-14",        # map prints '14-15 / 50 Ac', calc=45.58 ac (Merrill House Partners, $39,266)
    "10-6": "10-5",           # verify_010.png prints '6 / 118.9 Ac', 010-006 absent (447 Upton Rd LLC, $114,910)
    "10-6-2": "10-6-D",       # map prints '6-2 / 4 Ac', 010-006-002 absent, calc=4.05 ac (Dennison, $31,500)
    "13-1": "10-9",           # Map 13 continuation of 10-9 (prints 1959 Ac; 013-001 absent)
    "13-2": "10-9",           # Map 13 continuation of 10-9 (prints 1959 Ac; 013-002 absent)
    "11-1-1": "11-4",         # verify_11_4.png prints '1-1 / 165 Ac' (Emerson, Fred, $258,369)
    "11-18": "11-18-19",      # verify_11_18_19.png prints '18 / 14 Ac' (LPC Irrevocable Trust, $420,996)
    "11-19": "11-18-19",      # verify_11_18_19.png prints '19 / 14 Ac' (011-019 absent)
    "11-78": "11-78-0",       # verify_11_78.png prints '78 / 21.1 Ac' (Wood Products Complex, $1,263,769)
    "11-80": "11-78-0",       # verify_11_78.png prints '80 / 21.1 Ac' (011-080 absent)
    "14-27-A": "14-27-A-B",   # both print 1.62 Ac (Hensley, $20,358)
    "14-27-B": "14-27-A-B",   # both print 1.62 Ac (Hensley, $20,358)
    "14-39": "14-39-40",      # both print 26.0 Ac, combined 25.75 ac (Haines, $48,708)
    "14-40": "14-39-40",      # both print 26.0 Ac, combined 25.75 ac (Haines, $48,708)
    "17-39": "17-39-A",       # 017-039 absent, calc=0.34 ac vs 0.36 ac (Town of Andover, $94,533)
}

# Verified secondary parent attachments (building-only / unsplit cross-map lots)
SECONDARY_PARENT_MAP: dict[str, tuple[str, str]] = {
    "8-31-1-ON": ("8-31", "building_on_leased_land"),  # 008-031-001 absent; Snow Valley Sno Goers ($60,107)
    "16-34": ("17-34", "unsplit_cross_map"),           # verify_16_34.png: 1.0 ac label inside 1.25 ac 17-34 polygon
}


def _clean_utm_poly(g, min_part_m2: float = 40.0) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_part_m2]
    return MultiPolygon(parts) if parts else None


def _build_tax_roll_index(tax_roll: dict):
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    on_by_parent: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        if rec.get("is_utility"):
            continue
        if rec.get("is_on_leased"):
            ck = rec.get("canonical_key")
            pk = SECONDARY_PARENT_MAP[ck][0] if ck in SECONDARY_PARENT_MAP else rec.get("parent_key")
            rel = SECONDARY_PARENT_MAP[ck][1] if ck in SECONDARY_PARENT_MAP else "building_on_leased_land"
            if pk:
                on_by_parent.setdefault(pk, []).append({**rec, "_relation": rel})
            continue
        ck = rec.get("canonical_key")
        lk = rec.get("loose_key")
        if ck:
            exact_idx.setdefault(ck, []).append(rec)
        if lk:
            loose_idx.setdefault(lk, []).append(rec)

    def sort_key(r):
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (has_land, has_ac, -(r.get("total_value") or 0), r.get("account") or 999999)

    for d in (exact_idx, loose_idx):
        for k in d:
            d[k].sort(key=sort_key)
    return exact_idx, loose_idx, on_by_parent


def _lookup_tax_roll(ck: str | None, exact_idx: dict, loose_idx: dict):
    if not ck:
        return "unmatched", []
    ck = KEY_ALIASES.get(ck, ck)
    if ck in exact_idx:
        return "exact", exact_idx[ck]
    lk = re.sub(r"[^A-Z0-9]", "", ck.upper())
    if lk in loose_idx:
        return "loose", loose_idx[lk]
    return "unmatched", []


def run():
    C.ensure_dirs()
    extracted = json.load(open(os.path.join(C.WORK_DIR, "extracted_polys.json")))
    outline_utm = shape(json.load(open(os.path.join(C.WORK_DIR, "town_outline_utm.json")))).buffer(0)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    exact_idx, loose_idx, on_by_parent = _build_tax_roll_index(tax_roll)

    extra_sec_by_parent: dict[str, list[dict]] = {k: list(v) for k, v in on_by_parent.items()}
    for src_key, (parent_key, relation) in SECONDARY_PARENT_MAP.items():
        for rec in exact_idx.get(src_key, []):
            extra_sec_by_parent.setdefault(parent_key, []).append({**rec, "_relation": relation})

    raw_items = []
    for rec in extracted:
        g = _clean_utm_poly(shape(rec["geometry_utm"]).intersection(outline_utm.buffer(0.5)))
        if g is None:
            continue
        ck = rec.get("canonical_key")
        if ck:
            ck = KEY_ALIASES.get(ck, ck)
        if ck and "-" in ck:
            m_i, lot_s = ck.split("-", 1)
            map_s = f"{int(m_i):03d}" if m_i.isdigit() else m_i
        else:
            map_s = rec.get("src_sheet") or rec.get("map") or "000"
            lot_s = rec.get("lot")
        src_sheet = rec.get("src_sheet") or map_s
        raw_items.append({
            "canonical_key": ck,
            "map": map_s,
            "lot": lot_s,
            "src_sheet": src_sheet,
            "source": rec.get("source"),
            "map_acres": rec.get("map_acres"),
            "label_raw": rec.get("label_raw"),
            "matched_via": rec.get("matched_via"),
            "geom_utm": g,
            "orig_area": g.area,
        })

    print(f"Loaded {len(raw_items)} extracted polygons", flush=True)

    # Dissolve genuine multi-part lots sharing the same canonical_key
    grouped: dict[str, list[dict]] = {}
    unlabeled: list[dict] = []
    for it in raw_items:
        if it["canonical_key"]:
            grouped.setdefault(it["canonical_key"], []).append(it)
        else:
            unlabeled.append(it)

    merged = []
    n_dissolved = 0
    for ck, items in grouped.items():
        if len(items) > 1:
            n_dissolved += 1
        geom = _clean_utm_poly(unary_union([it["geom_utm"] for it in items]))
        if geom is None:
            continue
        items_sorted = sorted(items, key=lambda x: -x["orig_area"])
        lead = items_sorted[0]
        src_sheets = sorted(set(x["src_sheet"] for x in items if x["src_sheet"] and x["src_sheet"] != "000"))
        map_ac = next((x["map_acres"] for x in items_sorted if x["map_acres"] is not None), None)
        merged.append({
            "canonical_key": ck,
            "map": lead["map"],
            "lot": lead["lot"],
            "geom_utm": geom,
            "orig_area": geom.area,
            "map_acres": map_ac,
            "label_raw": " | ".join(dict.fromkeys(x["label_raw"] for x in items_sorted if x["label_raw"])) or None,
            "label_verified": all(x["matched_via"] == "pip" for x in items_sorted),
            "source_sheets": src_sheets,
            "source_page": int(lead["map"]) if lead["map"].isdigit() else 0,
            "source_url": C.SHEETS[lead["map"]]["url"] if lead["map"] in C.SHEETS else C.INDEX_URL,
            "note": "; ".join(dict.fromkeys(
                f"{x['source']}:{x['matched_via']}" for x in items_sorted if x["matched_via"] and x["matched_via"] != "pip"
            )) or None,
        })

    for it in unlabeled:
        merged.append({
            "canonical_key": None,
            "map": it["map"],
            "lot": None,
            "geom_utm": it["geom_utm"],
            "orig_area": it["orig_area"],
            "map_acres": None,
            "label_raw": None,
            "label_verified": False,
            "source_sheets": [it["src_sheet"]] if it["src_sheet"] and it["src_sheet"] != "000" else [],
            "source_page": int(it["map"]) if it["map"].isdigit() else 0,
            "source_url": C.SHEETS[it["map"]]["url"] if it["map"] in C.SHEETS else C.INDEX_URL,
            "note": f"unlabeled:{it['source']}",
        })

    print(f"After dissolving {n_dissolved} multi-part lots: {len(merged)} features", flush=True)

    # Interior-hole sliver guard: remove seam/drafting sliver holes (< 200 m2 OR compact < 0.25)
    # when they do NOT contain another parcel; preserve real nested parcels & ponds.
    m_geoms = [it["geom_utm"] for it in merged]
    m_tree = STRtree(m_geoms)
    slivers_removed = 0
    for idx, it in enumerate(merged):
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
                    int(j) != idx and hp.buffer(-0.2).intersects(m_geoms[int(j)])
                    for j in m_tree.query(hp)
                )
                h_compact = (4.0 * math.pi * hp.area) / max(1e-6, hp.length ** 2)
                if has_parcel or (hp.area >= 200.0 and h_compact >= 0.25):
                    keep_h.append(h)
                else:
                    slivers_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts))
    if slivers_removed:
        print(f"Removed {slivers_removed} interior seam-sliver holes", flush=True)

    # Strict disjoint planar partition: labeled-first, tax-roll-matched-first, smallest-first
    def _part_key(it):
        match_type, _ = _lookup_tax_roll(it["canonical_key"], exact_idx, loose_idx)
        return (
            0 if match_type == "exact" else (1 if match_type == "loose" else (2 if it["canonical_key"] else 3)),
            it["geom_utm"].area,
        )

    merged.sort(key=_part_key)

    kept_items = []
    kept_geoms = []
    kept_tree = None
    dropped_ov = 0
    trimmed_ov = 0
    BATCH = 64
    rebuilt_len = 0
    for it in merged:
        g = it["geom_utm"]
        if g is None or g.is_empty:
            continue
        hits = []
        if kept_geoms:
            if kept_tree is None or len(kept_geoms) - rebuilt_len >= BATCH:
                kept_tree = STRtree(kept_geoms)
                rebuilt_len = len(kept_geoms)
            for j in kept_tree.query(g):
                j = int(j)
                if kept_geoms[j].intersects(g):
                    hits.append(kept_geoms[j])
            for j in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[j].intersects(g):
                    hits.append(kept_geoms[j])
        if hits:
            diff = g.difference(unary_union(hits))
            g2 = _clean_utm_poly(diff, min_part_m2=40.0)
            if g2 is None:
                dropped_ov += 1
                continue
            if g2.area < g.area - 1.0:
                trimmed_ov += 1
            g = g2
        it["geom_utm"] = g
        kept_items.append(it)
        kept_geoms.append(g)

    print(f"Planar partition: kept={len(kept_items)}, trimmed={trimmed_ov}, dropped_covered={dropped_ov}", flush=True)

    # Final WGS84-snapped zero-overlap guard (iterate until zero overlaps > 0.1 m2 after 7dp rounding)
    wgs_geoms = []
    for it in kept_items:
        gw = G.to_wgs84(it["geom_utm"])
        gw = shape(G.round_coords(mapping(gw), 7))
        if not gw.is_valid:
            gw = gw.buffer(0)
        wgs_geoms.append(G.to_multipolygon(gw))

    n_snap_fix = 0
    for _pass in range(4):
        wgs_utm = [G.to_utm(g) if g is not None else None for g in wgs_geoms]
        wtree = STRtree([g for g in wgs_utm if g is not None])
        pass_fixes = 0
        for i in range(len(kept_items)):
            gi = wgs_utm[i]
            if gi is None:
                continue
            for j in wtree.query(gi):
                j = int(j)
                if j <= i or wgs_utm[j] is None:
                    continue
                if gi.intersects(wgs_utm[j]):
                    inter = gi.intersection(wgs_utm[j])
                    if inter.area > 0.05:
                        # Shrink the larger/later polygon cleanly using a tiny buffer if needed for 7dp stability
                        diff_u = wgs_utm[j].difference(gi.buffer(0.05 if _pass >= 1 else 0.0))
                        mp_u = _clean_utm_poly(diff_u, min_part_m2=1.0)
                        if mp_u is not None:
                            wgs_utm[j] = mp_u
                            gw = shape(G.round_coords(mapping(G.to_wgs84(mp_u)), 7))
                            wgs_geoms[j] = G.to_multipolygon(gw.buffer(0) if not gw.is_valid else gw)
                            pass_fixes += 1
                            n_snap_fix += 1
        if not pass_fixes:
            break
    if n_snap_fix:
        print(f"WGS84 7dp snap guard trimmed {n_snap_fix} micro-overlaps", flush=True)

    # Sort nicely by (map, lot) and emit GeoJSONL with joined 2026 CAMA attributes
    paired = list(zip(kept_items, wgs_geoms))
    paired = [(it, gw) for it, gw in paired if gw is not None and not gw.is_empty]
    paired.sort(key=lambda x: (x[0]["map"], x[0]["canonical_key"] or "ZZZ"))

    feats = []
    unlabeled_seq = Counter()
    used_ck = Counter()
    for it, gw in paired:
        ck = it["canonical_key"]
        match_type, recs = _lookup_tax_roll(ck, exact_idx, loose_idx)
        lead_rec = recs[0] if recs else None
        sec_recs = list(recs[1:]) if len(recs) > 1 else []
        if ck and ck in extra_sec_by_parent:
            sec_recs.extend(extra_sec_by_parent[ck])
        if lead_rec and lead_rec["canonical_key"] in extra_sec_by_parent and lead_rec["canonical_key"] != ck:
            sec_recs.extend(extra_sec_by_parent[lead_rec["canonical_key"]])

        # Deduplicate secondary records by account/key
        seen_sec = set()
        sec_clean = []
        for sr in sec_recs:
            sk = (sr.get("jeo_key"), sr.get("account"))
            if sk in seen_sec:
                continue
            seen_sec.add(sk)
            sec_clean.append({
                "jeo_key": sr.get("jeo_key"),
                "account": sr.get("account"),
                "owner": sr.get("owner"),
                "land_value": sr.get("land_value"),
                "building_value": sr.get("building_value"),
                "total_value": sr.get("total_value"),
                "tax_amount": sr.get("tax_amount"),
                "relation": sr.get("_relation", "secondary"),
            })

        if ck:
            used_ck[ck] += 1
            parcelid = ck if used_ck[ck] == 1 else f"{ck}#{used_ck[ck]}"
        else:
            unlabeled_seq[it["map"]] += 1
            parcelid = f"{int(it['map']) if it['map'].isdigit() else it['map']}-UNL{unlabeled_seq[it['map']]:03d}"

        calc_ac = round(G.geodesic_acres(gw), 4)
        tax_ac = lead_rec.get("taxacres") if lead_rec else None
        ref_ac = tax_ac if tax_ac else it["map_acres"]
        area_ratio = round(calc_ac / ref_ac, 4) if (ref_ac and ref_ac > 0) else None

        props = {
            "parcelid": parcelid,
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": tax_ac,
            "map_acres": it["map_acres"],
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_type,
            "tax_account": lead_rec.get("account") if lead_rec else None,
            "map_lot_raw": lead_rec.get("jeo_key") if lead_rec else None,
            "owner": lead_rec.get("owner") if lead_rec else None,
            "mailing_addr": lead_rec.get("mailing_addr") if lead_rec else None,
            "situs_addr": lead_rec.get("situs_addr") if lead_rec else None,
            "land_value": lead_rec.get("land_value") if lead_rec else None,
            "building_value": lead_rec.get("building_value") if lead_rec else None,
            "exempt_value": lead_rec.get("exempt_value") if lead_rec else None,
            "total_value": lead_rec.get("total_value") if lead_rec else None,
            "net_taxable_value": lead_rec.get("net_taxable_value") if lead_rec else None,
            "tax_amount": lead_rec.get("tax_amount") if lead_rec else None,
            "exemptions": lead_rec.get("exemptions") if lead_rec else None,
            "deed_ref": lead_rec.get("deed_ref") if lead_rec else None,
            "owner_since": lead_rec.get("owner_since") if lead_rec else None,
            "purchase_price": lead_rec.get("purchase_price") if lead_rec else None,
            "tree_growth": bool(lead_rec.get("tree_growth", False)) if lead_rec else False,
            "secondary_accounts": sec_clean if sec_clean else None,
            "source_sheets": it["source_sheets"],
            "label_raw": it["label_raw"],
            "label_verified": it["label_verified"],
            "note": it["note"],
            "source_page": it["source_page"],
            "source_url": it["source_url"],
            "tax_roll_url": lead_rec.get("url") if lead_rec else None,
        }
        feats.append({"type": "Feature", "properties": props, "geometry": mapping(gw)})

    G.write_geojsonl(C.PARCELS_GEOJSONL, feats)
    print(f"Wrote {C.PARCELS_GEOJSONL}: {len(feats)} features", flush=True)

    # Per-sheet GeoJSONLs
    for s in C.ALL_SHEETS:
        sub = [ft for ft in feats if ft["properties"]["map"] == s]
        G.write_geojsonl(os.path.join(C.OUT_DIR, f"sheet_{s}.geojsonl"), sub)


if __name__ == "__main__":
    run()
