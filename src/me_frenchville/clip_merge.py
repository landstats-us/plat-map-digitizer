"""Merge all 22 Frenchville parcel sheets, enforce zero overlaps + interior-hole sliver guard, and join 2026 commitment book."""
from __future__ import annotations
from collections import defaultdict
import json
import os
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
from geo_utils import geodesic_area_acres, read_geojsonl, round_geom_7dp, to_geo, write_geojsonl

# Officially documented lot combinations verified from PDF annotations & 2026 commitment book:
# - Tax_Map_9.pdf FreeText (2022-08-10): "All Three Lots Combined into Lot 13" (13, 14, 14 A)
# - Tax_Map_14.pdf FreeText (2022-08-10): "Lot 17 Combined w/16"
COMBINED_INTO = {
    "09-014": "09-013",
    "09-014 A": "09-013",
    "14-017": "14-016",
}


def _to_multipolygon(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    if g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return MultiPolygon([g])
    if g.geom_type == "MultiPolygon":
        return g
    polys = []
    for sub in getattr(g, "geoms", []):
        if sub.geom_type == "Polygon" and not sub.is_empty:
            polys.append(sub)
        elif sub.geom_type == "MultiPolygon":
            polys.extend(p for p in sub.geoms if not p.is_empty)
    if not polys:
        return None
    return MultiPolygon(polys)


def _drop_tiny_parts_and_sliver_holes(geom, min_part_m2: float = 4.0, min_hole_m2: float = 2.0):
    """Drop degenerate tiny orphan parts and interior sliver holes (< min_hole_m2) from sheet seams."""
    mp = _to_multipolygon(geom)
    if mp is None:
        return None
    kept = []
    for p in mp.geoms:
        if p.area < min_part_m2:
            continue
        # Preserve legitimate interior holes (e.g., nested lots, ponds >= min_hole_m2), drop only tiny sliver pinholes
        new_ints = [ring for ring in p.interiors if Polygon(ring).area >= min_hole_m2]
        kept.append(Polygon(p.exterior.coords, new_ints))
    if not kept:
        return None
    return _to_multipolygon(unary_union(kept))


def _load_tax_roll_index() -> tuple[dict[str, list[dict]], dict]:
    with open(C.TAX_ROLL_JSON) as f:
        tr = json.load(f)
    by_pid: dict[str, list[dict]] = defaultdict(list)
    for r in tr["records"]:
        if r["parcelid"]:
            by_pid[r["parcelid"]].append(r)
    return by_pid, tr


def run():
    by_pid, tr = _load_tax_roll_index()

    # Load all 22 extracted sheets in UTM; merge inset sheets (1"=100') first (higher priority!)
    order = sorted(C.SHEETS, key=lambda s: (0 if s in C.INSET_SHEETS else 1, C.sheet_page_num(s)))
    raw_items: dict[str, dict] = {}
    for sid in order:
        path = os.path.join(C.SHEETS_DIR, f"sheet_{sid}.geojsonl")
        feats = read_geojsonl(path)
        for ft in feats:
            p = ft["properties"]
            pid = p["parcelid"]
            note_parts = []
            if pid in COMBINED_INTO:
                orig = pid
                pid = COMBINED_INTO[pid]
                note_parts.append(f"combined_from_{orig}")
            g = _to_multipolygon(shape(ft["geometry"]))
            if g is None:
                continue
            if pid in raw_items:
                # Union multi-part or combined lots
                raw_items[pid]["geom"] = _to_multipolygon(unary_union([raw_items[pid]["geom"], g]))
                if sid not in raw_items[pid]["source_sheets"]:
                    raw_items[pid]["source_sheets"].append(sid)
                raw_items[pid]["notes"].extend(note_parts)
                # Prefer inset sheet metadata if current is inset
                if sid in C.INSET_SHEETS and raw_items[pid]["sheet"] not in C.INSET_SHEETS:
                    raw_items[pid]["sheet"] = sid
                    raw_items[pid]["map"] = sid
                    raw_items[pid]["source_page"] = p["source_page"]
            else:
                # Update map/lot if COMBINED_INTO rewrote pid
                lot_val = p["lot"]
                if note_parts:
                    lot_val = pid.split("-", 1)[1].lstrip("0") or "0"
                raw_items[pid] = {
                    "parcelid": pid,
                    "sheet": sid,
                    "map": sid,
                    "lot": lot_val,
                    "label_raw": p.get("label_raw"),
                    "source_page": p["source_page"],
                    "source_sheets": [sid],
                    "multi_label": bool(p.get("multi_label", False)),
                    "notes": note_parts,
                    "geom": g,
                }

    # Zero-overlap enforcement: inset sheets first, then smaller parcels take priority over larger parcels
    # (so nested lots cleanly punch out of their enclosing parent parcel!)
    items = list(raw_items.values())
    items.sort(key=lambda x: (0 if x["sheet"] in C.INSET_SHEETS else 1, x["geom"].area, x["parcelid"]))

    from shapely.strtree import STRtree
    accepted_geoms = []
    accepted_items = []
    n_trimmed = 0
    total_trimmed_m2 = 0.0

    # Incremental overlap subtraction using bounding-box queries (fast for ~1,000 parcels!)
    for it in items:
        g = it["geom"]
        bx0, by0, bx1, by1 = g.bounds
        clash = []
        for ag in accepted_geoms:
            ax0, ay0, ax1, ay1 = ag.bounds
            if ax1 < bx0 or ax0 > bx1 or ay1 < by0 or ay0 > by1:
                continue
            if ag.intersects(g):
                inter = ag.intersection(g)
                if inter.area > 0.05:
                    clash.append(ag)
        if clash:
            before = g.area
            diff = g.difference(unary_union(clash))
            diff = _drop_tiny_parts_and_sliver_holes(diff, min_part_m2=4.0, min_hole_m2=2.0)
            if diff is None or diff.is_empty:
                print(f"  DROPPED fully covered parcel {it['parcelid']} (before={before/4046.8564224:.3f} ac)")
                continue
            trimmed = before - diff.area
            if trimmed > 1.0:
                n_trimmed += 1
                total_trimmed_m2 += trimmed
            g = diff
        else:
            g = _drop_tiny_parts_and_sliver_holes(g, min_part_m2=4.0, min_hole_m2=2.0)
            if g is None or g.is_empty:
                continue
        it["geom"] = g
        accepted_geoms.append(g)
        accepted_items.append(it)

    print(f"Zero-overlap enforcement: kept {len(accepted_items)} parcels, trimmed {n_trimmed} ({total_trimmed_m2/4046.8564224:.3f} ac total removed)")

    # Final zero-overlap pass in WGS84 (eliminates tiny sub-m2 overlaps introduced by 7dp coordinate rounding!)
    from shapely import set_precision
    final_geo_items = []
    for it in accepted_items:
        g_geo = round_geom_7dp(to_geo(it["geom"]))
        if g_geo.is_empty:
            continue
        g_geo = _to_multipolygon(g_geo)
        if g_geo is None:
            continue
        final_geo_items.append((it, g_geo))

    # Subtract any residual 7dp-rounded overlaps (smaller / inset parcels keep priority!)
    cleaned_geo_geoms = []
    final_pairs = []
    post_trimmed = 0
    for it, g_geo in final_geo_items:
        bx0, by0, bx1, by1 = g_geo.bounds
        clash = []
        for ag in cleaned_geo_geoms:
            ax0, ay0, ax1, ay1 = ag.bounds
            if ax1 < bx0 or ax0 > bx1 or ay1 < by0 or ay0 > by1:
                continue
            if ag.intersects(g_geo):
                clash.append(ag)
        if clash:
            g_new = set_precision(g_geo.difference(unary_union(clash)), grid_size=1e-7)
            g_new = _to_multipolygon(g_new)
            if g_new is None or g_new.is_empty:
                continue
            if g_new.area != g_geo.area:
                post_trimmed += 1
            g_geo = round_geom_7dp(g_new)
            g_geo = _to_multipolygon(g_geo)
            if g_geo is None:
                continue
        cleaned_geo_geoms.append(g_geo)
        final_pairs.append((it, g_geo))
    print(f"Post-rounding 7dp zero-overlap pass: trimmed {post_trimmed} parcels")

    final_pairs.sort(key=lambda pair: (C.sheet_page_num(pair[0]["map"]), pair[0]["parcelid"]))
    out_feats = []
    matched_pids = set()
    for it, geom_geo in final_pairs:
        pid = it["parcelid"]
        calc_ac = round(geodesic_area_acres(geom_geo), 4)
        accts = by_pid.get(pid, [])
        if accts:
            matched_pids.add(pid)
            # Pick highest-value account as primary if multiple (rare/none in Frenchville)
            accts_sorted = sorted(accts, key=lambda r: -(r["total_value"] or 0))
            prim = accts_sorted[0]
            sec = accts_sorted[1:] if len(accts_sorted) > 1 else None
            tax_ac = prim.get("taxacres")
            ratio = round(calc_ac / tax_ac, 3) if tax_ac and tax_ac > 0 else None
            match_status = "exact"
        else:
            prim = None
            sec = None
            tax_ac = None
            ratio = None
            match_status = "unmatched"

        notes = list(it["notes"])
        if it["multi_label"]:
            notes.append("multi_label_parent_review")

        props = {
            "parcelid": pid,
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": ratio,
            "tax_roll_match": match_status,
            "tax_account": prim["tax_account"] if prim else None,
            "map_lot_raw": prim["map_lot_raw"] if prim else None,
            "owner": prim["owner"] if prim else None,
            "mailing_addr": prim["mailing_addr"] if prim else None,
            "situs_addr": prim["situs_addr"] if prim else None,
            "land_value": prim["land_value"] if prim else None,
            "building_value": prim["building_value"] if prim else None,
            "exempt_value": prim["exempt_value"] if prim else None,
            "total_value": prim["total_value"] if prim else None,
            "tax_amount": prim["tax_amount"] if prim else None,
            "exemptions": prim["exemptions"] if prim else None,
            "deed_ref": prim["deed_ref"] if prim else None,
            "secondary_accounts": sec,
            "source_sheets": it["source_sheets"],
            "label_raw": it["label_raw"],
            "label_verified": bool(match_status == "exact" and not it["multi_label"]),
            "note": "; ".join(notes) if notes else None,
            "source_page": it["source_page"],
            "source_url": C.SOURCE_URL,
            "tax_roll_url": C.TAX_ROLL_URL if prim else None,
        }
        out_feats.append({"type": "Feature", "properties": props, "geometry": mapping(geom_geo)})

    write_geojsonl(C.PARCELS_GEOJSONL, out_feats)
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    with open(C.PARCELS_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": out_feats}, f)

    n_match = sum(1 for ft in out_feats if ft["properties"]["tax_roll_match"] == "exact")
    sum_calc = sum(ft["properties"]["calcacres"] for ft in out_feats)
    unmatched_map = [ft["properties"]["parcelid"] for ft in out_feats if ft["properties"]["tax_roll_match"] != "exact"]
    unmatched_book = sorted(set(by_pid.keys()) - matched_pids)
    print(f"Merged {len(out_feats)} parcels -> {C.PARCELS_GEOJSONL}")
    print(f"  Tax roll matched : {n_match}/{len(out_feats)} map parcels, {len(matched_pids)}/{len(by_pid)} book parcelids ({100*len(matched_pids)/len(by_pid):.1f}%)")
    print(f"  Sum calcacres    : {sum_calc:.2f} ac (ref town={C.TOWN_ACRES_REF} ac, diff={sum_calc-C.TOWN_ACRES_REF:+.2f} ac)")
    print(f"  Extra on map ({len(unmatched_map)}): {unmatched_map}")
    print(f"  Missing from map ({len(unmatched_book)}): {unmatched_book}")


if __name__ == "__main__":
    run()
