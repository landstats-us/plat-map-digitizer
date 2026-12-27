"""Deterministic post-topology reconciliation for Town of Waldo, ME.

Starts from the clean shared-arc coverage built by build_topology.py
(data/waldo/work/parcels_raw_topo.geojsonl) and applies visually & numerically
verified rules from src/me_waldo/reconcile_rules.json:
  1. Drop confirmed public road / R/W / river-island polygons that leaked into
     vectorization (Route 137, Birches/Cross/Waterville intersection, Ford Gay Rd,
     Route 131 sliver, 50' R/W, etc.).
  2. Dissolve match-line spillovers (4-U3 -> 1-87.2; 5-U15/14/10/7 -> 6-15;
     5-U9 -> 6-12; 5-U2 -> 6-14), proven 2025->2026 account consolidation
     (5-7.1 + 5-7.3 -> 5-7.42, Kote R. Aldus acct 429 = 193.62 ac), swamp/blank
     over-splits (6-U33/U25 -> 6-5; 6-U32 -> 6-2; 1-U18/5/1 -> 1-84.3; etc.),
     and the Map 5/6 rotation seam wedge south of 6-19.
  3. Dissolve Maine Electric Company (acct 296, 193.0 ac, $5.77M, Maps 2/3/6
     including the 38.9 ac Map 2 corridor gap) and Central Maine Power Co.
     (acct 68, 96.5 ac, $5.48M, Maps 5/6 including 18 AC C.M.P.) into single
     linked MultiPolygon utility features, and dissolve the 18 Belfast &
     Moosehead Lake Railroad / CMP Easement slivers into one clean RR-ROW.
  4. Apply clean verified cemetery labels, strip unowned tiny interior holes
     (< 0.25 ac unless enclosing another parcel), clip strictly to cousub_geo,
     enforce strict 0 overlaps (> 1 m2) & 0 invalid geoms, and recompute GRS80
     geodesic areas and area ratios.
"""
from __future__ import annotations
import json
import os
from shapely import STRtree, difference, make_valid, union_all
from shapely.geometry import Point, Polygon, mapping, shape
import config as C
import geo_utils as G

RAW_TOPO_PATH = os.path.join(C.WORK_DIR, "parcels_raw_topo.geojsonl")
RULES_PATH = os.path.join(C.PKG_DIR, "reconcile_rules.json")


def _find_gap_part(gap_geom, lon: float, lat: float, min_ac: float, max_ac: float):
    pt = Point(lon, lat)
    parts = list(gap_geom.geoms) if hasattr(gap_geom, "geoms") else [gap_geom]
    best = None
    best_dist = 1e9
    for part in parts:
        mp = G.to_multipolygon(part)
        if mp is None:
            continue
        ac = G.geodesic_area_acres(mp)
        if not (min_ac <= ac <= max_ac):
            continue
        d = mp.distance(pt)
        if d < best_dist:
            best_dist = d
            best = mp
    if best is None or best_dist > 0.005:
        raise RuntimeError(
            f"Could not locate expected gap near ({lon}, {lat}) in [{min_ac}, {max_ac}] ac "
            f"(best_dist={best_dist})"
        )
    return best


def _drop_fake_holes(geoms: list, max_hole_ac: float = 0.25):
    pts = [g.representative_point() for g in geoms]
    tree = STRtree(pts)
    out = []
    for i, g in enumerate(geoms):
        new_parts = []
        for p in g.geoms:
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_other = any(j != i and hp.contains(pts[j]) for j in tree.query(hp))
                h_ac = G.geodesic_area_acres(hp)
                if has_other or h_ac >= max_hole_ac:
                    keep_h.append(h)
            new_parts.append(Polygon(p.exterior, keep_h))
        out.append(G.to_multipolygon(make_valid(union_all(new_parts))) or g)
    return out


def apply(raw_features: list[dict], tax_roll: dict, cousub_geo) -> list[dict]:
    rules = json.load(open(RULES_PATH))
    by_pid = {f["properties"]["parcelid"]: f for f in raw_features}
    geom_by_pid = {pid: G.to_multipolygon(G.clean_wgs84(shape(f["geometry"]))) for pid, f in by_pid.items()}
    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}

    # Compute town-minus-raw-parcels gap BEFORE dropping/merging so gap polygons are exact.
    all_raw_u = make_valid(union_all(list(geom_by_pid.values())))
    town_gaps = make_valid(difference(cousub_geo, all_raw_u))

    consumed: set[str] = set()

    # Validate all referenced parcel IDs exist up front.
    all_refs = set(rules["drop_pids"]) | set(rules["relabel"].keys())
    for tgt, srcs in rules["merge_into"].items():
        all_refs.add(tgt)
        all_refs.update(srcs)
    for ug in rules["utility_groups"]:
        all_refs.update(ug["pids"])
    all_refs.update(rules["railroad_group"]["pids"])
    for gspec in rules.get("absorb_gaps_into", []):
        all_refs.add(gspec["target_pid"])
    missing = sorted(p for p in all_refs if p not in by_pid)
    if missing:
        raise RuntimeError(f"reconcile_rules.json references missing parcelids: {missing}")

    # 1. Drop confirmed public roads / R/Ws / river-channel islands.
    for pid in rules["drop_pids"]:
        consumed.add(pid)

    # 2. Build merged features (over-splits, match-line spillovers, 5-7.42 consolidation).
    working_feats: list[tuple[dict, object]] = []
    merged_targets: dict[str, list[str]] = rules["merge_into"]
    merged_sources = {s for srcs in merged_targets.values() for s in srcs}
    for s in merged_sources:
        consumed.add(s)

    gap_by_target: dict[str, list] = {}
    for gspec in rules.get("absorb_gaps_into", []):
        gp = _find_gap_part(town_gaps, gspec["lon"], gspec["lat"], gspec["min_ac"], gspec["max_ac"])
        gap_by_target.setdefault(gspec["target_pid"], []).append((gp, gspec["note"]))

    # Prepare utility & railroad groups.
    grouped_pids: set[str] = set()
    for ug in rules["utility_groups"]:
        grouped_pids.update(ug["pids"])
    grouped_pids.update(rules["railroad_group"]["pids"])
    consumed.update(grouped_pids)

    # Check no accidental double-assignment.
    drop_set = set(rules["drop_pids"])
    overlap_sets = (drop_set & merged_sources) | (drop_set & grouped_pids) | (merged_sources & grouped_pids)
    if overlap_sets:
        raise RuntimeError(f"Parcel IDs assigned to multiple reconcile actions: {sorted(overlap_sets)}")

    # Emit normal & merged parcels.
    merge_notes = rules.get("merge_notes", {})
    relabel = rules.get("relabel", {})
    for pid, feat in by_pid.items():
        if pid in consumed:
            continue
        props = dict(feat["properties"])
        parts = [geom_by_pid[pid]]
        srcs = merged_targets.get(pid, [])
        if srcs:
            for sp in srcs:
                parts.append(geom_by_pid[sp])
            note = merge_notes.get(pid, f"merged {', '.join(srcs)}")
            base_raw = (props.get("label_raw") or "").strip()
            props["label_raw"] = f"{base_raw} | {note}" if base_raw else note
            props["label_verified"] = True
            # Sum map_acres only when merging distinct labeled tax lots (5-7.42).
            if pid == "5-7.42":
                src_macs = [by_pid[sp]["properties"].get("map_acres") or 0.0 for sp in srcs]
                props["map_acres"] = round((props.get("map_acres") or 0.0) + sum(src_macs), 2)
                props["is_multi_lot"] = True
        if pid in gap_by_target:
            for gp, gnote in gap_by_target[pid]:
                parts.append(gp)
                base_raw = (props.get("label_raw") or "").strip()
                props["label_raw"] = f"{base_raw} | {gnote}" if base_raw else gnote
                props["label_verified"] = True
        if pid in relabel:
            props["label_raw"] = relabel[pid]
            props["label_verified"] = True
        geom = G.to_multipolygon(G.clean_wgs84(union_all(parts))) if len(parts) > 1 else parts[0]
        working_feats.append((props, geom))

    # 3. Emit dissolved utility corridor parcels linked to their commitment-book accounts.
    for ug in rules["utility_groups"]:
        parts = [geom_by_pid[p] for p in ug["pids"]]
        if "absorb_gap_near" in ug:
            gn = ug["absorb_gap_near"]
            parts.append(_find_gap_part(town_gaps, gn["lon"], gn["lat"], gn["min_ac"], gn["max_ac"]))
        geom = G.to_multipolygon(G.clean_wgs84(union_all(parts)))
        rec = rec_by_acct[ug["tax_account"]]
        props = {
            "parcelid": ug["parcelid"],
            "map": ug["map"],
            "lot": ug["lot"],
            "taxacres": rec["taxacres"],
            "map_acres": rec["taxacres"],
            "calcacres": None,
            "area_ratio": None,
            "tax_roll_match": ug["tax_roll_match"],
            "tax_account": rec["account"],
            "map_lot_raw": rec["map_lot_raw"],
            "is_multi_lot": True,
            "owner": rec["owner"],
            "mailing_addr": rec["mailing_addr"],
            "situs_addr": rec["situs_addr"],
            "land_value": rec["land_value"],
            "building_value": rec["building_value"],
            "exempt_value": rec["exempt_value"],
            "total_value": rec["total_value"],
            "tax_amount": rec["tax_amount"],
            "exemptions": rec["exemptions"],
            "deed_ref": rec["deed_ref"],
            "secondary_accounts": None,
            "label_raw": ug["label_raw"],
            "label_verified": True,
            "source_page": ug["source_page"],
            "source_url": ug["source_url"],
            "tax_roll_url": tax_roll["source_url"],
        }
        working_feats.append((props, geom))

    # 4. Emit single clean Railroad / CMP Easement ROW MultiPolygon.
    rg = rules["railroad_group"]
    rr_geom = G.to_multipolygon(G.clean_wgs84(union_all([geom_by_pid[p] for p in rg["pids"]])))
    rr_props = {
        "parcelid": rg["parcelid"],
        "map": rg["map"],
        "lot": rg["lot"],
        "taxacres": None,
        "map_acres": None,
        "calcacres": None,
        "area_ratio": None,
        "tax_roll_match": rg["tax_roll_match"],
        "tax_account": None,
        "map_lot_raw": None,
        "is_multi_lot": True,
        "owner": None,
        "mailing_addr": None,
        "situs_addr": None,
        "land_value": None,
        "building_value": None,
        "exempt_value": None,
        "total_value": None,
        "tax_amount": None,
        "exemptions": None,
        "deed_ref": None,
        "secondary_accounts": None,
        "label_raw": rg["label_raw"],
        "label_verified": True,
        "source_page": rg["source_page"],
        "source_url": rg["source_url"],
        "tax_roll_url": tax_roll["source_url"],
    }
    working_feats.append((rr_props, rr_geom))

    # 5. Clip to cousub_geo, drop fake tiny interior holes, enforce strict zero overlap (area ascending).
    clipped_geoms = []
    for _, g in working_feats:
        cg = G.to_multipolygon(G.clean_wgs84(g.intersection(cousub_geo)))
        clipped_geoms.append(cg)
    keep_idx = [i for i, g in enumerate(clipped_geoms) if g is not None and not g.is_empty]
    working_feats = [working_feats[i] for i in keep_idx]
    clipped_geoms = _drop_fake_holes([clipped_geoms[i] for i in keep_idx], max_hole_ac=0.25)

    order = sorted(range(len(working_feats)), key=lambda i: (clipped_geoms[i].area, 0 if working_feats[i][0].get("tax_account") else 1))
    placed = []
    final_geoms = [None] * len(working_feats)
    for i in order:
        g = clipped_geoms[i]
        if placed:
            wt = STRtree(placed)
            hits = [placed[k] for k in wt.query(g) if placed[k].intersects(g)]
            if hits:
                uh = G.to_multipolygon(make_valid(union_all(hits)))
                if uh is not None:
                    g2 = G.to_multipolygon(G.clean_wgs84(difference(g, uh)))
                    if g2 is not None and not g2.is_empty:
                        g = g2
        final_geoms[i] = g
        placed.append(g)

    out = []
    for (props, _), mp in zip(working_feats, final_geoms):
        calc_ac = G.geodesic_area_acres(mp)
        tax_ac = props.get("taxacres")
        props["calcacres"] = round(calc_ac, 3)
        props["area_ratio"] = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None
        out.append({"type": "Feature", "properties": props, "geometry": mapping(mp)})

    def sort_key(f):
        p = f["properties"]
        pid = p["parcelid"]
        if pid.startswith("UTIL-"):
            return (90, pid)
        if pid == "RR-ROW":
            return (95, pid)
        return (int(p["map"]), pid)

    out.sort(key=sort_key)
    return out


def main():
    C.ensure_dirs()
    raw_features = G.read_geojsonl(RAW_TOPO_PATH)
    tax_roll = json.load(open(os.path.join(C.WORK_DIR, "tax_roll_2026.json")))
    cousub_geo = G.load_cousub_geo()
    final_features = apply(raw_features, tax_roll, cousub_geo)
    G.write_geojsonl(final_features, C.PARCELS_GEOJSONL)
    tot_ac = sum(f["properties"]["calcacres"] for f in final_features)
    n_linked = sum(1 for f in final_features if f["properties"]["tax_account"] is not None)
    print(
        f"Reconciled {len(raw_features)} raw -> {len(final_features)} final features "
        f"({tot_ac:.2f} ac) | linked: {n_linked}/{len(final_features)} "
        f"({100*n_linked/len(final_features):.2f}%) -> {C.PARCELS_GEOJSONL}"
    )


if __name__ == "__main__":
    main()
