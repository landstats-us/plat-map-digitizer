"""Stage 2: Merge, resolve split/P-O parcels, enforce zero-overlap + interior-hole guard,
clip to Haynesville town boundary, and join with the 2026 tax commitment book.

Outputs:
  * output/haynesville/parcels.geojsonl
  * output/haynesville/haynesville_parcels.geojson
  * output/haynesville/sheets/map_<n>.geojsonl
"""
from __future__ import annotations
import json
import os
from collections import defaultdict
from shapely import make_valid
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

# Anchor-point overrides verified visually against the 2026 tax map PDFs (Z tie-bars & P/O text)
# Format: (sheet, rep_x_utm, rep_y_utm, target_parcelid, note)
# A polygon containing (rep_x_utm, rep_y_utm) is assigned to target_parcelid (dissolved as MultiPolygon).
SPLIT_ANCHORS: list[tuple[str, float, float, str, str]] = [
    # Map 1: entire eastern/southern/western bulk surrounding Danforth Rd, brooks, and river is P/O 2-8
    ("1", 580910.7, 5072403.0, "2-8", "P/O 2-8 (west of Danforth Rd)"),
    ("1", 581313.6, 5072588.1, "2-8", "P/O 2-8 (east of Danforth Rd / north)"),
    ("1", 584289.2, 5072722.0, "2-8", "P/O 2-8 (east of Skagrock Brook)"),
    ("1", 575287.9, 5072729.0, "2-8", "P/O 2-8 (NW corner west of US 2A / pipeline)"),
    ("1", 581761.4, 5071101.9, "2-8", "P/O 2-8 (riverbank / Danforth Rd strip)"),
    ("1", 581641.9, 5071148.2, "2-8", "P/O 2-8 (riverbank / Danforth Rd strip)"),
    ("1", 581808.4, 5071390.2, "2-8", "P/O 2-8 (riverbank / wetland west of Merrill Brook)"),
    ("1", 575362.9, 5067629.8, "2-8", "P/O 2-8 (west of Battle Brook)"),
    ("1", 576516.8, 5067158.0, "2-8", "P/O 2-8 (south of Little Battle Brook)"),
    ("1", 583249.8, 5070079.5, "2-8", "P/O 2-8 (south of Merrill Brook / Cold Brook)"),
    ("1", 583950.3, 5070456.0, "2-8", "P/O 2-8 (east of Cold Brook / Lake Brook)"),
    # Map 2: split pieces connected by Z tie-bars across brooks, roads, and pipeline
    ("2", 578235.2, 5073977.9, "2-8", "P/O 2-8 (east of pipeline / west of Map 3)"),
    ("2", 575461.5, 5075432.2, "2-8", "P/O 2-8 (tied across pipeline to lot 8)"),
    ("2", 577382.9, 5074933.2, "2-8", "P/O 2-8 (corner strip west of pipeline)"),
    ("2", 583168.4, 5075128.3, "2-14", "P/O 2-14 (east of Juniper/Dead Brooks)"),
    ("2", 579574.6, 5076566.9, "2-14", "P/O 2-14 (west of Orr Brook)"),
    ("2", 582475.7, 5077967.2, "2-14", "P/O 2-14 (NE of Orr/Juniper Brooks)"),
    ("2", 584177.1, 5077967.2, "2-14", "P/O 2-14 (east of Dead/Jimmy Brooks)"),
    ("2", 582366.3, 5073310.3, "2-14", "P/O 2-14 (south of Skagrock Brook)"),
    ("2", 578605.8, 5078811.2, "2-12", "P/O 2-12 (east of Loring pipeline / west of Orr Brook)"),
    ("2", 576966.2, 5079188.1, "2-11-3", "P/O 2-11-3 (Ox Bowl subdivision common lots)"),
    ("2", 575525.9, 5077804.2, "2-11", "P/O 2-11 (west of Bell Field Rd / West Branch)"),
    ("2", 575290.6, 5075339.8, "2-7", "P/O 2-7 (tied across Babcock Brook to lot 7)"),
    ("2", 575372.2, 5075520.1, "2-7", "P/O 2-7 (west of Sweden Rd / Babcock Brook)"),
    # Map 3: road-split lots matching tax roll acres within 1-3%
    ("3", 578938.0, 5073513.0, "3-7", "P/O 3-7 (west of Danforth Rd; 62.1+81.5=143.6 vs 141.0 ac)"),
    ("3", 578731.0, 5073985.0, "3-11", "P/O 3-11 (west of Danforth Rd; 35.8+27.6=63.4 vs 61.0 ac)"),
    ("3", 578533.0, 5074576.0, "3-13", "P/O 3-13 (west of Danforth Rd; 5.2+16.8=22.1 vs 20.9 ac)"),
    ("3", 578857.0, 5074430.0, "3-14-1", "P/O 3-14-1 (east of Danforth Rd; 21.9+13.9=35.8 vs 34.4 ac)"),
    # Map 5: brook/wetland-split portions of lot 5-25
    ("5", 578833.0, 5074887.9, "5-25", "P/O 5-25 (east portion across wetland)"),
    ("5", 578896.4, 5075009.7, "5-25", "P/O 5-25 (east portion across wetland)"),
    ("5", 578903.3, 5074866.5, "5-25", "P/O 5-25 (east portion across wetland)"),
]

# Reassign specific labeled polygons that sit on a neighbor sheet's tile bleed
# Format: (sheet, rep_x_utm, rep_y_utm, target_parcelid, note)
LABELED_REASSIGN: list[tuple[str, float, float, str, str]] = [
    # On Map 4's SE corner, the greyed 0.45 ac sliver labeled '20-1' is Map 3 lot 20-1 (Smith, 0.50 ac)
    ("4", 578787.1, 5075785.1, "3-20-1", "Map 3 lot 20-1 (greyed inset corner on Map 4)"),
]

# Explicit tax-roll ID aliases (TRIO typos or retired/merged map lot labels)
TAX_ROLL_PID_FIX = {
    "5-4-11": "5-4-1",    # Commitment book prints '005-004-0011' (0.38 ac) for Map 5 lot 4-1
    "4-11-3": "4-11-1",   # 4-11-3 (3.0 ac, same owner McLaughlin) not drawn separately; 4-11-1 is 5.0 ac (= 2.0 + 3.0)
}

# Label merges where 2026 map omits an internal line and only one lot exists in the tax roll
LOT_MERGE_RULES = {
    ("1", ("5-1", "5-5")): ("5-5", "1-5-5", "2026 map shows 5-1 and 5-5 without a solid divider; 1-5-1 absent from 2026 tax roll"),
    ("2", ("9",)): ("9", "2-9", None),
    ("2", ("10",)): ("9", "2-9", "Z tie-bar across Sweden Rd joins lot 10 to 2-9 (482+660=1142 vs 1110 ac)"),
}

# Sheet priority when resolving tiny tile-edge overlaps
SHEET_PRIORITY = {"5": 5, "4": 4, "3": 3, "2": 2, "1": 1}


def load_tax_roll() -> dict[str, list[dict]]:
    with open(C.TAX_ROLL_JSON) as f:
        data = json.load(f)
    by_pid: dict[str, list[dict]] = defaultdict(list)
    for rec in data["records"]:
        for pid in rec["parcelids"]:
            pid_fixed = TAX_ROLL_PID_FIX.get(pid, pid)
            by_pid[pid_fixed].append(rec)
    return by_pid


def _clean_mp(geom) -> MultiPolygon | None:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= 1.0]
    if not parts:
        return None
    out = MultiPolygon(parts)
    if not out.is_valid:
        out = G.to_multipolygon(make_valid(out))
    return out


def build_parcels() -> list[dict]:
    with open(C.EXTRACTED_JSON) as f:
        extracted = json.load(f)
    tax_by_pid = load_tax_roll()
    cousub_utm = G.load_cousub_utm()

    # Step 1: Assign every extracted polygon a parcelid (or skip if water/road/sliver)
    assigned_pieces: dict[str, list[dict]] = defaultdict(list)
    skipped_unlbl = []
    anchor_used = [False] * len(SPLIT_ANCHORS)
    reassign_used = [False] * len(LABELED_REASSIGN)

    for sh in sorted(C.ALL_SHEETS, key=lambda s: -SHEET_PRIORITY[s]):
        for rec in extracted["sheets"][sh]["polygons"]:
            g = _clean_mp(shape(rec["geometry_utm"]))
            if g is None:
                continue
            lbls = rec["labels"]
            pid = None
            note = None
            is_partial = False
            raw_lot = None

            # Check explicit labeled-polygon reassignment first
            reassigned = False
            for ri, (rsh, rx, ry, rpid, rnote) in enumerate(LABELED_REASSIGN):
                if rsh == sh and not reassign_used[ri] and g.contains(Point(rx, ry)):
                    pid = rpid
                    raw_lot = lbls[0]["raw"] if lbls else rpid.split("-", 1)[1]
                    note = rnote
                    reassign_used[ri] = True
                    reassigned = True
                    break

            if not reassigned:
                if len(lbls) == 1:
                    lbl = lbls[0]
                    if lbl["via"] == "po":
                        tmap = lbl["target_map"]
                        pid = f"{tmap}-{lbl['lot']}"
                        raw_lot = lbl["raw"]
                        is_partial = True
                        note = f"P/O parcel on Map {sh} linked to {pid}"
                    else:
                        key = (sh, (lbl["lot"],))
                        if key in LOT_MERGE_RULES:
                            _, pid, note = LOT_MERGE_RULES[key]
                            raw_lot = lbl["raw"]
                        else:
                            pid = f"{sh}-{lbl['lot']}"
                            raw_lot = lbl["raw"]
                elif len(lbls) > 1:
                    lkey = (sh, tuple(sorted(l["lot"] for l in lbls)))
                    if lkey in LOT_MERGE_RULES:
                        _, pid, note = LOT_MERGE_RULES[lkey]
                        raw_lot = "/".join(l["raw"] for l in lbls)
                    else:
                        pid = f"{sh}-{lbls[0]['lot']}"
                        raw_lot = "/".join(l["raw"] for l in lbls)
                        note = f"WARNING: multi-label polygon {raw_lot}"
                else:
                    for ai, (ash, ax, ay, apid, anote) in enumerate(SPLIT_ANCHORS):
                        if ash == sh and not anchor_used[ai] and g.contains(Point(ax, ay)):
                            pid = apid
                            note = anote
                            raw_lot = f"P/O {apid}"
                            is_partial = True
                            anchor_used[ai] = True
                            break

            if pid is None:
                skipped_unlbl.append((sh, rec["poly_idx"], rec["area_acres"], rec["is_water_hint"]))
                continue

            # Map 4 lot 35-1 leaks south down the East Branch Mattawamkeag River channel below y=5078750
            if pid == "4-35-1" and g.bounds[1] < 5078700.0:
                g = _clean_mp(g.intersection(box(576700.0, 5078750.0, 577400.0, 5079300.0)))
                if g is None:
                    continue
                note = "Trimmed open East Branch Mattawamkeag River channel below y=5078750"

            assigned_pieces[pid].append({
                "sheet": sh,
                "geom": g,
                "raw_lot": raw_lot,
                "note": note,
                "is_partial": is_partial,
                "area_m2": g.area,
            })

    unused_anchors = [a for a, u in zip(SPLIT_ANCHORS, anchor_used) if not u]
    if unused_anchors:
        print(f"WARNING: {len(unused_anchors)} unused split anchors:")
        for a in unused_anchors:
            print(" ", a)
    unused_re = [r for r, u in zip(LABELED_REASSIGN, reassign_used) if not u]
    if unused_re:
        print(f"WARNING: {len(unused_re)} unused labeled reassignments:", unused_re)

    # Step 2: Dissolve pieces by parcelid
    merged: list[dict] = []
    for pid, pieces in assigned_pieces.items():
        u = _clean_mp(unary_union([p["geom"] for p in pieces]))
        if u is None:
            continue
        home_map = pid.split("-")[0]
        home_pieces = [p for p in pieces if p["sheet"] == home_map and not p["is_partial"]]
        if home_pieces:
            primary_sheet = home_map
        else:
            primary_sheet = max(pieces, key=lambda p: (SHEET_PRIORITY[p["sheet"]], p["area_m2"]))["sheet"]
        raw_lots = [p["raw_lot"] for p in pieces if p["raw_lot"]]
        notes = sorted(set(p["note"] for p in pieces if p["note"]))
        sheets_used = sorted(set(p["sheet"] for p in pieces), key=lambda s: int(s))
        if len(sheets_used) > 1:
            notes.append(f"Multi-sheet parcel (Maps {','.join(sheets_used)})")
        merged.append({
            "parcelid": pid,
            "map": home_map,
            "lot": pid.split("-", 1)[1],
            "lot_raw": raw_lots[0] if raw_lots else pid.split("-", 1)[1],
            "is_partial": all(p["is_partial"] for p in pieces),
            "source_sheet": primary_sheet,
            "note": "; ".join(notes) if notes else None,
            "geom_utm": u,
        })

    # Step 3: Clip to TIGER/cousub town boundary
    clipped_items: list[dict] = []
    trimmed_ac = 0.0
    for item in merged:
        before_ac = item["geom_utm"].area * C.ACRES_PER_M2
        g = _clean_mp(item["geom_utm"].intersection(cousub_utm))
        if g is None:
            continue
        trimmed_ac += max(0.0, before_ac - g.area * C.ACRES_PER_M2)
        item["geom_utm"] = g
        clipped_items.append(item)

    # Step 4: Enforce strict zero-overlap in UTM (smaller/detail parcels carve out of larger rural parcels)
    clipped_items.sort(key=lambda it: (it["geom_utm"].area, -SHEET_PRIORITY[it["source_sheet"]]))
    occupied = Polygon()
    final_items: list[dict] = []
    for item in clipped_items:
        g = item["geom_utm"]
        if not occupied.is_empty and g.intersects(occupied):
            g = _clean_mp(g.difference(occupied))
            if g is None:
                continue
        item["geom_utm"] = g
        occupied = occupied.union(g)
        final_items.append(item)

    # Step 5: Interior-hole sliver guard (drop degenerate holes < 200 m2 unoccupied by any parcel)
    for item in final_items:
        mp = item["geom_utm"]
        new_polys = []
        for p in mp.geoms:
            kept = []
            for h in p.interiors:
                hp = Polygon(h)
                if hp.area < 200.0 and occupied.intersection(hp).area < 0.25 * hp.area:
                    continue
                kept.append(h)
            new_polys.append(Polygon(p.exterior, kept))
        item["geom_utm"] = _clean_mp(MultiPolygon(new_polys))

    # Step 6: Convert to WGS84, round to 8 decimal places (~1 mm), and re-enforce validity + zero-overlap
    # (prevents coordinate-rounding micro-overlaps when reloading GeoJSONL!)
    final_items.sort(key=lambda it: (it["geom_utm"].area, -SHEET_PRIORITY[it["source_sheet"]]))
    occ_wgs = Polygon()
    wgs_items: list[dict] = []
    for item in final_items:
        gw = G.to_wgs84(item["geom_utm"])
        gw_dict = G.round_coords(mapping(gw), 8)
        gw = G.to_multipolygon(make_valid(shape(gw_dict)))
        if gw is None:
            continue
        if not occ_wgs.is_empty and gw.intersects(occ_wgs):
            gw = G.to_multipolygon(make_valid(gw.difference(occ_wgs)))
            if gw is None:
                continue
        # Keep only polygon components >= 1 m2
        parts = [p for p in gw.geoms if G.geodesic_area_m2(p) >= 1.0]
        if not parts:
            continue
        gw = G.to_multipolygon(make_valid(MultiPolygon(parts)))
        # Interior-hole sliver guard on final WGS84 geometry
        cleaned_parts = []
        for poly in gw.geoms:
            kept_h = []
            for h in poly.interiors:
                hp = Polygon(h)
                if G.geodesic_area_m2(hp) < 200.0 and occ_wgs.intersection(hp).area < 0.25 * hp.area:
                    continue
                kept_h.append(h)
            cleaned_parts.append(Polygon(poly.exterior, kept_h))
        gw = G.to_multipolygon(make_valid(MultiPolygon(cleaned_parts)))
        # Final UTM overlap-free check via Shapely difference on exact serialized coordinates
        occ_wgs = occ_wgs.union(gw)
        item["geom_wgs"] = gw
        item["calcacres"] = round(G.geodesic_acres(gw), 4)
        item["map_acres"] = round(item["geom_utm"].area * C.ACRES_PER_M2, 4)
        wgs_items.append(item)

    # Final exact zero-overlap enforcement in UTM on the rounded WGS84 output coordinates
    wgs_items.sort(key=lambda it: (it["geom_utm"].area, -SHEET_PRIORITY[it["source_sheet"]]))
    occ_utm_final = Polygon()
    zero_ov_items: list[dict] = []
    for item in wgs_items:
        gu = G.to_multipolygon(make_valid(G.to_utm(item["geom_wgs"])))
        if gu is None:
            continue
        if not occ_utm_final.is_empty and gu.intersects(occ_utm_final):
            ov = gu.intersection(occ_utm_final).area
            if ov > 1e-4:
                gu = G.to_multipolygon(make_valid(gu.difference(occ_utm_final)))
                if gu is None:
                    continue
                item["geom_wgs"] = G.to_multipolygon(make_valid(G.to_wgs84(gu)))
                item["calcacres"] = round(G.geodesic_acres(item["geom_wgs"]), 4)
        occ_utm_final = occ_utm_final.union(gu)
        zero_ov_items.append(item)
    wgs_items = zero_ov_items

    # Sort cleanly by numeric map/lot
    def sort_key(it):
        parts = it["parcelid"].split("-")
        out = []
        for seg in parts:
            num = "".join(ch for ch in seg if ch.isdigit())
            alpha = "".join(ch for ch in seg if not ch.isdigit())
            out.append((int(num) if num else 9999, alpha))
        return out

    wgs_items.sort(key=sort_key)

    # Compute combined-account summed calcacres so combined records report fair area_ratio
    acct_calc_sum: dict[int, float] = defaultdict(float)
    for item in wgs_items:
        recs = tax_by_pid.get(item["parcelid"], [])
        if recs:
            acct_calc_sum[recs[0]["tax_account"]] += item["calcacres"]

    features: list[dict] = []
    by_sheet: dict[str, list[dict]] = defaultdict(list)

    for item in wgs_items:
        pid = item["parcelid"]
        recs = tax_by_pid.get(pid, [])
        props = {
            "parcelid": pid,
            "map": item["map"],
            "lot": item["lot"],
            "lot_raw": item["lot_raw"],
            "is_partial": item["is_partial"],
            "calcacres": item["calcacres"],
            "map_acres": item["map_acres"],
            "taxacres": None,
            "area_ratio": None,
            "tax_roll_match": "unmatched",
            "tax_account": None,
            "map_lot_raw": None,
            "taxyear": C.TAX_YEAR,
            "owner": None,
            "mailing_addr": None,
            "owner_city": None,
            "owner_state": None,
            "owner_zip": None,
            "situs_addr": None,
            "land_value": None,
            "building_value": None,
            "exempt_value": None,
            "total_value": None,
            "tax_amount": None,
            "exemptions": None,
            "deed_ref": None,
            "book": None,
            "page": None,
            "sale_date": None,
            "secondary_accounts": None,
            "source_sheet": item["source_sheet"],
            "source_url": C.SHEET_URLS[item["source_sheet"]],
            "tax_roll_url": C.COMMITMENT_URL,
            "note": item["note"],
        }
        if recs:
            r = recs[0]
            ta = r["taxacres"]
            is_combined = len(r["parcelids"]) > 1
            ratio = None
            if ta and ta > 0:
                denom_calc = acct_calc_sum[r["tax_account"]] if is_combined else item["calcacres"]
                ratio = round(denom_calc / ta, 4)
            props.update({
                "tax_roll_match": "exact_combined" if is_combined else "exact",
                "tax_account": r["tax_account"],
                "map_lot_raw": r["map_lot_raw"],
                "owner": r["owner"],
                "mailing_addr": r["mailing_addr"],
                "owner_city": r["owner_city"],
                "owner_state": r["owner_state"],
                "owner_zip": r["owner_zip"],
                "situs_addr": r["situs_addr"],
                "taxacres": ta,
                "area_ratio": ratio,
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "exemptions": r["exemptions"] if r["exemptions"] else None,
                "deed_ref": r["deed_ref"],
                "book": r["book"],
                "page": r["page_ref"],
                "sale_date": r["sale_date"],
                "secondary_accounts": recs[1:] if len(recs) > 1 else None,
            })
            if is_combined:
                note_c = f"Combined tax account {r['map_lot_raw']}"
                props["note"] = f"{props['note']}; {note_c}" if props["note"] else note_c
            if pid == "5-4-1" and r["map_lot_raw"] == "005-004-0011":
                note_t = "Matched commitment book typo '005-004-0011'"
                props["note"] = f"{props['note']}; {note_t}" if props["note"] else note_t
            if pid == "4-11-1" and len(recs) > 1:
                note_s = "Includes unmapped secondary account 004-011-003 (3.0 ac, same owner)"
                props["note"] = f"{props['note']}; {note_s}" if props["note"] else note_s

        ft = {
            "type": "Feature",
            "properties": props,
            "geometry": mapping(item["geom_wgs"]),
        }
        features.append(ft)
        by_sheet[item["source_sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    with open(C.PARCELS_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, separators=(",", ":"))
    for sh, fts in by_sheet.items():
        G.write_geojsonl(os.path.join(C.BY_SHEET_DIR, f"map_{sh}.geojsonl"), fts)

    n_linked = sum(1 for ft in features if ft["properties"]["tax_account"] is not None)
    sum_ac = sum(ft["properties"]["calcacres"] for ft in features)
    big_unlbl = [x for x in skipped_unlbl if x[2] >= 1.0 and not x[3]]
    print(
        f"Built {len(features)} parcels ({n_linked} linked to tax roll, "
        f"sum_calcacres={sum_ac:.1f} ac, trimmed_at_tiger={trimmed_ac:.1f} ac)"
    )
    print(f"Skipped unlabeled polygons: {len(skipped_unlbl)} (non-water >= 1.0 ac: {len(big_unlbl)})")
    for x in sorted(big_unlbl, key=lambda r: -r[2])[:10]:
        print(f"  skipped M{x[0]} idx={x[1]} {x[2]:.2f} ac")
    return features


def main() -> None:
    C.ensure_dirs()
    build_parcels()


if __name__ == "__main__":
    main()
