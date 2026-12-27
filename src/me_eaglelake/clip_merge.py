"""Dissolve split parcels, enrich from 2021-2022 TRIO Property Tax Cards
(including multi-lot accounts missing from the KMZ join), enforce zero-overlap
geometry, and apply the interior-hole sliver guard.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from shapely import STRtree
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

import config as C
import geo_utils as G
from parse_tax_cards import norm_mbl

_MAP_LOT_RE = re.compile(r"^0*(\d+)-(.+)$")
_MAX_SLIVER_HOLE_M2 = 5.0
_OVERLAP_TOL_M2 = 0.001

# Verified KMZ labeling typo checked against adjacent parcel geometry (see README)
_MBL_ALIASES: dict[str, str] = {}


def _norm_map_lot(pid: str) -> tuple[str | None, str | None]:
    m = _MAP_LOT_RE.match(pid.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None, pid.strip()


def run() -> dict:
    C.ensure_dirs()
    with open(C.RAW_PARCELS_GEOJSONL) as f:
        raw_feats = [json.loads(line) for line in f if line.strip()]
    with open(C.TAX_CARDS_JSON) as f:
        cards = json.load(f)
    by_acct: dict[str, dict] = cards["by_account"]
    by_mbl: dict[str, list[str]] = cards["by_mbl_norm"]

    # Check if 34-0224 is physically adjacent to 34-023 before applying alias
    g_34023 = g_340224 = None
    for ft in raw_feats:
        ml = ft["properties"]["map_lot_raw"]
        if ml == "34-023":
            g_34023 = G.to_utm(shape(ft["geometry"]))
        elif ml == "34-0224":
            g_340224 = G.to_utm(shape(ft["geometry"]))
    if g_34023 is not None and g_340224 is not None and g_34023.distance(g_340224) < 5.0:
        _MBL_ALIASES["34-0224"] = "34-024"

    # Group split polygons sharing exact (parcelid_raw, tax_account)
    grouped: dict[tuple, list[dict]] = {}
    for ft in raw_feats:
        p = ft["properties"]
        if p["special"]:
            key = ("__SPECIAL__", p["parcelid_raw"])
        else:
            key = (p["parcelid_raw"], p["tax_account"] or 0)
        grouped.setdefault(key, []).append(ft)

    merged_items: list[tuple[dict, object]] = []
    used_pids: set[str] = set()
    card_matched_acct = 0
    card_matched_mbl = 0
    card_multi_lot_filled = 0
    holes_removed_total = 0

    for _, grp in sorted(grouped.items(), key=lambda kv: kv[1][0]["properties"]["parcelid_raw"]):
        p0 = grp[0]["properties"]
        pid = p0["parcelid_raw"]
        if pid in used_pids:
            suffix = 2
            while f"{pid}-D{suffix}" in used_pids:
                suffix += 1
            pid = f"{pid}-D{suffix}"
        used_pids.add(pid)

        geoms_wgs = [shape(x["geometry"]) for x in grp]
        gu = G.to_utm(geoms_wgs[0] if len(geoms_wgs) == 1 else unary_union(geoms_wgs))
        gu = G.clean_geom(gu, precision=None)
        if gu is None or gu.is_empty:
            continue
        gu, n_holes = G.remove_tiny_holes(gu, max_hole_m2=_MAX_SLIVER_HOLE_M2)
        holes_removed_total += n_holes

        acct = p0["tax_account"]
        match_kind = None
        r = None
        card_multi_lot = False

        if acct is not None and str(acct) in by_acct:
            r = by_acct[str(acct)]
            match_kind = "account"
            card_matched_acct += 1
            card_multi_lot = len(r["expanded_mbls"]) > 1
        elif acct is None and not p0["special"]:
            lookup_key = _MBL_ALIASES.get(pid, pid)
            hits = by_mbl.get(norm_mbl(lookup_key), [])
            if len(hits) == 1:
                acct = int(hits[0])
                r = by_acct[hits[0]]
                match_kind = "mbl_card_backfill"
                card_matched_mbl += 1
                card_multi_lot = len(r["expanded_mbls"]) > 1
                if card_multi_lot:
                    card_multi_lot_filled += 1

        # Prefer newer 2024 KMZ attributes; backfill missing fields from tax cards
        owner = p0["owner"] or (r["owner"] if r else None)
        co_owner = r["co_owner"] if r else None
        mailing_addr = r["mailing_addr"] if r else None
        situs_addr = p0["situs_addr"] or (r["situs_addr"] if r else None)
        neighborhood = r["neighborhood"] if r else None
        zone = r["zone"] if r else None
        sale_date = r["sale_date"] if r else None
        sale_price = r["sale_price"] if r else None
        year_built = r["year_built"] if r else None
        year_remodeled = r["year_remodeled"] if r else None
        sqft_footprint = r["sqft_footprint"] if r else None

        deed_ref = p0["deed_ref"] or (r["deed_ref"] if r else None)
        book = p0["book"] or (r["book"] if r else None)
        page = p0["page"] or (r["page"] if r else None)

        taxacres = p0["taxacres"]
        land_v = p0["land_value"]
        bldg_v = p0["building_value"]
        exempt_v = p0["exempt_value"]
        net_v = p0["net_assess"]
        total_v = p0["total_value"]

        if match_kind == "mbl_card_backfill" and r is not None:
            if not card_multi_lot:
                # Single-lot card missing from KMZ join: safe to backfill values & acres
                if taxacres is None:
                    taxacres = r["card_acres"]
                if (land_v or 0) == 0 and (bldg_v or 0) == 0 and (total_v or 0) == 0:
                    land_v = r["card_land"]
                    bldg_v = r["card_building"]
                    exempt_v = r["card_exempt"]
                    net_v = r["card_total"]
                    total_v = r["card_total"]
            else:
                # Multi-lot account: do NOT duplicate account-wide dollars/acres onto sibling lots
                if (land_v or 0) == 0 and (bldg_v or 0) == 0 and (total_v or 0) == 0:
                    land_v = bldg_v = exempt_v = net_v = total_v = None
                taxacres = None
        elif not owner and (total_v or 0) == 0 and (land_v or 0) == 0 and (bldg_v or 0) == 0:
            land_v = bldg_v = exempt_v = net_v = total_v = None

        if taxacres is not None and taxacres <= 0:
            taxacres = None

        map_num, lot = _norm_map_lot(pid)
        props = {
            "parcelid": pid,
            "map": map_num,
            "lot": lot,
            "map_lot_raw": p0["map_lot_raw"],
            "tax_account": acct,
            "owner": owner,
            "co_owner": co_owner,
            "mailing_addr": mailing_addr,
            "situs_addr": situs_addr,
            "taxacres": taxacres,
            "calcacres": None,  # computed after overlap resolution
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": exempt_v,
            "net_assess": net_v,
            "total_value": total_v,
            "card_year": r["card_year"] if r else None,
            "card_total_value": r["card_total"] if r else None,
            "card_date": r["card_date"] if r else None,
            "card_multi_lot": card_multi_lot,
            "card_match_kind": match_kind,
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "sale_date": sale_date,
            "sale_price": sale_price,
            "year_built": year_built,
            "year_remodeled": year_remodeled,
            "sqft_footprint": sqft_footprint,
            "zone": zone,
            "neighborhood": neighborhood,
            "parts_dissolved": len(grp),
            "source_url": C.KMZ_URL,
            "cards_url": C.TAX_CARDS_URL,
        }
        merged_items.append((props, gu))

    # Zero-overlap resolver: larger parcel keeps the shared sliver if area > tolerance
    # (ties broken by parcelid order)
    order = sorted(range(len(merged_items)), key=lambda i: (-merged_items[i][1].area, merged_items[i][0]["parcelid"]))
    rank = {i: pos for pos, i in enumerate(order)}
    geoms = [item[1] for item in merged_items]
    tree = STRtree(geoms)
    overlaps_resolved = 0
    overlap_area_removed_m2 = 0.0
    for i in order:
        gi = geoms[i]
        for j in tree.query(gi):
            if j == i:
                continue
            gj = geoms[j]
            if not gi.intersects(gj):
                continue
            inter = gi.intersection(gj)
            if inter.area <= _OVERLAP_TOL_M2:
                continue
            victim = j if rank[j] > rank[i] else i
            keeper = i if victim == j else j
            diff = G.clean_geom(geoms[victim].difference(geoms[keeper]), precision=None)
            if diff is not None and not diff.is_empty:
                geoms[victim] = diff
                if victim == i:
                    gi = diff
                overlaps_resolved += 1
                overlap_area_removed_m2 += inter.area

    # Write final WGS84 GeoJSONL; re-run overlap subtraction on round-tripped UTM geoms
    # in case precision snapping touched any boundary by ~1 cm.
    wgs_geoms = []
    for gu in geoms:
        gu_clean = G.clean_geom(gu, precision=None)
        if gu_clean is None or gu_clean.is_empty:
            wgs_geoms.append(None)
            continue
        gu_clean, nh = G.remove_tiny_holes(gu_clean, max_hole_m2=_MAX_SLIVER_HOLE_M2)
        holes_removed_total += nh
        gw = G.clean_geom(G.to_wgs84(gu_clean), precision=None)
        if gw is not None and not gw.is_empty and not G.to_utm(gw).is_valid:
            gu_snap = G.clean_geom(gu_clean, precision=1e-3)
            if gu_snap is not None and not gu_snap.is_empty:
                gw = G.clean_geom(G.to_wgs84(gu_snap), precision=None)
        wgs_geoms.append(gw)

    # Second-pass exact overlap check on final round-tripped geometries
    final_utm = [G.to_utm(gw) if gw is not None else None for gw in wgs_geoms]
    valid_idxs = [idx for idx, g in enumerate(final_utm) if g is not None and not g.is_empty]
    tree2 = STRtree([final_utm[idx] for idx in valid_idxs])
    for local_i, i in enumerate(valid_idxs):
        gi = final_utm[i]
        for local_j in tree2.query(gi):
            j = valid_idxs[local_j]
            if j <= i:
                continue
            gj = final_utm[j]
            if not gi.intersects(gj):
                continue
            inter = gi.intersection(gj)
            if inter.area <= _OVERLAP_TOL_M2:
                continue
            victim = j if rank[j] > rank[i] else i
            keeper = i if victim == j else j
            diff = G.clean_geom(final_utm[victim].difference(final_utm[keeper]), precision=None)
            if diff is not None and not diff.is_empty:
                final_utm[victim] = diff
                wgs_geoms[victim] = G.clean_geom(G.to_wgs84(diff), precision=None)
                if victim == i:
                    gi = diff
                overlaps_resolved += 1
                overlap_area_removed_m2 += inter.area

    features = []
    for (props, _), gw, gu_f in zip(merged_items, wgs_geoms, final_utm):
        if gw is None or gw.is_empty or gu_f is None or gu_f.is_empty:
            continue
        props["calcacres"] = round(G.area_acres(gu_f), 4)
        features.append({"type": "Feature", "properties": props, "geometry": mapping(gw)})

    with open(C.PARCELS_GEOJSONL, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")

    summary = {
        "raw_features": len(raw_feats),
        "merged_parcels": len(features),
        "dissolved_split_groups": sum(1 for grp in grouped.values() if len(grp) > 1),
        "mbl_aliases_applied": dict(_MBL_ALIASES),
        "card_matched_by_account": card_matched_acct,
        "card_matched_by_mbl_backfill": card_matched_mbl,
        "card_multi_lot_backfilled": card_multi_lot_filled,
        "overlaps_resolved": overlaps_resolved,
        "overlap_area_removed_m2": round(overlap_area_removed_m2, 3),
        "tiny_holes_removed": holes_removed_total,
        "match_kinds": dict(Counter(ft["properties"]["card_match_kind"] for ft in features)),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
