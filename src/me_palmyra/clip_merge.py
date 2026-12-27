"""Dissolve split parcels, join/enrich from 2026 Real Estate Commitment Book,
enforce zero-overlap geometry, and apply interior-hole sliver guard.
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

_MAP_LOT_RE = re.compile(r"^0*(\d+)-(.+)$")
_MAX_SLIVER_HOLE_M2 = 5.0
_OVERLAP_TOL_M2 = 0.01


def _norm_map_lot(pid: str, map_sheet: str | None) -> tuple[str | None, str | None]:
    m = _MAP_LOT_RE.match(pid.strip())
    if m:
        return m.group(1), m.group(2).strip()
    if map_sheet and map_sheet != "0":
        return map_sheet, pid.strip()
    return None, pid.strip()


def _canon_mbl_key(mbl: str | None) -> str | None:
    """Normalize MBL tokens for fallback matching (e.g. '008-008-1' -> '008-008-001')."""
    if not mbl:
        return None
    parts = [p.strip().upper() for p in re.split(r"[-\s]+", mbl.strip()) if p.strip()]
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    norm = [f"{int(parts[0]):03d}", f"{int(parts[1]):03d}"]
    for p in parts[2:]:
        norm.append(f"{int(p):03d}" if p.isdigit() else p)
    return "-".join(norm)


def run() -> dict:
    C.ensure_dirs()
    with open(C.RAW_PARCELS_GEOJSONL) as f:
        raw_feats = [json.loads(line) for line in f if line.strip()]
    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)
    by_acct: dict[str, dict] = roll["by_account"]
    by_canon_mbl: dict[str, list[dict]] = {}
    for rec in roll["records"]:
        ck = _canon_mbl_key(rec.get("map_lot"))
        if ck:
            by_canon_mbl.setdefault(ck, []).append(rec)

    # Group split polygons sharing exact (parcelid_raw, tax_account)
    grouped: dict[tuple, list[dict]] = {}
    for ft in raw_feats:
        p = ft["properties"]
        if p["special"]:
            key = ("__SPECIAL__", p["parcelid_raw"])
        else:
            key = (p["parcelid_raw"], p["tax_account"] or 0)
        grouped.setdefault(key, []).append(ft)

    # Pass 1: reserve exact tax_account matches so fallback MBL never double-assigns
    matched_roll_accts: set[int] = set()
    for grp in grouped.values():
        acct = grp[0]["properties"]["tax_account"]
        if acct and str(acct) in by_acct:
            matched_roll_accts.add(acct)

    merged_items: list[tuple[dict, object]] = []
    used_pids: set[str] = set()
    roll_matched_by_acct = 0
    roll_matched_by_mbl = 0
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
        match_method = None
        r = by_acct.get(str(acct)) if acct else None
        if r is not None:
            match_method = "account"
            roll_matched_by_acct += 1
        elif not p0["special"]:
            # Unambiguous fallback match on canonical Map/Lot ONLY if roll acct is unused
            ck = _canon_mbl_key(pid)
            cands = [c for c in by_canon_mbl.get(ck, []) if c["account"] not in matched_roll_accts]
            if len(cands) == 1:
                r = cands[0]
                matched_roll_accts.add(r["account"])
                match_method = "map_lot_fallback"
                roll_matched_by_mbl += 1

        if r is not None:
            tax_account = r["account"]
            owner = r["owner"]
            co_owner = r["co_owner"]
            mailing_addr = r["mailing_addr"]
            situs_addr = r["situs_addr"] or p0["situs_addr"]
            taxacres = r["acres"] if r["acres"] and r["acres"] > 0 else p0["taxacres"]
            land_v = r["land_value"]
            bldg_v = r["building_value"]
            exempt_v = r["exempt_value"]
            exempt_code = r["exempt_code"]
            net_v = r["net_assess"]
            total_v = r["total_value"]
            tax_2026 = r["tax_2026"]
            deed_ref = r["deed_ref"]
            book = r["book"]
            page = r["page"]
            sale_date = r["sale_date"]
            sw_ac = r["softwood_acres"]
            mw_ac = r["mixedwood_acres"]
            hw_ac = r["hardwood_acres"]
            ot_ac = r["other_acres"]
            roll_mbl = r["map_lot"]
        else:
            tax_account = acct
            owner = p0["owner"]
            co_owner = None
            mailing_addr = p0["mailing_addr"]
            situs_addr = p0["situs_addr"]
            taxacres = p0["taxacres"]
            land_v = p0["land_value"]
            bldg_v = p0["building_value"]
            exempt_v = p0["exempt_value"]
            total_v = p0["total_value"]
            net_v = (total_v - (exempt_v or 0)) if total_v is not None else None
            exempt_code = None
            tax_2026 = None
            deed_ref = book = page = sale_date = None
            sw_ac = mw_ac = hw_ac = ot_ac = None
            roll_mbl = None

        # Zeroed unowned placeholder polygons -> NULL values
        if not owner and (total_v or 0) == 0:
            land_v = bldg_v = exempt_v = net_v = total_v = None
        if taxacres is not None and taxacres <= 0:
            taxacres = None

        map_num, lot = _norm_map_lot(pid, p0.get("map_sheet"))
        gis_ac_sum = round(sum((x["properties"].get("gis_acres") or 0.0) for x in grp), 4) or None

        props = {
            "parcelid": pid,
            "map": map_num,
            "lot": lot,
            "map_lot_raw": p0["map_lot_raw"] or p0["kml_name"],
            "roll_map_lot": roll_mbl,
            "tax_account": tax_account,
            "kml_account": acct,
            "owner": owner,
            "co_owner": co_owner,
            "mailing_addr": mailing_addr,
            "situs_addr": situs_addr,
            "taxacres": taxacres,
            "gis_acres": gis_ac_sum,
            "calcacres": None,  # filled after overlap resolution
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": exempt_v,
            "exempt_code": exempt_code,
            "net_assess": net_v,
            "total_value": total_v,
            "tax_2026": tax_2026,
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "sale_date": sale_date,
            "softwood_acres": sw_ac,
            "mixedwood_acres": mw_ac,
            "hardwood_acres": hw_ac,
            "other_acres": ot_ac,
            "source_layer": p0["source_layer"],
            "parts_dissolved": len(grp),
            "roll_matched": r is not None,
            "match_method": match_method,
            "source_url": C.KML_URL,
            "portal_url": C.PORTAL_URL,
            "commitment_url": C.COMMITMENT_ML_URL,
        }
        merged_items.append((props, gu))

    # Zero-overlap resolver:
    # 1) Drop NO DATA duplicates completely contained in another polygon.
    # 2) For attributed carve-outs (>=95% contained in a larger polygon), punch the
    #    carve-out out of the enclosing parcel so the smaller lot is preserved.
    # 3) For minor shared boundary slivers, larger parcel keeps the sliver.
    order = sorted(range(len(merged_items)), key=lambda i: (-merged_items[i][1].area, merged_items[i][0]["parcelid"]))
    rank = {idx: pos for pos, idx in enumerate(order)}
    geoms = [item[1] for item in merged_items]
    dropped: set[int] = set()
    tree = STRtree(geoms)
    overlaps_resolved = 0
    carveouts_punched = 0
    nodata_dups_dropped = 0
    overlap_area_removed_m2 = 0.0
    for i in order:
        if i in dropped or geoms[i] is None or geoms[i].is_empty:
            continue
        gi = geoms[i]
        for j in tree.query(gi):
            if j == i or j in dropped or geoms[j] is None or geoms[j].is_empty:
                continue
            gj = geoms[j]
            if not gi.intersects(gj):
                continue
            inter = gi.intersection(gj)
            if inter.area <= _OVERLAP_TOL_M2:
                continue
            # Determine larger (keeper candidate) and smaller (victim candidate)
            big, small = (i, j) if rank[i] < rank[j] else (j, i)
            small_props = merged_items[small][0]
            small_area = geoms[small].area
            if small_props["source_layer"] == "NO DATA" and inter.area >= 0.99 * small_area:
                dropped.add(small)
                geoms[small] = None
                nodata_dups_dropped += 1
                overlap_area_removed_m2 += inter.area
                if small == i:
                    break
                continue
            if small_props["source_layer"] != "NO DATA" and inter.area >= 0.95 * small_area:
                # Carve-out lot inside enclosing parcel -> punch hole in outer parcel
                diff = G.clean_geom(geoms[big].difference(geoms[small]), precision=None)
                if diff is not None and not diff.is_empty:
                    geoms[big] = diff
                    if big == i:
                        gi = diff
                    carveouts_punched += 1
                    overlap_area_removed_m2 += inter.area
                continue
            victim, keeper = small, big
            diff = G.clean_geom(geoms[victim].difference(geoms[keeper]), precision=None)
            if diff is not None and not diff.is_empty:
                geoms[victim] = diff
                if victim == i:
                    gi = diff
                overlaps_resolved += 1
                overlap_area_removed_m2 += inter.area

    # Also track how many parcels share a tax_account (expected 1-to-1 after dissolve)
    acct_counts = Counter(
        p["tax_account"]
        for (p, _), gu in zip(merged_items, geoms)
        if gu is not None and not gu.is_empty and p["tax_account"] is not None
    )

    features = []
    for idx, ((props, _), gu) in enumerate(zip(merged_items, geoms)):
        if idx in dropped or gu is None or gu.is_empty:
            continue
        gu_clean = G.clean_geom(gu, precision=None)
        if gu_clean is None or gu_clean.is_empty:
            continue
        gu_clean, nh = G.remove_tiny_holes(gu_clean, max_hole_m2=_MAX_SLIVER_HOLE_M2)
        holes_removed_total += nh
        props["calcacres"] = round(G.area_acres(gu_clean), 4)
        props["account_shared_parcels"] = (
            acct_counts[props["tax_account"]] if props["tax_account"] is not None else 0
        )
        gw = G.clean_geom(G.to_wgs84(gu_clean), precision=None)
        if gw is None or gw.is_empty:
            continue
        if not G.to_utm(gw).is_valid:
            gu_snap = G.clean_geom(gu_clean, precision=1e-3)
            if gu_snap is not None and not gu_snap.is_empty:
                gw = G.clean_geom(G.to_wgs84(gu_snap), precision=None)
        if gw is None or gw.is_empty:
            continue
        features.append({"type": "Feature", "properties": props, "geometry": mapping(gw)})

    with open(C.PARCELS_GEOJSONL, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")

    summary = {
        "raw_features": len(raw_feats),
        "merged_parcels": len(features),
        "dissolved_split_groups": sum(1 for grp in grouped.values() if len(grp) > 1),
        "roll_matched_by_acct": roll_matched_by_acct,
        "roll_matched_by_mbl_fallback": roll_matched_by_mbl,
        "roll_matched_total": roll_matched_by_acct + roll_matched_by_mbl,
        "overlaps_resolved": overlaps_resolved,
        "carveouts_punched": carveouts_punched,
        "nodata_dups_dropped": nodata_dups_dropped,
        "overlap_area_removed_m2": round(overlap_area_removed_m2, 3),
        "tiny_holes_removed": holes_removed_total,
        "shared_account_groups": sum(1 for v in acct_counts.values() if v > 1),
        "source_layers": dict(Counter(ft["properties"]["source_layer"] for ft in features)),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
