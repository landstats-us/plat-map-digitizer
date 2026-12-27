"""Dissolve split parcels, join/enrich from 2025 Real Estate Commitment Book,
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


def _max_book_num(deed_ref: str | None) -> int:
    if not deed_ref:
        return 0
    bs = [int(x) for x in re.findall(r"B(\d+)P", deed_ref, re.I)]
    return max(bs) if bs else 0


def run() -> dict:
    C.ensure_dirs()
    with open(C.RAW_PARCELS_GEOJSONL) as f:
        raw_feats = [json.loads(line) for line in f if line.strip()]
    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)
    by_acct: dict[str, dict] = roll["by_account"]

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
    roll_matched = 0
    filled_from_roll = 0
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
        r = by_acct.get(str(acct)) if acct else None
        if r:
            roll_matched += 1

        # Prefer full KMZ owner (PDF truncates long names), fill missing from 2025 roll
        owner = p0["owner"]
        co_owner = r["co_owner"] if r else None
        mailing_addr = r["mailing_addr"] if r else None
        exempt_code = r["exempt_code"] if r else None
        tax_2025 = r["tax_2025"] if r else None
        situs_addr = p0["situs_addr"] or (r["situs_addr"] if r else None)

        land_v = p0["land_value"]
        bldg_v = p0["building_value"]
        exempt_v = p0["exempt_value"]
        net_v = p0["net_assess"]
        total_v = p0["total_value"]
        taxacres = p0["taxacres"]
        deed_ref = p0["deed_ref"]
        book = p0["book"]
        page = p0["page"]
        sale_date = p0["sale_date"]
        sale_price = p0["sale_price"]

        # Track whether KMZ is newer (2026 edit or higher deed book)
        kmz_newer = (p0.get("edit_date") == "2026") or (
            r is not None and _max_book_num(deed_ref) > _max_book_num(r.get("deed_ref"))
        )

        if r and not owner:
            owner = r["owner"]
            land_v = r["land_value"]
            bldg_v = r["building_value"]
            exempt_v = r["exempt_value"]
            net_v = r["net_assess"]
            total_v = r["total_value"]
            taxacres = r["acres"]
            if not deed_ref:
                deed_ref = r["deed_ref"]
                book = r["book"]
                page = r["page"]
                sale_date = sale_date or r["sale_date"]
            filled_from_roll += 1
        elif r and not kmz_newer:
            # Fill missing deed / acres when KMZ has none
            if not deed_ref and r["deed_ref"]:
                deed_ref = r["deed_ref"]
                book = r["book"]
                page = r["page"]
                sale_date = sale_date or r["sale_date"]
            if (taxacres is None or taxacres <= 0) and r["acres"]:
                taxacres = r["acres"]

        # Treat zeroed unowned placeholder parcels as NULL values
        if not owner and (total_v or 0) == 0:
            land_v = bldg_v = exempt_v = net_v = total_v = None
        if taxacres is not None and taxacres <= 0:
            taxacres = None

        map_num, lot = _norm_map_lot(pid, p0.get("map_sheet"))
        kmz_ac_sum = round(sum((x["properties"].get("kmz_acres") or 0.0) for x in grp), 4) or None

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
            "gis_acres": kmz_ac_sum,
            "calcacres": None,  # set after overlap resolution
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": exempt_v,
            "exempt_code": exempt_code,
            "net_assess": net_v,
            "total_value": total_v,
            "tax_2025": tax_2025,
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "sale_date": sale_date,
            "sale_price": sale_price,
            "year_built": p0["year_built"],
            "zone": p0["zone"],
            "softwood_acres": p0["softwood_acres"],
            "mixedwood_acres": p0["mixedwood_acres"],
            "hardwood_acres": p0["hardwood_acres"],
            "other_acres": p0["other_acres"],
            "edit_date": p0["edit_date"],
            "source_layer": p0["layer"],
            "parts_dissolved": len(grp),
            "roll_matched": r is not None,
            "kmz_newer_than_roll": kmz_newer,
            "source_url": C.KMZ_URL,
            "portal_url": C.PORTAL_URL,
        }
        merged_items.append((props, gu))

    # Zero-overlap resolver: larger parcel keeps the shared sliver if area > tolerance
    # (ties broken by parcelid order)
    order = sorted(range(len(merged_items)), key=lambda i: (-merged_items[i][1].area, merged_items[i][0]["parcelid"]))
    geoms = [item[1] for item in merged_items]
    tree = STRtree(geoms)
    overlaps_resolved = 0
    overlap_area_removed_m2 = 0.0
    for idx_pos, i in enumerate(order):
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
            # Subtract from the smaller parcel (later in `order`)
            pos_j = order.index(j)
            victim = j if pos_j > idx_pos else i
            keeper = i if victim == j else j
            diff = G.clean_geom(geoms[victim].difference(geoms[keeper]), precision=None)
            if diff is not None and not diff.is_empty:
                geoms[victim] = diff
                overlaps_resolved += 1
                overlap_area_removed_m2 += inter.area

    # Write final WGS84 GeoJSONL
    features = []
    for (props, _), gu in zip(merged_items, geoms):
        gu_clean = G.clean_geom(gu, precision=None)
        if gu_clean is None or gu_clean.is_empty:
            continue
        gu_clean, nh = G.remove_tiny_holes(gu_clean, max_hole_m2=_MAX_SLIVER_HOLE_M2)
        holes_removed_total += nh
        props["calcacres"] = round(G.area_acres(gu_clean), 4)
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
        "roll_matched": roll_matched,
        "filled_from_roll": filled_from_roll,
        "overlaps_resolved": overlaps_resolved,
        "overlap_area_removed_m2": round(overlap_area_removed_m2, 3),
        "tiny_holes_removed": holes_removed_total,
        "source_layers": dict(Counter(ft["properties"]["source_layer"] for ft in features)),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
