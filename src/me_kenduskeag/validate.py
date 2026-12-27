"""Independent validation for digitized Kenduskeag, ME parcels + 2026 commitment-book linkage."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely import STRtree
import config as C
import geo_utils as G


def validate(geojsonl_path: str = C.PARCELS_GEOJSONL):
    feats = G.read_geojsonl(geojsonl_path)
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    aland_m2 = float(json.load(open(C.COUSUB_GEO))["features"][0]["properties"]["aland"])
    aland_ac = aland_m2 * G.ACRES_PER_M2

    roll = json.load(open(C.TAX_ROLL_JSON))
    # Total roll accounts excluding dummy $0 blank record 953 and town-wide utility map 11
    real_accts = [a for a in roll["accounts"] if a.get("map_lot_raw") and a.get("map") != "11"]
    total_roll_val = sum(a["total_value"] for a in real_accts)

    geoms_geo = []
    geoms_utm = []
    invalid = empty = 0
    with_lot = with_tax_ac = linked_parcels = 0
    linked_acct_ids = set()
    linked_val = 0
    ratios = []
    total_area_ac = 0.0
    in_area_m2 = 0.0
    total_verts = 0

    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        if g.is_empty:
            empty += 1
            continue
        if not g.is_valid:
            invalid += 1
        geoms_geo.append(g)
        gu = G.to_utm(g)
        geoms_utm.append(gu)
        ac = G.geodesic_area_acres(g)
        total_area_ac += ac
        in_area_m2 += G.to_utm(g).intersection(cousub_utm).area
        if p.get("lot"):
            with_lot += 1
        if p.get("taxacres") is not None:
            with_tax_ac += 1
            if p["taxacres"] > 0:
                ratios.append(ac / p["taxacres"])
        if p.get("tax_account") is not None:
            linked_parcels += 1
            if p["tax_account"] not in linked_acct_ids:
                linked_acct_ids.add(p["tax_account"])
                linked_val += int(p.get("total_value") or 0)
            for sa in p.get("secondary_accounts") or []:
                if sa["account"] not in linked_acct_ids:
                    linked_acct_ids.add(sa["account"])
                    linked_val += int(sa.get("total_value") or 0)
        # Count vertices
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for part in parts:
            total_verts += len(part.exterior.coords)
            for h in part.interiors:
                total_verts += len(h.coords)

    # Check pairwise overlaps > 1.0 m2
    tree = STRtree(geoms_utm)
    n_ov = 0
    max_ov = 0.0
    for i, gi in enumerate(geoms_utm):
        for j in tree.query(gi):
            if j <= i:
                continue
            inter = gi.intersection(geoms_utm[j])
            a = inter.area
            if a > 1.0:
                n_ov += 1
                if a > max_ov:
                    max_ov = a

    containment = 100.0 * in_area_m2 / max(1.0, sum(g.area for g in geoms_utm))
    cov_aland = 100.0 * total_area_ac / aland_ac
    ratios_arr = np.array(ratios, dtype=np.float64) if ratios else np.array([])

    print(f"=== VALIDATION: {geojsonl_path} ===")
    print(f"  Parcels:          {len(feats)} (invalid={invalid}, empty={empty}, verts={total_verts:,})")
    print(f"  Overlaps (>1m2):  {n_ov} (max={max_ov:.2f} m2)")
    print(f"  Total area:       {total_area_ac:.2f} ac / {aland_ac:.2f} ac ALAND ({cov_aland:.2f}%)")
    print(f"  Containment:      {containment:.4f}% inside TIGER Kenduskeag")
    print(f"  With lot label:   {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"  With taxacres:    {with_tax_ac}/{len(feats)} ({100*with_tax_ac/max(1,len(feats)):.1f}%)")
    print(f"  Linked parcels:   {linked_parcels}/{len(feats)} ({100*linked_parcels/max(1,len(feats)):.1f}%)")
    print(f"  Linked accounts:  {len(linked_acct_ids)}/{len(real_accts)} ({100*len(linked_acct_ids)/max(1,len(real_accts)):.2f}%) excl. blank #953 & map-11 utilities")
    print(f"  Linked value:     ${linked_val:,} / ${total_roll_val:,} ({100*linked_val/max(1,total_roll_val):.2f}%)")
    if len(ratios_arr):
        within_25 = 100.0 * np.mean((ratios_arr >= 0.75) & (ratios_arr <= 1.25))
        print(
            f"  calc/taxacres (n={len(ratios_arr)}): median={np.median(ratios_arr):.3f} "
            f"p10={np.percentile(ratios_arr,10):.3f} p90={np.percentile(ratios_arr,90):.3f} "
            f"within ±25%={within_25:.1f}%"
        )
    return {
        "n_parcels": len(feats),
        "invalid": invalid,
        "empty": empty,
        "overlaps": n_ov,
        "max_overlap_m2": round(max_ov, 2),
        "total_acres": round(total_area_ac, 2),
        "aland_acres": round(aland_ac, 2),
        "coverage_aland_pct": round(cov_aland, 2),
        "containment_pct": round(containment, 4),
        "linked_accounts": len(linked_acct_ids),
        "total_real_accounts": len(real_accts),
        "linked_value": linked_val,
        "total_roll_value": total_roll_val,
    }


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    validate(p)
