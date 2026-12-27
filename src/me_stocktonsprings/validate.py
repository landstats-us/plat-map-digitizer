"""Independently validate output/stocktonsprings/parcels.geojsonl and 2026 tax-roll linkage."""
from __future__ import annotations
import json
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_geojson_geom(C.COUSUB_GEO)
    cousub_ac = G.geodesic_acres(cousub)
    roll = json.load(open(C.TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside = sum(G.geodesic_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside / max(1e-9, tot_ac)

    tree = STRtree(geoms)
    overlaps = 0
    max_ov = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov = max(max_ov, a_m2)

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked = [f for f in feats if f["properties"]["tax_account"] is not None]
    accts = set()
    for f in linked:
        accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            accts.add(sec["account"])
    rec_by_acct = {r["account"]: r for r in roll["records"]}
    val_linked = sum(rec_by_acct[a]["total_value"] for a in accts if a in rec_by_acct)
    val_tot = roll["final_totals"]["total"]

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_partial")
    ]

    print(f"Parcels:           {len(feats)}")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov:.2f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment:       {containment_pct:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Linked 2026 roll:  {len(linked)}/{len(feats)} parcels | {len(accts)}/{roll['with_map_lot']} ml-accts | ${val_linked:,}/${val_tot:,} ({100*val_linked/val_tot:.2f}%)")
    if ratios:
        w25 = sum(1 for r in ratios if 0.75 <= r <= 1.33)
        print(f"Area ratio:        n={len(ratios)} med={np.median(ratios):.3f} p10={np.percentile(ratios,10):.3f} p90={np.percentile(ratios,90):.3f} within ±25%: {w25}/{len(ratios)} ({100*w25/len(ratios):.1f}%)")

    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["source_sheet"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        print(f"  {s:3s}: {len(sub):3d} parcels  {sac:7.1f} ac  lot={slot:3d}  roll26={slk:3d}")


if __name__ == "__main__":
    main()
