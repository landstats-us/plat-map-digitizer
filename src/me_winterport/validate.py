"""Independently validate output/winterport/parcels.geojsonl and commitment-book linkage."""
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
    roll23 = json.load(open(C.TAX_ROLL_2023_JSON))
    roll27 = json.load(open(C.TAX_ROLL_2027_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_area = sum(G.geodesic_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside_area / max(1e-9, tot_ac)

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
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
                    max_ov_m2 = max(max_ov_m2, a_m2)

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked23 = [f for f in feats if f["properties"]["tax_account_2023"] is not None]
    linked27 = [f for f in feats if f["properties"]["tax_account_2027"] is not None]

    accts23 = set()
    for f in linked23:
        accts23.add(f["properties"]["tax_account_2023"])
        for sec in (f["properties"].get("secondary_accounts_2023") or []):
            accts23.add(sec["account"])

    accts27 = set()
    for f in linked27:
        accts27.add(f["properties"]["tax_account_2027"])
        for sec in (f["properties"].get("secondary_accounts_2027") or []):
            accts27.add(sec["account"])

    rec23 = {r["account"]: r for r in roll23["records"]}
    rec27 = {r["account"]: r for r in roll27["records"]}
    val23 = sum(rec23[a]["total_value"] for a in accts23 if a in rec23)
    tot23 = roll23["final_totals"]["total"]
    val27 = sum(rec27[a]["total_value"] for a in accts27 if a in rec27)
    tot27 = roll27["final_totals"]["total"]

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_partial")
    ]
    ratios_clean = [r for r in ratios if 0.2 <= r <= 5.0]

    print(f"Parcels:             {len(feats)}")
    print(f"Invalid/empty:       {invalid}")
    print(f"Overlaps (>1 m2):    {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Total area:          {tot_ac:.2f} ac / {cousub_ac:.2f} ac town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment:         {containment_pct:.4f}%")
    print(f"With lot label:      {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:       {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Linked 2023-2024:    {len(linked23)}/{len(feats)} parcels | {len(accts23)}/{roll23['with_map_lot']} ml-accts | ${val23:,}/${tot23:,} ({100*val23/tot23:.2f}%)")
    print(f"Linked 2027:         {len(linked27)}/{len(feats)} parcels | {len(accts27)}/{roll27['with_map_lot']} ml-accts | ${val27:,}/${tot27:,} ({100*val27/tot27:.2f}%)")
    if ratios:
        within_25 = sum(1 for r in ratios if 0.75 <= r <= 1.33)
        print(
            f"Area ratio (all):    n={len(ratios)} med={np.median(ratios):.3f} "
            f"p10={np.percentile(ratios, 10):.3f} p90={np.percentile(ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(ratios)} ({100*within_25/len(ratios):.1f}%)"
        )
    if ratios_clean:
        print(f"Area ratio (0.2-5):  n={len(ratios_clean)} med={np.median(ratios_clean):.3f}")

    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["source_sheet"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk23 = sum(1 for f in sub if f["properties"]["tax_account_2023"] is not None)
        print(f"  {s}: {len(sub):3d} parcels  {sac:7.1f} ac  lot={slot:3d}  roll23={slk23:3d}")


if __name__ == "__main__":
    main()
