"""Independently validate output/exeter/parcels.geojsonl and 2026 tax-roll linkage."""
from __future__ import annotations
import json
import os
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G

TIGER_ALAND_M2 = 99875578.0  # tiger_data.me_cousub cosbidfp='2301924110' ALAND


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_geojson_geom(C.COUSUB_GEO)
    cousub_ac = G.geodesic_acres(cousub)
    aland_ac = TIGER_ALAND_M2 / 4046.8564224
    roll = json.load(open(C.TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas_m2 = [G.geodesic_area_m2(g) for g in geoms]
    tot_m2 = sum(areas_m2)
    tot_ac = tot_m2 / 4046.8564224
    inside_m2 = sum(G.geodesic_area_m2(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside_m2 / max(1e-9, tot_m2)
    pct_vs_aland = 100.0 * tot_m2 / TIGER_ALAND_M2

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

    hole_details = []
    unoccupied_holes = 0
    for i, (f, g) in enumerate(zip(feats, geoms)):
        pid = f["properties"]["parcelid"]
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            for ring in poly.interiors:
                hp = Polygon(ring)
                hm2 = G.geodesic_area_m2(hp)
                occ = []
                for j in tree.query(hp):
                    j = int(j)
                    if j == i:
                        continue
                    oa = G.geodesic_area_m2(geoms[j].intersection(hp))
                    if oa > 1.0:
                        occ.append({"parcelid": feats[j]["properties"]["parcelid"], "area_m2": round(oa, 1)})
                if not occ:
                    unoccupied_holes += 1
                hole_details.append({"parcelid": pid, "area_m2": round(hm2, 1), "occupied_by": occ})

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
    ml_accts = {r["account"] for r in roll["records"] if r.get("map_lot")}
    linked_ml = len(accts & ml_accts)

    missing_csz = sum(
        1 for r in roll["records"]
        if not r.get("owner_city") or not r.get("owner_state") or not r.get("owner_zip")
    )

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_partial")
    ]
    w25 = sum(1 for r in ratios if 0.75 <= r <= 1.33) if ratios else 0

    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "county_geoid": C.COUNTY_GEOID,
        "cousub_geoid": C.COUSUB_FULL,
        "tax_year": C.TAX_YEAR,
        "parcels": len(feats),
        "invalid_or_empty": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov, 4),
        "interior_holes_total": len(hole_details),
        "interior_holes_unoccupied": unoccupied_holes,
        "interior_holes": hole_details,
        "total_area_ac": round(tot_ac, 2),
        "tiger_total_ac": round(cousub_ac, 2),
        "tiger_aland_ac": round(aland_ac, 2),
        "acres_vs_town_pct": round(100.0 * tot_ac / cousub_ac, 2),
        "acres_vs_aland_pct": round(pct_vs_aland, 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "with_lot_label": with_lot,
        "with_lot_label_pct": round(100.0 * with_lot / max(1, len(feats)), 2),
        "with_taxacres": with_ac,
        "linked_parcels": len(linked),
        "linked_accounts": len(accts),
        "linked_ml_accounts": linked_ml,
        "roll_with_ml_accounts": roll["with_map_lot"],
        "roll_total_accounts": roll["record_count"],
        "roll_reconciled": roll["reconciled"],
        "roll_page_mismatches": len(roll["page_total_mismatches"]),
        "roll_missing_csz": missing_csz,
        "roll_value_linked": val_linked,
        "roll_value_total": val_tot,
        "roll_value_pct": round(100.0 * val_linked / val_tot, 2),
        "area_ratio_stats": {
            "n": len(ratios),
            "median": round(float(np.median(ratios)), 3) if ratios else None,
            "p10": round(float(np.percentile(ratios, 10)), 3) if ratios else None,
            "p90": round(float(np.percentile(ratios, 90)), 3) if ratios else None,
            "within_25pct_count": w25,
            "within_25pct_pct": round(100.0 * w25 / len(ratios), 1) if ratios else None,
        },
    }
    report_path = os.path.join(C.OUTPUT_DIR, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Parcels:           {len(feats)}")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov:.2f} m2)")
    print(f"Interior holes:    {len(hole_details)} (unoccupied={unoccupied_holes})")
    print(f"Total area:        {tot_ac:.2f} ac / {aland_ac:.2f} ac ALAND ({pct_vs_aland:.2f}%) | {cousub_ac:.2f} ac town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment:       {containment_pct:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Linked 2026 roll:  {len(linked)}/{len(feats)} parcels | {linked_ml}/{roll['with_map_lot']} ml-accts (+{len(accts)-linked_ml} no_ml = {len(accts)}) | ${val_linked:,}/${val_tot:,} ({100*val_linked/val_tot:.2f}%)")
    print(f"Roll missing CSZ:  {missing_csz}")
    if ratios:
        print(f"Area ratio:        n={len(ratios)} med={np.median(ratios):.3f} p10={np.percentile(ratios,10):.3f} p90={np.percentile(ratios,90):.3f} within ±25%: {w25}/{len(ratios)} ({100*w25/len(ratios):.1f}%)")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
