"""Independent validation for digitized Mattawamkeag, ME parcels + 2026 valuation-book linkage."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely.geometry import shape
from shapely import STRtree
import config as C
import geo_utils as G


def validate(geojsonl_path: str = C.PARCELS_GEOJSONL):
    feats = G.read_geojsonl(geojsonl_path)
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    props_bdy = json.load(open(C.COUSUB_GEO))["features"][0]["properties"]
    aland_m2 = float(props_bdy["aland"])
    awater_m2 = float(props_bdy.get("awater", 0.0))
    aland_ac = aland_m2 * G.ACRES_PER_M2
    total_town_ac = (aland_m2 + awater_m2) * G.ACRES_PER_M2

    roll = json.load(open(C.TAX_ROLL_JSON))
    real_accts = [
        r for r in roll["records"]
        if not r.get("is_personal_only") and not r.get("is_blank_map") and r.get("map") != "27"
        and (r.get("total_value", 0) > 0 or r.get("exempt_value", 0) > 0 or (r.get("taxacres") or 0) > 0)
    ]
    total_roll_val = sum(r["total_value"] for r in real_accts)
    total_roll_tax = round(sum(r["real_tax"] for r in real_accts), 2)

    geoms_utm = []
    invalid = empty = 0
    with_lot = with_tax_ac = linked_parcels = 0
    linked_acct_ids = set()
    linked_val = 0
    linked_tax = 0.0
    ratios = []
    total_area_ac = 0.0
    in_area_m2 = 0.0
    total_verts = 0
    dup_pids = set()
    seen_pids = set()
    spurious_holes = 0

    for ft in feats:
        p = ft["properties"]
        pid = p["parcelid"]
        if pid in seen_pids:
            dup_pids.add(pid)
        seen_pids.add(pid)
        g = shape(ft["geometry"])
        if g.is_empty:
            empty += 1
            continue
        if not g.is_valid:
            invalid += 1
        gu = G.to_utm(g)
        geoms_utm.append(gu)
        ac = G.geodesic_area_acres(g)
        total_area_ac += ac
        in_area_m2 += gu.intersection(cousub_utm).area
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
                linked_tax += float(p.get("real_tax") or p.get("tax_amount") or 0.0)
            for sa in p.get("secondary_accounts") or []:
                if sa["account"] not in linked_acct_ids:
                    linked_acct_ids.add(sa["account"])
                    linked_val += int(sa.get("total_value") or 0)
                    linked_tax += float(sa.get("real_tax") or sa.get("tax_amount") or 0.0)
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for part in parts:
            total_verts += len(part.exterior.coords)
            for h in part.interiors:
                total_verts += len(h.coords)
                spurious_holes += 1

    tree = STRtree(geoms_utm)
    n_ov = 0
    max_ov = 0.0
    for i, gi in enumerate(geoms_utm):
        for j in tree.query(gi):
            if j <= i:
                continue
            a = gi.intersection(geoms_utm[j]).area
            if a > 1.0:
                n_ov += 1
                if a > max_ov:
                    max_ov = a

    containment = 100.0 * in_area_m2 / max(1.0, sum(g.area for g in geoms_utm))
    cov_aland = 100.0 * total_area_ac / aland_ac
    ratios_arr = np.array(ratios, dtype=np.float64) if ratios else np.array([])
    ratio_stats = {}
    if len(ratios_arr):
        ratio_stats = {
            "n": int(len(ratios_arr)),
            "median": round(float(np.median(ratios_arr)), 3),
            "p10": round(float(np.percentile(ratios_arr, 10)), 3),
            "p90": round(float(np.percentile(ratios_arr, 90)), 3),
            "within_25pct": round(float(100.0 * np.mean((ratios_arr >= 0.75) & (ratios_arr <= 1.25))), 1),
        }

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "n_parcels": len(feats),
        "duplicate_parcelids": sorted(dup_pids),
        "invalid": invalid,
        "empty": empty,
        "vertices": total_verts,
        "interior_holes": spurious_holes,
        "overlaps_gt_1m2": n_ov,
        "max_overlap_m2": round(max_ov, 2),
        "total_acres": round(total_area_ac, 2),
        "aland_acres": round(aland_ac, 2),
        "town_total_acres": round(total_town_ac, 2),
        "coverage_aland_pct": round(cov_aland, 2),
        "containment_pct": round(containment, 4),
        "with_lot": with_lot,
        "with_taxacres": with_tax_ac,
        "linked_parcels": linked_parcels,
        "linked_accounts": len(linked_acct_ids),
        "total_real_accounts": len(real_accts),
        "pct_accounts_linked": round(100.0 * len(linked_acct_ids) / max(1, len(real_accts)), 2),
        "linked_value": linked_val,
        "total_real_value": total_roll_val,
        "pct_value_linked": round(100.0 * linked_val / max(1, total_roll_val), 2),
        "linked_real_tax": round(linked_tax, 2),
        "total_real_tax": total_roll_tax,
        "area_ratio": ratio_stats,
    }

    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"=== VALIDATION: {geojsonl_path} ===")
    print(f"  Parcels:          {len(feats)} (dup_pids={len(dup_pids)}, invalid={invalid}, empty={empty}, holes={spurious_holes}, verts={total_verts:,})")
    print(f"  Overlaps (>1m2):  {n_ov} (max={max_ov:.2f} m2)")
    print(f"  Total area:       {total_area_ac:.2f} ac / {aland_ac:.2f} ac ALAND ({cov_aland:.2f}%)")
    print(f"  Containment:      {containment:.4f}% inside TIGER Mattawamkeag")
    print(f"  With lot label:   {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"  With taxacres:    {with_tax_ac}/{len(feats)} ({100*with_tax_ac/max(1,len(feats)):.1f}%)")
    print(f"  Linked parcels:   {linked_parcels}/{len(feats)} ({100*linked_parcels/max(1,len(feats)):.1f}%)")
    print(f"  Linked accounts:  {len(linked_acct_ids)}/{len(real_accts)} ({report['pct_accounts_linked']:.2f}%)")
    print(f"  Linked value:     ${linked_val:,} / ${total_roll_val:,} ({report['pct_value_linked']:.2f}%)")
    if ratio_stats:
        print(
            f"  calc/taxacres (n={ratio_stats['n']}): median={ratio_stats['median']:.3f} "
            f"p10={ratio_stats['p10']:.3f} p90={ratio_stats['p90']:.3f} "
            f"within ±25%={ratio_stats['within_25pct']:.1f}%"
        )
    return report


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    validate(p)
