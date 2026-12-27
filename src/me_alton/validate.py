"""Independent validation for digitized Alton, ME parcels + 2026 commitment-book linkage."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely.geometry import shape
from shapely import STRtree
import config as C
import geo_utils as G


def validate(geojsonl_path: str = C.PARCELS_GEOJSONL, write_report: bool = True):
    feats = G.read_geojsonl(geojsonl_path)
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    town_ac = G.geodesic_area_acres(cousub_geo)

    roll = json.load(open(C.TAX_ROLL_JSON))
    # Exclude blank $0 records (612, 776), unmapped park record (619), utility map 99 (495), and Versant Power utility (01-99-00-00)
    real_accts = [
        a for a in roll["accounts"]
        if a.get("map_lot_raw") and a.get("map") != "99" and a.get("map_lot_raw") != "01-99-00-00"
    ]
    total_roll_val = sum(a["total_value"] for a in real_accts)

    geoms_utm = []
    invalid = empty = 0
    with_lot = with_tax_ac = linked_parcels = 0
    linked_acct_ids = set()
    linked_val = 0
    ratios = []
    total_area_ac = 0.0
    in_area_m2 = 0.0
    total_verts = 0

    # Also detect tiny interior-hole slivers (< 50 m2) inside parcel polygons
    n_holes_total = 0
    n_hole_slivers = 0

    for ft in feats:
        p = ft["properties"]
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
            for sa in p.get("secondary_accounts") or []:
                if sa["account"] not in linked_acct_ids:
                    linked_acct_ids.add(sa["account"])
                    linked_val += int(sa.get("total_value") or 0)
        parts = gu.geoms if hasattr(gu, "geoms") else [gu]
        for part in parts:
            total_verts += len(part.exterior.coords)
            for h in part.interiors:
                total_verts += len(h.coords)
                n_holes_total += 1
                from shapely.geometry import Polygon
                if Polygon(h).area < 50.0:
                    n_hole_slivers += 1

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
    cov_pct = 100.0 * total_area_ac / town_ac
    ratios_arr = np.array(ratios, dtype=np.float64) if ratios else np.array([])
    within_25 = float(100.0 * np.mean((ratios_arr >= 0.75) & (ratios_arr <= 1.25))) if len(ratios_arr) else 0.0

    report = {
        "town": "Alton, ME",
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "source_url": C.SOURCE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "n_parcels": len(feats),
        "invalid": invalid,
        "empty": empty,
        "total_vertices": total_verts,
        "overlaps_gt_1m2": n_ov,
        "max_overlap_m2": round(max_ov, 2),
        "interior_holes": n_holes_total,
        "interior_hole_slivers_lt_50m2": n_hole_slivers,
        "total_acres": round(total_area_ac, 2),
        "town_acres_tiger": round(town_ac, 2),
        "coverage_pct": round(cov_pct, 2),
        "containment_pct": round(containment, 4),
        "with_lot": with_lot,
        "with_taxacres": with_tax_ac,
        "linked_parcels": linked_parcels,
        "linked_accounts": len(linked_acct_ids),
        "total_real_accounts": len(real_accts),
        "linked_accounts_pct": round(100.0 * len(linked_acct_ids) / max(1, len(real_accts)), 2),
        "linked_value": linked_val,
        "total_roll_value": total_roll_val,
        "linked_value_pct": round(100.0 * linked_val / max(1, total_roll_val), 2),
        "area_ratio_median": round(float(np.median(ratios_arr)), 3) if len(ratios_arr) else None,
        "area_ratio_p10": round(float(np.percentile(ratios_arr, 10)), 3) if len(ratios_arr) else None,
        "area_ratio_p90": round(float(np.percentile(ratios_arr, 90)), 3) if len(ratios_arr) else None,
        "area_ratio_within_25pct": round(within_25, 1),
    }

    print(f"=== VALIDATION: {geojsonl_path} ===")
    print(f"  Parcels:          {report['n_parcels']} (invalid={invalid}, empty={empty}, verts={total_verts:,})")
    print(f"  Overlaps (>1m2):  {n_ov} (max={max_ov:.2f} m2)")
    print(f"  Hole slivers:     {n_hole_slivers} / {n_holes_total} holes (<50 m2)")
    print(f"  Total area:       {total_area_ac:.2f} ac / {town_ac:.2f} ac TIGER ({cov_pct:.2f}%)")
    print(f"  Containment:      {containment:.4f}% inside TIGER Alton")
    print(f"  With lot label:   {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"  With taxacres:    {with_tax_ac}/{len(feats)} ({100*with_tax_ac/max(1,len(feats)):.1f}%)")
    print(f"  Linked parcels:   {linked_parcels}/{len(feats)} ({100*linked_parcels/max(1,len(feats)):.1f}%)")
    print(f"  Linked accounts:  {len(linked_acct_ids)}/{len(real_accts)} ({report['linked_accounts_pct']:.2f}%)")
    print(f"  Linked value:     ${linked_val:,} / ${total_roll_val:,} ({report['linked_value_pct']:.2f}%)")
    if len(ratios_arr):
        print(
            f"  calc/taxacres (n={len(ratios_arr)}): median={report['area_ratio_median']:.3f} "
            f"p10={report['area_ratio_p10']:.3f} p90={report['area_ratio_p90']:.3f} "
            f"within ±25%={within_25:.1f}%"
        )

    if write_report:
        os.makedirs(C.QA_DIR, exist_ok=True)
        out_p = os.path.join(C.QA_DIR, "validation_report.json")
        with open(out_p, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote {out_p}")
    return report


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    validate(p)
