"""Stage 6: independently validate output/belmont/parcels.geojsonl and 2026 tax-roll linkage."""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    sheet_polys = json.load(open(os.path.join(C.WORK_DIR, "sheet_polys.json")))
    index_union_geo = G.to_geo(unary_union([shape(v["geometry_utm"]).buffer(10.0) for v in sheet_polys.values()]))
    land_sheet_ac = sum(v["area_acres"] for v in sheet_polys.values())
    tax_roll = json.load(open(TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_tiger = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    inside_index = sum(G.geodesic_area_acres(g.intersection(index_union_geo)) for g in geoms)
    containment_tiger = 100.0 * inside_tiger / max(1e-9, tot_ac)
    containment_index = 100.0 * inside_index / max(1e-9, tot_ac)

    pids = Counter(f["properties"]["parcelid"] for f in feats)
    dup_pids = {k: v for k, v in pids.items() if v > 1}

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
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
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    loose_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "loose")

    linked_accts = set()
    for f in linked_feats:
        linked_accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    total_book_tax = tax_roll["expected_totals"]["tax"]
    parcel_accts = [r for r in tax_roll["records"] if r["canonical_key"]]
    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    distinct_keys = len(set(r["canonical_key"] for r in parcel_accts))
    linked_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts))

    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None
    ]
    ratios = [r for r in all_ratios if 0.2 <= r <= 5.0]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(
        f"Total area:        {tot_ac:.2f} ac / {land_sheet_ac:.1f} ac Index land ({100*tot_ac/land_sheet_ac:.2f}%) "
        f"| / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)"
    )
    print(f"Containment Index: {containment_index:.4f}%  |  TIGER 2024: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(f"Distinct lots:     {linked_keys}/{distinct_keys} ({100*linked_keys/distinct_keys:.2f}%)")
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} "
        f"({100*len(linked_accts)/max(1, len(parcel_accts)):.2f}%)"
    )
    print(
        f"Assessment linked: ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/total_book_val:.2f}%)"
    )
    print(
        f"Tax linked:        ${linked_tax:,.2f} / ${total_book_tax:,.2f} "
        f"({100*linked_tax/total_book_tax:.2f}%)"
    )
    if all_ratios:
        print(
            f"Area ratio (all):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )
    if ratios:
        print(f"Area ratio (0.2-5): n={len(ratios)} med={np.median(ratios):.3f}")

    print("\nBy sheet:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in parcel_accts if r["map"] == s]
        s_keys = len(set(r["canonical_key"] for r in s_accts))
        s_lk_keys = len(set(r["canonical_key"] for r in s_accts if r["account"] in linked_accts))
        s_linked = sum(1 for r in s_accts if r["account"] in linked_accts)
        print(
            f"  map_{s}: {len(sub):3d} parcels  {sac:7.1f} / {sheet_polys[s]['area_acres']:.1f} ac  "
            f"lot={slot:3d}  tax_linked={slk:3d}  lots={s_lk_keys}/{s_keys}  accts={s_linked}/{len(s_accts)}"
        )
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "sheet_acres": sheet_polys[s]["area_acres"],
            "lots_linked": s_lk_keys,
            "lots_total": s_keys,
            "accounts_linked": s_linked,
            "accounts_total": len(s_accts),
        }

    if unlinked:
        print(f"\nUnlinked commitment-book accounts ({len(unlinked)}):")
        for r in unlinked:
            print(f"  acct={r['account']:3d} ml={r['map_lot_raw']} ac={r['taxacres']} val=${r['total_value']:,} owner={r['owner']}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_acres": round(tot_ac, 2),
        "land_sheet_acres": round(land_sheet_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "containment_index_pct": round(containment_index, 4),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "loose_matches": loose_n,
        "distinct_lots_linked": linked_keys,
        "distinct_lots_total": distinct_keys,
        "accounts_linked": len(linked_accts),
        "total_accounts": tax_roll["n_accounts"],
        "assessment_linked": linked_val,
        "total_book_value": total_book_val,
        "assessment_linked_pct": round(100.0 * linked_val / total_book_val, 2),
        "tax_linked": linked_tax,
        "total_book_tax": total_book_tax,
        "tax_linked_pct": round(100.0 * linked_tax / total_book_tax, 2),
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "by_sheet": by_sheet,
    }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
