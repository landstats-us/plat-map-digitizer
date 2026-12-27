"""Stage 4: independently validate output/chester/parcels.geojsonl and 2026 Valuation Book linkage."""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_tiger = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment_tiger = 100.0 * inside_tiger / max(1e-9, tot_ac)

    pids = Counter(f["properties"]["parcelid"] for f in feats)
    dup_pids = {k: v for k, v in pids.items() if v > 1}

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    ov_pairs = []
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
                    ov_pairs.append((feats[i]["properties"]["parcelid"], feats[j]["properties"]["parcelid"], round(a_m2, 2)))

    with_lot = sum(1 for f in feats if f["properties"].get("lot"))
    with_ac = sum(1 for f in feats if f["properties"].get("taxacres") is not None)
    linked_feats = [f for f in feats if f["properties"].get("tax_account") is not None]
    exact_n = sum(1 for f in feats if f["properties"].get("tax_roll_match") == "exact")
    loose_n = sum(1 for f in feats if f["properties"].get("tax_roll_match") == "loose")

    primary_accts = set(f["properties"]["tax_account"] for f in linked_feats)
    linked_accts = set(primary_accts)
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    re_accts = [r for r in tax_roll["records"] if r["map"] != "17"]
    pers_accts = [r for r in tax_roll["records"] if r["map"] == "17"]

    linked_re_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    re_book_val = sum(r["total_value"] for r in re_accts)
    linked_re_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    re_book_tax = round(sum(r["tax_amount"] for r in re_accts), 2)
    total_book_tax = tax_roll["expected_totals"]["grand_total_tax"]

    unlinked = [r for r in re_accts if r["account"] not in linked_accts]
    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"].get("area_ratio") is not None
    ]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    if ov_pairs:
        print("  Overlap samples:", ov_pairs[:10])
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(
        f"RE accounts:       {len(linked_accts & {r['account'] for r in re_accts})}/{len(re_accts)} "
        f"({100*len(linked_accts & {r['account'] for r in re_accts})/len(re_accts):.2f}%) "
        f"[Map 17 personal prop excl: {len(pers_accts)} accts]"
    )
    print(f"RE value linked:   ${linked_re_val:,.0f} / ${re_book_val:,.0f} ({100*linked_re_val/re_book_val:.2f}%)")
    print(f"RE tax linked:     ${linked_re_tax:,.2f} / ${re_book_tax:,.2f} ({100*linked_re_tax/re_book_tax:.2f}%) | book grand=${total_book_tax:,.2f}")
    if all_ratios:
        print(
            f"Area ratio (all):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy sheet:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if str(f["properties"]["map"]) == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"].get("tax_account") is not None)
        s_accts = [r for r in re_accts if r["map"] == s]
        s_all = sum(1 for r in s_accts if r["account"] in linked_accts)
        print(f"  map_{s:2s}: {len(sub):3d} parcels  {sac:8.1f} ac  tax_linked={slk:3d}  accts={s_all:3d}/{len(s_accts):3d}")
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "accounts_linked": s_all,
            "accounts_total": len(s_accts),
        }

    if unlinked:
        print(f"\nUnlinked RE Valuation Book accounts ({len(unlinked)}):")
        for r in unlinked[:60]:
            print(f"  {r['canonical_key']:10s} ac={str(r['taxacres']):>7s} val=${r['total_value']:>11,} owner={r['owner']} | {r['situs_addr']}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "loose_matches": loose_n,
        "re_accounts_linked": len(linked_accts & {r["account"] for r in re_accts}),
        "re_accounts_total": len(re_accts),
        "personal_prop_accounts_excl": len(pers_accts),
        "re_value_linked": linked_re_val,
        "re_book_value": re_book_val,
        "re_value_linked_pct": round(100.0 * linked_re_val / re_book_val, 2),
        "re_tax_linked": linked_re_tax,
        "re_book_tax": re_book_tax,
        "total_book_tax": total_book_tax,
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "unlinked_keys": [r["canonical_key"] for r in unlinked],
        "by_sheet": by_sheet,
    }
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
