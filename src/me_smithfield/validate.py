"""Independently validate output/smithfield/parcels.geojsonl and FY 2026-27 tax-roll linkage."""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import shape, Polygon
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

    tiny_holes = 0
    for g in geoms:
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for p in parts:
            for ring in p.interiors:
                if G.geodesic_area_m2(Polygon(ring)) < 1.0:
                    tiny_holes += 1

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    loose_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "loose")

    primary_accts = set(f["properties"]["tax_account"] for f in linked_feats)
    linked_accts = set(primary_accts)
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    parcel_accts = [r for r in tax_roll["records"] if not r.get("is_utility") and r.get("canonical_key")]
    distinct_keys = len(set(r["canonical_key"] for r in parcel_accts))
    primary_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in primary_accts))
    all_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts))

    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    primary_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in primary_accts if a in rec_by_acct), 2)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    parcel_book_val = sum(r["total_value"] for r in parcel_accts)
    parcel_book_tax = round(sum(r["tax_amount"] for r in parcel_accts), 2)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    total_book_tax = tax_roll["expected_totals"]["tax"]

    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    all_ratios = [f["properties"]["area_ratio"] for f in feats if f["properties"]["area_ratio"] is not None]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Tiny holes (<1m2): {tiny_holes}")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}% (KVCOG official digitized tax-map polygons)")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(
        f"Distinct lots:     primary={primary_keys}/{distinct_keys} ({100*primary_keys/distinct_keys:.2f}%) | "
        f"incl. secondary={all_keys}/{distinct_keys} ({100*all_keys/distinct_keys:.2f}%)"
    )
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} non-utility "
        f"({100*len(linked_accts)/len(parcel_accts):.2f}%) | {len(linked_accts)}/{tax_roll['n_accounts']} total"
    )
    print(
        f"Parcel value:      ${linked_val:,.0f} / ${parcel_book_val:,.0f} "
        f"({100*linked_val/parcel_book_val:.2f}%) | primary=${primary_val:,.0f}"
    )
    print(
        f"Total book value:  ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/total_book_val:.2f}% — $2.063M is CMP utility acct 156 / 001-CMP)"
    )
    print(
        f"Parcel tax:        ${linked_tax:,.2f} / ${parcel_book_tax:,.2f} "
        f"({100*linked_tax/parcel_book_tax:.2f}%) | total book=${total_book_tax:,.2f}"
    )
    if all_ratios:
        print(
            f"Area ratio (all):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy sheet:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in parcel_accts if r["map"] == s]
        s_keys = len(set(r["canonical_key"] for r in s_accts))
        s_pri = len(set(r["canonical_key"] for r in s_accts if r["account"] in primary_accts))
        s_all = len(set(r["canonical_key"] for r in s_accts if r["account"] in linked_accts))
        print(
            f"  map{s:4s}: {len(sub):3d} parcels  {sac:7.1f} ac  tax_linked={slk:3d}  "
            f"pri_lots={s_pri:3d}/{s_keys:3d}  all_lots={s_all:3d}/{s_keys:3d}"
        )
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "primary_lots_linked": s_pri,
            "all_lots_linked": s_all,
            "lots_total": s_keys,
        }

    if unlinked:
        print(f"\nUnlinked non-utility commitment-book accounts ({len(unlinked)}):")
        for r in sorted(unlinked, key=lambda x: x["canonical_key"] or ""):
            print(f"  acct={r['account']:4d} ml={r['map_lot_raw']} ac={r['taxacres']} val=${r['total_value']:,} owner={r['owner']}")

    unlinked_parcels = [f for f in feats if f["properties"]["tax_account"] is None]
    if unlinked_parcels:
        print(f"\nUnlinked GIS polygons ({len(unlinked_parcels)}):")
        for f in unlinked_parcels:
            p = f["properties"]
            print(f"  pid={p['parcelid']} raw={p['label_raw']} ac={p['calcacres']:.2f} note={p['note']}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "tiny_holes_lt_1m2": tiny_holes,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "loose_matches": loose_n,
        "primary_lots_linked": primary_keys,
        "all_lots_linked": all_keys,
        "distinct_lots_total": distinct_keys,
        "accounts_linked": len(linked_accts),
        "parcel_accounts": len(parcel_accts),
        "total_accounts": tax_roll["n_accounts"],
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "parcel_book_value": parcel_book_val,
        "total_book_value": total_book_val,
        "parcel_value_linked_pct": round(100.0 * linked_val / parcel_book_val, 2),
        "total_book_value_linked_pct": round(100.0 * linked_val / total_book_val, 2),
        "tax_linked": linked_tax,
        "parcel_book_tax": parcel_book_tax,
        "total_book_tax": total_book_tax,
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "unlinked_accounts": [
            {
                "account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "taxacres": r["taxacres"],
                "total_value": r["total_value"],
                "owner": r["owner"],
            }
            for r in sorted(unlinked, key=lambda x: x["canonical_key"] or "")
        ],
        "by_sheet": by_sheet,
    }
    out_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
