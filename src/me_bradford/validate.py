"""Stage 4: Independently validate output/bradford/parcels.geojsonl and 2026 tax-roll linkage.
Produces qa/bradford/validation_report.json and qa/bradford/final_parcels_vs_tiger.png.
"""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from matplotlib.collections import PatchCollection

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
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov_m2 = max(max_ov_m2, a_m2)

    # Interior hole sliver check
    tiny_holes = 0
    for g in geoms:
        gu = G.to_utm(g)
        for p in (gu.geoms if hasattr(gu, "geoms") else [gu]):
            for r in p.interiors:
                from shapely.geometry import Polygon
                if Polygon(r).area <= 25.0:
                    tiny_holes += 1

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    match_counts = Counter(f["properties"]["tax_roll_match"] for f in feats)

    primary_accts = set(f["properties"]["tax_account"] for f in linked_feats)
    linked_accts = set(primary_accts)
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    parcel_accts = [r for r in tax_roll["records"] if r["canonical_key"]]
    distinct_keys = len(set(r["canonical_key"] for r in parcel_accts))
    primary_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in primary_accts))
    all_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts))

    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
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
    print(f"Tiny holes (<=25m2): {tiny_holes}")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels {dict(match_counts)}")
    print(
        f"Distinct lots:     primary={primary_keys}/{distinct_keys} ({100*primary_keys/distinct_keys:.2f}%) | "
        f"incl. secondary={all_keys}/{distinct_keys} ({100*all_keys/distinct_keys:.2f}%)"
    )
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} mapped "
        f"({100*len(linked_accts)/len(parcel_accts):.2f}%) | {len(linked_accts)}/{tax_roll['n_accounts']} total"
    )
    print(
        f"Parcel value:      ${linked_val:,.0f} / ${parcel_book_val:,.0f} "
        f"({100*linked_val/parcel_book_val:.2f}%) | primary=${primary_val:,.0f}"
    )
    print(
        f"Total book value:  ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/total_book_val:.2f}%)"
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
            f"  M{s:2s}: {len(sub):3d} parcels  {sac:7.1f} ac  tax_linked={slk:3d}  "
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
        print(f"\nUnlinked mapped commitment-book accounts ({len(unlinked)}):")
        for r in sorted(unlinked, key=lambda x: (int(x["map"]), x["canonical_key"] or "")):
            print(f"  acct={r['account']:4d} ml={r['map_lot_raw']:18s} key={r['canonical_key']:10s} ac={str(r['taxacres']):6s} val=${r['total_value']:>8,} {r['owner'][:32]}")

    # Render QA plot: final_parcels_vs_tiger.png
    tiger_utm = G.to_utm(cousub)
    roads = G.load_roads_utm()
    fig, ax = plt.subplots(figsize=(14, 14))
    tx, ty = tiger_utm.exterior.xy
    ax.plot(tx, ty, "k-", lw=2.2, zorder=10, label="TIGER 2301906575")

    color_map = {
        "exact": "#4daf4a",
        "loose": "#8dd35f",
        "combined_exact": "#377eb8",
        "combined_loose": "#6baed6",
        "combined_part": "#9ecae1",
        "multi_label": "#ff7f00",
        "unmatched": "#e41a1c",
    }
    by_kind = {}
    for f, g in zip(feats, geoms):
        k = f["properties"]["tax_roll_match"]
        if not f["properties"]["lot"]:
            k = "unlabeled"
        gu = G.to_utm(g)
        for p in (gu.geoms if hasattr(gu, "geoms") else [gu]):
            by_kind.setdefault(k, []).append(MplPoly(list(p.exterior.coords), closed=True))
    color_map["unlabeled"] = "#bbbbbb"

    for k, patches in by_kind.items():
        pc = PatchCollection(patches, facecolor=color_map.get(k, "#999999"), edgecolor="#222222", lw=0.25, alpha=0.68, zorder=3)
        ax.add_collection(pc)
        ax.plot([], [], marker="s", linestyle="", color=color_map.get(k, "#999999"), ms=8, label=f"{k} ({len(patches)} polys)")

    for cls, g in roads:
        if cls in ("primary", "secondary", "tertiary", "unclassified", "residential"):
            for ls in (g.geoms if hasattr(g, "geoms") else [g]):
                xs, ys = ls.xy
                ax.plot(xs, ys, color="#111111", lw=0.5, alpha=0.55, zorder=8)

    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_title(
        f"Bradford, ME Final Parcels vs TIGER + Overture Roads\n"
        f"{len(feats)} features | {tot_ac:,.1f}/{cousub_ac:,.1f} ac ({100*tot_ac/cousub_ac:.1f}%) | "
        f"{len(linked_accts)}/{len(parcel_accts)} accts ({100*len(linked_accts)/len(parcel_accts):.1f}%) | "
        f"overlaps={overlaps} | invalid={invalid}"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"), dpi=140)
    plt.close()

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "tiny_holes_le_25m2": tiny_holes,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "match_breakdown": dict(match_counts),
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
        "by_sheet": by_sheet,
    }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote qa/bradford/validation_report.json and final_parcels_vs_tiger.png")


if __name__ == "__main__":
    main()
