"""Stage 4: independently validate output/passadumkeag/parcels.geojsonl and 2025 tax-roll linkage,
and render qa/passadumkeag/final_parcels_vs_tiger.png."""
from __future__ import annotations
import json
import os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub)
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

    # Check interior holes
    hole_count = 0
    small_holes = 0
    for g in geoms:
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for p in parts:
            for h in p.interiors:
                hole_count += 1
                hm2 = G.geodesic_area_m2(Polygon(h))
                if hm2 < 200.0:
                    small_holes += 1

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
    re_accts = [r for r in tax_roll["records"] if r["canonical_key"]]
    distinct_keys = len(set(r["canonical_key"] for r in re_accts))
    primary_keys = len(set(r["canonical_key"] for r in re_accts if r["account"] in primary_accts))
    all_keys = len(set(r["canonical_key"] for r in re_accts if r["account"] in linked_accts))

    primary_val = round(sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct), 2)
    linked_val = round(sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct), 2)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    re_book_val = round(sum(r["total_value"] for r in re_accts), 2)
    re_book_tax = round(sum(r["tax_amount"] for r in re_accts), 2)
    re_book_ac = round(sum(r["taxacres"] or 0.0 for r in re_accts), 2)

    unlinked = [r for r in re_accts if r["account"] not in linked_accts]
    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None
    ]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Interior holes:    {hole_count} (small <200 m2: {small_holes})")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%) | book={re_book_ac:.1f} ac")
    print(f"Containment TIGER: {containment_tiger:.4f}% (authoritative Sewall town boundary preserved)")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(
        f"Distinct RE lots:  primary={primary_keys}/{distinct_keys} ({100*primary_keys/distinct_keys:.2f}%) | "
        f"incl. secondary={all_keys}/{distinct_keys} ({100*all_keys/distinct_keys:.2f}%)"
    )
    print(f"RE value linked:   ${linked_val:,.2f} / ${re_book_val:,.2f} ({100*linked_val/re_book_val:.2f}%)")
    print(f"RE tax linked:     ${linked_tax:,.2f} / ${re_book_tax:,.2f} ({100*linked_tax/re_book_tax:.2f}%)")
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
        s_accts = [r for r in re_accts if r["map"] == s]
        s_keys = len(set(r["canonical_key"] for r in s_accts))
        s_pri = len(set(r["canonical_key"] for r in s_accts if r["account"] in primary_accts))
        s_all = len(set(r["canonical_key"] for r in s_accts if r["account"] in linked_accts))
        print(
            f"  map_{s}: {len(sub):3d} parcels  {sac:7.1f} ac  tax_linked={slk:3d}  "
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
        print(f"\nUnlinked RE commitment-book accounts ({len(unlinked)}):")
        for r in unlinked:
            print(f"  acct={r['account']:3d} ml={r['map_lot_raw']:15s} ac={r['taxacres']} val=${r['total_value']:,.0f} owner={r['owner']}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "interior_holes": hole_count,
        "small_holes_lt_200m2": small_holes,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "book_acres": re_book_ac,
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
        "re_accounts": len(re_accts),
        "total_accounts": tax_roll["n_accounts"],
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "re_book_value": re_book_val,
        "re_value_linked_pct": round(100.0 * linked_val / re_book_val, 2),
        "tax_linked": linked_tax,
        "re_book_tax": re_book_tax,
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "by_sheet": by_sheet,
    }
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Render final_parcels_vs_tiger.png (full town + village inset!)
    colors = {
        "1": "#e41a1c", "2": "#377eb8", "3": "#4daf4a", "4": "#984ea3",
        "5": "#ff7f00", "6": "#a65628", "7": "#f781bf", "8": "#17becf", "9": "#222222",
    }
    fig, (ax, axv) = plt.subplots(1, 2, figsize=(16, 12), gridspec_kw={"width_ratios": [1.3, 1.0]})
    for f in feats:
        m = str(f["properties"]["map"])
        col = colors.get(m, "#999999")
        g = G.to_utm(shape(f["geometry"]))
        linked = f["properties"]["tax_account"] is not None
        alpha = 0.50 if linked else 0.18
        ec = "#222222" if linked else "#aa0000"
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            ax.fill(*p.exterior.xy, facecolor=col, edgecolor=ec, lw=0.4, alpha=alpha)
            for h in p.interiors:
                ax.fill(*Polygon(h).exterior.xy, facecolor="white", edgecolor=ec, lw=0.3)
            axv.fill(*p.exterior.xy, facecolor=col, edgecolor=ec, lw=0.7, alpha=alpha)
    for p in (cousub_utm.geoms if hasattr(cousub_utm, "geoms") else [cousub_utm]):
        ax.plot(*p.exterior.xy, "k-", lw=1.8, label="TIGER 2301957045")
    b0, b1, b2, b3 = cousub_utm.bounds
    ax.set_xlim(b0 - 300, b2 + 300)
    ax.set_ylim(b1 - 300, b3 + 300)
    ax.set_aspect("equal")
    ax.set_title(
        f"Passadumkeag, ME — {len(feats)} parcels, {tot_ac:,.1f} ac "
        f"({all_keys}/{distinct_keys} lots linked, {overlaps} overlaps)"
    )
    axv.set_xlim(530040, 530970)
    axv.set_ylim(5003280, 5003940)
    axv.set_aspect("equal")
    axv.set_title("Village Detail (Map 9 + surrounding Map 3)")
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
