"""Stage 6: Independently validate output/portagelake/parcels.geojsonl, render
qa/portagelake/final_parcels_vs_tiger.png, and write qa/portagelake/validation_report.json.
"""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import shape, Polygon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    water_geo = [G.to_geo(g) for _, g in G.load_tiger_water_utm()]
    main_lake_geo = max(water_geo, key=lambda g: g.area) if water_geo else None
    lake_ac = G.geodesic_area_acres(main_lake_geo) if main_lake_geo else 0.0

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

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    match_counts = Counter(f["properties"]["tax_roll_match"] for f in feats)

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

    land_target_ac = cousub_ac - lake_ac
    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(
        f"Total area:        {tot_ac:.1f} ac / {land_target_ac:.1f} ac TIGER land ({100*tot_ac/land_target_ac:.1f}%) "
        f"| / {cousub_ac:.1f} ac TIGER total ({100*tot_ac/cousub_ac:.1f}%)"
    )
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With TG taxacres:  {with_ac}/{len(feats)}")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels {dict(match_counts)}")
    print(f"Accounts linked:   {len(linked_accts)}/{tax_roll['n_accounts']} ({100*len(linked_accts)/tax_roll['n_accounts']:.1f}%)")
    print(f"Assessment linked: ${linked_val:,.0f} / ${total_book_val:,.0f} ({100*linked_val/total_book_val:.1f}%)")
    print(f"Tax linked:        ${linked_tax:,.2f} / ${total_book_tax:,.2f} ({100*linked_tax/total_book_tax:.1f}%)")

    by_sheet = {}
    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        if s == "22G":
            continue
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        by_sheet[s] = {"parcels": len(sub), "calc_acres": round(sac, 1), "with_lot": slot, "tax_linked": slk}
        print(f"  map_{s:>3}: {len(sub):3d} parcels  {sac:8.1f} ac  lot={slot:3d}  linked={slk:3d}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_acres": round(tot_ac, 2),
        "tiger_total_acres": round(cousub_ac, 2),
        "tiger_lake_acres": round(lake_ac, 2),
        "tiger_land_acres": round(land_target_ac, 2),
        "land_coverage_pct": round(100.0 * tot_ac / land_target_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "match_breakdown": dict(match_counts),
        "accounts_linked": len(linked_accts),
        "total_accounts": tax_roll["n_accounts"],
        "accounts_linked_pct": round(100.0 * len(linked_accts) / tax_roll["n_accounts"], 2),
        "assessment_linked": linked_val,
        "total_book_value": total_book_val,
        "assessment_linked_pct": round(100.0 * linked_val / total_book_val, 2),
        "tax_linked": linked_tax,
        "total_book_tax": total_book_tax,
        "tax_linked_pct": round(100.0 * linked_tax / total_book_tax, 2),
        "by_sheet": by_sheet,
    }
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Render QA plot: full town + 3 zoomed inset regions vs TIGER!
    cousub_u = G.load_cousub_utm()
    edges_u = G.load_tiger_edges_utm()
    waters_u = [g for _, g in G.load_tiger_water_utm()]
    geoms_u = [G.to_utm(g) for g in geoms]

    fig, axes = plt.subplots(2, 2, figsize=(18, 18))
    panels = [
        ("Full Town — Portage Lake, ME (2300360300)", cousub_u.bounds, 250),
        ("West Shore (1A, 4A, 10-14)", (535150, 5178300, 538450, 5181400), 0),
        ("South Shore / Village (15-20)", (538200, 5177950, 540800, 5180150), 0),
        ("East Shore (20-24)", (537900, 5179150, 539850, 5182250), 0),
    ]
    for ax, (title, (x0, y0, x1, y1), pad) in zip(axes.flat, panels):
        # TIGER water
        for wg in waters_u:
            for p in (wg.geoms if hasattr(wg, "geoms") else [wg]):
                if isinstance(p, Polygon):
                    wx, wy = p.exterior.xy
                    ax.fill(wx, wy, color="#a8d8ff", alpha=0.55, zorder=1)
        # Parcels (green = tax-roll linked, amber = labeled unmatched, gray = unlabeled)
        for ft, gu in zip(feats, geoms_u):
            pr = ft["properties"]
            fc = "#4caf50" if pr["tax_account"] is not None else ("#ffb300" if pr["lot"] else "#9e9e9e")
            ec = "#1b5e20" if pr["tax_account"] is not None else "#424242"
            for p in (gu.geoms if hasattr(gu, "geoms") else [gu]):
                px, py = p.exterior.xy
                ax.fill(px, py, facecolor=fc, edgecolor=ec, lw=0.35, alpha=0.62, zorder=2)
        # TIGER roads & RR
        for pr, eg in edges_u:
            col = "orange" if pr.get("railflg") == "Y" else ("red" if pr.get("roadflg") == "Y" else None)
            if not col:
                continue
            for part in (eg.geoms if hasattr(eg, "geoms") else [eg]):
                ex, ey = part.xy
                ax.plot(ex, ey, color=col, lw=0.65, alpha=0.75, zorder=3)
        # Town boundary
        bx, by = cousub_u.exterior.xy
        ax.plot(bx, by, color="magenta", lw=1.6, zorder=4)
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12, weight="bold")
        ax.tick_params(labelsize=8)

    fig.suptitle(
        f"Portage Lake, ME — {len(feats)} Parcels ({tot_ac:,.0f}/{land_target_ac:,.0f} ac = {100*tot_ac/land_target_ac:.1f}% land) "
        f"| Overlaps(>1m2)={overlaps} | Tax-linked={len(linked_accts)}/{tax_roll['n_accounts']} accts ({100*linked_val/total_book_val:.1f}% val)",
        fontsize=13, weight="bold", y=0.995,
    )
    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
