"""Stage 5: Independently validate output/lagrange/parcels.geojsonl, check zero-overlap
and interior-hole sliver guards, reconcile against the 2026 Commitment Book, save
qa/lagrange/validation_report.json, and render qa/lagrange/final_parcels_vs_tiger.png.
"""
from __future__ import annotations
import json
import os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON


def render_qa_plot(feats, cousub_utm, roads_utm, rails_utm, out_png: str):
    fig, ax = plt.subplots(figsize=(10, 14), dpi=160)
    # Plot town boundary
    bx, by = cousub_utm.exterior.xy
    ax.plot(bx, by, color="black", lw=2.0, zorder=5, label="TIGER 2024 Boundary")

    # Color parcels by match status / sheet
    sheet_colors = {
        "1": "#60a5fa", "2": "#fbbf24", "3": "#34d399", "4": "#c084fc",
        "5": "#22d3ee", "6": "#f87171", "7": "#a3e635",
    }
    for f in feats:
        p = f["properties"]
        g = G.to_utm(shape(f["geometry"]))
        linked = p["tax_account"] is not None
        fc = sheet_colors.get(str(p["map"]), "#d1d5db") if linked else "#e5e7eb"
        alpha = 0.62 if linked else 0.45
        ec = "#1f2937" if linked else "#9ca3af"
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for poly in parts:
            if poly.geom_type != "Polygon":
                continue
            x, y = poly.exterior.xy
            ax.fill(x, y, facecolor=fc, edgecolor=ec, lw=0.35, alpha=alpha, zorder=2)
            for hole in poly.interiors:
                hx, hy = hole.xy
                ax.fill(hx, hy, facecolor="white", edgecolor=ec, lw=0.25, zorder=2.5)

    for r in roads_utm:
        for part in (r.geoms if hasattr(r, "geoms") else [r]):
            if part.geom_type == "LineString":
                rx, ry = part.xy
                ax.plot(rx, ry, color="#111827", lw=0.75, alpha=0.65, zorder=4)
    for r in rails_utm:
        for part in (r.geoms if hasattr(r, "geoms") else [r]):
            if part.geom_type == "LineString":
                rx, ry = part.xy
                ax.plot(rx, ry, color="#dc2626", lw=1.0, ls="--", alpha=0.85, zorder=4.5)

    n_linked = sum(1 for f in feats if f["properties"]["tax_account"] is not None)
    tot_ac = sum(f["properties"]["calcacres"] for f in feats)
    ax.set_title(
        f"Lagrange, ME Digitized Parcels vs TIGER 2024\n"
        f"{len(feats)} polygons ({tot_ac:,.1f} ac) | {n_linked} tax-roll linked | Colored by Tax Map 1–7 (gray=unmatched)",
        fontsize=12,
    )
    handles = [Patch(facecolor=sheet_colors[s], edgecolor="#1f2937", label=f"Map {s}") for s in C.ALL_SHEETS]
    handles.append(Patch(facecolor="#e5e7eb", edgecolor="#9ca3af", label="Unmatched"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_aspect("equal")
    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 800
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub)
    roads_utm = G.load_ref_utm(C.ROADS_GEO)
    rails_utm = G.load_ref_utm(C.RAILS_GEO)
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(TAX_ROLL_JSON))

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
            inter = G.to_multipolygon(g.intersection(geoms[j]))
            if inter is not None and not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov_m2 = max(max_ov_m2, a_m2)

    # Check interior holes count and any tiny non-parcel holes remaining
    n_holes_total = 0
    tiny_empty_holes = 0
    geoms_utm = [G.to_utm(g) for g in geoms]
    u_tree = STRtree(geoms_utm)
    for i, gu in enumerate(geoms_utm):
        for p in (gu.geoms if hasattr(gu, "geoms") else [gu]):
            for h in p.interiors:
                n_holes_total += 1
                hp = Polygon(h)
                has_p = any(j != i and hp.buffer(-0.5).intersects(geoms_utm[j]) for j in u_tree.query(hp))
                if not has_p and hp.area < 5000.0:
                    tiny_empty_holes += 1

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
    total_book_val = tax_roll["expected_totals"]["total_value"]
    total_book_tax = tax_roll["expected_totals"]["tax"]
    parcel_accts = [r for r in tax_roll["records"] if r["canonical_key"]]
    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    distinct_keys = len(set(r["canonical_key"] for r in parcel_accts))
    linked_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts))

    all_ratios = [f["properties"]["area_ratio"] for f in feats if f["properties"]["area_ratio"] is not None]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Interior holes:    {n_holes_total} (tiny empty <5000m2: {tiny_empty_holes})")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(f"Distinct lots:     {linked_keys}/{distinct_keys} ({100*linked_keys/max(1,distinct_keys):.2f}%)")
    print(f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} ({100*len(linked_accts)/max(1,len(parcel_accts)):.2f}%)")
    print(f"Assessment linked: ${linked_val:,.0f} / ${total_book_val:,.0f} ({100*linked_val/total_book_val:.2f}%)")
    print(f"Tax linked:        ${linked_tax:,.2f} / ${total_book_tax:,.2f} ({100*linked_tax/total_book_tax:.2f}%)")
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
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in parcel_accts if r["map"] == s]
        s_keys = len(set(r["canonical_key"] for r in s_accts))
        s_lk_keys = len(set(r["canonical_key"] for r in s_accts if r["account"] in linked_accts))
        s_linked = sum(1 for r in s_accts if r["account"] in linked_accts)
        print(
            f"  map_{s}: {len(sub):3d} parcels  {sac:7.1f} ac  lot={slot:3d}  "
            f"tax_linked={slk:3d}  lots={s_lk_keys}/{s_keys}  accts={s_linked}/{len(s_accts)}"
        )
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "lots_linked": s_lk_keys,
            "lots_total": s_keys,
            "accounts_linked": s_linked,
            "accounts_total": len(s_accts),
        }

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "interior_holes": n_holes_total,
        "tiny_empty_holes_lt_5000m2": tiny_empty_holes,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "town_coverage_pct": round(100.0 * tot_ac / cousub_ac, 2),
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
        "parcel_accounts": len(parcel_accts),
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
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    render_qa_plot(feats, cousub_utm, roads_utm, rails_utm, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))


if __name__ == "__main__":
    main()
