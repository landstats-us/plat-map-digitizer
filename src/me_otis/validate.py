"""Independently validate output/otis/parcels.geojsonl, 2027 tax-roll linkage, and render QA PNG."""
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
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _plot_geom(ax, geom, **kwargs):
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    for p in parts:
        if p.geom_type == "Polygon":
            x, y = p.exterior.xy
            ax.plot(x, y, **kwargs)
            for r in p.interiors:
                rx, ry = r.xy
                ax.plot(rx, ry, **kwargs)
        elif p.geom_type == "LineString":
            x, y = p.xy
            ax.plot(x, y, **kwargs)


def _fill_geom(ax, geom, **kwargs):
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    for p in parts:
        if p.geom_type != "Polygon":
            continue
        x, y = p.exterior.xy
        ax.fill(x, y, **kwargs)


def make_qa_plot(feats: list[dict], cousub_utm, out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 13), dpi=160)
    ax.set_facecolor("#f7f8fa")

    # Water background
    if os.path.exists(C.WATER_POLYS_GEO):
        wfc = json.load(open(C.WATER_POLYS_GEO))
        for wf in wfc["features"]:
            wg = G.to_utm(shape(wf["geometry"]))
            _fill_geom(ax, wg, facecolor="#cfe8f7", edgecolor="#7ab3d4", linewidth=0.3, zorder=1)

    # Neighboring towns
    if os.path.exists(C.NEIGHBORS_GEO):
        nfc = json.load(open(C.NEIGHBORS_GEO))
        for nf in nfc["features"]:
            ng = G.to_utm(shape(nf["geometry"]))
            _plot_geom(ax, ng, color="#b0b0b0", linewidth=0.7, linestyle="--", zorder=2)

    # Parcels colored by tax_roll_match
    colors = {
        "exact": "#2b7a78",
        "map_bk_lot_reassigned": "#e07a5f",
        "exempt_gis_only": "#3d5a80",
        "unmatched": "#e9c46a",
    }
    for ft in feats:
        mk = ft["properties"]["tax_roll_match"]
        g_u = G.to_utm(shape(ft["geometry"]))
        fc = colors.get(mk, "#999999")
        _fill_geom(ax, g_u, facecolor=fc, alpha=0.45, edgecolor="#1d2d44", linewidth=0.28, zorder=3)

    # Roads overlay
    if os.path.exists(C.ROADS_GEO):
        rfc = json.load(open(C.ROADS_GEO))
        for rf in rfc["features"]:
            rg = G.to_utm(shape(rf["geometry"]))
            _plot_geom(ax, rg, color="#555555", linewidth=0.45, alpha=0.55, zorder=4)

    # TIGER boundary
    _plot_geom(ax, cousub_utm, color="#d62828", linewidth=1.6, zorder=5)

    # Bounds around Otis boundary + 400 m pad
    minx, miny, maxx, maxy = cousub_utm.bounds
    ax.set_xlim(minx - 400, maxx + 400)
    ax.set_ylim(miny - 400, maxy + 400)
    ax.set_aspect("equal")
    ax.set_xlabel("UTM Zone 19N Easting (m)")
    ax.set_ylabel("UTM Zone 19N Northing (m)")
    ax.set_title("Otis, ME (2300955890) — Final Parcels vs TIGER Boundary (EPSG:26919)", fontsize=12, fontweight="bold")

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    match_counts_plot = Counter(ft["properties"]["tax_roll_match"] for ft in feats)
    handles = [
        Patch(facecolor=colors["exact"], alpha=0.6, edgecolor="#1d2d44", label=f"Exact 2027 book match ({match_counts_plot['exact']})"),
        Patch(facecolor=colors["map_bk_lot_reassigned"], alpha=0.6, edgecolor="#1d2d44", label=f"MAP_BK_LOT reassigned ({match_counts_plot['map_bk_lot_reassigned']})"),
        Patch(facecolor=colors["exempt_gis_only"], alpha=0.6, edgecolor="#1d2d44", label=f"Tax-exempt GIS-only ({match_counts_plot['exempt_gis_only']})"),
        Patch(facecolor=colors["unmatched"], alpha=0.6, edgecolor="#1d2d44", label=f"Common land ({match_counts_plot['unmatched']})"),
        Line2D([0], [0], color="#d62828", linewidth=1.6, label="TIGER town boundary"),
        Patch(facecolor="#cfe8f7", edgecolor="#7ab3d4", label="Overture water"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Wrote {out_png}")


def main() -> None:
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub_ll = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_ll)
    cousub_ac = G.geodesic_area_acres(cousub_ll)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))

    geoms_ll = [shape(f["geometry"]) for f in feats]
    geoms_utm = [G.to_utm(g) for g in geoms_ll]

    invalid_ll = sum(1 for g in geoms_ll if not g.is_valid or g.is_empty)
    invalid_utm = sum(1 for g in geoms_utm if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms_ll]
    tot_ac = sum(areas)
    inside_tiger = sum(G.geodesic_area_acres(g.intersection(cousub_ll)) for g in geoms_ll)
    containment_tiger = 100.0 * inside_tiger / max(1e-9, tot_ac)

    pids = Counter(f["properties"]["parcelid"] for f in feats)
    dup_pids = {k: v for k, v in pids.items() if v > 1}

    tree = STRtree(geoms_utm)
    overlaps_gt_001 = 0
    overlaps_gt_1 = 0
    max_ov_m2 = 0.0
    ov_samples = []
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            inter = g.intersection(geoms_utm[j])
            if not inter.is_empty:
                a_m2 = inter.area
                if a_m2 > 0.01:
                    overlaps_gt_001 += 1
                    if a_m2 > 1.0:
                        overlaps_gt_1 += 1
                    if a_m2 > max_ov_m2:
                        max_ov_m2 = a_m2
                    ov_samples.append((round(a_m2, 4), feats[i]["properties"]["parcelid"], feats[j]["properties"]["parcelid"]))

    # Interior-hole slivers in individual parcels AND in the dissolved union
    tiny_holes_parcel = 0
    for g in geoms_utm:
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for p in parts:
            for ring in p.interiors:
                if Polygon(ring).area < 25.0:
                    tiny_holes_parcel += 1

    u = unary_union(geoms_utm)
    upolys = [u] if u.geom_type == "Polygon" else list(u.geoms)
    tiny_holes_union = 0
    for p in upolys:
        for ring in p.interiors:
            if Polygon(ring).area < 25.0:
                tiny_holes_union += 1

    match_counts = Counter(f["properties"]["tax_roll_match"] for f in feats)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    primary_accts = set(f["properties"]["tax_account"] for f in linked_feats)
    linked_accts = set(primary_accts)
    sec_count = 0
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])
            sec_count += 1

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    book_val = tax_roll["expected_totals"]["assessment"]
    book_tax = tax_roll["expected_totals"]["tax"]
    unlinked = [r for r in tax_roll["records"] if r["account"] not in linked_accts]

    exempt_only = [f for f in feats if f["properties"]["tax_roll_match"] == "exempt_gis_only"]
    exempt_only_gross = sum((f["properties"]["land_value"] or 0) + (f["properties"]["building_value"] or 0) for f in exempt_only)

    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None
    ]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:               {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:         EPSG:4326={invalid_ll}, EPSG:26919={invalid_utm}")
    print(f"Overlaps (>0.01 m2):   {overlaps_gt_001} (>1 m2: {overlaps_gt_1}, max={max_ov_m2:.4f} m2)")
    if ov_samples:
        print(f"  Overlap samples:     {sorted(ov_samples, reverse=True)[:10]}")
    print(f"Tiny holes (<25 m2):   per-parcel={tiny_holes_parcel}, union={tiny_holes_union}")
    print(f"Total area:            {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER:     {containment_tiger:.4f}%")
    print(f"Match breakdown:       {dict(sorted(match_counts.items()))}")
    print(f"Secondary accounts:    {sec_count} attached")
    print(f"Accounts linked:       {len(linked_accts)}/{tax_roll['n_accounts']} ({100*len(linked_accts)/tax_roll['n_accounts']:.2f}%)")
    print(f"Taxable value linked:  ${linked_val:,.0f} / ${book_val:,.0f} ({100*linked_val/book_val:.2f}%) | primary=${primary_val:,.0f}")
    print(f"Tax linked:            ${linked_tax:,.2f} / ${book_tax:,.2f} ({100*linked_tax/book_tax:.2f}%)")
    print(f"GIS-only exempt props: {len(exempt_only)} (gross value=${exempt_only_gross:,.0f}, taxable=$0)")
    if all_ratios:
        print(
            f"Area ratio (all):      n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in tax_roll["records"] if r["map"] == s]
        s_linked = sum(1 for r in s_accts if r["account"] in linked_accts)
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "tax_linked_parcels": slk,
            "accounts_linked": s_linked,
            "accounts_total": len(s_accts),
        }

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSUBFP,
        "source_url": C.SOURCE_URL,
        "featureserver_url": C.FEATURESERVER_URL,
        "arcgis_item_id": C.ARCGIS_ITEM_ID,
        "commitment_url": C.COMMITMENT_URL,
        "commitment_year": 2027,
        "commitment_reconciled": tax_roll["reconciled"],
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid_4326": invalid_ll,
        "invalid_26919": invalid_utm,
        "overlaps_gt_001m2": overlaps_gt_001,
        "overlaps_gt_1m2": overlaps_gt_1,
        "max_overlap_m2": round(max_ov_m2, 4),
        "tiny_holes_parcel_lt_25m2": tiny_holes_parcel,
        "tiny_holes_union_lt_25m2": tiny_holes_union,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "total_pct_of_cousub": round(100.0 * tot_ac / cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "match_breakdown": dict(sorted(match_counts.items())),
        "secondary_accounts_attached": sec_count,
        "accounts_linked": len(linked_accts),
        "total_accounts": tax_roll["n_accounts"],
        "accounts_linked_pct": round(100.0 * len(linked_accts) / tax_roll["n_accounts"], 2),
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "total_book_value": book_val,
        "value_linked_pct": round(100.0 * linked_val / book_val, 2),
        "tax_linked": linked_tax,
        "total_book_tax": book_tax,
        "tax_linked_pct": round(100.0 * linked_tax / book_tax, 2),
        "exempt_gis_only_count": len(exempt_only),
        "exempt_gis_only_gross_value": exempt_only_gross,
        "area_ratio_n": len(all_ratios),
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "unlinked_accounts": unlinked,
        "by_sheet": by_sheet,
    }
    report_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {report_path}")

    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    make_qa_plot(feats, cousub_utm, out_png)


if __name__ == "__main__":
    main()
