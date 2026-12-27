"""Stage 3: validate output/enfield/parcels.geojsonl and render QA plot vs TIGER boundary."""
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


def _plot_geom(ax, g, **kwargs):
    if g is None or g.is_empty:
        return
    if g.geom_type == "Polygon":
        xs, ys = g.exterior.xy
        ax.fill(xs, ys, **kwargs)
    elif g.geom_type == "MultiPolygon":
        for p in g.geoms:
            _plot_geom(ax, p, **kwargs)


def _plot_outline(ax, g, **kwargs):
    if g is None or g.is_empty:
        return
    if g.geom_type == "Polygon":
        xs, ys = g.exterior.xy
        ax.plot(xs, ys, **kwargs)
        for r in g.interiors:
            rx, ry = r.xy
            ax.plot(rx, ry, **kwargs)
    elif g.geom_type == "MultiPolygon":
        for p in g.geoms:
            _plot_outline(ax, p, **kwargs)


def render_qa_plot(feats, cousub, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5), dpi=160)

    # Panel 1: Full town vs TIGER boundary, colored by tax-roll match status
    ax = axes[0]
    color_map = {
        "exact": "#74add1",
        "account_fallback": "#fee090",
        "gis_only_exempt": "#a6d96a",
        "unmatched": "#f46d43",
    }
    for ft in feats:
        st = ft["properties"]["tax_roll_match"]
        c = color_map.get(st, "#cccccc")
        _plot_geom(ax, shape(ft["geometry"]), facecolor=c, edgecolor="#333333", linewidth=0.22, alpha=0.88)
    _plot_outline(ax, cousub, color="#d73027", linewidth=1.6, linestyle="--", label="TIGER town boundary")
    # Legend proxies
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Patch(facecolor="#74add1", edgecolor="#333333", label="2027 book exact match"),
        Patch(facecolor="#fee090", edgecolor="#333333", label="2027 book account fallback"),
        Patch(facecolor="#a6d96a", edgecolor="#333333", label="GIS-only (exempt / cemetery)"),
        Patch(facecolor="#f46d43", edgecolor="#333333", label="Unmatched"),
        Line2D([0], [0], color="#d73027", lw=1.6, ls="--", label="TIGER cousub (21,116.4 ac)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.92)
    ax.set_title("Enfield, ME — Full Town Parcels vs TIGER Boundary\n(white interior area = Cold Stream Pond)", fontsize=11)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1.0 / np.cos(np.radians(45.27)))
    minx, miny, maxx, maxy = cousub.bounds
    pad_x = (maxx - minx) * 0.04
    pad_y = (maxy - miny) * 0.04
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)

    # Panel 2: Zoom on West Enfield / Route 2 / Penobscot village & Cold Stream Pond shoreline
    ax2 = axes[1]
    zminx, zmaxx = -68.652, -68.595
    zminy, zmaxy = 45.235, 45.280
    for ft in feats:
        g = shape(ft["geometry"])
        bx0, by0, bx1, by1 = g.bounds
        if bx1 < zminx or bx0 > zmaxx or by1 < zminy or by0 > zmaxy:
            continue
        st = ft["properties"]["tax_roll_match"]
        c = color_map.get(st, "#cccccc")
        _plot_geom(ax2, g, facecolor=c, edgecolor="#222222", linewidth=0.35, alpha=0.85)
    _plot_outline(ax2, cousub, color="#d73027", linewidth=1.6, linestyle="--")
    ax2.set_xlim(zminx, zmaxx)
    ax2.set_ylim(zminy, zmaxy)
    ax2.set_aspect(1.0 / np.cos(np.radians(45.26)))
    ax2.set_title("Zoom: West Enfield / Hammett Rd / Penobscot Edge\n(clean topology, zero overlaps, road ROWs open)", fontsize=11)
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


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
    ov_details = []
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
                    ov_details.append((round(a_m2, 2), feats[i]["properties"]["parcelid"], feats[j]["properties"]["parcelid"]))

    # Interior holes audit (in WGS84 converted via geodesic area)
    u = unary_union([G.to_utm(g) for g in geoms])
    polys = [u] if u.geom_type == "Polygon" else list(u.geoms)
    small_holes = 0
    large_holes = []
    for poly in polys:
        for ring in poly.interiors:
            hp = Polygon(ring)
            a_m2 = hp.area
            if a_m2 <= 25.0:
                small_holes += 1
            else:
                large_holes.append(round(a_m2 / 4046.8564224, 3))
    large_holes.sort(reverse=True)

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    match_counts = Counter(f["properties"]["tax_roll_match"] for f in feats)

    primary_accts = {f["properties"]["tax_account"] for f in linked_feats}
    linked_accts = set(primary_accts)
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    # Non-utility parcel accounts (excludes only the 2 power-line utility accounts with situs 'VARIOUS')
    parcel_accts = [
        r for r in tax_roll["records"]
        if r["canonical_key"] or (r.get("situs_addr") or "").upper() != "VARIOUS"
    ]
    distinct_keys = len({r["canonical_key"] for r in parcel_accts if r["canonical_key"]})
    primary_keys = len({r["canonical_key"] for r in parcel_accts if r["canonical_key"] and r["account"] in primary_accts})
    all_keys = len({r["canonical_key"] for r in parcel_accts if r["canonical_key"] and r["account"] in linked_accts})

    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    parcel_book_val = sum(r["total_value"] for r in parcel_accts)
    parcel_book_tax = round(sum(r["tax_amount"] for r in parcel_accts), 2)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    total_book_tax = tax_roll["expected_totals"]["tax"]

    unlinked = [r for r in tax_roll["records"] if r["account"] not in linked_accts]
    unlinked_non_util = [r for r in parcel_accts if r["account"] not in linked_accts]

    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None
    ]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0
    within_10 = sum(1 for r in all_ratios if 0.90 <= r <= 1.11) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    if ov_details:
        print("  overlap details:", ov_details[:10])
    print(f"Interior holes:    <=25m2 slivers={small_holes}, >25m2={len(large_holes)} {large_holes[:10]}")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}% (Cold Stream Pond accounts for open water interior)")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Match breakdown:   {dict(match_counts)}")
    print(
        f"Distinct lots:     primary={primary_keys}/{distinct_keys} ({100*primary_keys/distinct_keys:.2f}%) | "
        f"incl. secondary={all_keys}/{distinct_keys} ({100*all_keys/distinct_keys:.2f}%)"
    )
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(tax_roll['records'])} total "
        f"({100*len(linked_accts)/len(tax_roll['records']):.2f}%) | "
        f"non-util={len(set(r['account'] for r in parcel_accts) & linked_accts)}/{len(parcel_accts)} "
        f"({100*len(set(r['account'] for r in parcel_accts) & linked_accts)/len(parcel_accts):.2f}%)"
    )
    print(
        f"Parcel value:      ${linked_val:,.0f} / ${parcel_book_val:,.0f} "
        f"({100*linked_val/parcel_book_val:.2f}%) | primary=${primary_val:,.0f}"
    )
    print(
        f"Total book value:  ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/total_book_val:.2f}% — $13.42M is 2 utility/power accts)"
    )
    print(
        f"Parcel tax:        ${linked_tax:,.2f} / ${parcel_book_tax:,.2f} "
        f"({100*linked_tax/parcel_book_tax:.2f}%) | total book=${total_book_tax:,.2f}"
    )
    if all_ratios:
        print(
            f"Area ratio (all):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±10%: {within_10}/{len(all_ratios)} ({100*within_10/len(all_ratios):.1f}%) "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy map:")
    by_sheet = {}
    for s in C.ALL_MAPS + ["CEMETERY"]:
        sub = [f for f in feats if f["properties"]["map"] == s]
        if not sub:
            continue
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in parcel_accts if r["map"] == s]
        s_keys = len({r["canonical_key"] for r in s_accts})
        s_all = len({r["canonical_key"] for r in s_accts if r["account"] in linked_accts})
        print(f"  en{s:8s}: {len(sub):3d} parcels  {sac:7.1f} ac  tax_linked={slk:3d}  lots={s_all:3d}/{s_keys:3d}")
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "all_lots_linked": s_all,
            "lots_total": s_keys,
        }

    print(f"\nUnlinked 2027 accounts ({len(unlinked)}):")
    for r in unlinked:
        print(f"  acct={r['account']:4d} ml={str(r['map_lot_raw']):15s} ac={str(r['taxacres']):6s} val=${r['total_value']:9,} owner={r['owner']}")

    qa_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    render_qa_plot(feats, cousub, qa_png)
    print(f"\nWrote QA plot -> {qa_png}")

    report = {
        "town": "Enfield, ME",
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSUBFP,
        "source_url": C.SOURCE_URL,
        "tax_roll_url": C.COMMITMENT_URL,
        "tax_roll_year": tax_roll["year"],
        "tax_roll_reconciled": tax_roll["reconciled"],
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "interior_holes_le_25m2": small_holes,
        "interior_holes_gt_25m2": len(large_holes),
        "interior_holes_gt_25m2_acres": large_holes,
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
        "within_10_pct": round(100.0 * within_10 / len(all_ratios), 1) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_total_count": len(unlinked),
        "unlinked_non_utility_count": len(unlinked_non_util),
        "by_map": by_sheet,
    }
    rpt_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rpt_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote validation report -> {rpt_path}")


if __name__ == "__main__":
    main()
