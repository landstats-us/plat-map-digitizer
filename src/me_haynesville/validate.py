"""Stage 3: Validate Haynesville, ME parcels (topology, zero overlap, hole slivers,
town boundary IoU, tax-roll linkage, acreage reconciliation) and render QA plots.
"""
from __future__ import annotations
import json
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def _plot_mp(ax, geom, **kwargs):
    geoms = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for p in geoms:
        x, y = p.exterior.xy
        ax.fill(x, y, **kwargs)
        for h in p.interiors:
            hx, hy = h.xy
            ax.fill(hx, hy, facecolor="white", edgecolor=kwargs.get("edgecolor", "#333333"), linewidth=kwargs.get("linewidth", 0.25))


def main() -> None:
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub_wgs = G.load_cousub_wgs84()
    cousub_utm = G.to_utm(cousub_wgs).buffer(0)

    with open(C.TAX_ROLL_JSON) as f:
        tr_data = json.load(f)
    non_util_accts = {r["tax_account"] for r in tr_data["records"] if not r["map_lot_raw"].startswith("99-")}
    linked_accts = set()
    for ft in feats:
        p = ft["properties"]
        if p["tax_account"] is not None:
            linked_accts.add(p["tax_account"])
        for sec in (p.get("secondary_accounts") or []):
            linked_accts.add(sec["tax_account"])
    missing_accts = sorted(non_util_accts - linked_accts)

    geoms_utm = []
    invalid = empty = 0
    seen_ids = set()
    dup_ids = []
    for ft in feats:
        p = ft["properties"]
        pid = p["parcelid"]
        if pid in seen_ids:
            dup_ids.append(pid)
        seen_ids.add(pid)
        gw = shape(ft["geometry"])
        if gw.is_empty:
            empty += 1
        if not gw.is_valid:
            invalid += 1
        geoms_utm.append(G.to_utm(gw))

    # Exact pairwise overlap check
    tree = STRtree(geoms_utm)
    overlap_pairs = 0
    overlap_area_m2 = 0.0
    max_pair_m2 = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            ov = g.intersection(geoms_utm[j]).area
            if ov > 1e-3:
                overlap_pairs += 1
                overlap_area_m2 += ov
                max_pair_m2 = max(max_pair_m2, ov)

    # Interior-hole sliver check on dissolved coverage inside town boundary
    cov_utm = unary_union(geoms_utm)
    inter_m2 = cov_utm.intersection(cousub_utm).area
    union_m2 = cov_utm.union(cousub_utm).area
    iou = inter_m2 / union_m2 if union_m2 > 0 else 0.0
    cov_frac = inter_m2 / cousub_utm.area if cousub_utm.area > 0 else 0.0

    # Check interior holes inside individual parcel polygons < 200 m2
    small_parcel_holes = 0
    for g in geoms_utm:
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for poly in polys:
            for h in poly.interiors:
                if abs(Polygon(h).area) < 200.0:
                    small_parcel_holes += 1

    # Check gap slivers inside coverage union (excluding river/roads > 0.5 ac)
    small_cov_holes = 0
    cov_polys = [cov_utm] if cov_utm.geom_type == "Polygon" else list(cov_utm.geoms)
    for cp in cov_polys:
        for h in cp.interiors:
            ha = abs(Polygon(h).area)
            if ha < 200.0:
                small_cov_holes += 1

    # Acreage ratio stats (exact single-parcel matches with taxacres >= 0.1)
    ratios = []
    large_outliers = []
    for ft in feats:
        p = ft["properties"]
        if p["tax_roll_match"] == "exact" and p["taxacres"] and p["taxacres"] >= 0.1 and p["area_ratio"] is not None:
            ratios.append(p["area_ratio"])
            if p["area_ratio"] < 0.70 or p["area_ratio"] > 1.45:
                large_outliers.append((p["parcelid"], p["calcacres"], p["taxacres"], p["area_ratio"]))

    ratios_sorted = sorted(ratios)
    q1 = ratios_sorted[len(ratios_sorted) // 4] if ratios_sorted else None
    med = statistics.median(ratios_sorted) if ratios_sorted else None
    q3 = ratios_sorted[(3 * len(ratios_sorted)) // 4] if ratios_sorted else None

    sum_calc = sum(ft["properties"]["calcacres"] for ft in feats)
    sum_tax_linked = sum(
        r["taxacres"] or 0.0
        for r in tr_data["records"]
        if r["tax_account"] in linked_accts
    )

    by_sheet = {}
    for sh in C.ALL_SHEETS:
        sub = [ft for ft in feats if ft["properties"]["source_sheet"] == sh]
        by_sheet[sh] = {
            "count": len(sub),
            "linked": sum(1 for ft in sub if ft["properties"]["tax_account"] is not None),
            "calcacres": round(sum(ft["properties"]["calcacres"] for ft in sub), 2),
        }

    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSUBFP,
        "taxyear": C.TAX_YEAR,
        "n_parcels": len(feats),
        "n_with_tax_account": sum(1 for ft in feats if ft["properties"]["tax_account"] is not None),
        "n_unique_tax_accounts_linked": len(linked_accts),
        "n_non_utility_tax_accounts": len(non_util_accts),
        "tax_account_linkage_rate": round(len(linked_accts) / len(non_util_accts), 4) if non_util_accts else 0.0,
        "missing_tax_accounts": [
            {
                "tax_account": r["tax_account"],
                "map_lot_raw": r["map_lot_raw"],
                "owner": r["owner"],
                "taxacres": r["taxacres"],
            }
            for r in tr_data["records"]
            if r["tax_account"] in missing_accts
        ],
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "duplicate_parcelids": dup_ids,
        "overlap_pairs": overlap_pairs,
        "overlap_area_m2": round(overlap_area_m2, 4),
        "max_overlap_pair_m2": round(max_pair_m2, 4),
        "small_parcel_holes_lt200m2": small_parcel_holes,
        "small_coverage_holes_lt200m2": small_cov_holes,
        "town_acres_tiger": round(G.geodesic_acres(cousub_wgs), 2),
        "sum_calcacres": round(sum_calc, 2),
        "sum_taxacres_linked_accounts": round(sum_tax_linked, 2),
        "town_boundary_iou": round(iou, 4),
        "town_coverage_frac": round(cov_frac, 4),
        "area_ratio_n": len(ratios),
        "area_ratio_q1": round(q1, 4) if q1 is not None else None,
        "area_ratio_median": round(med, 4) if med is not None else None,
        "area_ratio_q3": round(q3, 4) if q3 is not None else None,
        "area_ratio_outliers_count": len(large_outliers),
        "area_ratio_outliers": [
            {"parcelid": pid, "calcacres": ca, "taxacres": ta, "ratio": rt}
            for pid, ca, ta, rt in sorted(large_outliers, key=lambda x: abs(x[3] - 1.0), reverse=True)
        ],
        "by_sheet": by_sheet,
    }
    with open(C.VALIDATION_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    # Render QA plot: full town + village/Map 4-3-5 zoom vs TIGER boundary
    # Sort descending area so tiny enclaves/leased lots render on top of parent polygons!
    sheet_colors = {"1": "#8dd3c7", "2": "#ffffb3", "3": "#bebada", "4": "#fb8072", "5": "#80b1d3"}
    paired = sorted(zip(feats, geoms_utm), key=lambda fg: -fg[1].area)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    for ax in axes:
        for ft, gu in paired:
            sh = ft["properties"]["source_sheet"]
            fc = sheet_colors[sh] if ft["properties"]["tax_account"] is not None else "#d9d9d9"
            _plot_mp(ax, gu, facecolor=fc, edgecolor="#222222", linewidth=0.35, alpha=0.92)
        # TIGER boundary overlay in crisp crimson dashed line
        cb = cousub_utm.boundary
        for ls in ([cb] if cb.geom_type == "LineString" else list(cb.geoms)):
            x, y = ls.xy
            ax.plot(x, y, color="#b30000", linestyle="--", linewidth=1.6)
        ax.set_aspect("equal")
        ax.ticklabel_format(style="plain", useOffset=False)

    axes[0].set_title(
        f"Haynesville, ME (2026) — {len(feats)} parcels vs TIGER\n"
        f"IoU={iou:.4f} | cov={100*cov_frac:.1f}% | linked={len(linked_accts)}/{len(non_util_accts)} accts | "
        f"overlap={overlap_area_m2:.2f} m²",
        fontsize=11,
    )
    legend_handles = [
        Patch(facecolor=sheet_colors[sh], edgecolor="#222222", label=f"Map {sh} ({by_sheet[sh]['count']})")
        for sh in C.ALL_SHEETS
    ] + [
        Patch(facecolor="#d9d9d9", edgecolor="#222222", label="Unmatched / Exempt / M"),
        plt.Line2D([0], [0], color="#b30000", lw=1.6, ls="--", label="TIGER cousub (2300332195)"),
    ]
    axes[0].legend(handles=legend_handles, loc="lower left", fontsize=8, framealpha=0.92)

    # Right panel: Village / river corridor zoom (Maps 3, 4, 5)
    axes[1].set_xlim(576800, 580600)
    axes[1].set_ylim(5072900, 5078800)
    axes[1].set_title("Detail Zoom: Maps 3, 4, & 5 (Village & River Corridor)", fontsize=11)
    for ft, gu in paired:
        if gu.area < 4046.8564224 * 120.0:
            pt = gu.representative_point()
            if 576800 < pt.x < 580600 and 5072900 < pt.y < 5078800:
                axes[1].text(pt.x, pt.y, ft["properties"]["parcelid"], fontsize=3.0, ha="center", va="center", color="#111111")

    fig.tight_layout()
    out_png = f"{C.QA_DIR}/final_parcels_vs_tiger.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(
        f"VALIDATED: {report['n_parcels']} parcels | linked={report['n_unique_tax_accounts_linked']}/{report['n_non_utility_tax_accounts']} "
        f"({100*report['tax_account_linkage_rate']:.1f}%) | invalid={invalid} empty={empty} dup={len(dup_ids)} | "
        f"overlaps={overlap_pairs} ({overlap_area_m2:.3f} m2) | small_holes={small_parcel_holes}/{small_cov_holes} | "
        f"IoU={iou:.4f} cov={100*cov_frac:.2f}% | sum_calc={sum_calc:.1f} vs tax={sum_tax_linked:.1f} ac | "
        f"ratio med={med:.3f} IQR=[{q1:.3f}, {q3:.3f}] outliers={len(large_outliers)}"
    )
    if missing_accts:
        print(f"Missing tax accounts ({len(missing_accts)}): {report['missing_tax_accounts']}")
    if large_outliers:
        print(f"Top area_ratio outliers ({len(large_outliers)}):")
        for o in report["area_ratio_outliers"][:12]:
            print(f"  {o['parcelid']:8s}: calc={o['calcacres']:7.2f} tax={o['taxacres']:8.2f} ratio={o['ratio']:.2f}")
    print(f"Wrote {C.VALIDATION_REPORT} and {out_png}")


if __name__ == "__main__":
    main()
