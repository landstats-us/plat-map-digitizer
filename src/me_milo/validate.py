"""Validate final Milo, ME parcels and render QA overlay vs TIGER boundary."""
from __future__ import annotations

import json
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from shapely import STRtree
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

import config as C
import geo_utils as G


def _plot_geom(ax, geom, **kwargs):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy
        ax.fill(x, y, **kwargs)
    elif geom.geom_type == "MultiPolygon":
        for p in geom.geoms:
            _plot_geom(ax, p, **kwargs)


def _plot_boundary(ax, geom, **kwargs):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy
        ax.plot(x, y, **kwargs)
    elif geom.geom_type == "MultiPolygon":
        for p in geom.geoms:
            _plot_boundary(ax, p, **kwargs)


def render_qa_plot(
    feats: list[dict],
    geoms_utm: list,
    ctx_feats: list[dict],
    bnd_utm,
    report: dict,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.5), dpi=160)

    # Full-town panel
    for cf in ctx_feats:
        lyr = cf["properties"]["layer"]
        cu = G.to_utm(shape(cf["geometry"]))
        if lyr == "Water":
            _plot_geom(ax1, cu, facecolor="#b8d9f0", edgecolor="none", alpha=0.85, zorder=1)
        elif lyr in ("Road", "Proposed Road"):
            _plot_geom(ax1, cu, facecolor="#d9d9d9", edgecolor="none", alpha=0.9, zorder=1)
        elif lyr == "Railroad":
            _plot_geom(ax1, cu, facecolor="#cbb89d", edgecolor="none", alpha=0.9, zorder=1)
        else:
            _plot_geom(ax1, cu, facecolor="#c8e0c8", edgecolor="none", alpha=0.7, zorder=1)

    for ft, gu in zip(feats, geoms_utm):
        p = ft["properties"]
        if p["roll_matched"]:
            fc = "#69a87a"
        elif p["owner"]:
            fc = "#5b9bd5"  # 2026 KMZ parcel not yet in 2025 roll
        else:
            fc = "#f0ad4e"  # unowned / ROW / cemetery / unknown
        _plot_geom(ax1, gu, facecolor=fc, edgecolor="#26402c", linewidth=0.22, alpha=0.85, zorder=2)

    _plot_boundary(ax1, bnd_utm, color="#d62728", linewidth=1.8, zorder=4)
    ax1.set_aspect("equal")
    ax1.set_title(
        f"Milo, ME — Full Town ({report['parcels_total']} parcels, "
        f"{report['all_layers_inside_tiger_pct']:.2f}% covered w/ water & roads)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.tick_params(labelsize=7)
    ax1.set_xlabel("UTM 19N Easting (m)", fontsize=8)
    ax1.set_ylabel("UTM 19N Northing (m)", fontsize=8)

    # Zoomed village inset centered on densest parcels (map sheets 14/15/19/20)
    dense_pts = [
        (g.centroid.x, g.centroid.y)
        for ft, g in zip(feats, geoms_utm)
        if g.area < 4046.8564224 * 1.5 and ft["properties"]["map"] in {"14", "15", "16", "17", "19", "20", "21"}
    ]
    if dense_pts:
        cx = sorted(p[0] for p in dense_pts)[len(dense_pts) // 2]
        cy = sorted(p[1] for p in dense_pts)[len(dense_pts) // 2]
    else:
        cx, cy = bnd_utm.centroid.x, bnd_utm.centroid.y
    half = 1100.0

    for cf in ctx_feats:
        lyr = cf["properties"]["layer"]
        cu = G.to_utm(shape(cf["geometry"]))
        if lyr == "Water":
            _plot_geom(ax2, cu, facecolor="#b8d9f0", edgecolor="#7caed4", linewidth=0.3, alpha=0.9, zorder=1)
        elif lyr in ("Road", "Proposed Road"):
            _plot_geom(ax2, cu, facecolor="#dcdcdc", edgecolor="#a0a0a0", linewidth=0.25, alpha=0.95, zorder=1)
        elif lyr == "Railroad":
            _plot_geom(ax2, cu, facecolor="#cbb89d", edgecolor="#8f7c60", linewidth=0.25, alpha=0.9, zorder=1)

    for ft, gu in zip(feats, geoms_utm):
        p = ft["properties"]
        if p["roll_matched"]:
            fc = "#69a87a"
        elif p["owner"]:
            fc = "#5b9bd5"
        else:
            fc = "#f0ad4e"
        _plot_geom(ax2, gu, facecolor=fc, edgecolor="#1c3020", linewidth=0.45, alpha=0.88, zorder=2)

    _plot_boundary(ax2, bnd_utm, color="#d62728", linewidth=1.6, zorder=4)
    ax2.set_xlim(cx - half, cx + half)
    ax2.set_ylim(cy - half, cy + half)
    ax2.set_aspect("equal")
    ax2.set_title("Village Zoom (2.2 km x 2.2 km)", fontsize=11, fontweight="bold")
    ax2.tick_params(labelsize=7)
    ax2.set_xlabel("UTM 19N Easting (m)", fontsize=8)

    handles = [
        Patch(facecolor="#69a87a", edgecolor="#26402c", label=f"Matched 2025 roll ({report['roll_matched']})"),
        Patch(facecolor="#5b9bd5", edgecolor="#26402c", label=f"Owned, KMZ-only ({report['owned_kmz_only']})"),
        Patch(facecolor="#f0ad4e", edgecolor="#26402c", label=f"Unowned / ROW / Cem / Unk ({report['unowned_or_special']})"),
        Patch(facecolor="#b8d9f0", edgecolor="none", label="Water (KMZ context)"),
        Patch(facecolor="#d9d9d9", edgecolor="none", label="Road / ROW (KMZ context)"),
        Patch(facecolor="#cbb89d", edgecolor="none", label="Railroad (KMZ context)"),
        Line2D([0], [0], color="#d62728", lw=1.8, label="TIGER cousub 2302146020"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle(
        f"Milo, ME (Piscataquis County) — Official KMZ (2026-03-25) + 2025 Commitment Book\n"
        f"Overlaps >1 m2: {report['pairwise_overlaps_gt1m2']} | Invalid: {report['invalid_geoms']} | "
        f"Outside TIGER: {report['parcels_outside_tiger_ac']:.2f} ac",
        fontsize=12,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    plt.savefig(C.QA_PLOT_PNG, dpi=160)
    plt.close(fig)


def run() -> dict:
    C.ensure_dirs()
    with open(C.PARCELS_GEOJSONL) as f:
        feats = [json.loads(line) for line in f if line.strip()]
    with open(C.CONTEXT_LAYERS_GEOJSONL) as f:
        ctx_feats = [json.loads(line) for line in f if line.strip()]
    with open(C.COUSUB_GEO) as f:
        bnd_fc = json.load(f)
    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)

    bnd_utm = G.to_utm(shape(bnd_fc["features"][0]["geometry"]))
    geoms_utm = [G.to_utm(shape(ft["geometry"])) for ft in feats]
    ctx_utm = [G.to_utm(shape(cf["geometry"])) for cf in ctx_feats]

    invalid = sum(1 for g in geoms_utm if not g.is_valid)
    empty = sum(1 for g in geoms_utm if g.is_empty)
    pids = [ft["properties"]["parcelid"] for ft in feats]
    dup_pids = sum(c - 1 for c in Counter(pids).values() if c > 1)

    # Pairwise overlap check
    tree = STRtree(geoms_utm)
    ov_01 = ov_1 = ov_5 = 0
    max_ov = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            if not g.intersects(geoms_utm[j]):
                continue
            area = g.intersection(geoms_utm[j]).area
            if area > 0.01:
                ov_01 += 1
            if area > 1.0:
                ov_1 += 1
            if area > 5.0:
                ov_5 += 1
            max_ov = max(max_ov, area)

    # Interior-hole sliver check inside individual parcels
    tiny_holes_gt0_lt5 = 0
    for g in geoms_utm:
        parts = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for p in parts:
            for ring in p.interiors:
                if Polygon(ring).area < 5.0:
                    tiny_holes_gt0_lt5 += 1

    # Coverage vs TIGER
    p_union = unary_union(geoms_utm)
    all_union = unary_union(geoms_utm + ctx_utm)
    bnd_ac = G.area_acres(bnd_utm)
    p_sum_ac = sum(G.area_acres(g) for g in geoms_utm)
    p_union_ac = G.area_acres(p_union)
    p_in_ac = G.area_acres(p_union.intersection(bnd_utm))
    p_out_ac = G.area_acres(p_union.difference(bnd_utm))
    all_in_ac = G.area_acres(all_union.intersection(bnd_utm))
    gap_all = bnd_utm.difference(all_union)
    gap_ac = G.area_acres(gap_all)

    # Check roll coverage
    kmz_accts = {str(ft["properties"]["tax_account"]) for ft in feats if ft["properties"]["tax_account"]}
    roll_accts = set(roll["by_account"].keys())
    roll_only_land = [
        {"account": int(a), "map_lot": roll["by_account"][a]["map_lot"], "acres": roll["by_account"][a]["acres"]}
        for a in sorted(roll_accts - kmz_accts, key=int)
        if (roll["by_account"][a]["acres"] or 0) > 0 or roll["by_account"][a]["land_value"] > 0
    ]

    props_list = [ft["properties"] for ft in feats]
    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "county": C.COUNTY_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSBIDFP,
        "source_kind": "official_kmz_plus_commitment_pdf",
        "kmz_url": C.KMZ_URL,
        "kmz_kml_timestamp": "2026-03-25",
        "commitment_url": C.COMMITMENT_ML_URL,
        "commitment_totals_exact_match": roll["totals_match"],
        "parcels_total": len(feats),
        "dissolved_split_parcels": sum(1 for p in props_list if p["parts_dissolved"] > 1),
        "included_island_parcels": sum(1 for p in props_list if p["source_layer"] == "Island"),
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "tiny_parcel_holes_lt5m2": tiny_holes_gt0_lt5,
        "pairwise_overlaps_gt0_01m2": ov_01,
        "pairwise_overlaps_gt1m2": ov_1,
        "pairwise_overlaps_gt5m2": ov_5,
        "max_overlap_m2": round(max_ov, 4),
        "tiger_boundary_ac": round(bnd_ac, 2),
        "ref_town_ac": C.TOWN_ACRES_REF,
        "parcel_sum_ac": round(p_sum_ac, 2),
        "parcel_union_ac": round(p_union_ac, 2),
        "parcels_inside_tiger_ac": round(p_in_ac, 2),
        "parcels_inside_tiger_pct": round(100.0 * p_in_ac / bnd_ac, 2),
        "parcels_outside_tiger_ac": round(p_out_ac, 2),
        "all_layers_inside_tiger_ac": round(all_in_ac, 2),
        "all_layers_inside_tiger_pct": round(100.0 * all_in_ac / bnd_ac, 2),
        "uncovered_tiger_edge_ac": round(gap_ac, 2),
        "roll_matched": sum(1 for p in props_list if p["roll_matched"]),
        "roll_accounts_total": len(roll_accts),
        "roll_only_with_acres_or_land_count": len(roll_only_land),
        "roll_only_with_acres_or_land_sample": roll_only_land,
        "owned_kmz_only": sum(1 for p in props_list if not p["roll_matched"] and p["owner"]),
        "unowned_or_special": sum(1 for p in props_list if not p["owner"]),
        "with_owner": sum(1 for p in props_list if p["owner"]),
        "with_mailing_addr": sum(1 for p in props_list if p["mailing_addr"]),
        "with_situs_addr": sum(1 for p in props_list if p["situs_addr"]),
        "with_total_value": sum(1 for p in props_list if p["total_value"] is not None),
        "with_tax_2025": sum(1 for p in props_list if p["tax_2025"] is not None),
        "with_book": sum(1 for p in props_list if p["book"]),
        "with_sale_date": sum(1 for p in props_list if p["sale_date"]),
        "with_taxacres": sum(1 for p in props_list if p["taxacres"] is not None),
        "sum_land_value": sum(p["land_value"] or 0 for p in props_list),
        "sum_building_value": sum(p["building_value"] or 0 for p in props_list),
        "sum_exempt_value": sum(p["exempt_value"] or 0 for p in props_list),
        "sum_net_assess": sum(p["net_assess"] or 0 for p in props_list),
        "commitment_final_net_assess": roll["final_totals_pdf"]["net_assess"],
        "net_assess_delta_vs_commitment": (
            sum(p["net_assess"] or 0 for p in props_list) - roll["final_totals_pdf"]["net_assess"]
        ),
        "qa_plot": C.QA_PLOT_PNG,
    }

    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(report, f, indent=2)
    render_qa_plot(feats, geoms_utm, ctx_feats, bnd_utm, report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
