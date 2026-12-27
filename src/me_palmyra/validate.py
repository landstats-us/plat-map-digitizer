"""Validate final Palmyra, ME parcels and render QA overlay vs TIGER boundary."""
from __future__ import annotations

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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


def _parcel_color(p: dict) -> str:
    if p["roll_matched"]:
        return "#69a87a"
    if p["source_layer"] == "NO DATA":
        return "#f4b942"
    if p["owner"]:
        return "#5b9bd5"  # exempt / town / state / 2021-only
    return "#d9826c"  # unattributed KML lot


def render_qa_plot(
    feats: list[dict],
    geoms_utm: list,
    bnd_utm,
    report: dict,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.5), dpi=160)

    for ft, gu in zip(feats, geoms_utm):
        _plot_geom(
            ax1,
            gu,
            facecolor=_parcel_color(ft["properties"]),
            edgecolor="#26402c",
            linewidth=0.22,
            alpha=0.88,
            zorder=2,
        )

    _plot_boundary(ax1, bnd_utm, color="#d62728", linewidth=1.8, zorder=4)
    ax1.set_aspect("equal")
    ax1.set_title(
        f"Palmyra, ME — Full Town ({report['parcels_total']} parcels, "
        f"{report['parcels_inside_tiger_pct']:.2f}% of TIGER)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.tick_params(labelsize=7)
    ax1.set_xlabel("UTM 19N Easting (m)", fontsize=8)
    ax1.set_ylabel("UTM 19N Northing (m)", fontsize=8)

    # Zoom inset centered on densest small lots (US-2 / Main St village area, Map 14/15)
    dense_pts = [
        (g.centroid.x, g.centroid.y)
        for ft, g in zip(feats, geoms_utm)
        if g.area < C.SQ_M_PER_ACRE * 2.0 and ft["properties"]["map"] in {"13", "14", "15"}
    ]
    if dense_pts:
        cx = sorted(p[0] for p in dense_pts)[len(dense_pts) // 2]
        cy = sorted(p[1] for p in dense_pts)[len(dense_pts) // 2]
    else:
        cx, cy = bnd_utm.centroid.x, bnd_utm.centroid.y
    half = 1000.0

    for ft, gu in zip(feats, geoms_utm):
        _plot_geom(
            ax2,
            gu,
            facecolor=_parcel_color(ft["properties"]),
            edgecolor="#1c3020",
            linewidth=0.45,
            alpha=0.88,
            zorder=2,
        )

    _plot_boundary(ax2, bnd_utm, color="#d62728", linewidth=1.6, zorder=4)
    ax2.set_xlim(cx - half, cx + half)
    ax2.set_ylim(cy - half, cy + half)
    ax2.set_aspect("equal")
    ax2.set_title("Village Zoom — Maps 13–15 (2.0 km x 2.0 km)", fontsize=11, fontweight="bold")
    ax2.tick_params(labelsize=7)
    ax2.set_xlabel("UTM 19N Easting (m)", fontsize=8)

    handles = [
        Patch(facecolor="#69a87a", edgecolor="#26402c", label=f"Matched 2026 roll ({report['roll_matched']})"),
        Patch(facecolor="#5b9bd5", edgecolor="#26402c", label=f"Owned, KML-only / exempt ({report['owned_kml_only']})"),
        Patch(facecolor="#f4b942", edgecolor="#26402c", label=f"NO DATA polygon ({report['nodata_polygons']})"),
        Patch(facecolor="#d9826c", edgecolor="#26402c", label=f"Unattributed KML lot ({report['unattributed_kml_lots']})"),
        Line2D([0], [0], color="#d62728", lw=1.8, label="TIGER cousub 2302556520"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.2, frameon=True)
    fig.suptitle(
        f"Palmyra, ME (Somerset County) — Official KML (Palmyra2021.kml) + 2026 Commitment Book\n"
        f"Overlaps >1 m²: {report['pairwise_overlaps_gt1m2']} | Invalid: {report['invalid_geoms']} | "
        f"Tiny holes <5 m²: {report['tiny_parcel_holes_lt5m2']} | "
        f"Outside TIGER: {report['parcels_outside_tiger_ac']:.2f} ac",
        fontsize=12,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.07, 1, 0.93])
    plt.savefig(C.QA_PLOT_PNG, dpi=160)
    plt.close(fig)


def run() -> dict:
    C.ensure_dirs()
    with open(C.PARCELS_GEOJSONL) as f:
        feats = [json.loads(line) for line in f if line.strip()]
    with open(C.COUSUB_GEO) as f:
        bnd_fc = json.load(f)
    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)

    bnd_utm = G.to_utm(shape(bnd_fc["features"][0]["geometry"]))
    geoms_utm = [G.to_utm(shape(ft["geometry"])) for ft in feats]

    invalid = sum(1 for g in geoms_utm if not g.is_valid)
    empty = sum(1 for g in geoms_utm if g.is_empty)
    pids = [ft["properties"]["parcelid"] for ft in feats]
    dup_pids = sum(c - 1 for c in Counter(pids).values() if c > 1)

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

    tiny_holes_lt5 = 0
    for g in geoms_utm:
        parts = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for p in parts:
            for ring in p.interiors:
                if Polygon(ring).area < 5.0:
                    tiny_holes_lt5 += 1

    p_union = unary_union(geoms_utm)
    bnd_ac = G.area_acres(bnd_utm)
    p_sum_ac = sum(G.area_acres(g) for g in geoms_utm)
    p_union_ac = G.area_acres(p_union)
    p_in_ac = G.area_acres(p_union.intersection(bnd_utm))
    p_out_ac = G.area_acres(p_union.difference(bnd_utm))
    gap_ac = G.area_acres(bnd_utm.difference(p_union))

    # Roll reconciliation (deduplicated by tax_account)
    by_acct = roll["by_account"]
    matched_accts = {
        str(ft["properties"]["tax_account"])
        for ft in feats
        if ft["properties"]["roll_matched"] and ft["properties"]["tax_account"] is not None
    }
    roll_accts = set(by_acct.keys())
    roll_only_accts = sorted(roll_accts - matched_accts, key=int)
    matched_net = sum(by_acct[a]["net_assess"] for a in matched_accts)
    roll_only_net = sum(by_acct[a]["net_assess"] for a in roll_only_accts)
    roll_only_land_sample = [
        {
            "account": int(a),
            "map_lot": by_acct[a]["map_lot"],
            "owner": by_acct[a]["owner"],
            "acres": by_acct[a]["acres"],
            "net_assess": by_acct[a]["net_assess"],
        }
        for a in roll_only_accts
        if (by_acct[a]["acres"] or 0) > 0 or by_acct[a]["land_value"] > 0
    ]

    props_list = [ft["properties"] for ft in feats]
    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "county": C.COUNTY_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSBIDFP,
        "source_kind": "official_kml_plus_commitment_pdf",
        "kml_url": C.KML_URL,
        "kml_vintage": "Palmyra2021.kml",
        "commitment_url": C.COMMITMENT_ML_URL,
        "commitment_tax_year": C.TAX_YEAR,
        "commitment_mill_rate": C.MILL_RATE,
        "commitment_totals_exact_match": roll["totals_match"],
        "commitment_page_mismatches": roll["page_mismatch_count"],
        "tree_growth_exact_match": roll["tree_growth_match"],
        "parcels_total": len(feats),
        "dissolved_split_parcels": sum(1 for p in props_list if p["parts_dissolved"] > 1),
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "tiny_parcel_holes_lt5m2": tiny_holes_lt5,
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
        "uncovered_tiger_ac_roads_water": round(gap_ac, 2),
        "roll_matched": sum(1 for p in props_list if p["roll_matched"]),
        "roll_matched_by_acct": sum(1 for p in props_list if p["match_method"] == "account"),
        "roll_matched_by_mbl_fallback": sum(1 for p in props_list if p["match_method"] == "map_lot_fallback"),
        "roll_accounts_total": len(roll_accts),
        "roll_only_accounts_total": len(roll_only_accts),
        "roll_only_with_acres_or_land_count": len(roll_only_land_sample),
        "roll_only_with_acres_or_land_sample": roll_only_land_sample[:30],
        "owned_kml_only": sum(1 for p in props_list if not p["roll_matched"] and p["owner"]),
        "nodata_polygons": sum(1 for p in props_list if p["source_layer"] == "NO DATA"),
        "unattributed_kml_lots": sum(
            1 for p in props_list if not p["roll_matched"] and not p["owner"] and p["source_layer"] != "NO DATA"
        ),
        "with_owner": sum(1 for p in props_list if p["owner"]),
        "with_mailing_addr": sum(1 for p in props_list if p["mailing_addr"]),
        "with_situs_addr": sum(1 for p in props_list if p["situs_addr"]),
        "with_total_value": sum(1 for p in props_list if p["total_value"] is not None),
        "with_tax_2026": sum(1 for p in props_list if p["tax_2026"] is not None),
        "with_book": sum(1 for p in props_list if p["book"]),
        "with_sale_date": sum(1 for p in props_list if p["sale_date"]),
        "with_taxacres": sum(1 for p in props_list if p["taxacres"] is not None),
        "with_tree_growth": sum(1 for p in props_list if p["softwood_acres"] is not None),
        "dedup_matched_net_assess": matched_net,
        "roll_only_net_assess": roll_only_net,
        "commitment_final_net_assess": roll["final_totals_pdf"]["net_assess"],
        "net_assess_reconcile_delta": (matched_net + roll_only_net) - roll["final_totals_pdf"]["net_assess"],
        "sum_parcel_row_net_assess": sum(p["net_assess"] or 0 for p in props_list),
        "qa_plot": C.QA_PLOT_PNG,
    }

    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(report, f, indent=2)
    render_qa_plot(feats, geoms_utm, bnd_utm, report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
