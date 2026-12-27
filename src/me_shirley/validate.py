"""Stage 6: Validate final Shirley, ME parcel layer and render final_parcels_vs_tiger.png."""
from __future__ import annotations
import json
import os
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely import STRtree
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    recon = json.load(open(os.path.join(C.OUTPUT_DIR, "reconciliation_2025.json")))
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    town_ac = G.geodesic_area_acres(cousub_geo)

    geoms_geo = [shape(f["geometry"]) for f in feats]
    geoms_utm = [G.to_utm(g) for g in geoms_geo]

    invalid = sum(1 for g in geoms_geo if not g.is_valid)
    empty = sum(1 for g in geoms_geo if g.is_empty)
    pids = [f["properties"]["parcelid"] for f in feats]
    dup_pids = [k for k, v in Counter(pids).items() if v > 1]

    # Pairwise overlaps > 1 m^2
    tree = STRtree(geoms_utm)
    overlaps = []
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g, predicate="intersects"):
            if j <= i:
                continue
            ov = g.intersection(geoms_utm[j]).area
            if ov > 1.0:
                overlaps.append((pids[i], pids[j], round(ov, 2)))
    max_ov = max((x[2] for x in overlaps), default=0.0)

    # Interior hole slivers < 50 m^2
    slivers = []
    for pid, g in zip(pids, geoms_utm):
        parts = list(g.geoms) if isinstance(g, MultiPolygon) else ([g] if isinstance(g, Polygon) else [])
        for p in parts:
            for h in p.interiors:
                ha = Polygon(h).area
                if ha < 50.0:
                    slivers.append((pid, round(ha, 2)))

    # Coverage & containment
    u_utm = unary_union(geoms_utm)
    sum_ac = sum(f["properties"]["calcacres"] for f in feats)
    inside_m2 = u_utm.intersection(cousub_utm).area
    containment_pct = 100.0 * inside_m2 / max(1.0, u_utm.area)
    coverage_pct = 100.0 * sum_ac / max(1.0, town_ac)

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"].get("area_ratio") is not None and f["properties"]["area_ratio"] > 0
    ]
    ratios_arr = np.array(ratios) if ratios else np.array([])
    within_25 = float(np.mean((ratios_arr >= 0.75) & (ratios_arr <= 1.25)) * 100.0) if len(ratios_arr) else 0.0

    by_map = defaultdict(lambda: {"parcels": 0, "acres": 0.0, "linked": 0})
    for f in feats:
        p = f["properties"]
        bm = by_map[p["map"]]
        bm["parcels"] += 1
        bm["acres"] += p["calcacres"]
        if p["tax_account"] is not None:
            bm["linked"] += 1
    by_map_out = {
        k: {"parcels": v["parcels"], "acres": round(v["acres"], 2), "linked": v["linked"]}
        for k, v in sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)
    }

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "tax_year": C.TAX_YEAR,
        "final_parcels": len(feats),
        "duplicate_parcelids": dup_pids,
        "invalid_geometries": invalid,
        "empty_geometries": empty,
        "pairwise_overlaps_gt_1m2": len(overlaps),
        "max_overlap_m2": max_ov,
        "sample_overlaps": overlaps[:10],
        "interior_hole_slivers_lt_50m2": len(slivers),
        "sample_slivers": slivers[:10],
        "total_digitized_acres": round(sum_ac, 2),
        "tiger_town_acres": round(town_ac, 2),
        "coverage_pct": round(coverage_pct, 2),
        "containment_pct": round(containment_pct, 4),
        "labeled_parcels": recon["labeled_features"],
        "linked_parcels": recon["linked_features"],
        "exact_linked_parcels": recon["exact_features"],
        "roll_total_accounts": recon["roll_total_accounts"],
        "roll_linked_accounts": recon["roll_linked_accounts"],
        "roll_linked_pct": recon["roll_linked_pct"],
        "roll_total_value": recon["roll_total_value"],
        "roll_linked_value": recon["roll_linked_value"],
        "roll_linked_value_pct": recon["roll_linked_value_pct"],
        "area_ratio_n": int(len(ratios_arr)),
        "area_ratio_median": round(float(np.median(ratios_arr)), 3) if len(ratios_arr) else None,
        "area_ratio_p10": round(float(np.percentile(ratios_arr, 10)), 3) if len(ratios_arr) else None,
        "area_ratio_p90": round(float(np.percentile(ratios_arr, 90)), 3) if len(ratios_arr) else None,
        "area_ratio_within_25pct": round(within_25, 1),
        "by_map": by_map_out,
    }
    rpath = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rpath, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "by_map"}, indent=2))

    # Render QA plot: final parcels vs TIGER boundary, roads, hydro
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    cmap = plt.get_cmap("tab20")
    roads = [g for _, g in G.load_edges_utm("road")]
    hydro = [g for _, g in G.load_edges_utm("hydro")]

    for ax_idx, ax in enumerate(axes):
        for f, g in zip(feats, geoms_utm):
            m = f["properties"]["map"]
            col = cmap((int(m) if m.isdigit() else 15) % 20)
            alpha = 0.45 if f["properties"]["tax_account"] is not None else 0.25
            ec = "#222222" if f["properties"]["tax_account"] is not None else "#b00020"
            parts = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
            for p in parts:
                x, y = p.exterior.xy
                ax.fill(x, y, fc=col, ec=ec, lw=0.35, alpha=alpha)
        for g in roads:
            for sg in (g.geoms if hasattr(g, "geoms") else [g]):
                x, y = sg.xy
                ax.plot(x, y, color="#333333", lw=0.6, alpha=0.65)
        for g in hydro:
            for sg in (g.geoms if hasattr(g, "geoms") else [g]):
                x, y = sg.xy
                ax.plot(x, y, color="#1f77b4", lw=0.7, alpha=0.65)
        for p in (cousub_utm.geoms if isinstance(cousub_utm, MultiPolygon) else [cousub_utm]):
            x, y = p.exterior.xy
            ax.plot(x, y, "k-", lw=1.8)
        ax.set_aspect("equal")

    minx, miny, maxx, maxy = cousub_utm.bounds
    axes[0].set_xlim(minx - 500, maxx + 500)
    axes[0].set_ylim(miny - 500, maxy + 500)
    axes[0].set_title(
        f"Shirley, ME Final Parcels vs TIGER ({len(feats)} parcels, {coverage_pct:.1f}% cov, "
        f"{containment_pct:.2f}% in town, {len(overlaps)} overlaps)"
    )

    # Right panel: zoom into village / Maps 6, 7, 10, 11
    axes[1].set_xlim(450000, 455500)
    axes[1].set_ylim(5021500, 5027000)
    axes[1].set_title("Zoom: Central Shirley / Shirley Mills / Shirley Corner (Maps 6, 7, 10, 11)")

    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved {rpath} and {out_png}")


if __name__ == "__main__":
    main()
