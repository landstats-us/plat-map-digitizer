"""Validate final Orient, ME parcels: geometry, overlaps, interior slivers, tax-roll join, and QA plot."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C
import geo_utils as G


def validate(geojsonl_path: str = C.PARCELS_GEOJSONL) -> dict:
    feats = G.read_geojsonl(geojsonl_path)
    bnd = G.load_boundary_work()
    nhd_wb = G.load_union_work(C.NHD_WATERBODY_GEO)
    town_land = make_valid(bnd.difference(nhd_wb)) if nhd_wb is not None else bnd

    with open(C.TAX_ROLL_JSON, "r", encoding="utf-8") as f:
        tr = json.load(f)

    geoms_w = []
    invalid_n = 0
    empty_n = 0
    outside_m2 = 0.0
    total_m2 = 0.0
    with_lot = 0
    with_taxacres = 0
    linked_tr = 0
    distinct_accts = set()
    ratios = []
    by_map = {}

    for ft in feats:
        p = ft["properties"]
        g_geo = shape(ft["geometry"])
        if not g_geo.is_valid:
            invalid_n += 1
        if g_geo.is_empty:
            empty_n += 1
            continue
        gw = G.to_work(g_geo)
        geoms_w.append(gw)
        total_m2 += gw.area
        out_a = gw.difference(bnd.buffer(2.0)).area
        outside_m2 += out_a
        m = str(p["map"])
        by_map[m] = by_map.get(m, 0) + 1
        if p.get("lot"):
            with_lot += 1
        if p.get("taxacres"):
            with_taxacres += 1
        if p.get("tax_account") is not None:
            linked_tr += 1
            distinct_accts.add(int(p["tax_account"]))
        if p.get("area_ratio") is not None:
            ratios.append(float(p["area_ratio"]))

    # Zero-overlap check via STRtree
    tree = STRtree(geoms_w)
    overlap_pairs = 0
    overlap_m2 = 0.0
    max_overlap_m2 = 0.0
    for i, g in enumerate(geoms_w):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms_w[j])
            if not inter.is_empty and inter.area > 0.1:
                overlap_pairs += 1
                overlap_m2 += inter.area
                max_overlap_m2 = max(max_overlap_m2, inter.area)

    # Interior-hole sliver check inside union of parcels
    cov = unary_union([make_valid(g) for g in geoms_w])
    slivers = 0
    sliver_m2 = 0.0
    for poly in G.only_polys(cov):
        for hole in poly.interiors:
            hp = shape({"type": "Polygon", "coordinates": [list(hole.coords)]})
            if hp.area < 400.0:  # < 0.1 ac interior pinhole sliver
                slivers += 1
                sliver_m2 += hp.area

    # Compare to town land & TIGER boundary
    town_ac = G.acres(bnd)
    land_ac = G.acres(town_land)
    parcel_ac = total_m2 / G.M2_PER_ACRE
    land_cov_pct = cov.intersection(town_land).area / town_land.area * 100.0
    total_cov_pct = cov.intersection(bnd).area / bnd.area * 100.0

    # Area ratio stats
    ratio_stats = {}
    if ratios:
        ra = np.asarray(ratios)
        ratio_stats = {
            "count": int(len(ra)),
            "median": round(float(np.median(ra)), 3),
            "p10": round(float(np.percentile(ra, 10)), 3),
            "p90": round(float(np.percentile(ra, 90)), 3),
            "within_20pct": int(((ra >= 0.8) & (ra <= 1.2)).sum()),
            "within_35pct": int(((ra >= 0.65) & (ra <= 1.35)).sum()),
        }

    report = {
        "town": "Orient, ME",
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "db_table": C.DB_TABLE,
        "source_url": C.SOURCE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "parcel_count": len(feats),
        "with_lot": with_lot,
        "with_taxacres": with_taxacres,
        "linked_tax_roll": linked_tr,
        "distinct_tax_accounts": len(distinct_accts),
        "tax_roll_total_accounts": tr["account_count"],
        "tax_roll_unique_map_lots": tr["unique_map_lots"],
        "tax_roll_totals_match": tr["totals_match"],
        "invalid_geoms": invalid_n,
        "empty_geoms": empty_n,
        "overlap_pairs": overlap_pairs,
        "overlap_m2": round(overlap_m2, 3),
        "max_overlap_m2": round(max_overlap_m2, 3),
        "interior_hole_slivers_lt_400m2": slivers,
        "interior_hole_sliver_m2": round(sliver_m2, 2),
        "sum_calcacres": round(parcel_ac, 2),
        "town_boundary_acres": round(town_ac, 2),
        "town_land_acres_ex_nhd": round(land_ac, 2),
        "town_coverage_pct": round(total_cov_pct, 2),
        "land_coverage_pct": round(land_cov_pct, 2),
        "outside_boundary_m2": round(outside_m2, 2),
        "area_ratio_stats": ratio_stats,
        "parcels_by_map": dict(sorted(by_map.items())),
    }
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(C.VALIDATION_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Render final_parcels_vs_tiger.png (full town + Grand Lake zoom inset!)
    fig, axes = plt.subplots(1, 2, figsize=(18, 9), dpi=130)
    titles = ["Orient, ME — Full Town Parcels vs TIGER/NHD", "East Grand Lake Shore Zoom"]
    lims = [
        (bnd.bounds[0] - 300, bnd.bounds[2] + 300, bnd.bounds[1] - 300, bnd.bounds[3] + 300),
        (591300, 595000, 5069400, 5074900),
    ]
    sr = G.load_lines_work([C.SEC_ROADS_GEO])
    lr = G.load_lines_work([C.LOCAL_ROADS_GEO])
    wb_fc = G.load_geojson(C.NHD_WATERBODY_GEO)

    for ax, ttl, (x0, x1, y0, y1) in zip(axes, titles, lims):
        ax.set_aspect("equal")
        for ft in wb_fc.get("features", []):
            for p in G.only_polys(G.to_work(shape(ft["geometry"]))):
                xs, ys = p.exterior.xy
                ax.fill(xs, ys, color="#cce5f7", edgecolor="#5a94c4", lw=0.5, zorder=1)
        for ft, gw in zip(feats, geoms_w):
            linked = ft["properties"].get("tax_account") is not None
            fc_col = "#8fd19e" if linked else "#f7c98e"
            ec_col = "#2b4a2f" if linked else "#8a4d00"
            for p in G.only_polys(gw):
                xs, ys = p.exterior.xy
                ax.fill(xs, ys, facecolor=fc_col, edgecolor=ec_col, lw=0.45, alpha=0.82, zorder=2)
        for ln in lr:
            xs, ys = ln.xy
            ax.plot(xs, ys, color="#555555", lw=0.4, alpha=0.65, zorder=3)
        for ln in sr:
            xs, ys = ln.xy
            ax.plot(xs, ys, color="#cc2200", lw=1.3, zorder=4)
        for p in G.only_polys(bnd):
            xs, ys = p.exterior.xy
            ax.plot(xs, ys, color="black", lw=1.6, ls="--", zorder=5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(ttl)
        ax.grid(True, lw=0.3, alpha=0.4)

    fig.suptitle(
        f"Orient, ME: {len(feats)} parcels ({linked_tr} tax-roll linked), "
        f"{parcel_ac:.1f} ac ({land_cov_pct:.1f}% land cov), "
        f"overlaps={overlap_pairs} ({overlap_m2:.1f} m2), slivers={slivers}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(out_png)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print("Saved", out_png)
    return report


if __name__ == "__main__":
    validate(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
