"""Validate merged Frenchville parcels, emit validation_report.json, and render QA map vs TIGER."""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
import config as C
from geo_utils import geodesic_area_acres, load_cousub_geo, read_geojsonl, to_work


def run():
    os.makedirs(C.QA_DIR, exist_ok=True)
    feats = read_geojsonl(C.PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"No features in {C.PARCELS_GEOJSONL}")

    with open(C.TAX_ROLL_JSON) as f:
        tr = json.load(f)
    book_pids = set(r["parcelid"] for r in tr["records"] if r["parcelid"])

    cousub_geo = load_cousub_geo()
    cousub_utm = to_work(cousub_geo)
    town_ac = geodesic_area_acres(cousub_geo)

    geoms_utm = []
    invalid_cnt = 0
    empty_cnt = 0
    pids = []
    ratios = []
    bad_ratios = []
    matched_cnt = 0
    multi_flag_cnt = 0

    for ft in feats:
        p = ft["properties"]
        g_geo = shape(ft["geometry"])
        if g_geo.is_empty:
            empty_cnt += 1
        if not g_geo.is_valid:
            invalid_cnt += 1
        g_utm = to_work(g_geo)
        geoms_utm.append(g_utm)
        pids.append(p["parcelid"])
        if p["tax_roll_match"] == "exact":
            matched_cnt += 1
        if p.get("note") and "multi_label" in p["note"]:
            multi_flag_cnt += 1
        r = p.get("area_ratio")
        if r is not None:
            ratios.append(r)
            if r < 0.70 or r > 1.40:
                bad_ratios.append({
                    "parcelid": p["parcelid"],
                    "map": p["map"],
                    "taxacres": p["taxacres"],
                    "calcacres": p["calcacres"],
                    "area_ratio": r,
                    "note": p.get("note"),
                })

    # Pairwise overlap check in UTM (must be ~0!)
    overlap_pairs = []
    overlap_area_m2 = 0.0
    n = len(geoms_utm)
    bounds = [g.bounds for g in geoms_utm]
    for i in range(n):
        ax0, ay0, ax1, ay1 = bounds[i]
        gi = geoms_utm[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = bounds[j]
            if bx1 < ax0 or bx0 > ax1 or by1 < ay0 or by0 > ay1:
                continue
            if gi.intersects(geoms_utm[j]):
                a = gi.intersection(geoms_utm[j]).area
                if a > 0.1:
                    overlap_area_m2 += a
                    overlap_pairs.append((pids[i], pids[j], round(a, 2)))

    # Interior-hole sliver guard on total parcel union
    u_utm = unary_union(geoms_utm)
    if u_utm.geom_type == "Polygon":
        u_polys = [u_utm]
    else:
        u_polys = [g for g in u_utm.geoms if g.geom_type == "Polygon"]
    sliver_holes = []
    all_holes = []
    for up in u_polys:
        for ring in up.interiors:
            ha = Polygon(ring).area
            all_holes.append(ha)
            if 0.0 < ha < 200.0:  # < 200 m^2 (~0.05 ac) pinhole sliver
                sliver_holes.append(round(ha, 2))

    # Coverage vs TIGER boundary
    u_in_town_m2 = u_utm.intersection(cousub_utm).area
    outside_town_m2 = u_utm.difference(cousub_utm).area
    sum_calc_ac = sum(ft["properties"]["calcacres"] for ft in feats)
    ratios_arr = np.array(ratios) if ratios else np.array([1.0])
    pct_08_12 = float(np.mean((ratios_arr >= 0.80) & (ratios_arr <= 1.25))) if ratios else 0.0
    pct_09_11 = float(np.mean((ratios_arr >= 0.90) & (ratios_arr <= 1.10))) if ratios else 0.0

    # Unique parcelid check
    dup_pids = len(pids) - len(set(pids))
    missing_book = sorted(book_pids - set(pids))
    extra_map = sorted(set(pids) - book_pids)

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSBIDFP,
        "parcel_count": len(feats),
        "unique_parcelids": len(set(pids)),
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": invalid_cnt,
        "empty_geoms": empty_cnt,
        "overlap_pairs_gt_0_1m2": len(overlap_pairs),
        "overlap_area_m2": round(overlap_area_m2, 3),
        "overlap_samples": overlap_pairs[:20],
        "interior_holes_total": len(all_holes),
        "interior_sliver_holes_lt_200m2": len(sliver_holes),
        "sum_calcacres": round(sum_calc_ac, 2),
        "town_ref_acres": round(town_ac, 2),
        "parcel_union_acres": round(u_utm.area / 4046.8564224, 2),
        "coverage_of_cousub_pct": round(100.0 * u_in_town_m2 / cousub_utm.area, 2),
        "outside_cousub_acres": round(outside_town_m2 / 4046.8564224, 2),
        "book_accounts_total": tr["account_count"],
        "book_unique_parcelids": len(book_pids),
        "matched_map_parcels": matched_cnt,
        "matched_book_pct": round(100.0 * matched_cnt / max(1, len(book_pids)), 2),
        "multi_label_review_count": multi_flag_cnt,
        "area_ratio_median": round(float(np.median(ratios_arr)), 4),
        "area_ratio_p10": round(float(np.percentile(ratios_arr, 10)), 4),
        "area_ratio_p90": round(float(np.percentile(ratios_arr, 90)), 4),
        "area_ratio_within_09_11_pct": round(100.0 * pct_09_11, 2),
        "area_ratio_within_08_125_pct": round(100.0 * pct_08_12, 2),
        "area_ratio_outliers_count": len(bad_ratios),
        "area_ratio_outliers": sorted(bad_ratios, key=lambda x: -abs(np.log(max(1e-4, x["area_ratio"]))))[:30],
        "missing_from_map": missing_book,
        "extra_on_map": extra_map,
    }
    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print("Validation report:")
    for k in ("parcel_count", "duplicate_parcelids", "invalid_geoms", "empty_geoms",
              "overlap_pairs_gt_0_1m2", "overlap_area_m2", "interior_sliver_holes_lt_200m2",
              "sum_calcacres", "town_ref_acres", "coverage_of_cousub_pct", "outside_cousub_acres",
              "matched_map_parcels", "book_unique_parcelids", "matched_book_pct",
              "area_ratio_median", "area_ratio_within_09_11_pct", "area_ratio_within_08_125_pct",
              "area_ratio_outliers_count", "multi_label_review_count"):
        print(f"  {k:32s}: {report[k]}")
    if bad_ratios:
        print("  Top 15 area_ratio outliers:")
        for b in report["area_ratio_outliers"][:15]:
            print(f"    {b['parcelid']:10s} tax={b['taxacres']:7.2f} calc={b['calcacres']:7.2f} ratio={b['area_ratio']:.2f} note={b['note']}")

    # Render QA plot: full town + village zoom + 8A zoom + north zoom vs TIGER boundary and roads!
    with open(C.TIGER_ROADS_GEO) as f:
        roads = json.load(f)["features"]
    roads_utm = [to_work(shape(ft["geometry"])) for ft in roads if ft["properties"].get("_layer") != "rail"]

    def plot_geom(ax, g, **kw):
        if g.is_empty:
            return
        if g.geom_type == "Polygon":
            ax.fill(*g.exterior.xy, **kw)
        elif g.geom_type == "MultiPolygon":
            for p in g.geoms:
                ax.fill(*p.exterior.xy, **kw)
        elif g.geom_type == "LineString":
            ax.plot(*g.xy, **kw)
        elif g.geom_type == "MultiLineString":
            for ls in g.geoms:
                ax.plot(*ls.xy, **kw)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=140)
    titles = [
        "Frenchville, ME — Full Town vs TIGER Boundary & Roads",
        "Zoom: Village Center (Maps 6, 12, 13, 14, 15, 17, 18)",
        "Zoom: Upper Frenchville (Maps 10, 11, 19, 20, 21)",
        "Zoom: Map 8A & Starbarn Ave (Maps 8, 8A, 9)",
    ]
    x0, y0, x1, y1 = cousub_utm.bounds
    bboxes = [
        (x0 - 400, y0 - 400, x1 + 400, y1 + 400),
        (542600, 5233600, 547200, 5236900),
        (545600, 5240800, 548800, 5245000),
        (546200, 5236800, 550200, 5240400),
    ]
    for ax, title, (bx0, by0, bx1, by1) in zip(axes.ravel(), titles, bboxes):
        for ft, g in zip(feats, geoms_utm):
            gx0, gy0, gx1, gy1 = g.bounds
            if gx1 < bx0 or gx0 > bx1 or gy1 < by0 or gy0 > by1:
                continue
            ok = ft["properties"]["tax_roll_match"] == "exact"
            fc = "#d7e8d4" if ok else "#f7d1c6"
            plot_geom(ax, g, facecolor=fc, edgecolor="#555555", linewidth=0.35 if title.startswith("Full") else 0.55, alpha=0.88)
        for rg in roads_utm:
            rx0, ry0, rx1, ry1 = rg.bounds
            if rx1 < bx0 or rx0 > bx1 or ry1 < by0 or ry0 > by1:
                continue
            plot_geom(ax, rg, color="#d94801", linewidth=0.7 if "Full" in title else 1.0, alpha=0.75)
        for cp in ([cousub_utm] if cousub_utm.geom_type == "Polygon" else cousub_utm.geoms):
            ax.plot(*cp.exterior.xy, color="#1f78b4", linewidth=1.6, linestyle="--")
        ax.set_xlim(bx0, bx1)
        ax.set_ylim(by0, by1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(labelsize=7)

    legend_handles = [
        Patch(facecolor="#d7e8d4", edgecolor="#555555", label=f"Matched 2026 book ({matched_cnt})"),
        Patch(facecolor="#f7d1c6", edgecolor="#555555", label=f"Unmatched on map ({len(feats)-matched_cnt})"),
        plt.Line2D([0], [0], color="#d94801", lw=1.2, label="Census TIGER roads"),
        plt.Line2D([0], [0], color="#1f78b4", lw=1.6, ls="--", label="TIGER cousub 2300326735"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=9, frameon=True)
    fig.suptitle(
        f"Frenchville, ME (2300326735) — {len(feats)} Parcels | {matched_cnt}/{len(book_pids)} Book Matched "
        f"({report['matched_book_pct']}%) | Area Ratio Med={report['area_ratio_median']} | "
        f"Overlaps={report['overlap_pairs_gt_0_1m2']} ({report['overlap_area_m2']} m²)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(C.QA_PNG, dpi=140)
    plt.close(fig)
    print(f"Wrote {C.VALIDATION_JSON} and {C.QA_PNG}")


if __name__ == "__main__":
    run()
