"""Validate final Brighton Plantation, ME parcel layer and render QA plot."""
from __future__ import annotations
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def main(geojsonl_path: str = C.PARCELS_GEOJSONL):
    C.ensure_dirs()
    feats = G.read_geojsonl(geojsonl_path)
    bnd = G.load_boundary_work()
    bnd_ac = G.area_acres(bnd)
    water = G.load_overture_water_work()
    water_u = unary_union([g for _, g in water if g.geom_type in ("Polygon", "MultiPolygon")]).intersection(bnd) if water else None

    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)
    roll_recs = roll["records"]
    roll_ids = {r["raw_id"] for r in roll_recs}
    # Real estate land-bearing IDs (exclude 05-* personal property, 01-99 utility, -99 building-only with 0 land)
    non_poly_ids = {
        r["raw_id"] for r in roll_recs
        if r["map"] == "5"
        or r["raw_id"] == "01-99-00-00"
        or (r["raw_id"].endswith("-99") and (r["land_value"] or 0) == 0)
    }
    poly_roll_ids = roll_ids - non_poly_ids

    geoms = []
    props_list = []
    invalid_cnt = 0
    empty_cnt = 0
    for ft in feats:
        p = ft["properties"]
        g = G.to_work(shape(ft["geometry"]))
        if g.is_empty:
            empty_cnt += 1
            continue
        if not g.is_valid:
            invalid_cnt += 1
        geoms.append(g)
        props_list.append(p)

    # Check pairwise overlaps
    tree = STRtree(geoms)
    overlap_pairs = []
    max_overlap_m2 = 0.0
    total_overlap_m2 = 0.0
    for i, gi in enumerate(geoms):
        for j in tree.query(gi):
            if j <= i:
                continue
            inter = gi.intersection(geoms[j])
            a = inter.area
            if a > 1.0:
                total_overlap_m2 += a
                max_overlap_m2 = max(max_overlap_m2, a)
                overlap_pairs.append((props_list[i]["parcelid"], props_list[j]["parcelid"], round(a, 2)))

    # Coverage and interior holes
    union_geom = unary_union(geoms)
    covered_in_bnd = union_geom.intersection(bnd)
    cov_pct = 100.0 * covered_in_bnd.area / bnd.area
    outside_m2 = union_geom.difference(bnd).area

    # Interior holes (gaps inside union_geom)
    holes = []
    polys = union_geom.geoms if union_geom.geom_type == "MultiPolygon" else [union_geom]
    for poly in polys:
        for ring in poly.interiors:
            from shapely.geometry import Polygon
            hp = Polygon(ring)
            # Exclude Wyman Pond / Smith Pond / Trout Pond / Prentiss Pond if intentionally cut out
            w_ov = hp.intersection(water_u).area / hp.area if water_u and hp.area > 0 else 0.0
            if hp.area > 50.0:
                holes.append((round(hp.area, 1), round(G.area_acres(hp), 3), round(w_ov, 2)))
    non_water_holes = [h for h in holes if h[2] < 0.3]

    # Area ratio accuracy (only discrete parcels with taxacres > 0 and not combined parent)
    ratios = []
    bad_ratios = []
    matched_ids = set()
    for p in props_list:
        if p.get("tax_roll_match") == "matched":
            matched_ids.add(p["parcelid"])
        for sr in p.get("secondary_records") or []:
            matched_ids.add(sr["raw_id"])
        ar = p.get("area_ratio")
        ta = p.get("taxacres")
        if ar is not None and ta is not None and ta >= 1.0 and not p.get("is_multi_lot"):
            ratios.append(ar)
            if ar < 0.5 or ar > 2.0:
                bad_ratios.append((p["parcelid"], p.get("map"), p.get("lot"), ta, p.get("calcacres"), ar))

    ratios_sorted = sorted(ratios)
    med_ratio = ratios_sorted[len(ratios_sorted) // 2] if ratios_sorted else None
    within_25 = sum(1 for r in ratios if 0.75 <= r <= 1.25)
    within_50 = sum(1 for r in ratios if 0.50 <= r <= 1.50)

    missing_roll = sorted(poly_roll_ids - matched_ids)
    by_map = {}
    for p in props_list:
        m = str(p["map"])
        by_map[m] = by_map.get(m, 0) + 1

    sum_calcacres = sum(p.get("calcacres") or 0 for p in props_list)
    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "tax_year": C.TAX_YEAR,
        "parcel_count": len(props_list),
        "by_map": dict(sorted(by_map.items())),
        "invalid_geom_count": invalid_cnt,
        "empty_geom_count": empty_cnt,
        "overlap_pair_count": len(overlap_pairs),
        "max_overlap_m2": round(max_overlap_m2, 2),
        "total_overlap_m2": round(total_overlap_m2, 2),
        "overlap_samples": overlap_pairs[:20],
        "town_boundary_acres": round(bnd_ac, 1),
        "sum_calcacres": round(sum_calcacres, 1),
        "coverage_pct_of_tiger": round(cov_pct, 2),
        "outside_boundary_m2": round(outside_m2, 1),
        "interior_hole_count_gt_50m2": len(holes),
        "non_water_hole_count_gt_50m2": len(non_water_holes),
        "non_water_holes_top": sorted(non_water_holes, reverse=True)[:15],
        "tax_roll_total_records": len(roll_recs),
        "tax_roll_land_bearing_records": len(poly_roll_ids),
        "tax_roll_matched_records": len(matched_ids & roll_ids),
        "tax_roll_unmatched_land_bearing": missing_roll,
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(med_ratio, 3) if med_ratio else None,
        "area_ratio_within_25pct": f"{within_25}/{len(ratios)}",
        "area_ratio_within_50pct": f"{within_50}/{len(ratios)}",
        "area_ratio_outliers_lt05_gt20": sorted(bad_ratios, key=lambda x: abs(x[5] - 1.0), reverse=True)[:25],
    }

    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Render QA plot: final_parcels_vs_tiger.png
    fig, ax = plt.subplots(figsize=(13, 13))
    colors = {"1": "#a8dadc", "2": "#f4a261", "3": "#90be6d", "4": "#e76f51"}
    # Draw Lot 1 remainder FIRST (zorder=1), then all discrete parcels on top (zorder=2)
    ordered_gp = sorted(zip(geoms, props_list), key=lambda x: 0 if x[1]["parcelid"] == "01-01-00-00" else 1)
    for g, p in ordered_gp:
        m = str(p["map"])
        is_l1 = (p["parcelid"] == "01-01-00-00")
        fc = "#dde5b6" if is_l1 else colors.get(m, "#cccccc")
        ec = "#222222"
        lw = 0.45
        z = 1 if is_l1 else 2
        for poly in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            xs, ys = poly.exterior.xy
            ax.fill(xs, ys, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=0.85, zorder=z)
            # Only fill holes white for Lot 1? No — water sits at zorder=4 and discrete parcels at zorder=2!
            if not is_l1:
                for ring in poly.interiors:
                    hx, hy = ring.xy
                    ax.fill(hx, hy, facecolor="white", edgecolor=ec, linewidth=0.3, zorder=3)
    # Water overlay
    if water:
        for _, wg in water:
            for poly in (wg.geoms if wg.geom_type == "MultiPolygon" else ([wg] if wg.geom_type == "Polygon" else [])):
                if poly.intersects(bnd):
                    xs, ys = poly.exterior.xy
                    ax.fill(xs, ys, facecolor="#8ecae6", edgecolor="#0077b6", linewidth=0.6, alpha=0.75, zorder=4)
    # TIGER roads
    edges = G.load_tiger_edges_work()
    for props, eg in edges:
        if props.get("roadflg") == "Y":
            fn = props.get("fullname") or ""
            lns = eg.geoms if hasattr(eg, "geoms") else [eg]
            for ln in lns:
                xs, ys = ln.xy
                if any(k in fn for k in ("151", "154", "Brighton", "Mayfield", "Main St")):
                    ax.plot(xs, ys, color="#b5179e", lw=1.0, alpha=0.7, zorder=5)
                elif fn in ("Solon Rd", "Back Rd", "Kingsbury Rd", "North Rd", "Bean Corner Rd", "White House Hill Rd"):
                    ax.plot(xs, ys, color="#555555", lw=0.6, alpha=0.6, zorder=5)
    # TIGER boundary
    for poly in (bnd.geoms if bnd.geom_type == "MultiPolygon" else [bnd]):
        xs, ys = poly.exterior.xy
        ax.plot(xs, ys, color="black", lw=2.2, zorder=6)

    minx, miny, maxx, maxy = bnd.bounds
    ax.set_xlim(minx - 400, maxx + 400)
    ax.set_ylim(miny - 400, maxy + 400)
    ax.set_aspect("equal")
    handles = [
        Patch(facecolor="#dde5b6", edgecolor="#222", label="Map 1 Lot 1 (Weyerhaeuser / Plum Creek)"),
        Patch(facecolor="#a8dadc", edgecolor="#222", label=f"Map 1 Discrete ({by_map.get('1',0)-1})"),
        Patch(facecolor="#f4a261", edgecolor="#222", label=f"Map 2 ({by_map.get('2',0)})"),
        Patch(facecolor="#90be6d", edgecolor="#222", label=f"Map 3 ({by_map.get('3',0)})"),
        Patch(facecolor="#e76f51", edgecolor="#222", label=f"Map 4 ({by_map.get('4',0)})"),
        Patch(facecolor="#8ecae6", edgecolor="#0077b6", label="Overture Water"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.92)
    ax.set_title(
        f"Brighton Plantation, ME (2302507380) — {len(props_list)} Parcels vs TIGER Boundary\n"
        f"Coverage: {cov_pct:.1f}% | Overlaps: {len(overlap_pairs)} | Median area ratio: {med_ratio:.2f} | "
        f"Matched roll: {len(matched_ids & roll_ids)}/{len(poly_roll_ids)}"
    )
    fig.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    main(p)
