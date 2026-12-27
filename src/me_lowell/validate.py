"""Validate final Lowell, ME digitized parcels against TIGER boundary & 2026 tax commitment book."""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    roll = json.load(open(C.TAX_ROLL_JSON))
    bnd_utm = G.load_boundary_utm()
    bnd_ac = G.geodesic_acres(G.load_geojson_geom(C.BOUNDARY_GEOJSON))

    geoms_geo = [shape(f["geometry"]) for f in feats]
    geoms_utm = [G.to_work(g) for g in geoms_geo]
    invalid = sum(1 for g in geoms_geo if not g.is_valid)
    empty = sum(1 for g in geoms_geo if g.is_empty)
    dup_pids = {k: v for k, v in Counter(f["properties"]["parcelid"] for f in feats).items() if v > 1}

    # Pairwise overlap check (> 1 m^2)
    tree = STRtree(geoms_utm)
    overlaps = []
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            ov = g.intersection(geoms_utm[j]).area
            if ov > 1.0:
                overlaps.append((feats[i]["properties"]["parcelid"], feats[j]["properties"]["parcelid"], round(ov, 2)))
    overlaps.sort(key=lambda x: -x[2])

    # Interior hole check (flag suspicious tiny interior rings < 100 m^2)
    small_holes = 0
    for g in geoms_utm:
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms) if hasattr(g, "geoms") else []
        for p in polys:
            for ring in p.interiors:
                from shapely.geometry import Polygon
                if Polygon(ring).area < 100.0:
                    small_holes += 1

    total_ac = sum(G.geodesic_acres(g) for g in geoms_geo)
    union_utm = unary_union(geoms_utm)
    contained_m2 = union_utm.intersection(bnd_utm).area
    containment_pct = 100.0 * contained_m2 / max(1.0, union_utm.area)

    # Tax-roll linkage
    linked_feats = [f for f in feats if f["properties"].get("tax_account") is not None]
    linked_accts = set()
    linked_val = 0
    linked_tax = 0.0
    for f in linked_feats:
        p = f["properties"]
        linked_accts.add(int(p["tax_account"]))
        linked_val += int(p.get("total_value") or 0)
        linked_tax += float(p.get("tax_amount") or 0.0)
        for sec in (p.get("secondary_accounts") or []):
            linked_accts.add(int(sec["tax_account"]))
            linked_val += int(sec.get("total_value") or 0)
            linked_tax += float(sec.get("tax_amount") or 0.0)

    roll_accts_ml = [r for r in roll["records"] if r["map_lot"]]
    roll_total_val = int(roll["computed_totals"]["total"])
    roll_total_tax = float(roll["computed_totals"]["tax"])

    ratios = []
    for f in feats:
        p = f["properties"]
        ca, ta = p.get("calcacres"), p.get("taxacres")
        if ca and ta and ta > 0:
            ratios.append(ca / ta)
    ratios_arr = np.array(ratios) if ratios else np.array([])

    by_map = Counter(str(f["properties"]["map"]) for f in feats)
    report = {
        "town": C.TOWN_NAME,
        "county": C.COUNTY_NAME,
        "cosbidfp": C.COSBIDFP,
        "parcel_count": len(feats),
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "overlaps_gt_1m2": len(overlaps),
        "max_overlap_m2": overlaps[0][2] if overlaps else 0.0,
        "top_overlaps": overlaps[:10],
        "small_interior_holes_lt_100m2": small_holes,
        "total_calc_acres": round(total_ac, 2),
        "tiger_town_acres": round(bnd_ac, 2),
        "coverage_pct_of_tiger": round(100.0 * total_ac / bnd_ac, 2),
        "containment_pct_in_tiger": round(containment_pct, 4),
        "with_lot_label": sum(1 for f in feats if f["properties"].get("lot")),
        "linked_parcels": len(linked_feats),
        "linked_roll_accounts": len(linked_accts),
        "roll_accounts_with_map_lot": len(roll_accts_ml),
        "roll_total_accounts": roll["record_count"],
        "pct_roll_ml_linked": round(100.0 * len(linked_accts) / max(1, len(roll_accts_ml)), 2),
        "linked_value": linked_val,
        "roll_total_value": roll_total_val,
        "pct_value_linked": round(100.0 * linked_val / max(1, roll_total_val), 2),
        "linked_tax": round(linked_tax, 2),
        "roll_total_tax": round(roll_total_tax, 2),
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(float(np.median(ratios_arr)), 3) if len(ratios_arr) else None,
        "area_ratio_p10": round(float(np.percentile(ratios_arr, 10)), 3) if len(ratios_arr) else None,
        "area_ratio_p90": round(float(np.percentile(ratios_arr, 90)), 3) if len(ratios_arr) else None,
        "area_ratio_pct_within_25pct": round(float(100.0 * np.mean((ratios_arr >= 0.75) & (ratios_arr <= 1.25))), 1) if len(ratios_arr) else None,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: int(kv[0]))),
    }
    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(report, f, indent=2)

    # Render final QA map vs TIGER boundary + water + roads
    fig, ax = plt.subplots(figsize=(10, 12.5))
    if os.path.exists(C.TIGER_WATER_GEOJSON):
        water = json.load(open(C.TIGER_WATER_GEOJSON))
        for ft in water["features"]:
            wg = shape(ft["geometry"])
            for p in ([wg] if wg.geom_type == "Polygon" else list(wg.geoms)):
                x, y = p.exterior.xy
                ax.fill(x, y, color="#cfe8ff", edgecolor="#77aadd", linewidth=0.4, zorder=1)
    cmap = plt.get_cmap("tab20")
    for ft, g in zip(feats, geoms_geo):
        m = int(ft["properties"]["map"])
        col = cmap(m % 20)
        linked = ft["properties"].get("tax_account") is not None
        for p in ([g] if g.geom_type == "Polygon" else list(g.geoms)):
            x, y = p.exterior.xy
            ax.fill(x, y, facecolor=col, alpha=0.55 if linked else 0.25, edgecolor="#222222" if linked else "#cc5500", linewidth=0.45, zorder=2)
    bnd_geo = G.load_geojson_geom(C.BOUNDARY_GEOJSON)
    for p in ([bnd_geo] if bnd_geo.geom_type == "Polygon" else list(bnd_geo.geoms)):
        x, y = p.exterior.xy
        ax.plot(x, y, color="red", linewidth=1.8, zorder=4)
    ax.set_aspect(1.0 / np.cos(np.radians(45.22)))
    ax.set_title(
        f"Lowell, ME final parcels (n={len(feats)}, {total_ac:,.0f} ac / {bnd_ac:,.0f} ac TIGER, "
        f"{report['pct_roll_ml_linked']}% roll linked, {report['overlaps_gt_1m2']} overlaps)"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"), dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
