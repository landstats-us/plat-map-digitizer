"""Validate final merged Burnham, ME parcels: geometry, zero-overlap, hole-slivers, containment, and tax-roll linkage."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
from geo_utils import read_geojsonl, to_utm, load_cousub_utm, load_cousub_geo, geodesic_area_acres


def main():
    C.ensure_dirs()
    feats = read_geojsonl(C.PARCELS_GEOJSONL)
    roll = json.load(open(C.TAX_ROLL_JSON))
    b_utm = load_cousub_utm()
    b_geo = load_cousub_geo()
    town_ac = geodesic_area_acres(b_geo)

    n_total = len(feats)
    pids = [ft["properties"]["parcelid"] for ft in feats]
    dup_pids = len(pids) - len(set(pids))

    geoms_geo = []
    geoms_utm = []
    n_invalid = 0
    n_empty = 0
    n_holes_total = 0
    small_hole_slivers = []
    area_ratios = []
    total_ac = 0.0
    in_bdy_area = 0.0
    bdy_total_area = 0.0

    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        if g.is_empty:
            n_empty += 1
            continue
        if not g.is_valid:
            n_invalid += 1
        gu = to_utm(g)
        geoms_geo.append(g)
        geoms_utm.append(gu)
        ac = geodesic_area_acres(g)
        total_ac += ac
        bdy_total_area += gu.area
        in_bdy_area += gu.intersection(b_utm).area
        if p.get("area_ratio") is not None:
            area_ratios.append(float(p["area_ratio"]))
        parts = gu.geoms if isinstance(gu, MultiPolygon) else [gu]
        for poly in parts:
            for ring in poly.interiors:
                n_holes_total += 1
                ha = Polygon(ring).area
                if ha < 50.0:
                    small_hole_slivers.append({"parcelid": p["parcelid"], "area_m2": round(ha, 2)})

    # Pairwise overlap check (> 1.0 m^2)
    tree = STRtree(geoms_utm)
    overlaps = []
    max_ov = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            ov = g.intersection(geoms_utm[j]).area
            if ov > max_ov:
                max_ov = ov
            if ov > 1.0:
                overlaps.append((pids[i], pids[j], round(ov, 2)))

    # Tax-roll linkage rollup
    linked_feats = [ft for ft in feats if ft["properties"].get("tax_account") is not None]
    linked_accts = set()
    linked_val = 0
    linked_tax = 0.0
    for ft in linked_feats:
        p = ft["properties"]
        linked_accts.add(int(p["tax_account"]))
        linked_val += int(p.get("total_value") or 0)
        linked_tax += float(p.get("tax_amount") or 0.0)
        for sec in (p.get("secondary_accounts") or []):
            linked_accts.add(int(sec["account"]))
            linked_val += int(sec.get("total_value") or 0)
            linked_tax += float(sec.get("tax_amount") or 0.0)

    # Check if any linked account is double-counted
    all_roll_accts = {r["account"] for r in roll["records"]}
    roll_with_ml = {r["account"] for r in roll["records"] if r["map_lot"]}
    roll_total_val = roll["computed_totals"]["total"]
    roll_total_tax = roll["computed_totals"]["tax"]

    # Check interior uncovered holes inside merged union (potential dropped parcels / slivers)
    union_u = unary_union(geoms_utm)
    u_parts = union_u.geoms if isinstance(union_u, MultiPolygon) else [union_u]
    n_union_holes = sum(len(p.interiors) for p in u_parts)

    containment = 100.0 * in_bdy_area / max(bdy_total_area, 1.0)
    ar_arr = np.array(area_ratios) if area_ratios else np.array([])
    ar_stats = {
        "n": int(len(ar_arr)),
        "median": round(float(np.median(ar_arr)), 3) if len(ar_arr) else None,
        "p10": round(float(np.percentile(ar_arr, 10)), 3) if len(ar_arr) else None,
        "p90": round(float(np.percentile(ar_arr, 90)), 3) if len(ar_arr) else None,
        "pct_within_25": round(float(100.0 * np.mean((ar_arr >= 0.75) & (ar_arr <= 1.25))), 1) if len(ar_arr) else None,
    }

    # Unlinked accounts summary
    unlinked = [
        {
            "account": r["account"],
            "parcelid": r["parcelid"],
            "map_lot_raw": r["map_lot_raw"],
            "owner": r["owner"],
            "taxacres": r["taxacres"],
            "total_value": r["total_value"],
        }
        for r in roll["records"]
        if r["account"] not in linked_accts
    ]

    report = {
        "town": C.TOWN_NAME,
        "cosbidfp": C.COUSUB_FULL,
        "parcels": n_total,
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": n_invalid,
        "empty_geoms": n_empty,
        "pairwise_overlaps_gt_1m2": len(overlaps),
        "max_overlap_m2": round(max_ov, 3),
        "top_overlaps": sorted(overlaps, key=lambda x: -x[2])[:10],
        "interior_holes_total": n_holes_total,
        "small_hole_slivers_lt_50m2": len(small_hole_slivers),
        "union_interior_holes": n_union_holes,
        "total_calc_acres": round(total_ac, 2),
        "tiger_town_acres": round(town_ac, 2),
        "pct_of_tiger_town": round(100.0 * total_ac / town_ac, 2),
        "containment_pct": round(containment, 4),
        "with_lot_label": sum(1 for ft in feats if ft["properties"].get("lot")),
        "linked_parcels": len(linked_feats),
        "linked_accounts": len(linked_accts),
        "roll_total_accounts": len(all_roll_accts),
        "roll_with_map_lot": len(roll_with_ml),
        "pct_ml_accounts_linked": round(100.0 * len(linked_accts & roll_with_ml) / max(len(roll_with_ml), 1), 2),
        "linked_value": linked_val,
        "roll_total_value": roll_total_val,
        "pct_value_linked": round(100.0 * linked_val / max(roll_total_val, 1), 2),
        "linked_tax": round(linked_tax, 2),
        "roll_total_tax": roll_total_tax,
        "pct_tax_linked": round(100.0 * linked_tax / max(roll_total_tax, 1), 2),
        "area_ratio_stats": ar_stats,
        "unlinked_count": len(unlinked),
        "unlinked_sample": sorted(unlinked, key=lambda r: -(r["total_value"] or 0))[:25],
    }

    out_json = os.path.join(C.QA_DIR, "validation_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps({k: v for k, v in report.items() if k not in ("unlinked_sample", "top_overlaps")}, indent=2))

    # Render QA map: final_parcels_vs_tiger.png
    fig, ax = plt.subplots(figsize=(14, 14), dpi=160)
    patches_linked, patches_unlinked = [], []
    for ft, gu in zip(feats, geoms_utm):
        is_linked = ft["properties"].get("tax_account") is not None
        parts = gu.geoms if isinstance(gu, MultiPolygon) else [gu]
        for poly in parts:
            coords = np.array(poly.exterior.coords)
            mp = MplPolygon(coords, closed=True)
            if is_linked:
                patches_linked.append(mp)
            else:
                patches_unlinked.append(mp)
    if patches_linked:
        ax.add_collection(PatchCollection(patches_linked, facecolor="#6baed6", edgecolor="#1b3a57", linewidth=0.35, alpha=0.68))
    if patches_unlinked:
        ax.add_collection(PatchCollection(patches_unlinked, facecolor="#fdae6b", edgecolor="#8c2d04", linewidth=0.45, alpha=0.75))

    # Overlay TIGER boundary, roads, and water
    bx, by = b_utm.exterior.xy
    ax.plot(bx, by, color="#d62728", linewidth=1.8, label="TIGER 2024 boundary")
    for ft in (json.load(open(C.ROADS_GEO))["features"] or []):
        g = to_utm(shape(ft["geometry"]))
        for ls in (g.geoms if hasattr(g, "geoms") else [g]):
            rx, ry = ls.xy
            ax.plot(rx, ry, color="#222222", linewidth=0.4, alpha=0.55)
    for ft in (json.load(open(C.WATER_GEO))["features"] or []):
        g = to_utm(shape(ft["geometry"]))
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            wx, wy = poly.exterior.xy
            ax.fill(wx, wy, color="#17becf", alpha=0.22, edgecolor="#0f7c8a", linewidth=0.6)

    xmin, ymin, xmax, ymax = b_utm.bounds
    pad = 400
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    ax.set_title(
        f"Burnham, ME (2302709270) — {n_total} parcels, {total_ac:,.0f} / {town_ac:,.0f} ac "
        f"({report['pct_of_tiger_town']:.1f}%), {report['pct_ml_accounts_linked']:.1f}% roll accts linked, "
        f"{len(overlaps)} overlaps",
        fontsize=11,
    )
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig_path = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"Saved {fig_path} and {out_json}")


if __name__ == "__main__":
    main()
