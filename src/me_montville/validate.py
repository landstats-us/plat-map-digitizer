"""Independently validate output/montville/parcels.geojsonl, 2026 tax-roll linkage,
render a hole-aware PathPatch QA plot, and write output/montville/validation_report.json.
"""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G


def _add_poly_patch(ax, g, **kw):
    for poly in (g.geoms if hasattr(g, "geoms") else [g]):
        if poly.is_empty or not isinstance(poly, Polygon):
            continue
        verts, codes = [], []
        for ring in (poly.exterior, *poly.interiors):
            c = np.asarray(ring.coords)
            if len(c) < 4:
                continue
            verts.extend(c)
            codes.append(Path.MOVETO)
            codes.extend([Path.LINETO] * (len(c) - 2))
            codes.append(Path.CLOSEPOLY)
        if verts:
            ax.add_patch(PathPatch(Path(verts, codes), **kw))


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_geojson_geom(C.COUSUB_GEO)
    cousub_work = G.to_work(cousub)
    cousub_ac = G.geodesic_acres(cousub)
    aland_ac = 110494938.0 / 4046.8564224  # TIGER 2023 ALAND for 2302746790
    roll = json.load(open(C.TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    geoms_work = [G.to_work(g) for g in geoms]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside = sum(G.geodesic_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside / max(1e-9, tot_ac)

    # Interior-hole sliver check (< 25 m2)
    tiny_holes = 0
    for gw in geoms_work:
        for poly in (gw.geoms if hasattr(gw, "geoms") else [gw]):
            if isinstance(poly, Polygon):
                for r in poly.interiors:
                    if Polygon(r).area < 25.0:
                        tiny_holes += 1

    tree = STRtree(geoms)
    overlaps = 0
    max_ov = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov = max(max_ov, a_m2)

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    has_owner = sum(1 for f in feats if f["properties"].get("owner"))
    has_val = sum(1 for f in feats if f["properties"].get("total_value") is not None)
    linked = [f for f in feats if f["properties"]["tax_account"] is not None]
    sum_poly_val = sum(f["properties"]["total_value"] or 0 for f in feats)

    accts = set()
    for f in linked:
        accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            accts.add(sec["account"])
    rec_by_acct = {r["account"]: r for r in roll["records"]}
    ml_accts = {r["account"] for r in roll["records"] if r.get("map_lot")}
    linked_ml = accts & ml_accts
    val_linked = sum(rec_by_acct[a]["total_value"] for a in accts if a in rec_by_acct)
    val_tot = roll["final_totals"]["total"]
    val_ex_util = val_tot - sum(
        r["total_value"] for r in roll["records"] if (r.get("map_lot_raw") or "").startswith("060-")
    )

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_partial")
    ]
    w25 = sum(1 for r in ratios if 0.75 <= r <= 1.33)

    # Render PathPatch hole-aware QA plot
    fig, ax = plt.subplots(figsize=(10, 13))
    ax.set_facecolor("#f0f0f0")
    _add_poly_patch(ax, cousub_work, facecolor="white", edgecolor="#cc0000", linewidth=1.4, zorder=1)
    for f, gw in zip(feats, geoms_work):
        p = f["properties"]
        if p["parcelid"] == "13-99":
            fc = "#7cb5ec"
        elif p.get("tax_roll_match") == "exact":
            fc = "#9ed99e"
        elif p.get("tax_account") is not None:
            fc = "#57b894"
        elif not p.get("lot"):
            fc = "#d99b66"
        else:
            fc = "#ffe57f"
        _add_poly_patch(ax, gw, facecolor=fc, edgecolor="#333333", linewidth=0.22, zorder=2)
    # Draw water on top of white town background only where no parcel exists (lower zorder=1.5)
    water_fc = json.load(open(C.WATER_GEO))
    for wt in water_fc["features"]:
        if wt.get("geometry"):
            _add_poly_patch(ax, G.to_work(shape(wt["geometry"])), facecolor="#c6e2ff", edgecolor="none", zorder=1.5)
    _add_poly_patch(ax, cousub_work.boundary.buffer(0), facecolor="none", edgecolor="#cc0000", linewidth=1.2, zorder=3)
    minx, miny, maxx, maxy = cousub_work.bounds
    ax.set_xlim(minx - 300, maxx + 300)
    ax.set_ylim(miny - 300, maxy + 300)
    ax.set_aspect("equal")
    ax.set_title(
        f"Montville, ME Final Parcels (n={len(feats)}, {100*tot_ac/aland_ac:.1f}% ALAND)\n"
        f"Green=exact roll | Teal=verified multi-lot/alias/deed | Blue=13-99 Frye Mtn WMA | Yellow=unlinked | Orange=unlabeled",
        fontsize=10,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    qa_png = os.path.join(C.QA_DIR, "final_parcels_qa.png")
    fig.savefig(qa_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report = {
        "parcels": len(feats),
        "invalid_or_empty": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov, 4),
        "tiny_interior_holes_lt_25m2": tiny_holes,
        "total_acres": round(tot_ac, 2),
        "tiger_aland_acres": round(aland_ac, 2),
        "tiger_total_acres": round(cousub_ac, 2),
        "acres_vs_aland_pct": round(100.0 * tot_ac / aland_ac, 2),
        "acres_vs_total_pct": round(100.0 * tot_ac / cousub_ac, 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "with_lot_label": with_lot,
        "with_taxacres": with_ac,
        "has_owner_parcels": has_owner,
        "has_owner_pct": round(100.0 * has_owner / max(1, len(feats)), 2),
        "has_value_parcels": has_val,
        "has_value_pct": round(100.0 * has_val / max(1, len(feats)), 2),
        "linked_parcels": len(linked),
        "linked_ml_accounts": len(linked_ml),
        "roll_ml_accounts": len(ml_accts),
        "linked_ml_pct": round(100.0 * len(linked_ml) / max(1, len(ml_accts)), 2),
        "linked_all_accounts": len(accts),
        "roll_total_accounts": roll["record_count"],
        "linked_all_pct": round(100.0 * len(accts) / max(1, roll["record_count"]), 2),
        "roll_value_linked": val_linked,
        "roll_value_total": val_tot,
        "roll_value_pct": round(100.0 * val_linked / max(1, val_tot), 2),
        "roll_value_ex_util_pct": round(100.0 * val_linked / max(1, val_ex_util), 2),
        "sum_polygon_total_value": sum_poly_val,
        "double_counted_value": sum_poly_val - val_linked,
        "tax_year": C.TAX_YEAR,
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "area_ratio_p10": round(float(np.percentile(ratios, 10)), 3) if ratios else None,
        "area_ratio_p90": round(float(np.percentile(ratios, 90)), 3) if ratios else None,
        "area_ratio_within_25pct": round(100.0 * w25 / max(1, len(ratios)), 1) if ratios else None,
        "qa_plot": qa_png,
    }
    out_json = os.path.join(C.OUTPUT_DIR, "validation_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Parcels:           {report['parcels']}")
    print(f"Invalid/empty:     {report['invalid_or_empty']}")
    print(f"Tiny holes <25m2:  {report['tiny_interior_holes_lt_25m2']}")
    print(f"Overlaps (>1 m2):  {report['overlaps_gt_1m2']} (max={report['max_overlap_m2']:.2f} m2)")
    print(f"Total area:        {report['total_acres']:.2f} ac / {aland_ac:.2f} ALAND ({report['acres_vs_aland_pct']:.2f}%) | {cousub_ac:.2f} total ({report['acres_vs_total_pct']:.2f}%)")
    print(f"Containment:       {report['tiger_containment_pct']:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With owner/val:    owner={has_owner}/{len(feats)} ({report['has_owner_pct']:.1f}%) | val={has_val}/{len(feats)} ({report['has_value_pct']:.1f}%) | sum_poly_val=${sum_poly_val:,} (double_count=${report['double_counted_value']:,})")
    print(f"Linked 2026 roll:  {len(linked_ml)}/{len(ml_accts)} ml-accts ({report['linked_ml_pct']:.1f}%) | {len(accts)}/{roll['record_count']} all accts ({report['linked_all_pct']:.1f}%) | ${val_linked:,}/${val_tot:,} ({report['roll_value_pct']:.2f}% | ex-060: {report['roll_value_ex_util_pct']:.2f}%)")
    if ratios:
        print(f"Area ratio:        n={len(ratios)} med={report['area_ratio_median']:.3f} p10={report['area_ratio_p10']:.3f} p90={report['area_ratio_p90']:.3f} within ±25%: {w25}/{len(ratios)} ({report['area_ratio_within_25pct']:.1f}%)")
    print(f"Wrote {out_json} and {qa_png}")


if __name__ == "__main__":
    main()
