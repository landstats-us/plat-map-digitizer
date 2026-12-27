"""Validate output/sebec/parcels.geojsonl and 2026 tax-roll linkage, plus render final QA plot."""
from __future__ import annotations
import json
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON


def render_final_qa(feats, cousub, out_path: str):
    tb_utm = G.to_utm(cousub)
    fig, ax = plt.subplots(figsize=(12, 12))
    # Overture roads & water for ground-truth alignment check
    if os.path.exists(C.OVERTURE_WATER_GEO):
        fc_w = json.load(open(C.OVERTURE_WATER_GEO))
        for ft in fc_w["features"]:
            g = G.to_utm(shape(ft["geometry"]))
            for gg in (list(g.geoms) if hasattr(g, "geoms") else [g]):
                if gg.geom_type == "Polygon":
                    xs, ys = gg.exterior.xy
                    ax.fill(xs, ys, color="#b8dcf8", edgecolor="#4a90d9", lw=0.4, alpha=0.55, zorder=1)
                elif gg.geom_type == "LineString":
                    xs, ys = gg.xy
                    ax.plot(xs, ys, color="#4a90d9", lw=0.5, alpha=0.55, zorder=1)

    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch
    for f in feats:
        g = G.to_utm(shape(f["geometry"]))
        linked = f["properties"].get("tax_account") is not None
        fc_col = (0.28, 0.72, 0.42, 0.58) if linked else (0.95, 0.68, 0.22, 0.62)
        for p in (list(g.geoms) if hasattr(g, "geoms") else [g]):
            if p.geom_type != "Polygon":
                continue
            verts = []
            codes = []
            for ring in [p.exterior] + list(p.interiors):
                coords = np.asarray(ring.coords)
                verts.append(coords)
                c = np.full(len(coords), MplPath.LINETO, dtype=np.uint8)
                c[0] = MplPath.MOVETO
                c[-1] = MplPath.CLOSEPOLY
                codes.append(c)
            path = MplPath(np.vstack(verts), np.concatenate(codes))
            ax.add_patch(PathPatch(path, facecolor=fc_col, edgecolor="#222222", lw=0.28, zorder=2))

    if os.path.exists(C.OVERTURE_ROADS_GEO):
        fc_r = json.load(open(C.OVERTURE_ROADS_GEO))
        for ft in fc_r["features"]:
            g = G.to_utm(shape(ft["geometry"]))
            for gg in (list(g.geoms) if hasattr(g, "geoms") else [g]):
                if gg.geom_type == "LineString":
                    xs, ys = gg.xy
                    ax.plot(xs, ys, color="#cc2222", lw=0.55, alpha=0.65, zorder=3)

    bx, by = tb_utm.exterior.xy
    ax.plot(bx, by, color="#0044aa", lw=2.0, label="TIGER town boundary", zorder=4)
    minx, miny, maxx, maxy = tb_utm.bounds
    ax.set_xlim(minx - 500, maxx + 500)
    ax.set_ylim(miny - 500, maxy + 500)
    ax.set_aspect("equal")
    linked_n = sum(1 for f in feats if f["properties"].get("tax_account") is not None)
    unlinked_n = len(feats) - linked_n
    ax.set_title(
        f"Sebec, ME final parcels vs TIGER + Overture roads/water\n"
        f"{len(feats)} parcels (green=tax-linked {linked_n}, orange=unlinked {unlinked_n})"
    )
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Patch(facecolor=(0.28, 0.72, 0.42, 0.7), edgecolor="#222", label=f"Tax-linked ({linked_n})"),
        Patch(facecolor=(0.95, 0.68, 0.22, 0.7), edgecolor="#222", label=f"Unlinked ({unlinked_n})"),
        Line2D([0], [0], color="#cc2222", lw=1.2, label="Overture roads"),
        Line2D([0], [0], color="#0044aa", lw=2.0, label="TIGER boundary"),
    ], loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_tiger = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment_tiger = 100.0 * inside_tiger / max(1e-9, tot_ac)

    pids = Counter(f["properties"]["parcelid"] for f in feats)
    dup_pids = {k: v for k, v in pids.items() if v > 1}

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov_m2 = max(max_ov_m2, a_m2)

    with_lot = sum(1 for f in feats if f["properties"].get("lot"))
    with_ac = sum(1 for f in feats if f["properties"].get("taxacres") is not None)
    linked_feats = [f for f in feats if f["properties"].get("tax_account") is not None]
    exact_n = sum(1 for f in feats if f["properties"].get("tax_roll_match") == "exact")
    loose_n = sum(1 for f in feats if f["properties"].get("tax_roll_match") == "loose")

    primary_accts = {f["properties"]["tax_account"] for f in linked_feats}
    linked_accts = set(primary_accts)
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    parcel_accts = [r for r in tax_roll["records"] if r["canonical_key"]]
    distinct_keys = len({r["canonical_key"] for r in parcel_accts})
    primary_keys = len({r["canonical_key"] for r in parcel_accts if r["account"] in primary_accts})
    all_keys = len({r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts})

    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    primary_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in primary_accts if a in rec_by_acct), 2)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    parcel_book_val = sum(r["total_value"] for r in parcel_accts)
    parcel_book_tax = round(sum(r["tax_amount"] for r in parcel_accts), 2)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    total_book_tax = tax_roll["expected_totals"]["tax"]

    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"].get("area_ratio") is not None and f["properties"]["area_ratio"] > 0
    ]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(
        f"Distinct lots:     primary={primary_keys}/{distinct_keys} ({100*primary_keys/distinct_keys:.2f}%) | "
        f"incl. secondary={all_keys}/{distinct_keys} ({100*all_keys/distinct_keys:.2f}%)"
    )
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} non-utility "
        f"({100*len(linked_accts)/len(parcel_accts):.2f}%) | {len(linked_accts)}/{tax_roll['n_accounts']} total"
    )
    print(
        f"Parcel value:      ${linked_val:,.0f} / ${parcel_book_val:,.0f} "
        f"({100*linked_val/parcel_book_val:.2f}%) | primary=${primary_val:,.0f}"
    )
    print(
        f"Total book value:  ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/total_book_val:.2f}%)"
    )
    print(
        f"Parcel tax:        ${linked_tax:,.2f} / ${parcel_book_tax:,.2f} "
        f"({100*linked_tax/parcel_book_tax:.2f}%) | total book=${total_book_tax:,.2f}"
    )
    if all_ratios:
        print(
            f"Area ratio (all):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy sheet:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"].get("tax_account") is not None)
        s_accts = [r for r in parcel_accts if r["map"] == s]
        s_keys = len({r["canonical_key"] for r in s_accts})
        s_pri = len({r["canonical_key"] for r in s_accts if r["account"] in primary_accts})
        s_all = len({r["canonical_key"] for r in s_accts if r["account"] in linked_accts})
        print(
            f"  map{s:2s}: {len(sub):3d} parcels  {sac:7.1f} ac  tax_linked={slk:3d}  "
            f"pri_lots={s_pri:3d}/{s_keys:3d}  all_lots={s_all:3d}/{s_keys:3d}"
        )
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "primary_lots_linked": s_pri,
            "all_lots_linked": s_all,
            "lots_total": s_keys,
        }

    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    render_final_qa(feats, cousub, out_png)
    print(f"Saved {out_png}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "coverage_pct": round(100.0 * tot_ac / cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "loose_matches": loose_n,
        "primary_lots_linked": primary_keys,
        "all_lots_linked": all_keys,
        "distinct_lots_total": distinct_keys,
        "accounts_linked": len(linked_accts),
        "parcel_accounts": len(parcel_accts),
        "total_accounts": tax_roll["n_accounts"],
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "parcel_book_value": parcel_book_val,
        "total_book_value": total_book_val,
        "parcel_value_linked_pct": round(100.0 * linked_val / parcel_book_val, 2),
        "total_book_value_linked_pct": round(100.0 * linked_val / total_book_val, 2),
        "tax_linked": linked_tax,
        "parcel_book_tax": parcel_book_tax,
        "total_book_tax": total_book_tax,
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "by_sheet": by_sheet,
    }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
