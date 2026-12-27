"""Independently validate output/stalbans/parcels.geojsonl and render QA map vs TIGER."""
from __future__ import annotations
import json
import math
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G


def render_final_qa(feats: list[dict], cousub_geo, out_png: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cousub_u = G.to_work(cousub_geo)
    fig, ax = plt.subplots(figsize=(14, 14), dpi=140)

    wpath = os.path.join(C.REF_DIR, "tiger_water.geojson")
    if os.path.exists(wpath):
        for ft in json.load(open(wpath))["features"]:
            gw = G.to_work(shape(ft["geometry"]))
            gs = list(gw.geoms) if hasattr(gw, "geoms") else [gw]
            for g in gs:
                if isinstance(g, Polygon):
                    x, y = g.exterior.xy
                    ax.fill(x, y, color="#b8dcf7", edgecolor="#4a90d9", linewidth=0.5, zorder=1)

    for ft in feats:
        gu = G.to_work(shape(ft["geometry"]))
        p = ft["properties"]
        match = p["tax_roll_match"]
        if match == "exact":
            fc = "#5cb85c"
        elif match == "multi_lot_part":
            fc = "#5bc0de"
        elif p["lot"]:
            fc = "#f0ad4e"
        else:
            fc = "#d9534f"
        gs = list(gu.geoms) if hasattr(gu, "geoms") else [gu]
        for g in gs:
            if isinstance(g, Polygon):
                x, y = g.exterior.xy
                ax.fill(x, y, facecolor=fc, edgecolor="#1b3a4b", linewidth=0.30, alpha=0.68, zorder=2)
                for r in g.interiors:
                    rx, ry = r.xy
                    ax.fill(rx, ry, facecolor="white", edgecolor="#1b3a4b", linewidth=0.22, zorder=3)

    bgs = list(cousub_u.geoms) if hasattr(cousub_u, "geoms") else [cousub_u]
    for g in bgs:
        x, y = g.exterior.xy
        ax.plot(x, y, color="black", linewidth=2.0, zorder=5)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#5cb85c", edgecolor="#1b3a4b", alpha=0.7, label="Exact tax-roll match"),
        Patch(facecolor="#5bc0de", edgecolor="#1b3a4b", alpha=0.7, label="Multi-lot acct part"),
        Patch(facecolor="#f0ad4e", edgecolor="#1b3a4b", alpha=0.7, label="Labeled (unmatched)"),
        Patch(facecolor="#d9534f", edgecolor="#1b3a4b", alpha=0.7, label="Unlabeled"),
        Patch(facecolor="#b8dcf7", edgecolor="#4a90d9", label="TIGER water"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=10, framealpha=0.92)
    ax.set_aspect("equal")
    minx, miny, maxx, maxy = cousub_u.buffer(300).bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_title(f"St. Albans, ME — Final Digitized Parcels vs TIGER ({len(feats)} polygons)", fontsize=14)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))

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

    hole_slivers = 0
    for g in geoms:
        gu = G.to_work(g)
        polys = list(gu.geoms) if hasattr(gu, "geoms") else [gu]
        for p in polys:
            for ring in p.interiors:
                hp = Polygon(ring)
                a = hp.area
                comp = (4.0 * math.pi * a / (hp.length * hp.length)) if (a > 0 and hp.length > 0) else 0.0
                if a < 200.0 or comp < 0.25:
                    hole_slivers += 1

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    multi_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "multi_lot_part")

    primary_accts = set(f["properties"]["tax_account"] for f in linked_feats)
    linked_accts = set(primary_accts)
    for f in feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    parcel_accts = [r for r in tax_roll["records"] if r.get("canonical_key")]
    all_lot_keys = set()
    for r in parcel_accts:
        for ck in (r.get("all_canonical_keys") or [r["canonical_key"]]):
            all_lot_keys.add(ck)
    linked_lot_keys = set()
    for r in parcel_accts:
        if r["account"] in linked_accts:
            for ck in (r.get("all_canonical_keys") or [r["canonical_key"]]):
                linked_lot_keys.add(ck)
    drawn_lot_keys = set(
        f"{f['properties']['map']}-{f['properties']['lot']}"
        for f in feats
        if f["properties"]["tax_roll_match"] in ("exact", "multi_lot_part") and f["properties"]["lot"]
    )

    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    parcel_book_val = sum(r["total_value"] for r in parcel_accts)
    parcel_book_tax = round(sum(r["tax_amount"] for r in parcel_accts), 2)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    total_book_tax = tax_roll["expected_totals"]["tax"]

    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    all_ratios = [f["properties"]["area_ratio"] for f in feats if f["properties"]["area_ratio"] is not None]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Hole slivers:      {hole_slivers}")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, multi_lot_part={multi_n})")
    print(
        f"Distinct lots:     drawn={len(drawn_lot_keys)}/{len(all_lot_keys)} ({100*len(drawn_lot_keys)/max(1,len(all_lot_keys)):.2f}%) | "
        f"acct-linked={len(linked_lot_keys)}/{len(all_lot_keys)}"
    )
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} w/ map-lot "
        f"({100*len(linked_accts)/max(1,len(parcel_accts)):.2f}%) | {len(linked_accts)}/{tax_roll['n_accounts']} total"
    )
    print(
        f"Total book value:  ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/max(1,total_book_val):.2f}%) | primary=${primary_val:,.0f}"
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
        slk = sum(1 for f in sub if f["properties"]["tax_roll_match"] in ("exact", "multi_lot_part"))
        s_keys = len({ck for r in parcel_accts for ck in (r.get("all_canonical_keys") or [r["canonical_key"]]) if ck.startswith(f"{s}-")})
        s_drawn = len({ck for ck in drawn_lot_keys if ck.startswith(f"{s}-")})
        print(f"  MAP-{s:3s}: {len(sub):3d} polys  {sac:7.1f} ac  matched={slk:3d}  lots={s_drawn:3d}/{s_keys:3d}")
        by_sheet[s] = {"parcels": len(sub), "calc_acres": round(sac, 1), "lots_linked": s_drawn, "lots_total": s_keys}

    if unlinked:
        print(f"\nUnlinked commitment-book accounts (first 30 of {len(unlinked)}):")
        for r in unlinked[:30]:
            print(f"  acct={r['account']:4d} ml={r['map_lot_raw']} ac={r['taxacres']} val=${r['total_value']:,} owner={r['owner']}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "hole_slivers": hole_slivers,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "tiger_containment_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "multi_lot_part": multi_n,
        "lots_linked": len(drawn_lot_keys),
        "lots_total": len(all_lot_keys),
        "accounts_linked": len(linked_accts),
        "parcel_accounts": len(parcel_accts),
        "total_accounts": tax_roll["n_accounts"],
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "parcel_book_value": parcel_book_val,
        "total_book_value": total_book_val,
        "total_book_value_linked_pct": round(100.0 * linked_val / max(1, total_book_val), 2),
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
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    render_final_qa(feats, cousub, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))
    print("\nWrote validation_report.json and final_parcels_vs_tiger.png")


if __name__ == "__main__":
    main()
