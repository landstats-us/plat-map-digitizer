"""Stage 5: Independently validate output/edinburg/parcels.geojsonl, generate
qa/edinburg/validation_report.json, and render qa/edinburg/final_parcels_vs_tiger.png."""
from __future__ import annotations
import json
import os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import config as C
import geo_utils as G
import tiger_control as T


def render_final_map(feats, cousub_geo, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=150)

    cmap = {"1": "#c7e9c0", "2": "#d9d9d9", "3": "#fdd0a2", "4": "#bdd7e7", "5": "#dadaeb"}

    def plot_poly(ax, geom, **kw):
        parts = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        for p in parts:
            xs, ys = p.exterior.xy
            ax.fill(xs, ys, **kw)
            for h in p.interiors:
                hx, hy = h.xy
                ax.fill(hx, hy, facecolor="white", edgecolor=kw.get("edgecolor", "#333"), linewidth=0.3)

    def draw_lines(ax, kind, color, lw):
        for _, g in T.load_edges_utm(kind):
            gg = G.to_geo(g)
            parts = gg.geoms if hasattr(gg, "geoms") else [gg]
            for pl in parts:
                xs, ys = pl.xy
                ax.plot(xs, ys, color=color, linewidth=lw, alpha=0.85)

    # Panel 1: Full town view
    ax = axes[0]
    for f in feats:
        m = f["properties"]["map"]
        g = shape(f["geometry"])
        plot_poly(ax, g, facecolor=cmap.get(m, "#eee"), edgecolor="#333333", linewidth=0.35, alpha=0.85)
    bx, by = cousub_geo.exterior.xy
    ax.plot(bx, by, color="red", linewidth=1.6, label="TIGER cousub 2301922710")
    draw_lines(ax, "i95", "#00a6ca", 1.1)
    draw_lines(ax, "rte116", "#08519c", 0.9)
    ax.set_title(f"Edinburg, ME — Full Town ({len(feats)} parcels, Map 1-5)", fontsize=11)
    ax.set_aspect(1.0 / np.cos(np.radians(45.2)))
    ax.tick_params(labelsize=7)
    ax.legend(loc="lower left", fontsize=8)

    # Panel 2: Zoom into Penobscot River corridor (Maps 3, 4, 5)
    ax2 = axes[1]
    for f in feats:
        m = f["properties"]["map"]
        g = shape(f["geometry"])
        fc = cmap.get(m, "#eee")
        if f["properties"]["tax_account"] is None:
            fc = "#ffff99"
        plot_poly(ax2, g, facecolor=fc, edgecolor="#222222", linewidth=0.45, alpha=0.90)
    ax2.plot(bx, by, color="red", linewidth=1.5)
    draw_lines(ax2, "rte116", "#08519c", 1.0)
    ax2.set_xlim(-68.670, -68.620)
    ax2.set_ylim(45.130, 45.225)
    ax2.set_title("Penobscot River Corridor Zoom (Maps 1 SE, 3, 4, 5)", fontsize=11)
    ax2.set_aspect(1.0 / np.cos(np.radians(45.18)))
    ax2.tick_params(labelsize=7)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    accts = tax_roll["accounts"]
    rec_by_acct = {r["account"]: r for r in accts}

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment = 100.0 * inside / max(1e-9, tot_ac)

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

    # Interior hole sliver check
    tiny_holes = 0
    for i, g in enumerate(geoms):
        parts = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for p in parts:
            for h in p.interiors:
                from shapely.geometry import Polygon
                hp = Polygon(h)
                a_m2 = G.geodesic_area_m2(hp)
                if a_m2 < 400.0:
                    has_parcel = any(j != i and hp.buffer(-1e-6).intersects(geoms[j]) for j in tree.query(hp))
                    if not has_parcel:
                        tiny_holes += 1

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    primary_accts = {f["properties"]["tax_account"] for f in linked_feats}
    linked_accts = set(primary_accts)
    for f in linked_feats:
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    land_accts = [r for r in accts if r["land_value"] > 0 and not r["is_utility"]]
    linked_land_accts = [r for r in land_accts if r["account"] in linked_accts]
    primary_val = sum(rec_by_acct[a]["total_value"] for a in primary_accts if a in rec_by_acct)
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    tot_book_val = tax_roll["expected_totals"]["total_value"]
    tot_book_tax = tax_roll["expected_totals"]["total_tax"]
    unlinked = [r for r in accts if r["account"] not in linked_accts]

    all_ratios = [f["properties"]["area_ratio"] for f in feats if f["properties"]["area_ratio"] is not None]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (primary={len(primary_accts)}, total_accts={len(linked_accts)}/{len(accts)})")
    print(f"Land accts linked: {len(linked_land_accts)}/{len(land_accts)} ({100*len(linked_land_accts)/len(land_accts):.2f}%)")
    print(f"Book value linked: ${linked_val:,.0f} / ${tot_book_val:,.0f} ({100*linked_val/tot_book_val:.2f}%) | primary=${primary_val:,.0f}")
    print(f"Book tax linked:   ${linked_tax:,.2f} / ${tot_book_tax:,.2f} ({100*linked_tax/tot_book_tax:.2f}%)")
    print(f"Area ratio:        n={len(all_ratios)} med={np.median(all_ratios):.3f} p10={np.percentile(all_ratios,10):.3f} p90={np.percentile(all_ratios,90):.3f} within_25%={within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)")
    print(f"Tiny holes (<400m2): {tiny_holes}")
    print("\nBy sheet:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        print(f"  Map {s}: {len(sub):3d} parcels  {sac:9.2f} ac  tax_linked={slk:3d}")
        by_sheet[s] = {"parcels": len(sub), "calc_acres": round(sac, 2), "tax_linked": slk}

    if unlinked:
        print(f"\nUnlinked accounts ({len(unlinked)}):")
        for r in unlinked:
            print(f"  #{r['account']:3d} ml={r['map_lot_raw']} ac={r['acres']} val=${r['total_value']:,} owner={r['owner']}")

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "containment_tiger_pct": round(containment, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "primary_accounts_linked": len(primary_accts),
        "accounts_linked": len(linked_accts),
        "total_accounts": len(accts),
        "land_accounts_linked": len(linked_land_accts),
        "land_accounts_total": len(land_accts),
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "total_book_value": tot_book_val,
        "total_book_value_linked_pct": round(100.0 * linked_val / tot_book_val, 2),
        "tax_linked": linked_tax,
        "total_book_tax": tot_book_tax,
        "total_book_tax_linked_pct": round(100.0 * linked_tax / tot_book_tax, 2),
        "area_ratio_median": round(float(np.median(all_ratios)), 3),
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3),
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3),
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1),
        "unlinked_count": len(unlinked),
        "unlinked_accounts": [
            {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"], "total_value": r["total_value"], "acres": r["acres"]}
            for r in unlinked
        ],
        "by_sheet": by_sheet,
    }
    rp = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {rp}")

    render_final_map(feats, cousub, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))


if __name__ == "__main__":
    main()
