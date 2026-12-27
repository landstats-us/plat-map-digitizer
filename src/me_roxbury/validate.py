"""Stage 5: Independently validate output/roxbury/parcels.geojsonl and render
qa/roxbury/final_parcels_vs_tiger.png + qa/roxbury/validation_report.json.
"""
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


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    water_utm = G.load_tiger_water_utm()
    roads_utm = G.load_osm_roads_utm()
    cousub_utm = G.load_cousub_utm()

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
    ov_pairs = []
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
                    ov_pairs.append((feats[i]["properties"]["parcelid"], feats[j]["properties"]["parcelid"], round(a_m2, 2)))

    # Check interior holes for sliver check
    tiny_holes = 0
    for f, g in zip(feats, geoms):
        gu = G.to_utm(g)
        parts = [gu] if gu.geom_type == "Polygon" else list(gu.geoms)
        for p in parts:
            for h in p.interiors:
                from shapely.geometry import Polygon
                hp = Polygon(h)
                comp = (4 * np.pi * hp.area) / max(1e-6, hp.length ** 2)
                if hp.area < 200.0 or (hp.area < 2000.0 and comp < 0.25):
                    tiny_holes += 1

    with_lot = sum(1 for f in feats if f["properties"].get("lot"))
    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    if dup_pids:
        print(f"  Dup samples:     {dict(list(dup_pids.items())[:10])}")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    if ov_pairs:
        print(f"  Overlap samples: {ov_pairs[:5]}")
    print(f"Tiny/sliver holes: {tiny_holes}")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")

    by_sheet = {}
    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"].get("lot"))
        print(f"  map_{s:2s}: {len(sub):3d} parcels  {sac:8.2f} ac  with_lot={slot:3d}")
        by_sheet[s] = {"parcels": len(sub), "calc_acres": round(sac, 2), "with_lot": slot}

    # Plot final_parcels_vs_tiger.png (full town + Ellis Pond zoom + Frye/Village zooms!)
    fig = plt.figure(figsize=(14, 10), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 1.0], width_ratios=[1.2, 1.0, 1.0])
    ax_main = fig.add_subplot(gs[0, :])
    ax_ellis = fig.add_subplot(gs[1, 0])
    ax_frye = fig.add_subplot(gs[1, 1])
    ax_vill = fig.add_subplot(gs[1, 2])

    cmap = plt.get_cmap("tab20")
    geoms_utm = [G.to_utm(g) for g in geoms]
    sheets_idx = [int(f["properties"]["map"]) for f in feats]

    def draw_panel(ax, bbox=None, title=""):
        for nm, wg in water_utm:
            if wg.intersects(cousub_utm.buffer(200)):
                polys = [wg] if wg.geom_type == "Polygon" else list(wg.geoms)
                for p in polys:
                    ax.fill(*p.exterior.xy, color="#cfe8f7", ec="#3182bd", lw=0.4, zorder=1)
        for nm, hwy, ls in roads_utm:
            if ls.intersects(cousub_utm.buffer(200)):
                if hwy in ("primary", "secondary", "tertiary"):
                    ax.plot(*ls.xy, color="#e6550d", lw=0.8, alpha=0.85, zorder=2)
                elif hwy in ("residential", "unclassified"):
                    ax.plot(*ls.xy, color="#888888", lw=0.4, alpha=0.7, zorder=2)
        for f, gu, si in zip(feats, geoms_utm, sheets_idx):
            col = cmap((si - 1) % 20)
            parts = [gu] if gu.geom_type == "Polygon" else list(gu.geoms)
            for p in parts:
                if bbox:
                    bx0, by0, bx1, by1 = p.bounds
                    if bx1 < bbox[0] or bx0 > bbox[2] or by1 < bbox[1] or by0 > bbox[3]:
                        continue
                ax.fill(*p.exterior.xy, fc=col, ec="#222222", lw=0.25 if bbox else 0.18, alpha=0.55, zorder=3)
                for h in p.interiors:
                    ax.fill(*h.xy, fc="white", ec="#222222", lw=0.2, zorder=4)
        ax.plot(*cousub_utm.exterior.xy, color="#d62728", lw=1.4 if not bbox else 1.8, zorder=5)
        ax.set_aspect("equal")
        if bbox:
            ax.set_xlim(bbox[0], bbox[2])
            ax.set_ylim(bbox[1], bbox[3])
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=6)

    draw_panel(ax_main, None, f"Roxbury, ME — {len(feats)} Parcels ({tot_ac:,.1f} ac / {cousub_ac:,.1f} ac TIGER, {containment_tiger:.2f}% inside)")
    draw_panel(ax_ellis, (366500, 4944500, 369100, 4948000), "Ellis (Roxbury) Pond (M5–M11)")
    draw_panel(ax_frye, (373000, 4940800, 376200, 4943300), "Frye / Rt 17 & Rt 120 (M12)")
    draw_panel(ax_vill, (373100, 4947000, 374300, 4948200), "Roxbury Village (M13)")

    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(out_png)
    plt.close(fig)
    print(f"Saved {out_png}")

    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSUBFP,
        "source_url": C.SOURCE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "tax_roll_status": "unavailable_online",
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "tiny_sliver_holes": tiny_holes,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "pct_of_tiger_town": round(100.0 * tot_ac / cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_lot_pct": round(100.0 * with_lot / max(1, len(feats)), 1),
        "by_sheet": by_sheet,
    }
    out_rep = os.path.join(C.QA_DIR, "validation_report.json")
    with open(out_rep, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_rep}")


if __name__ == "__main__":
    main()
