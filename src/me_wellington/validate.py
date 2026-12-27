"""Stage 6: independently validate output/wellington/parcels.geojsonl and render QA map.

Outputs:
  * qa/wellington/validation_report.json
  * qa/wellington/final_parcels_vs_tiger.png
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
from shapely.ops import transform, unary_union

import config as C
import geo_utils as G


def main() -> None:
    C.ensure_dirs()
    with open(C.PARCELS_GEOJSONL) as f:
        feats = [json.loads(line) for line in f if line.strip()]
    recon = json.load(open(C.RECON_JSON))
    cousub_wgs = G.load_cousub_geo("EPSG:4326")
    cousub_utm = G.load_cousub_geo(C.UTM_EPSG)

    pids = [ft["properties"]["parcelid"] for ft in feats]
    dup_pids = {k: v for k, v in Counter(pids).items() if v > 1}

    geoms_wgs = [shape(ft["geometry"]) for ft in feats]
    geoms_utm = [transform(G.WGS_TO_UTM.transform, g) for g in geoms_wgs]

    n_invalid = sum(1 for g in geoms_wgs if not g.is_valid)
    n_empty = sum(1 for g in geoms_wgs if g.is_empty)

    # Interior hole sliver check
    n_holes = 0
    sliver_holes = 0
    for gu in geoms_utm:
        polys = list(gu.geoms) if hasattr(gu, "geoms") else [gu]
        for p in polys:
            for ring in p.interiors:
                n_holes += 1
                hp = Polygon(ring)
                a = hp.area
                per = hp.length
                comp = (4.0 * np.pi * a / (per * per)) if per > 0 else 0.0
                if a < 50.0 or (a < 250.0 and comp < 0.08):
                    sliver_holes += 1

    # Strict pairwise overlap check (> 1 m^2)
    tree = STRtree(geoms_utm)
    ov_pairs = 0
    max_ov_m2 = 0.0
    for i, gi in enumerate(geoms_utm):
        for j in tree.query(gi):
            if j <= i:
                continue
            gj = geoms_utm[j]
            if not gi.intersects(gj):
                continue
            inter = gi.intersection(gj)
            a = inter.area
            if a > 1.0:
                ov_pairs += 1
                max_ov_m2 = max(max_ov_m2, a)

    # Containment vs TIGER boundary
    u_utm = unary_union(geoms_utm)
    total_area_ac = sum(ft["properties"]["calcacres"] for ft in feats)
    town_ac = G.geodesic_acres(cousub_wgs)
    contained_frac = u_utm.intersection(cousub_utm).area / max(1.0, u_utm.area)

    # Tree-growth acreage ratio check
    tg_ratios = []
    for ft in feats:
        p = ft["properties"]
        if p.get("tg_total_acres") and p["tg_total_acres"] > 0:
            tg_ratios.append(p["calcacres"] / p["tg_total_acres"])

    by_map = defaultdict(lambda: {"parcels": 0, "acres": 0.0, "linked": 0})
    for ft in feats:
        p = ft["properties"]
        mp = p["map"]
        by_map[mp]["parcels"] += 1
        by_map[mp]["acres"] += p["calcacres"]
        if p["roll_matched"]:
            by_map[mp]["linked"] += 1
    by_map_out = {
        k: {"parcels": v["parcels"], "acres": round(v["acres"], 2), "linked": v["linked"]}
        for k, v in sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)
    }

    report = {
        "town": f"{C.TOWN_NAME}, {C.STATE_ABBR}",
        "cosbidfp": C.COSBIDFP,
        "county_geoid": C.COUNTY_GEOID,
        "n_parcels": len(feats),
        "dup_parcelids": len(dup_pids),
        "n_invalid": n_invalid,
        "n_empty": n_empty,
        "n_holes": n_holes,
        "n_sliver_holes": sliver_holes,
        "overlap_pairs_gt_1m2": ov_pairs,
        "max_overlap_m2": round(max_ov_m2, 3),
        "total_calcacres": round(total_area_ac, 2),
        "tiger_town_acres": round(town_ac, 2),
        "coverage_pct": round(100.0 * total_area_ac / town_ac, 2),
        "containment_pct": round(100.0 * contained_frac, 4),
        "n_labeled": sum(1 for ft in feats if ft["properties"]["lot"] is not None),
        "n_roll_linked_polys": sum(1 for ft in feats if ft["properties"]["roll_matched"]),
        "n_roll_real_estate": recon["n_roll_real_estate"],
        "n_roll_parcelable": recon["n_roll_parcelable"],
        "n_matched_real_estate": recon["n_matched_real_estate"],
        "pct_matched_real_estate": recon["pct_matched_real_estate"],
        "pct_matched_parcelable": recon["pct_matched_parcelable"],
        "value_roll_real_estate": recon["value_roll_real_estate"],
        "value_roll_parcelable": recon["value_roll_parcelable"],
        "value_matched_real_estate": recon["value_matched_real_estate"],
        "pct_value_matched": recon["pct_value_matched"],
        "pct_value_matched_parcelable": recon["pct_value_matched_parcelable"],
        "tg_ratio_n": len(tg_ratios),
        "tg_ratio_median": round(float(np.median(tg_ratios)), 3) if tg_ratios else None,
        "by_map": by_map_out,
    }
    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Plot QA: final parcels vs TIGER boundary + roads + hydro (plus zoomed Map 13 village inset!)
    roads = json.load(open(os.path.join(C.REF_DIR, "tiger_roads.geojson")))
    hydro = json.load(open(os.path.join(C.REF_DIR, "tiger_hydro.geojson")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10), dpi=140, gridspec_kw={"width_ratios": [1.35, 1]})
    # Full town panel
    for p in (cousub_wgs.geoms if hasattr(cousub_wgs, "geoms") else [cousub_wgs]):
        c = np.asarray(p.exterior.coords)
        ax1.plot(c[:, 0], c[:, 1], color="black", lw=2.2, zorder=5, label="TIGER boundary")
    for ft, gw in zip(feats, geoms_wgs):
        fc = "#2ca02c" if ft["properties"]["roll_matched"] else ("#ffbf00" if ft["properties"]["lot"] else "#cccccc")
        polys = list(gw.geoms) if hasattr(gw, "geoms") else [gw]
        for poly in polys:
            c = np.asarray(poly.exterior.coords)
            ax1.fill(c[:, 0], c[:, 1], facecolor=fc, edgecolor="#222222", alpha=0.62, lw=0.3, zorder=2)
            for hr in poly.interiors:
                hc = np.asarray(hr.coords)
                ax1.fill(hc[:, 0], hc[:, 1], facecolor="white", edgecolor="#222222", lw=0.25, zorder=2.5)
    for ft in hydro["features"]:
        g = shape(ft["geometry"])
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            c = np.asarray(p.coords)
            ax1.plot(c[:, 0], c[:, 1], color="#1f77b4", lw=0.65, alpha=0.75, zorder=3)
    for ft in roads["features"]:
        g = shape(ft["geometry"])
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            c = np.asarray(p.coords)
            ax1.plot(c[:, 0], c[:, 1], color="#d62728", lw=0.75, alpha=0.75, zorder=4)

    ax1.set_aspect(1.0 / np.cos(np.radians(45.06)))
    ax1.set_title(
        f"Wellington, ME — {len(feats)} Parcels ({total_area_ac:,.0f} ac = {report['coverage_pct']:.1f}%)\n"
        f"Green=Roll Matched ({recon['n_matched_real_estate']}/{recon['n_roll_real_estate']} accts, {recon['pct_value_matched']:.1f}% val)  "
        f"Amber=Labeled Unmatched  Gray=Unlabeled"
    )
    ax1.grid(True, alpha=0.2)

    # Right panel: Village inset (Map 13) zoom
    vfeats = [(ft, gw) for ft, gw in zip(feats, geoms_wgs) if "13" in ft["properties"]["source_sheets"].split(",")]
    if vfeats:
        vu = unary_union([gw for _, gw in vfeats])
        vx0, vy0, vx1, vy1 = vu.bounds
        pad = 0.0025
        for ft, gw in zip(feats, geoms_wgs):
            fc = "#2ca02c" if ft["properties"]["roll_matched"] else "#ffbf00"
            for poly in (gw.geoms if hasattr(gw, "geoms") else [gw]):
                c = np.asarray(poly.exterior.coords)
                ax2.fill(c[:, 0], c[:, 1], facecolor=fc, edgecolor="#111111", alpha=0.55, lw=0.7, zorder=2)
        for ft, gw in vfeats:
            pt = gw.representative_point()
            ax2.text(pt.x, pt.y, ft["properties"]["lot"] or "?", fontsize=7, ha="center", va="center", fontweight="bold", zorder=6)
        for ft in hydro["features"]:
            g = shape(ft["geometry"])
            for p in (g.geoms if hasattr(g, "geoms") else [g]):
                c = np.asarray(p.coords)
                ax2.plot(c[:, 0], c[:, 1], color="#1f77b4", lw=1.2, alpha=0.85, zorder=3)
        for ft in roads["features"]:
            g = shape(ft["geometry"])
            for p in (g.geoms if hasattr(g, "geoms") else [g]):
                c = np.asarray(p.coords)
                ax2.plot(c[:, 0], c[:, 1], color="#d62728", lw=1.4, alpha=0.85, zorder=4)
        ax2.set_xlim(vx0 - pad, vx1 + pad)
        ax2.set_ylim(vy0 - pad, vy1 + pad)
        ax2.set_aspect(1.0 / np.cos(np.radians(45.03)))
        ax2.set_title("Wellington Village Inset (Map 13) vs TIGER Roads/Hydro")
        ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(C.QA_PLOT_PNG)
    plt.close(fig)


if __name__ == "__main__":
    main()
