"""Validate merged Van Buren, ME parcels against TIGER boundary/roads and 2023-24 tax roll.

Checks:
  * Geometry validity, non-empty, MultiPolygon normalization
  * Zero pairwise polygon overlap (> 1 m^2)
  * Interior-hole sliver guard (flags thin accidental holes vs real ROWs/inholdings)
  * Town-boundary containment & total parcel acreage vs TIGER town acreage and tax-roll acreage
  * Tax-roll match rate, area_ratio distribution (calcacres / taxacres), per-sheet breakdown
  * Visual QA plots:
      - qa/vanburen/final_parcels_vs_tiger.png (full town + zoomed downtown inset)
      - qa/vanburen/validation_report.json
"""
from __future__ import annotations
import json
import os
import statistics
import numpy as np
from shapely.geometry import shape, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"No features in {C.PARCELS_GEOJSONL}")
    bnd = G.load_boundary_utm()
    te = G.load_tiger_edges()
    tr = json.load(open(C.TAX_ROLL_JSON))
    tr_recs = [r for r in tr["records"] if r["parcelid"]]
    tr_pids = {r["parcelid"] for r in tr_recs}

    geoms_utm = []
    invalid_cnt = empty_cnt = 0
    for ft in feats:
        g4326 = shape(ft["geometry"])
        if not g4326.is_valid:
            invalid_cnt += 1
        if g4326.is_empty:
            empty_cnt += 1
        gu = G.to_utm(g4326)
        if not gu.is_valid:
            from shapely import make_valid
            gu = make_valid(gu).buffer(0)
        geoms_utm.append(gu)

    # Pairwise overlaps > 1 m^2
    tree = STRtree(geoms_utm)
    ov_pairs = 0
    ov_total_m2 = 0.0
    ov_max_m2 = 0.0
    for i, gi in enumerate(geoms_utm):
        for j in tree.query(gi):
            if j <= i:
                continue
            inter = gi.intersection(geoms_utm[j])
            a = inter.area
            if a > 1.0:
                ov_pairs += 1
                ov_total_m2 += a
                if a > ov_max_m2:
                    ov_max_m2 = a

    # Interior-hole sliver guard on the union of all parcels
    u_all = unary_union(geoms_utm).buffer(0)
    polys = [u_all] if u_all.geom_type == "Polygon" else [g for g in u_all.geoms if g.geom_type == "Polygon"]
    interior_holes = []
    sliver_holes = []
    for pg in polys:
        for ring in pg.interiors:
            hp = Polygon(ring)
            a = hp.area
            p = hp.length
            comp = (4.0 * np.pi * a / (p * p)) if p > 0 else 0.0
            mw = (2.0 * a / p) if p > 0 else 0.0
            info = {"area_m2": round(a, 1), "area_ac": round(a / G.SQM_PER_ACRE, 3), "mean_w_m": round(mw, 2), "compact": round(comp, 3)}
            interior_holes.append(info)
            if a < 5000.0 and mw < 8.0 and comp < 0.25:
                sliver_holes.append(info)

    # Metrics
    calc_ac_total = sum(g.area / G.SQM_PER_ACRE for g in geoms_utm)
    bnd_ac = bnd.area / G.SQM_PER_ACRE
    outside_m2 = sum(g.difference(bnd.buffer(2.0)).area for g in geoms_utm)
    matched = [f for f in feats if f["properties"].get("tax_roll_match") == "exact"]
    ratios = [
        f["properties"]["area_ratio"]
        for f in matched
        if f["properties"].get("area_ratio") is not None and f["properties"]["area_ratio"] > 0
    ]
    within_20 = sum(1 for r in ratios if 0.8 <= r <= 1.2)
    within_50 = sum(1 for r in ratios if 0.5 <= r <= 1.5)
    matched_pids = {f["properties"]["parcelid"] for f in matched}
    missing_pids = sorted(tr_pids - matched_pids)

    by_map = {}
    for f in feats:
        m = f["properties"]["map"]
        d = by_map.setdefault(m, {"polys": 0, "matched": 0, "calc_ac": 0.0})
        d["polys"] += 1
        d["calc_ac"] = round(d["calc_ac"] + f["properties"]["calcacres"], 2)
        if f["properties"].get("tax_roll_match") == "exact":
            d["matched"] += 1
    tr_by_map = {}
    for r in tr_recs:
        tr_by_map[r["map"]] = tr_by_map.get(r["map"], 0) + 1
    for m, d in by_map.items():
        d["tax_roll"] = tr_by_map.get(m, 0)

    # Also compute value & tax coverage
    tot_val_matched = sum(f["properties"].get("total_value") or 0 for f in matched)
    tot_val_roll = tr["sums"]["total_value"]
    tot_ac_roll = tr["sums"]["total_acres"]

    report = {
        "town": C.TOWN_NAME,
        "cosbidfp": C.COUSUB_FULL,
        "source_maps_url": C.MAPS_PAGE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "parcel_count": len(feats),
        "unique_parcelids": len({f["properties"]["parcelid"] for f in feats}),
        "tax_roll_accounts": tr["sums"]["count"],
        "tax_roll_mapped_accounts": len(tr_recs),
        "tax_roll_unique_pids": len(tr_pids),
        "matched_exact": len(matched),
        "matched_pct_of_roll_pids": round(100.0 * len(matched_pids) / max(1, len(tr_pids)), 2),
        "matched_pct_of_value": round(100.0 * tot_val_matched / max(1, tot_val_roll), 2),
        "unmatched_polys": len(feats) - len(matched),
        "missing_roll_pids_count": len(missing_pids),
        "missing_roll_pids_sample": missing_pids[:40],
        "invalid_geom_count": invalid_cnt,
        "empty_geom_count": empty_cnt,
        "overlap_pairs_gt_1sqm": ov_pairs,
        "overlap_total_m2": round(ov_total_m2, 2),
        "overlap_max_m2": round(ov_max_m2, 2),
        "interior_holes_count": len(interior_holes),
        "interior_sliver_holes_count": len(sliver_holes),
        "outside_boundary_ac": round(outside_m2 / G.SQM_PER_ACRE, 2),
        "total_calc_acres": round(calc_ac_total, 1),
        "tiger_town_acres": round(bnd_ac, 1),
        "town_coverage_pct": round(100.0 * calc_ac_total / bnd_ac, 1),
        "tax_roll_acres": round(tot_ac_roll, 1),
        "parcel_vs_roll_acres_pct": round(100.0 * calc_ac_total / max(1.0, tot_ac_roll), 1),
        "area_ratio_median": round(statistics.median(ratios), 3) if ratios else None,
        "area_ratio_within_20pct": round(100.0 * within_20 / max(1, len(ratios)), 1),
        "area_ratio_within_50pct": round(100.0 * within_50 / max(1, len(ratios)), 1),
        "by_map": {k: by_map[k] for k in sorted(by_map)},
    }
    out_json = os.path.join(C.QA_DIR, "validation_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_map", "missing_roll_pids_sample")}, indent=2))

    # Visual QA plot: left = full town vs TIGER, right = zoomed urban village core
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 12), dpi=130)
    def plot_scene(ax, lims, title, show_labels=False):
        for g in (bnd.geoms if bnd.geom_type == "MultiPolygon" else [bnd]):
            ax.plot(*g.exterior.xy, color="#117733", lw=2.2, zorder=5, label="TIGER boundary")
        for f, g in zip(feats, geoms_utm):
            m_ok = f["properties"].get("tax_roll_match") == "exact"
            fc = "#44aa77" if m_ok else "#ee9944"
            gs = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for pg in gs:
                x, y = pg.exterior.xy
                ax.fill(x, y, fc=fc, ec="#222222", lw=0.35, alpha=0.58, zorder=2)
                for h in pg.interiors:
                    hx, hy = h.xy
                    ax.fill(hx, hy, fc="white", ec="#222222", lw=0.25, alpha=0.9, zorder=3)
        for nm, mt, g in te["hydro"]:
            ax.plot(*g.xy, color="#2277cc", lw=1.0, alpha=0.7, zorder=4)
        for nm, mt, g in te["rail"]:
            ax.plot(*g.xy, color="#8833aa", lw=0.9, ls="--", alpha=0.65, zorder=4)
        for nm, mt, g in te["roads"]:
            ax.plot(*g.xy, color="#cc2211", lw=0.65, alpha=0.75, zorder=4)
        ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3])
        ax.set_aspect("equal"); ax.set_title(title, fontsize=12)

    bx0, by0, bx1, by1 = bnd.bounds
    plot_scene(ax1, (bx0 - 300, bx1 + 300, by0 - 300, by1 + 300),
               f"Van Buren, ME — {len(feats)} Parcels ({report['total_calc_acres']} ac / {report['tiger_town_acres']} ac town)\n"
               f"Matched: {len(matched)}/{len(tr_pids)} ({report['matched_pct_of_roll_pids']}%) | Overlaps>1m2: {ov_pairs}")
    plot_scene(ax2, (579200, 581600, 5221800, 5225400),
               "Van Buren Urban Village Zoom (Maps 3A, 12A-22) vs TIGER Roads/Rail")
    handles = [
        mpatches.Patch(color="#44aa77", alpha=0.6, label="Matched to 2023-24 Tax Roll"),
        mpatches.Patch(color="#ee9944", alpha=0.6, label="Unmatched / Exempt / Cutout"),
        plt.Line2D([0], [0], color="#cc2211", lw=1.2, label="TIGER Roads"),
        plt.Line2D([0], [0], color="#8833aa", lw=1.2, ls="--", label="TIGER Rail"),
        plt.Line2D([0], [0], color="#117733", lw=2.0, label="TIGER Town Boundary"),
    ]
    ax1.legend(handles=handles, loc="lower left", fontsize=9)
    fig.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Wrote {out_png} and {out_json}")


if __name__ == "__main__":
    main()
