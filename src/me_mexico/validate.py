"""Independent geometry, coverage, overlap, and 2023 tax-roll validation for Mexico, ME."""
from __future__ import annotations
import json
import os
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"Empty {C.PARCELS_GEOJSONL}")

    roll = json.load(open(C.TAX_ROLL_JSON))
    bdy_geo = G.load_cousub_geo()
    bdy_utm = G.to_utm(bdy_geo)
    town_ac = G.geodesic_area_acres(bdy_geo)

    geoms_geo = []
    geoms_utm = []
    pids = []
    invalid = 0
    empty = 0
    for ft in feats:
        p = ft["properties"]
        pids.append(p["parcelid"])
        g = shape(ft["geometry"])
        if g.is_empty:
            empty += 1
        if not g.is_valid:
            invalid += 1
        geoms_geo.append(g)
        geoms_utm.append(G.to_utm(g))

    dup_pids = len(pids) - len(set(pids))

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

    union_utm = unary_union(geoms_utm)
    total_calc_ac = sum(G.geodesic_area_acres(g) for g in geoms_geo)
    contained_pct = 100.0 * union_utm.intersection(bdy_utm).area / max(union_utm.area, 1e-6)
    coverage_pct = 100.0 * total_calc_ac / town_ac

    # Tax-roll linkage
    roll_accts = roll["accounts"]
    roll_ml = [a for a in roll_accts if a.get("parcelid")]
    roll_nonutil = [a for a in roll_ml if a.get("map") != "100"]
    roll_lots = {a["parcelid"] for a in roll_nonutil}
    roll_tot_val = sum(a["total_value"] for a in roll_nonutil)
    roll_tot_tax = sum(a["tax_amount"] for a in roll_nonutil)

    linked_feats = [ft for ft in feats if ft["properties"].get("tax_account") is not None]
    primary_accts = {ft["properties"]["tax_account"] for ft in linked_feats}
    sec_accts = set()
    primary_lots = set()
    sec_lots = set()
    linked_val = 0
    linked_tax = 0.0
    ratios = []
    for ft in linked_feats:
        p = ft["properties"]
        primary_lots.add(p["parcelid"])
        linked_val += p.get("total_value") or 0
        linked_tax += float(p.get("tax_amount") or 0.0)
        for sa in p.get("secondary_accounts") or []:
            sec_accts.add(sa["account"])
            if sa.get("parcelid"):
                sec_lots.add(sa["parcelid"])
            linked_val += sa.get("total_value") or 0
            linked_tax += float(sa.get("tax_amount") or 0.0)
        if p.get("taxacres") and p.get("taxacres") > 0 and p.get("calcacres"):
            ratios.append(p["calcacres"] / p["taxacres"])

    all_linked_accts = primary_accts | sec_accts
    all_linked_lots = primary_lots | sec_lots
    nonutil_acct_ids = {a["account"] for a in roll_nonutil}
    linked_nonutil_accts = all_linked_accts & nonutil_acct_ids

    ratio_stats = None
    if ratios:
        rs = sorted(ratios)
        within_25 = sum(1 for r in rs if 0.75 <= r <= 1.25)
        ratio_stats = {
            "n": len(rs),
            "median": round(statistics.median(rs), 3),
            "p10": round(rs[int(0.10 * (len(rs) - 1))], 3),
            "p90": round(rs[int(0.90 * (len(rs) - 1))], 3),
            "pct_within_25pct": round(100.0 * within_25 / len(rs), 1),
        }

    # By-sheet summary
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sf = [ft for ft in feats if str(ft["properties"].get("map")) == s]
        rl = [a for a in roll_nonutil if str(a.get("map")) == s]
        ac_s = sum(ft["properties"].get("calcacres") or 0.0 for ft in sf)
        by_sheet[s] = {
            "parcels": len(sf),
            "linked_primary": sum(1 for ft in sf if ft["properties"].get("tax_account") is not None),
            "roll_accounts": len(rl),
            "area_ac": round(ac_s, 1),
        }

    report = {
        "town": f"{C.TOWN_NAME}, {C.STATE_ABBR}",
        "cosbidfp": C.COSUBFP,
        "county_geoid": C.COUNTY_GEOID,
        "source_url": C.SOURCE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "total_parcels": len(feats),
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "overlaps_gt_1m2": len(overlaps),
        "max_overlap_m2": round(max_ov, 4),
        "top_overlaps": sorted(overlaps, key=lambda x: -x[2])[:20],
        "town_ac_tiger": round(town_ac, 2),
        "total_calc_ac": round(total_calc_ac, 2),
        "coverage_pct_of_tiger": round(coverage_pct, 2),
        "containment_pct_in_tiger": round(contained_pct, 4),
        "tax_roll_total_accounts": len(roll_accts),
        "tax_roll_nonutil_accounts": len(roll_nonutil),
        "tax_roll_distinct_nonutil_lots": len(roll_lots),
        "linked_parcels": len(linked_feats),
        "linked_distinct_lots_incl_sec": len(all_linked_lots & roll_lots),
        "linked_nonutil_accounts": len(linked_nonutil_accts),
        "linked_nonutil_pct": round(100.0 * len(linked_nonutil_accts) / max(len(nonutil_acct_ids), 1), 2),
        "linked_value_usd": linked_val,
        "nonutil_value_usd": roll_tot_val,
        "linked_value_pct": round(100.0 * linked_val / max(roll_tot_val, 1), 2),
        "linked_tax_usd": round(linked_tax, 2),
        "nonutil_tax_usd": round(roll_tot_tax, 2),
        "linked_tax_pct": round(100.0 * linked_tax / max(roll_tot_tax, 1e-6), 2),
        "area_ratio": ratio_stats,
        "by_sheet": by_sheet,
    }
    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    # Plot final_parcels_vs_tiger.png
    fig, ax = plt.subplots(figsize=(10, 10))
    bx, by = bdy_utm.exterior.xy
    ax.plot(bx, by, "r-", lw=1.6, label="TIGER 2024 boundary", zorder=5)
    for ft, g in zip(feats, geoms_utm):
        p_ = ft["properties"]
        linked = (p_.get("tax_account") is not None) or (p_.get("tax_roll_match") == "pair_part")
        fc = "#7cb342" if linked else "#ffb74d"
        for poly in (g.geoms if isinstance(g, MultiPolygon) else [g]):
            px, py = poly.exterior.xy
            ax.fill(px, py, facecolor=fc, edgecolor="#333333", linewidth=0.25, alpha=0.72)
    ax.set_aspect("equal")
    ax.set_title(
        f"Mexico, ME — {len(feats)} parcels ({total_calc_ac:,.1f} ac = {coverage_pct:.1f}% of TIGER {town_ac:,.1f} ac)\n"
        f"Linked: {len(linked_nonutil_accts)}/{len(nonutil_acct_ids)} ({report['linked_nonutil_pct']}%) | "
        f"Contained: {contained_pct:.2f}% | Overlaps>1m2: {len(overlaps)}"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_sheet", "top_overlaps")}, indent=2))
    print(f"Saved {rep_path} and {out_png}")


if __name__ == "__main__":
    main()
