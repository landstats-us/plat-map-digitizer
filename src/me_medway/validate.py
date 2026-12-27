"""Stage 6: independently validate output/medway/parcels.geojsonl and write qa/medway/validation_report.json."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def validate(geojsonl_path: str = C.PARCELS_GEOJSONL):
    C.ensure_dirs()
    feats = G.read_geojsonl(geojsonl_path)
    roll = json.load(open(C.TAX_ROLL_JSON))
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    town_ac = G.geodesic_area_acres(cousub_geo)

    geoms_geo, geoms_utm = [], []
    invalid = empty = 0
    pids = []
    tot_ac = 0.0
    in_ac = 0.0
    with_lot = with_taxac = linked = 0
    exact_match = 0
    ratios = []
    by_sheet: dict[str, dict] = {}
    linked_accounts = set()
    linked_val = 0
    linked_tax = 0.0

    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        gu = G.to_utm(g)
        if g.is_empty:
            empty += 1
        if not g.is_valid:
            invalid += 1
        geoms_geo.append(g)
        geoms_utm.append(gu)
        pids.append(p["parcelid"])
        ac = G.geodesic_area_acres(g)
        tot_ac += ac
        inter = gu.intersection(cousub_utm)
        in_ac += (inter.area / gu.area) * ac if gu.area > 0 else 0.0
        s = str(p["map"])
        bs = by_sheet.setdefault(s, {"parcels": 0, "area_ac": 0.0, "linked_parcels": 0, "accounts": set()})
        bs["parcels"] += 1
        bs["area_ac"] += ac
        if p.get("lot"):
            with_lot += 1
        if p.get("taxacres") is not None:
            with_taxac += 1
            if p["taxacres"] > 0:
                ratios.append(ac / float(p["taxacres"]))
        if p.get("tax_account") is not None:
            linked += 1
            bs["linked_parcels"] += 1
            linked_accounts.add(int(p["tax_account"]))
            bs["accounts"].add(int(p["tax_account"]))
            linked_val += int(p.get("total_value") or 0)
            linked_tax += float(p.get("tax_amount") or 0.0)
            if p.get("tax_roll_match") == "exact":
                exact_match += 1
        for sa in (p.get("secondary_accounts") or []):
            aid = sa.get("account")
            if aid is not None and int(aid) not in linked_accounts:
                linked_accounts.add(int(aid))
                bs["accounts"].add(int(aid))
                linked_val += int(sa.get("total_value") or 0)
                linked_tax += float(sa.get("tax_amount") or 0.0)

    # Pairwise overlap check (> 1 m2)
    tree = STRtree(geoms_utm)
    overlaps = 0
    max_ov_m2 = 0.0
    ov_pairs = []
    for i, gu in enumerate(geoms_utm):
        for j in tree.query(gu):
            if j <= i:
                continue
            ov = gu.intersection(geoms_utm[j]).area
            if ov > 1.0:
                overlaps += 1
                if ov > max_ov_m2:
                    max_ov_m2 = ov
                if len(ov_pairs) < 10:
                    ov_pairs.append((pids[i], pids[j], round(ov, 2)))

    # Interior hole sliver check
    tiny_holes = 0
    for gu in geoms_utm:
        parts = list(gu.geoms) if hasattr(gu, "geoms") else [gu]
        for poly in parts:
            for ring in poly.interiors:
                from shapely.geometry import Polygon as _P
                if _P(ring).area < 50.0:
                    tiny_holes += 1

    # Totals excluding 4 town-wide 100-* utility accounts
    all_accts = roll["accounts"]
    non_util_accts = [a for a in all_accts if a.get("map") != "100"]
    tot_val_all = sum(a["total_value"] for a in all_accts)
    tot_val_nu = sum(a["total_value"] for a in non_util_accts)
    tot_tax_all = round(sum(a["tax_amount"] for a in all_accts), 2)
    tot_tax_nu = round(sum(a["tax_amount"] for a in non_util_accts), 2)

    dup_pids = len(pids) - len(set(pids))
    arr_r = np.array(ratios) if ratios else np.array([np.nan])
    within_25 = float(((arr_r >= 0.75) & (arr_r <= 1.25)).mean()) if ratios else 0.0

    # Save JSON report
    sheet_summary = {}
    for s in sorted(by_sheet.keys(), key=lambda x: int(x) if x.isdigit() else 999):
        d = by_sheet[s]
        sheet_summary[s] = {
            "parcels": d["parcels"],
            "area_ac": round(d["area_ac"], 1),
            "linked_parcels": d["linked_parcels"],
            "linked_accounts": len(d["accounts"]),
        }

    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "n_parcels": len(feats),
        "duplicate_parcelids": dup_pids,
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "pairwise_overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "overlap_sample": ov_pairs,
        "interior_holes_lt_50m2": tiny_holes,
        "total_area_ac": round(tot_ac, 2),
        "town_tiger_area_ac": round(town_ac, 2),
        "coverage_pct_of_tiger": round(100.0 * tot_ac / town_ac, 2),
        "containment_pct_tiger": round(100.0 * in_ac / max(1e-6, tot_ac), 4),
        "with_lot_label": with_lot,
        "with_taxacres": with_taxac,
        "linked_parcels": linked,
        "exact_match_parcels": exact_match,
        "linked_accounts": len(linked_accounts),
        "total_accounts_all": len(all_accts),
        "total_accounts_non_utility": len(non_util_accts),
        "linked_account_pct_non_utility": round(100.0 * len(linked_accounts) / max(1, len(non_util_accts)), 2),
        "linked_value": linked_val,
        "total_value_all": tot_val_all,
        "total_value_non_utility": tot_val_nu,
        "linked_value_pct_non_utility": round(100.0 * linked_val / max(1, tot_val_nu), 2),
        "linked_tax": round(linked_tax, 2),
        "total_tax_all": tot_tax_all,
        "total_tax_non_utility": tot_tax_nu,
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(float(np.median(arr_r)), 3) if ratios else None,
        "area_ratio_p10": round(float(np.percentile(arr_r, 10)), 3) if ratios else None,
        "area_ratio_p90": round(float(np.percentile(arr_r, 90)), 3) if ratios else None,
        "area_ratio_within_25pct": round(100.0 * within_25, 1),
        "by_sheet": sheet_summary,
    }
    rpath = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rpath, "w") as f:
        json.dump(report, f, indent=2)

    # Render final_parcels_vs_tiger.png
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPoly

    fig, ax = plt.subplots(figsize=(13, 14))
    c_parts = list(cousub_utm.geoms) if hasattr(cousub_utm, "geoms") else [cousub_utm]
    for cp in c_parts:
        ext = np.asarray(cp.exterior.coords)
        ax.plot(ext[:, 0], ext[:, 1], "k-", lw=2.0)
    cmap = plt.get_cmap("tab20")
    patches, colors = [], []
    for ft, gu in zip(feats, geoms_utm):
        m = int(ft["properties"]["map"]) if str(ft["properties"]["map"]).isdigit() else 0
        c = cmap(m % 20)
        parts = list(gu.geoms) if hasattr(gu, "geoms") else [gu]
        for poly in parts:
            patches.append(MplPoly(np.asarray(poly.exterior.coords), closed=True))
            colors.append(c)
    pc = PatchCollection(patches, facecolors=colors, edgecolors="#222222", linewidths=0.25, alpha=0.72)
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(
        f"Medway, ME — {len(feats)} Final Parcels ({tot_ac:,.1f} ac / {town_ac:,.1f} ac TIGER = "
        f"{report['coverage_pct_of_tiger']:.1f}%, {overlaps} overlaps, "
        f"{len(linked_accounts)}/{len(non_util_accts)} accts)"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"), dpi=160)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
