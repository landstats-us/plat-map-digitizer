"""Independent geometry, overlap, hole-sliver, containment, and tax-roll validation for Canaan, ME."""
from __future__ import annotations
import json
import os
from collections import Counter

import numpy as np
from shapely.geometry import Polygon, shape
from shapely.strtree import STRtree

import config as C
from geo_utils import compactness, ensure_dir, load_boundary_work, read_geojsonl, to_work


def validate():
    feats = read_geojsonl(C.PARCELS_GEOJSONL)
    bdy_utm = load_boundary_work()
    with open(C.TAX_ROLL_JSON) as f:
        tax_roll = json.load(f)

    geoms_work = []
    n_invalid = 0
    n_empty = 0
    pids = []
    sliver_holes = []

    for ft in feats:
        pids.append(ft["properties"]["parcelid"])
        g = shape(ft["geometry"])
        if g.is_empty:
            n_empty += 1
        if not g.is_valid:
            n_invalid += 1
        gw = to_work(g)
        geoms_work.append(gw)
        polys = [gw] if isinstance(gw, Polygon) else list(gw.geoms)
        for p in polys:
            for ring in p.interiors:
                hp = Polygon(ring)
                if hp.area < C.HOLE_MIN_AREA_M2 or compactness(hp) < C.HOLE_MIN_COMPACT:
                    sliver_holes.append({"pid": ft["properties"]["parcelid"], "area_m2": round(hp.area, 2), "compact": round(compactness(hp), 3)})

    # Pairwise overlap check (> 1.0 m^2)
    tree = STRtree(geoms_work)
    overlaps = []
    max_ov = 0.0
    for i, g1 in enumerate(geoms_work):
        for j in tree.query(g1):
            if j <= i:
                continue
            inter = g1.intersection(geoms_work[j])
            a = inter.area
            if a > max_ov:
                max_ov = a
            if a > 1.0:
                overlaps.append((pids[i], pids[j], round(a, 2)))

    # Containment vs TIGER
    tot_m2 = sum(g.area for g in geoms_work)
    in_m2 = sum(g.intersection(bdy_utm).area for g in geoms_work)
    containment_pct = 100.0 * in_m2 / tot_m2 if tot_m2 > 0 else 0.0
    town_ac = bdy_utm.area / C.M2_PER_ACRE
    tot_ac = tot_m2 / C.M2_PER_ACRE

    # Tax roll metrics
    acct_map = {a["account"]: a for a in tax_roll["accounts"]}
    linked_accts = set()
    prim_val = 0
    sec_val = 0
    match_counts = Counter()
    area_ratios = []
    for ft in feats:
        p = ft["properties"]
        match_counts[p["tax_roll_match"]] += 1
        if p["tax_account"] is not None:
            linked_accts.add(p["tax_account"])
            prim_val += p["total_value"] or 0
        for sa in (p.get("secondary_accounts") or []):
            if sa["account"] not in linked_accts:
                linked_accts.add(sa["account"])
                sec_val += sa.get("total_value") or 0
        if p.get("area_ratio") is not None and p["tax_roll_match"] in ("exact", "loose"):
            area_ratios.append(p["area_ratio"])

    tot_book_val = tax_roll["summary"]["final_totals_parsed"]["total"]
    non_util_accts = [a for a in tax_roll["accounts"] if a["map"] != "0"]
    non_util_val = sum(a["total_value"] for a in non_util_accts)

    ar = np.asarray(area_ratios) if area_ratios else np.array([])
    ar_stats = {
        "n": int(len(ar)),
        "median": round(float(np.median(ar)), 3) if len(ar) else None,
        "p10": round(float(np.percentile(ar, 10)), 3) if len(ar) else None,
        "p90": round(float(np.percentile(ar, 90)), 3) if len(ar) else None,
        "within_25pct": round(float(100.0 * np.mean((ar >= 0.75) & (ar <= 1.25))), 1) if len(ar) else None,
    }

    dup_pids = [k for k, v in Counter(pids).items() if v > 1]
    report = {
        "town": f"{C.TOWN_NAME}, {C.STATE_ABBR}",
        "cosubfp": C.COSUBFP,
        "n_parcels": len(feats),
        "n_duplicate_parcelids": len(dup_pids),
        "n_invalid": n_invalid,
        "n_empty": n_empty,
        "n_sliver_holes": len(sliver_holes),
        "sliver_holes_sample": sliver_holes[:10],
        "n_overlaps_gt_1m2": len(overlaps),
        "max_overlap_m2": round(max_ov, 3),
        "overlaps_sample": overlaps[:10],
        "total_acres": round(tot_ac, 2),
        "tiger_town_acres": round(town_ac, 2),
        "town_coverage_pct": round(100.0 * tot_ac / town_ac, 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "n_with_lot": sum(1 for ft in feats if ft["properties"]["lot"] is not None),
        "match_counts": dict(match_counts),
        "n_accounts_linked": len(linked_accts),
        "n_accounts_total": len(tax_roll["accounts"]),
        "n_accounts_non_utility": len(non_util_accts),
        "linked_pct_non_utility": round(100.0 * len(linked_accts) / len(non_util_accts), 2),
        "primary_value_linked": prim_val,
        "total_value_linked": prim_val + sec_val,
        "non_utility_book_value": non_util_val,
        "total_book_value": tot_book_val,
        "value_linked_pct_non_utility": round(100.0 * (prim_val + sec_val) / non_util_val, 2),
        "value_linked_pct_total": round(100.0 * (prim_val + sec_val) / tot_book_val, 2),
        "area_ratio": ar_stats,
    }

    ensure_dir(C.QA_DIR)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Render QA plot: final parcels vs TIGER 2302509935
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly
    from matplotlib.collections import PatchCollection

    fig, ax = plt.subplots(figsize=(11, 14), dpi=140)
    patches = []
    colors = []
    for ft, gw in zip(feats, geoms_work):
        m = ft["properties"]["tax_roll_match"]
        col = "#2c7fb8" if m in ("exact", "loose") else ("#7fcdbb" if m == "multi_lot_part" else "#fdae61")
        polys = [gw] if isinstance(gw, Polygon) else list(gw.geoms)
        for p in polys:
            patches.append(MplPoly(list(p.exterior.coords), closed=True))
            colors.append(col)
    pc = PatchCollection(patches, facecolors=colors, edgecolors="#1a1a1a", linewidths=0.22, alpha=0.88)
    ax.add_collection(pc)
    for g in (bdy_utm.geoms if hasattr(bdy_utm, "geoms") else [bdy_utm]):
        x, y = g.exterior.xy
        ax.plot(x, y, color="red", lw=1.4)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(
        f"Canaan, ME — {len(feats)} parcels ({tot_ac:.0f}/{town_ac:.0f} ac = {report['town_coverage_pct']:.1f}%) | "
        f"linked {len(linked_accts)}/{len(non_util_accts)} accts ({report['linked_pct_non_utility']:.1f}%) | "
        f"ov>1m²={len(overlaps)}"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))
    plt.close(fig)

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate()
