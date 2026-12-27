"""Independent validation of output/etna/parcels.geojsonl against TIGER Etna
and the reconciled 2022 & 2026 commitment books.
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    town = G.load_geojson_geom(C.COUSUB_GEO)
    town_w = G.to_work(town)
    town_ac = G.geodesic_acres(town)

    geoms_geo = [shape(f["geometry"]) for f in feats]
    geoms_w = [G.to_work(g) for g in geoms_geo]

    invalid = sum(1 for g in geoms_geo if g.is_empty or not g.is_valid)
    tree = STRtree(geoms_w)
    ov_n = 0
    ov_max = 0.0
    for i, g in enumerate(geoms_w):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            if g.intersects(geoms_w[j]):
                ia = g.intersection(geoms_w[j]).area
                if ia > 1.0:
                    ov_n += 1
                    ov_max = max(ov_max, ia)

    tot_ac = sum(G.geodesic_acres(g) for g in geoms_geo)
    u_w = unary_union(geoms_w)
    contain_pct = 100.0 * u_w.intersection(town_w).area / max(1.0, u_w.area)

    with_lot = sum(1 for f in feats if f["properties"].get("lot"))
    with_ta = sum(1 for f in feats if f["properties"].get("taxacres"))
    linked_p = sum(1 for f in feats if f["properties"].get("tax_account") is not None)
    ty_counts = Counter(f["properties"].get("taxyear") for f in feats)
    holes_total = 0
    for g in geoms_w:
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(poly, Polygon):
                holes_total += len(poly.interiors)
    ratios = [
        f["properties"]["area_ratio"] for f in feats
        if f["properties"].get("area_ratio") is not None and f["properties"]["area_ratio"] > 0
    ]
    r_arr = np.asarray(ratios, dtype=np.float64) if ratios else np.zeros(0)
    within25 = int(np.sum((r_arr >= 0.75) & (r_arr <= 1.25)))

    recon = json.load(open(f"{C.OUTPUT_DIR}/reconciliation.json"))
    print(f"Parcels:           {len(feats)}")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {ov_n} (max={ov_max:.2f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {town_ac:.2f} ac town ({100*tot_ac/town_ac:.2f}%)")
    print(f"Containment:       {contain_pct:.4f}%")
    print(f"Interior holes:    {holes_total}")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ta}/{len(feats)} ({100*with_ta/len(feats):.1f}%)")
    print(f"Tax years:         {dict(sorted((str(k), v) for k, v in ty_counts.items()))}")
    print(
        f"Linked 2022 roll:  {linked_p}/{len(feats)} parcels | "
        f"{recon['linked_2022_accounts_m1_8']}/{recon['roll22_maps1_8_accounts']} M01-M08 accts "
        f"(all incl. M09: {recon['linked_2022_accounts_total']}/{recon['roll22_total_accounts']}) | "
        f"${recon['roll22_value_linked']:,}/${recon['roll22_value_total']:,} ({recon['roll22_value_pct']:.2f}%)"
    )
    print(f"Linked 2026 roll:  {recon['linked_2026_accounts']} accounts")
    if len(r_arr):
        print(
            f"Area ratio:        n={len(r_arr)} med={np.median(r_arr):.3f} "
            f"p10={np.percentile(r_arr,10):.3f} p90={np.percentile(r_arr,90):.3f} "
            f"within ±25%: {within25}/{len(r_arr)} ({100*within25/len(r_arr):.1f}%)"
        )

    by_s = Counter()
    ac_s = defaultdict(float)
    lot_s = Counter()
    roll_s = Counter()
    for f in feats:
        p = f["properties"]
        s = p["source_sheet"]
        by_s[s] += 1
        ac_s[s] += p.get("calcacres") or 0.0
        if p.get("lot"):
            lot_s[s] += 1
        if p.get("tax_account") is not None:
            roll_s[s] += 1
    print("\nBy sheet:")
    by_sheet_report = {}
    for s in C.ALL_SHEETS:
        print(f"  {s}: {by_s[s]:3d} parcels  {ac_s[s]:7.1f} ac  lot={lot_s[s]:3d}  linked={roll_s[s]:3d}")
        by_sheet_report[s] = {"parcels": by_s[s], "acres": round(ac_s[s], 2), "labeled": lot_s[s], "linked": roll_s[s]}

    report = {
        "town": "Etna, ME",
        "geoid": C.COUSUB_FULL,
        "parcels": len(feats),
        "invalid_geoms": invalid,
        "overlaps_gt_1m2": ov_n,
        "max_overlap_m2": round(ov_max, 4),
        "interior_holes": holes_total,
        "total_acres": round(tot_ac, 2),
        "town_aland_acres": round(town_ac, 2),
        "acres_vs_aland_pct": round(100.0 * tot_ac / town_ac, 2),
        "tiger_containment_pct": round(contain_pct, 4),
        "with_lot_label": with_lot,
        "with_taxacres": with_ta,
        "linked_parcels": linked_p,
        "linked_pct": round(100.0 * linked_p / max(1, len(feats)), 2),
        "linked_2022_accounts_m1_8": recon["linked_2022_accounts_m1_8"],
        "roll22_maps1_8_accounts": recon["roll22_maps1_8_accounts"],
        "linked_2022_accounts_total": recon["linked_2022_accounts_total"],
        "roll22_total_accounts": recon["roll22_total_accounts"],
        "roll22_value_linked": recon["roll22_value_linked"],
        "roll22_value_total": recon["roll22_value_total"],
        "roll22_value_pct": recon["roll22_value_pct"],
        "linked_2026_accounts": recon["linked_2026_accounts"],
        "taxyear_counts": {str(k): v for k, v in sorted(ty_counts.items(), key=lambda kv: str(kv[0]))},
        "area_ratio": {
            "n": int(len(r_arr)),
            "median": round(float(np.median(r_arr)), 3) if len(r_arr) else None,
            "p10": round(float(np.percentile(r_arr, 10)), 3) if len(r_arr) else None,
            "p90": round(float(np.percentile(r_arr, 90)), 3) if len(r_arr) else None,
            "within_25pct": within25,
            "within_25pct_share": round(100.0 * within25 / len(r_arr), 1) if len(r_arr) else None,
        },
        "by_sheet": by_sheet_report,
    }
    out_path = f"{C.OUTPUT_DIR}/validation_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
