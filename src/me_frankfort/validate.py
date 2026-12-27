"""Validate output/frankfort/parcels.geojsonl for topology, containment, area ratio, and tax-roll linkage."""
from __future__ import annotations
import json
import os
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import config as C
import geo_utils as G


def run():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    roll = json.load(open(C.TAX_ROLL_JSON))

    invalid = 0
    empty = 0
    out_of_bdy = 0
    geoms_utm = []
    ratios = []
    match_dist = {}
    linked_accts = set()
    total_ac = 0.0
    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        if g.is_empty:
            empty += 1
            continue
        if not g.is_valid:
            invalid += 1
        gu = G.to_utm(g)
        geoms_utm.append(gu)
        if gu.difference(cousub_utm.buffer(0.5)).area > 1.0:
            out_of_bdy += 1
        total_ac += p["calcacres"]
        mk = p["tax_roll_match"]
        match_dist[mk] = match_dist.get(mk, 0) + 1
        if p.get("tax_account"):
            linked_accts.add(p["tax_account"])
        if p.get("secondary_accounts"):
            for sa in p["secondary_accounts"]:
                linked_accts.add(sa["account"])
        if p.get("area_ratio") is not None and (p.get("taxacres") or 0) >= 1.0:
            ratios.append(p["area_ratio"])

    # Pairwise overlap check (> 5 m²)
    tree = STRtree(geoms_utm)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            ov = g.intersection(geoms_utm[j]).area
            if ov > 5.0:
                overlaps += 1
                if ov > max_ov_m2:
                    max_ov_m2 = ov

    cousub_ac = G.geodesic_area_acres(cousub_geo)
    aland_ac = 24.6 * 640.0  # approx TIGER ALAND
    ra = np.array(ratios) if ratios else np.array([])
    rep = {
        "parcels_total": len(feats),
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "outside_cousub_count": out_of_bdy,
        "pairwise_overlaps_gt5m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_calcacres": round(total_ac, 2),
        "cousub_total_acres": round(cousub_ac, 2),
        "pct_of_cousub": round(100.0 * total_ac / cousub_ac, 2),
        "match_distribution": match_dist,
        "linked_parcels": sum(v for k, v in match_dist.items() if k != "unmatched"),
        "linked_accounts_total": len(linked_accts),
        "roll_record_count": roll["record_count"],
        "area_ratio_n_ge1ac": len(ra),
        "area_ratio_median": round(float(np.median(ra)), 3) if len(ra) else None,
        "area_ratio_p10_p90": [round(float(np.percentile(ra, 10)), 3), round(float(np.percentile(ra, 90)), 3)] if len(ra) else None,
        "within_20pct": int(np.sum((ra >= 0.8) & (ra <= 1.2))) if len(ra) else 0,
    }
    out = os.path.join(C.OUTPUT_DIR, "validation_report.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    run()
