"""Validate output/windsor/parcels.geojsonl thoroughly and write
qa/windsor/validation_report.json.

Checks:
  - Total features, duplicate parcelids, invalid geometries, interior-hole slivers
  - Pairwise overlaps > 1 m^2 (in EPSG:26919)
  - Geodesic containment inside TIGER cousub (2301186165) and acres vs ALAND
  - Tax roll reconciliation (linked accounts, linked value, tax year)
  - Area reconciliation (calcacres vs taxacres)
"""
from __future__ import annotations
import collections
import json
import os
import sys
import numpy as np
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import geo_utils as G

# TIGER 2024 Windsor ALAND (m^2) and AWATER (m^2) from tiger.cousub
TIGER_ALAND_M2 = 89732632.0
TIGER_AWATER_M2 = 2271316.0
TIGER_ALAND_AC = TIGER_ALAND_M2 * G.ACRES_PER_M2


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    tr = json.load(open(C.TAX_ROLL_JSON))
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()
    cousub_m2 = G.geodesic_area_m2(cousub_geo)

    geoms_geo = []
    geoms_utm = []
    invalid_n = 0
    hole_slivers = 0
    total_holes = 0
    inside_m2 = 0.0
    total_m2 = 0.0

    for f in feats:
        gg = shape(f["geometry"])
        gu = G.to_utm(gg)
        if not gg.is_valid or not gu.is_valid:
            invalid_n += 1
        geoms_geo.append(gg)
        geoms_utm.append(gu)
        polys = [gu] if isinstance(gu, Polygon) else (list(gu.geoms) if isinstance(gu, MultiPolygon) else [])
        for pg in polys:
            for ring in pg.interiors:
                total_holes += 1
                if Polygon(ring).area < 5.0:
                    hole_slivers += 1
        a = G.geodesic_area_m2(gg)
        total_m2 += a
        inter = gg.intersection(cousub_geo)
        inside_m2 += G.geodesic_area_m2(inter)

    # Pairwise overlaps > 1 m^2 in UTM
    tree = STRtree(geoms_utm)
    ov_gt_1 = 0
    ov_m2 = 0.0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms_utm[j])
            if inter.is_empty:
                continue
            a = inter.area
            if a > 1.0:
                ov_gt_1 += 1
                ov_m2 += a
                if a > max_ov_m2:
                    max_ov_m2 = a

    # Tax roll stats
    linked_feats = [f for f in feats if f["properties"].get("tax_account") is not None]
    linked_accts = len(linked_feats)
    linked_accts_all = sum(
        1 + len(f["properties"].get("secondary_accounts") or []) for f in linked_feats
    )
    linked_val = sum(
        (f["properties"].get("total_value") or 0)
        + sum(s["total_value"] for s in (f["properties"].get("secondary_accounts") or []))
        for f in linked_feats
    )
    tot_val = tr["reconciliation"]["final_totals"]["total"]
    tot_accts = tr["reconciliation"]["n_accounts"]
    tot_uniq_pids = tr["reconciliation"]["n_unique_parcelid"]

    # Duplicate parcelids check
    pid_counts = collections.Counter(f["properties"].get("parcelid") for f in feats if f["properties"].get("parcelid"))
    dup_pids = {k: v for k, v in pid_counts.items() if v > 1}

    # Area reconciliation (calcacres vs taxacres on linked parcels)
    ratios = []
    errs = []
    for f in linked_feats:
        p = f["properties"]
        ta = p.get("taxacres")
        ca = p.get("calcacres")
        if ta and ta > 0 and ca and ca > 0 and not p.get("is_partial"):
            ratios.append(ca / ta)
            errs.append(abs(ca - ta) / ta * 100.0)
    ratios_arr = np.array(ratios) if ratios else np.array([])
    errs_arr = np.array(errs) if errs else np.array([])

    valid_utms = [G.only_polygons(g if g.is_valid else g.buffer(0)) for g in geoms_utm]
    valid_utms = [g for g in valid_utms if g is not None and not g.is_empty]
    union_m2 = G.geodesic_area_m2(G.to_geo(unary_union(valid_utms).intersection(cousub_utm)))

    report = {
        "town": "Windsor, ME",
        "geoid": C.GEOID,
        "maps_source": C.MAPS_SOURCE_URL,
        "maps_vintage": "Windsor-2025-*.pdf (uploaded 2026-01)",
        "commitment_source": C.COMMITMENT_URL,
        "commitment_vintage": "2026-2027 Property Tax Commitment (2027-CommitmentBook.pdf, dated 2026-09-18)",
        "tax_year": C.TAX_YEAR,
        "commitment_reconciliation": tr["reconciliation"],
        "geometry": {
            "n_parcels": len(feats),
            "invalid_geoms": invalid_n,
            "overlaps_gt_1m2": ov_gt_1,
            "overlap_total_m2": round(ov_m2, 2),
            "overlap_max_m2": round(max_ov_m2, 2),
            "total_interior_holes": total_holes,
            "hole_slivers_lt_5m2": hole_slivers,
            "duplicate_parcelids": dup_pids,
            "n_duplicate_parcelids": len(dup_pids),
        },
        "coverage": {
            "sum_parcel_acres": round(total_m2 * G.ACRES_PER_M2, 1),
            "union_in_cousub_acres": round(union_m2 * G.ACRES_PER_M2, 1),
            "tiger_aland_acres": round(TIGER_ALAND_AC, 1),
            "tiger_cousub_total_acres": round(cousub_m2 * G.ACRES_PER_M2, 1),
            "acres_vs_aland_pct": round((total_m2 / TIGER_ALAND_M2) * 100.0, 2),
            "tiger_containment_pct": round((inside_m2 / total_m2) * 100.0, 2) if total_m2 > 0 else 0.0,
        },
        "tax_roll_linkage": {
            "linked_parcels": linked_accts,
            "linked_accounts_including_secondary": linked_accts_all,
            "total_accounts": tot_accts,
            "total_unique_parcelids": tot_uniq_pids,
            "linked_accounts_pct_of_total": round(linked_accts_all / tot_accts * 100.0, 2),
            "linked_accounts_pct_of_parcelids": round(linked_accts / tot_uniq_pids * 100.0, 2),
            "linked_value": linked_val,
            "total_value": tot_val,
            "linked_value_pct": round(linked_val / tot_val * 100.0, 2),
            "by_match_method": dict(collections.Counter(f["properties"].get("tax_roll_match") for f in feats)),
        },
        "area_reconciliation_unclipped": {
            "n": int(len(ratios_arr)),
            "median_ratio": round(float(np.median(ratios_arr)), 3) if len(ratios_arr) else None,
            "median_abs_pct_err": round(float(np.median(errs_arr)), 1) if len(errs_arr) else None,
            "pct_within_25": round(float((errs_arr <= 25).mean() * 100), 1) if len(errs_arr) else None,
        },
    }

    out = os.path.join(C.QA_DIR, "validation_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
