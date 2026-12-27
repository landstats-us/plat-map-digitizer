"""Stage 8: validate the digitized and tax-roll-joined Leeds parcel fabric.
All real-world areas are GEODESIC (GRS80 ellipsoid) or exact geography m^2.

Checks:
  - validity (invalid_geoms, multipart)
  - overlaps > 1 m^2 (exact UTM intersection area)
  - containment inside TIGER cousub (target >= 99%)
  - coverage of TIGER ALAND (acres_vs_aland_pct) & full cousub
  - duplicate parcelids (noting partial splits vs distinct lots)
  - tax-roll linkage (accounts linked, value linked, % of roll)
  - georeferencing fit stats (median chamfer distance & hit@30m)

Output: qa/leeds/validation_report.json
"""
from __future__ import annotations
import json, os
from collections import Counter
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def load(path):
    feats = G.read_geojsonl(path)
    geoms_utm, geoms_geo, props = [], [], []
    invalid = multipart = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1
        if g.geom_type == "MultiPolygon":
            multipart += 1
        if not g.is_empty:
            geoms_geo.append(g)
            geoms_utm.append(G.to_utm(g if g.is_valid else g.buffer(0)))
            props.append(f["properties"])
    return geoms_utm, geoms_geo, props, invalid, multipart


def overlaps_gt_1m2(geoms_utm):
    tree = STRtree(geoms_utm)
    pairs = 0
    ov_m2 = 0.0
    max_ov = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms_utm[j])
            if inter.is_empty or inter.geom_type not in ("Polygon", "MultiPolygon", "GeometryCollection"):
                continue
            a = inter.area
            if a > 1.0:
                ov_m2 += a
                pairs += 1
                if a > max_ov:
                    max_ov = a
    return {
        "overlapping_pairs_gt_1m2": pairs,
        "overlap_m2": round(ov_m2, 2),
        "overlap_acres": round(ov_m2 * G.ACRES_PER_M2, 4),
        "max_overlap_m2": round(max_ov, 2),
    }


def containment_coverage(geoms_utm, geoms_geo):
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    cou_g = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou_g)
    land_m2 = C.ALAND_M2
    inside = total = 0.0
    mostly_out = 0
    for g in geoms_utm:
        a = g.area
        total += a
        ina = g.intersection(cou).area
        inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    union_utm = unary_union(geoms_utm)
    union_in = union_utm.intersection(cou)
    sum_geod_ac = sum(G.geodesic_area_acres(g) for g in geoms_geo)
    aland_ac = land_m2 * G.ACRES_PER_M2
    return {
        "n_features": len(geoms_utm),
        "area_method": "geodesic (GRS80 ellipsoid)",
        "containment_pct_inside_cousub": round(inside / total * 100, 3) if total else 0.0,
        "parcels_mostly_outside": mostly_out,
        "acres_sum_geodesic": round(sum_geod_ac, 1),
        "acres_vs_aland_pct": round(sum_geod_ac / aland_ac * 100, 2),
        "coverage_pct_of_land": round(union_in.area / land.area * 100, 2),
        "coverage_pct_of_cousub": round(union_in.area / cou.area * 100, 2),
        "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
        "land_ALAND_acres": round(aland_ac, 1),
        "water_AWATER_acres": round(C.AWATER_M2 * G.ACRES_PER_M2, 1),
        "digitized_in_town_acres": round(union_in.area * G.ACRES_PER_M2, 1),
    }


def main():
    joined_path = os.path.join(C.OUTPUT_DIR, "parcels_joined.geojsonl")
    path = joined_path if os.path.exists(joined_path) else os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    geoms_utm, geoms_geo, props, invalid, multipart = load(path)
    by_sheet = Counter(p.get("source_sheet") or str(p.get("sheet", "")) for p in props)
    pids = [p["parcelid"] for p in props if p.get("parcelid")]
    pid_counts = Counter(pids)
    dup_pids = {k: v for k, v in pid_counts.items() if v > 1}
    n_linked_polys = sum(1 for p in props if p.get("tax_roll_match") and p["tax_roll_match"] != "unmatched")
    match_types = Counter(p.get("tax_roll_match") or "unmatched" for p in props)

    roll_stats = {}
    if os.path.exists(C.TAX_ROLL_JSON):
        roll = json.load(open(C.TAX_ROLL_JSON))
        rec_tot = roll["reconciliation"]["parsed_totals"]["total"]
        mappable_n = roll["reconciliation"]["mappable_accounts"]
        linked_accts = set()
        linked_val = 0
        for p in props:
            if p.get("tax_account") is not None:
                linked_accts.add(int(p["tax_account"]))
                if not p.get("is_partial"):
                    linked_val += int(p.get("total_value") or 0)
            for sa in (p.get("secondary_accounts") or []):
                if sa.get("tax_account") is not None:
                    linked_accts.add(int(sa["tax_account"]))
                    linked_val += int(sa.get("total_value") or 0)
        # Recompute linked_val strictly by summing roll total_value for linked_accts
        by_acct = {int(r["tax_account"]): r for r in roll["records"]}
        linked_val_exact = sum(int(by_acct[a]["total_value"]) for a in linked_accts if a in by_acct)
        roll_stats = {
            "tax_year": roll["meta"]["tax_year"],
            "mil_rate": roll["meta"]["mil_rate"],
            "commitment_date": roll["meta"]["commitment_date"],
            "roll_reconciliation_exact": roll["reconciliation"]["exact_match"],
            "roll_total_accounts": roll["reconciliation"]["accounts"],
            "roll_mappable_accounts": mappable_n,
            "roll_unique_base_parcelids": roll["reconciliation"]["unique_base_parcelids"],
            "roll_total_value": rec_tot,
            "linked_accounts": len(linked_accts),
            "linked_accounts_pct_of_mappable": round(len(linked_accts) / mappable_n * 100, 2) if mappable_n else 0.0,
            "linked_accounts_pct_of_total": round(len(linked_accts) / roll["reconciliation"]["accounts"] * 100, 2),
            "linked_value": linked_val_exact,
            "linked_value_pct": round(linked_val_exact / rec_tot * 100, 2) if rec_tot else 0.0,
            "linked_polygons": n_linked_polys,
            "match_types": dict(match_types),
        }

    fit = json.load(open(os.path.join(C.GEOREF_DIR, "fit.json"))) if os.path.exists(os.path.join(C.GEOREF_DIR, "fit.json")) else {}
    report = {
        "source": {
            "maps_url": C.SOURCE_PAGE_URL,
            "maps_vintage": "2026-08-17 (uploaded 2026-09-29, 15 sheets; Map 15 is 1\"=200' inset of Map 12)",
            "tax_roll_url": C.TAX_ROLL_URL,
            "tax_roll_vintage": "2027 Real Estate Tax Commitment Book (08/20/2026, mil rate 12.700)",
        },
        "validity": {
            "n_parcels": len(geoms_utm),
            "invalid_geoms": invalid,
            "multipart": multipart,
            "with_parcelid": len(pids),
            "unique_parcelids": len(pid_counts),
            "duplicate_parcelids": len(dup_pids),
            "duplicate_parcelids_sample": sorted(dup_pids.items(), key=lambda x: -x[1])[:15],
            "by_sheet": dict(sorted(by_sheet.items(), key=lambda kv: int(kv[0].lstrip("M")) if kv[0].lstrip("M").isdigit() else 99)),
        },
        "overlaps": overlaps_gt_1m2(geoms_utm),
        "containment_coverage": containment_coverage(geoms_utm, geoms_geo),
        "tax_roll_link": roll_stats,
        "georef": {
            "method": fit.get("method"),
            "median_chamfer_m": fit.get("median_chamfer_m"),
            "mean_chamfer_m": fit.get("mean_chamfer_m"),
            "mean_hit_30m_pct": fit.get("mean_hit_30m_pct"),
            "theta_deg": fit.get("theta_deg"),
            "scale_ft_per_in": fit.get("scale_ft_per_in"),
        },
    }
    out_path = os.path.join(C.QA_DIR, "validation_report.json")
    json.dump(report, open(out_path, "w"), indent=2)
    print(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
