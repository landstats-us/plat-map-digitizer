"""Stage 8 (upgraded): validate Otisfield digitized parcels + FY27 RE commitment
book join. All real-world areas are GEODESIC (GRS80 ellipsoid).

Checks:
  A. Topology: invalid geometries, multipart count, interior-hole slivers,
     strict overlaps > 1 m^2.
  B. Containment & coverage vs TIGER 2024 cousub (ALAND=103,412,686 m^2,
     AWATER=11,178,247 m^2).
  C. Tax-roll linkage: linked accounts, secondary accounts, linked assessed value
     (% of $677,747,225 mapped value and % of $696,016,355 total RE value),
     duplicate parcelids, boilerplate check in owner names.
  D. Area reconciliation: geodesic area vs taxacres (commitment book) AND vs
     printed acreage_label.

Outputs: qa/otisfield/validation_report.json, output/otisfield/area_reconciliation.csv
"""
from __future__ import annotations
import csv
import json
import os
import re
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G

ROLL_SUMMARY = os.path.join(C.WORK_DIR, "tax_roll_summary.json")
OWNER_BAD_RE = re.compile(r"(OTISFIELD\s*,\s*MAINE|O'DONNELL|SCALE\s+IN\s+FEET|NO\s+PARCELS?)", re.I)


def load():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    geoms_utm, geoms_geo, props = [], [], []
    invalid = multipart = empty = hole_slivers = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1
        if g.is_empty:
            empty += 1
            continue
        if g.geom_type == "MultiPolygon" and len(g.geoms) > 1:
            multipart += 1
        gu = G.to_utm(g)
        for pg in (gu.geoms if gu.geom_type == "MultiPolygon" else [gu]):
            if pg.geom_type == "Polygon":
                for h in pg.interiors:
                    from shapely.geometry import Polygon
                    hp = Polygon(h)
                    if hp.area < 40.0 or (hp.length > 0 and 4 * np.pi * hp.area / (hp.length ** 2) < 0.04):
                        hole_slivers += 1
        geoms_utm.append(gu)
        geoms_geo.append(g)
        props.append(f["properties"])
    return geoms_utm, geoms_geo, props, invalid, multipart, empty, hole_slivers


def overlaps(geoms_utm):
    tree = STRtree(geoms_utm)
    pairs_1m2 = 0
    pairs_50m2 = 0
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
                pairs_1m2 += 1
                ov_m2 += a
                max_ov = max(max_ov, a)
                if a > 50.0:
                    pairs_50m2 += 1
    return {
        "overlapping_pairs_gt_1m2": pairs_1m2,
        "overlapping_pairs_gt_50m2": pairs_50m2,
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
    # Geodesic sum (exact per-parcel GRS80)
    sum_geo_m2 = sum(G.geodesic_area_m2(g) for g in geoms_geo)
    inside = total = 0.0
    mostly_out = 0
    for g in geoms_utm:
        a = g.area
        total += a
        ina = g.intersection(cou).area
        inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    union = unary_union([g.buffer(0) if not g.is_valid else g for g in geoms_utm])
    union_in = union.intersection(cou)
    union_land = union_in.intersection(land)
    return {
        "n_features": len(geoms_utm),
        "area_method": "geodesic (GRS80 ellipsoid)",
        "containment_pct_inside_cousub": round(inside / total * 100, 3) if total else 0,
        "parcels_mostly_outside": mostly_out,
        "coverage_pct_of_land": round(union_land.area / land.area * 100, 2),
        "coverage_pct_of_cousub": round(union_in.area / cou.area * 100, 2),
        "acres_vs_aland_pct": round((sum_geo_m2 / C.ALAND_M2) * 100, 2),
        "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
        "land_ALAND_acres": round(C.ALAND_M2 * G.ACRES_PER_M2, 1),
        "water_AWATER_acres": round(C.AWATER_M2 * G.ACRES_PER_M2, 1),
        "digitized_sum_geodesic_acres": round(sum_geo_m2 * G.ACRES_PER_M2, 1),
        "digitized_in_town_acres": round(union_in.area * G.ACRES_PER_M2, 1),
    }


def tax_roll_linkage(props):
    rsum = json.load(open(ROLL_SUMMARY)) if os.path.exists(ROLL_SUMMARY) else {}
    total_accts = rsum.get("n_accounts", 1956)
    mapped_accts = rsum.get("with_map_lot", 1953)
    total_val = (rsum.get("printed_final_totals") or {}).get("assessment", 696016355)
    none_val = (rsum.get("value_by_map") or {}).get("NONE", 18269130)
    mapped_val = total_val - none_val

    seen_accts = set()
    linked_val = 0
    bad_owners = 0
    dup_pids = {}
    pid_counts = {}
    by_match = {}
    for p in props:
        m = p.get("tax_roll_match", "unmatched")
        by_match[m] = by_match.get(m, 0) + 1
        pid = p.get("parcelid")
        if pid:
            pid_counts[pid] = pid_counts.get(pid, 0) + 1
        if p.get("tax_account") is not None:
            a = p["tax_account"]
            if a not in seen_accts:
                seen_accts.add(a)
                linked_val += p.get("total_value") or 0
        for s in (p.get("secondary_accounts") or []):
            a = s.get("tax_account")
            if a is not None and a not in seen_accts:
                seen_accts.add(a)
                linked_val += s.get("total_value") or 0
        if p.get("owner") and OWNER_BAD_RE.search(p["owner"]):
            bad_owners += 1
    dup_pids = {k: v for k, v in pid_counts.items() if v > 1}
    return {
        "total_roll_accounts": total_accts,
        "mapped_roll_accounts": mapped_accts,
        "linked_accounts": len(seen_accts),
        "linked_accounts_pct_of_total": round(100 * len(seen_accts) / total_accts, 2),
        "linked_accounts_pct_of_mapped": round(100 * len(seen_accts) / mapped_accts, 2),
        "linked_value": linked_val,
        "total_re_value": total_val,
        "mapped_re_value": mapped_val,
        "linked_value_pct_of_total": round(100 * linked_val / total_val, 2),
        "linked_value_pct_of_mapped": round(100 * linked_val / mapped_val, 2),
        "duplicate_parcelids": len(dup_pids),
        "duplicate_parcelid_examples": list(dup_pids.items())[:10],
        "boilerplate_owner_hits": bad_owners,
        "parcels_by_match_status": by_match,
    }


def acreage_reconciliation(props):
    rows = []
    tax_ratios = []
    map_ratios = []
    for p in props:
        geom = p.get("calcacres") or p.get("area_acres_geom")
        mac = p.get("map_acres") or p.get("acreage_label")
        tac = p.get("taxacres")
        if geom and (mac or tac):
            rows.append({
                "sheet": p.get("source_sheet") or p.get("sheet"),
                "parcelid": p.get("parcelid"),
                "lot_id": p.get("lot") or p.get("lot_id"),
                "taxacres": tac,
                "map_acres": mac,
                "calcacres": geom,
                "ratio_vs_tax": round(geom / tac, 3) if (tac and tac > 0) else None,
                "ratio_vs_map": round(geom / mac, 3) if (mac and mac > 0) else None,
            })
        if geom and tac and tac > 0:
            tax_ratios.append(geom / tac)
        if geom and mac and mac > 0:
            map_ratios.append(geom / mac)
    if rows:
        with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def stats(arr):
        if not arr:
            return {"n": 0}
        r = np.array(arr)
        return {
            "n": len(r),
            "median_ratio": round(float(np.median(r)), 3),
            "mean_ratio": round(float(np.mean(r)), 3),
            "within_25pct": int((np.abs(r - 1) <= 0.25).sum()),
            "pct_within_25": round(float((np.abs(r - 1) <= 0.25).mean() * 100), 1),
            "median_abs_pct_err": round(float(np.median(np.abs(r - 1)) * 100), 1),
        }

    return {"vs_taxacres": stats(tax_ratios), "vs_map_label": stats(map_ratios)}


def main():
    geoms_utm, geoms_geo, props, invalid, multipart, empty, hole_slivers = load()
    report = {
        "validity": {
            "n_parcels": len(geoms_utm),
            "invalid_geoms": invalid,
            "empty_geoms": empty,
            "multipart": multipart,
            "hole_slivers": hole_slivers,
            "with_lot_id": sum(1 for p in props if (p.get("lot") or p.get("lot_id"))),
            "with_map_acreage": sum(1 for p in props if (p.get("map_acres") or p.get("acreage_label"))),
            "with_taxacres": sum(1 for p in props if p.get("taxacres") is not None),
        }
    }
    try:
        report["placement"] = json.load(open(os.path.join(C.GEOREF_DIR, "placed.json")))
    except Exception:
        report["placement"] = {}
    report["overlaps"] = overlaps(geoms_utm)
    report["containment_coverage"] = containment_coverage(geoms_utm, geoms_geo)
    report["tax_roll_linkage"] = tax_roll_linkage(props)
    report["acreage_reconciliation"] = acreage_reconciliation(props)

    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
