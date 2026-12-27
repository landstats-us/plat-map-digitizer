"""Stage 8: validate the digitized Newfield parcel fabric.

  A. AREA RECONCILIATION - digitized parcel area (map-scale planar feet) vs the
     acreage printed on the plat. Independent of georeferencing; the strongest
     correctness signal for vectorization + scale.
  B. OVERLAPS - the fabric should be near-disjoint (parcels disjoint per sheet by
     construction; cross-sheet copies removed by Voronoi de-dup). Quantify residual.
  C. CONTAINMENT - parcel area fraction inside the cousub town boundary.
  D. COVERAGE - union of parcels vs town land area.
All real-world AREAS are GEODESIC (GRS80 ellipsoid), never a flat projection.

Outputs: qa/newfield/validation_report.json, output/newfield/area_reconciliation.csv
"""
from __future__ import annotations
import json, os, csv
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def load():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    geoms, props = [], []
    invalid = multipart = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1; g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            multipart += 1
        if not g.is_empty:
            geoms.append(g); props.append(f["properties"])
    return geoms, props, invalid, multipart


def area_reconciliation(props):
    rows = []
    for p in props:
        lab = p.get("acreage_label")
        if not lab:
            continue
        lab = float(lab)
        dig = float(p["area_acres_scale"])    # full-parcel map-scale area (untrimmed/unclipped)
        if lab > 0:
            rows.append({"id": p["id"], "sheet": p["sheet"], "lot_id": p.get("lot_id"),
                         "labeled_ac": lab, "digitized_ac": round(dig, 3),
                         "ratio": round(dig / lab, 3),
                         "abs_pct_err": round(abs(dig - lab) / lab * 100, 1)})
    if not rows:
        return {"n": 0}
    with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    r = np.array([x["ratio"] for x in rows]); e = np.array([x["abs_pct_err"] for x in rows])
    return {"n": len(rows), "median_ratio": round(float(np.median(r)), 3),
            "mean_ratio": round(float(np.mean(r)), 3),
            "median_abs_pct_err": round(float(np.median(e)), 1),
            "within_10pct": int((e <= 10).sum()), "within_25pct": int((e <= 25).sum()),
            "pct_within_25": round(float((e <= 25).mean() * 100), 1)}


def overlaps(geoms):
    """Report real overlaps (>1 m2 and >50 m2) and ALL areal overlaps including
    sub-millimetre GEOS float-snap slivers."""
    tree = STRtree(geoms)
    pairs_50 = 0; ov50_m2 = 0.0
    pairs_1 = 0; ov1_m2 = 0.0
    sliver_pairs = 0; sliver_m2 = 0.0; worst = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if inter.is_empty:
                continue
            a = G.geodesic_area_m2(inter)
            if a <= 0:
                continue
            sliver_pairs += 1; sliver_m2 += a; worst = max(worst, a)
            if a > 1.0:
                ov1_m2 += a; pairs_1 += 1
            if a > 50:
                ov50_m2 += a; pairs_50 += 1
    return {
        "overlapping_pairs": pairs_50,
        "overlap_acres": round(ov50_m2 * G.ACRES_PER_M2, 2),
        "overlaps_gt_1m2": pairs_1,
        "overlaps_gt_1m2_m2_total": round(ov1_m2, 2),
        "any_overlap_pairs": sliver_pairs,
        "any_overlap_m2_total": round(sliver_m2, 2),
        "any_overlap_m2_max": round(worst, 2),
    }


def georeferenced(geoms):
    cou = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou)
    aland_acres = C.ALAND_M2 * G.ACRES_PER_M2
    inside = total = 0.0; mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g); total += a
        ina = G.geodesic_area_m2(g.intersection(cou)); inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    clipped = unary_union([g.intersection(cou) for g in geoms])
    clip_m2 = G.geodesic_area_m2(clipped)
    dig_acres = clip_m2 * G.ACRES_PER_M2
    return {"n_features": len(geoms), "area_method": "geodesic (GRS80 ellipsoid)",
            "containment_pct_inside_cousub": round(inside / total * 100, 2),
            "parcels_mostly_outside": mostly_out,
            "town_coverage_pct": round(clip_m2 / cou_m2 * 100, 1),
            "acres_vs_aland_pct": round(dig_acres / aland_acres * 100, 2),
            "cousub_aland_acres": round(aland_acres, 1),
            "cousub_geodesic_m2": round(cou_m2, 2),
            "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
            "cousub_ALAND_plus_AWATER_m2": C.ALAND_M2 + C.AWATER_M2,
            "digitized_in_town_acres": round(dig_acres, 1)}


def main():
    geoms, props, invalid, multipart = load()
    fit = json.load(open(os.path.join(C.GEOREF_DIR, "index.json")))["fit"]
    report = {"global_fit": fit, "validity": {"invalid_repaired": invalid, "multipart": multipart},
              "n_parcels": len(geoms)}
    print("A. Area reconciliation..."); report["area_reconciliation"] = area_reconciliation(props)
    print("  ", report["area_reconciliation"])
    print("B. Overlaps..."); report["overlaps"] = overlaps(geoms); print("  ", report["overlaps"])
    print("C-D. Containment / coverage..."); report["georeferenced"] = georeferenced(geoms)
    print("  ", report["georeferenced"])
    roll_path = os.path.join(C.DATA_DIR, "tax_roll", "tax_roll_2026.json")
    if os.path.exists(roll_path):
        roll = json.load(open(roll_path))
        tot_roll_accts = roll["summary"]["n_accounts"]
        tot_roll_val = roll["summary"]["expected_final_totals"]["total"]
        linked_accts = len({p["tax_account"] for p in props if p.get("tax_account") is not None})
        linked_rows = sum(1 for p in props if p.get("tax_account") is not None)
        linked_val = sum(int(p.get("total_value") or 0) for p in props if p.get("tax_account") is not None)
        pids = [p["parcelid"] for p in props if p.get("parcelid")]
        report["tax_roll_join"] = {
            "tax_year": roll["summary"]["tax_year"],
            "reconciled": roll["summary"]["reconciled"],
            "roll_accounts": tot_roll_accts,
            "roll_total_value": tot_roll_val,
            "linked_parcel_rows": linked_rows,
            "linked_distinct_accounts": linked_accts,
            "linked_accounts_pct": round(linked_accts / tot_roll_accts * 100, 2) if tot_roll_accts else 0.0,
            "linked_value": linked_val,
            "linked_value_pct": round(linked_val / tot_roll_val * 100, 2) if tot_roll_val else 0.0,
            "with_parcelid": len(pids),
            "distinct_parcelid": len(set(pids)),
            "duplicate_parcelid_rows": len(pids) - len(set(pids)),
        }
        print("E. Tax roll join...", report["tax_roll_join"])
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/newfield/validation_report.json + output/newfield/area_reconciliation.csv")
    return report


if __name__ == "__main__":
    main()
