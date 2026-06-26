"""Stage 8: validate the digitized Livermore parcel fabric.

  A. AREA RECONCILIATION - digitized parcel area (map scale) vs the acreage printed on
     the plat (where OCR'd). Independent of georeferencing; validates vectorize + scale.
  B. OVERLAPS - the partitioned fabric must be near-disjoint. Quantify.
  C. CONTAINMENT - fraction of parcel area inside the cousub (target >= 99%).
  D. COVERAGE   - union of parcels / town area (target >= 90%). Reported against BOTH
     the full cousub and the land-only area (cousub - in-town water), since open water
     is not parcelled.
  E. VALIDITY   - invalid / multipart counts.
All real-world AREAS are geodesic (GRS80 ellipsoid), never planar.

Outputs: qa/livermore/validation_report.json, output/livermore/area_reconciliation.csv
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
        lab = float(lab); dig = float(p.get("area_acres_scale") or p["area_acres_geom"])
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
    tree = STRtree(geoms); pairs = 0; ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if inter.is_empty:
                continue
            a = G.geodesic_area_m2(inter)
            if a > 25:
                ov_m2 += a; pairs += 1
    return {"overlapping_pairs": pairs, "overlap_acres": round(ov_m2 * G.ACRES_PER_M2, 2)}


def georeferenced(geoms):
    cou = G.load_cousub_geo(); cou_m2 = G.geodesic_area_m2(cou)
    water = G.load_water_utm()
    water_m2 = G.geodesic_area_m2(G.to_geo(water)) if not water.is_empty else 0.0
    land_m2 = cou_m2 - water_m2
    inside = total = 0.0; mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g); total += a
        ina = G.geodesic_area_m2(g.intersection(cou)); inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    clipped = unary_union([g.intersection(cou) for g in geoms])
    clip_m2 = G.geodesic_area_m2(clipped)
    return {"n_features": len(geoms), "area_method": "geodesic (GRS80 ellipsoid)",
            "containment_pct_inside_cousub": round(inside / total * 100, 2) if total else 0,
            "parcels_mostly_outside": mostly_out,
            "town_coverage_pct_of_cousub": round(clip_m2 / cou_m2 * 100, 1),
            "town_coverage_pct_of_land": round(clip_m2 / land_m2 * 100, 1) if land_m2 else 0,
            "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
            "in_town_water_acres": round(water_m2 * G.ACRES_PER_M2, 1),
            "land_acres": round(land_m2 * G.ACRES_PER_M2, 1),
            "digitized_in_town_acres": round(clip_m2 * G.ACRES_PER_M2, 1)}


def boundary_match(geoms):
    """Req 7/8: how well do parcels follow the town line and tile without gaps.
    Reports (a) land left uncovered, (b) fraction of the LAND portion of the cousub
    perimeter within 5 m of a parcel (water-adjacent perimeter is excluded -- parcels
    correctly stop at the Androscoggin River / ponds, not the political line in them)."""
    from shapely.ops import unary_union
    cou = G.load_cousub_utm(); water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    fab = unary_union([G.to_utm(g) for g in geoms])
    gap = land.difference(fab)
    gap_ac = G.geodesic_area_m2(G.to_geo(gap)) * G.ACRES_PER_M2 if not gap.is_empty else 0.0
    bdy = cou.exterior; n = 3000
    wbuf = water.buffer(8) if not water.is_empty else None
    land_pts = on = 0
    for i in range(n):
        p = bdy.interpolate(i / n, normalized=True)
        if wbuf is not None and wbuf.contains(p):
            continue
        land_pts += 1
        if fab.distance(p) <= 5.0:
            on += 1
    return {"land_uncovered_acres": round(gap_ac, 1),
            "land_uncovered_pct": round(100 * gap_ac / (G.geodesic_area_m2(G.to_geo(land)) * G.ACRES_PER_M2), 2),
            "land_perimeter_within_5m_pct": round(100 * on / max(land_pts, 1), 1),
            "note": "water-adjacent perimeter excluded (parcels stop at water, not the line in it)"}


def main():
    geoms, props, invalid, multipart = load()
    report = {"validity": {"invalid_repaired": invalid, "multipart": multipart}}
    try:
        report["global_fit"] = json.load(open(os.path.join(C.GEOREF_DIR, "transforms.json")))
    except Exception:
        report["global_fit"] = {}
    print("A. Area reconciliation..."); report["area_reconciliation"] = area_reconciliation(props)
    print("  ", report["area_reconciliation"])
    print("B. Overlaps..."); report["overlaps"] = overlaps(geoms); print("  ", report["overlaps"])
    print("C-D. Containment / coverage..."); report["georeferenced"] = georeferenced(geoms)
    print("  ", report["georeferenced"])
    print("E. Boundary match / edge tiling..."); report["boundary_match"] = boundary_match(geoms)
    print("  ", report["boundary_match"])
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/livermore/validation_report.json + output/livermore/area_reconciliation.csv")
    return report


if __name__ == "__main__":
    main()
