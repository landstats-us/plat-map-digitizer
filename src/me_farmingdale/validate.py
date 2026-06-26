"""Stage 4: validate the digitized Farmingdale parcel fabric.

  A. PARCEL CAPTURE - fraction of OCR'd lot-number labels that fall inside a digitized
     parcel. This is the "coverage of the parcels" metric: of the parcels drawn on the
     plats (each carries a lot number), how many did we capture? Target >= 90%.
  B. OVERLAPS - the fabric is disjoint by construction (painter's-algorithm); quantify
     any residual.
  C. CONTAINMENT - parcel area fraction inside the cousub (clipped, so ~100%). Target >= 99%.
  D. TOWN COVERAGE - union of parcels vs the town land area (context; the town has large
     undeveloped/forest tracts + roads + river, so this is < the parcel-capture rate).
  E. VALIDITY - invalid / multipart counts.
All real-world AREAS are geodesic (GRS80 ellipsoid), never planar projection.

Outputs: qa/farmingdale/validation_report.json
"""
from __future__ import annotations
import json, os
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


def capture(geoms):
    """Fraction of lot-number labels that land inside a digitized parcel."""
    import georeference as GR
    fit = json.load(open(os.path.join(C.GEOREF_DIR, "transforms.json")))
    lots = GR.load_lots(GR.place_world(fit))           # (Point SP-West, lot id)
    if not lots:
        return {"n_labels": 0, "captured": 0, "capture_pct": None}
    lots_geo = [(G.to_geo(pt), lid) for pt, lid in lots]
    tree = STRtree(geoms)
    hit = 0
    for pt, lid in lots_geo:
        for j in tree.query(pt):
            if geoms[int(j)].contains(pt):
                hit += 1; break
    return {"n_labels": len(lots), "captured": hit,
            "capture_pct": round(hit / len(lots) * 100, 1)}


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
    cou = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou)
    inside = total = 0.0; mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g); total += a
        ina = G.geodesic_area_m2(g.intersection(cou)); inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    clipped = unary_union([g.intersection(cou) for g in geoms])
    clip_m2 = G.geodesic_area_m2(clipped)
    return {"n_features": len(geoms), "area_method": "geodesic (GRS80 ellipsoid)",
            "containment_pct_inside_cousub": round(inside / total * 100, 2),
            "parcels_mostly_outside": mostly_out,
            "town_coverage_pct": round(clip_m2 / cou_m2 * 100, 1),
            "cousub_geodesic_m2": round(cou_m2, 2),
            "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
            "cousub_ALAND_plus_AWATER_m2": C.ALAND_M2 + C.AWATER_M2,
            "digitized_in_town_acres": round(clip_m2 * G.ACRES_PER_M2, 1)}


def main():
    geoms, props, invalid, multipart = load()
    fit = json.load(open(os.path.join(C.GEOREF_DIR, "transforms.json")))
    report = {"global_fit": fit, "validity": {"invalid_repaired": invalid, "multipart": multipart}}
    print("A. Parcel capture (lot labels inside a parcel)...")
    report["capture"] = capture(geoms); print("  ", report["capture"])
    print("B. Overlaps...")
    report["overlaps"] = overlaps(geoms); print("  ", report["overlaps"])
    print("C-D. Containment / coverage...")
    report["georeferenced"] = georeferenced(geoms); print("  ", report["georeferenced"])
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/farmingdale/validation_report.json")
    return report


if __name__ == "__main__":
    main()
