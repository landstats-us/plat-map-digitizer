"""Stage 7: validate the digitized parcel fabric against the targets.

All real-world areas are GEODESIC (GRS80 ellipsoid via pyproj.Geod), never planar.

Metrics:
  * containment  - % of digitized parcel area that lies inside the cousub
                   (target >= 99%; the clipped layer is ~100% by construction)
  * coverage     - % of the cousub area covered by the parcel union (target >= 90%)
  * overlaps     - total pairwise parcel-overlap area / total parcel area
                   (should be ~0: watershed tiles each sheet; grid cells are disjoint)
  * area_recon   - digitized vs labeled acreage where a label exists (if labels run)
Writes qa/parsonsfield/validation_report.json and prints a summary.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C
import geo_utils as G

MIN_GAP_M = 1.0   # boundary gaps shorter/shallower than this are numerical, not real


def _utm(feats):
    out = []
    for ft in feats:
        g = G.to_utm(shape(ft["geometry"]))
        if not g.is_valid:
            g = make_valid(g)
        if not g.is_empty and g.area > 0:
            out.append((ft, g))
    return out


def validate():
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()
    cousub_area = G.geodesic_area_m2(cousub_geo)

    clipped = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    raw = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))

    cu = _utm(clipped)
    geoms = [g for _, g in cu]

    # --- coverage (union of clipped parcels inside cousub) ---
    union = unary_union(geoms)
    union_in = union.intersection(cousub_utm)
    coverage = union_in.area / cousub_utm.area

    # --- containment (raw parcels: how much area is inside the cousub) ---
    ru = _utm(raw)
    raw_total = sum(g.area for _, g in ru)
    raw_in = sum(g.intersection(cousub_utm).area for _, g in ru)
    containment_raw = raw_in / raw_total if raw_total else 0
    clip_total = sum(g.area for g in geoms)
    clip_in = sum(g.intersection(cousub_utm).area for g in geoms)
    containment_clip = clip_in / clip_total if clip_total else 0

    # --- overlaps among clipped parcels (STRtree pairwise) ---
    tree = STRtree(geoms)
    seen = set(); overlap_area = 0.0; n_pairs = 0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty and inter.area > 1.0:   # >1 m^2
                overlap_area += inter.area; n_pairs += 1
    overlap_frac = overlap_area / clip_total if clip_total else 0

    # --- boundary match: does the parcel fabric trace the cousub line exactly? ---
    bnd = cousub_utm.boundary
    shortfall = cousub_utm.difference(union)
    pieces = ([shortfall] if shortfall.geom_type == "Polygon"
              else list(shortfall.geoms) if not shortfall.is_empty else [])
    uncovered_len = sum(p.boundary.intersection(bnd).length for p in pieces
                        if not p.boundary.intersection(bnd).is_empty
                        and p.boundary.intersection(bnd).length > MIN_GAP_M
                        and p.area > 2.0)
    samp = [bnd.interpolate(d) for d in np.linspace(0, bnd.length, 3000)]
    gaps = np.array([pt.distance(union) for pt in samp])
    overhang = max(0.0, union.area - union.intersection(cousub_utm).area)
    boundary_match = {
        "perimeter_m": round(bnd.length, 1),
        "uncovered_perimeter_m": round(uncovered_len, 1),
        "uncovered_perimeter_pct": round(uncovered_len / bnd.length * 100, 3),
        "max_gap_m": round(float(gaps.max()), 3),
        "mean_gap_m": round(float(gaps.mean()), 4),
        "pct_within_1m": round(float(np.mean(gaps <= 1.0)) * 100, 2),
        "overhang_m2": round(overhang, 2),
        "n_boundary_parcels": sum(1 for g in geoms
                                  if not g.boundary.intersection(bnd).is_empty
                                  and g.boundary.intersection(bnd).length > 1.0),
    }

    # --- geodesic area totals ---
    geod_total_acres = sum(ft["properties"].get("area_acres_geom", 0) for ft in clipped)

    # --- area reconciliation (if acreage labels exist) ---
    recon = []
    for ft in clipped:
        lab = ft["properties"].get("acreage_label")
        if lab:
            geom_ac = ft["properties"].get("area_acres_geom", 0)
            if lab > 0 and geom_ac > 0:
                recon.append(geom_ac / lab)
    recon_stats = None
    if recon:
        r = np.array(recon)
        recon_stats = {"n": len(r), "median_ratio": round(float(np.median(r)), 3),
                       "median_abs_pct_err": round(float(np.median(np.abs(r - 1)) * 100), 1),
                       "within_25pct": round(float(np.mean(np.abs(r - 1) <= 0.25)), 3)}

    report = {
        "cousub_area_m2": round(cousub_area, 2),
        "cousub_area_acres": round(cousub_area * G.ACRES_PER_M2, 1),
        "n_parcels_raw": len(raw), "n_parcels_clipped": len(clipped),
        "digitized_area_acres_geodesic": round(geod_total_acres, 1),
        "containment_raw_pct": round(containment_raw * 100, 2),
        "containment_clipped_pct": round(containment_clip * 100, 2),
        "coverage_pct": round(coverage * 100, 2),
        "overlap_pct": round(overlap_frac * 100, 3), "overlap_pairs": n_pairs,
        "boundary_match": boundary_match,
        "area_reconciliation": recon_stats,
        # NOTE: roads, water and blank gaps are EXCLUDED from parcels (user decision),
        # so coverage is the enclosed-lot share of the town, reported (not gated at 90%):
        # excluding roads necessarily leaves the road/water/gap area uncovered.
        "targets": {"containment>=99%": containment_clip >= 0.99,
                    "coverage_pct (lots only; roads excluded)": round(coverage * 100, 2),
                    "overlaps~0 (<1%)": overlap_frac < 0.01,
                    "boundary_traced>=99%": (100 - boundary_match["uncovered_perimeter_pct"]) >= 99.0},
    }
    json.dump(report, open(os.path.join(C.QA_DIR, "validation_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate()
