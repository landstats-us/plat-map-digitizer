"""Generate final QA visualization, validation_report.json, and viewer update.

Renders qa/farmingdale/final_parcels_vs_tiger.png using matplotlib
PathPatch + Path([exterior, *interiors]) so interior holes render accurately.
"""
from __future__ import annotations

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

import config as C
import geo_utils as G

PARCELS_JSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
JOIN_SUMMARY = os.path.join(C.WORK_DIR, "join_summary.json")
ROLL_JSON = os.path.join(C.DATA_DIR, "roll", "commitment_2027.json")
OUT_PNG = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
OUT_REPORT = os.path.join(C.QA_DIR, "validation_report.json")


def _geom_to_paths(geom) -> list[MplPath]:
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    paths = []
    for p in polys:
        verts = []
        codes = []
        ext = list(p.exterior.coords)
        verts.extend(ext)
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(ext) - 2) + [MplPath.CLOSEPOLY])
        for ring in p.interiors:
            rc = list(ring.coords)
            verts.extend(rc)
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(rc) - 2) + [MplPath.CLOSEPOLY])
        paths.append(MplPath(verts, codes))
    return paths


def main():
    feats = G.read_geojsonl(PARCELS_JSONL)
    join_sum = json.load(open(JOIN_SUMMARY))
    roll = json.load(open(ROLL_JSON))
    cou = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou)

    geoms = []
    invalid = 0
    multipart = 0
    n_holes = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1
            g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            if len(g.geoms) > 1:
                multipart += 1
            for p in g.geoms:
                n_holes += len(p.interiors)
        elif g.geom_type == "Polygon":
            n_holes += len(g.interiors)
        geoms.append(g)

    # Exact geodesic overlaps > 1 m2
    tree = STRtree(geoms)
    ov_pairs = 0
    ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if inter.is_empty:
                continue
            a = G.geodesic_area_m2(inter)
            if a > 1.0:
                ov_pairs += 1
                ov_m2 += a

    # Containment & coverage
    inside_m2 = 0.0
    total_m2 = 0.0
    mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g)
        total_m2 += a
        ina = G.geodesic_area_m2(g.intersection(cou))
        inside_m2 += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    clipped_u = unary_union([g.intersection(cou) for g in geoms])
    clip_m2 = G.geodesic_area_m2(clipped_u)
    aland_acres = C.ALAND_M2 * G.ACRES_PER_M2
    dig_acres = total_m2 * G.ACRES_PER_M2

    # Check duplicate parcelids
    pids = [f["properties"]["parcelid"] for f in feats]
    dup_pids = len(pids) - len(set(pids))

    # Render QA plot (EPSG:26984 for true proportions)
    cou_spw = G.load_cousub_work()
    fig, ax = plt.subplots(figsize=(14, 9.5))
    cx, cy = cou_spw.exterior.xy
    ax.plot(cx, cy, color="#cc0000", lw=1.8, zorder=10, label="TIGER cousub (2301124670)")

    for ft, g in zip(feats, geoms):
        g_spw = G.to_utm(g)
        p = ft["properties"]
        matched = p["tax_account"] is not None
        fc = "#2ca02c" if matched else "#f2a900"
        ec = "#113311" if matched else "#7a4f00"
        for mp in _geom_to_paths(g_spw):
            ax.add_patch(PathPatch(mp, facecolor=fc, edgecolor=ec, lw=0.25, alpha=0.68, zorder=3))

    ax.set_aspect("equal")
    ax.set_title(
        f"Farmingdale, ME (April 2026 maps + FY26/27 roll): {len(feats)} parcels | "
        f"{join_sum['linked_parcels']} linked ({join_sum['linked_value_pct']}% value) | "
        f"{dig_acres / aland_acres * 100:.1f}% vs ALAND | {ov_pairs} overlaps > 1 m²",
        fontsize=11.5, fontweight="bold",
    )
    ax.legend(
        handles=[
            Patch(facecolor="#2ca02c", edgecolor="#113311", alpha=0.68, label=f"Linked to FY26/27 roll ({join_sum['linked_parcels']})"),
            Patch(facecolor="#f2a900", edgecolor="#7a4f00", alpha=0.68, label=f"Unmatched geometry ({len(feats) - join_sum['linked_parcels']})"),
            plt.Line2D([0], [0], color="#cc0000", lw=1.8, label="TIGER cousub boundary"),
        ],
        loc="lower left", fontsize=9.5, framealpha=0.92,
    )
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.2, lw=0.5)
    plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "maps_source": C.MAPS_PAGE_URL,
        "maps_vintage": "April 1, 2026",
        "roll_source": C.TAX_ROLL_URL,
        "roll_vintage": "FY2026/2027 (committed 2026-08-05, mil rate 11.500, 2026 revaluation)",
        "roll_reconciliation": {
            "pages": roll["pages"],
            "page_mismatches": roll["page_mismatches"],
            "totals": roll["totals"],
            "expected_final_totals": roll["expected_final_totals"],
            "reconciled": roll["reconciled"],
        },
        "global_fit": {
            "method": "Index vector template match (all 33 sheets) + TIGER road similarity fit",
            "rotation_deg": -13.020,
            "scale_ft_per_idx_pt": 30.5685,
            "vp_scale_ft_per_idx_pt": C.FT_PER_PT_INDEX,
            "road_median_resid_m": 9.3,
        },
        "validity": {
            "invalid_geoms": invalid,
            "multipart_gt1": multipart,
            "interior_holes": n_holes,
            "duplicate_parcelids": dup_pids,
        },
        "overlaps": {
            "overlaps_gt_1m2": ov_pairs,
            "overlap_m2": round(ov_m2, 2),
            "overlap_acres": round(ov_m2 * G.ACRES_PER_M2, 4),
        },
        "georeferenced": {
            "n_features": len(feats),
            "area_method": "geodesic (GRS80 ellipsoid)",
            "containment_pct_inside_cousub": round(inside_m2 / total_m2 * 100, 2),
            "parcels_mostly_outside": mostly_out,
            "cousub_geodesic_m2": round(cou_m2, 2),
            "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
            "cousub_aland_acres": round(aland_acres, 1),
            "cousub_ALAND_plus_AWATER_m2": C.ALAND_M2 + C.AWATER_M2,
            "digitized_total_acres": round(dig_acres, 1),
            "digitized_in_town_acres": round(clip_m2 * G.ACRES_PER_M2, 1),
            "acres_vs_aland_pct": round(dig_acres / aland_acres * 100, 1),
            "town_coverage_pct": round(clip_m2 / cou_m2 * 100, 1),
        },
        "join": join_sum,
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    # Refresh thinned viewer GeoJSONL and boundary
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"), ndigits=6)
    shutil.copy(C.COUSUB_GEO, os.path.join(C.OUTPUT_DIR, "farmingdale_boundary.geojson"))
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_REPORT}")
    print(json.dumps(report["georeferenced"], indent=2))
    print(json.dumps(report["overlaps"], indent=2))
    print(json.dumps(report["validity"], indent=2))


if __name__ == "__main__":
    main()
