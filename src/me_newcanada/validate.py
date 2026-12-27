"""Validate New Canada parcel output, cross-check NMGIS sample, and render QA plots."""

from __future__ import annotations

import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

from .config import (
    BOUNDARY_GEOJSON,
    COSBIDFP,
    COUNTY_GEOID,
    FINAL_PARCELS_GEOJSON,
    FINAL_PARCELS_UTM_GEOJSON,
    NMGIS_SAMPLE_26919_JSON,
    OVERLAP_TOL_M2,
    QA_DIR,
    SLIVER_HOLE_MAX_M2,
    TIGER_ACRES_REF,
    TOWN_NAME,
    VALIDATION_REPORT_JSON,
    WATERBODIES_GEOJSON,
)
from .geo_utils import area_acres, load_boundary_utm

SHEET_COLORS = {
    "1": "#f6ddb0",
    "2A": "#b6e3ff",
    "2B": "#fcf6a8",
    "2C": "#ccefb8",
    "3": "#f9bcbc",
}


def plot_poly(ax, geom, **kwargs):
    for pg in geom.geoms if hasattr(geom, "geoms") else [geom]:
        x, y = pg.exterior.xy
        ax.fill(x, y, **kwargs)
        for ring in pg.interiors:
            hx, hy = ring.xy
            ax.fill(hx, hy, facecolor="white", edgecolor=kwargs.get("edgecolor", "#333"), linewidth=0.3)


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    bnd_utm = load_boundary_utm(BOUNDARY_GEOJSON)
    fc = json.loads(FINAL_PARCELS_UTM_GEOJSON.read_text())["features"]
    wb_fc = json.loads(WATERBODIES_GEOJSON.read_text())["features"]
    water_union = unary_union([shape(f["geometry"]) for f in wb_fc]) if wb_fc else None

    geoms = [shape(f["geometry"]) for f in fc]
    props = [f["properties"] for f in fc]

    invalid_cnt = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    ids = [p["id"] for p in props]
    pids = [p["parcelid"] for p in props]
    dup_ids = len(ids) - len(set(ids))
    dup_pids = [k for k, v in Counter(pids).items() if v > 1]

    # Pairwise overlaps
    tree = STRtree(geoms)
    ov_cnt = 0
    ov_area_m2 = 0.0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            if j <= i:
                continue
            a = g.intersection(geoms[j]).area
            if a > OVERLAP_TOL_M2:
                ov_cnt += 1
                ov_area_m2 += a
                max_ov_m2 = max(max_ov_m2, a)

    # Interior-hole sliver check
    tiny_holes = []
    for i, g in enumerate(geoms):
        other_idxs = [j for j in tree.query(g) if j != i]
        other_union = unary_union([geoms[j] for j in other_idxs]) if other_idxs else None
        for pg in g.geoms if hasattr(g, "geoms") else [g]:
            for ring in pg.interiors:
                h = make_valid(Polygon(ring))
                if h.area < SLIVER_HOLE_MAX_M2:
                    has_w = water_union is not None and h.intersection(water_union).area > 0.1
                    has_p = other_union is not None and h.intersection(other_union).area > 0.1
                    if not has_w and not has_p:
                        tiny_holes.append((props[i]["parcelid"], round(h.area, 2)))

    # Coverage vs TIGER & gap accounting
    u = unary_union(geoms)
    tiger_ac = area_acres(bnd_utm)
    parcel_sum_ac = sum(p["calcacres"] for p in props)
    parcel_union_ac = area_acres(u)
    outside_ac = area_acres(u.difference(bnd_utm))
    gap = bnd_utm.difference(u)
    gap_ac = area_acres(gap)
    water_in_gap_ac = area_acres(gap.intersection(water_union)) if water_union is not None else 0.0
    road_other_gap_ac = gap_ac - water_in_gap_ac

    # Cross-check against NMGIS native EPSG:26919 TM1 sample
    sample_stats = None
    if NMGIS_SAMPLE_26919_JSON.exists():
        sample = json.loads(NMGIS_SAMPLE_26919_JSON.read_text())
        ious = []
        lot_matches = 0
        lot_total = 0
        lot_notes = []
        for sf in sample["features"]:
            ml = sf["attributes"]["Map_Lot"]
            if not ml:
                continue
            lot_total += 1
            rings = sf["geometry"]["rings"]
            sg = make_valid(Polygon(rings[0]))
            for r in rings[1:]:
                sg = sg.symmetric_difference(make_valid(Polygon(r)))
            exp = ml.replace(" ", "")
            # Match by parcelid if present (for multi-part dissolved 1-7C / 1-12), else best intersection
            best = max(zip(props, geoms), key=lambda pg: pg[1].intersection(sg).area)
            bg = best[1]
            # For dissolved multi-part lots, compute part-level IoU
            parts = list(bg.geoms) if hasattr(bg, "geoms") else [bg]
            best_part = max(parts, key=lambda pt: pt.intersection(sg).area)
            iou = best_part.intersection(sg).area / best_part.union(sg).area
            ious.append(iou)
            if best[0]["parcelid"] == exp:
                lot_matches += 1
            else:
                lot_notes.append({"sample_lot": exp, "got_parcelid": best[0]["parcelid"], "part_iou": round(iou, 4)})
        sample_stats = {
            "features_checked": lot_total,
            "exact_parcelid_matches": lot_matches,
            "median_part_iou": round(float(np.median(ious)), 5),
            "min_part_iou": round(float(min(ious)), 5),
            "differences": lot_notes,
        }

    by_map = dict(sorted(Counter(p["map"] for p in props).items()))
    by_conf = dict(sorted(Counter(p["confidence"] for p in props).items()))
    by_match = dict(sorted(Counter(p["tax_roll_match"] for p in props).items()))
    with_owner = sum(1 for p in props if p["owner"])
    with_deed = sum(1 for p in props if p["deed_ref"])

    report = {
        "town": TOWN_NAME,
        "cosbidfp": COSBIDFP,
        "county_geoid": COUNTY_GEOID,
        "parcel_count": len(props),
        "raw_tax_lot_polygons": 309,
        "counts_by_map": by_map,
        "counts_by_match": by_match,
        "counts_by_confidence": by_conf,
        "owner_populated": with_owner,
        "owner_pct": round(100.0 * with_owner / len(props), 2),
        "deed_populated": with_deed,
        "deed_pct": round(100.0 * with_deed / len(props), 2),
        "unlabeled_parcels": [p["parcelid"] for p in props if p["confidence"] == "unlabeled"],
        "invalid_or_empty": invalid_cnt,
        "duplicate_ids": dup_ids,
        "duplicate_parcelids": dup_pids,
        "overlap_pairs_gt_0_01_m2": ov_cnt,
        "overlap_total_m2": round(ov_area_m2, 4),
        "overlap_max_m2": round(max_ov_m2, 4),
        "interior_sliver_holes_lt_50_m2": tiny_holes,
        "tiger_acres_prompt_ref": TIGER_ACRES_REF,
        "tiger_acres_postgis": round(tiger_ac, 2),
        "parcel_sum_acres": round(parcel_sum_ac, 2),
        "parcel_union_acres": round(parcel_union_ac, 2),
        "parcel_coverage_pct_of_tiger": round(100.0 * parcel_union_ac / tiger_ac, 2),
        "outside_tiger_acres": round(outside_ac, 4),
        "gap_total_acres": round(gap_ac, 2),
        "gap_waterbody_acres": round(water_in_gap_ac, 2),
        "gap_road_row_other_acres": round(road_other_gap_ac, 2),
        "nmgis_tm1_sample_crosscheck": sample_stats,
        "pass": (
            invalid_cnt == 0
            and dup_ids == 0
            and len(dup_pids) == 0
            and ov_cnt == 0
            and len(tiny_holes) == 0
            and outside_ac < 0.01
        ),
    }
    VALIDATION_REPORT_JSON.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # --- Plot 1: final_parcels_vs_tiger.png ---
    fig, ax = plt.subplots(figsize=(11, 11.5), dpi=160)
    if water_union is not None:
        plot_poly(ax, water_union, facecolor="#a8d5f2", edgecolor="#4d8eb8", linewidth=0.35, zorder=1)
    # Draw largest parcels first so interior enclave lots (e.g., 1-3 inside 1-12) render on top of holes
    for p, g in sorted(zip(props, geoms), key=lambda pg: -pg[1].area):
        col = SHEET_COLORS.get(p["map"], "#ddd")
        if p["confidence"] == "unlabeled":
            col = "#ff4444"
        plot_poly(ax, g, facecolor=col, edgecolor="#444444", linewidth=0.35, zorder=2)
    # TIGER outline
    for pg in bnd_utm.geoms if hasattr(bnd_utm, "geoms") else [bnd_utm]:
        x, y = pg.exterior.xy
        ax.plot(x, y, color="#b00020", linewidth=1.8, linestyle="--", zorder=4, label="TIGER town boundary")
    bx0, by0, bx1, by1 = bnd_utm.bounds
    ax.set_xlim(bx0 - 400, bx1 + 400)
    ax.set_ylim(by0 - 1500, by1 + 400)
    ax.set_aspect("equal")
    ax.set_title(
        f"New Canada, Maine (cosbidfp {COSBIDFP}) — Final Tax Parcels vs. TIGER Boundary\n"
        f"{len(props)} tax lots (from 309 PDF polygons) | {parcel_union_ac:,.1f} ac / {tiger_ac:,.1f} ac TIGER "
        f"({100*parcel_union_ac/tiger_ac:.1f}%) | Water: {water_in_gap_ac:.1f} ac | Road ROW: {road_other_gap_ac:.1f} ac",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("UTM 19N Easting (m, EPSG:26919)")
    ax.set_ylabel("UTM 19N Northing (m, EPSG:26919)")
    handles = [
        Patch(facecolor=SHEET_COLORS[m], edgecolor="#444", label=f"Map {m} ({by_map.get(m,0)} lots)")
        for m in ("1", "2A", "2B", "2C", "3")
    ]
    handles.append(Patch(facecolor="#a8d5f2", edgecolor="#4d8eb8", label=f"Waterbodies ({water_in_gap_ac:.0f} ac)"))
    handles.append(Patch(facecolor="#ff4444", edgecolor="#444", label="Unlabeled (1)"))
    handles.append(plt.Line2D([0], [0], color="#b00020", lw=1.8, ls="--", label="TIGER Boundary"))
    ax.legend(handles=handles, loc="lower right", fontsize=8.5, framealpha=0.95)
    summary_txt = (
        f"Source: NMGIS 2026 GeoPDF (Apr 2026)\n"
        f"Owners: {with_owner}/{len(props)} ({100*with_owner/len(props):.1f}%)\n"
        f"Deeds: {with_deed}/{len(props)} ({100*with_deed/len(props):.1f}%)\n"
        f"Overlaps >0.01 m²: {ov_cnt}\n"
        f"Sliver holes <50 m²: {len(tiny_holes)}\n"
        f"Outside TIGER: {outside_ac:.4f} ac\n"
        f"TM1 Sample med IoU: {sample_stats['median_part_iou'] if sample_stats else 'n/a'}"
    )
    ax.text(
        0.02, 0.02, summary_txt, transform=ax.transAxes,
        fontsize=8.2, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#666", alpha=0.92),
    )
    ax.ticklabel_format(style="plain", useOffset=False)
    fig.savefig(str(QA_DIR / "final_parcels_vs_tiger.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: 2x3 per-sheet labeled QA grid ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=130)
    axes_flat = axes.ravel()
    for ax, m in zip(axes_flat, ("1", "2A", "2B", "2C", "3")):
        sheet_gs = sorted([(p, g) for p, g in zip(props, geoms) if p["map"] == m], key=lambda pg: -pg[1].area)
        xs = [g.bounds[0] for _, g in sheet_gs] + [g.bounds[2] for _, g in sheet_gs]
        ys = [g.bounds[1] for _, g in sheet_gs] + [g.bounds[3] for _, g in sheet_gs]
        pad = 120 if m != "3" else 40
        for p, g in sheet_gs:
            col = "#ff8888" if p["confidence"] == "unlabeled" else SHEET_COLORS[m]
            plot_poly(ax, g, facecolor=col, edgecolor="#333", linewidth=0.5)
        for p, g in sheet_gs:
            rp = g.representative_point()
            lbl = p["lot"] or "UNL"
            ax.text(rp.x, rp.y, lbl, fontsize=5.2 if m != "3" else 6.0, ha="center", va="center")
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.set_aspect("equal")
        ax.set_title(f"Map {m}: {len(sheet_gs)} lots", fontsize=10, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    axes_flat[5].axis("off")
    axes_flat[5].text(0.05, 0.5, summary_txt, fontsize=11, va="center", ha="left", family="monospace")
    fig.suptitle("New Canada, Maine — Per-Sheet Lot ID QA", fontsize=13, fontweight="bold")
    fig.savefig(str(QA_DIR / "sheet_checks.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote QA plots to {QA_DIR}")


if __name__ == "__main__":
    main()
