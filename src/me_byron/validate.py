"""Stage 4: Independently validate output/byron/parcels.geojsonl and render QA plot vs TIGER."""
from __future__ import annotations
import json
import os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    georef = json.load(open(C.GEOREF_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_tiger = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment_tiger = 100.0 * inside_tiger / max(1e-9, tot_ac)

    pids = Counter(f["properties"]["parcelid"] for f in feats)
    dup_pids = {k: v for k, v in pids.items() if v > 1}

    # Check overlaps > 1 m²
    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov_m2 = max(max_ov_m2, a_m2)

    # Check interior rings inside parcel union (Garland Pond, Swift River, road ROWs, vs any slivers!)
    u_utm = unary_union([G.to_utm(g) for g in geoms])
    parts = list(u_utm.geoms) if hasattr(u_utm, "geoms") else [u_utm]
    holes_m2 = []
    for p in parts:
        for r in p.interiors:
            holes_m2.append(Polygon(r).area)
    holes_m2.sort(reverse=True)
    sliver_holes = [a for a in holes_m2 if 10.0 <= a < 1000.0]
    quant_seams = [a for a in holes_m2 if a < 10.0]
    max_quant = max(quant_seams) if quant_seams else 0.0

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    with_owner = sum(1 for f in feats if f["properties"]["owner"])
    verified = sum(1 for f in feats if f["properties"]["label_verified"])
    all_ratios = [f["properties"]["area_ratio"] for f in feats if f["properties"]["area_ratio"] is not None]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(
        f"Union holes:       {len(holes_m2)} total "
        f"(>=0.25 ac water/road={sum(1 for a in holes_m2 if a >= 1000.0)}, "
        f"slivers 10-1000 m2={len(sliver_holes)}, "
        f"WGS84 rounding seams <10 m2={len(quant_seams)} max={max_quant:.2f} m2, "
        f"largest={round(holes_m2[0]/4046.8564224,1) if holes_m2 else 0} ac)"
    )
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}% (ref boundary IoU={georef['town_boundary_iou']})")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%) [Map 1 + Map 18 inline only]")
    print(f"With taxacres:     {with_ac}/{len(feats)} | with owner: {with_owner}/{len(feats)} | verified: {verified}/{len(feats)}")
    if all_ratios:
        print(
            f"Area ratio (lbl):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy sheet:")
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slbl = sum(1 for f in sub if f["properties"]["lot"] is not None)
        print(f"  map {s:2s}: {len(sub):3d} parcels  {sac:8.1f} ac  labeled={slbl:2d}")
        by_sheet[s] = {"parcels": len(sub), "calc_acres": round(sac, 1), "labeled": slbl}

    # Render QA plot: full town vs TIGER + zoomed Garland Pond + zoomed Byron Village
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    cousub_utm = G.to_utm(cousub)
    geoms_utm = [G.to_utm(g) for g in geoms]

    for g, f in zip(geoms_utm, feats):
        fc = "#6baed6" if f["properties"]["lot"] is not None else "#a1d99b"
        if f["properties"]["lot"] is not None and f["properties"]["label_verified"]:
            fc = "#3182bd"
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            x, y = p.exterior.xy
            axes[0].fill(x, y, facecolor=fc, edgecolor="#252525", lw=0.25)
    bx, by = cousub_utm.exterior.xy
    axes[0].plot(bx, by, "r-", lw=1.2, label="TIGER 2024 cousub")
    axes[0].set_aspect("equal")
    axes[0].set_title(
        f"Byron, ME (n={len(feats)}, {tot_ac:,.1f} ac / {cousub_ac:,.1f} ac = {100*tot_ac/cousub_ac:.1f}%)\n"
        f"Blue = labeled (Map 1 & Map 18), Green = unlabeled Index-only"
    )
    axes[0].legend(loc="upper left", fontsize=8)

    for ax, (x0, x1, y0, y1), ttl in [
        (axes[1], (367000, 368500, 4950500, 4952800), "Garland Pond (292.8 ac excluded)"),
        (axes[2], (370250, 371350, 4952650, 4953950), "Byron Village (Map 1)"),
    ]:
        for g, f in zip(geoms_utm, feats):
            gx0, gy0, gx1, gy1 = g.bounds
            if gx1 >= x0 and gx0 <= x1 and gy1 >= y0 and gy0 <= y1:
                fc = "#3182bd" if f["properties"]["label_verified"] else ("#6baed6" if f["properties"]["lot"] else "#a1d99b")
                for p in (g.geoms if hasattr(g, "geoms") else [g]):
                    x, y = p.exterior.xy
                    ax.fill(x, y, facecolor=fc, edgecolor="#222222", lw=0.45)
                if f["properties"]["lot"] and g.area > 500:
                    rp = g.representative_point()
                    if x0 <= rp.x <= x1 and y0 <= rp.y <= y1:
                        ax.text(rp.x, rp.y, f["properties"]["lot"], fontsize=6, ha="center", va="center", color="white", weight="bold")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(ttl)

    qa_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(qa_png, dpi=160, bbox_inches="tight")
    print(f"\nSaved {qa_png}")

    report = {
        "status": "PARTIAL",
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSUBFP,
        "maps_source": C.SOURCE_URL,
        "index_pdf_url": C.INDEX_PDF_URL,
        "map18_pdf_url": C.MAP18_PDF_URL,
        "map001_pdf_url": C.MAP001_PDF_URL,
        "commitment_book_url": None,
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "union_interior_holes": len(holes_m2),
        "union_water_road_holes_ge_0_25ac": sum(1 for a in holes_m2 if a >= 1000.0),
        "union_sliver_holes_10_to_1000m2": len(sliver_holes),
        "union_wgs84_seams_lt_10m2": len(quant_seams),
        "union_max_wgs84_seam_m2": round(max_quant, 2),
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "coverage_pct": round(100.0 * tot_ac / cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "town_boundary_iou": georef["town_boundary_iou"],
        "affine_corner_rms_m": georef["affine_corner_rms_m"],
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "with_owner": with_owner,
        "label_verified": verified,
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "by_sheet": by_sheet,
        "caveats": [
            "Only Byron2023-Index.pdf (full town vector linework, no lot numbers), Byron2023-Map18.pdf (2023), Byron-Map001.pdf (2012), Byron-Overall.pdf (2012), and a 2-page Map 8/18 excerpt on kerseyre.com are publicly downloadable.",
            "Individual tax map sheets 2-7 and 9-17 and the Real Estate Tax Commitment Book are not published online.",
            "Parcels outside Maps 1 and 18 carry crisp AutoCAD Index geometry with map sheet estimates and IDs of the form <map>-IDX-<nnn>, with null lot/owner/taxacres/assessed value.",
        ],
    }
    report_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
