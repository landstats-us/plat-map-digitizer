"""Validate Millinocket, ME digitized parcels against TIGER 2301945810 and FY27 commitment book.

Outputs:
  * qa/millinocket/validation_report.json
  * qa/millinocket/final_parcels_vs_tiger.png
"""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def _plot_geom(ax, geom, **kwargs):
    if geom.is_empty:
        return
    gt = geom.geom_type
    if gt == "Polygon":
        p = MplPoly(list(geom.exterior.coords), closed=True, **kwargs)
        ax.add_patch(p)
    elif gt == "MultiPolygon":
        for g in geom.geoms:
            _plot_geom(ax, g, **kwargs)
    elif gt == "LineString":
        xs, ys = zip(*geom.coords)
        ax.plot(xs, ys, **kwargs)
    elif gt == "MultiLineString":
        for g in geom.geoms:
            _plot_geom(ax, g, **kwargs)


def validate():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    bnd = G.load_boundary_utm()
    roll = json.load(open(C.TAX_ROLL_JSON))
    ref = json.load(open(C.TIGER_REF_JSON))

    geoms_utm = [G.to_utm(shape(f["geometry"])).buffer(0) for f in feats]
    invalid = sum(1 for g in geoms_utm if not g.is_valid or g.is_empty)
    total_area_sqm = sum(g.area for g in geoms_utm)
    bnd_area_sqm = bnd.area

    # Pairwise overlap check via STRtree
    tree = STRtree(geoms_utm)
    overlaps = 0
    max_ov_sqm = 0.0
    sum_ov_sqm = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            inter = g.intersection(geoms_utm[j])
            if inter.area > 0.01:
                overlaps += 1
                sum_ov_sqm += inter.area
                max_ov_sqm = max(max_ov_sqm, inter.area)

    # Containment vs TIGER boundary
    u = unary_union(geoms_utm)
    inside = u.intersection(bnd).area
    contain_pct = 100.0 * inside / max(u.area, 1.0)
    cover_pct = 100.0 * inside / max(bnd_area_sqm, 1.0)

    # Area ratio stats for linked parcels
    ratios = [f["properties"]["area_ratio"] for f in feats if f["properties"].get("area_ratio")]
    ratios_sorted = sorted(ratios)
    med_ratio = ratios_sorted[len(ratios_sorted) // 2] if ratios_sorted else None
    within_25 = sum(1 for r in ratios if 0.75 <= r <= 1.25)
    within_50 = sum(1 for r in ratios if 0.50 <= r <= 1.50)

    linked_accts = set()
    for f in feats:
        p = f["properties"]
        if p.get("tax_account"):
            linked_accts.add(p["tax_account"])
        for sa in (p.get("secondary_accounts") or []):
            if isinstance(sa, dict) and sa.get("account"):
                linked_accts.add(sa["account"])

    report = {
        "town": f"{C.TOWN_NAME}, {C.STATE_ABBR}",
        "cosbidfp": C.COSUBFP,
        "county_geoid": C.COUNTY_GEOID,
        "parcel_count": len(feats),
        "labeled_count": sum(1 for f in feats if f["properties"].get("lot")),
        "linked_parcels": sum(1 for f in feats if f["properties"].get("tax_account")),
        "unlinked_parcels": sum(1 for f in feats if not f["properties"].get("tax_account")),
        "linked_roll_accounts": len(linked_accts),
        "total_roll_accounts": roll["account_count"],
        "invalid_or_empty_geoms": invalid,
        "overlap_pairs_gt_0.01sqm": overlaps,
        "sum_overlap_sqm": round(sum_ov_sqm, 2),
        "max_overlap_sqm": round(max_ov_sqm, 2),
        "sum_calcacres": round(total_area_sqm / G.SQM_PER_ACRE, 2),
        "tiger_town_acres": round(bnd_area_sqm / G.SQM_PER_ACRE, 2),
        "tiger_containment_pct": round(contain_pct, 3),
        "tiger_coverage_pct": round(cover_pct, 2),
        "area_ratio_median": round(med_ratio, 3) if med_ratio else None,
        "area_ratio_within_25pct": f"{within_25}/{len(ratios)} ({100*within_25/max(1,len(ratios)):.1f}%)",
        "area_ratio_within_50pct": f"{within_50}/{len(ratios)} ({100*within_50/max(1,len(ratios)):.1f}%)",
    }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Plot final_parcels_vs_tiger.png (two-panel: full town + urban core zoom)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), dpi=140)
    water = shape(ref["water"])
    roads = [shape(r["geom"]) for r in ref["roads"]]
    for ax, title in [(ax1, f"Millinocket, ME — Full Town ({len(feats)} parcels)"), (ax2, "Urban Core Zoom")]:
        _plot_geom(ax, water, facecolor="#cde6f5", edgecolor="#6baed6", linewidth=0.4, zorder=1)
        for f, g in zip(feats, geoms_utm):
            linked = bool(f["properties"].get("tax_account"))
            fc = "#78c679" if linked else "#fed976"
            _plot_geom(ax, g, facecolor=fc, edgecolor="#252525", linewidth=0.22, alpha=0.72, zorder=2)
        for r in roads:
            _plot_geom(ax, r, color="#555555", linewidth=0.35, alpha=0.55, zorder=3)
        _plot_geom(ax, bnd.boundary, color="#d62728", linewidth=1.4, zorder=4)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12)
        ax.tick_params(labelsize=7)
    minx, miny, maxx, maxy = bnd.bounds
    ax1.set_xlim(minx - 350, maxx + 350)
    ax1.set_ylim(miny - 350, maxy + 350)
    ax2.set_xlim(521300, 524900)
    ax2.set_ylim(5054900, 5057600)
    fig.suptitle(
        f"Millinocket, ME (2301945810)  |  {len(feats)} parcels  |  "
        f"linked={report['linked_parcels']} ({report['linked_roll_accounts']}/{roll['account_count']} accts)  |  "
        f"containment={contain_pct:.2f}%  |  overlaps={overlaps}",
        fontsize=11,
    )
    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    validate()
