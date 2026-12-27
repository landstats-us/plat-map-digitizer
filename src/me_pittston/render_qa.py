"""Render qa/pittston/final_parcels_vs_tiger.png using matplotlib PathPatch
with Path([exterior, *interiors]) so interior holes render accurately.
Also renders an inset zoom of the village area (U-sheets / riverfront).
"""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import shape
import config as C


def geom_to_paths(geom):
    """Yield matplotlib Path objects preserving interior rings (holes)."""
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for poly in polys:
        verts = []
        codes = []
        for ring in [poly.exterior, *poly.interiors]:
            coords = list(ring.coords)
            if len(coords) < 4:
                continue
            verts.extend(coords)
            codes.append(Path.MOVETO)
            codes.extend([Path.LINETO] * (len(coords) - 2))
            codes.append(Path.CLOSEPOLY)
        if verts:
            yield Path(verts, codes)


def add_geom_collection(ax, feats, color_fn, edgecolor="#2b2b2b", lw=0.25, alpha=0.85, zorder=2):
    for f in feats:
        g = shape(f["geometry"])
        fc = color_fn(f["properties"])
        for path in geom_to_paths(g):
            patch = PathPatch(path, facecolor=fc, edgecolor=edgecolor, linewidth=lw, alpha=alpha, zorder=zorder)
            ax.add_patch(patch)


def main():
    parcels_path = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    with open(parcels_path) as f:
        feats = [json.loads(line) for line in f if line.strip()]
    cou_fc = json.load(open(C.COUSUB_GEO))
    cou_geoms = [shape(ft["geometry"]) for ft in cou_fc["features"]]
    report = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))

    def color_for(p):
        m = p["tax_roll_match"]
        if m in ("exact", "canonical", "roman_numeral"):
            return "#4c9a6a"  # matched direct
        if m in ("combined_union", "combined_partial", "reconciled_2026_merge"):
            return "#3b82b6"  # reconciled/combined
        if m == "unlabeled_gis":
            return "#c8b8d8"  # unlabeled corridor/gap
        return "#e07b39"      # GIS only, no roll match

    fig = plt.figure(figsize=(14, 9.5), dpi=180, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.06)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Full town panel
    add_geom_collection(ax1, feats, color_for, edgecolor="#1f2933", lw=0.22, alpha=0.88, zorder=2)
    for cg in cou_geoms:
        polys = cg.geoms if cg.geom_type == "MultiPolygon" else [cg]
        for poly in polys:
            xs, ys = poly.exterior.xy
            ax1.plot(xs, ys, color="#d90429", lw=1.4, zorder=4, label="TIGER cousub (2301159110)")
            for intr in poly.interiors:
                xs, ys = intr.xy
                ax1.plot(xs, ys, color="#d90429", lw=1.0, zorder=4)

    # Highlight zoom box on full town (Gardiner/Randolph village edge along Kennebec River)
    zx0, zx1, zy0, zy1 = -69.763, -69.738, 44.186, 44.212
    ax1.plot([zx0, zx1, zx1, zx0, zx0], [zy0, zy0, zy1, zy1, zy0], color="#ffb703", lw=1.6, zorder=5)

    # Compute equal-aspect degrees adjusted for cos(lat)
    import math
    coslat = math.cos(math.radians(44.18))
    ax1.set_xlim(-69.768, -69.651)
    ax1.set_ylim(44.118, 44.241)
    ax1.set_aspect(1.0 / coslat)
    ax1.set_title("Pittston, ME — Full Town (2026 GIS vs TIGER)", fontsize=12, fontweight="bold")
    ax1.tick_params(labelsize=7)

    # Legend
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    mb = report["geometry_and_topology"]["match_breakdown"]
    n_direct = mb.get("exact", 0) + mb.get("canonical", 0) + mb.get("roman_numeral", 0)
    n_comb = mb.get("combined_union", 0) + mb.get("combined_partial", 0) + mb.get("reconciled_2026_merge", 0)
    n_unlab = mb.get("unlabeled_gis", 0)
    n_unm = mb.get("gis_only_no_roll_match", 0)
    handles = [
        Patch(facecolor="#4c9a6a", edgecolor="#1f2933", label=f"Matched direct/Roman ({n_direct})"),
        Patch(facecolor="#3b82b6", edgecolor="#1f2933", label=f"Combined/reconciled ({n_comb})"),
        Patch(facecolor="#e07b39", edgecolor="#1f2933", label=f"GIS only, no roll match ({n_unm})"),
        Patch(facecolor="#c8b8d8", edgecolor="#1f2933", label=f"Unlabeled GIS corridor/gap ({n_unlab})"),
        Line2D([0], [0], color="#d90429", lw=1.5, label="TIGER cousub 2301159110"),
        Line2D([0], [0], color="#ffb703", lw=1.6, label="Village zoom box"),
    ]
    ax1.legend(handles=handles, loc="lower right", fontsize=7.5, framealpha=0.92)

    # Village zoom panel
    zoom_feats = [f for f in feats if shape(f["geometry"]).bounds[2] >= zx0 and shape(f["geometry"]).bounds[0] <= zx1
                  and shape(f["geometry"]).bounds[3] >= zy0 and shape(f["geometry"]).bounds[1] <= zy1]
    add_geom_collection(ax2, zoom_feats, color_for, edgecolor="#1f2933", lw=0.45, alpha=0.88, zorder=2)
    for cg in cou_geoms:
        polys = cg.geoms if cg.geom_type == "MultiPolygon" else [cg]
        for poly in polys:
            xs, ys = poly.exterior.xy
            ax2.plot(xs, ys, color="#d90429", lw=1.5, zorder=4)
    ax2.set_xlim(zx0, zx1)
    ax2.set_ylim(zy0, zy1)
    ax2.set_aspect(1.0 / coslat)
    ax2.set_title("Village Zoom (Kennebec Riverfront / U-Sheets)", fontsize=12, fontweight="bold")
    ax2.tick_params(labelsize=7)

    tc = report["tiger_comparison"]
    cr = report["commitment_reconciliation"]
    gt = report["geometry_and_topology"]
    ar = report["area_reconciliation"]
    fig.suptitle(
        f"Pittston, ME (2301159110) — {gt['final_parcels']} parcels | "
        f"{tc['parcel_union_acres']:,.1f} ac ({tc['acres_vs_aland_pct']:.1f}% of ALAND) | "
        f"TIGER containment {tc['tiger_containment_pct']:.2f}% | "
        f"Overlaps>1m²: {gt['overlaps_gt_1m2']} | Invalid: {gt['invalid_geoms_post_round']} | "
        f"FY2027 linked: {cr['total_accounts_linked']}/{cr['account_count']} accts ({cr['total_value_linked_pct']:.1f}% val) | "
        f"Area ratio med: {ar['median_ratio']:.3f}",
        fontsize=9.5, y=0.985,
    )

    out_path = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    main()
