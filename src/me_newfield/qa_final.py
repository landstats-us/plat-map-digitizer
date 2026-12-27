"""Render qa/newfield/final_parcels_vs_tiger.png using matplotlib PathPatch
with compound Path([exterior, *interiors]) so holes render accurately."""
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
import geo_utils as G


def poly_to_path(poly):
    verts = []
    codes = []
    for ring in [poly.exterior, *poly.interiors]:
        coords = list(ring.coords)
        if len(coords) < 3:
            continue
        verts.extend((c[0], c[1]) for c in coords)
        codes.append(Path.MOVETO)
        codes.extend([Path.LINETO] * (len(coords) - 2))
        codes.append(Path.CLOSEPOLY)
    if not verts:
        return None
    return Path(verts, codes)


def add_geom(ax, geom, facecolor, edgecolor, linewidth=0.25, alpha=0.85, zorder=2):
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for poly in polys:
        pth = poly_to_path(poly)
        if pth is not None:
            ax.add_patch(
                PathPatch(pth, facecolor=facecolor, edgecolor=edgecolor,
                          linewidth=linewidth, alpha=alpha, zorder=zorder)
            )


def main():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cou = G.load_cousub_geo()
    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}

    fig, ax = plt.subplots(figsize=(14, 10), dpi=180)
    ax.set_facecolor("#f4f6f8")

    # Draw TIGER boundary fill faintly underneath so gaps/holes stand out unmistakably
    add_geom(ax, cou, facecolor="#ffe5e5", edgecolor="none", linewidth=0.0, alpha=1.0, zorder=1)

    n_linked = n_alias = n_unmatched = 0
    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        m = p.get("tax_roll_match")
        if p.get("tax_account") is not None:
            fc, ec = "#5aa9e6", "#1d4e89"
            n_linked += 1
        elif m == "combined_alias":
            fc, ec = "#7bd389", "#2a6f4e"
            n_alias += 1
        else:
            fc, ec = "#f6c96c", "#8a5a00"
            n_unmatched += 1
        add_geom(ax, g, facecolor=fc, edgecolor=ec, linewidth=0.22, alpha=0.92, zorder=2)

    # TIGER boundary outline on top
    add_geom(ax, cou, facecolor="none", edgecolor="#d90429", linewidth=1.6, alpha=1.0, zorder=4)

    minx, miny, maxx, maxy = cou.bounds
    padx = (maxx - minx) * 0.03
    pady = (maxy - miny) * 0.03
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)
    ax.set_aspect(1.0 / 0.723)  # cos(43.64 deg)
    ax.set_xlabel("Longitude (WGS84)")
    ax.set_ylabel("Latitude (WGS84)")

    tr = rep.get("tax_roll_join", {})
    gr = rep.get("georeferenced", {})
    ov = rep.get("overlaps", {})
    title = (
        f"Newfield, ME (2303148750) — {len(feats)} Parcels vs TIGER Boundary | "
        f"Tax Roll {tr.get('tax_year', 2026)}: {tr.get('linked_distinct_accounts', n_linked)}/{tr.get('roll_accounts', '?')} accts "
        f"({tr.get('linked_accounts_pct', 0):.1f}%), {tr.get('linked_value_pct', 0):.1f}% value\n"
        f"In-town: {gr.get('digitized_in_town_acres', 0):,.1f} ac "
        f"({gr.get('acres_vs_aland_pct', 0):.1f}% of ALAND, {gr.get('town_coverage_pct', 0):.1f}% of total) | "
        f"Containment: {gr.get('containment_pct_inside_cousub', 0):.2f}% | "
        f"Overlaps >1 m²: {ov.get('overlaps_gt_1m2', 0)} | Invalid: {rep.get('validity', {}).get('invalid_repaired', 0)}"
    )
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

    handles = [
        PathPatch(Path([(0,0),(1,0),(1,1),(0,1),(0,0)], [1,2,2,2,79]), facecolor="#5aa9e6", edgecolor="#1d4e89", label=f"Linked primary ({n_linked})"),
        PathPatch(Path([(0,0),(1,0),(1,1),(0,1),(0,0)], [1,2,2,2,79]), facecolor="#7bd389", edgecolor="#2a6f4e", label=f"Combined alias ({n_alias})"),
        PathPatch(Path([(0,0),(1,0),(1,1),(0,1),(0,0)], [1,2,2,2,79]), facecolor="#f6c96c", edgecolor="#8a5a00", label=f"Unmatched / unassessed ({n_unmatched})"),
        PathPatch(Path([(0,0),(1,0),(1,1),(0,1),(0,0)], [1,2,2,2,79]), facecolor="#ffe5e5", edgecolor="#d90429", linewidth=1.4, label="TIGER gap / boundary"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)

    out_path = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
