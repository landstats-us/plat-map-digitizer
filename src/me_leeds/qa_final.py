"""Render qa/leeds/final_parcels_vs_tiger.png using matplotlib PathPatch +
Path([exterior, *interiors]) so holes render accurately.

Shows a 2-panel figure:
  Left:  Full Town of Leeds — parcels colored by tax-roll link status (linked vs
         unlinked) over TIGER water + TIGER cousub boundary + roads/RR.
  Right: Full Town of Leeds — parcels colored by source map sheet (1..15, showing
         Map 15 inset on the north shore of Androscoggin Lake).
"""
from __future__ import annotations
import colorsys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import shape
import config as C
import geo_utils as G


def geom_to_path(geom):
    """Convert Polygon or MultiPolygon (with holes!) into a single matplotlib Path."""
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    verts = []
    codes = []
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        rings = [np.asarray(pg.exterior.coords, float)] + [
            np.asarray(r.coords, float) for r in pg.interiors
        ]
        for r in rings:
            if len(r) < 3:
                continue
            # Ensure closed ring
            if not np.allclose(r[0], r[-1]):
                r = np.vstack([r, r[0]])
            v = r[:, :2]
            c = np.full(len(v), Path.LINETO, dtype=np.uint8)
            c[0] = Path.MOVETO
            c[-1] = Path.CLOSEPOLY
            verts.append(v)
            codes.append(c)
    if not verts:
        return None
    return Path(np.vstack(verts), np.concatenate(codes))


def add_geom(ax, geom, **kwargs):
    p = geom_to_path(geom)
    if p is None:
        return
    ax.add_patch(PathPatch(p, **kwargs))


def main():
    parcels_path = os.path.join(C.OUTPUT_DIR, "parcels_joined.geojsonl")
    if not os.path.exists(parcels_path):
        parcels_path = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    feats = G.read_geojsonl(parcels_path)
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    edges_fc = json.load(open(C.EDGES_UTM)) if os.path.exists(C.EDGES_UTM) else {"features": []}

    minx, miny, maxx, maxy = cou.bounds
    pad = 400.0

    # Pre-convert geometries to UTM
    items = [(G.to_utm(shape(f["geometry"])), f["properties"]) for f in feats]
    sheets = sorted({p.get("source_sheet") or str(p.get("sheet", "")) for _, p in items},
                    key=lambda s: int(s.lstrip("M")) if s.lstrip("M").isdigit() else 99)
    s_colors = {}
    for i, s in enumerate(sheets):
        h = (i * 0.6180339887) % 1.0
        s_colors[s] = colorsys.hsv_to_rgb(h, 0.72, 0.90)

    fig, axes = plt.subplots(1, 2, figsize=(16, 12), dpi=160)
    for ax in axes:
        ax.set_facecolor("#f7f7f5")
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        if not water.is_empty:
            add_geom(ax, water, facecolor="#9ecae1", edgecolor="#4292c6", linewidth=0.5, zorder=1)

    # Panel 1: Linked vs Unlinked + TIGER roads/RR
    ax0 = axes[0]
    n_linked = 0
    for g, p in items:
        linked = bool(p.get("tax_roll_match") and p["tax_roll_match"] != "unmatched")
        if linked:
            n_linked += 1
        fc = "#31a354" if linked else "#bdbdbd"
        add_geom(ax0, g, facecolor=fc, edgecolor="#252525", linewidth=0.22, alpha=0.82, zorder=2)

    # Overlay TIGER RR + highways lightly
    for ef in edges_fc["features"]:
        mt = ef["properties"]["mtfcc"]
        if mt not in ("R1011", "S1200"):
            continue
        geom = shape(ef["geometry"])
        lines = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
        for ln in lines:
            xy = np.asarray(ln.coords)
            if mt == "R1011":
                ax0.plot(xy[:, 0], xy[:, 1], color="#7a0177", linewidth=0.7, linestyle="--", alpha=0.7, zorder=4)
            else:
                ax0.plot(xy[:, 0], xy[:, 1], color="#cb181d", linewidth=0.55, alpha=0.55, zorder=3)

    add_geom(ax0, cou, facecolor="none", edgecolor="#000000", linewidth=1.4, zorder=5)
    ax0.set_title(f"Leeds, ME — Tax-Roll Link ({n_linked}/{len(items)} linked)\nGreen=linked, Gray=unmatched, Red=S1200, Purple=RR", fontsize=10)

    # Panel 2: Colored by map sheet
    ax1 = axes[1]
    for g, p in items:
        s = p.get("source_sheet") or str(p.get("sheet", ""))
        add_geom(ax1, g, facecolor=s_colors.get(s, (0.7, 0.7, 0.7)),
                 edgecolor="#222222", linewidth=0.20, alpha=0.85, zorder=2)
    add_geom(ax1, cou, facecolor="none", edgecolor="#000000", linewidth=1.4, zorder=5)

    # Label sheet centroids
    for s in sheets:
        pts = [g.centroid for g, p in items if (p.get("source_sheet") or str(p.get("sheet", ""))) == s]
        if pts:
            cx = np.mean([pt.x for pt in pts])
            cy = np.mean([pt.y for pt in pts])
            ax1.text(cx, cy, s, fontsize=8, fontweight="bold", ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.8, edgecolor="black", linewidth=0.5),
                     zorder=6)
    ax1.set_title(f"Leeds, ME — By Source Sheet ({len(items)} parcels, {len(sheets)} sheets)\nMap 15 inset on Androscoggin Lake north shore", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_path} ({len(items)} parcels, {n_linked} linked)")


if __name__ == "__main__":
    main()
