"""QA renders for the Temple digitizer (written to qa/temple/). Run after clip.py.
  placed_by_map.png  - final parcels filled, coloured by home map sheet, over the cousub
  coverage.png       - covered land (blue) vs uncovered land (red) vs water (cyan)
Uses matplotlib PathPatch + Path([exterior, *interiors]) so nested child parcels are
never overwritten by their parent's hole ring.
"""
from __future__ import annotations
import os, colorsys
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import config as C
import geo_utils as G


def _plot_pathpatch(ax, geom, **kw):
    if geom.is_empty:
        return
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for pg in polys:
        if pg.geom_type != "Polygon":
            continue
        rings = [np.asarray(pg.exterior.coords, float)] + [np.asarray(h.coords, float) for h in pg.interiors]
        verts = np.vstack(rings)
        codes = []
        for r in rings:
            codes.append(Path.MOVETO)
            codes.extend([Path.LINETO] * (len(r) - 2))
            codes.append(Path.CLOSEPOLY)
        ax.add_patch(PathPatch(Path(verts, codes), **kw))


def main():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    sidx = {s: i for i, s in enumerate(C.ALL_SHEETS)}

    def color(i):
        h = (i * 0.618) % 1.0
        return colorsys.hsv_to_rgb(h, 0.72, 0.94)

    geoms = [G.to_utm(shape(f["geometry"])) for f in feats]
    minx, miny, maxx, maxy = cou.bounds

    # placed_by_map
    fig, ax = plt.subplots(figsize=(10, 10))
    for f, g in zip(feats, geoms):
        _plot_pathpatch(ax, g, facecolor=color(sidx.get(f["properties"]["map"], 0)),
                        edgecolor="#222222", lw=0.35, alpha=0.92, zorder=2)
    if not water.is_empty:
        _plot_pathpatch(ax, water, facecolor="#90caf9", edgecolor="#1565c0", lw=0.6, zorder=3)
    _plot_pathpatch(ax, cou, facecolor="none", edgecolor="black", lw=1.8, zorder=4)
    ax.set_xlim(minx - 300, maxx + 300)
    ax.set_ylim(miny - 300, maxy + 300)
    ax.set_aspect("equal")
    ax.set_title(f"Temple, ME — 13-Sheet Mosaic ({len(feats)} parcels: R1–R9 + U1/U2/U4/U6)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "placed_by_map.png"), dpi=140)
    plt.close(fig)

    # coverage (compute exact uncovered land = land - union(geoms))
    u = unary_union(geoms).buffer(0)
    uncov = land.difference(u)
    fig, ax = plt.subplots(figsize=(10, 10))
    _plot_pathpatch(ax, land, facecolor="#eeeeee", edgecolor="none", zorder=0)
    _plot_pathpatch(ax, u.intersection(land), facecolor="#1565c0", edgecolor="none", zorder=1)
    if not uncov.is_empty:
        _plot_pathpatch(ax, uncov, facecolor="#e53935", edgecolor="none", zorder=2)
    if not water.is_empty:
        _plot_pathpatch(ax, water, facecolor="#81d4fa", edgecolor="#0277bd", lw=0.6, zorder=3)
    _plot_pathpatch(ax, cou, facecolor="none", edgecolor="black", lw=1.5, zorder=4)
    ax.set_xlim(minx - 300, maxx + 300)
    ax.set_ylim(miny - 300, maxy + 300)
    ax.set_aspect("equal")
    cov_pct = 100.0 * u.intersection(land).area / land.area
    ax.set_title(f"Temple, ME — Land Coverage {cov_pct:.2f}% (blue=covered, red=uncovered, cyan=water)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "coverage.png"), dpi=140)
    plt.close(fig)
    print(f"Wrote qa/temple/placed_by_map.png + coverage.png ({len(feats)} parcels, cov={cov_pct:.2f}%)")


if __name__ == "__main__":
    main()
