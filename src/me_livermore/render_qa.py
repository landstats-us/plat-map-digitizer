"""Render qa/livermore/final_parcels_vs_tiger.png with accurate interior holes.

Uses matplotlib PathPatch + Path([exterior, *interiors]) so holes never render as
solid filled overlays, and shows TIGER 2024 town boundary, water, and roads underneath.
"""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.collections import PatchCollection
import numpy as np
from shapely.geometry import shape
import config as C
import geo_utils as G


def _ring_codes(n: int):
    codes = [Path.MOVETO] + [Path.LINETO] * (n - 2) + [Path.CLOSEPOLY]
    return codes


def geom_to_pathpatches(geom, facecolor, edgecolor="#222222", lw=0.25, alpha=0.75):
    patches = []
    if geom.is_empty:
        return patches
    polys = geom.geoms if geom.geom_type in ("MultiPolygon", "GeometryCollection") else [geom]
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        ext = np.asarray(pg.exterior.coords, float)
        if len(ext) < 4:
            continue
        verts = [ext]
        codes = [_ring_codes(len(ext))]
        for h in pg.interiors:
            ha = np.asarray(h.coords, float)
            if len(ha) >= 4:
                verts.append(ha)
                codes.append(_ring_codes(len(ha)))
        path = Path(np.vstack(verts), np.concatenate(codes))
        patches.append(PathPatch(path, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, alpha=alpha))
    return patches


def _plot_lines(ax, geom, color, lw=0.6, alpha=0.7, zorder=4):
    if geom.is_empty:
        return
    def draw(g):
        if g.geom_type == "LineString":
            a = np.asarray(g.coords, float)
            ax.plot(a[:, 0], a[:, 1], color=color, linewidth=lw, alpha=alpha, zorder=zorder)
        elif g.geom_type == "Polygon":
            a = np.asarray(g.exterior.coords, float)
            ax.plot(a[:, 0], a[:, 1], color=color, linewidth=lw, alpha=alpha, zorder=zorder)
            for h in g.interiors:
                ha = np.asarray(h.coords, float)
                ax.plot(ha[:, 0], ha[:, 1], color=color, linewidth=lw * 0.7, alpha=alpha, zorder=zorder)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                draw(sub)
    draw(geom)


def render(out_path: str | None = None):
    out_path = out_path or os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cou = G.load_cousub_geo()
    water_utm = G.load_water_utm()
    water = G.to_geo(water_utm) if not water_utm.is_empty else None
    roads = None
    if os.path.exists(C.ROADS_UTM):
        from shapely.ops import unary_union
        rj = json.load(open(C.ROADS_UTM))
        roads = G.to_geo(unary_union([shape(f["geometry"]) for f in rj["features"] if f.get("geometry")]))

    n_tot = len(feats)
    n_linked = sum(1 for f in feats if f["properties"].get("tax_account") is not None)
    n_urban = sum(1 for f in feats if (f["properties"].get("kind") or f["properties"].get("sheet_kind")) == "urban")

    fig = plt.figure(figsize=(18, 12), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], wspace=0.06, hspace=0.14)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_w = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # Pre-build Patch lists in WGS84
    all_matched_r, all_matched_u, all_unmatched_r, all_unmatched_u = [], [], [], []
    for f in feats:
        p = f["properties"]
        g = shape(f["geometry"])
        is_u = (p.get("kind") or p.get("sheet_kind")) == "urban"
        linked = p.get("tax_account") is not None
        if linked and is_u:
            col = "#f5b041"
            all_matched_u.extend(geom_to_pathpatches(g, col, "#333333", 0.25, 0.85))
        elif linked:
            col = "#2ecc71"
            all_matched_r.extend(geom_to_pathpatches(g, col, "#222222", 0.25, 0.80))
        elif is_u:
            col = "#f9e79f"
            all_unmatched_u.extend(geom_to_pathpatches(g, col, "#555555", 0.2, 0.70))
        else:
            col = "#d5dbdb"
            all_unmatched_r.extend(geom_to_pathpatches(g, col, "#555555", 0.2, 0.70))

    # Build water patches with accurate holes
    water_patches = geom_to_pathpatches(water, "#7fb3d5", "#2980b9", 0.4, 0.85) if water else []

    from shapely.geometry import box
    # Zoom bboxes in UTM -> WGS84
    b_brettuns = G.to_geo(box(399600, 4915000, 401700, 4917200)).bounds
    b_round = G.to_geo(box(402100, 4919000, 404800, 4922500)).bounds

    for ax, title, bounds, lw_scale in [
        (ax_main, f"Livermore, ME (2026) — {n_tot:,} parcels ({n_linked:,} linked, {n_urban:,} urban)", cou.bounds, 1.0),
        (ax_w, "Brettuns Pond Village (U07–U12)", b_brettuns, 1.6),
        (ax_c, "Round & Long Ponds (U13–U24)", b_round, 1.6),
    ]:
        ax.set_facecolor("#f7f9f9")
        for grp in (all_unmatched_r, all_unmatched_u, all_matched_r, all_matched_u):
            if grp:
                # Re-create fresh PathPatch copies for secondary axes
                if ax is ax_main:
                    ax.add_collection(PatchCollection(grp, match_original=True, zorder=2))
                else:
                    copies = [PathPatch(pp.get_path(), facecolor=pp.get_facecolor(), edgecolor=pp.get_edgecolor(),
                                        linewidth=pp.get_linewidth() * lw_scale, alpha=pp.get_alpha()) for pp in grp]
                    ax.add_collection(PatchCollection(copies, match_original=True, zorder=2))
        if water_patches:
            if ax is ax_main:
                ax.add_collection(PatchCollection(water_patches, match_original=True, zorder=3))
            else:
                wc = [PathPatch(pp.get_path(), facecolor=pp.get_facecolor(), edgecolor=pp.get_edgecolor(),
                                linewidth=0.5, alpha=0.85) for pp in water_patches]
                ax.add_collection(PatchCollection(wc, match_original=True, zorder=3))
        if roads is not None:
            _plot_lines(ax, roads, "#34495e", lw=0.45 * lw_scale, alpha=0.55, zorder=4)
        _plot_lines(ax, cou, "#c0392b", lw=1.6 if ax is ax_main else 1.2, alpha=0.95, zorder=5)

        minx, miny, maxx, maxy = bounds
        dx = (maxx - minx) * 0.03
        dy = (maxy - miny) * 0.03
        ax.set_xlim(minx - dx, maxx + dx)
        ax.set_ylim(miny - dy, maxy + dy)
        # Aspect correction for latitude ~44.4 deg
        ax.set_aspect(1.0 / np.cos(np.radians(44.41)))
        ax.set_title(title, fontsize=11 if ax is ax_main else 10, fontweight="bold")
        ax.tick_params(labelsize=7)

    # Legend on main axis
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#2ecc71", edgecolor="#222", label="Rural linked to 2026 CAMA"),
        Patch(facecolor="#f5b041", edgecolor="#333", label="Urban linked to 2026 CAMA"),
        Patch(facecolor="#d5dbdb", edgecolor="#555", label="Rural unmatched"),
        Patch(facecolor="#f9e79f", edgecolor="#555", label="Urban unmatched"),
        Patch(facecolor="#7fb3d5", edgecolor="#2980b9", label="TIGER 2024 water"),
        Patch(facecolor="none", edgecolor="#c0392b", linewidth=1.8, label="TIGER 2024 town boundary"),
    ]
    ax_main.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.92)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    render()
