"""Render qa/otisfield/final_parcels_vs_tiger.png using matplotlib PathPatch +
Path([exterior, *interiors]) so interior holes render accurately.

Two side-by-side panels:
  Left:  Parcels colored by tax-roll link status (linked vs unlabeled/unmatched)
         over TIGER 2024 cousub, AREAWATER, and roads.
  Right: Parcels colored by home sheet (R01..R13, U01..U21, U09A) with sheet
         labels over TIGER cousub, AREAWATER, and roads.
"""
from __future__ import annotations
import colorsys
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import shape
import config as C
import geo_utils as G


def _geom_to_path(geom) -> Path | None:
    """Build a compound matplotlib Path containing exterior + all interior rings."""
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    verts, codes = [], []
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        for ring, is_ext in [(pg.exterior, True)] + [(h, False) for h in pg.interiors]:
            coords = np.asarray(ring.coords, dtype=float)
            if len(coords) < 3:
                continue
            # Ensure proper orientation for matplotlib even-odd / winding fill:
            # exterior CCW, holes CW.
            x, y = coords[:, 0], coords[:, 1]
            signed_area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
            if (is_ext and signed_area < 0) or (not is_ext and signed_area > 0):
                coords = coords[::-1]
            c = np.full(len(coords), Path.LINETO, dtype=np.uint8)
            c[0] = Path.MOVETO
            c[-1] = Path.CLOSEPOLY
            verts.append(coords)
            codes.append(c)
    if not verts:
        return None
    return Path(np.vstack(verts), np.concatenate(codes))


def _plot_roads(ax, roads_utm):
    for f in roads_utm["features"]:
        g = shape(f["geometry"])
        lines = g.geoms if g.geom_type == "MultiLineString" else [g]
        for ls in lines:
            if ls.geom_type == "LineString":
                xs, ys = ls.xy
                ax.plot(xs, ys, color="#333333", linewidth=0.35, alpha=0.45, zorder=4)


def _plot_water(ax, water_utm):
    p = _geom_to_path(water_utm)
    if p is not None:
        ax.add_patch(PathPatch(p, facecolor="#a6d4f2", edgecolor="#3f7fa8", linewidth=0.4, zorder=1))


def _plot_cousub(ax, cou_utm):
    p = _geom_to_path(cou_utm)
    if p is not None:
        ax.add_patch(PathPatch(p, facecolor="none", edgecolor="#111111", linewidth=1.2, linestyle="-", zorder=6))


def main():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    roads_path = os.path.join(C.REF_DIR, "otisfield_roads_utm19n.geojson")
    roads = json.load(open(roads_path)) if os.path.exists(roads_path) else {"features": []}

    val_path = os.path.join(C.QA_DIR, "validation_report.json")
    val = json.load(open(val_path)) if os.path.exists(val_path) else {}

    fig, axes = plt.subplots(1, 2, figsize=(16, 11.5), dpi=160)
    minx, miny, maxx, maxy = cou.buffer(350).bounds

    sheets = sorted({f["properties"].get("source_sheet") or f["properties"].get("sheet") for f in feats})
    s_colors = {}
    for i, s in enumerate(sheets):
        h = (i * 0.61803398875) % 1.0
        sat = 0.85 if s.startswith("U") else 0.55
        v = 0.90 if s.startswith("U") else 0.85
        s_colors[s] = colorsys.hsv_to_rgb(h, sat, v)

    sheet_pts = {s: [] for s in sheets}
    n_linked = 0
    for f in feats:
        p = f["properties"]
        g = G.to_utm(shape(f["geometry"]))
        path = _geom_to_path(g)
        if path is None:
            continue
        linked = p.get("tax_account") is not None
        if linked:
            n_linked += 1
        fc = "#2f9e44" if linked else "#f0ad4e"
        axes[0].add_patch(PathPatch(path, facecolor=fc, edgecolor="#1b4332" if linked else "#7a4f01",
                                    linewidth=0.22, alpha=0.78, zorder=2))
        s = p.get("source_sheet") or p.get("sheet")
        sc = s_colors[s]
        axes[1].add_patch(PathPatch(path, facecolor=sc, edgecolor="#222222",
                                    linewidth=0.2, alpha=0.78, zorder=2))
        sheet_pts[s].append((g.centroid.x, g.centroid.y))

    for ax in axes:
        _plot_water(ax, water)
        _plot_roads(ax, roads)
        _plot_cousub(ax, cou)
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    for s, pts in sheet_pts.items():
        if pts:
            mx = float(np.median([x for x, _ in pts]))
            my = float(np.median([y for _, y in pts]))
            axes[1].text(mx, my, s, fontsize=6.5 if s.startswith("U") else 8.5,
                         fontweight="bold", ha="center", va="center", color="black",
                         bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.65, edgecolor="none"),
                         zorder=7)

    # Stats subtitle
    cc = val.get("containment_coverage", {})
    ov = val.get("overlaps", {})
    rl = val.get("tax_roll_linkage", {})
    title = (
        f"Otisfield, ME (GEOID 2301755960) — Tax Maps (2026) + FY27 RE Commitment (Tax Year 2026)\n"
        f"{len(feats)} parcels | {n_linked} linked polygons | "
        f"{rl.get('linked_accounts', 0)}/{rl.get('mapped_accounts', 1953)} accts ({rl.get('linked_value_pct_of_mapped', 0)}% mapped val) | "
        f"Land cov: {cc.get('coverage_pct_of_land', 0)}% | Contained: {cc.get('containment_pct_inside_cousub', 0)}% | "
        f"Overlaps >1m²: {ov.get('overlapping_pairs_gt_1m2', 0)}"
    )
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    axes[0].set_title(f"Tax-Roll Link Status (green={n_linked} linked, amber={len(feats)-n_linked} unlabeled)", fontsize=10.5)
    axes[1].set_title(f"Parcels by Home Sheet ({len(sheets)} sheets) + TIGER Roads & Water", fontsize=10.5)

    # Compact legend on panel 0
    leg = [
        PathPatch(Path([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]), facecolor="#2f9e44", edgecolor="#1b4332", label="Linked to FY27 RE Roll"),
        PathPatch(Path([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]), facecolor="#f0ad4e", edgecolor="#7a4f01", label="Unlabeled / Unmatched"),
        PathPatch(Path([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]), facecolor="#a6d4f2", edgecolor="#3f7fa8", label="TIGER AREAWATER"),
    ]
    axes[0].legend(handles=leg, loc="lower left", fontsize=8.5, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
