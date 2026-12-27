"""Render qa/windsor/final_parcels_vs_tiger.png using matplotlib PathPatch +
Path([exterior, *interiors]) so holes render accurately, overlaid on TIGER cousub,
Maine Lakes, and E911 roads."""
from __future__ import annotations
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.collections import PatchCollection
import numpy as np
from shapely.geometry import shape, Polygon, MultiPolygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import geo_utils as G


def geom_to_patches(geom) -> list[PathPatch]:
    patches = []
    if geom is None or geom.is_empty:
        return patches
    polys = [geom] if isinstance(geom, Polygon) else (list(geom.geoms) if isinstance(geom, MultiPolygon) else [])
    for pg in polys:
        if pg.is_empty or pg.area <= 0:
            continue
        verts = []
        codes = []
        ext = np.asarray(pg.exterior.coords, float)
        verts.append(ext)
        c = np.full(len(ext), Path.LINETO, dtype=np.uint8)
        c[0] = Path.MOVETO
        c[-1] = Path.CLOSEPOLY
        codes.append(c)
        for ring in pg.interiors:
            ir = np.asarray(ring.coords, float)
            if len(ir) < 4:
                continue
            verts.append(ir)
            ci = np.full(len(ir), Path.LINETO, dtype=np.uint8)
            ci[0] = Path.MOVETO
            ci[-1] = Path.CLOSEPOLY
            codes.append(ci)
        path = Path(np.vstack(verts), np.concatenate(codes))
        patches.append(PathPatch(path))
    return patches


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    pad = 300.0

    fig, ax = plt.subplots(figsize=(13, 13), dpi=180)
    ax.set_facecolor("#f7f7f5")

    # Lakes (soft blue)
    if os.path.exists(C.MAINE_LAKES):
        lakes = json.load(open(C.MAINE_LAKES))
        lake_patches = []
        for f in lakes["features"]:
            g = G.to_utm(shape(f["geometry"]))
            if g.intersects(cousub.buffer(300)):
                lake_patches.extend(geom_to_patches(g))
        if lake_patches:
            ax.add_collection(PatchCollection(lake_patches, facecolor="#b8dcf2", edgecolor="#6baed6", linewidth=0.5, alpha=0.8, zorder=1))

    # Parcels colored by link status
    linked_p, unlinked_p, urban_p = [], [], []
    for f in feats:
        p = f["properties"]
        g = G.to_utm(shape(f["geometry"]))
        ps = geom_to_patches(g)
        if p.get("tax_account") is not None:
            if (p.get("source_sheet") or "").startswith("U"):
                urban_p.extend(ps)
            else:
                linked_p.extend(ps)
        else:
            unlinked_p.extend(ps)

    if unlinked_p:
        ax.add_collection(PatchCollection(unlinked_p, facecolor="#f4c7a1", edgecolor="#7f4f24", linewidth=0.35, alpha=0.78, zorder=2))
    if linked_p:
        ax.add_collection(PatchCollection(linked_p, facecolor="#9fd3a6", edgecolor="#1b4332", linewidth=0.35, alpha=0.78, zorder=3))
    if urban_p:
        ax.add_collection(PatchCollection(urban_p, facecolor="#6baed6", edgecolor="#08306b", linewidth=0.4, alpha=0.85, zorder=4))

    # E911 roads (thin dark lines)
    if os.path.exists(C.E911_ROADS):
        roads = json.load(open(C.E911_ROADS))
        for f in roads["features"]:
            g = G.to_utm(shape(f["geometry"]))
            if not g.intersects(cousub.buffer(150)):
                continue
            lines = [g] if g.geom_type == "LineString" else (list(g.geoms) if g.geom_type == "MultiLineString" else [])
            for ln in lines:
                xs, ys = ln.xy
                ax.plot(xs, ys, color="#444444", linewidth=0.45, alpha=0.55, zorder=5)

    # TIGER cousub boundary
    cb_x, cb_y = cousub.exterior.xy
    ax.plot(cb_x, cb_y, color="#cc0000", linewidth=2.0, linestyle="-", zorder=6, label="TIGER 2024 Cousub (2301186165)")

    # Legend proxies
    from matplotlib.patches import Patch
    n_tot = len(feats)
    n_link = sum(1 for f in feats if f["properties"].get("tax_account") is not None)
    tot_ac = sum(f["properties"].get("calcacres") or 0 for f in feats)
    handles = [
        Patch(facecolor="#9fd3a6", edgecolor="#1b4332", label=f"Rural linked to FY27 roll ({n_link - sum(1 for f in feats if f['properties'].get('tax_account') is not None and (f['properties'].get('source_sheet') or '').startswith('U'))})"),
        Patch(facecolor="#6baed6", edgecolor="#08306b", label=f"Urban U01-U05 linked ({sum(1 for f in feats if f['properties'].get('tax_account') is not None and (f['properties'].get('source_sheet') or '').startswith('U'))})"),
        Patch(facecolor="#f4c7a1", edgecolor="#7f4f24", label=f"Unlinked parcel / water / exempt ({n_tot - n_link})"),
        Patch(facecolor="#b8dcf2", edgecolor="#6baed6", label="Maine Lakes"),
        plt.Line2D([0], [0], color="#444444", linewidth=1.0, label="E911 Roads"),
        plt.Line2D([0], [0], color="#cc0000", linewidth=2.0, label="TIGER Cousub"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.92)
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal")
    ax.set_title(
        f"Windsor, ME (2301186165) — Re-digitized Parcels vs TIGER Cousub\n"
        f"{n_tot} parcels | {n_link} linked ({n_link/n_tot*100:.1f}%) | {tot_ac:,.1f} ac (TIGER aland: 22,173.4 ac) | EPSG:26919",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("UTM 19N Easting (m)")
    ax.set_ylabel("UTM 19N Northing (m)")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
    out = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
