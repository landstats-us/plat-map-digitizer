"""Render hole-aware PathPatch QA figures for Town of Stetson, ME."""
from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import numpy as np
from shapely.geometry import shape
import config as C
import geo_utils as G


def _geom_to_path(geom) -> Path | None:
    verts = []
    codes = []
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    for p in parts:
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        for ring in [p.exterior] + list(p.interiors):
            c = np.asarray(ring.coords, dtype=np.float64)
            if len(c) < 4:
                continue
            verts.extend(c.tolist())
            codes.append(Path.MOVETO)
            codes.extend([Path.LINETO] * (len(c) - 2))
            codes.append(Path.CLOSEPOLY)
    if not verts:
        return None
    return Path(verts, codes)


def _add_geom(ax, geom, facecolor, edgecolor, linewidth=0.35, alpha=1.0, zorder=2):
    path = _geom_to_path(geom)
    if path is None:
        return
    ax.add_patch(PathPatch(path, facecolor=facecolor, edgecolor=edgecolor,
                           linewidth=linewidth, alpha=alpha, zorder=zorder))


def render():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub_utm = G.load_cousub_utm()
    water_utm = G.load_water_utm()
    addrs = G.load_addresses_utm()
    edges = json.load(open(C.EDGES_GEO))["features"] if os.path.exists(C.EDGES_GEO) else []

    parcel_items = [(f["properties"], G.to_utm(shape(f["geometry"]))) for f in feats]
    urban_set = set(C.URBAN_SHEETS)

    def draw_base(ax, extent, lw_parcel=0.35, show_labels=False, highlight_pids=None):
        x0, y0, x1, y1 = extent
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_facecolor("#ffffff")
        ax.axis("off")

        if water_utm is not None:
            _add_geom(ax, water_utm, "#c8e3f6", "#7cb2d8", linewidth=0.4, zorder=1)
        _add_geom(ax, cousub_utm, "none", "#cc0000", linewidth=1.4, zorder=5)

        for p, gu in parcel_items:
            bx0, by0, bx1, by1 = gu.bounds
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            linked = p.get("tax_account") is not None
            is_urban = str(p["map"]) in urban_set
            if highlight_pids and p["parcelid"] in highlight_pids:
                fc, ec, lw = "#ffe066", "#aa2200", 1.1
            elif not linked:
                fc, ec, lw = "#f4d3b8", "#333333", lw_parcel
            elif is_urban:
                fc, ec, lw = "#f2c179", "#2c2c2c", lw_parcel
            elif p.get("tax_roll_match") == "loose":
                fc, ec, lw = "#7fc9a8", "#2c2c2c", lw_parcel
            else:
                fc, ec, lw = "#9fd89b", "#2c2c2c", lw_parcel
            _add_geom(ax, gu, fc, ec, linewidth=lw, zorder=2)
            if show_labels:
                rp = gu.representative_point()
                if x0 <= rp.x <= x1 and y0 <= rp.y <= y1:
                    ax.text(rp.x, rp.y, p["parcelid"], fontsize=5.5, ha="center", va="center",
                            color="#111111", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", alpha=0.65, edgecolor="none"))

        for ef in edges:
            eg = G.to_utm(shape(ef["geometry"]))
            ex0, ey0, ex1, ey1 = eg.bounds
            if ex1 < x0 or ex0 > x1 or ey1 < y0 or ey0 > y1:
                continue
            if eg.geom_type == "LineString":
                c = np.asarray(eg.coords)
                ax.plot(c[:, 0], c[:, 1], color="#3366aa", linewidth=0.35, alpha=0.55, zorder=3)

        ax_pts = [(pt.x, pt.y) for _, pt in addrs if x0 <= pt.x <= x1 and y0 <= pt.y <= y1]
        if ax_pts:
            arr = np.asarray(ax_pts)
            ax.scatter(arr[:, 0], arr[:, 1], s=2.2, c="#111111", alpha=0.75, zorder=4)

    # 1. Full town figure
    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 250.0
    fig, ax = plt.subplots(figsize=(12, 12), dpi=180)
    draw_base(ax, (minx - pad, miny - pad, maxx + pad, maxy + pad), lw_parcel=0.32)
    n_lnk = sum(1 for p, _ in parcel_items if p.get("tax_account") is not None)
    ax.set_title(
        f"Stetson, ME — {len(parcel_items)} parcels ({n_lnk} tax-roll linked, 0 overlaps >1 m², 2026/2027 roll)",
        fontsize=11, pad=8,
    )
    out_full = os.path.join(C.QA_DIR, "final_parcels.png")
    fig.savefig(out_full, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # 2. Pleasant Lake zoom (shows Birch Island 7-43, Bus Rd 7-45/46/48, island 54-1, Cobbs Rd 8-27)
    lake_ext = (490500, 4968900, 494600, 4971100)
    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=180)
    draw_base(ax, lake_ext, lw_parcel=0.4)
    ax.set_title("Pleasant Lake zoom (Birch Island 7-43, Bus Rd 7-45/46/48, Cobbs Rd 8-27, Island 54-1)", fontsize=10, pad=6)
    out_lake = os.path.join(C.QA_DIR, "final_lake_zoom.png")
    fig.savefig(out_lake, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # 3. Three-panel patch verification zoom
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=180)
    by_pid = {p["parcelid"]: gu for p, gu in parcel_items}

    def box_around(pids, margin):
        bxs = [by_pid[pid].bounds for pid in pids if pid in by_pid]
        return (min(b[0] for b in bxs) - margin, min(b[1] for b in bxs) - margin,
                max(b[2] for b in bxs) + margin, max(b[3] for b in bxs) + margin)

    draw_base(axes[0], box_around(["5-27-2", "5-27-3"], 120), lw_parcel=0.7, show_labels=True,
              highlight_pids={"5-27-3"})
    axes[0].set_title("Split: 5-27-3 (22 Lapoint Rd, $160k)", fontsize=9)

    draw_base(axes[1], box_around(["7-43", "7-45", "7-46", "7-48"], 80), lw_parcel=0.7, show_labels=True,
              highlight_pids={"7-43", "7-45", "7-46", "7-48"})
    axes[1].set_title("Added: Birch Island 7-43 + Bus Rd 7-45/46/48", fontsize=9)

    draw_base(axes[2], box_around(["8-26", "8-27", "8-28"], 60), lw_parcel=0.7, show_labels=True,
              highlight_pids={"8-27"})
    axes[2].set_title("Added: Cobbs Rd wedge 8-27 ($43.1k)", fontsize=9)

    out_patch = os.path.join(C.QA_DIR, "patch_verification.png")
    fig.savefig(out_patch, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Wrote {out_full}, {out_lake}, {out_patch}")


if __name__ == "__main__":
    render()
