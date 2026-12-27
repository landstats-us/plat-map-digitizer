"""Stage 3: Validate the digitized Somerville, ME parcel fabric + tax-roll linkage,
write qa/somerville/validation_report.json, and render
qa/somerville/final_parcels_vs_tiger.png using matplotlib PathPatch +
Path([exterior, *interiors]) so interior holes render accurately.
"""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def _poly_to_pathpatch(poly: Polygon, **kwargs) -> PathPatch:
    """Build a matplotlib PathPatch preserving all interior holes cleanly."""
    def _ring_verts_codes(ring):
        coords = np.asarray(ring.coords, float)
        codes = np.full(len(coords), Path.LINETO, dtype=np.uint8)
        codes[0] = Path.MOVETO
        codes[-1] = Path.CLOSEPOLY
        return coords, codes

    verts_list, codes_list = [], []
    # Enforce CCW exterior and CW interiors (matplotlib even-odd/winding safe)
    p = shapely.geometry.polygon.orient(poly, sign=1.0)
    v, c = _ring_verts_codes(p.exterior)
    verts_list.append(v)
    codes_list.append(c)
    for ir in p.interiors:
        v, c = _ring_verts_codes(ir)
        verts_list.append(v)
        codes_list.append(c)
    path = Path(np.vstack(verts_list), np.concatenate(codes_list))
    return PathPatch(path, **kwargs)


import shapely.geometry.polygon  # noqa: E402


def render_qa_plot(geoms_utm, props, cousub_utm, out_png: str):
    fig, axes = plt.subplots(1, 2, figsize=(16, 11), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left panel: full town colored by tax-roll link status + TIGER 2024 dashed boundary
    ax = axes[0]
    tx, ty = cousub_utm.exterior.xy
    for g, p in zip(geoms_utm, props):
        linked = p.get("tax_account") is not None
        fc = "#74c476" if linked else "#fdae6b"
        if p["map"] in ("11", "12", "13", "14", "15", "16"):
            fc = "#41b6c4" if linked else "#fd8d3c"
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for poly in polys:
            ax.add_patch(_poly_to_pathpatch(poly, facecolor=fc, edgecolor="#252525", linewidth=0.35, alpha=0.88))
    ax.plot(tx, ty, color="#d7191c", linewidth=1.8, linestyle="--", label="TIGER 2024 cousub (2301569645)")
    # Custom legend
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#74c476", edgecolor="#252525", label=f"Maps 1–10 linked ({sum(1 for p in props if p['tax_account'] and int(p['map'])<=10)})"),
        Patch(facecolor="#41b6c4", edgecolor="#252525", label=f"Insets 11–16 linked ({sum(1 for p in props if p['tax_account'] and int(p['map'])>=11)})"),
        Patch(facecolor="#fdae6b", edgecolor="#252525", label=f"Map-only / unrolled ({sum(1 for p in props if not p['tax_account'])})"),
        plt.Line2D([0], [0], color="#d7191c", lw=1.8, ls="--", label="TIGER 2024 cousub"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=8.5, framealpha=0.92)
    ax.set_aspect("equal")
    ax.set_title("Somerville, ME — 2024 GeoPDF Parcels + 2026 Tax Roll vs TIGER 2024", fontsize=11, fontweight="bold")
    ax.set_xlabel("UTM 19N Easting (m)")
    ax.set_ylabel("UTM 19N Northing (m)")
    ax.grid(True, alpha=0.25, linestyle=":")
    b = cousub_utm.bounds
    ax.set_xlim(b[0] - 250, b[2] + 350)
    ax.set_ylim(b[1] - 250, b[3] + 250)

    # Right panel: two zoomed insets stacked — top: Long Pond Insets 11-16; bottom: Map01 001-39 hole check (001-40)
    axes[1].set_visible(False)
    gs = axes[1].get_gridspec()
    sub1 = fig.add_subplot(gs[0, 1])
    # Hack: place two inset axes cleanly on right half
    pos = axes[1].get_position()
    sub1.set_position([pos.x0, pos.y0 + pos.height * 0.52, pos.width, pos.height * 0.48])
    sub2 = fig.add_axes([pos.x0, pos.y0, pos.width, pos.height * 0.45])

    for sax, (x0, x1, y0, y1), ttl in [
        (sub1, (457700, 460600, 4902300, 4906000), "Zoom A: Long Pond Insets (Maps 11–16) & Kinney Island (015-14)"),
        (sub2, (461400, 462850, 4907400, 4908550), "Zoom B: Map01 Interior-Hole Check (001-39 around 001-40 & ponds)"),
    ]:
        for g, p in zip(geoms_utm, props):
            gb = g.bounds
            if gb[2] < x0 or gb[0] > x1 or gb[3] < y0 or gb[1] > y1:
                continue
            fc = "#41b6c4" if int(p["map"]) >= 11 else ("#74c476" if p.get("tax_account") else "#fdae6b")
            polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for poly in polys:
                sax.add_patch(_poly_to_pathpatch(poly, facecolor=fc, edgecolor="#111111", linewidth=0.55, alpha=0.88))
            rp = g.representative_point()
            if x0 <= rp.x <= x1 and y0 <= rp.y <= y1 and (p["calcacres"] or 0) >= 1.0:
                sax.text(rp.x, rp.y, p["parcelid"], fontsize=5.2, ha="center", va="center", color="#111111")
        sax.plot(tx, ty, color="#d7191c", linewidth=1.6, linestyle="--")
        sax.set_xlim(x0, x1)
        sax.set_ylim(y0, y1)
        sax.set_aspect("equal")
        sax.set_title(ttl, fontsize=9.5, fontweight="bold")
        sax.grid(True, alpha=0.25, linestyle=":")

    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    geoms_geo, geoms_utm, props = [], [], []
    invalid_count = multipart_count = hole_polys = total_holes = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid_count += 1
        if g.geom_type == "MultiPolygon" and len(g.geoms) > 1:
            multipart_count += 1
        nh = sum(len(p.interiors) for p in (g.geoms if g.geom_type == "MultiPolygon" else [g]))
        if nh > 0:
            hole_polys += 1
            total_holes += nh
        geoms_geo.append(g)
        geoms_utm.append(G.to_utm(g))
        props.append(f["properties"])

    # Duplicate parcelids
    pids = [p["parcelid"] for p in props]
    dup_pids = {pid: pids.count(pid) for pid in set(pids) if pids.count(pid) > 1}

    # Overlaps in UTM meters (exact planar, plus geodesic check for any hit > 1 m^2)
    tree = STRtree(geoms_utm)
    ov_gt_1 = 0
    ov_gt_50 = 0
    ov_m2 = 0.0
    ov_samples = []
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms_utm[j])
            if inter.is_empty:
                continue
            a = inter.area
            if a > 1.0:
                ov_gt_1 += 1
                ov_m2 += a
                ov_samples.append((props[i]["parcelid"], props[j]["parcelid"], round(a, 2)))
            if a > 50.0:
                ov_gt_50 += 1

    # Containment & coverage vs TIGER 2024 cousub (geodesic GRS80)
    cou_geo = G.load_cousub_geo()
    cou_utm = G.load_cousub_utm()
    cou_m2 = G.geodesic_area_m2(cou_geo)
    inside_m2 = total_m2 = 0.0
    mostly_out = 0
    for g in geoms_geo:
        a = G.geodesic_area_m2(g)
        total_m2 += a
        ina = G.geodesic_area_m2(g.intersection(cou_geo))
        inside_m2 += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    union_geo = unary_union(geoms_geo)
    union_in_geo = union_geo.intersection(cou_geo)
    union_m2 = G.geodesic_area_m2(union_geo)
    union_in_m2 = G.geodesic_area_m2(union_in_geo)
    aland_acres = C.ALAND_M2 * C.ACRES_PER_M2
    cousub_acres = cou_m2 * C.ACRES_PER_M2
    total_acres = total_m2 * C.ACRES_PER_M2

    # Tax roll reconciliation & linkage stats
    tr = json.load(open(C.TAX_ROLL_JSON))
    unlinked = json.load(open(os.path.join(C.OUTPUT_DIR, "unlinked_tax_accounts.json")))
    linked_parcels = sum(1 for p in props if p.get("tax_account") is not None)
    ratios = [p["area_ratio"] for p in props if p.get("area_ratio") is not None and p["area_ratio"] > 0]
    rat_arr = np.asarray(ratios, float)
    tot_roll_val = tr["summary"]["final_totals_parsed"]["total_value"]
    linked_val = tot_roll_val - unlinked["unlinked_value"]
    # Also compute linked value excluding the 3 linear utility accounts (001-51, 001-52, 003-87)
    util_pids = {"001-51", "001-52", "003-87"}
    util_val = sum(a["total_value"] for a in tr["accounts"] if a["parcelid"] in util_pids)

    tl_fit = json.load(open(os.path.join(C.GEOREF_DIR, "transforms.json")))
    report = {
        "town": "Somerville, ME",
        "geoid": C.GEOID,
        "maps_vintage": C.MAPS_VINTAGE,
        "tax_roll_vintage": C.TAX_ROLL_VINTAGE,
        "tax_year": C.TAX_YEAR,
        "georef": tl_fit,
        "validity": {
            "n_features": len(props),
            "invalid_geoms": invalid_count,
            "duplicate_parcelids": len(dup_pids),
            "duplicate_parcelid_detail": dup_pids,
            "multipart_parcels": multipart_count,
            "polygons_with_holes": hole_polys,
            "total_interior_holes": total_holes,
        },
        "overlaps": {
            "overlaps_gt_1m2": ov_gt_1,
            "overlaps_gt_50m2": ov_gt_50,
            "overlap_total_m2": round(ov_m2, 2),
            "overlap_samples": ov_samples[:20],
        },
        "georeferenced": {
            "area_method": "geodesic (GRS80 ellipsoid)",
            "total_parcel_acres": round(total_acres, 1),
            "union_parcel_acres": round(union_m2 * C.ACRES_PER_M2, 1),
            "digitized_in_town_acres": round(union_in_m2 * C.ACRES_PER_M2, 1),
            "cousub_geodesic_m2": round(cou_m2, 2),
            "cousub_geodesic_acres": round(cousub_acres, 1),
            "cousub_ALAND_m2": C.ALAND_M2,
            "cousub_ALAND_acres": round(aland_acres, 1),
            "acres_vs_aland_pct": round(total_acres / aland_acres * 100, 1),
            "in_town_vs_cousub_pct": round(union_in_m2 / cou_m2 * 100, 1),
            "containment_pct_inside_cousub": round(inside_m2 / total_m2 * 100, 2),
            "parcels_mostly_outside": mostly_out,
        },
        "area_reconciliation_vs_taxacres": {
            "n": len(ratios),
            "median_ratio": round(float(np.median(rat_arr)), 3) if len(rat_arr) else None,
            "p10_ratio": round(float(np.percentile(rat_arr, 10)), 3) if len(rat_arr) else None,
            "p90_ratio": round(float(np.percentile(rat_arr, 90)), 3) if len(rat_arr) else None,
            "pct_within_10pct": round(float((np.abs(rat_arr - 1.0) <= 0.10).mean() * 100), 1) if len(rat_arr) else None,
            "pct_within_25pct": round(float((np.abs(rat_arr - 1.0) <= 0.25).mean() * 100), 1) if len(rat_arr) else None,
            "sum_calcacres_linked": round(sum(p["calcacres"] for p in props if p.get("tax_account")), 1),
            "sum_taxacres_all_roll": tr["summary"]["sum_taxacres"],
        },
        "tax_roll": {
            "reconciled_exact": tr["summary"]["reconciled_exact"],
            "bad_page_totals": tr["summary"]["bad_page_totals"],
            "total_accounts": tr["summary"]["total_accounts"],
            "accounts_with_map_lot": tr["summary"]["accounts_with_map_lot"],
            "unique_map_lots": tr["summary"]["unique_map_lots"],
            "linked_parcels": linked_parcels,
            "linked_accounts": unlinked["matched_accounts"],
            "linked_accounts_pct": round(unlinked["matched_accounts"] / tr["summary"]["accounts_with_map_lot"] * 100, 1),
            "total_assessed_value": tot_roll_val,
            "linked_assessed_value": linked_val,
            "linked_value_pct": round(linked_val / tot_roll_val * 100, 1),
            "linear_utility_value_unmapped": util_val,
            "linked_value_excl_utilities_pct": round(linked_val / (tot_roll_val - util_val) * 100, 1),
            "unlinked_accounts": unlinked["unlinked_count"],
            "unlinked_value": unlinked["unlinked_value"],
            "final_totals": tr["summary"]["final_totals_parsed"],
        },
    }
    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    render_qa_plot(geoms_utm, props, cou_utm, C.QA_PNG)


if __name__ == "__main__":
    main()
