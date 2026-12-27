"""Independently validate output/winterport/parcels.geojsonl and commitment-book linkage,
write output/winterport/validation_report.json, and render a hole-aware PathPatch QA overview."""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from shapely import STRtree
from shapely.geometry import shape, Polygon, MultiPolygon
import config as C
import geo_utils as G


def _geom_to_path(geom):
    verts, codes = [], []
    polys = [geom] if isinstance(geom, Polygon) else (list(geom.geoms) if isinstance(geom, MultiPolygon) else [])
    for p in polys:
        for ring in [p.exterior] + list(p.interiors):
            coords = list(ring.coords)
            if len(coords) < 3:
                continue
            verts.extend(coords)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(coords) - 2))
            codes.append(MplPath.CLOSEPOLY)
    if not verts:
        return None
    return MplPath(verts, codes)


def _render_qa_overview(feats, cousub, water_geom):
    fig, ax = plt.subplots(figsize=(14, 10), dpi=180)
    ax.set_facecolor("#f4f4f1")

    if water_geom is not None and not water_geom.is_empty:
        wp = _geom_to_path(water_geom.intersection(cousub.buffer(0.005)))
        if wp is not None:
            ax.add_patch(PathPatch(wp, facecolor="#cfe2f3", edgecolor="#6fa8dc", linewidth=0.4, zorder=1))

    for f in feats:
        p = f["properties"]
        g = shape(f["geometry"])
        mp = _geom_to_path(g)
        if mp is None:
            continue
        if p["tax_account_2027"] is not None:
            fc = "#6aa84f" if p["kind"] == "rural" else "#38761d"
        elif p["tax_account_2023"] is not None:
            fc = "#93c47d"
        elif p["lot"]:
            fc = "#f6b26b"
        else:
            fc = "#e06666"
        ax.add_patch(PathPatch(mp, facecolor=fc, edgecolor="#333333", linewidth=0.18, alpha=0.88, zorder=2))

    cp = _geom_to_path(cousub)
    if cp is not None:
        ax.add_patch(PathPatch(cp, facecolor="none", edgecolor="#cc0000", linewidth=1.2, zorder=3))

    # Label each map sheet at centroid of its parcels
    for s in C.ALL_SHEETS:
        sub = [shape(f["geometry"]) for f in feats if f["properties"]["source_sheet"] == s]
        if sub:
            from shapely.ops import unary_union
            pt = unary_union(sub).centroid
            ax.text(pt.x, pt.y, s, fontsize=7 if s.startswith("R") else 5.5,
                    fontweight="bold", ha="center", va="center", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.65, edgecolor="none"), zorder=4)

    minx, miny, maxx, maxy = cousub.bounds
    dx, dy = (maxx - minx) * 0.03, (maxy - miny) * 0.03
    ax.set_xlim(minx - dx, maxx + dx)
    ax.set_ylim(miny - dy, maxy + dy)
    ax.set_aspect(1.0 / max(0.2, np.cos(np.radians((miny + maxy) / 2.0))))
    ax.set_title("Winterport, ME — Hole-Aware QA Overview (PathPatch)", fontsize=12, fontweight="bold")
    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="#6aa84f", edgecolor="#333", label="Rural linked 2026/2027"),
        Patch(facecolor="#38761d", edgecolor="#333", label="Urban linked 2026/2027"),
        Patch(facecolor="#93c47d", edgecolor="#333", label="Linked 2023 only"),
        Patch(facecolor="#f6b26b", edgecolor="#333", label="Labeled, unmatched in roll"),
        Patch(facecolor="#e06666", edgecolor="#333", label="Unlabeled polygon"),
        Patch(facecolor="none", edgecolor="#cc0000", linewidth=1.2, label="TIGER town boundary"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=8, framealpha=0.92)
    ax.axis("off")
    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "georef_overview.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_geojson_geom(C.COUSUB_GEO)
    cousub_ac = G.geodesic_acres(cousub)
    water = G.load_geojson_geom(C.WATER_GEO) if os.path.exists(C.WATER_GEO) else None
    aland_ac = cousub_ac - (G.geodesic_acres(water.intersection(cousub)) if water is not None else 0.0)
    roll23 = json.load(open(C.TAX_ROLL_2023_JSON))
    roll27 = json.load(open(C.TAX_ROLL_2027_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_area = sum(G.geodesic_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside_area / max(1e-9, tot_ac)

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov_m2 = max(max_ov_m2, a_m2)

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    with_owner = sum(1 for f in feats if f["properties"].get("owner"))
    with_val = sum(1 for f in feats if f["properties"].get("total_value") is not None)
    linked23 = [f for f in feats if f["properties"]["tax_account_2023"] is not None]
    linked27 = [f for f in feats if f["properties"]["tax_account_2027"] is not None]

    accts23 = set()
    for f in feats:
        if f["properties"]["tax_account_2023"] is not None:
            accts23.add(f["properties"]["tax_account_2023"])
        for sec in (f["properties"].get("secondary_accounts_2023") or []):
            accts23.add(sec["account"])

    accts27 = set()
    for f in feats:
        if f["properties"]["tax_account_2027"] is not None:
            accts27.add(f["properties"]["tax_account_2027"])
        for sec in (f["properties"].get("secondary_accounts_2027") or []):
            accts27.add(sec["account"])

    rec23 = {r["account"]: r for r in roll23["records"]}
    rec27 = {r["account"]: r for r in roll27["records"]}
    val23 = sum(rec23[a]["total_value"] for a in accts23 if a in rec23)
    tot23 = roll23["final_totals"]["total"]
    val27 = sum(rec27[a]["total_value"] for a in accts27 if a in rec27)
    tot27 = roll27["final_totals"]["total"]

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_partial")
    ]
    ratios_clean = [r for r in ratios if 0.2 <= r <= 5.0]

    print(f"Parcels:             {len(feats)}")
    print(f"Invalid/empty:       {invalid}")
    print(f"Overlaps (>1 m2):    {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Total area:          {tot_ac:.2f} ac / {aland_ac:.2f} ac ALAND ({100*tot_ac/aland_ac:.2f}%) | / {cousub_ac:.2f} ac town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment:         {containment_pct:.4f}%")
    print(f"With lot label:      {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With owner:          {with_owner}/{len(feats)} ({100*with_owner/max(1,len(feats)):.2f}%)")
    print(f"With total_value:    {with_val}/{len(feats)} ({100*with_val/max(1,len(feats)):.2f}%)")
    print(f"With taxacres:       {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Linked 2023-2024:    {len(linked23)}/{len(feats)} parcels | {len(accts23)}/{roll23['with_map_lot']} ml-accts | ${val23:,}/${tot23:,} ({100*val23/tot23:.2f}%)")
    print(f"Linked 2027:         {len(linked27)}/{len(feats)} parcels | {len(accts27)}/{roll27['with_map_lot']} ml-accts | ${val27:,}/${tot27:,} ({100*val27/tot27:.2f}%)")
    within_25 = sum(1 for r in ratios if 0.75 <= r <= 1.33) if ratios else 0
    if ratios:
        print(
            f"Area ratio (all):    n={len(ratios)} med={np.median(ratios):.3f} "
            f"p10={np.percentile(ratios, 10):.3f} p90={np.percentile(ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(ratios)} ({100*within_25/len(ratios):.1f}%)"
        )
    if ratios_clean:
        print(f"Area ratio (0.2-5):  n={len(ratios_clean)} med={np.median(ratios_clean):.3f}")

    by_sheet = {}
    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["source_sheet"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk23 = sum(1 for f in sub if f["properties"]["tax_account_2023"] is not None)
        slk27 = sum(1 for f in sub if f["properties"]["tax_account_2027"] is not None)
        by_sheet[s] = {"parcels": len(sub), "acres": round(sac, 2), "with_lot": slot, "linked_2023": slk23, "linked_2027": slk27}
        print(f"  {s}: {len(sub):3d} parcels  {sac:7.1f} ac  lot={slot:3d}  roll23={slk23:3d}  roll27={slk27:3d}")

    out_png = _render_qa_overview(feats, cousub, water)
    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "geoid": C.COUSUB_FULL,
        "parcels": len(feats),
        "invalid_or_empty": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 3),
        "total_acres": round(tot_ac, 2),
        "aland_acres": round(aland_ac, 2),
        "acres_vs_aland_pct": round(100.0 * tot_ac / max(1e-9, aland_ac), 2),
        "town_total_acres": round(cousub_ac, 2),
        "acres_vs_town_pct": round(100.0 * tot_ac / max(1e-9, cousub_ac), 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "with_lot": with_lot,
        "with_owner": with_owner,
        "with_owner_pct": round(100.0 * with_owner / max(1, len(feats)), 2),
        "with_total_value": with_val,
        "with_total_value_pct": round(100.0 * with_val / max(1, len(feats)), 2),
        "with_taxacres": with_ac,
        "linked_2023_parcels": len(linked23),
        "linked_2023_accounts": len(accts23),
        "roll_2023_with_map_lot": roll23["with_map_lot"],
        "roll_2023_value_linked": val23,
        "roll_2023_value_total": tot23,
        "roll_2023_value_pct": round(100.0 * val23 / max(1, tot23), 2),
        "linked_2027_parcels": len(linked27),
        "linked_2027_accounts": len(accts27),
        "roll_2027_with_map_lot": roll27["with_map_lot"],
        "roll_2027_value_linked": val27,
        "roll_2027_value_total": tot27,
        "roll_2027_value_pct": round(100.0 * val27 / max(1, tot27), 2),
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "area_ratio_p10": round(float(np.percentile(ratios, 10)), 3) if ratios else None,
        "area_ratio_p90": round(float(np.percentile(ratios, 90)), 3) if ratios else None,
        "area_ratio_within_25pct": round(100.0 * within_25 / max(1, len(ratios)), 1) if ratios else None,
        "qa_overview_png": out_png,
        "by_sheet": by_sheet,
    }
    report_path = os.path.join(C.OUTPUT_DIR, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {report_path} and {out_png}")


if __name__ == "__main__":
    main()
