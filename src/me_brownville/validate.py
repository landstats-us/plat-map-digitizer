"""Validate Brownville, ME digitized parcels against TIGER boundary & 2026 commitment book,
and generate qa/brownville/validation_report.json + qa/brownville/final_parcels_vs_tiger.png.
"""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from shapely import STRtree
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON

ACRES_PER_M2 = 1.0 / 4046.8564224


def _poly_patches(geom, **kw):
    patches = []
    subs = geom.geoms if hasattr(geom, "geoms") else [geom]
    for p in subs:
        if p.geom_type != "Polygon":
            continue
        patches.append(MplPolygon(list(p.exterior.coords), closed=True))
    return PatchCollection(patches, **kw)


def validate():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    tiger_utm = G.load_cousub_utm()
    roll = json.load(open(TAX_ROLL_JSON))
    geoms_utm = [G.to_utm(shape(f["geometry"])) for f in feats]
    tree = STRtree(geoms_utm)

    # Validity / empty / overlaps / holes
    n_invalid = sum(1 for f in feats if not shape(f["geometry"]).is_valid)
    n_empty = sum(1 for f in feats if shape(f["geometry"]).is_empty)
    overlaps = []
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            if g.intersects(geoms_utm[j]):
                a = g.intersection(geoms_utm[j]).area
                if a > 0.5:
                    overlaps.append({
                        "a": feats[i]["properties"]["parcelid"],
                        "b": feats[j]["properties"]["parcelid"],
                        "area_m2": round(a, 2),
                    })
    holes = []
    for f, g in zip(feats, geoms_utm):
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            for h in p.interiors:
                ha = Polygon(h).area
                if ha > 10.0:
                    holes.append({"parcelid": f["properties"]["parcelid"], "hole_m2": round(ha, 1), "hole_ac": round(ha * ACRES_PER_M2, 2)})

    # Coverage vs TIGER
    u_parcels = unary_union(geoms_utm).buffer(0)
    inter_ac = u_parcels.intersection(tiger_utm).area * ACRES_PER_M2
    union_ac = u_parcels.union(tiger_utm).area * ACRES_PER_M2
    tiger_ac = tiger_utm.area * ACRES_PER_M2
    parcel_union_ac = u_parcels.area * ACRES_PER_M2
    sum_calc_ac = sum(f["properties"]["calcacres"] for f in feats)

    # Tax roll stats
    linked_accts = set()
    n_exact = 0
    n_loose = 0
    n_unm_lbl = 0
    n_unl = 0
    ratios = []
    for f in feats:
        p = f["properties"]
        if p["tax_roll_match"] == "exact":
            n_exact += 1
        elif p["tax_roll_match"] == "loose":
            n_loose += 1
        elif "UNL" in p["parcelid"]:
            n_unl += 1
        else:
            n_unm_lbl += 1
        if p.get("tax_account"):
            linked_accts.add(p["tax_account"])
        for sec in p.get("secondary_accounts") or []:
            linked_accts.add(sec["account"])
        if p.get("taxacres") and p["taxacres"] >= 0.5:
            ratios.append(p["calcacres"] / p["taxacres"])
    r_arr = np.array(ratios) if ratios else np.array([1.0])
    missing_accts = [r["canonical_key"] for r in roll["records"] if r["account"] not in linked_accts]

    # Unique parcelids
    pids = [f["properties"]["parcelid"] for f in feats]
    assert len(pids) == len(set(pids)), "Duplicate parcelids!"

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COSUBFP,
        "source_url": C.SOURCE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "maps_count": len(C.ALL_SHEETS),
        "feature_count": len(feats),
        "exact_primary_matches": n_exact,
        "loose_primary_matches": n_loose,
        "unmatched_labeled": n_unm_lbl,
        "unlabeled_faces": n_unl,
        "tax_roll_records": roll["record_count"],
        "tax_roll_reconciled_exact": roll["reconciled"],
        "tax_accounts_linked": len(linked_accts),
        "tax_accounts_linked_pct": round(100.0 * len(linked_accts) / roll["record_count"], 2),
        "missing_tax_accounts": missing_accts,
        "tiger_area_ac": round(tiger_ac, 2),
        "parcel_union_ac": round(parcel_union_ac, 2),
        "sum_calcacres": round(sum_calc_ac, 2),
        "tax_roll_total_acres": roll["total_taxacres"],
        "iou_vs_tiger": round(inter_ac / union_ac, 5),
        "tiger_covered_pct": round(100.0 * inter_ac / tiger_ac, 2),
        "invalid_geoms": n_invalid,
        "empty_geoms": n_empty,
        "overlap_pairs_gt_0_5m2": len(overlaps),
        "overlaps_sample": overlaps[:10],
        "interior_holes_gt_10m2": holes,
        "area_ratio_tax_ge_0_5ac": {
            "n": int(len(r_arr)),
            "median": round(float(np.median(r_arr)), 4),
            "within_10pct": round(float(100.0 * np.mean((r_arr >= 0.9) & (r_arr <= 1.1))), 1),
            "within_20pct": round(float(100.0 * np.mean((r_arr >= 0.8) & (r_arr <= 1.2))), 1),
            "within_35pct": round(float(100.0 * np.mean((r_arr >= 0.65) & (r_arr <= 1.35))), 1),
        },
    }

    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Plot final_parcels_vs_tiger.png (overview + two 1"=100' village zooms!)
    fig, axes = plt.subplots(1, 3, figsize=(21, 8.5), gridspec_kw={"width_ratios": [1.35, 1, 1]})

    matched_g = [g for f, g in zip(feats, geoms_utm) if f["properties"]["tax_roll_match"] != "unmatched"]
    unm_lbl_g = [g for f, g in zip(feats, geoms_utm) if f["properties"]["tax_roll_match"] == "unmatched" and "UNL" not in f["properties"]["parcelid"]]
    unl_g = [g for f, g in zip(feats, geoms_utm) if "UNL" in f["properties"]["parcelid"]]

    def draw_panel(ax, title, bbox=None):
        ax.set_facecolor("#e8f0f6")
        if matched_g:
            ax.add_collection(_poly_patches(unary_union([]), facecolor="none"))
            pc_m = PatchCollection(
                [MplPolygon(list(p.exterior.coords), closed=True) for g in matched_g for p in (g.geoms if hasattr(g, "geoms") else [g])],
                facecolor="#cfe5cf", edgecolor="#2a5a3a", linewidth=0.35 if bbox is None else 0.7, alpha=0.88,
            )
            ax.add_collection(pc_m)
        if unm_lbl_g:
            pc_ul = PatchCollection(
                [MplPolygon(list(p.exterior.coords), closed=True) for g in unm_lbl_g for p in (g.geoms if hasattr(g, "geoms") else [g])],
                facecolor="#ffe08a", edgecolor="#9b6a00", linewidth=0.5, alpha=0.95,
            )
            ax.add_collection(pc_ul)
        if unl_g:
            pc_u = PatchCollection(
                [MplPolygon(list(p.exterior.coords), closed=True) for g in unl_g for p in (g.geoms if hasattr(g, "geoms") else [g])],
                facecolor="#f4a4a4", edgecolor="#9a1e1e", linewidth=0.45, alpha=0.9,
            )
            ax.add_collection(pc_u)
        # TIGER outline
        tx, ty = tiger_utm.exterior.xy
        ax.plot(tx, ty, color="#d62728", linewidth=1.6, linestyle="--", label="TIGER 2302108325")
        if bbox:
            ax.set_xlim(bbox[0], bbox[2])
            ax.set_ylim(bbox[1], bbox[3])
        else:
            bx = tiger_utm.bounds
            pad = 400
            ax.set_xlim(bx[0] - pad, bx[2] + pad)
            ax.set_ylim(bx[1] - pad, bx[3] + pad)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(labelsize=7)

    draw_panel(
        axes[0],
        f"Brownville, ME — {len(feats)} Parcels vs TIGER\n"
        f"Matched: {len(linked_accts)}/{roll['record_count']} ({report['tax_accounts_linked_pct']}%) | "
        f"IoU: {report['iou_vs_tiger']:.4f} | Overlaps: {len(overlaps)}",
    )
    axes[0].legend(loc="lower right", fontsize=8)

    # Zoom 1: Brownville Village (maps 13-16)
    tiles = json.load(open(os.path.join(C.WORK_DIR, "map_index_tiles.json")))
    v1 = unary_union([shape(tiles[s]["geometry_utm"]) for s in ("13", "14", "15", "16")]).bounds
    draw_panel(axes[1], "Zoom: Brownville Village (Maps 13–16, 1\"=100')", (v1[0]-80, v1[1]-80, v1[2]+80, v1[3]+80))

    # Zoom 2: Brownville Jct (maps 17-21)
    v2 = unary_union([shape(tiles[s]["geometry_utm"]) for s in ("17", "18", "19", "20", "21")]).bounds
    draw_panel(axes[2], "Zoom: Brownville Junction (Maps 17–21, 1\"=100')", (v2[0]-80, v2[1]-80, v2[2]+80, v2[3]+80))

    fig.suptitle(
        "Green = Tax-Roll Matched | Amber = Unmatched Labeled | Red = Unlabeled/UNK | Dashed Red = TIGER Boundary",
        fontsize=10, y=0.02,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    validate()
