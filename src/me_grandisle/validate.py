"""Validate final Grand Isle, ME parcels, render final_parcels_vs_tiger.png, and write validation_report.json."""
from __future__ import annotations
import json
import os
import random
from collections import Counter
import numpy as np
from shapely.geometry import shape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.collections import PatchCollection


def _poly_to_path(poly) -> Path:
    verts = []
    codes = []
    for ring in [poly.exterior, *poly.interiors]:
        coords = list(ring.coords)
        if len(coords) < 3:
            continue
        verts.extend(coords)
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(coords) - 2) + [Path.CLOSEPOLY])
    return Path(verts, codes)

import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    town_utm = G.load_town_boundary_utm()
    town_ac = G.area_acres(town_utm)
    edges = G.load_tiger_edges_utm()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"No features found in {C.PARCELS_GEOJSONL}")

    geoms_utm = []
    invalid_n = 0
    empty_n = 0
    hole_slivers = 0
    total_holes = 0
    area_list = []
    tier_cnt = Counter()
    sheet_cnt = Counter()
    pid_cnt = Counter()
    n_labeled = n_owner = n_deed = n_unk = 0

    for ft in feats:
        p = ft["properties"]
        g = G.to_utm(shape(ft["geometry"]))
        if g.is_empty:
            empty_n += 1
        if not g.is_valid:
            invalid_n += 1
            g = g.buffer(0)
        geoms_utm.append(g)
        area_list.append(G.area_acres(g))
        tier_cnt[p.get("tier", "unknown")] += 1
        sheet_cnt[str(p.get("source_sheet", "?"))] += 1
        pid = p.get("parcelid", "")
        if pid and not pid.startswith("UNK_"):
            n_labeled += 1
            pid_cnt[pid] += 1
        else:
            n_unk += 1
        if p.get("owner"):
            n_owner += 1
        if p.get("deed_ref"):
            n_deed += 1
        parts = [g] if g.geom_type == "Polygon" else (list(g.geoms) if hasattr(g, "geoms") else [])
        for part in parts:
            if part.geom_type == "Polygon":
                total_holes += len(part.interiors)
                for r in part.interiors:
                    from shapely.geometry import Polygon
                    if Polygon(r).area < 200.0:
                        hole_slivers += 1

    # Exact pairwise overlap check
    ov_pairs = 0
    tot_ov_m2 = 0.0
    max_ov_m2 = 0.0
    for i in range(len(geoms_utm)):
        gi = geoms_utm[i]
        bi = gi.bounds
        for j in range(i + 1, len(geoms_utm)):
            gj = geoms_utm[j]
            bj = gj.bounds
            if bj[2] < bi[0] or bj[0] > bi[2] or bj[3] < bi[1] or bj[1] > bi[3]:
                continue
            ov = gi.intersection(gj).area
            if ov > 0.01:
                ov_pairs += 1
                tot_ov_m2 += ov
                max_ov_m2 = max(max_ov_m2, ov)

    sum_ac = sum(area_list)
    cov_pct = 100.0 * sum_ac / town_ac
    dups = {k: v for k, v in pid_cnt.items() if v > 1}

    # Check largest parcels (should include 28/1 Allagash Timberlands!)
    top_idx = sorted(range(len(feats)), key=lambda i: -area_list[i])[:8]
    top_parcels = [
        {
            "parcelid": feats[i]["properties"]["parcelid"],
            "owner": feats[i]["properties"].get("owner"),
            "deed_ref": feats[i]["properties"].get("deed_ref"),
            "calcacres": round(area_list[i], 1),
            "sheet": feats[i]["properties"].get("source_sheet"),
        }
        for i in top_idx
    ]

    with open(C.TRANSFORMS_JSON) as f:
        tr = json.load(f)
    georef_summary = {s: {"scale_m_per_pt": round(tr[s]["scale_m_per_pt"], 5),
                          "angle_deg": round(tr[s]["angle_deg"], 3),
                          "metrics": tr[s].get("metrics", {})}
                      for s in C.ALL_SHEETS if s in tr}

    report = {
        "town": C.TOWN_NAME,
        "cosbidfp": C.COUSUB_FULL,
        "county_geoid": C.COUNTY_GEOID,
        "db_table": C.DB_TABLE,
        "official_website": C.OFFICIAL_WEBSITE,
        "maps_url": C.MAPS_PAGE_URL,
        "commitment_url": C.COMMITMENT_URL,
        "map_year": C.MAP_YEAR,
        "total_parcels": len(feats),
        "by_tier": dict(tier_cnt),
        "by_sheet": dict(sorted(sheet_cnt.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)),
        "town_acres_tiger": round(town_ac, 2),
        "sum_parcel_acres": round(sum_ac, 2),
        "coverage_pct": round(cov_pct, 2),
        "invalid_geoms": invalid_n,
        "empty_geoms": empty_n,
        "total_interior_holes": total_holes,
        "interior_hole_slivers_lt_200m2": hole_slivers,
        "overlap_pairs_gt_0_01m2": ov_pairs,
        "total_overlap_m2": round(tot_ov_m2, 4),
        "max_overlap_m2": round(max_ov_m2, 4),
        "labeled_parcelid": n_labeled,
        "labeled_parcelid_pct": round(100.0 * n_labeled / len(feats), 1),
        "unlabeled_count": n_unk,
        "with_owner": n_owner,
        "with_owner_pct": round(100.0 * n_owner / len(feats), 1),
        "with_deed_ref": n_deed,
        "with_deed_ref_pct": round(100.0 * n_deed / len(feats), 1),
        "duplicate_parcelids_count": len(dups),
        "duplicate_parcelids_sample": dict(list(sorted(dups.items(), key=lambda kv: -kv[1]))[:20]),
        "largest_parcels": top_parcels,
        "georef": georef_summary,
    }
    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved", rep_path)
    print(json.dumps({k: v for k, v in report.items() if k not in ("georef", "duplicate_parcelids_sample", "largest_parcels")}, indent=2))

    # Render final_parcels_vs_tiger.png (Full Town + Village Inset Zoom + Lille Zoom)
    fig, axes = plt.subplots(1, 3, figsize=(21, 9))
    rng = random.Random(2018)
    patches, colors = [], []
    for g, ft in zip(geoms_utm, feats):
        is_labeled = not str(ft["properties"]["parcelid"]).startswith("UNK_")
        ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
        base = (rng.uniform(0.35, 0.90), rng.uniform(0.45, 0.92), rng.uniform(0.35, 0.92), 0.72) if is_labeled else (0.95, 0.65, 0.65, 0.85)
        for part in ps:
            patches.append(PathPatch(_poly_to_path(part)))
            colors.append(base)

    for ax in axes:
        ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="#333333", linewidths=0.25, match_original=False))
        # TIGER overlay: rail brown, S1200 red, S1400 dark gray, H3010 cyan
        for props, eg in edges:
            mt = props["mtfcc"]
            if mt == "R1011":
                col, lw, ls = "#7a3b00", 1.1, "--"
            elif mt == "S1200":
                col, lw, ls = "#cc0000", 1.0, "-"
            elif mt == "H3010":
                col, lw, ls = "#0099cc", 0.6, "-"
            elif mt == "S1400":
                col, lw, ls = "#444444", 0.5, ":"
            else:
                continue
            egs = [eg] if eg.geom_type == "LineString" else (list(eg.geoms) if hasattr(eg, "geoms") else [])
            for sub in egs:
                xs, ys = sub.xy
                ax.plot(xs, ys, color=col, lw=lw, ls=ls, alpha=0.8)
        tx, ty = town_utm.exterior.xy
        ax.plot(tx, ty, "k-", lw=1.6)
        ax.set_aspect("equal")

    b = town_utm.bounds
    axes[0].set_xlim(b[0] - 250, b[2] + 250)
    axes[0].set_ylim(b[1] - 250, b[3] + 250)
    axes[0].set_title(
        f"Grand Isle, ME — {len(feats)} parcels ({sum_ac:.0f} / {town_ac:.0f} ac = {cov_pct:.1f}%)\n"
        f"labeled={n_labeled}/{len(feats)} ({100*n_labeled/len(feats):.1f}%), owner={n_owner}, deed={n_deed}",
        fontsize=10,
    )
    axes[1].set_xlim(563300, 564600); axes[1].set_ylim(5238900, 5240200)
    axes[1].set_title("Grand Isle Village (Map 9) vs TIGER Roads/Rail", fontsize=10)
    axes[2].set_xlim(566900, 568200); axes[2].set_ylim(5235800, 5237000)
    axes[2].set_title("Lille Village (Map 12) vs TIGER Roads/Rail", fontsize=10)

    plt.tight_layout()
    png_out = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(png_out, dpi=150)
    plt.close(fig)
    print("Saved", png_out)


if __name__ == "__main__":
    main()
