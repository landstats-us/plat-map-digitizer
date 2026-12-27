"""Stage 6: independently validate output/waldo/parcels.geojsonl, write
output/waldo/validation_report.json, and render a hole-aware PathPatch QA plot.
"""
from __future__ import annotations
import json
import os
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON


def _render_qa_plot(feats: list[dict], cousub, out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch, Patch

    def poly_to_pathpatch(poly, fc, ec, lw, alpha):
        verts = []
        codes = []
        for ring in [poly.exterior, *poly.interiors]:
            pts = np.asarray(ring.coords, dtype=np.float64)
            verts.append(pts)
            c = np.full(len(pts), MplPath.LINETO, dtype=np.uint8)
            c[0] = MplPath.MOVETO
            c[-1] = MplPath.CLOSEPOLY
            codes.append(c)
        path = MplPath(np.vstack(verts), np.concatenate(codes))
        return PathPatch(path, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha)

    fig, ax = plt.subplots(figsize=(14, 13), dpi=160)
    for f in feats:
        p = f["properties"]
        g = shape(f["geometry"])
        match = p["tax_roll_match"]
        if match in ("exact", "loose"):
            fc, ec, lw, al = "#4daf4a", "#1f4e1f", 0.35, 0.72
        elif match == "utility":
            fc, ec, lw, al = "#377eb8", "#103b66", 0.6, 0.85
        elif p["parcelid"] == "RR-ROW":
            fc, ec, lw, al = "#984ea3", "#4a1f52", 0.5, 0.80
        else:
            fc, ec, lw, al = "#e41a1c", "#7a0c0e", 0.55, 0.82
        polys = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for poly in polys:
            ax.add_patch(poly_to_pathpatch(poly, fc, ec, lw, al))

    bx, by = cousub.exterior.xy
    ax.plot(bx, by, color="#111111", linewidth=1.4, label="TIGER cousub boundary")
    minx, miny, maxx, maxy = cousub.bounds
    pad_x = (maxx - minx) * 0.03
    pad_y = (maxy - miny) * 0.03
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_aspect(1.0 / np.cos(np.radians((miny + maxy) / 2.0)))
    ax.set_title("Town of Waldo, ME — Reconciled 2026 Parcel Coverage (hole-aware PathPatch)", fontsize=13)
    ax.set_xlabel("Longitude (WGS84)")
    ax.set_ylabel("Latitude (WGS84)")

    n_tax = sum(1 for f in feats if f["properties"]["tax_roll_match"] in ("exact", "loose"))
    n_util = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "utility")
    n_rr = sum(1 for f in feats if f["properties"]["parcelid"] == "RR-ROW")
    n_unm = len(feats) - n_tax - n_util - n_rr
    legend_handles = [
        Patch(facecolor="#4daf4a", edgecolor="#1f4e1f", alpha=0.72, label=f"Linked tax parcels ({n_tax})"),
        Patch(facecolor="#377eb8", edgecolor="#103b66", alpha=0.85, label=f"Utility fee corridors: MEC & CMP ({n_util})"),
        Patch(facecolor="#984ea3", edgecolor="#4a1f52", alpha=0.80, label=f"Railroad / CMP easement ROW ({n_rr})"),
        Patch(facecolor="#e41a1c", edgecolor="#7a0c0e", alpha=0.82, label=f"Unmatched / exempt / cemetery ({n_unm})"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.92)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    tax_roll = json.load(open(TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_area = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside_area / max(1e-9, tot_ac)

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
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
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    loose_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "loose")
    util_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "utility")

    linked_accts = set()
    for f in linked_feats:
        linked_accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    non_util_accts = [r for r in tax_roll["records"] if r["map_lots"]]
    unlinked_all = [r for r in tax_roll["records"] if r["account"] not in linked_accts]
    unlinked_non_util = [r for r in non_util_accts if r["account"] not in linked_accts]
    mappable_val = total_book_val - sum(r["total_value"] for r in tax_roll["records"] if not r["map_lots"] and r["taxacres"] is None)

    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_multi_lot")
    ]
    ratios = [r for r in all_ratios if 0.2 <= r <= 5.0]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33)

    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        by_sheet[s] = {
            "parcels": len(sub),
            "calcacres": round(sum(f["properties"]["calcacres"] for f in sub), 2),
            "with_lot": sum(1 for f in sub if f["properties"]["lot"]),
            "tax_linked": sum(1 for f in sub if f["properties"]["tax_account"] is not None),
        }

    report = {
        "town": "Waldo, ME",
        "geoid": C.COSUBFP,
        "tax_year": tax_roll["year"],
        "tax_roll_reconciled": tax_roll["reconciled"],
        "tax_roll_url": tax_roll["source_url"],
        "parcels": len(feats),
        "invalid_or_empty": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 4),
        "total_calc_acres": round(tot_ac, 2),
        "tiger_cousub_acres": round(cousub_ac, 2),
        "acres_vs_aland_pct": round(100.0 * tot_ac / cousub_ac, 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "linked_parcels": len(linked_feats),
        "linked_parcels_pct": round(100.0 * len(linked_feats) / len(feats), 2),
        "match_counts": {"exact": exact_n, "loose": loose_n, "utility": util_n, "unmatched": len(feats) - len(linked_feats)},
        "linked_accounts": len(linked_accts),
        "total_accounts": tax_roll["n_accounts"],
        "parcel_accounts_linked": len(non_util_accts) - len(unlinked_non_util),
        "parcel_accounts_total": len(non_util_accts),
        "linked_assessment_usd": linked_val,
        "total_assessment_usd": total_book_val,
        "linked_assessment_pct": round(100.0 * linked_val / total_book_val, 2),
        "linked_mappable_assessment_pct": round(100.0 * linked_val / mappable_val, 2),
        "area_ratio_1lot": {
            "n": len(all_ratios),
            "median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
            "p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
            "p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
            "within_25pct": within_25,
            "within_25pct_pct": round(100.0 * within_25 / max(1, len(all_ratios)), 1),
        },
        "by_sheet": by_sheet,
        "unlinked_accounts": [
            {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "taxacres": r["taxacres"], "total_value": r["total_value"], "owner": r["owner"]}
            for r in unlinked_all
        ],
    }

    report_path = os.path.join(C.OUTPUT_DIR, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    qa_path = os.path.join(C.QA_DIR, "waldo_parcels_qa.png")
    _render_qa_plot(feats, cousub, qa_path)

    print(f"Parcels:           {len(feats)}")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment:       {containment_pct:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/len(feats):.1f}%)")
    print(
        f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels ({100*len(linked_feats)/len(feats):.2f}%) "
        f"(exact={exact_n}, loose={loose_n}, utility={util_n})"
    )
    print(
        f"Accounts linked:   {len(linked_accts)}/{tax_roll['n_accounts']} total "
        f"({100*len(linked_accts)/tax_roll['n_accounts']:.2f}%) | "
        f"parcel accts: {len(non_util_accts)-len(unlinked_non_util)}/{len(non_util_accts)}"
    )
    print(
        f"Assessment linked: ${linked_val:,.0f} / ${total_book_val:,.0f} "
        f"({100*linked_val/total_book_val:.2f}% total, "
        f"{100*linked_val/mappable_val:.2f}% excl. pipeline easements)"
    )
    if all_ratios:
        print(
            f"Area ratio (1-lot): n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )
    if ratios:
        print(f"Area ratio (0.2-5): n={len(ratios)} med={np.median(ratios):.3f}")

    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        d = by_sheet[s]
        print(f"  map_{s}: {d['parcels']:3d} parcels  {d['calcacres']:7.1f} ac  lot={d['with_lot']:3d}  tax_linked={d['tax_linked']:3d}")

    print(f"\nUnlinked commitment-book accounts ({len(unlinked_all)}):")
    for r in unlinked_all:
        print(f"  acct={r['account']:3d} ml={str(r['map_lot_raw']):12s} ac={str(r['taxacres']):6s} val=${r['total_value']:>9,} owner={r['owner']}")
    print(f"\nWrote {report_path}")
    print(f"Wrote {qa_path}")


if __name__ == "__main__":
    main()
