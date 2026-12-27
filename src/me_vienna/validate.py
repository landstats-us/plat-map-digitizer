"""Stage 5: independently validate output/vienna/parcels.geojsonl, enforce
zero-overlap + interior-hole checks, plot qa/vienna/final_parcels_vs_tiger.png,
and write qa/vienna/validation_report.json.
"""
from __future__ import annotations
import json
import os
from collections import Counter
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, shape
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON


def plot_final_vs_tiger(feats: list[dict], cousub_geo, water_geo_fc):
    bdy = G.to_utm(cousub_geo)
    minx, miny, maxx, maxy = bdy.bounds
    pad = 400.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 1600
    sc = W / (maxx - minx)
    H = int(round((maxy - miny) * sc))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_img(coords):
        a = np.asarray(coords, dtype=np.float64)[:, :2]
        return np.column_stack([(a[:, 0] - minx) * sc, H - (a[:, 1] - miny) * sc]).astype(np.int32)

    # Water light blue
    for ft in water_geo_fc["features"]:
        g = G.to_utm(shape(ft["geometry"]))
        mp = G.to_multipolygon(g)
        if mp is not None:
            for p in mp.geoms:
                if p.area >= 3000.0:
                    cv2.fillPoly(canvas, [to_img(p.exterior.coords)], (245, 222, 192))

    # Color parcels by match status / map
    rng = np.random.default_rng(2026)
    map_colors = {m: tuple(int(c) for c in rng.integers(140, 230, size=3)) for m in C.ALL_MAPS}
    for ft in feats:
        pr = ft["properties"]
        g = G.to_utm(shape(ft["geometry"]))
        mp = G.to_multipolygon(g)
        if mp is None:
            continue
        if pr["tax_account"] is not None:
            fill = map_colors.get(pr["map"], (190, 220, 190))
            edge = (40, 100, 40)
        elif pr["lot"]:
            fill = (180, 230, 255)  # labeled, not in 2018 book
            edge = (0, 130, 200)
        else:
            fill = (195, 195, 245)  # unlabeled
            edge = (60, 60, 180)
        for p in mp.geoms:
            pts = to_img(p.exterior.coords)
            cv2.fillPoly(canvas, [pts], fill)
            for h in p.interiors:
                cv2.fillPoly(canvas, [to_img(h.coords)], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, edge, 1)

    # TIGER boundary in bold red
    bpolys = list(bdy.geoms) if isinstance(bdy, MultiPolygon) else [bdy]
    for bp in bpolys:
        cv2.polylines(canvas, [to_img(bp.exterior.coords)], True, (0, 0, 220), 3)

    # Legend
    cv2.rectangle(canvas, (15, 15), (420, 115), (255, 255, 255), -1)
    cv2.rectangle(canvas, (15, 15), (420, 115), (80, 80, 80), 1)
    cv2.putText(canvas, f"Vienna, ME (2301179025) - {len(feats)} parcels", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
    cv2.rectangle(canvas, (25, 52), (45, 68), (180, 220, 180), -1)
    cv2.putText(canvas, "Linked to 2018 tax roll (color = map)", (55, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
    cv2.rectangle(canvas, (25, 74), (45, 90), (180, 230, 255), -1)
    cv2.putText(canvas, "Labeled (unmatched in 2018 book)", (55, 87), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
    cv2.rectangle(canvas, (25, 94), (45, 110), (195, 195, 245), -1)
    cv2.putText(canvas, "Unlabeled  |  Red = TIGER cousub", (55, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)

    out = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    cv2.imwrite(out, canvas)
    print(f"Wrote {out}")


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    water_fc = json.load(open(C.WATER_GEO))
    tax_roll = json.load(open(TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_tiger = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment_tiger = 100.0 * inside_tiger / max(1e-9, tot_ac)

    pids = Counter(f["properties"]["parcelid"] for f in feats)
    dup_pids = {k: v for k, v in pids.items() if v > 1}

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

    # Interior hole sliver count
    sliver_holes = 0
    for g in geoms:
        mp = G.to_multipolygon(g)
        if mp is None:
            continue
        for p in mp.geoms:
            for h in p.interiors:
                hm2 = G.geodesic_area_m2(Polygon(h))
                if hm2 < 200.0:
                    sliver_holes += 1

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    loose_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "loose")

    linked_accts = set()
    for f in linked_feats:
        linked_accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    linked_tax = round(sum(rec_by_acct[a]["tax_amount"] for a in linked_accts if a in rec_by_acct), 2)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    total_book_tax = tax_roll["expected_totals"]["tax"]
    parcel_accts = [r for r in tax_roll["records"] if r["canonical_key"]]
    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    distinct_keys = len(set(r["canonical_key"] for r in parcel_accts))
    linked_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts))

    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None
    ]
    within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33) if all_ratios else 0

    print(f"Parcels:           {len(feats)} (duplicate parcelids: {len(dup_pids)})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Sliver holes (<200 m2): {sliver_holes}")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac TIGER town ({100*tot_ac/cousub_ac:.2f}%)")
    print(f"Containment TIGER: {containment_tiger:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(f"Distinct lots:     {linked_keys}/{distinct_keys} ({100*linked_keys/max(1,distinct_keys):.2f}%)")
    print(f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)} ({100*len(linked_accts)/max(1,len(parcel_accts)):.2f}%)")
    print(f"Assessment linked: ${linked_val:,.0f} / ${total_book_val:,.0f} ({100*linked_val/total_book_val:.2f}%)")
    print(f"Tax linked:        ${linked_tax:,.2f} / ${total_book_tax:,.2f} ({100*linked_tax/total_book_tax:.2f}%)")
    if all_ratios:
        print(
            f"Area ratio (all):  n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy map:")
    by_map = {}
    for m in C.ALL_MAPS:
        sub = [f for f in feats if f["properties"]["map"] == m]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in parcel_accts if r["map"] == m]
        s_keys = len(set(r["canonical_key"] for r in s_accts))
        s_lk_keys = len(set(r["canonical_key"] for r in s_accts if r["account"] in linked_accts))
        s_linked = sum(1 for r in s_accts if r["account"] in linked_accts)
        print(
            f"  map_{m:2s}: {len(sub):3d} parcels  {sac:7.1f} ac  "
            f"lot={slot:3d}  tax_linked={slk:3d}  lots={s_lk_keys}/{s_keys}  accts={s_linked}/{len(s_accts)}"
        )
        by_map[m] = {
            "parcels": len(sub),
            "calc_acres": round(sac, 1),
            "lots_linked": s_lk_keys,
            "lots_total": s_keys,
            "accounts_linked": s_linked,
            "accounts_total": len(s_accts),
        }

    plot_final_vs_tiger(feats, cousub, water_fc)

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "sliver_holes_lt_200m2": sliver_holes,
        "total_acres": round(tot_ac, 2),
        "cousub_acres": round(cousub_ac, 2),
        "coverage_tiger_pct": round(100.0 * tot_ac / cousub_ac, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "with_lot": with_lot,
        "with_taxacres": with_ac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "loose_matches": loose_n,
        "distinct_lots_linked": linked_keys,
        "distinct_lots_total": distinct_keys,
        "accounts_linked": len(linked_accts),
        "total_accounts": tax_roll["n_accounts"],
        "assessment_linked": linked_val,
        "total_book_value": total_book_val,
        "assessment_linked_pct": round(100.0 * linked_val / total_book_val, 2),
        "tax_linked": linked_tax,
        "total_book_tax": total_book_tax,
        "tax_linked_pct": round(100.0 * linked_tax / total_book_tax, 2),
        "area_ratio_median": round(float(np.median(all_ratios)), 3) if all_ratios else None,
        "area_ratio_p10": round(float(np.percentile(all_ratios, 10)), 3) if all_ratios else None,
        "area_ratio_p90": round(float(np.percentile(all_ratios, 90)), 3) if all_ratios else None,
        "within_25_pct": round(100.0 * within_25 / len(all_ratios), 1) if all_ratios else None,
        "unlinked_count": len(unlinked),
        "tax_roll_year": tax_roll["year"],
        "by_map": by_map,
    }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
