"""Validate output/lee/parcels.geojsonl, write qa/lee/validation_report.json, and plot final_parcels_vs_tiger.png."""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import shape, Polygon, LineString
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_geojson_geom(C.COUSUB_GEO)
    cousub_ac = G.geodesic_acres(cousub)
    roll = json.load(open(C.TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside = sum(G.geodesic_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside / max(1e-9, tot_ac)

    tree = STRtree(geoms)
    overlaps = 0
    max_ov = 0.0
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
                    max_ov = max(max_ov, a_m2)

    dup_pids = len(feats) - len({f["properties"]["parcelid"] for f in feats})
    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    linked = [f for f in feats if f["properties"]["tax_account"] is not None]
    accts = set()
    for f in linked:
        accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            accts.add(sec["account"])
    rec_by_acct = {r["account"]: r for r in roll["records"]}
    val_linked = sum(rec_by_acct[a]["total_value"] for a in accts if a in rec_by_acct)
    tax_linked = round(sum(rec_by_acct[a]["tax_amount"] for a in accts if a in rec_by_acct), 2)
    val_tot = roll["final_totals"]["total"]
    tax_tot = roll["final_totals"]["tax"]

    ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_partial")
    ]
    w25 = sum(1 for r in ratios if 0.75 <= r <= 1.33) if ratios else 0

    # Per-map breakdown
    by_map = {}
    for m in range(1, 25):
        ms = str(m)
        m_feats = [f for f in feats if f["properties"]["map"] == ms]
        m_accts = {r["account"] for r in roll["records"] if r.get("map_lot") and r["map_lot"]["map_num"] == ms}
        m_hit = m_accts & accts
        by_map[f"{m:02d}"] = {
            "parcels": len(m_feats),
            "area_ac": round(sum(f["properties"]["calcacres"] for f in m_feats), 2),
            "roll_accts": len(m_accts),
            "linked_accts": len(m_hit),
            "missing_lots": sorted(
                r["map_lot"]["lot"] for r in roll["records"]
                if r.get("map_lot") and r["map_lot"]["map_num"] == ms and r["account"] not in accts
            ),
        }

    # Count total interior holes remaining
    n_holes = sum(
        sum(len(p.interiors) for p in (g.geoms if hasattr(g, "geoms") else [g]))
        for g in geoms
    )

    rep = {
        "town": "Lee, ME",
        "cosbidfp": C.COUSUB_FULL,
        "tax_year": C.TAX_YEAR,
        "parcel_count": len(feats),
        "duplicate_parcelids": dup_pids,
        "invalid_or_empty": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov, 4),
        "interior_holes": n_holes,
        "total_area_ac": round(tot_ac, 2),
        "tiger_town_area_ac": round(cousub_ac, 2),
        "coverage_pct_of_tiger": round(100.0 * tot_ac / cousub_ac, 2),
        "containment_pct": round(containment_pct, 4),
        "with_lot_label": with_lot,
        "linked_parcels": len(linked),
        "linked_accounts": len(accts),
        "total_ml_accounts": roll["with_map_lot"],
        "account_link_pct": round(100.0 * len(accts) / max(1, roll["with_map_lot"]), 2),
        "value_linked": val_linked,
        "value_total": val_tot,
        "value_link_pct": round(100.0 * val_linked / val_tot, 2),
        "tax_linked": tax_linked,
        "tax_total": tax_tot,
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "area_ratio_p10": round(float(np.percentile(ratios, 10)), 3) if ratios else None,
        "area_ratio_p90": round(float(np.percentile(ratios, 90)), 3) if ratios else None,
        "area_ratio_within_25pct": round(100.0 * w25 / max(1, len(ratios)), 1),
        "by_map": by_map,
    }
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(rep, f, indent=2)

    print(f"Parcels:           {rep['parcel_count']} (dup_pids={dup_pids}, holes={n_holes})")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov:.4f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {cousub_ac:.2f} ac ({rep['coverage_pct_of_tiger']}%)")
    print(f"Containment:       {containment_pct:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"Linked 2025 roll:  {len(linked)}/{len(feats)} parcels | {len(accts)}/{roll['with_map_lot']} ml-accts ({rep['account_link_pct']}%) | ${val_linked:,}/${val_tot:,} ({rep['value_link_pct']}%)")
    if ratios:
        print(f"Area ratio:        n={len(ratios)} med={rep['area_ratio_median']} p10={rep['area_ratio_p10']} p90={rep['area_ratio_p90']} within ±25%: {w25}/{len(ratios)} ({rep['area_ratio_within_25pct']}%)")
    for k, v in by_map.items():
        print(f"  M{k}: {v['parcels']:3d}p {v['area_ac']:7.1f}ac | {v['linked_accts']:3d}/{v['roll_accts']:3d} accts | miss={len(v['missing_lots'])}")

    # Render QA plot: final_parcels_vs_tiger.png
    bdy_w = G.to_work(cousub)
    roads_w = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(C.ROADS_GEO))["features"] if ft.get("geometry")]
    waters_w = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(C.WATER_GEO))["features"] if ft.get("geometry")]
    bx0, by0, bx1, by1 = bdy_w.bounds
    pad = 500.0
    res = 7.0
    qx0, qy0, qx1, qy1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
    QW, QH = int(math.ceil((qx1 - qx0) / res)), int(math.ceil((qy1 - qy0) / res))
    img = np.full((QH, QW, 3), 248, dtype=np.uint8)

    def _px(x, y):
        return (int(round((x - qx0) / res)), int(round((qy1 - y) / res)))

    for w in waters_w:
        for p in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(p, Polygon):
                cv2.fillPoly(img, [np.array([_px(x, y) for x, y in p.exterior.coords], dtype=np.int32)], (245, 215, 165))

    for f, g in zip(feats, geoms):
        gw = G.to_work(g)
        col = (165, 215, 165) if f["properties"]["tax_account"] is not None else (175, 200, 240)
        for p in (gw.geoms if hasattr(gw, "geoms") else [gw]):
            if isinstance(p, Polygon):
                ext = np.array([_px(x, y) for x, y in p.exterior.coords], dtype=np.int32)
                cv2.fillPoly(img, [ext], col)
                for h in p.interiors:
                    cv2.fillPoly(img, [np.array([_px(x, y) for x, y in h.coords], dtype=np.int32)], (245, 245, 245))
                cv2.polylines(img, [ext], True, (60, 90, 60) if f["properties"]["tax_account"] is not None else (40, 80, 180), 1)

    for r in roads_w:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                cv2.polylines(img, [np.array([_px(x, y) for x, y in ls.coords], dtype=np.int32)], False, (100, 100, 100), 1)
    for p in (bdy_w.geoms if hasattr(bdy_w, "geoms") else [bdy_w]):
        cv2.polylines(img, [np.array([_px(x, y) for x, y in p.exterior.coords], dtype=np.int32)], True, (0, 0, 220), 2)

    # Title banner
    banner = (
        f"Lee, ME (2301938530) - {rep['parcel_count']} parcels | {tot_ac:,.0f}/{cousub_ac:,.0f} ac "
        f"({rep['coverage_pct_of_tiger']}%) | {len(accts)}/{roll['with_map_lot']} roll ({rep['account_link_pct']}%) "
        f"| ov={overlaps} | cont={containment_pct:.2f}%"
    )
    cv2.rectangle(img, (0, 0), (QW, 46), (255, 255, 255), -1)
    cv2.putText(img, banner, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    cv2.imwrite(out_png, img)
    print(f"Saved {out_png} ({QW}x{QH})")


if __name__ == "__main__":
    main()
