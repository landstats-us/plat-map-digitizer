"""Independent validation for digitized Willimantic, ME parcels + 2026 valuation-book linkage.

Writes qa/willimantic/validation_report.json and renders qa/willimantic/final_parcels_vs_tiger.png.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import shape
from shapely import STRtree
import config as C
import geo_utils as G

cv2.setNumThreads(1)


def render_final_vs_tiger(feats, cousub_utm, out_path):
    roads = G.load_edges_utm("road")
    hydro = G.load_edges_utm("hydro")
    rail = G.load_edges_utm("rail")
    water = G.load_water_polys_utm() if os.path.exists(C.WATER_POLYS_GEO) else []
    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 400.0
    minx, miny, maxx, maxy = minx - pad, miny - pad, maxx + pad, maxy + pad
    width = 2400
    sc = width / (maxx - minx)
    height = int(round((maxy - miny) * sc))
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    def to_px(coords):
        arr = np.asarray(coords, dtype=np.float64)
        px = np.round((arr[:, 0] - minx) * sc).astype(np.int32)
        py = np.round((maxy - arr[:, 1]) * sc).astype(np.int32)
        return np.column_stack([px, py])

    for wg in water:
        for poly in (wg.geoms if hasattr(wg, "geoms") else [wg]):
            cv2.fillPoly(canvas, [to_px(poly.exterior.coords)], (250, 232, 200))

    palette = [
        (215, 175, 175), (175, 215, 175), (175, 195, 230), (235, 215, 165),
        (220, 180, 225), (165, 220, 220), (235, 195, 165), (190, 225, 195),
        (205, 190, 230), (200, 220, 160), (160, 200, 220), (225, 195, 205),
        (195, 215, 185), (185, 195, 235), (235, 220, 175), (180, 225, 225),
        (225, 185, 220), (210, 210, 180),
        (100, 230, 255), (100, 180, 255), (255, 180, 120), (255, 140, 180),
        (180, 255, 140), (140, 220, 255), (220, 140, 255), (255, 220, 100),
        (140, 255, 200),
    ]
    for ft in feats:
        p = ft["properties"]
        m_idx = (int(p["map"]) - 1) % len(palette)
        col = palette[m_idx] if p.get("tax_account") is not None else (210, 210, 210)
        gu = G.to_utm(shape(ft["geometry"]))
        for poly in (gu.geoms if hasattr(gu, "geoms") else [gu]):
            pts = to_px(poly.exterior.coords)
            cv2.fillPoly(canvas, [pts], col)
            for hr in poly.interiors:
                cv2.fillPoly(canvas, [to_px(hr.coords)], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, (55, 55, 55), 1)
            for hr in poly.interiors:
                cv2.polylines(canvas, [to_px(hr.coords)], True, (0, 0, 180), 1)

    for _, ln in roads:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (200, 60, 20), 2)
    for _, ln in rail:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (80, 80, 80), 1)
    for _, ln in hydro:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (190, 140, 0), 1)
    cv2.polylines(canvas, [to_px(cousub_utm.exterior.coords)], True, (0, 0, 220), 3)

    by_map_pts = {}
    for ft in feats:
        m = ft["properties"]["map"]
        gu = G.to_utm(shape(ft["geometry"]))
        c = gu.centroid
        by_map_pts.setdefault(m, []).append((c.x, c.y, gu.area))
    for m, pts in by_map_pts.items():
        if int(m) > 18:
            continue
        wsum = sum(a for _, _, a in pts)
        mx = sum(x * a for x, _, a in pts) / wsum
        my = sum(y * a for _, y, a in pts) / wsum
        px, py = to_px([[mx, my]])[0]
        cv2.putText(canvas, f"M{m}", (int(px) - 20, int(py) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(canvas, f"M{m}", (int(px) - 20, int(py) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({width}x{height})")


def validate(geojsonl_path: str = C.PARCELS_GEOJSONL):
    feats = G.read_geojsonl(geojsonl_path)
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    town_ac = G.geodesic_area_acres(cousub_geo)
    land_ac_tiger = 111842490 / 4046.8564224  # tiger_data.me_cousub ALAND
    water_ac_tiger = 12247722 / 4046.8564224  # tiger_data.me_cousub AWATER

    roll = json.load(open(C.TAX_ROLL_JSON))
    real_accts = [
        a for a in roll["accounts"]
        if a.get("map_lot_raw") and not a.get("is_utility") and a.get("map") is not None and int(a["map"]) <= 27
    ]
    total_roll_val = sum(a["total_value"] for a in real_accts)

    geoms_utm = []
    invalid = empty = 0
    with_lot = with_tax_ac = linked_parcels = 0
    linked_acct_ids = set()
    linked_val = 0
    ratios = []
    total_area_ac = 0.0
    in_area_m2 = 0.0
    total_verts = 0
    n_holes = 0

    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        if g.is_empty:
            empty += 1
            continue
        if not g.is_valid:
            invalid += 1
        gu = G.to_utm(g)
        geoms_utm.append(gu)
        ac = G.geodesic_area_acres(g)
        total_area_ac += ac
        in_area_m2 += gu.intersection(cousub_utm).area
        if p.get("lot"):
            with_lot += 1
        if p.get("taxacres") is not None:
            with_tax_ac += 1
            if p["taxacres"] > 0:
                ratios.append(ac / p["taxacres"])
        if p.get("tax_account") is not None:
            linked_parcels += 1
            if p["tax_account"] not in linked_acct_ids:
                linked_acct_ids.add(p["tax_account"])
                linked_val += int(p.get("total_value") or 0)
            for sa in p.get("secondary_accounts") or []:
                if sa["account"] not in linked_acct_ids:
                    linked_acct_ids.add(sa["account"])
                    linked_val += int(sa.get("total_value") or 0)
        for part in (g.geoms if hasattr(g, "geoms") else [g]):
            total_verts += len(part.exterior.coords)
            n_holes += len(part.interiors)
            for h in part.interiors:
                total_verts += len(h.coords)

    tree = STRtree(geoms_utm)
    n_ov = 0
    max_ov = 0.0
    for i, gi in enumerate(geoms_utm):
        for j in tree.query(gi):
            if j <= i:
                continue
            a = gi.intersection(geoms_utm[j]).area
            if a > 1.0:
                n_ov += 1
                if a > max_ov:
                    max_ov = a

    containment = 100.0 * in_area_m2 / max(1.0, sum(g.area for g in geoms_utm))
    cov_town = 100.0 * total_area_ac / town_ac
    cov_land = 100.0 * total_area_ac / land_ac_tiger
    ratios_arr = np.array(ratios, dtype=np.float64) if ratios else np.array([])

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "n_parcels": len(feats),
        "invalid": invalid,
        "empty": empty,
        "total_vertices": total_verts,
        "interior_holes": n_holes,
        "overlaps_gt_1m2": n_ov,
        "max_overlap_m2": round(max_ov, 4),
        "total_acres": round(total_area_ac, 2),
        "town_acres": round(town_ac, 2),
        "tiger_land_acres": round(land_ac_tiger, 2),
        "tiger_water_acres": round(water_ac_tiger, 2),
        "coverage_pct_total": round(cov_town, 2),
        "coverage_pct_land": round(cov_land, 2),
        "containment_pct": round(containment, 4),
        "with_lot": with_lot,
        "with_taxacres": with_tax_ac,
        "linked_parcels": linked_parcels,
        "linked_accounts": len(linked_acct_ids),
        "total_real_accounts": len(real_accts),
        "pct_accounts_linked": round(100.0 * len(linked_acct_ids) / max(1, len(real_accts)), 2),
        "linked_value": linked_val,
        "total_roll_value": total_roll_val,
        "pct_value_linked": round(100.0 * linked_val / max(1, total_roll_val), 2),
    }
    if len(ratios_arr):
        report["area_ratio_stats"] = {
            "n": int(len(ratios_arr)),
            "median": round(float(np.median(ratios_arr)), 4),
            "p10": round(float(np.percentile(ratios_arr, 10)), 4),
            "p90": round(float(np.percentile(ratios_arr, 90)), 4),
            "within_25pct": round(float(100.0 * np.mean((ratios_arr >= 0.75) & (ratios_arr <= 1.25))), 2),
        }

    by_sheet = {}
    for ft in feats:
        p = ft["properties"]
        s = str(p["map"])
        st = by_sheet.setdefault(s, {"parcels": 0, "acres": 0.0, "labeled": 0, "linked": 0})
        st["parcels"] += 1
        st["acres"] = round(st["acres"] + float(p.get("calcacres") or 0), 2)
        if p.get("lot"):
            st["labeled"] += 1
        if p.get("tax_account") is not None:
            st["linked"] += 1
    report["by_sheet"] = dict(sorted(by_sheet.items(), key=lambda kv: int(kv[0])))

    os.makedirs(C.QA_DIR, exist_ok=True)
    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    render_final_vs_tiger(feats, cousub_utm, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))

    print(f"=== VALIDATION: {geojsonl_path} ===")
    print(f"  Parcels:          {len(feats)} (invalid={invalid}, empty={empty}, holes={n_holes}, verts={total_verts:,})")
    print(f"  Overlaps (>1m2):  {n_ov} (max={max_ov:.4f} m2)")
    print(f"  Total area:       {total_area_ac:.2f} ac / {land_ac_tiger:.2f} ac ALAND ({cov_land:.2f}%) | / {town_ac:.2f} ac total ({cov_town:.2f}%)")
    print(f"  Containment:      {containment:.4f}% inside TIGER Willimantic")
    print(f"  With lot label:   {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"  With taxacres:    {with_tax_ac}/{len(feats)} ({100*with_tax_ac/max(1,len(feats)):.1f}%)")
    print(f"  Linked parcels:   {linked_parcels}/{len(feats)} ({100*linked_parcels/max(1,len(feats)):.1f}%)")
    print(f"  Linked accounts:  {len(linked_acct_ids)}/{len(real_accts)} ({report['pct_accounts_linked']:.2f}%)")
    print(f"  Linked value:     ${linked_val:,} / ${total_roll_val:,} ({report['pct_value_linked']:.2f}%)")
    if "area_ratio_stats" in report:
        rs = report["area_ratio_stats"]
        print(f"  calc/taxacres (n={rs['n']}): median={rs['median']:.3f} p10={rs['p10']:.3f} p90={rs['p90']:.3f} within ±25%={rs['within_25pct']:.1f}%")
    print(f"  Saved {rep_path}")
    return report


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    validate(p)
