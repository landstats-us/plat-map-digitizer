"""Stage 8: validate the digitized Livermore 2026 parcel fabric + tax-roll join."""
from __future__ import annotations
import csv
import json
import os
import numpy as np
from shapely.geometry import shape, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def load():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    geoms, props = [], []
    invalid = multipart = hole_slivers = total_holes = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1
            g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            multipart += 1
        elif g.geom_type == "Polygon" and g.interiors:
            total_holes += len(g.interiors)
            for hr in g.interiors:
                if G.geodesic_area_m2(Polygon(hr)) < 50.0:
                    hole_slivers += 1
        if not g.is_empty:
            geoms.append(g)
            props.append(f["properties"])
    return geoms, props, invalid, multipart, total_holes, hole_slivers


def area_reconciliation(props, field="acreage_label", out_csv=True):
    rows = []
    for p in props:
        lab = p.get(field)
        if not lab:
            continue
        lab = float(lab)
        dig = float(p.get("area_acres_scale") or p.get("map_acres") or p["area_acres_geom"])
        if lab > 0:
            rows.append({
                "id": p["id"], "sheet": p["sheet"], "lot_id": p.get("lot_id"),
                "parcelid": p.get("parcelid"),
                "labeled_ac": lab, "digitized_ac": round(dig, 3),
                "ratio": round(dig / lab, 3),
                "abs_pct_err": round(abs(dig - lab) / lab * 100, 1),
            })
    if not rows:
        return {"n": 0}
    if out_csv:
        with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    r = np.array([x["ratio"] for x in rows])
    e = np.array([x["abs_pct_err"] for x in rows])
    return {
        "n": len(rows),
        "median_ratio": round(float(np.median(r)), 3),
        "mean_ratio": round(float(np.mean(r)), 3),
        "median_abs_pct_err": round(float(np.median(e)), 1),
        "within_10pct": int((e <= 10).sum()),
        "within_25pct": int((e <= 25).sum()),
        "pct_within_25": round(float((e <= 25).mean() * 100), 1),
    }


def overlaps(geoms):
    tree = STRtree(geoms)
    pairs_gt_1m2 = 0
    ov_m2 = 0.0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if inter.is_empty:
                continue
            a = G.geodesic_area_m2(inter)
            if a > 1.0:
                ov_m2 += a
                pairs_gt_1m2 += 1
                if a > max_ov_m2:
                    max_ov_m2 = a
    return {
        "overlapping_pairs_gt_1m2": pairs_gt_1m2,
        "overlap_m2": round(ov_m2, 2),
        "overlap_acres": round(ov_m2 * G.ACRES_PER_M2, 4),
        "max_overlap_m2": round(max_ov_m2, 2),
    }


def georeferenced(geoms):
    cou = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou)
    water = G.load_water_utm()
    water_m2 = G.geodesic_area_m2(G.to_geo(water)) if not water.is_empty else 0.0
    land_m2 = cou_m2 - water_m2
    inside = total = 0.0
    mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g)
        total += a
        ina = G.geodesic_area_m2(g.intersection(cou))
        inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    clipped = unary_union([g.intersection(cou) for g in geoms])
    clip_m2 = G.geodesic_area_m2(clipped)
    return {
        "n_features": len(geoms),
        "area_method": "geodesic (GRS80 ellipsoid)",
        "containment_pct_inside_cousub": round(inside / total * 100, 2) if total else 0,
        "parcels_mostly_outside": mostly_out,
        "acres_vs_aland_pct": round(total / land_m2 * 100, 2) if land_m2 else 0,
        "town_coverage_pct_of_cousub": round(clip_m2 / cou_m2 * 100, 2),
        "town_coverage_pct_of_land": round(clip_m2 / land_m2 * 100, 2) if land_m2 else 0,
        "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
        "in_town_water_acres": round(water_m2 * G.ACRES_PER_M2, 1),
        "land_acres": round(land_m2 * G.ACRES_PER_M2, 1),
        "digitized_total_acres": round(total * G.ACRES_PER_M2, 1),
        "digitized_in_town_acres": round(clip_m2 * G.ACRES_PER_M2, 1),
    }


def boundary_match(geoms):
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    fab = unary_union([G.to_utm(g) for g in geoms])
    gap = land.difference(fab)
    gap_ac = G.geodesic_area_m2(G.to_geo(gap)) * G.ACRES_PER_M2 if not gap.is_empty else 0.0
    bdy = cou.exterior
    n = 3000
    wbuf = water.buffer(8) if not water.is_empty else None
    land_pts = on = 0
    for i in range(n):
        p = bdy.interpolate(i / n, normalized=True)
        if wbuf is not None and wbuf.contains(p):
            continue
        land_pts += 1
        if fab.distance(p) <= 5.0:
            on += 1
    return {
        "land_uncovered_acres": round(gap_ac, 1),
        "land_uncovered_pct": round(100 * gap_ac / (G.geodesic_area_m2(G.to_geo(land)) * G.ACRES_PER_M2), 2),
        "land_perimeter_within_5m_pct": round(100 * on / max(land_pts, 1), 1),
        "note": "water-adjacent perimeter excluded (parcels stop at water, not the line in it)",
    }


def main():
    geoms, props, invalid, multipart, total_holes, hole_slivers = load()
    pids = [p.get("parcelid") for p in props if p.get("parcelid")]
    dup_pids = len(pids) - len(set(pids))
    report = {
        "validity": {
            "invalid_geoms": invalid,
            "multipart": multipart,
            "total_interior_holes": total_holes,
            "interior_hole_slivers_lt_50m2": hole_slivers,
            "duplicate_parcelids": dup_pids,
        }
    }
    try:
        report["global_fit"] = json.load(open(os.path.join(C.GEOREF_DIR, "transforms.json")))
    except Exception:
        report["global_fit"] = {}
    print("A. Area reconciliation (OCR acreage)...")
    report["area_reconciliation"] = area_reconciliation(props, "acreage_label", out_csv=True)
    print("  ", report["area_reconciliation"])
    print("A2. Area reconciliation (linked CAMA taxacres)...")
    report["area_reconciliation_cama"] = area_reconciliation(props, "taxacres", out_csv=False)
    print("  ", report["area_reconciliation_cama"])
    print("B. Overlaps (> 1 m^2)...")
    report["overlaps"] = overlaps(geoms)
    print("  ", report["overlaps"])
    print("C-D. Containment / coverage...")
    report["georeferenced"] = georeferenced(geoms)
    print("  ", report["georeferenced"])
    print("E. Boundary match / edge tiling...")
    report["boundary_match"] = boundary_match(geoms)
    print("  ", report["boundary_match"])
    jp = os.path.join(C.QA_DIR, "tax_roll_join.json")
    if os.path.exists(jp):
        jr = json.load(open(jp))
        report["tax_roll_join"] = {k: v for k, v in jr.items() if k != "per_sheet"}
    rp = os.path.join(C.TAX_ROLL_DIR, "livermore_2026_tax_roll.json")
    if os.path.exists(rp):
        tr = json.load(open(rp))
        report["tax_roll_reconciliation"] = {
            "tax_year": tr["tax_year"],
            "commitment_date": tr["commitment_date"],
            "tax_rate": tr["tax_rate"],
            "certified_ratio": tr["certified_ratio"],
            "reconciliation": tr["reconciliation"],
        }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/livermore/validation_report.json")
    return report


if __name__ == "__main__":
    main()
