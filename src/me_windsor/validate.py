"""Validate the digitized parcel geometries.

Checks (mix of sheet-local exact-scale and georeferenced UTM):
  A. AREA RECONCILIATION - digitized polygon area (exact known scale) vs the
     labeled acreage on the plat. Independent of georeferencing. The strongest
     correctness signal.
  B. WITHIN-SHEET OVERLAPS - parcels on one sheet must not overlap (region
     polygonization makes them disjoint by construction; verify it holds).
  C. GEOREFERENCED OVERLAPS - cross-sheet overlap in UTM (expected at sheet
     seams from grid placement + designed sheet overlap; quantified, not failed).
  D. CONTAINMENT IN COUSUB - parcels should sit inside the town boundary; report
     area fraction inside and parcels mostly outside.
  E. GEOMETRY VALIDITY - invalid / self-intersecting / multipart counts.
  F. COVERAGE - union of parcels clipped to cousub, vs town area.

Outputs: qa/validation_report.json, output/area_reconciliation.csv
"""
from __future__ import annotations
import json, os, csv
import numpy as np
from shapely.geometry import shape, Polygon
from shapely.ops import transform as shp_transform, unary_union
from shapely.strtree import STRtree
from pyproj import Transformer
import src.me_windsor.config as C
import src.me_windsor.geo_utils as G

AC = 4046.8564224
_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def reproj_utm(geom):
    return shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom)


def area_reconciliation():
    rows = []
    for sheet in C.PARCEL_SHEETS:
        poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
        for p in poly["parcels"]:
            if p.get("acreage_label"):
                lab = float(p["acreage_label"]); geo = float(p["area_acres_scale"])
                if lab > 0:
                    rows.append({"uid": f"{sheet}-{p['id']}", "sheet": sheet,
                                 "lot_id": p.get("lot_id"), "owner": p.get("owner"),
                                 "labeled_ac": lab, "digitized_ac": round(geo, 3),
                                 "ratio": round(geo / lab, 3),
                                 "abs_pct_err": round(abs(geo - lab) / lab * 100, 1)})
    with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    ratios = np.array([r["ratio"] for r in rows])
    errs = np.array([r["abs_pct_err"] for r in rows])
    return {
        "n": len(rows),
        "median_ratio": round(float(np.median(ratios)), 3),
        "mean_ratio": round(float(np.mean(ratios)), 3),
        "median_abs_pct_err": round(float(np.median(errs)), 1),
        "within_10pct": int((errs <= 10).sum()),
        "within_25pct": int((errs <= 25).sum()),
        "within_50pct": int((errs <= 50).sum()),
        "pct_within_25": round(float((errs <= 25).mean() * 100), 1),
    }


def within_sheet_overlaps():
    total = 0; worst = []
    for sheet in C.PARCEL_SHEETS:
        poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
        geoms = []
        for p in poly["parcels"]:
            try:
                g = Polygon(p["ring_px"])
                if g.is_valid and g.area > 0:
                    geoms.append((p["id"], g))
            except Exception:
                pass
        gs = [g for _, g in geoms]
        tree = STRtree(gs)
        seen = set(); sheet_ov = 0.0; npairs = 0
        for i, (pid, g) in enumerate(geoms):
            for j in tree.query(g):
                j = int(j)
                if j <= i:
                    continue
                key = (i, j)
                if key in seen:
                    continue
                seen.add(key)
                inter = g.intersection(gs[j])
                if inter.area > g.area * 0.02:    # >2% of parcel = real overlap
                    sheet_ov += inter.area; npairs += 1
        # express overlap as fraction of sheet parcel area (px^2 -> relative)
        tot_area = sum(g.area for g in gs) or 1
        frac = sheet_ov / tot_area
        total += npairs
        worst.append((sheet, npairs, round(frac * 100, 3)))
    worst.sort(key=lambda x: -x[1])
    return {"total_overlapping_pairs": total, "by_sheet_top": worst[:5]}


def georeferenced_checks():
    # All real-world AREAS are measured geodesically (on the GRS80 ellipsoid);
    # geometry operations (intersection/union) run in lon/lat coordinate space,
    # which is topologically valid -- only the area-from-coordinates would be
    # wrong on a sphere/plane, and we never take that.
    features = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cousub = G.load_cousub_geo()
    cousub_m2 = G.geodesic_area_m2(cousub)
    geoms = []; props = []; invalid = 0; multipart = 0
    for f in features:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1
            g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            multipart += 1
        if g.is_empty:
            continue
        geoms.append(g); props.append(f["properties"])
    # containment (geodesic)
    inside_m2 = 0.0; total_m2 = 0.0; mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g); total_m2 += a
        ina = G.geodesic_area_m2(g.intersection(cousub))
        inside_m2 += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    # cross-sheet overlaps (geodesic)
    tree = STRtree(geoms)
    ov_m2 = 0.0; ov_pairs = 0
    seen = set()
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i or props[i]["sheet"] == props[j]["sheet"]:
                continue
            k = (i, j)
            if k in seen:
                continue
            seen.add(k)
            inter = g.intersection(geoms[j])
            if inter.is_empty:
                continue
            a = G.geodesic_area_m2(inter)
            if a > 50:        # >50 m^2
                ov_m2 += a; ov_pairs += 1
    # coverage: union of parcels clipped to cousub (geodesic)
    clipped = unary_union([g.intersection(cousub) for g in geoms])
    clipped_m2 = G.geodesic_area_m2(clipped)
    return {
        "n_features": len(geoms),
        "invalid_repaired": invalid,
        "multipart": multipart,
        "area_method": "geodesic (GRS80 ellipsoid)",
        "containment_area_pct_inside_cousub": round(inside_m2 / total_m2 * 100, 2),
        "parcels_mostly_outside": mostly_out,
        "cross_sheet_overlap_pairs": ov_pairs,
        "cross_sheet_overlap_acres": round(ov_m2 * G.ACRES_PER_M2, 1),
        "town_coverage_pct": round(clipped_m2 / cousub_m2 * 100, 1),
        "cousub_area_m2": round(cousub_m2, 4),
        "cousub_acres": round(cousub_m2 * G.ACRES_PER_M2, 1),
        "digitized_union_in_town_acres": round(clipped_m2 * G.ACRES_PER_M2, 1),
    }


def main():
    report = {}
    print("A. Area reconciliation (digitized vs labeled acreage)...")
    report["area_reconciliation"] = area_reconciliation()
    print("   ", report["area_reconciliation"])
    print("B. Within-sheet overlaps...")
    report["within_sheet_overlaps"] = within_sheet_overlaps()
    print("   ", report["within_sheet_overlaps"])
    print("C-F. Georeferenced checks (overlap / containment / coverage)...")
    report["georeferenced"] = georeferenced_checks()
    print("   ", report["georeferenced"])
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/validation_report.json and output/area_reconciliation.csv")
    return report


if __name__ == "__main__":
    main()
