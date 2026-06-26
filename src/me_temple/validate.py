"""Stage 7: validate the digitized Temple parcel fabric. All real-world AREAS are
GEODESIC (GRS80 ellipsoid), never planar.

  A. OVERLAPS    - the disjoint, gap-filled fabric should have ~0 overlap. Quantify.
  B. CONTAINMENT - fraction of parcel area inside the cousub (target >= 99%).
  C. COVERAGE    - parcel union / town LAND area (cousub - water; target >= 90%),
                   plus coverage of the full cousub for reference.
  D. VALIDITY    - invalid / multipart counts; lot-id / acreage attachment.
  E. AREA RECONCILIATION - Temple prints a per-lot ACREAGE ("154 AC."). For every parcel
     that got an OCR'd acreage we compare the digitized geodesic acres to the printed
     value. The median ratio ~1.0 confirms the placement scale; large outliers are lots
     split across the third-line seams (a piece carries the whole-lot acreage label).
  F. DIMENSION RECONCILIATION - the maps also print boundary frontage DIMENSIONS (feet);
     each OCR'd dimension is matched to the nearest drawn parcel edge for a second scale
     check.

Outputs: qa/temple/validation_report.json, output/temple/area_reconciliation.csv,
         output/temple/dimension_reconciliation.csv
"""
from __future__ import annotations
import json, os, csv
import numpy as np
from shapely.geometry import shape, Point, LineString
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G
import georeference as GR


def load():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    geoms, props = [], []
    invalid = multipart = 0
    for f in feats:
        g = shape(f["geometry"])
        if not g.is_valid:
            invalid += 1; g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            multipart += 1
        if not g.is_empty:
            geoms.append(G.to_utm(g)); props.append(f["properties"])
    return geoms, props, invalid, multipart


def overlaps(geoms):
    tree = STRtree(geoms); pairs = 0; ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if inter.is_empty or inter.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            if inter.area > 50:
                ov_m2 += inter.area; pairs += 1
    return {"overlapping_pairs": pairs, "overlap_acres": round(ov_m2 * G.ACRES_PER_M2, 1)}


def containment_coverage(geoms):
    cou = G.load_cousub_utm(); water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    cou_g = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou_g)
    inside = total = 0.0; mostly_out = 0
    for g in geoms:
        a = g.area; total += a
        ina = g.intersection(cou).area; inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    union = unary_union(geoms)
    union_in = union.intersection(cou)
    cov_cou = union_in.area / cou.area * 100
    cov_land = union_in.area / land.area * 100
    return {"n_features": len(geoms), "area_method": "geodesic (GRS80 ellipsoid)",
            "containment_pct_inside_cousub": round(inside / total * 100, 2) if total else 0,
            "parcels_mostly_outside": mostly_out,
            "coverage_pct_of_land": round(cov_land, 1),
            "coverage_pct_of_cousub": round(cov_cou, 1),
            "cousub_geodesic_acres": round(cou_m2 * G.ACRES_PER_M2, 1),
            "land_ALAND_acres": round(C.ALAND_M2 * G.ACRES_PER_M2, 1),
            "water_AWATER_acres": round(C.AWATER_M2 * G.ACRES_PER_M2, 1),
            "digitized_in_town_acres": round(union_in.area * G.ACRES_PER_M2, 1)}


def area_reconciliation(props):
    """Digitized geodesic acres vs the printed acreage label, per parcel."""
    rows = []
    for p in props:
        lab = p.get("acreage_label"); ge = p.get("area_acres_geom")
        if lab and ge and lab > 0:
            rows.append({"map": p.get("map"), "lot_id": p.get("lot_id"),
                         "label_ac": lab, "geom_ac": ge, "ratio": round(ge / lab, 3)})
    if not rows:
        return {"n": 0}
    with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    r = np.array([x["ratio"] for x in rows])
    return {"n": len(rows), "median_ratio": round(float(np.median(r)), 3),
            "mean_ratio": round(float(np.mean(r)), 3),
            "within_25pct": int((np.abs(r - 1) <= 0.25).sum()),
            "pct_within_25": round(float((np.abs(r - 1) <= 0.25).mean() * 100), 1),
            "median_label_ac": round(float(np.median([x["label_ac"] for x in rows])), 1)}


def _raw_edges_utm(fit):
    edges, lens = [], []
    for s in C.GRID_SHEETS:
        to_utm, m = GR.sheet_to_utm_fn(fit, s)
        for p in m["parcels"]:
            u = to_utm(np.asarray(p["rings"][0])[:, 0], np.asarray(p["rings"][0])[:, 1])
            for i in range(len(u) - 1):
                seg = LineString([u[i], u[i + 1]])
                if seg.length > 8:
                    edges.append(seg); lens.append(seg.length / C.M_PER_FT)
    return edges, np.array(lens)


def dimension_reconciliation(fit):
    edges, lens = _raw_edges_utm(fit)
    if not edges:
        return {"n": 0}
    tree = STRtree(edges)
    rows = []
    for s in C.GRID_SHEETS:
        path = os.path.join(C.WORK_DIR, f"{s}.labels.json")
        if not os.path.exists(path):
            continue
        to_utm, _ = GR.sheet_to_utm_fn(fit, s)
        for tk in json.load(open(path)).get("tokens", []):
            if tk["kind"] != "dimension" or tk["val"] < 100 or tk["val"] > 6000:
                continue
            p = Point(to_utm([tk["x"]], [tk["y"]])[0])
            cand = [int(j) for j in tree.query(p.buffer(80))]
            if not cand:
                continue
            best = min(cand, key=lambda j: abs(lens[j] - tk["val"]))
            ratio = lens[best] / tk["val"]
            if 0.5 <= ratio <= 2.0 and edges[best].distance(p) < 80:
                rows.append({"map": s, "dim_ft": tk["val"],
                             "edge_ft": round(lens[best], 1), "ratio": round(ratio, 3)})
    if not rows:
        return {"n": 0}
    with open(os.path.join(C.OUTPUT_DIR, "dimension_reconciliation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    r = np.array([x["ratio"] for x in rows])
    return {"n": len(rows), "median_ratio": round(float(np.median(r)), 3),
            "mean_ratio": round(float(np.mean(r)), 3),
            "pct_within_15": round(float((np.abs(r - 1) <= 0.15).mean() * 100), 1)}


def main():
    geoms, props, invalid, multipart = load()
    nlot = sum(1 for p in props if p.get("lot_id"))
    nac = sum(1 for p in props if p.get("acreage_label"))
    report = {"validity": {"invalid_repaired": invalid, "multipart": multipart,
                           "n_parcels": len(geoms), "with_lot_id": nlot, "with_acreage": nac}}
    try:
        fit = json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))
        report["global_fit"] = {k: fit[k] for k in ("phi_deg", "inside_labelled", "total_labelled")}
    except Exception:
        fit = None
    print("A. Overlaps..."); report["overlaps"] = overlaps(geoms); print("  ", report["overlaps"])
    print("B-C. Containment / coverage..."); report["containment_coverage"] = containment_coverage(geoms)
    print("  ", report["containment_coverage"])
    print("E. Area reconciliation (vs printed acreages)..."); report["area_reconciliation"] = area_reconciliation(props)
    print("  ", report["area_reconciliation"])
    if fit:
        print("F. Dimension reconciliation..."); report["dimension_reconciliation"] = dimension_reconciliation(fit)
        print("  ", report["dimension_reconciliation"])
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/temple/validation_report.json")
    return report


if __name__ == "__main__":
    main()
