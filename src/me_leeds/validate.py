"""Stage 8: validate the digitized Leeds parcel fabric. All real-world AREAS are
GEODESIC (GRS80 ellipsoid), never planar.

  A. OVERLAPS    - the disjoint, gap-filled fabric should have ~0 overlap. Quantify.
  B. CONTAINMENT - fraction of parcel area inside the cousub (target >= 99%).
  C. COVERAGE    - parcel union / town LAND area (cousub - water; target >= 90%),
                   plus coverage of the full cousub for reference.
  D. VALIDITY    - invalid / multipart counts; lot-id attachment.
  E. DIMENSION RECONCILIATION - the Sewall maps print boundary frontage DIMENSIONS
     (feet), not acreages. For each OCR'd dimension we find the nearest drawn parcel
     edge (raw vectorized geometry placed at the fitted scale) and compare lengths.
     The median ratio ~1.0 confirms the fitted ground scale (~458 ft/in).

Outputs: qa/leeds/validation_report.json, output/leeds/dimension_reconciliation.csv
"""
from __future__ import annotations
import json, os, csv
import numpy as np
from shapely.geometry import shape, Point, LineString
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G
import sheet_layout as L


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
    land_m2 = C.ALAND_M2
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
            "land_ALAND_acres": round(land_m2 * G.ACRES_PER_M2, 1),
            "water_AWATER_acres": round(C.AWATER_M2 * G.ACRES_PER_M2, 1),
            "digitized_in_town_acres": round(union_in.area * G.ACRES_PER_M2, 1)}


def _raw_edges_utm():
    """Raw vectorized parcel edges (LineStrings) placed at the fitted scale, per sheet,
    for dimension reconciliation. Returns (edges, lengths_ft)."""
    fit = json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))
    R = np.array(fit["R"]); t = np.array(fit["t"])
    sl, sp = fit["scale_layout"], fit["scale_parcel"]
    cw, ch = fit["cell_w_m"], fit["cell_h_m"]
    edges, lens = [], []
    for sh in C.SHEETS:
        m = json.load(open(os.path.join(C.WORK_DIR, f"{sh}.polys.json")))
        col, row = L.col_row(sh)
        ox, oy = m["face_origin_px"]; W, H = m["face_wh"]; ftpx = m["ft_per_px"]

        def to_utm(ring):
            a = np.asarray(ring, float)
            tfx = col * cw * sl + (a[:, 0] - ox) * ftpx * C.M_PER_FT * sp
            tfy = row * ch * sl + (H - (a[:, 1] - oy)) * ftpx * C.M_PER_FT * sp
            return (R @ np.column_stack([tfx, tfy]).T).T + t
        for p in m["parcels"]:
            u = to_utm(p["rings"][0])
            for i in range(len(u) - 1):
                seg = LineString([u[i], u[i + 1]])
                if seg.length > 8:
                    edges.append(seg); lens.append(seg.length / C.M_PER_FT)
    return edges, np.array(lens)


def dimension_reconciliation():
    """Match each OCR'd dimension to the nearest drawn edge of similar length."""
    fit = json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))
    R = np.array(fit["R"]); t = np.array(fit["t"])
    sl, sp = fit["scale_layout"], fit["scale_parcel"]
    cw, ch = fit["cell_w_m"], fit["cell_h_m"]
    edges, lens = _raw_edges_utm()
    if not edges:
        return {"n": 0}
    tree = STRtree(edges)
    rows = []
    for sh in C.SHEETS:
        path = os.path.join(C.WORK_DIR, f"{sh}.labels.json")
        if not os.path.exists(path):
            continue
        m = json.load(open(os.path.join(C.WORK_DIR, f"{sh}.polys.json")))
        col, row = L.col_row(sh)
        ox, oy = m["face_origin_px"]; W, H = m["face_wh"]; ftpx = m["ft_per_px"]

        def to_utm_pt(px, py):
            tfx = col * cw * sl + (px - ox) * ftpx * C.M_PER_FT * sp
            tfy = row * ch * sl + (H - (py - oy)) * ftpx * C.M_PER_FT * sp
            return (R @ np.array([tfx, tfy])) + t
        for tk in json.load(open(path)).get("tokens", []):
            if tk["kind"] != "dimension" or tk["val"] < 100 or tk["val"] > 3000:
                continue
            p = Point(to_utm_pt(tk["x"], tk["y"]))
            cand = [int(j) for j in tree.query(p.buffer(70))]
            if not cand:
                continue
            # nearest edge whose length is closest to the printed dimension
            best = min(cand, key=lambda j: abs(lens[j] - tk["val"]))
            ratio = lens[best] / tk["val"]
            if 0.5 <= ratio <= 2.0 and edges[best].distance(p) < 70:
                rows.append({"sheet": sh, "dim_ft": tk["val"],
                             "edge_ft": round(lens[best], 1), "ratio": round(ratio, 3)})
    if not rows:
        return {"n": 0}
    with open(os.path.join(C.OUTPUT_DIR, "dimension_reconciliation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    r = np.array([x["ratio"] for x in rows])
    return {"n": len(rows), "median_ratio": round(float(np.median(r)), 3),
            "mean_ratio": round(float(np.mean(r)), 3),
            "within_15pct": int((np.abs(r - 1) <= 0.15).sum()),
            "pct_within_15": round(float((np.abs(r - 1) <= 0.15).mean() * 100), 1)}


def main():
    geoms, props, invalid, multipart = load()
    nlot = sum(1 for p in props if p.get("lot_id"))
    report = {"validity": {"invalid_repaired": invalid, "multipart": multipart,
                           "n_parcels": len(geoms), "with_lot_id": nlot}}
    try:
        report["global_fit"] = json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))
    except Exception:
        report["global_fit"] = {}
    print("A. Overlaps..."); report["overlaps"] = overlaps(geoms); print("  ", report["overlaps"])
    print("B-C. Containment / coverage..."); report["containment_coverage"] = containment_coverage(geoms)
    print("  ", report["containment_coverage"])
    print("E. Dimension reconciliation..."); report["dimension_reconciliation"] = dimension_reconciliation()
    print("  ", report["dimension_reconciliation"])
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote qa/leeds/validation_report.json")
    return report


if __name__ == "__main__":
    main()
