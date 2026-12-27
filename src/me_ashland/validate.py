"""Validate final Ashland, ME parcels and render QA overlays vs TIGER."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import shape, Polygon, box
from shapely.strtree import STRtree
import config as C
import geo_utils as G


def _count_tiny_holes(g, thresh_m2: float = 10.0) -> int:
    cnt = 0
    polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
    for p in polys:
        for r in p.interiors:
            if Polygon(r).area < thresh_m2:
                cnt += 1
    return cnt


def _render_vs_tiger(geoms_utm: list, props_list: list, bnd, ref: dict, out_path: str,
                     bounds_utm: tuple, m_per_px: float, title: str):
    e0, n0, e1, n1 = bounds_utm
    W = int((e1 - e0) / m_per_px)
    H = int((n1 - n0) / m_per_px)
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    win = box(e0, n0, e1, n1)

    def to_px(coords):
        arr = np.array(coords)
        return np.column_stack([(arr[:, 0] - e0) / m_per_px, (n1 - arr[:, 1]) / m_per_px]).astype(np.int32)

    # Fill parcels by match status
    for g, p in zip(geoms_utm, props_list):
        if not g.intersects(win):
            continue
        gc = g.buffer(0).intersection(win)
        if gc.is_empty:
            continue
        mk = p["tax_roll_match"]
        if mk in ("matched", "matched_ocrfix", "matched_area_1edit"):
            fill, edge = (200, 235, 200), (40, 120, 40)
        elif mk == "po_matched":
            fill, edge = (210, 225, 248), (60, 90, 170)
        elif p.get("lot"):
            fill, edge = (245, 232, 200), (140, 100, 40)
        else:
            fill, edge = (232, 232, 232), (130, 130, 130)
        polys = list(gc.geoms) if gc.geom_type == "MultiPolygon" else ([gc] if gc.geom_type == "Polygon" else [])
        for poly in polys:
            pts = to_px(poly.exterior.coords)
            cv2.fillPoly(canvas, [pts], fill)
            for ir in poly.interiors:
                cv2.fillPoly(canvas, [to_px(ir.coords)], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, edge, 1)

    def draw_lines(geom, col, thick):
        if geom.is_empty:
            return
        gt = geom.geom_type
        if gt == "LineString":
            cv2.polylines(canvas, [to_px(geom.coords)], False, col, thick)
        elif gt in ("MultiLineString", "GeometryCollection"):
            for x in geom.geoms:
                draw_lines(x, col, thick)
        elif gt == "Polygon":
            draw_lines(geom.exterior, col, thick)
        elif gt == "MultiPolygon":
            for x in geom.geoms:
                draw_lines(x.exterior, col, thick)

    for r in ref["hydro"]:
        draw_lines(shape(r["geom"]).intersection(win), (235, 165, 60), 1)
    for r in ref["roads"]:
        draw_lines(shape(r["geom"]).intersection(win), (210, 90, 0), 1 if m_per_px > 2 else 2)
    for r in ref["rails"]:
        draw_lines(shape(r["geom"]).intersection(win), (0, 150, 0), 2)
    draw_lines(bnd.boundary.intersection(win), (0, 0, 220), 2)

    cv2.putText(canvas, title, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({W}x{H})")


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    bnd = G.load_boundary_utm()
    ref = json.load(open(C.TIGER_REF_JSON))
    roll = json.load(open(C.TAX_ROLL_JSON))

    geoms = []
    props = []
    invalid = 0
    empty = 0
    tiny_holes = 0
    outside_m2 = 0.0
    for ft in feats:
        g_raw = shape(ft["geometry"])
        if g_raw.is_empty:
            empty += 1
            continue
        if not g_raw.is_valid:
            invalid += 1
        gu = G.to_utm(g_raw)
        tiny_holes += _count_tiny_holes(gu, 10.0)
        outside = gu.difference(bnd)
        if not outside.is_empty:
            outside_m2 += outside.area
        geoms.append(gu)
        props.append(ft["properties"])

    # Pairwise overlap check (> 0.01 m^2)
    tree = STRtree(geoms)
    n_ov = 0
    sum_ov = 0.0
    max_ov = 0.0
    for i, gi in enumerate(geoms):
        for hi in tree.query(gi):
            j = int(hi)
            if j <= i:
                continue
            gj = geoms[j]
            if gi.intersects(gj):
                ia = gi.intersection(gj).area
                if ia > 0.01:
                    n_ov += 1
                    sum_ov += ia
                    max_ov = max(max_ov, ia)

    total_ac = sum(p["calcacres"] for p in props)
    town_ac = bnd.area / G.SQM_PER_ACRE
    containment_pct = 100.0 * (1.0 - outside_m2 / max(sum(g.area for g in geoms), 1.0))

    ratios = [p["area_ratio"] for p in props if p.get("tax_roll_match") in ("matched", "matched_ocrfix", "matched_area_1edit") and p.get("area_ratio") is not None and p["area_ratio"] > 0]
    med_ratio = float(np.median(ratios)) if ratios else None
    w25 = 100.0 * sum(1 for r in ratios if 0.75 <= r <= 1.25) / len(ratios) if ratios else 0.0
    w50 = 100.0 * sum(1 for r in ratios if 0.50 <= r <= 1.50) / len(ratios) if ratios else 0.0

    match_counts = {}
    unique_accts = set()
    for p in props:
        mk = p["tax_roll_match"]
        match_counts[mk] = match_counts.get(mk, 0) + 1
        if p.get("account") is not None and mk != "po_matched":
            unique_accts.add(p["account"])

    report = {
        "town": C.TOWN_NAME,
        "county_geoid": C.COUNTY_GEOID,
        "cosbidfp": C.COUSUB_FULL,
        "tax_year": C.TAX_YEAR,
        "db_table": C.DB_TABLE,
        "n_parcels": len(props),
        "n_labeled": sum(1 for p in props if p.get("lot")),
        "match_counts": match_counts,
        "unique_tax_accounts_matched": len(unique_accts),
        "tax_roll_unique_parcels": roll["unique_parcels"],
        "tax_roll_sum_acres": roll["sum_taxacres"],
        "sum_calcacres": round(total_ac, 2),
        "town_boundary_acres": round(town_ac, 2),
        "coverage_of_town_pct": round(100.0 * total_ac / town_ac, 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "outside_area_m2": round(outside_m2, 3),
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "tiny_interior_holes_lt_10m2": tiny_holes,
        "pairwise_overlaps_gt_0_01m2": n_ov,
        "overlap_sum_m2": round(sum_ov, 4),
        "overlap_max_m2": round(max_ov, 4),
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(med_ratio, 4) if med_ratio is not None else None,
        "area_ratio_within_25pct": round(w25, 2),
        "area_ratio_within_50pct": round(w50, 2),
    }

    rep_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Full town QA render
    bx0, by0, bx1, by1 = bnd.bounds
    _render_vs_tiger(
        geoms, props, bnd, ref,
        os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"),
        (bx0 - 300, by0 - 300, bx1 + 300, by1 + 300),
        m_per_px=6.5,
        title=f"Ashland, ME ({len(props)} parcels, {total_ac:,.0f}/{town_ac:,.0f} ac) vs TIGER",
    )
    # Village center zoom
    _render_vs_tiger(
        geoms, props, bnd, ref,
        os.path.join(C.QA_DIR, "final_village_vs_tiger.png"),
        (544000, 5163300, 547600, 5165200),
        m_per_px=1.5,
        title="Ashland Village (Maps 37-49) vs TIGER",
    )
    # Sheridan zoom
    _render_vs_tiger(
        geoms, props, bnd, ref,
        os.path.join(C.QA_DIR, "final_sheridan_vs_tiger.png"),
        (544500, 5166200, 546500, 5168000),
        m_per_px=1.5,
        title="Sheridan Village (Maps 50-52) vs TIGER",
    )


if __name__ == "__main__":
    main()
