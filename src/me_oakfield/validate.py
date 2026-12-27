"""Validate output/oakfield/parcels.geojsonl and write qa/oakfield/validation_report.json."""
from __future__ import annotations
import json
import os
import re
import statistics
from shapely import STRtree
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _sheet_sort_key(k: str):
    m = re.fullmatch(r"(\d+)([A-Z]*)", str(k))
    return (int(m.group(1)), m.group(2)) if m else (999, str(k))


def validate():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"Empty {C.PARCELS_GEOJSONL}")

    roll = json.load(open(C.TAX_ROLL_JSON))
    bdy_utm = G.load_boundary_utm()
    bdy_ac = bdy_utm.area * G.ACRES_PER_M2

    geoms_geo = [shape(f["geometry"]) for f in feats]
    geoms_utm = [G.to_utm(g) for g in geoms_geo]
    props = [f["properties"] for f in feats]

    n = len(feats)
    n_invalid = sum(1 for g in geoms_geo if not g.is_valid)
    n_empty = sum(1 for g in geoms_geo if g.is_empty)
    n_lot = sum(1 for p in props if p.get("lot"))
    n_linked = sum(1 for p in props if p.get("tax_account") is not None)
    distinct_accts = set()
    for p in props:
        if p.get("tax_account") is not None:
            distinct_accts.add(int(p["tax_account"]))
        for sa in (p.get("secondary_accounts") or []):
            if sa.get("account") is not None:
                distinct_accts.add(int(sa["account"]))

    roll_with_ml = [a for a in roll["accounts"] if a.get("map_lot_raw") and a.get("map") != "99"]
    total_roll_accts = len(roll_with_ml)
    total_roll_val = sum(a["total_value"] for a in roll_with_ml)
    total_roll_tax = sum(a["tax_amount"] for a in roll_with_ml)
    # Also compute coverage excluding missing online sheets (9 and 22A)
    avail_accts = [a for a in roll_with_ml if a.get("map") not in ("9", "22A")]
    avail_val = sum(a["total_value"] for a in avail_accts)
    avail_tax = sum(a["tax_amount"] for a in avail_accts)
    linked_val = sum(a["total_value"] for a in roll_with_ml if a["account"] in distinct_accts)
    linked_tax = sum(a["tax_amount"] for a in roll_with_ml if a["account"] in distinct_accts)
    linked_avail = sum(1 for a in avail_accts if a["account"] in distinct_accts)

    sum_calc_ac = sum(float(p["calcacres"]) for p in props)
    ratios = [float(p["area_ratio"]) for p in props if p.get("area_ratio") is not None]
    ratios_ok = sum(1 for r in ratios if 0.5 <= r <= 2.0)

    tree = STRtree(geoms_utm)
    n_overlap_pairs = 0
    max_overlap_m2 = 0.0
    sum_overlap_m2 = 0.0
    for i, gi in enumerate(geoms_utm):
        for j in tree.query(gi):
            if j <= i:
                continue
            ov = gi.intersection(geoms_utm[j]).area
            if ov > 0.05:
                n_overlap_pairs += 1
                sum_overlap_m2 += ov
                if ov > max_overlap_m2:
                    max_overlap_m2 = ov

    n_sliver_holes = 0
    total_holes = 0
    for g in geoms_utm:
        mp = G.to_multipolygon(g)
        if not mp:
            continue
        for poly in mp.geoms:
            for h in poly.interiors:
                total_holes += 1
                if Polygon(h).area < 150.0:
                    n_sliver_holes += 1

    u = unary_union(geoms_utm)
    in_bdy_m2 = u.intersection(bdy_utm).area
    containment_pct = 100.0 * in_bdy_m2 / max(1.0, u.area)
    coverage_pct = 100.0 * in_bdy_m2 / max(1.0, bdy_utm.area)

    by_map = {}
    for p in props:
        m = str(p["map"])
        by_map.setdefault(m, {"polys": 0, "linked": 0, "acres": 0.0})
        by_map[m]["polys"] += 1
        if p.get("tax_account") is not None:
            by_map[m]["linked"] += 1
        by_map[m]["acres"] = round(by_map[m]["acres"] + float(p["calcacres"]), 1)

    report = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "cosbidfp": C.COUSUB_FULL,
        "tax_year": C.TAX_YEAR,
        "tiger_town_acres": round(bdy_ac, 1),
        "n_sheets_digitized": len(C.ALL_SHEETS),
        "missing_online_sheets": ["9", "22A"],
        "n_parcels": n,
        "n_invalid": n_invalid,
        "n_empty": n_empty,
        "n_with_lot": n_lot,
        "n_linked_primary": n_linked,
        "n_distinct_accounts_linked": len(distinct_accts),
        "n_roll_accounts_with_maplot_excl_99": total_roll_accts,
        "account_coverage_pct": round(100.0 * len(distinct_accts) / max(1, total_roll_accts), 2),
        "account_coverage_avail_sheets_pct": round(100.0 * linked_avail / max(1, len(avail_accts)), 2),
        "value_coverage_pct": round(100.0 * linked_val / max(1, total_roll_val), 2),
        "tax_coverage_pct": round(100.0 * linked_tax / max(1, total_roll_tax), 2),
        "sum_calcacres": round(sum_calc_ac, 1),
        "union_coverage_of_town_pct": round(coverage_pct, 2),
        "containment_in_tiger_pct": round(containment_pct, 3),
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(statistics.median(ratios), 3) if ratios else None,
        "area_ratio_within_0.5_2.0_pct": round(100.0 * ratios_ok / max(1, len(ratios)), 1) if ratios else None,
        "overlap_pairs_gt_0.05m2": n_overlap_pairs,
        "sum_overlap_m2": round(sum_overlap_m2, 3),
        "max_overlap_m2": round(max_overlap_m2, 3),
        "total_interior_holes": total_holes,
        "sliver_holes_lt_150m2": n_sliver_holes,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: _sheet_sort_key(kv[0]))),
    }
    out_path = os.path.join(C.QA_DIR, "validation_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate()
