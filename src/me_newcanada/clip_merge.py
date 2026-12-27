"""Dissolve hooked multi-part lots, clip to TIGER, enforce zero overlap & sliver-hole guard."""

from __future__ import annotations

import json
import re
from collections import defaultdict

from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

from .config import (
    BOUNDARY_GEOJSON,
    FINAL_PARCELS_GEOJSON,
    FINAL_PARCELS_UTM_GEOJSON,
    LABELED_PARCELS_GEOJSON,
    OUT_CRS,
    OUTPUT_DIR,
    SLIVER_HOLE_MAX_M2,
    UTM_CRS,
    WATERBODIES_GEOJSON,
)
from .geo_utils import (
    area_acres,
    extract_polygonal,
    load_boundary_utm,
    reproject_geom,
    to_multipolygon,
    write_geojson,
)

MAP_ORDER = {"1": 1, "2A": 2, "2B": 3, "2C": 4, "3": 5}


def lot_sort_key(lot: str | None) -> tuple[int, int, str]:
    if not lot:
        return (1, 999999, "")
    m = re.match(r"^(\d+)(.*)$", lot)
    if m:
        return (0, int(m.group(1)), m.group(2))
    return (1, 999999, lot)


def absorb_sliver_holes(mp, other_union, water_union, max_hole_m2: float):
    """Remove interior holes smaller than max_hole_m2 that contain no waterbody or parcel."""
    mp = to_multipolygon(mp)
    new_parts = []
    absorbed_cnt = 0
    absorbed_area = 0.0
    for pg in mp.geoms:
        kept_holes = []
        for ring in pg.interiors:
            hole_pg = make_valid(Polygon(ring))
            ha = hole_pg.area
            if ha < max_hole_m2:
                has_water = water_union is not None and hole_pg.intersection(water_union).area > 0.1
                has_parcel = other_union is not None and hole_pg.intersection(other_union).area > 0.1
                if not has_water and not has_parcel:
                    absorbed_cnt += 1
                    absorbed_area += ha
                    continue
            kept_holes.append(ring.coords)
        new_parts.append(Polygon(pg.exterior.coords, kept_holes))
    return to_multipolygon(unary_union(new_parts)), absorbed_cnt, absorbed_area


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bnd_utm = load_boundary_utm(BOUNDARY_GEOJSON)
    wb_fc = json.loads(WATERBODIES_GEOJSON.read_text())["features"]
    water_union = unary_union([shape(f["geometry"]) for f in wb_fc]) if wb_fc else None

    labeled_fc = json.loads(LABELED_PARCELS_GEOJSON.read_text())["features"]

    # 1. Group & dissolve legitimate hooked multi-part lots by parcelid
    grouped: dict[str, list[dict]] = defaultdict(list)
    for f in labeled_fc:
        pid = f["properties"]["parcelid"]
        if not pid:
            raise ValueError(f"Unassigned parcelid on raw_idx={f['properties']['raw_idx']}")
        grouped[pid].append(f)

    records = []
    dissolved_groups = []
    for pid, items in grouped.items():
        items.sort(key=lambda f: -shape(f["geometry"]).area)
        base = dict(items[0]["properties"])
        merged_geom = extract_polygonal(make_valid(unary_union([shape(f["geometry"]) for f in items])))
        if merged_geom is None:
            continue
        if len(items) > 1:
            dissolved_groups.append((pid, len(items)))
            notes_parts = []
            seen = set()
            for it in items:
                n = it["properties"].get("notes")
                if n and n not in seen:
                    notes_parts.append(n)
                    seen.add(n)
            notes_parts.append(f"Dissolved {len(items)} hooked/multi-part polygons into one tax lot")
            base["notes"] = "; ".join(notes_parts)
        raw_idxs = sorted(it["properties"]["raw_idx"] for it in items)
        base["raw_idxs"] = raw_idxs
        base["n_raw_parts"] = len(items)
        records.append({"props": base, "geom": merged_geom})

    print(f"Dissolved {len(labeled_fc)} raw polygons into {len(records)} unique tax lots; multi-part lots: {sorted(dissolved_groups)}")

    # 2. Clip to PostGIS TIGER town boundary
    clipped = []
    outside_dropped_ac = 0.0
    for rec in records:
        g_orig = rec["geom"]
        g_clip = extract_polygonal(make_valid(g_orig.intersection(bnd_utm)), min_area=1.0)
        if g_clip is None:
            print(f"  WARNING: dropped parcel wholly outside TIGER: {rec['props']['parcelid']} ({area_acres(g_orig):.3f} ac)")
            continue
        diff_ac = area_acres(g_orig) - area_acres(g_clip)
        if diff_ac > 0:
            outside_dropped_ac += diff_ac
        rec["geom"] = to_multipolygon(g_clip)
        clipped.append(rec)
    print(f"Clipped to TIGER boundary: kept {len(clipped)} lots, trimmed {outside_dropped_ac:.2f} ac outside boundary")

    # 3. Zero-overlap topology: smallest-area lot keeps its exact footprint; larger neighbors trimmed
    clipped.sort(key=lambda r: r["geom"].area)
    accepted_geoms = []
    trimmed_pairs = 0
    trimmed_m2 = 0.0
    for rec in clipped:
        g = rec["geom"]
        if accepted_geoms:
            tree = STRtree(accepted_geoms)
            hit_idxs = tree.query(g, predicate="intersects")
            if len(hit_idxs) > 0:
                ov_union = unary_union([accepted_geoms[i] for i in hit_idxs])
                inter_area = g.intersection(ov_union).area
                if inter_area > 0.0:
                    g_new = extract_polygonal(make_valid(g.difference(ov_union)), min_area=1.0)
                    if g_new is None:
                        raise RuntimeError(f"Parcel {rec['props']['parcelid']} vanished during overlap removal!")
                    g = to_multipolygon(g_new)
                    trimmed_pairs += 1
                    trimmed_m2 += inter_area
        rec["geom"] = g
        accepted_geoms.append(g)
    print(f"Overlap removal: trimmed {trimmed_pairs} larger lots, total {trimmed_m2:.2f} m2 ({trimmed_m2/4046.8564224:.4f} ac)")

    # 4. Interior-hole sliver guard (absorb tiny <50 m2 holes with no waterbody or parcel inside)
    all_geoms = [r["geom"] for r in clipped]
    all_tree = STRtree(all_geoms)
    total_absorbed_holes = 0
    total_absorbed_m2 = 0.0
    for i, rec in enumerate(clipped):
        g = rec["geom"]
        if sum(len(pg.interiors) for pg in g.geoms) == 0:
            continue
        other_idxs = [j for j in all_tree.query(g) if j != i]
        other_union = unary_union([all_geoms[j] for j in other_idxs]) if other_idxs else None
        g_clean, cnt, area = absorb_sliver_holes(g, other_union, water_union, SLIVER_HOLE_MAX_M2)
        if cnt:
            rec["geom"] = g_clean
            all_geoms[i] = g_clean
            total_absorbed_holes += cnt
            total_absorbed_m2 += area
    print(f"Sliver-hole guard (<{SLIVER_HOLE_MAX_M2:.0f} m2): absorbed {total_absorbed_holes} holes ({total_absorbed_m2:.2f} m2)")

    # 5. Deterministic ordering, reproject to EPSG:4326, and re-run zero-overlap trim in 4326
    # (prevents tiny 0.02–4 m2 straight-edge reprojection bows where neighbors share a long edge with T-junctions)
    clipped.sort(key=lambda r: (MAP_ORDER.get(r["props"]["map"], 99), lot_sort_key(r["props"]["lot"]), r["props"]["parcelid"]))
    for new_id, rec in enumerate(clipped, start=1):
        rec["id"] = new_id
        rec["geom_wgs"] = to_multipolygon(reproject_geom(rec["geom"], UTM_CRS, OUT_CRS))

    wgs_order = sorted(clipped, key=lambda r: r["geom"].area)
    accepted_wgs = []
    wgs_trimmed = 0
    for rec in wgs_order:
        g = rec["geom_wgs"]
        if accepted_wgs:
            tree = STRtree(accepted_wgs)
            hit_idxs = tree.query(g, predicate="intersects")
            if len(hit_idxs) > 0:
                ov_union = unary_union([accepted_wgs[i] for i in hit_idxs])
                inter = g.intersection(ov_union)
                if not inter.is_empty and inter.area > 0.0:
                    g_new = extract_polygonal(make_valid(g.difference(ov_union)), min_area=0.0)
                    if g_new is None:
                        raise RuntimeError(f"Parcel {rec['props']['parcelid']} vanished during 4326 overlap removal!")
                    g = to_multipolygon(g_new)
                    wgs_trimmed += 1
        rec["geom_wgs"] = g
        accepted_wgs.append(g)
    print(f"EPSG:4326 reprojection bow trim: trimmed {wgs_trimmed} larger lots")

    utm_features = []
    wgs_features = []
    for rec in clipped:
        new_id = rec["id"]
        p = rec["props"]
        g_utm = to_multipolygon(rec["geom"])
        g_wgs = rec["geom_wgs"]
        calcac = round(area_acres(g_utm), 4)
        props = {
            "id": new_id,
            "parcelid": p["parcelid"],
            "map": p["map"],
            "lot": p["lot"],
            "map_lot_raw": p["map_lot_raw"],
            "source_sheet": f"Map {p['map']}",
            "calcacres": calcac,
            "taxacres": None,
            "area_ratio": None,
            "tax_roll_match": (
                "pdf_table" if p.get("label_source") == "table"
                else ("unlabeled" if p.get("confidence") == "unlabeled" else "map_face")
            ),
            "owner": p["owner"],
            "deed_ref": p["deed_ref"],
            "book": p["book"],
            "page": p["page"],
            "n_parts": len(g_utm.geoms),
            "raw_label": p["raw_label"],
            "confidence": p["confidence"],
            "notes": p["notes"],
        }
        utm_features.append({"type": "Feature", "properties": props, "geometry": mapping(g_utm)})
        wgs_features.append({"type": "Feature", "properties": props, "geometry": mapping(g_wgs)})

    write_geojson(FINAL_PARCELS_UTM_GEOJSON, utm_features, crs_name=UTM_CRS)
    write_geojson(FINAL_PARCELS_GEOJSON, wgs_features, crs_name=OUT_CRS)
    tot_ac = sum(f["properties"]["calcacres"] for f in utm_features)
    print(f"Wrote {len(utm_features)} final tax lots ({tot_ac:.2f} ac) to {FINAL_PARCELS_GEOJSON}")


if __name__ == "__main__":
    main()
