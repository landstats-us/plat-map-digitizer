"""Extract native vector Tax Lots, sheet boundaries, waterbodies, and hooks from the GeoPDF."""

from __future__ import annotations

import pymupdf
from shapely.geometry import mapping
from shapely.ops import unary_union

from .config import (
    BOUNDARY_GEOJSON,
    HOOKS_GEOJSON,
    INDEX_PAGE,
    INTERMEDIATE_DIR,
    RAW_PARCELS_GEOJSON,
    SHEET_FILL_COLORS,
    SHEET_PAGES,
    SHEETS_GEOJSON,
    TAX_MAP_PDF,
    UTM_CRS,
    WATERBODIES_GEOJSON,
)
from .geo_utils import (
    area_acres,
    drawing_to_lines,
    drawing_to_polygon,
    extract_polygonal,
    get_page_geotransform,
    load_boundary_utm,
    make_pt_transform,
    to_multipolygon,
    write_geojson,
)


def main() -> None:
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(TAX_MAP_PDF)

    gt1 = get_page_geotransform(TAX_MAP_PDF, INDEX_PAGE)
    tx1 = make_pt_transform(gt1)
    p1 = doc[INDEX_PAGE - 1]
    p1_drawings = p1.get_drawings()

    # 1. Sheet boundary polygons from Page 1 'TaxMapBoundary Index'
    sheets = {}
    sheet_features = []
    for d in p1_drawings:
        if d.get("layer") != "TaxMapBoundary Index" or not d.get("fill"):
            continue
        rgb = tuple(round(x, 3) for x in d["fill"])
        if rgb not in SHEET_FILL_COLORS:
            continue
        map_name = SHEET_FILL_COLORS[rgb]
        geom = drawing_to_polygon(d, tx1, bez_steps=16, min_area=1.0)
        if geom is None:
            continue
        sheets[map_name] = geom
        sheet_features.append(
            {
                "type": "Feature",
                "properties": {"map": map_name, "acres": round(area_acres(geom), 2)},
                "geometry": mapping(to_multipolygon(geom)),
            }
        )
    write_geojson(SHEETS_GEOJSON, sheet_features, crs_name=UTM_CRS)
    print(f"Extracted {len(sheets)} sheet polygons: {sorted(sheets.keys())}")

    # 2. All 309 Tax Lot vector polygons from Page 1 (unclipped town-wide layer)
    parcel_features = []
    raw_idx = 0
    for d in p1_drawings:
        if d.get("layer") != "Tax Lot":
            continue
        geom = drawing_to_polygon(d, tx1, bez_steps=20, min_area=1.0)
        if geom is None:
            continue
        mp = to_multipolygon(geom)
        # Assign sheet by maximum intersection area (fallback: nearest sheet)
        scores = {m: mp.intersection(sg).area for m, sg in sheets.items()}
        best_map = max(scores, key=scores.get)
        cov = scores[best_map] / mp.area if mp.area else 0.0
        parcel_features.append(
            {
                "type": "Feature",
                "properties": {
                    "raw_idx": raw_idx,
                    "map": best_map,
                    "sheet_cov": round(cov, 4),
                    "calcacres": round(area_acres(mp), 4),
                    "n_parts": len(mp.geoms),
                    "n_holes": sum(len(g.interiors) for g in mp.geoms),
                },
                "geometry": mapping(mp),
            }
        )
        raw_idx += 1

    write_geojson(RAW_PARCELS_GEOJSON, parcel_features, crs_name=UTM_CRS)
    counts = {}
    for f in parcel_features:
        m = f["properties"]["map"]
        counts[m] = counts.get(m, 0) + 1
    tot_ac = sum(f["properties"]["calcacres"] for f in parcel_features)
    print(f"Extracted {len(parcel_features)} raw Tax Lot polygons ({tot_ac:.2f} ac): {counts}")

    # 3. Waterbody polygons from Page 1 ('Waterbody' + 'Sly Brook Lakes'), clipped to town boundary
    bnd_utm = load_boundary_utm(BOUNDARY_GEOJSON)
    wb_geoms = []
    wb_features = []
    for d in p1_drawings:
        lyr = d.get("layer")
        if lyr not in ("Waterbody", "Sly Brook Lakes"):
            continue
        if not d.get("fill"):
            continue
        g = drawing_to_polygon(d, tx1, bez_steps=16, min_area=1.0)
        if g is None:
            continue
        # Ignore full-page/town-backdrop fills (> 5,000 ac)
        if area_acres(g) > 5000:
            continue
        gc = extract_polygonal(g.intersection(bnd_utm), min_area=1.0)
        if gc is not None:
            wb_geoms.append(gc)
            wb_features.append(
                {
                    "type": "Feature",
                    "properties": {"layer": lyr, "acres": round(area_acres(gc), 4)},
                    "geometry": mapping(to_multipolygon(gc)),
                }
            )
    write_geojson(WATERBODIES_GEOJSON, wb_features, crs_name=UTM_CRS)
    wb_ac = area_acres(unary_union(wb_geoms)) if wb_geoms else 0.0
    print(f"Extracted {len(wb_features)} waterbody features in town (union {wb_ac:.2f} ac)")

    # 4. Land/Parcel hook lines from Pages 3-7 (for multi-part parcel QC)
    hook_features = []
    for map_name, page_1idx in SHEET_PAGES.items():
        gt = get_page_geotransform(TAX_MAP_PDF, page_1idx)
        tx = make_pt_transform(gt)
        page = doc[page_1idx - 1]
        for d in page.get_drawings():
            lyr = d.get("layer") or ""
            if "hook" not in lyr.lower():
                continue
            for ls in drawing_to_lines(d, tx):
                hook_features.append(
                    {
                        "type": "Feature",
                        "properties": {"map": map_name, "layer": lyr, "length_m": round(ls.length, 2)},
                        "geometry": mapping(ls),
                    }
                )
    write_geojson(HOOKS_GEOJSON, hook_features, crs_name=UTM_CRS)
    print(f"Extracted {len(hook_features)} land/parcel hook line segments")


if __name__ == "__main__":
    main()
