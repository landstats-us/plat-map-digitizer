---
type: data-contract
title: Output Format, Geodesic Area, and CRS Conventions
description: Repo-wide data contracts for the Maine plat-map digitizer — newline-delimited GeoJSON output with 7-dp coordinate rounding (and its self-intersection gotcha), geodesic GRS80 area as the only acceptable real-world measurement, the WGS84-output / UTM-workspace CRS pattern, and the shared geo_utils.py helper surface.
tags: [data-format, geojsonl, coordinate-reference-systems, geodesic-area, shapely, pyproj, output-contract]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-7acba1de8dedb052c1ece28d
    resource: repo://src/me_cornish/clip.py
  - id: openwiki-source-5b77fb539bde89686e0deb7a
    resource: repo://src/me_cornish/config.py
  - id: openwiki-source-0d5e5168ceedd9609245a887
    resource: repo://src/me_cornish/geo_utils.py
  - id: openwiki-source-ab908be40980ce0e469772b8
    resource: repo://src/me_farmingdale/config.py
  - id: openwiki-source-12c14d75e3364dc5d5a0f6fd
    resource: repo://src/me_leeds/clip.py
  - id: openwiki-source-07fbc2aecdae6676d3381f58
    resource: repo://src/me_leeds/config.py
  - id: openwiki-source-285f56189f5b10a30d39bb0d
    resource: repo://src/me_leeds/validate.py
  - id: openwiki-source-b2993ce3b37d3200f2795327
    resource: repo://src/me_livermore/georeference.py
  - id: openwiki-source-18613c7bc1a2972ed0142931
    resource: repo://src/me_newfield/validate.py
  - id: openwiki-source-13283d84a3bff48ab83cb291
    resource: repo://src/me_parsonsfield/clip.py
  - id: openwiki-source-ad2753dd8f3d0fb5fd5699e3
    resource: repo://src/me_windsor/build_app.py
  - id: openwiki-source-dc7c3ea68e48f78411b64aac
    resource: repo://src/me_windsor/clip.py
  - id: openwiki-source-e84cb4bd46ef399e50520e7c
    resource: repo://src/me_windsor/config.py
  - id: openwiki-source-692f1bf0b0bb1c6905974934
    resource: repo://src/me_windsor/geo_utils.py
  - id: openwiki-source-9f549bbaea69da3f6f225148
    resource: repo://src/me_windsor/README.md
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Output Format, Geodesic Area, and CRS Conventions

Every town digitizer under `src/me_<town>/` emits the same artifacts under the same
rules. This page documents the four contracts that make the outputs interchangeable
across towns: the newline-delimited GeoJSON format, the rounding/self-intersection
gotcha, the geodesic-area invariant, and the dual-CRS working pattern — plus the
shared `geo_utils.py` helper surface that enforces all of them.

Related: [Repository layout](../architecture/repository-layout.md),
[Run pipeline](../workflows/run-pipeline.md),
[Validation and QA](../workflows/validation-and-qa.md).

## The `.geojsonl` output contract

Parcels are written as **newline-delimited GeoJSON** (`.geojsonl`): one complete
RFC-7946 `Feature` per line, coordinates rounded to **7 decimal places** (~1 cm in
degrees), serialized with `json.dumps(..., separators=(", ", ": "),
ensure_ascii=False)`. This is deliberately *not* a `FeatureCollection`: the format is
streamable and diff-friendly, GDAL reads it via its **GeoJSONSeq** driver, and QGIS and
BigQuery consume it directly. Each town's `viewer.html` parses the file client-side.

**Town boundary files are the exception** — they stay `FeatureCollection`. Each town
ships `<town>_boundary.geojson` (e.g. `parsonsfield_boundary.geojson`,
`cornish_boundary.geojson`), written from the same WGS84 geometry the parcels were
clipped to, so a parcel edge cut at the town line and the boundary share identical
coordinates.

The standard per-town output set (in `output/<town>/`, except Windsor whose outputs
sit at the `output/` root — it was the first town):

| File | Content |
|---|---|
| `parcels.geojsonl` | the town-bounded, clipped fabric (one Feature per line) |
| `parcels_raw.geojsonl` | the unclipped fabric, preserved before clipping |
| `parcels_<sheet>.geojsonl` | the same features split per map sheet |
| `viewer.html` | per-town Leaflet viewer (built by `build_app.py`) |
| `area_reconciliation.csv` | digitized vs. printed-acreage comparison (towns with OCR'd acreages) |
| `<town>_boundary.geojson` | the cousub boundary, as a `FeatureCollection` |

Feature properties carry at least `id`, `sheet`, `lot_id`, `acreage_label`,
`area_acres_geom` (geodesic area of the written geometry, acres),
`area_acres_scale` (full-parcel area at the calibrated map scale, used for area
reconciliation), and `edge_touch`; clipping additionally sets `clipped` and, in
Windsor, `area_acres_full` (the pre-clip area, so reconciliation is unaffected by
clipping).

## The 7-dp rounding gotcha (and its fix)

Geometry validity is fixed **in projected space** (`make_valid` / `buffer(0)` on UTM or
State Plane geometries), but the file is written in lon/lat rounded to 7 dp. Plain
rounding at write time can **re-introduce the very self-intersections that were
repaired**, leaving the written geometry invalid.

The invariant, documented in the root README and enforced in the pipelines: after
converting a parcel to WGS84, **re-snap to the output precision grid and re-validate
before writing** —

```python
geo = shapely.set_precision(G.to_geo(geom), 1e-7)   # snap to the 7-dp grid
geo = make_valid(geo)                               # re-validate the snapped geometry
```

`shapely.set_precision(..., 1e-7)` pins every coordinate exactly onto the grid the
writer will round to, so the rounding is a no-op and the validated geometry is what
lands on disk. Parsonsfield names this `OUT_GRID = 1e-7` ("7 dp, matches
`write_geojsonl` rounding") and runs geometries through `_clean`
(`make_valid`, which splits self-intersecting rings into valid lobes rather than
shrinking them like `buffer(0)`) before and after the snap; Livermore's
`georeference.py` and the Leeds/Temple clip stages apply the same
`set_precision(1e-7)` + `buffer(0)`/`make_valid` pattern. Any new writer that
rounds coordinates must reproduce this fix — writing the geometry straight out of a
projected-space repair does **not** satisfy the contract.

## Area is always geodesic (GRS80)

All real-world areas are measured **on the ellipsoid** with
`pyproj.Geod(ellps="GRS80")` — never in a projected CRS (UTM / State Plane) and never
as planar lon/lat. The helper surface is `geodesic_area_m2` (via
`Geod.geometry_area_perimeter`, handling holes and multipart geometry through the
signed-area algorithm) and `geodesic_area_acres` (`ACRES_PER_M2 = 1 / 4046.8564224`).
GRS80 ≡ NAD83, and WGS84 differs from it by less than 1e-6, so the choice is robust
across the lon/lat geodetic datatypes in play.

Why it matters — measured on Windsor's own reference geometry:

| Method | Windsor cousub area | Error |
|---|---|---|
| Geodesic (GRS80) | 92,003,954.75 m² | matches the reference 92,003,888.0567 m² to **0.00007%** |
| UTM 19N planar | 91,935,189 m² | understates by **~69,000 m²** (~0.07%) |

Projected CRSs distort area, and the distortion is systematic, not noise. Leeds's
`validate.py` states the contract in its module docstring ("All real-world AREAS are
GEODESIC (GRS80 ellipsoid), never planar") and labels its containment/coverage report
`"area_method": "geodesic (GRS80 ellipsoid)"`; every feature property named
`area_acres_geom` is computed through `G.geodesic_area_acres`.

**Geometry *operations* may still run projected.** Intersection, union, clipping, and
containment/overlap checks execute in UTM (or the map's native grid) because boolean
ops are more robust on metric coordinates, and area *ratios* (e.g. Windsor's
clip decision `inter.area / gu.area`) are planar by design — the projection distortion
cancels in the ratio. Only the reported **area** is measured geodesically, after
reprojection to WGS84. Windsor's `clip.py` does exactly this: planar intersection in
UTM, then `geodesic_area_acres` on the WGS84 result.

## The CRS pattern: `CRS_GEO` output, `CRS_WORK` workspace

Each town's `config.py` declares the dual-CRS split:

| Symbol | Value | Role |
|---|---|---|
| `CRS_GEO` | `EPSG:4326` (WGS84) | the output GeoJSON / GeoJSONL CRS for all parcels |
| `CRS_WORK` | `EPSG:26919` (UTM 19N, meters) for most towns | metric workspace for geometry ops, fitting, areas, overlaps, lengths |
| `CRS_WORK` | `EPSG:26984` (Maine State Plane West) for Farmingdale | the maps' **native** plotted grid (title block: "MAINE STATE PLANE COORDINATE GRID; WEST ZONE; NAD 1983") |
| `CRS_UTM` | `EPSG:26919` (Farmingdale only) | kept for cross-town comparison |

Farmingdale is the one town whose `CRS_WORK` is not UTM: its 2024 vector maps are
plotted on Maine State Plane West, so page→ground is a pure scale + translation with
no rotation in that grid, and `config.py` also ships `COUSUB_WORK`
(`farmingdale_spwest.geojson`) alongside the UTM and 4326 cousub extracts. Windsor's
`config.py` comment records the same intent for UTM towns: `CRS_WORK` is "for
area/overlap/length math" — which, per the invariant above, means overlap/length/
robustness, never reported area.

The transforms themselves are centralized in `geo_utils.py`: module-level
`Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)` pairs
(`_to_utm` / `_to_geo`) exposed as `to_utm(geom)` / `to_geo(geom)` via
`shapely.ops.transform`. Pipelines never construct their own pyproj transformers;
reprojection always goes through these two functions, which keeps the CRS pair in
`config.py` the single point of change.

## The shared `geo_utils.py` surface

`geo_utils.py` is **duplicated into each town package rather than imported from a
common module** — the reusable core is the technique, not a single import (the root
README calls this out explicitly). Copies are near-identical but not byte-identical:
Windsor's module also carries the full 2D point-set alignment toolkit (similarity fit,
ICP, coarse-rotation search) it uses for georeferencing, while Cornish's copy swaps in
town-specific helpers (`parcel_anchor_m`) and a 600-point `resample_ring`. The
contract-bearing surface every copy provides:

| Helper | Contract |
|---|---|
| `write_geojsonl(features, path, ndigits=7)` | the `.geojsonl` format: one rounded Feature per line |
| `read_geojsonl(path)` | the matching reader (skips blank lines) |
| `geodesic_area_m2` / `geodesic_area_acres` | the only acceptable real-world area measurement |
| `to_utm` / `to_geo` | the `CRS_GEO` ↔ `CRS_WORK` transforms |
| `load_cousub_geo` / `load_cousub_utm` | the town boundary in both CRSs (largest polygon of a MultiPolygon) |
| `ACRES_PER_M2` | the one acres↔m² constant (1/4046.8564224) |

Because the file is copied per town, a change to the output contract (precision,
separator style, rounding rule) must be applied to every copy — there is no single
module to edit.

## Contract enforcement flow

```mermaid
flowchart TD
    A["parcels in projected space (CRS_WORK)"] --> B["repair ops: intersection, clip, make_valid"]
    B --> C["to_geo: transform to EPSG:4326"]
    C --> D["shapely.set_precision(geo, 1e-7)"]
    D --> E["make_valid / buffer(0) re-check"]
    E --> F["geodesic_area_acres for area_acres_geom"]
    F --> G["write_geojsonl: round to 7 dp, one Feature per line"]
    G --> H["parcels.geojsonl, parcels_raw, per-sheet files"]
```

The flow each writer follows: fix geometry in the metric workspace, reproject, snap
and re-validate on the output grid, measure the final area geodesically, then write —
so the file on disk is valid, diffable, and its reported areas are ellipsoidal.

## Invariants and failure modes

- **Never measure area in `CRS_WORK` or as planar lon/lat** — projected area is
  systematically low (~0.07% on Windsor's cousub) and fails the Census ALAND
  cross-check.
- **Never write a rounded geometry that was not snapped-and-revalidated on the 7-dp
  grid** — rounding after a projected-space repair can recreate self-intersections in
  the output.
- **Keep `parcels.geojsonl` newline-delimited; keep boundary files a
  `FeatureCollection`** — tools (GDAL GeoJSONSeq, QGIS, BigQuery, the viewers) assume
  each shape.
- **Edits to the output contract touch N copies of `geo_utils.py`**, one per town
  package; there is no shared import to guard the change.
- Area *ratios* computed in the projected CRS are legitimate (distortion cancels);
  absolute areas are not.
