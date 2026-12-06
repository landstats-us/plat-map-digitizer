---
type: architecture
title: Repository Layout and Per-Town Package Conventions
description: How the Maine plat-map digitizer repo is organized — eleven self-contained per-town packages under src/me_<town>/, the data/<town>, output/<town>, and qa/<town> namespaces, the flat sibling-import convention, and the geo_utils.py duplication strategy.
tags: [repository-layout, architecture, package-conventions, georeferencing, maine-plat-maps]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-ea70eb6c045047448e446296
    resource: repo://.gitignore
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-5b77fb539bde89686e0deb7a
    resource: repo://src/me_cornish/config.py
  - id: openwiki-source-0d5e5168ceedd9609245a887
    resource: repo://src/me_cornish/geo_utils.py
  - id: openwiki-source-d832b004c9dc3b47dcd93382
    resource: repo://src/me_cornish/georeference.py
  - id: openwiki-source-c8addad579f34879d0790f6d
    resource: repo://src/me_cornish/run_all.py
  - id: openwiki-source-ab908be40980ce0e469772b8
    resource: repo://src/me_farmingdale/config.py
  - id: openwiki-source-12c14d75e3364dc5d5a0f6fd
    resource: repo://src/me_leeds/clip.py
  - id: openwiki-source-07fbc2aecdae6676d3381f58
    resource: repo://src/me_leeds/config.py
  - id: openwiki-source-0d1c6210e7ac485613dd73ea
    resource: repo://src/me_livermore/config.py
  - id: openwiki-source-e61a87f8320a4c6fbded7b5e
    resource: repo://src/me_newfield/run_all.py
  - id: openwiki-source-18613c7bc1a2972ed0142931
    resource: repo://src/me_newfield/validate.py
  - id: openwiki-source-943de130b4ad3f41275bbc06
    resource: repo://src/me_newfield/vectorize.py
  - id: openwiki-source-67cf6a4cb7ea9f6bd461b190
    resource: repo://src/me_otisfield/config.py
  - id: openwiki-source-10a7c4ddef2f7ab38d07d401
    resource: repo://src/me_pittston/config.py
  - id: openwiki-source-815e502d3bbb9ef627989c91
    resource: repo://src/me_somerville/config.py
  - id: openwiki-source-e0a97dc540201e7cee6130f5
    resource: repo://src/me_temple/validate.py
  - id: openwiki-source-ad2753dd8f3d0fb5fd5699e3
    resource: repo://src/me_windsor/build_app.py
  - id: openwiki-source-e84cb4bd46ef399e50520e7c
    resource: repo://src/me_windsor/config.py
  - id: openwiki-source-692f1bf0b0bb1c6905974934
    resource: repo://src/me_windsor/geo_utils.py
  - id: openwiki-source-697329ab89a708ba5f148384
    resource: repo://src/me_windsor/qa_overlay.py
  - id: openwiki-source-568b2d8612c40ef4f4f39b77
    resource: repo://src/me_windsor/run_all.py
  - id: openwiki-source-70fce05d2beda8d7891cfd77
    resource: repo://src/me_windsor/validate.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Repository Layout and Per-Town Package Conventions

The repo is a collection of eleven **self-contained per-town digitizer packages**, one per Maine
town under `src/me_<town>/`. Each package turns that town's municipal tax-map PDFs into
georeferenced parcel geometries (newline-delimited GeoJSON) anchored to the Census county
subdivision (cousub) boundary. Towns share a goal, output format, and a library of reusable
*techniques*, but each package is deliberately standalone: no shared Python package, no
cross-town imports, no base class. The only things tying a town package to the rest of the
repo are its namespaced data directories and its `config.py`, which resolves paths from the
package directory up to the repo root.

## Directory contract

```
src/me_<town>/        self-contained digitizer per town (run_all.py orchestrates)
  download.py         fetch tax-map PDFs + extract the Census cousub
  render.py           rasterize pages (raster towns) / extract (vector towns)
  calibrate.py        scale + neatline from /Measure dict or scale bar
  vectorize.py|extract  parcels from ink (raster) or PDF drawings (vector)
  labels.py / ocr.py  lot id, acreage, owner — OCR and/or vector text
  georeference.py     cousub-ICP anchor + per-sheet placement -> world GeoJSON
  clip.py             clip parcels to the cousub line
  validate.py         overlaps, containment, area/boundary reconciliation
  build_app.py        per-town Leaflet viewer.html
  geo_utils.py        shared helpers (copied per town, not shared)
  README.md           town-specific data facts, decisions, and results

data/<town>/          source PDFs + regenerable intermediates (gitignored)
  pdfs/ raster/ work/ georef/ reference/
data/reference/       shared TIGER cousub shapefile (tl_2024_23_cousub)
output/<town>/        parcels.geojsonl, per-sheet files, viewer.html, area CSV
qa/<town>/            overlay/QA renders + validation_report.json
requirements.txt      Python deps
```

The layout is described in the root [README](../../README.md) "Repository layout" section and
followed exactly by each town's `config.py`. Two historical exceptions matter:

- **Windsor is the root layer.** It was the first town, so its directories predate the
  `<town>` namespacing: `me_windsor/config.py` points `OUTPUT_DIR` at `output/` and `QA_DIR` at
  `qa/` directly (root), not `output/windsor/` or `qa/windsor/`. Every other package
  (`DATA_DIR = os.path.join(ROOT, "data", TOWN)`, `OUTPUT_DIR = os.path.join(ROOT, "output", TOWN)`,
  `QA_DIR = os.path.join(ROOT, "qa", TOWN)`) is namespaced "so it never collides with the Windsor
  layer at the project root", per the town config docstrings.
- **`data/reference/` is shared.** The TIGER cousub shapefile (`tl_2024_23_cousub.shp`) is
  fetched once and referenced from every package via `SHARED_REF_DIR`; each package extracts
  its own town's cousub (WGS84 + UTM GeoJSON) into its private `data/<town>/reference/`.

Everything under `data/`, `output/`, and `qa/` is regenerable and gitignored (`.gitignore`
excludes `data/`, `output/`, `qa/*/overlay/`, `qa/*/vectorize/`, `qa/inspect/`, and the large
`data/reference/*.zip` archives). Each package's `config.py` `os.makedirs(...)` its directories
on import, so a fresh clone can run any stage without manual setup — except `download.py`,
which must fetch the PDFs and boundary first.

## Package anatomy and path resolution

Every package follows the same internal contract:

- **`config.py` is the single path/identity authority.** It computes `PKG_DIR` (the package
  dir) and `ROOT = os.path.dirname(os.path.dirname(PKG_DIR))` (the repo root), then derives all
  data/output/QA paths from `ROOT`, plus the town's sheet lists, `COUSUBFP`/`GEOID`, CRS codes
  (`EPSG:4326` output, `EPSG:26919` UTM 19N for geometry work), scale defaults, and TIGER
  reference constants (`ALAND_M2`, `AWATER_M2`, centroid).
- **`run_all.py` is the orchestrator.** It runs the other modules as subprocesses
  (`subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)` — Newfield
  instead imports them in-process via `importlib`), accepts stage names as CLI arguments, and
  **defaults to all stages except `download`** (the network stage is opt-in).
- **Every stage module is also runnable standalone** from inside the package directory — this is
  the documented debugging workflow.

### The flat sibling-import convention

Modules import siblings flatly — `import config as C`, `import geo_utils as G` — with no
packages or relative imports (stated in the town config docstrings, e.g. Cornish, Leeds,
Temple). This works because `run_all.py` runs each stage with `HERE` (the package dir) as the
script location, and stages are meant to be run from inside the package dir. The one exception
is Windsor, the oldest package, which still uses **absolute `src.` imports**
(`import src.me_windsor.config as C`) throughout. When adding a town, copy the newest
conventions, not Windsor's import style — see
[Add a New Town](../workflows/add-a-new-town.md).

### geo_utils.py is copied, not shared

Each of the eleven packages contains its own `geo_utils.py`; there is no common `src/` module.
The README states the rationale: *"the reusable core is the technique, not a single import."*
The duplicated helpers include `write_geojsonl`/`read_geojsonl` (the newline-delimited GeoJSON
output format, coordinates rounded to 7 dp, readable by GDAL's `GeoJSONSeq`) and
`geodesic_area_m2`/`geodesic_acres` (GRS80 ellipsoidal area — the mandated way to measure any
real-world area, never on a projected CRS). Copies drift by town: Windsor's `geo_utils.py` also
carries the similarity/ICP alignment machinery, while other towns' copies hold town-specific
additions. The practical consequence: **a fix to a shared technique must be applied to each
affected town's copy** — there is no single point of change.

## Data flow: one town package against the namespace dirs

```mermaid
flowchart TD
    DL["download.py"] -->|PDFs + cousub| DATA["data/town/ pdfs, raster, work, georef, reference"]
    REF["data/reference/ tl_2024_23_cousub.shp (shared)"] --> DL
    RD["render.py"] -->|grayscale rasters + neatline| DATA
    CAL["calibrate.py"] -->|scale + frame.json| DATA
    VEC["vectorize.py or extract"] -->|polys.json per sheet| DATA
    LBL["labels.py / ocr.py"] -->|lot id, acreage| DATA
    GR["georeference.py / assemble.py"] -->|"parcels_raw.geojsonl + transforms.json"| DATA
    GR -->|"parcels.geojsonl (pre-clip)"| OUT["output/town/"]
    CL["clip.py"] -->|cousub-clipped deliverable| OUT
    OUT -->|parcels.geojsonl| VAL["validate.py"]
    VAL -->|validation_report.json, area CSV| QA["qa/town/"]
    OUT --> APP["build_app.py"]
    QA -->|"validation_report.json (headline metrics)"| APP
    APP -->|viewer.html + thinned GeoJSON| OUT
    QAOV["qa_overlay.py"] -->|overlay renders| QA
    OUT -.->|parcels for rendering| QAOV
```

*Caption: a town package's stages read and write only its own `data/<town>/` intermediates,
its `output/<town>/` deliverables, and `qa/<town>/` renders; `build_app.py` consumes
`validate.py`'s `validation_report.json` to embed headline QA metrics in the viewer.*

Key artifacts and who owns them:

- **`output/<town>/parcels.geojsonl`** — the deliverable: one GeoJSON `Feature` per line
  (GeoJSONSeq), written by the georeference/clip stage (e.g. Cornish `georeference.py`,
  Leeds `clip.py`). Accompanied by `parcels_raw.geojsonl`, per-sheet files, and an area
  reconciliation CSV. Windsor's copy lives at `output/parcels.geojsonl` (root).
- **`output/<town>/viewer.html`** — a self-contained Leaflet app written by `build_app.py`,
  which parses the geojsonl client-side and injects headline stats read from
  `qa/<town>/validation_report.json` (every town's `build_app.py` opens that file).
- **`qa/<town>/validation_report.json`** — the machine-readable QA contract written by
  `validate.py` (area reconciliation, overlaps, containment, coverage, geometry validity),
  consumed by `build_app.py` and rendered by `qa_overlay.py` PNG overlays into
  `qa/<town>/georef/`.
- **`data/<town>/{raster,work,georef}/`** — regenerable intermediates: rendered page rasters,
  per-sheet `polys.json`/`frame.json`, and placement transforms.

## The eleven towns

All towns are in Maine; boundary reference is Census 2024 TIGER cousub (`tl_2024_23_cousub`).
PDF kind is the single biggest factor in pipeline shape (image processing vs. reading
`page.get_drawings()`); placement is how sheets are positioned without ground control. Sourced
from the root README table.

| Town | Dir | cousubfp | County | PDF kind | Placement method |
|---|---|---|---|---|---|
| Windsor | `me_windsor` | 86165 | Kennebec | Raster (1-bit CCITT) | Grid/index placement (reviewed lookup) |
| Newfield | `me_newfield` | 48750 | York | Raster (RGB scan) | Grid/index placement |
| Parsonsfield | `me_parsonsfield` | 56870 | York | Raster (faint scan) | Grid tiling (3×7 rural grid, anisotropic bbox fit) |
| Cornish | `me_cornish` | 14485 | York | Raster (mixed 1-bit/RGB) | Chamfer match of roads to the Overall sheet |
| Leeds | `me_leeds` | 38565 | Androscoggin | Raster (grayscale scan) | Reconstructed 6×3 grid + dual scale (parcel vs layout) |
| Otisfield | `me_otisfield` | 55960 | Oxford | Raster (mixed 1-bit/RGB) | Index-grid placement + urban-over-rural partition |
| Pittston | `me_pittston` | 59110 | Kennebec | Vector | Shared-parcel stitch (RANSAC translation) |
| Somerville | `me_somerville` | 69645 | Lincoln | Vector | Index "Map N" label positions |
| Farmingdale | `me_farmingdale` | 24670 | Kennebec | Vector | Shared-edge faces, Index-position assembly |
| Temple | `me_temple` | 75980 | Franklin | Raster (1-bit CCITT) | True-scale 3×3 grid in the town's oriented frame |
| Livermore | `me_livermore` | 40665 | Androscoggin | Raster (mixed 1-bit/RGB) | Index-prior layout + urban chamfer to rural grid |

The `cousubfp` values match each package's `config.py` (e.g. `me_windsor/config.py` sets
`COUSUBFP = "86165"`, `me_cornish/config.py` `"14485"`, `me_livermore/config.py` `"40665"`).
The raster/vector split drives whether a package ships a `render.py`/`vectorize.py` pair
(raster: binarize → watershed → trace) or an `extract` module (vector: read closed strokes or
polygonize a shared-edge line network) — see [Pipeline Stages](pipeline-stages.md) and the
[Data Format and Area](../concepts/data-format-and-area.md) pages.

## Consequences for changing the repo

- **Adding a town** means copying a whole package under `src/me_<town>/`, renaming imports if
  following Windsor's style or keeping them flat otherwise, and setting `TOWN`, `COUSUBFP`, and
  the sheet lists in `config.py` — no shared code to register. See
  [Add a New Town](../workflows/add-a-new-town.md).
- **A technique fix** (e.g. a `write_geojsonl` or watershed improvement) lands per town in that
  town's `geo_utils.py` / `vectorize.py`; packages never import each other, so changes are
  intentionally non-propagating.
- **Running anything** is per town and side-effect-free across towns:
  `python3 src/me_<town>/run_all.py` writes only that town's `data/`, `output/`, and `qa/`
  namespaces (plus Windsor's root `output/`/`qa/`). See
  [Run the Pipeline](../workflows/run-pipeline.md).
