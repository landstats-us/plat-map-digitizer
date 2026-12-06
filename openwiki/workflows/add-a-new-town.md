---
type: workflow
title: Adding a New Town Digitizer
description: Step-by-step change guide for extending the Maine plat-map digitizer repo — inspect the new town's PDFs first, copy the self-contained package pattern, pick the raster or vector path and placement strategy, wire config.py, and stand up the index/layout, clip, validate, and build_app stages.
tags: [workflow, onboarding, per-town-package, config, georeferencing, maine-plat-maps]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-50652a7bccb08690534098c4
    resource: repo://src/me_cornish/assemble.py
  - id: openwiki-source-7bd0761d5f11323ec8466648
    resource: repo://src/me_cornish/build_app.py
  - id: openwiki-source-88d5b98a89119ff85b25b9cf
    resource: repo://src/me_cornish/calibrate.py
  - id: openwiki-source-7acba1de8dedb052c1ece28d
    resource: repo://src/me_cornish/clip.py
  - id: openwiki-source-5b77fb539bde89686e0deb7a
    resource: repo://src/me_cornish/config.py
  - id: openwiki-source-0d5e5168ceedd9609245a887
    resource: repo://src/me_cornish/geo_utils.py
  - id: openwiki-source-7207f367494d8c3d5564dd9d
    resource: repo://src/me_cornish/labels.py
  - id: openwiki-source-bad9cf81b404a8f9d677928f
    resource: repo://src/me_cornish/README.md
  - id: openwiki-source-c8addad579f34879d0790f6d
    resource: repo://src/me_cornish/run_all.py
  - id: openwiki-source-f3e0172b0e416e2b5fe5bb35
    resource: repo://src/me_cornish/validate.py
  - id: openwiki-source-f16ae5be9f01651a2a9b1693
    resource: repo://src/me_cornish/vectorize.py
  - id: openwiki-source-33bf71fd96f59e583e286375
    resource: repo://src/me_farmingdale/index.py
  - id: openwiki-source-07fbc2aecdae6676d3381f58
    resource: repo://src/me_leeds/config.py
  - id: openwiki-source-564784cbdfe13df8ecd93981
    resource: repo://src/me_leeds/vectorize.py
  - id: openwiki-source-0d1c6210e7ac485613dd73ea
    resource: repo://src/me_livermore/config.py
  - id: openwiki-source-b2993ce3b37d3200f2795327
    resource: repo://src/me_livermore/georeference.py
  - id: openwiki-source-1f32e863bdab023d445e3674
    resource: repo://src/me_livermore/probe.py
  - id: openwiki-source-135d12bcb6ed095ec507bc45
    resource: repo://src/me_parsonsfield/inspect_pdfs.py
  - id: openwiki-source-c0a6b4401f927a09f23799ed
    resource: repo://src/me_pittston/assemble.py
  - id: openwiki-source-fe4d45f317522c9bfa539a5e
    resource: repo://src/me_pittston/run_all.py
  - id: openwiki-source-815e502d3bbb9ef627989c91
    resource: repo://src/me_somerville/config.py
  - id: openwiki-source-ba59a2e39948c00838fe29e5
    resource: repo://src/me_somerville/extract.py
  - id: openwiki-source-7e53731244bbb149231502b2
    resource: repo://src/me_somerville/georeference.py
  - id: openwiki-source-7b33befbc0126b92b67c881e
    resource: repo://src/me_somerville/run_all.py
  - id: openwiki-source-fdc15f7e9a784b7587c7b420
    resource: repo://src/me_temple/clip.py
  - id: openwiki-source-e84cb4bd46ef399e50520e7c
    resource: repo://src/me_windsor/config.py
  - id: openwiki-source-9f549bbaea69da3f6f225148
    resource: repo://src/me_windsor/README.md
  - id: openwiki-source-5e4df0c0bbf71ed369d2cf37
    resource: repo://src/me_windsor/sheet_layout.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Adding a New Town Digitizer

Every town in this repo is a **self-contained digitizer package** under `src/me_<town>/` with
its own `config.py`, `run_all.py`, stage modules, `geo_utils.py`, and `README.md`. Adding a
new town means adding one more package that obeys the same contracts — no shared Python
package, no cross-town imports, no base class. The work is mostly *decisions* (what kind of
PDF is this? how do the sheets relate to each other?) that then dictate which existing
technique modules you reuse.

This guide walks the full path: inspect the source PDFs first, copy the package skeleton,
choose the stage path, wire `config.py`, implement the technique modules, then stand up
layout lookup, clipping, validation, and the viewer.

## Decision tree: inspect the PDFs before writing any code

Do not start from a template. Start with a probe. `src/me_livermore/probe.py` and
`src/me_parsonsfield/inspect_pdfs.py` are the existing one-off probes: each walks every
sheet PDF and reports page size, embedded image count/size, `page.get_drawings()` item
count, extracted text characters, and any `/Measure` scale dict. Their summary line is
exactly the fork in the road ("vector-ish sheets" vs "big-raster sheets").

```mermaid
flowchart TD
    P["Probe every sheet PDF (pages, images, drawings, text, /Measure)"] --> K{"get_drawings returns real parcel geometry?"}
    K -- "no, linework is a baked image" --> R["Raster path: render, calibrate, vectorize (vectorize.py)"]
    K -- "yes" --> S{"Each parcel is a closed fill/stroke?"}
    S -- "yes, per-parcel closed strokes" --> V1["Vector path: Pittston-style extract (closed strokes, container filter)"]
    S -- "no, parcels are faces of a shared line network" --> V2["Vector path: Somerville-style extract (polygonize, keep lot-labelled faces)"]
    R --> T{"Do adjacent sheets share drawn parcels across seams?"}
    V1 --> T
    V2 --> T
    T -- "yes, GIS-tiled overlap" --> A1["Placement: shared-parcel RANSAC stitch (Pittston)"]
    T -- "no, but road networks match an Overall sheet" --> A2["Placement: chamfer road match seeded by Index labels (Cornish)"]
    T -- "no, but an Index sheet shows the layout" --> A3["Placement: index / grid cell lookup (Farmingdale, Somerville, Windsor)"]
    A1 --> G["Global anchor: trimmed ICP of drawn town silhouette/line to cousub, scale fixed"]
    A2 --> G
    A3 --> G
    G --> OUT["Clip to cousub, validate, build_app"]
```

*The inspection-first decision tree: PDF kind picks the extraction path, sheet-seam
structure picks the placement strategy, and every branch ends at the same cousub anchor.*

The concrete questions to answer, and where each existing town is the answer key:

| Question | Why it matters | Answer key |
|---|---|---|
| Raster or vector? `get_drawings()` empty vs. full of parcel strokes | Picks `render`+`calibrate`+`vectorize` vs. `extract` | Cornish/Windsor (raster) vs. Pittston (vector) |
| Per-parcel closed strokes, or a shared-edge line network? | Picks the extractor's core algorithm | Pittston (closed) vs. Somerville/Farmingdale (faces + `polygonize`) |
| Embedded `/Measure` dict? Degenerate (`C=1/72`)? | Authoritative scale source; otherwise scale bar or printed dimensions | Windsor (`/Measure` proves 1"=500' though the legend says 400) |
| Extractable text layer? | Labels via vector text + OCR fusion vs. OCR-only | Cornish 1-bit sheets vs. its flattened RGB sheets |
| Sheets overlapping across seams? | Shared-parcel stitch is only possible if parcels are duplicated on neighbours | Pittston (stitch) vs. Cornish (hard-cut, no stitch) |
| Is there an Index or Overall sheet? | Supplies the layout prior and/or the whole-town silhouette | Cornish (`assemble`), Farmingdale (`index`), Windsor (`sheet_layout.py`) |
| How much water (TIGER AREAWATER vs ALAND)? | Whether coverage must be measured against land, water masked | Leeds (7.7% water) |

Then write the findings down in the new package's README as an inspection table *before*
the pipeline table — that is the repo's convention
(see `src/me_cornish/README.md` "What the data actually is", and `src/me_windsor/README.md`).

## Step 1: copy the self-contained package pattern

Create `src/me_<town>/` by copying the closest existing package, then trim it to your stage
list. The conventions every package must keep:

- **Flat sibling imports.** Every module does `import config as C` and `import geo_utils as
  G`, and is run from inside its own directory (or via `run_all.py`, which shells out to
  `sys.executable` with the module path). No `from src.me_x import ...` — that is the one
  import style in the repo (Windsor's `render.py`/`qa_overlay.py` are the odd exceptions
  that still use `src.me_windsor.config`).
- **`geo_utils.py` is copied, not shared.** The reusable core is the *technique*, not a
  single import; each package carries its own copy (CRS transforms, geodesic area on GRS80,
  similarity/ICP fit, GeoJSONL IO). Copy it verbatim and adapt the config references.
- **`config.py` creates its directories on import** (`os.makedirs(..., exist_ok=True)`), so a
  fresh clone can run any stage without manual setup.
- **`run_all.py` is a thin subprocess orchestrator**, never a library: a `STAGES` list,
  `sys.argv[1:]` selects stages, unknown names are rejected, and the default excludes the
  network stage `download`.

## Step 2: wire `config.py`

`config.py` is the single path/identity authority. The checklist of entries a new town needs
(borrow `src/me_cornish/config.py` as the closest full example, `src/me_windsor/config.py`
as the minimal one):

1. **Namespace roots.** `PKG_DIR`, `ROOT`, `TOWN`, then `DATA_DIR = ROOT/data/<town>` with
   `pdfs/ raster/ work/ georef/ reference/` under it, plus `OUTPUT_DIR = ROOT/output/<town>`
   and `QA_DIR = ROOT/qa/<town>` — namespaced so the new town never collides with the
   Windsor layer at the project root (Windsor itself still writes to `output/` and `qa/`
   directly, because it predates the convention). The TIGER shapefile stays shared at
   `data/reference/tl_2024_23_cousub.shp` via `SHARED_REF_DIR`; the town's own cousub is
   extracted per-package into `data/<town>/reference/`.
2. **Sheet lists.** `RURAL_SHEETS` / `URBAN_SHEETS` (by the map's own naming scheme — `R01`,
   `Map01`, or plain `"1".."15"` for Leeds), `PARCEL_SHEETS`, `OVERVIEW_SHEETS`,
   `ALL_SHEETS`, and `pdf_path(sheet)`. If some sheets are flattened RGB images rather than
   1-bit linework, list them in `FLATTENED_SHEETS` — that set switches the ink threshold,
   the OCR-only label path, and the scale fallback (Cornish, Livermore).
3. **Scale defaults.** `SHEET_SCALE_FT_PER_IN` per group (or `FT_PER_PT_RURAL`/`FT_PER_PT_URBAN`
   with an `ft_per_pt()` helper for vector towns) plus a `scale_ft_per_in(sheet)` fallback
   function. These are *fallbacks*: `calibrate.py` overrides each frame from the `/Measure`
   dict when present, so record them as defaults, never as truth.
4. **Census identity.** `COUSUBFP`, `STATEFP`, `COUNTYFP`, `GEOID`, and the TIGER reference
   constants `ALAND_M2`, `AWATER_M2`, `CENTROID_LATLON` — the last feeds `build_app.py`'s
   viewer centre. `ALAND_M2` is what `validate.py` reconciles coverage against.
5. **CRS pair.** `CRS_GEO = "EPSG:4326"` for output, `CRS_WORK = "EPSG:26919"` (UTM 19N) for
   geometry work, and `M_PER_FT = 0.3048`. The pair is repo-wide; the fixed feet→meter value
   is what the cousub ICP holds constant.
6. **Render/vectorization knobs.** `RENDER_DPI`, plus the tuning constants that live in
   `config.py` rather than in the module: `MIN_PARCEL_FT2`, `ROAD_SLIVER_HALFWIDTH_FT`,
   `ROAD_NARROW_HALFWIDTH_FT`, `CONTAINER_MIN_ENCLOSED` (Leeds/Otisfield), or
   `ROAD_SEAL_FT`/`MIN_PARCEL_ACRES` style constants for the road-sealing watershed
   (Cornish). Vector towns instead carry a **vector palette**: observed DeviceRGB stroke and
   fill triples (`BOUNDARY_STROKES`, `COL_TOWNLINE`, `COL_WATER_FILLS`,
   `COL_ADJACENT_FILL`), `COLOR_TOL`, `SNAP_GRID_PT`, and lot-label font-size bounds
   (`LOT_FONT_MIN`/`LOT_FONT_MAX`).
7. **Town-specific knobs.** Whatever the data forces: `CONTENT_ROT_DEG` (Otisfield — the
   compilation is drawn ~46° from north while its Index is north-up), the water mask
   (`TIGER_AREAWATER_SHP` / `WATER_UTM` + `AREAWATER_URL`, Leeds and Otisfield), a
   `sheet_layout.py` grid lookup, or per-sheet scale overrides (Temple's 500'/600'/800'
   rural sheets).

## Step 3: implement or reuse the technique modules

**Raster path** — `render.py`, `calibrate.py`, `vectorize.py`, `labels.py`:

- `render.py` rasterizes each page to grayscale at `RENDER_DPI` and detects the neatline
  (inner drawing rectangle) so the title block, legend, and scale bar are excluded; it writes
  `<sheet>.png` plus `<sheet>.frame.json` with `frame_px`, `ppi`, and page geometry. Cornish's
  version handles both raster classes by rasterizing the whole page, so it "doesn't matter
  how the linework is stored inside the PDF".
- `calibrate.py` reads the `/Measure` dict per sheet (`ft_per_in = C × 72`, rejecting
  degenerate dicts with `ft_per_in ≤ 10`) and writes `scale_ft_per_in` + `scale_source` into
  the frame metadata, falling back to the config group scale. See
  [Scale Calibration](../concepts/scale-calibration.md).
- `vectorize.py` is where the technique differs per town. The naive region method caps out
  (Windsor's ~67%); the road-sealing watershed (Cornish, Temple) seals road corridors,
  floods the exterior from the frame, then *cuts distance-transform necks* to recover
  interior parcels the flood swallowed — that lift took Cornish from ~64% to ~82% coverage.
  Leeds adds a **container filter** (a basin enclosing ≥ 4 other basin centroids is a zoning
  outline, not a lot). Reuse the closest one; do not invent a fifth variant casually.
- `labels.py` fuses the vector text layer with Tesseract OCR and emits tokens in the same
  cropped-face pixel frame as the parcels, so `assemble`/`georeference` can attach them by
  point-in-polygon.

**Vector path** — `extract.py` (+ `ocr.py` when labels are outlined art):

- Pittston-style: parcels are closed tan-filled strokes; extract them, drop container
  strokes enclosing many parcels, using the config palette.
- Somerville-style: parcels are **faces of a shared-edge line network**. Collect boundary
  segments *and* fill-region exterior rings (water, "Adjacent Maps" shading — they close
  lakefront lots whose lake side is the shoreline), snap with
  `shapely.set_precision(net, C.SNAP_GRID_PT)`, `polygonize`, then keep only faces that
  contain a lot-label token; roads and water faces have no label and are dropped. The map
  face is right of a detected title-block divider. See
  [Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md).

## Step 4: index/layout lookup and per-sheet placement

Placement is the hardest stage and the one that varies most; the town boundary is the only
control on every map in this repo. Two files carry the layout knowledge:

- **A layout module** — `sheet_layout.py` (Windsor's verified 3×4 rural grid with per-sheet
  `EDGE_TOUCH` neighbour labels, Cornish's 2×4 grid) or `index.py` (Otisfield and
  Farmingdale's `SHEET_CENTERS_FRAC`, Newfield's index lookup). OCR of index cell numbers is
  unreliable on these scans, so the repo's convention is a **reviewed lookup verified by an
  overlay render** (`python3 index.py overlay` / `sheet_layout.py overlay`), not automated
  reading.
- **`assemble.py`** (Cornish, Pittston, Somerville, Livermore) or placement folded into
  `georeference.py` (Windsor, Temple, Leeds, Parsonsfield). Either way it writes a
  per-sheet pose file — `georef/placement.json` (centre_utm, theta, ft_per_px, anchor_m) or
  `georef/offsets.json` — which `georeference.py` consumes unchanged.

Pick the strategy from the seam structure: **shared-parcel stitch** only if the sheets
duplicate parcels across seams (RANSAC over area-matched centroid offsets, spanning tree —
best accuracy); **chamfer road match** if they share no parcels but their road networks match
a georeferenced Overall sheet (Cornish: local `(dx,dy,theta)` search around the Index prior
with a *trimmed* cost so neighbour-town content is ignored); **index/grid cell placement**
otherwise, accepting the coarsest accuracy. The global anchor is always a trimmed
rigid/similarity ICP of the drawn town silhouette or town line to the cousub with the
feet→meter scale **fixed** — details in
[Georeferencing](../concepts/georeferencing.md) and
[Pipeline Stages](../architecture/pipeline-stages.md).

## Step 5: clip, validate, build_app

- **`clip.py`** intersects *every* parcel with the cousub in UTM, so containment is 100% by
  construction: a straddler's outer edge becomes the cousub line itself. Drop neighbour-town
  content below a kept-fraction floor (Cornish: `DROP_FRACTION = 0.12`, `MIN_PIECE_AC`),
  preserve the pre-clip area as `area_acres_full`, keep the unclipped fabric as
  `parcels_raw.geojsonl`, and snap the thin uncovered strip near the boundary into the
  adjacent parcel — while leaving large interior gaps as **honest gaps**. Cross-sheet
  overlaps are resolved earlier by a first-wins planar partition, so the written fabric is
  disjoint with zero overlap pairs.
- **`validate.py`** writes `qa/<town>/validation_report.json` + `area_reconciliation.csv`
  and must measure every real-world area **geodesically** on GRS80, never in a projection.
  Its five checks are the acceptance criteria: area reconciliation against printed acreages,
  overlap count, containment (≥ 99% target), coverage against `ALAND_M2` (or against
  `cousub − AREAWATER` for watery towns), and validity/multipart counts.
- **`build_app.py`** emits the thinned `parcels_view.geojsonl` (with a `qflag` area-check
  field), the `<town>_boundary.geojson` `FeatureCollection`, and a Leaflet `viewer.html`
  seeded with the validation stats and the config centroid.
- Add a **`qa_overlay.py`** if you need placed-by-sheet / coverage renders (Temple, Otisfield,
  Newfield, Somerville have one).

## Invariants — do not break these

- **Flat sibling imports only**; run a stage standalone from inside the package dir.
- **`geo_utils.py` is copied per town**, never imported across packages.
- **Roads, water, and lettering are never emitted as parcels.** Roads/ROW die by aspect +
  width filters, map lettering by compactness (letter counters polygonize into fake 1–2 ac
  parcels otherwise), zoning outlines by the container filter. This trades coverage for
  correctness on purpose.
- **All real-world areas are geodesic** (`pyproj.Geod(ellps="GRS80")`). Projected CRSs are
  for operations only; UTM planar understates Windsor by ~69,000 m².
- **Containment 100% is achieved by clipping**, not by filtering — every parcel is
  intersected with the cousub.
- **Output is `.geojsonl`** (one RFC-7946 Feature per line, coords rounded to 7 dp), not a
  `FeatureCollection`; boundary files stay `FeatureCollection`. Re-snap with
  `shapely.set_precision(geo, 1e-7)` and re-`make_valid` *after* converting to WGS84 so the
  rounding can't reintroduce self-intersections.
- **Scale is calibrated from the artifact, never trusted from the legend** (Windsor's legend
  lies; Farmingdale's sheets are photo-reduced).
- **Every town README states honest limitations**: no ground control means approximate sheet
  placement (~17 m for stitched vector tiles up to ~130 m for index-only placement); report
  measured coverage and the structural reasons for any shortfall rather than fabricating
  parcels to close gaps.

## Run and check

```bash
cd src/me_<town>
python3 download.py     # stage 0 (network): PDFs + cousub extraction via ogr2ogr
python3 run_all.py      # all stages except download
python3 run_all.py vectorize georeference   # or any subset, in STAGES order
```

Each stage reads the previous stage's on-disk artifacts (`data/<town>/raster|work|georef/`),
so any single stage is safely re-runnable. Serve the viewer with
`cd output/<town> && python3 -m http.server 8000` (browsers block `file://` fetches). The
completion bar for a new town is not coverage — it is a `validation_report.json` whose
containment is 100%, overlaps are ~0, area reconciliation is within tolerance, and the README
honestly explains what the maps do not support.
