---
type: "Reference"
title: "Pipeline Stage Map: Two Families of Digitizer"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-50652a7bccb08690534098c4
    resource: repo://src/me_cornish/assemble.py
  - id: openwiki-source-88d5b98a89119ff85b25b9cf
    resource: repo://src/me_cornish/calibrate.py
  - id: openwiki-source-d832b004c9dc3b47dcd93382
    resource: repo://src/me_cornish/georeference.py
  - id: openwiki-source-c8addad579f34879d0790f6d
    resource: repo://src/me_cornish/run_all.py
  - id: openwiki-source-ab908be40980ce0e469772b8
    resource: repo://src/me_farmingdale/config.py
  - id: openwiki-source-973788fd2ac0e10b56195ea8
    resource: repo://src/me_farmingdale/extract.py
  - id: openwiki-source-d6884bba14bd8ee3e4c95aad
    resource: repo://src/me_farmingdale/georeference.py
  - id: openwiki-source-33bf71fd96f59e583e286375
    resource: repo://src/me_farmingdale/index.py
  - id: openwiki-source-aeb117dfc21743457840585b
    resource: repo://src/me_farmingdale/validate.py
  - id: openwiki-source-87ead6df259d804ac0b241da
    resource: repo://src/me_leeds/calibrate.py
  - id: openwiki-source-8fd6957df28e70e1c374cb7a
    resource: repo://src/me_leeds/georeference.py
  - id: openwiki-source-8c70dfa121ce53483a4b258c
    resource: repo://src/me_leeds/run_all.py
  - id: openwiki-source-f9973e50c45ccd9c30426407
    resource: repo://src/me_livermore/place_urban.py
  - id: openwiki-source-f550c30587dd719d1dfd4585
    resource: repo://src/me_livermore/run_all.py
  - id: openwiki-source-471824f448ad5ea78c5d24a1
    resource: repo://src/me_newfield/calibrate.py
  - id: openwiki-source-306badc987ddf8efe1c6f83e
    resource: repo://src/me_newfield/georeference.py
  - id: openwiki-source-e61a87f8320a4c6fbded7b5e
    resource: repo://src/me_newfield/run_all.py
  - id: openwiki-source-7c0e11d0edea87f07fe9d537
    resource: repo://src/me_otisfield/index.py
  - id: openwiki-source-266ec6cbacb1321e0b957dbc
    resource: repo://src/me_otisfield/run_all.py
  - id: openwiki-source-40e22145b95f8f9844e02486
    resource: repo://src/me_parsonsfield/georeference.py
  - id: openwiki-source-c0a6b4401f927a09f23799ed
    resource: repo://src/me_pittston/assemble.py
  - id: openwiki-source-d5598e86c9ba16d539aed960
    resource: repo://src/me_pittston/extract.py
  - id: openwiki-source-de3bb0a25cf2cce3fc9cff00
    resource: repo://src/me_pittston/georeference.py
  - id: openwiki-source-fe4d45f317522c9bfa539a5e
    resource: repo://src/me_pittston/run_all.py
  - id: openwiki-source-2ddcb69bfde8e03d212a0576
    resource: repo://src/me_somerville/assemble.py
  - id: openwiki-source-7b33befbc0126b92b67c881e
    resource: repo://src/me_somerville/run_all.py
  - id: openwiki-source-9d44161b1194d81b864ae0f6
    resource: repo://src/me_temple/georeference.py
  - id: openwiki-source-5cc56b927676dc6bb1b7e8b7
    resource: repo://src/me_temple/run_all.py
  - id: openwiki-source-c08e6f9c85d9104d0dc5ba90
    resource: repo://src/me_windsor/calibrate.py
  - id: openwiki-source-7421018f4790b82e3cf23028
    resource: repo://src/me_windsor/georeference.py
  - id: openwiki-source-c912aef6b06afe7f8a6677b7
    resource: repo://src/me_windsor/render.py
  - id: openwiki-source-568b2d8612c40ef4f4f39b77
    resource: repo://src/me_windsor/run_all.py
  - id: openwiki-source-5a41be00d4dd21b6b9ed7bcb
    resource: repo://src/me_windsor/vectorize.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---


# Pipeline Stage Map: Two Families of Digitizer

Every town under `src/me_<town>/` is a self-contained plat-map digitizer, and every
town's `run_all.py` walks the same conceptual stage sequence — but no two towns run
exactly the same stages. The variation is driven by three decision axes:

1. **PDF kind — raster scan vs. born-digital vector.** Raster towns (Windsor,
   Newfield, Parsonsfield, Cornish, Leeds, Otisfield, Temple, Livermore) must
   `render` pages to grayscale, `calibrate` scale, and `vectorize` ink by watershed
   polygonization. Vector towns (Pittston, Somerville, Farmingdale) skip all three
   and go straight to `extract`, reading parcels from `page.get_drawings()`
   (see [Parcel Extraction: Raster](../concepts/parcel-extraction-raster.md) and
   [Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md)).
2. **Scale source — /Measure dict vs. scale bar vs. printed dimensions.** The
   `calibrate` stage (or its vector-town equivalent) records feet-per-pixel from
   whichever authoritative signal the sheet carries; the printed legend is never
   trusted (details below).
3. **Sheet placement method — shared-parcel stitch, chamfer match, grid/index, or
   oriented-frame grid.** With no GCPs on any of these maps, per-sheet placement is
   the hardest stage and differs most per town (see
   [Georeferencing](../concepts/georeferencing.md)).

## Canonical stage flow

```mermaid
flowchart TD
    DL["0 download — tax-map PDFs + Census cousub"]
    DL --> KIND{"PDF kind?"}
    KIND -- "raster scan" --> R1["1 render — grayscale + neatline frame"]
    R1 --> R2["2 calibrate — plot scale + ft/px"]
    R2 --> R3["3 vectorize — watershed polygons from ink"]
    KIND -- "born-digital vector" --> V1["1 extract — get_drawings parcels, town line, water"]
    R3 --> LB["4 labels / ocr — lot id, acreage, dimensions"]
    V1 --> LB
    LB --> AS["5 assemble or index — place sheets in one ground-feet frame"]
    AS --> GR["6 georeference — fit to cousub, WGS84 GeoJSONL"]
    GR --> CL["7 clip — clip fabric to town line"]
    CL --> VA["8 validate — overlaps, containment, coverage, area reconciliation"]
    VA --> QA["qa_overlay (some towns)"]
    QA --> APP["9 build_app — Leaflet viewer + thinned GeoJSON"]
```

*The canonical sequence; raster towns take the render → calibrate → vectorize
branch, vector towns take the extract shortcut, and a few towns add a QA overlay
render between validate and build_app.*

## Orchestration mechanics

Each `run_all.py` is a thin orchestrator, not a library: it prints a stage banner
and runs the stage module as a **subprocess** (`subprocess.run([sys.executable,
<stage>.py], check=True)`), so every stage is independently runnable standalone
from inside its package directory. The orchestrators share a common contract:

- A `STAGES` list names all valid stages; `sys.argv[1:]` selects a subset, and the
  default excludes stage 0 (`download`) because it needs the network.
- Unknown stage names are rejected with the valid-choices list (Cornish, Leeds,
  Pittston, Temple, Windsor, Otisfield, Parsonsfield).
- Stage order is fixed in the list; there is no dependency graph — each stage reads
  the previous stage's on-disk outputs (`data/…/work/`, `data/…/raster/`,
  `data/…/georef/`), which makes re-running any single stage safe and idempotent.

Newfield is the one structural exception: `src/me_newfield/run_all.py` imports each
stage **in-process** via `importlib.import_module(name)` and calls `mod.main()`,
resetting `sys.argv` per stage, rather than shelling out. Windsor's orchestrator is
the one with a stage→module mapping dict: `"labels"` runs both `extract_labels.py`
and `ocr.py`, `"georef"` maps to `georeference.py`, and `"app"` to `build_app.py`;
it also injects `--dpi=400` plus the full sheet list into `render.py`.

## Per-town stage lists

| Town | Default stages (after `download`) | Vectorize family | Placement method | Extra stage(s) |
|---|---|---|---|---|
| Cornish | render, calibrate, vectorize, labels, **assemble**, georeference, clip, validate, build_app | raster | chamfer match vs Overall | assemble split from georeference |
| Farmingdale | extract, **index**, georeference, validate, build_app | vector | index-cell lookup | index placement stage |
| Leeds | render, calibrate, vectorize, labels, georeference, **clip**, validate, build_app | raster | match-line grid + geometry-pinned scale | clip |
| Livermore | render, calibrate, vectorize, labels, **assemble**, **place_urban**, georeference, validate, build_app | raster | grid pose fit (rural) + chamfer (urban) | place_urban |
| Newfield | render, calibrate, **index**, vectorize, ocr, georeference, clip, validate, build_app, qa_overlay | raster | index centres | index; qa_overlay |
| Otisfield | render, calibrate, **index**, vectorize, labels, georeference, validate, build_app, qa_overlay | raster | index fractions + ~46° content rotation | index; qa_overlay |
| Parsonsfield | render, calibrate, vectorize, labels, georeference, **clip**, validate, build_app | raster | 3×7 rural grid → cousub bbox fit | clip |
| Pittston | extract, ocr, **assemble**, georeference, validate, build_app | vector | shared-parcel stitch | assemble split from georeference |
| Somerville | extract, **assemble**, georeference, validate, build_app | vector | index "Map N" labels | — |
| Temple | render, calibrate, vectorize, labels, georeference, **clip**, validate, qa_overlay, build_app | raster | oriented (phi) true-scale 3×3 grid | clip; qa_overlay |
| Windsor | render, calibrate, vectorize, labels, attributes, georef, clip, validate, app | raster | silhouette ICP anchor + 3×4 grid | labels = extract_labels + ocr; separate attributes stage |

Observations that hold across the table:

- **Vector towns are the shortest pipelines.** Farmingdale, Pittston, and
  Somerville all follow `download → extract → [index/assemble] → georeference →
  validate → build_app` with no render/calibrate/vectorize stages at all.
- **`assemble` vs. inline placement.** Cornish, Pittston, Somerville, and Livermore
  split sheet placement into a dedicated `assemble.py` that writes a per-sheet
  offset/pose file, which `georeference.py` then consumes unchanged. Windsor,
  Temple, Leeds, and Parsonsfield fold placement directly into `georeference.py`.
- **Clip is sometimes its own stage, sometimes folded in.** Explicit `clip.py`
  stages exist for Cornish, Leeds, Temple, Parsonsfield, Newfield, and Windsor;
  Otisfield and Farmingdale fold the cousub clip into `georeference.py`, and
  Livermore's Voronoi clip + gap-fill live inside its georeference stage.
- **QA is not universal.** Temple, Otisfield, and Newfield add a `qa_overlay`
  stage (placed-by-sheet / coverage renders); Pittston has a `qa_overlay.py`
  module but does not list it as an orchestrated default stage.

## Decision axis 1: raster vs vector determines the front half

In raster towns the parcel geometry is a baked-in image and `page.get_drawings()`
returns nothing useful, so the front half is image processing: `render.py`
rasterizes each sheet to grayscale and detects the neatline (inner drawing
rectangle) so the title block and legend are excluded, `calibrate.py` records
ft/px, and `vectorize.py` binarizes the ink, seals boundary gaps, and polygonizes
enclosed regions into parcels (Windsor's region polygonization; the O'Donnell and
Sewall towns use road-sealing watershed variants that reject roads, text, and
zoning containers). Labels then come from OCR fused with any surviving vector text
(`labels.py` or `extract_labels.py` + `ocr.py`).

In vector towns, `extract.py` harvests geometry directly from the PDF: Pittston's
parcels are real closed tan-fill/dark-stroke paths, while Farmingdale's parcels are
the *faces* of a shared-edge black line network that must be polygonized in display
space (the PDFs are `/Rotate=90`). Because the geometry is already exact, these
towns have no render or neatline stages; their "calibration" collapses to reading
the scale from `config`/scale bar.

## Decision axis 2: what the `calibrate` stage trusts

The printed title-block scale is treated as unreliable everywhere; each town picks
the strongest available signal (see also [Georeferencing](../concepts/georeferencing.md)):

- **`/Measure` dict (authoritative when present):** Windsor and Cornish read the
  PDF's rectilinear coordinate-system dict. Windsor's proves the true rural scale is
  1in=500ft even though its legend says 1in=400ft; Cornish's gives rural=500 /
  urban=100, with flattened-RGB sheets that carry no dict falling back to the group
  scale. Livermore reads the same `/Measure` mechanism (R=500, U=100).
- **Drawn scale bar:** Newfield measures the printed "0–200–400" bar (269±2 px for
  400 ft, identical on all 63 sheets) because those PDFs carry neither a /Measure
  dict nor vector geometry. Farmingdale's title says 1in=200ft but its plotted bar
  measures a photo-reduced 1in=440ft — calibrated from the bar, not the label.
- **Printed dimensions:** Leeds sheets have no /Measure dict and no scale bar, so
  `georeference.scale_from_dimensions()` recovers the scale from the maps' own
  printed frontage dimensions (median of printed-ft / drawn-edge-ft ratios, clamped
  to ±12% of the nominal 500 ft/in). Its `calibrate.py` only records the nominal
  title-block scale; the true scale is solved later.
- **Per-sheet title-block scales:** Temple's nine rural sheets carry *different*
  true scales (500/600/800 ft/in), recorded per sheet in `calibrate` and honored
  individually in placement so parcel areas stay correct.
- **Neatline consensus:** Parsonsfield's `calibrate.py` is not about scale at all —
  it computes a robust consensus neatline across sheets from one CAD plot template,
  overriding per-sheet detection outliers.

## Decision axis 3: how sheets get placed

All towns anchor globally by fitting the drawn town silhouette or town line to the
Census cousub with a trimmed ICP (feet→meter scale fixed). What differs is how
*individual sheets* land inside that anchor:

- **Shared-parcel stitch — Pittston (best accuracy, ~17 m):** GIS-tiled sheets
  duplicate shared parcels across seams; `assemble.py` RANSACs area-matched
  parcel-centroid offsets into a loop-consistent pure-translation per group, then a
  spanning tree per scale group.
- **Chamfer match — Cornish and Livermore's urban sheets:** sheets share no parcels,
  but their road networks do. Cornish chamfer-matches each detail sheet's road grid
  to the georeferenced Overall sheet, seeded by its Index-label position on a
  2-column prior; Livermore's `place_urban.py` chamfer-matches the 28 village
  blow-ups to a line grid built from the already-placed rural sheets.
- **Grid / index placement:** Windsor (verified 3×4 grid anchored to the cousub
  bbox), Parsonsfield (3×7 rural grid fit to the cousub bbox), Newfield (per-sheet
  ground centres read from the Index sheet, then a Voronoi partition of the
  overlapping face tiles), Farmingdale (reviewed cell-centre lookup on the Index —
  OCR of index numbers proved unreliable), Somerville (vector "Map N" label
  positions on the Index, with the common scale solved against the cousub), and
  Otisfield (fractional index centres mapped through the cousub bbox, plus the
  compilation's ~46° content rotation).
- **Geometry-pinned / oriented grids — Leeds and Temple:** Leeds reconstructs the
  match-line grid and pins the true scale by requiring the 6 sheet-rows to span the
  cousub's long axis, then refines pose by settled-lot inside-count. Temple has no
  index sheet and its sheets *overlap* at different scales, so it uses a
  true-scale oriented-frame grid assignment (rotation phi searched against the town
  survey orientation) and clips sheets at straight third-lines so the fabric is
  disjoint.

## Failure modes and invariants the stage map encodes

- **No stage re-downloads implicitly.** Network access lives only in stage 0; every
  default run is offline over `data/<town>/` intermediates.
- **Ordering is enforced by artifacts, not by the orchestrator.** A stage invoked
  standalone assumes the previous stage's files exist; a missing prerequisite fails
  at file-open, not at a validation gate.
- **Correctness over coverage.** The road/text/zoning filters in `vectorize` and
  the container/elongation filters in `extract` deliberately trade coverage for
  not mislabeling roads, water, or lettering as parcels; `validate.py` then
  quantifies the result honestly (overlaps, containment, geodesic coverage,
  area/acreage reconciliation) rather than "fixing" gaps by fabrication — Cornish's
  docstring explicitly rejects the higher-coverage grid-tiling alternative for this
  reason.
- **Areas are always geodesic** (`pyproj.Geod` GRS80) from `validate` onward, even
  when geometry ops run in a projected frame.

## See also

- [Repository Layout](repository-layout.md) — where `src/me_<town>/`, `data/`,
  `output/`, and `qa/` live.
- [Run Pipeline](../workflows/run-pipeline.md) — how to invoke the orchestrators.
- [Georeferencing](../concepts/georeferencing.md) — the cousin-fit and placement
  methods in detail.
- [Parcel Extraction: Raster](../concepts/parcel-extraction-raster.md) and
  [Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md) — the two
  front-half families.
