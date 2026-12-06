---
type: "Reference"
title: "Quickstart: Maine Plat-Map Digitizer Wiki"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-88d5b98a89119ff85b25b9cf
    resource: repo://src/me_cornish/calibrate.py
  - id: openwiki-source-ab345d78181cf44f6b2c1486
    resource: repo://src/me_parsonsfield/run_all.py
  - id: openwiki-source-de3bb0a25cf2cce3fc9cff00
    resource: repo://src/me_pittston/georeference.py
  - id: openwiki-source-c08e6f9c85d9104d0dc5ba90
    resource: repo://src/me_windsor/calibrate.py
  - id: openwiki-source-568b2d8612c40ef4f4f39b77
    resource: repo://src/me_windsor/run_all.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---


# Quickstart: Maine Plat-Map Digitizer Wiki

This repo turns municipal tax-map PDFs for eleven Maine towns into **georeferenced
parcel geometries** (newline-delimited GeoJSON), anchored to the Census county
subdivision ("cousub") town boundary and validated against what the plats print.
This page is the routing map: it tells you which wiki page owns the knowledge for
each kind of change. Deep details live on the linked pages — this one deliberately
duplicates none of them.

## Two facts that shape every task here

**1. Nothing is survey-grade.** None of these maps carries embedded georeferencing
— no GCPs, no coordinate grid ticks, no `/GEO`. The Census cousub boundary is the
**only** control, so every output is a best-effort digitized approximation for
visualization and relative analysis, not a cadastral product. Per-sheet placement
error runs from ~17 m (vector sheets that share parcels) to ~130 m (sheets placed
only by an index). Before touching any placement or scale code, read
[Georeferencing](concepts/georeferencing.md) so you understand why the global anchor
is a trimmed rigid/similarity ICP of the drawn town silhouette against the cousub
with the foot→meter scale fixed.

**2. Towns are self-contained islands.** All eleven packages under `src/me_<town>/`
are standalone: each has its own `config.py`, `run_all.py`, stage modules, and a
**copy** of `geo_utils.py`. Modules import their siblings *flatly*
(`import config as C`) — there is no shared importable library and no cross-town
import, by design: "the reusable core is the **technique**, not a single import."
So a fix to shared logic (e.g. watershed vectorization, the geojsonl writer) must
be replicated into each affected town package. See
[Repository Layout](architecture/repository-layout.md) for the directory contract
and [Data Format and Area](concepts/data-format-and-area.md) for the
`geo_utils.py` helper surface.

## Task routing map

| If your task is… | Start here |
|---|---|
| **Run a town pipeline end-to-end** (deps, download, `run_all.py` stages, serving the viewer) | [Running a Town Pipeline](workflows/run-pipeline.md) |
| **Understand the stage sequence** (download → render/calibrate → vectorize/extract → labels → assemble → georeference → clip → validate → build_app) and why each town's stage list differs | [Pipeline Stage Map](architecture/pipeline-stages.md) |
| **Change how parcels are extracted from raster scans** (watershed vectorization, gap sealing, road/neck handling) | [Parcel Extraction: Raster](concepts/parcel-extraction-raster.md) |
| **Change how parcels are extracted from born-digital vector PDFs** (closed strokes, line-network polygonization) | [Parcel Extraction: Vector](concepts/parcel-extraction-vector.md) |
| **Change placement, georeferencing, or the cousub anchor** (ICP fit, RANSAC stitch, chamfer road match, grid placement) | [Georeferencing](concepts/georeferencing.md) |
| **Change ground scale** (the `/Measure` dict, the scale bar, printed-dimension reconciliation, per-sheet-group scales) | [Scale Calibration](concepts/scale-calibration.md) |
| **Change labels, OCR, or vector-text fusion** (lot ids, acreages, owner names) | [Labels and OCR](concepts/labels-and-ocr.md) |
| **Change output format, CRS, or how areas are measured** (`.geojsonl`, 7-dp rounding, geodesic GRS80 area) | [Data Format and Area](concepts/data-format-and-area.md) |
| **Add a new town** (package skeleton, config wiring, picking the raster or vector path) | [Adding a New Town](workflows/add-a-new-town.md) |
| **Check validation, metrics, or QA renders** (overlaps, containment, coverage, area reconciliation, `validation_report.json`) | [Validation and QA](workflows/validation-and-qa.md) |
| **See which town uses what** — source maps, scale source, placement method, results | [Raster-Family Towns](towns/raster-digitizers.md) · [Vector-Family Towns](towns/vector-digitizers.md) |
| **Understand where files live** (`src/`, `data/<town>/`, `output/<town>/`, `qa/<town>/`) | [Repository Layout](architecture/repository-layout.md) |

## Choosing your path: the one decision that shapes everything

Before changing extraction or placement code, know which **family** your town is in
(README "Two families of map"):

- **Raster towns — Windsor, Newfield, Parsonsfield, Cornish, Leeds, Otisfield,
  Temple, Livermore.** The parcel linework is a baked-in image; parcels are
  recovered by image processing (binarize → watershed → basin tracing) and labels
  by OCR. Per-town digests: [Raster-Family Towns](towns/raster-digitizers.md).
- **Vector towns — Pittston, Somerville, Farmingdale.** Geometry comes straight
  from `page.get_drawings()`; there are no image-processing stages. Per-town
  digests: [Vector-Family Towns](towns/vector-digitizers.md).

A recurring repo-wide trap when you touch calibration code: the printed
legend/title scale is *never* authoritative — trust the embedded `/Measure` dict,
the drawn scale bar, or printed frontage dimensions instead. Windsor's legend says
`1"=400'` but its `/Measure` dict proves `1"=500'`; Farmingdale's title says
`1"=200'` but the scale bar measures `1"=440'`. Details:
[Scale Calibration](concepts/scale-calibration.md).

## First run in 60 seconds

System prerequisites: Python 3.11+, **GDAL CLI** (`ogr2ogr`), **poppler**
(`pdfinfo`/`pdftoppm`), and **tesseract** on `PATH`. Then, per town:

```bash
pip install -r requirements.txt
playwright install chromium   # only for me_parsonsfield (Cloudflare challenge)

python3 src/me_<town>/download.py    # fetch the PDFs
python3 src/me_<town>/run_all.py     # full pipeline → output/<town>/
```

Every town's `run_all.py` is a thin orchestrator that runs the selected stage
modules as subprocesses and accepts stage names as arguments (default: all stages
except download), e.g. `python3 run_all.py vectorize georef`. Each stage module is
also runnable standalone from inside the package dir, since siblings are imported
flatly. Full operational detail — intermediate artifacts, resumability, serving
the Leaflet viewer — is in [Running a Town Pipeline](workflows/run-pipeline.md).

## Guardrails for any change

- **Keep the output contract.** Parcels are newline-delimited GeoJSON (`.geojsonl`,
  one `Feature` per line, 7-dp rounded coords), not a `FeatureCollection`; and all
  real-world areas are measured **geodesically on the GRS80 ellipsoid**, never in a
  projected CRS. The rounding-vs-`make_valid` self-intersection gotcha is documented
  in [Data Format and Area](concepts/data-format-and-area.md).
- **Never parcel roads, water, or map lettering.** Every town carries filters for
  these (aspect-ratio drops, short-edge/compactness drops, container filters, TIGER
  AREAWATER exclusion); the trade-off each town makes between coverage and
  correctness is summarized in [Validation and QA](workflows/validation-and-qa.md).
- **Re-check with the validators.** After any change, run the town's `validate.py`
  and inspect `qa/<town>/validation_report.json` plus the `qa_overlay.py` renders —
  per-town target thresholds are on the
  [Validation and QA](workflows/validation-and-qa.md) page.
- **Read the town README.** Each `src/me_<town>/README.md` records that town's
  source maps, data quirks, design decisions, and exact validation numbers; the
  root [README](../README.md) carries the cross-town results table.
