---
type: operational-guide
title: Running a Town Pipeline End-to-End
description: How to set up dependencies, download source PDFs, run each town's stage-by-stage pipeline (download → render/vectorize → georeference → validate → viewer), and serve the Leaflet viewer locally.
tags: [pipeline, operations, setup, georeferencing, viewer]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-373640cd8a0886cee69db282
    resource: repo://requirements.txt
  - id: openwiki-source-50652a7bccb08690534098c4
    resource: repo://src/me_cornish/assemble.py
  - id: openwiki-source-7bd0761d5f11323ec8466648
    resource: repo://src/me_cornish/build_app.py
  - id: openwiki-source-88d5b98a89119ff85b25b9cf
    resource: repo://src/me_cornish/calibrate.py
  - id: openwiki-source-5b77fb539bde89686e0deb7a
    resource: repo://src/me_cornish/config.py
  - id: openwiki-source-9de257e8875da714d604ce39
    resource: repo://src/me_cornish/download.py
  - id: openwiki-source-7207f367494d8c3d5564dd9d
    resource: repo://src/me_cornish/labels.py
  - id: openwiki-source-d77af2fa28be3903efd03cb1
    resource: repo://src/me_cornish/render.py
  - id: openwiki-source-c8addad579f34879d0790f6d
    resource: repo://src/me_cornish/run_all.py
  - id: openwiki-source-f16ae5be9f01651a2a9b1693
    resource: repo://src/me_cornish/vectorize.py
  - id: openwiki-source-13e432b8b6baeccd21cf500c
    resource: repo://src/me_farmingdale/run_all.py
  - id: openwiki-source-7e964eabb135c546c3bad86d
    resource: repo://src/me_parsonsfield/download.py
  - id: openwiki-source-ab345d78181cf44f6b2c1486
    resource: repo://src/me_parsonsfield/run_all.py
  - id: openwiki-source-ad2753dd8f3d0fb5fd5699e3
    resource: repo://src/me_windsor/build_app.py
  - id: openwiki-source-e84cb4bd46ef399e50520e7c
    resource: repo://src/me_windsor/config.py
  - id: openwiki-source-568b2d8612c40ef4f4f39b77
    resource: repo://src/me_windsor/run_all.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Running a Town Pipeline End-to-End

Each town under `src/me_<town>/` is a self-contained digitizer that turns municipal
tax-map PDFs into georeferenced parcel GeoJSON anchored to the Census cousub
boundary. This page covers the operational side: what to install, how to fetch the
source data, how the `run_all.py` orchestrators select stages, which intermediate
artifacts make stages resumable, and how to serve the Leaflet viewer. For what each
stage does algorithmically, see
[Pipeline Stages](../architecture/pipeline-stages.md); for where files live, see
[Repository Layout](../architecture/repository-layout.md); for what the QA renders
mean, see [Validation and QA](validation-and-qa.md).

## Setup

### Python packages

Python **3.11+** plus `pip install -r requirements.txt`. The dependency list is
short and each package maps to a concrete pipeline need:

| Package | Used for |
|---|---|
| `PyMuPDF` | PDF rendering, vector text extraction, reading the `/Measure` scale dict |
| `opencv-python` | raster vectorization (`cv2.watershed` and friends) |
| `numpy`, `scipy` | numeric core; `scipy`'s `cKDTree` powers the ICP fits |
| `shapely` | geometry ops, overlap resolution, polygonization |
| `pyproj` | CRS transforms (WGS84 ↔ UTM 19N) |
| `pytesseract` | OCR of lot numbers / acreage on raster sheets |
| `fiona` | (optional) vector IO |
| `playwright` | **only** `me_parsonsfield/download.py` — clears the town site's Cloudflare challenge |

### System tools

Three command-line tools must be on `PATH` (they are shelled out to, not pip-installed):

- **GDAL CLI** (`ogr2ogr`) — extracting the TIGER cousub boundary from the shapefile
  into WGS84 and UTM 19N GeoJSON in `download.py`.
- **poppler** (`pdfinfo` / `pdftoppm`) — page metadata and PDF rasterization.
- **tesseract** — OCR engine behind `pytesseract`.

### Playwright (Parsonsfield only)

The Parsonsfield town site is a CivicPlus install fronted by a Cloudflare *managed
challenge*, so plain `urllib`/`curl` requests get a 403. `src/me_parsonsfield/download.py`
therefore drives a headless Chromium via Playwright to clear the JS challenge (it
polls the page title until the "moment" interstitial clears), then downloads every PDF
through the same browser context so it carries the `cf_clearance` cookie. Before
running that town's download stage:

```bash
playwright install chromium
```

No other town's download needs this; the other `download.py` scripts use plain
`urllib.request` against straightforward town-site URLs.

## The canonical run

For any town, the standard invocation is two commands:

```bash
python3 src/me_<town>/download.py    # stage 0: fetch the tax-map PDFs + extract the cousub
python3 src/me_<town>/run_all.py     # everything else → output/<town>/
```

Two conventions matter:

1. **`run_all.py` defaults exclude `download`.** Download is the network stage; the
   default stage lists start at the first local stage (`render`, or `extract` for
   vector towns). Pass stage names as arguments to run specific stages, e.g.
   `python3 src/me_cornish/run_all.py render vectorize`.
2. **Stage names are per-town.** Each town defines its own ordered stage list in
   `run_all.py`; there is no global vocabulary. The orchestrators accept arguments
   in *each town's own ordering* and reject unknown names.

Examples of the per-town stage lists:

| Town | Stage order (as declared in `run_all.py`) |
|---|---|
| Cornish | `download render calibrate vectorize labels assemble georeference clip validate build_app` |
| Parsonsfield | `download render calibrate vectorize labels georeference clip validate build_app` |
| Windsor | `render calibrate vectorize labels attributes georef clip validate app` |
| Farmingdale | `extract index georeference validate build_app` |

Note Windsor's list omits `download` entirely from its orchestrator (it was the
first town, built before that convention), and vector towns like Farmingdale start
at `extract` (reading vector geometry directly from the PDFs) instead of
`render`/`vectorize`.

```mermaid
flowchart LR
  D["download.py (run separately)"] --> P["data/&lt;town&gt;/pdfs + reference/"]
  P --> R["run_all.py stage 1..N"]
  R --> W["data/&lt;town&gt;/ work, raster, georef intermediates"]
  W --> O["output/&lt;town&gt;/ parcels + viewer.html"]
  O --> S["python3 -m http.server 8000"]
```

The end-to-end flow: download seeds `data/<town>/`, the orchestrator consumes and
extends intermediates in `data/<town>/`, deliverables land in `output/<town>/`,
and the viewer is served from there.

## Intermediate artifacts and resumability

Each stage reads the previous stage's files from disk under `data/<town>/` and
writes its own, so **stages are independently resumable** — you can re-run any
single stage (or stop mid-pipeline and continue) without redoing earlier work. The
key hand-off artifacts (names are consistent across raster towns, paths per
`config.py`):

- `data/<town>/pdfs/<Sheet>.pdf` — source maps, written by `download.py`. Both
  `download.py` implementations skip files already present above a size threshold,
  so re-running is cheap.
- `data/<town>/raster/<sheet>.frame.json` — written by `render.py` (`{dpi, w, h,
  page_pts, ppi, frame_px, ...}`); `calibrate.py` updates it in place with
  `scale_ft_per_in` read from the PDF's `/Measure` dict; `vectorize.py`,
  `labels.py`, and `assemble.py` all read it to convert pixels ↔ feet.
- `data/<town>/work/<sheet>.polys.json` — written by `vectorize.py` (per-parcel
  rings in cropped-frame pixel coordinates, face size, `ft_per_px`, areas at plot
  scale); `labels.py` attaches lot id/acreage into it by point-in-polygon, and
  `assemble.py`/`georeference.py` read it to place parcels in UTM.
- `data/<town>/georef/` — placement and transform outputs (e.g. Cornish's
  `placement.json` and `transforms.json`, Parsonsfield's `transform.json`).
- `data/<town>/reference/` — the extracted cousub boundary GeoJSONs (WGS84 +
  UTM 19N); the shared TIGER shapefile lives one level up in `data/reference/`.

Each town's `config.py` `os.makedirs(..., exist_ok=True)`s all of these directories
on import, so a fresh checkout has the directory skeleton ready.

Final deliverables land in `output/<town>/`: `parcels.geojsonl` (and per-sheet /
`_raw` variants), a thinned `parcels_view.geojsonl` for the viewer, the boundary
GeoJSON, and `viewer.html`. QA renders go to `qa/<town>/`. **One historical
exception:** Windsor (the first town) writes to `output/`, `qa/`, and `data/` at the
repository root rather than under town-named subdirectories.

## Serving the viewer

The Leaflet `viewer.html` loads its data with `fetch()` — browsers block `fetch` of
local files under `file://`, so the viewer must be served over HTTP. Run a static
server from the town's output directory and open it:

```bash
cd output/<town> && python3 -m http.server 8000
# then open http://localhost:8000/viewer.html
```

Windsor's outputs sit at the repo root's `output/`, so for that town:
`cd output && python3 -m http.server 8000`. The viewer fetches the parcel data
(`parcels_view.geojsonl`, parsed line-by-line as newline-delimited GeoJSON) and the
boundary GeoJSON as sibling relative paths, which is why the server must run from
the output directory itself. The generated `build_app.py` prints this exact hint on
completion.

The viewer overlays the parcels on OSM/satellite basemaps with the town boundary,
per-sheet color coding, a `qflag` area-check color mode (ok / under / over /
unlabeled, comparing digitized vs. labeled acreage), attribute popups, and a live
stats panel showing fit RMS, area-check medians, containment, and coverage.

## Running a single stage standalone

Every stage module is also runnable directly, because modules import their siblings
*flatly* (`import config as C`) — they resolve relative to the package directory.
Two equivalent patterns, used by the orchestrators themselves:

```bash
# run from inside the package dir
cd src/me_cornish && python3 vectorize.py

# or let run_all.py invoke it (it runs each stage as a subprocess from HERE)
python3 src/me_cornish/run_all.py vectorize
```

Stages exit non-zero on failure and the orchestrators use `subprocess.run(...,
check=True)`, so a failing stage stops the sequence at that point — combined with
the on-disk intermediates, you can fix the problem and resume by re-running just
that stage.

## See also

- [Pipeline Stages](../architecture/pipeline-stages.md) — what each stage computes.
- [Repository Layout](../architecture/repository-layout.md) — where code, data, output, and QA live.
- [Validation and QA](validation-and-qa.md) — interpreting overlaps, containment, coverage, and area checks.
