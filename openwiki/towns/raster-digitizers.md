---
type: "Reference"
title: "Raster-Family Towns: Windsor, Newfield, Parsonsfield, Cornish, Leeds, Otisfield, Temple, Livermore"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-bad9cf81b404a8f9d677928f
    resource: repo://src/me_cornish/README.md
  - id: openwiki-source-be335257f9e2a616c8efa41c
    resource: repo://src/me_leeds/README.md
  - id: openwiki-source-1d4dfcfcf082af268b2f3cba
    resource: repo://src/me_livermore/README.md
  - id: openwiki-source-1737299f4bec9a804773320d
    resource: repo://src/me_newfield/index.py
  - id: openwiki-source-32665232f717f7828ad20ab4
    resource: repo://src/me_newfield/README.md
  - id: openwiki-source-67cf6a4cb7ea9f6bd461b190
    resource: repo://src/me_otisfield/config.py
  - id: openwiki-source-0619b4db35154fe3c6277258
    resource: repo://src/me_otisfield/README.md
  - id: openwiki-source-fbead4e3e666cba6a1e8d6dd
    resource: repo://src/me_parsonsfield/config.py
  - id: openwiki-source-b2241096626282dfdd3ee416
    resource: repo://src/me_parsonsfield/README.md
  - id: openwiki-source-994a31a88247ead72a292f7f
    resource: repo://src/me_temple/README.md
  - id: openwiki-source-9f549bbaea69da3f6f225148
    resource: repo://src/me_windsor/README.md
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---


# Raster-Family Towns: Windsor, Newfield, Parsonsfield, Cornish, Leeds, Otisfield, Temple, Livermore

Eight of this repo's eleven town digitizers start from **raster** plat-map PDFs:
the parcel linework is a baked-in image (1-bit CCITT, flattened RGB, or grayscale
scan) that `page.get_drawings()` cannot return, so every parcel is recovered by
image processing plus OCR. The eight are **Windsor, Newfield, Parsonsfield,
Cornish, Leeds, Otisfield, Temple, and Livermore** — six of them on John E.
O'Donnell & Associates (Auburn, ME) map lineage, plus Leeds (James W. Sewall Co.)
and Temple (Acme Engineering / R. Mitchell). The vector family (Pittston,
Somerville, Farmingdale) is covered by
[Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md); this page is
the per-town digest for the raster side, with each town's `README.md` treated as
the authoritative detail source.

None of these maps carries embedded georeferencing — no GCPs, no coordinate
ticks, no `/GEO` — so every town is anchored the same way: a **trimmed
rigid/similarity ICP of the drawn town silhouette against the Census cousub
boundary, with the foot→meter scale fixed**, and all sheets then placed within
that anchor by one of three techniques. See
[Georeferencing](../concepts/georeferencing.md) for the shared machinery and
[Parcel Extraction: Raster](../concepts/parcel-extraction-raster.md) for the
watershed vectorization core; this page records how each town instantiates them.

## Per-town summary table

| Town | Sheets (source) | Raster class | Scale source | Placement method | Parcels | Containment | Coverage | Signature quirk |
|---|---|---|---|---|---|---|---|---|
| [Windsor](../../src/me_windsor/README.md) | 12 rural R01–R12 + 5 urban U01–U05 (O'Donnell 1976, AutoCAD plot) | 1-bit CCITT ≈17685×14100 px @600 dpi | Embedded `/Measure` dict (legend lies: prints 1″=400′, actually **500′**; urban 100′) | De-rotated (−12.9°) **3×4 grid** in the drawing frame, anchored by silhouette→cousub ICP | 2,969 | 100% | ~67% | Printed-scale trap; leaky region-polygonization ceiling |
| [Newfield](../../src/me_newfield/README.md) | 63 detail maps + Index + Overview (O'Donnell 1977) | Flattened RGB, 1584×2448 px per page (~144 dpi effective) | **Scale bar only** (269 px = 400 ft ⇒ ft/px 1.487, uniform on all 63 sheets) | **Index lookup** (`index.SHEET_CENTERS_FRAC`) + shared ~7.2° rotation; Voronoi cell per sheet | 2,094 | 99.99% | ~95% | Scale-bar-only calibration; reviewed Index lookup after failed OCR |
| [Parsonsfield](../../src/me_parsonsfield/README.md) | 21 rural R1–R21 + 14 urban U1–U14 (O'Donnell 1976, 2025 scans) | Faint/anti-aliased grayscale scan (ink spans the gray range) | Recovered from the **cousub fit** (~2 ft/px @400 dpi); printed bar legend untrustworthy | Reconstructed **3×7 grid** from matchline edge-labels + sheet content (no index sheet exists) | — (see README) | 100% | ~35% lots-only / ~99% lots-to-centreline | Cloudflare download; faint-scan threshold; grid-stretch mode tradeoff |
| [Cornish](../../src/me_cornish/README.md) | 8 rural R01–R08 + 7 urban U01–U07 + Cover/Index/Overall (O'Donnell 2024) | Mixed: 1-bit PNG (most) + flattened RGB (R04, R07, U02, U04, U06, U07) | `/Measure` dict where present (rural 500′, urban 100′); group fallback on flattened sheets | **Chamfer match** of each sheet's roads to the georeferenced Overall, seeded by Index-label position | 2,484 | 100% | ~81% | Road-sealing + neck-cutting watershed; chamfer placement |
| [Leeds](../../src/me_leeds/README.md) | 15 detail sheets "Map 1"–"Map 15" (James W. Sewall Co.) | Single baked grayscale raster (~12200×10000 px per 30.5×24.25 in page) | **Printed frontage dimensions** (median ratio 0.98 confirms 1″=500′); no `/Measure`, no scale bar | Reconstructed 15-sheet matchline grid with **two decoupled scales** (parcel vs layout) | 2,183 | 100% | 92.7% of land (85.5% incl. water) | Dual-scale placement; zoning container filter; TIGER water mask |
| [Otisfield](../../src/me_otisfield/README.md) | 13 rural R01–R13 + 23 urban U01–U21/U09A + Cover/Index (O'Donnell 1969) | Mixed: 1-bit CCITT (~587 dpi, sparse vector text, `/Measure`) + flattened RGB (R12 + 15 urban, OCR-only) | `/Measure` dict per 1-bit sheet (rural 500′, urban 100′, `U21` 200′); group fallback on flattened | **Content rotated 46°** (`config.CONTENT_ROT_DEG`) to its Index centre; urban footprints + Voronoi territories | 1,263 | 99.96% | 94.8% of land | ~46° content rotation vs north-up Index; dual raster classes |
| [Temple](../../src/me_temple/README.md) | 9 rural R1–R9 + 4 urban U1/U2/U4/U6 (Acme/Mitchell 1976, updated to 2005) | 1-bit CCITT ~14400×9984 px per 36×24 in page | **Per-sheet title block** (rural 500′/600′/800′; urban 200′/100′); no `/Measure` | **Overlapping sheets** kept at true scale and cut into a 3×3 grid in the town's **~21°-tilted oriented frame** | 705 | 100% | 99.9% of land | Varying per-sheet scales; urban sheets vectorized but not merged |
| [Livermore](../../src/me_livermore/README.md) | 14 rural R01–R14 + 28 urban U01–U28 + Cover/Index/Overall (O'Donnell 2025) | Mixed: 1-bit CCITT ~600 dpi (most) + flattened RGB ~150 dpi (some) | `/Measure` dict (rural C≈6.944 ⇒ 500 ft/in; urban C≈1.389 ⇒ 100 ft/in); group fallback | Rural: Index-prior layout + global pose fit; urban: **chamfer to the rural line grid**; **Voronoi + urban overlay + first-wins partition** | 3,511 | 100% | 95.5% of cousub / ~100% of land | First-wins planar partition; chamfer-placed urban blow-ups |

Coverage percentages are of **land** where noted: Leeds (7.7% water) and Otisfield
(9.75% water) exclude TIGER AREAWATER and measure coverage against land; Temple's
footnote coverage is also of land. Exact validation numbers live in each town's
`README.md` and `qa/<town>/validation_report.json`.

## What each town contributed to the shared technique library

### Windsor — the printed-scale trap, and the de-rotated grid

Windsor is the repo's first digitizer (its outputs still sit at `output/` root)
and established two durable lessons. First, **the printed scale can lie**: the
legend says rural `1"=400'`, but the embedded `/Measure` dictionary proves
`1"=500'`, and area reconciliation agrees (using 400 made every parcel ≈0.64× its
labeled acreage); R06's `/Measure` is degenerate (`C=1/72`) so it falls back to
500. Second, the town is tilted **−12.9°** from UTM grid north, so naively tiling
the UTM bounding box into a 3×4 grid over-spaces the sheets — the fix is to
de-rotate into the drawing frame, tile the verified 3×4 grid there, then rotate
back. Windsor's vectorizer is the simpler **region-polygonization** (ink = walls,
enclosed white = parcels): disjoint by construction, but it caps at **~67%
coverage** because a single boundary gap lets a lot's interior "leak" into the
road network and get dropped — the shortfall that later towns attacked.

### Newfield — scale-bar-only calibration and the reviewed Index lookup

Newfield's pages are flat RGB images with **no `/Measure` dict**, so its scale is
calibrated purely from the printed **"SCALE IN FEET 0-200-400" bar**: 269 ± 2 px
= 400 ft gives ft/px = 1.487 at 300 dpi, identical across all 63 sheets — proving
the sheets share scale *and* orientation and that the original paper scale was
photo-reduced into the page. The 63 sheets tile irregularly per the **Index**
sheet, but OCR of the Index cell numbers is unreliable on the compressed scan, so
the sheet-centre table (`index.SHEET_CENTERS_FRAC`) is a **reviewed lookup**
verified with `python3 index.py overlay`. Newfield also upgraded vectorization to
**watershed tiling + gap-fill** (region-polygonization lost large rural lots to
leakage → ~44%; watershed → ~95%), with each sheet clipped to an exclusive
Voronoi cell for a zero-overlap fabric.

### Parsonsfield — Cloudflare, faint scans, and the coverage-mode tradeoff

Parsonsfield is an acquisition-and-threshold story. The town site sits behind a
**Cloudflare managed JS challenge**, so `download.py` drives a headless
Playwright/Chromium browser, then fetches the 35 PDFs with the cleared cookie.
The scans are **faint and anti-aliased** (page ~95% white; line pixels span the
whole gray range), so binarization uses a deliberately high threshold —
`INK_THRESH = 195` in `config.py` — or boundaries break and parcels leak
together. Sheet R7 is a portrait, 90°-rotated scan re-uploaded as a `/media/`
redirect that 403s to a bare request, handled with a click fallback in
`download.py` and rotate-to-landscape in `georeference.py`. With **no index sheet
published** and irregular sheet numbering, the 3×7 rural grid is *reconstructed*
from matchline edge-labels (`edge_ocr.py`) plus content landmarks
(`sheet_layout.py`), and the mosaic's bbox is fit to the cousub bbox
(anisotropically) — a **grid-stretch mode** that tiles a rectangular grid over an
irregular, north-up rectangular town. That mode's tradeoff defines Parsonsfield's
honest dual coverage: excluding roads (so leaked lots are dropped) reports **~35%**,
the lots-to-centreline mode reports **~99%**.

### Cornish — road-sealing watershed, neck-cutting recovery, chamfer placement

Cornish supplies the technique that lifted the raster ceiling. Because *every*
parcel fronts a road drawn as an open double-line corridor, one boundary gap
drains a parcel into the road corridor — the dominant coverage-loss mode (lot 10A
alone is 361 ac). `vectorize.py` implements the **road-sealing watershed**: seal
road corridors so parcels stop leaking, flood-fill the exterior from the frame
border, then **recover** interior parcels the flood swallowed by cutting at
distance-transform "necks", then watershed-restore to the ink boundaries. Capture
rose from ~64% (naïve region method) to **81.3%** — above Windsor's 67%. Cornish
sheets are hard-cut at irregular matchlines with **no shared parcels**, so
Pittston-style shared-parcel stitching is impossible; instead `assemble.py`
anchors on the **Overall** sheet (silhouette→cousub ICP; the Overall is rotated
≈ −90° from UTM while detail sheets are north-up) and places each detail sheet by
a **chamfer match of its road network** to the georeferenced Overall, seeded by
its Index-label position in the 2-column layout prior. Cross-sheet overlaps are
resolved by a **first-wins planar partition** (zero overlaps by construction).

### Leeds — dual decoupled scales, zoning container filter, water mask

Leeds (Sewall) is the only grayscale-scan town with neither a `/Measure` dict,
a scale bar, an index sheet, nor an overall sheet. Its scale is calibrated from
the maps' own **printed frontage dimensions** (drawn edge length vs printed feet;
median ratio 0.98 confirms the title's 1″=500′). Its key decision is **two
decoupled scales** — a first for this repo: a *parcel* scale (≈524 ft/in, from
the dimensions, so parcel areas are right) and a smaller *layout* scale
(≈0.92 relative, pinning inter-sheet spacing so the reconstructed 6-row grid
spans the cousub's oriented bbox). Because `layout < parcel`, adjacent Sewall
sheets **overlap in the match-line strip**; each sheet is clipped to its
match-line cell so the cells tile exactly and a straddling lot's two halves abut.
Leeds maps overprint **zoning-district boundary curves** (rounded blobs around
the LR/RR/PA letters) that would close into giant fake parcels — killed by a
**container filter** (a basin enclosing ≥4 other basins is not a lot). Androscoggin
Lake/River (7.7% of the town) are excluded with the authoritative TIGER AREAWATER
mask (`cousub − AREAWATER == ALAND`), so coverage is measured against land. The
15-sheet grid was reconstructed from matchline adjacency read off every edge and
cross-validated (`sheet_layout.py`); the global pose centres the grid's geometric
centre on the cousub centroid — footprint-IoU scale fitting collapses here because
every sheet legitimately draws neighbour-town content.

### Otisfield — ~46° content rotation over a north-up Index

Otisfield's 1969 compilation splits the two frames: the **Index is drawn
north-up** (its silhouette fits the cousub at ~0° rotation), but the **detail
sheets' content is rotated ~46° from true north** — the tall town was laid out on
a landscape page. `config.CONTENT_ROT_DEG = 46.0` is applied by `georeference.py`
to each sheet's parcels while their centres come from the north-up Index lookup
(`SHEET_CENTERS_FRAC`, mapped through the cousub's UTM bbox); the README notes
independent measures bracket the true tilt at 35–46°. Otisfield also carries
**two raster classes** side by side — crisp 1-bit CCITT sheets with sparse
extractable vector text and `/Measure` dicts, versus flattened RGB sheets (R12 +
15 urban) that are OCR-only — and `render.py` rasterizes everything to grayscale
so both vectorize uniformly. Placement partitions the town into exclusive
territories: urban sheets own their neatline footprints (Voronoi-split among
overlapping urban sheets), rural sheets own their centre's Voronoi cell minus the
urban footprints, so village detail wins where it exists. Scale comes from each
1-bit sheet's `/Measure` dict (rural 500′, urban 100′, `U21` 200′) with a group
fallback on flattened sheets; acreages are OCR'd from the printed "51  92 AC"
labels with implausible values (>650 ac) rejected.

### Temple — varying per-sheet scales, overlapping sheets, tilted oriented grid

Temple breaks the "equal tiles" assumption on two axes. First, **each sheet
carries a different scale** in its title block — R1/R3=500′, R2/R6/R7/R9=600′,
R4/R5/R8=800′, urban U1/U2/U4=200′, U6=100′ — and the 800′ sheets each draw
~11,000 ac of in-town content, so the nine rural sheets **overlap heavily**
rather than tile; sizing grid cells from drawn extents would blow the grid up to
~20 km. The fix keeps each sheet at its **true ground scale** and *assigns* it to
its third of a 3×3 grid, cutting overlaps at the seams. Second, the town — and
its match-line grid, which the maps are page-aligned to — is **tilted ~21° from
UTM north**, so the grid is reconstructed in the town's **oriented frame**
(φ≈21°, recovered by maximizing labelled-parcel in-town coverage) rather than
axis-aligned. With no index sheet, the 3×3 layout was reconstructed from title
scales and matchline labels (14 cardinal adjacencies, mutually symmetric). The
clip stage adds an **abut-snap** pass (grow a sub-pixel margin, smallest-first
subtract neighbours, clamped to land) so 100% of parcels touch with a median gap
of 0.00 m. The four urban sheets are village blow-ups of R9 and are vectorized
(90 village parcels) but **deliberately not merged** — every edge reads "R 9", so
placement would be a guess that could introduce overlaps; the village is already
covered coarsely by R9.

### Livermore — seamless fabric by Voronoi + urban overlay + first-wins partition

Livermore is the raster family's most complete fabric. Rural sheets are placed at
their Index-label positions (reviewed lookup in `index_layout.py`) at true plot
scale with a single global pose fit (θ≈−2° + translation, maximizing settled-lot
inside-count); the 28 urban sheets are **chamfer-matched to a line-reference grid
built from the placed rural sheets** (`place_urban.py`). `georeference.py` then
builds one seamless tiling that guarantees the hard requirements by construction:
per-sheet **Voronoi** clip → **gap-fill** every empty land pixel → **urban
overlay** (high-detail U parcels replace coarse R inside village footprints) →
clip to the cousub and drop water → re-vectorize with a 1-px grow → **first-wins
planar partition** so neighbours share boundaries exactly (zero overlaps,
including across former map seams) → dissolve slivers (<14 m wide or
long-and-narrow). Result: 3,511 parcels, 0 overlaps, 100% containment, 95.5% of
the cousub / **~100% of land**, and 100% of the land perimeter within 5 m of a
parcel — verified by an independent six-agent adversarial audit.

## The shared pipeline shape

All eight towns run the same stage graph (module names vary slightly per package):

```mermaid
flowchart LR
    D["download.py"] --> R["render.py (grayscale + neatline)"]
    R --> C["calibrate.py (Measure dict, scale bar, or dimensions)"]
    C --> V["vectorize.py (road-sealing watershed, RETR_CCOMP)"]
    V --> L["labels.py / ocr.py (lot id, acreage)"]
    L --> G["georeference.py (cousub ICP + per-sheet placement)"]
    G --> CL["clip.py (cousub boundary, 100% containment)"]
    CL --> VA["validate.py (overlaps, containment, coverage, recon)"]
    VA --> B["build_app.py (Leaflet viewer.html)"]
```

The eight stages, in order: every town rasterizes each page to grayscale and
detects the neatline; calibrates scale from the most authoritative source
available (`/Measure` dict > scale bar > printed dimensions > cousub fit);
vectorizes with the road-sealing watershed and rejects roads, lettering, slivers,
and container basins; OCRs labels; georeferences via silhouette-ICP anchor plus a
town-specific per-sheet placement; clips to the cousub for 100% containment;
validates with geodesic (GRS80) areas; and builds the Leaflet viewer. Output is
always newline-delimited GeoJSON. The
[architecture pipeline page](../architecture/pipeline-stages.md) documents each
stage's contract in depth.

## Standing constraints across the family

- **No roads, water, or text as parcels** — each town carries its own filters:
  aspect/width tests for road ribbons, Polsby-Ppper compactness or median-edge
  length for letter loops, the container filter for zoning blobs (Leeds, Otisfield,
  Temple), and TIGER AREAWATER masks (Leeds, Otisfield, Temple, Livermore). See
  [Validation and QA](../workflows/validation-and-qa.md) for the metric definitions.
- **Trust the `/Measure` dict, the scale bar, or printed dimensions — never the
  legend** (Windsor's 400′ legend is wrong; Parsonsfield's bar legend is wrong;
  Temple has no `/Measure` at all and must read title blocks).
- **Areas are always geodesic** on GRS80 (`pyproj.Geod`), never planar/UTM —
  see [Data Format and Area](../concepts/data-format-and-area.md).
- **Placement error is honest and reported**: ~25 m global fit (Windsor) up to
  ~100–300 m inter-sheet (Parsonsfield, Otisfield, Temple); the output is a
  visualization-grade approximation, not survey-grade.

## Where to go next

Each town's `README.md` is the authoritative record of its data facts, decisions,
and exact validation numbers:
[Windsor](../../src/me_windsor/README.md) ·
[Newfield](../../src/me_newfield/README.md) ·
[Parsonsfield](../../src/me_parsonsfield/README.md) ·
[Cornish](../../src/me_cornish/README.md) ·
[Leeds](../../src/me_leeds/README.md) ·
[Otisfield](../../src/me_otisfield/README.md) ·
[Temple](../../src/me_temple/README.md) ·
[Livermore](../../src/me_livermore/README.md).
