---
type: "Reference"
title: "Vector-Family Towns: Pittston, Somerville, Farmingdale"
description: "Per-town digest of the three born-digital vector tax-map digitizers: Pittston's closed-stroke parcel fabric stitched by shared-parcel RANSAC, and the Somerville/Farmingdale shared-edge line-network polygonizers placed by index-sheet lookup."
tags: ["vector-digitizers", "pittston", "somerville", "farmingdale", "polygonize", "georeferencing"]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-ab908be40980ce0e469772b8
    resource: repo://src/me_farmingdale/config.py
  - id: openwiki-source-973788fd2ac0e10b56195ea8
    resource: repo://src/me_farmingdale/extract.py
  - id: openwiki-source-d6884bba14bd8ee3e4c95aad
    resource: repo://src/me_farmingdale/georeference.py
  - id: openwiki-source-33bf71fd96f59e583e286375
    resource: repo://src/me_farmingdale/index.py
  - id: openwiki-source-24c25b3c022211f94865787b
    resource: repo://src/me_farmingdale/README.md
  - id: openwiki-source-c0a6b4401f927a09f23799ed
    resource: repo://src/me_pittston/assemble.py
  - id: openwiki-source-10a7c4ddef2f7ab38d07d401
    resource: repo://src/me_pittston/config.py
  - id: openwiki-source-d5598e86c9ba16d539aed960
    resource: repo://src/me_pittston/extract.py
  - id: openwiki-source-de3bb0a25cf2cce3fc9cff00
    resource: repo://src/me_pittston/georeference.py
  - id: openwiki-source-a162d8978ef1c4d6be9080e7
    resource: repo://src/me_pittston/ocr.py
  - id: openwiki-source-5befb122216c47a90e1fad54
    resource: repo://src/me_pittston/README.md
  - id: openwiki-source-2ddcb69bfde8e03d212a0576
    resource: repo://src/me_somerville/assemble.py
  - id: openwiki-source-815e502d3bbb9ef627989c91
    resource: repo://src/me_somerville/config.py
  - id: openwiki-source-ba59a2e39948c00838fe29e5
    resource: repo://src/me_somerville/extract.py
  - id: openwiki-source-7e53731244bbb149231502b2
    resource: repo://src/me_somerville/georeference.py
  - id: openwiki-source-eb9b5066f47c027cc144d137
    resource: repo://src/me_somerville/README.md
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Vector-Family Towns: Pittston, Somerville, Farmingdale

Three of this repo's town digitizers start from **born-digital vector PDFs**, so
parcels are read directly from `page.get_drawings()` with no raster vectorization.
They are **Pittston** (O'Donnell 1975, digitized thru April 2025, 41 PDFs),
**Somerville** (Northern Geomantics, April 2024, 16 sheets + Index), and
**Farmingdale** (2024, revised April 1, 2024, 33 detail sheets + Index). The
shared technique — closed-stroke vs line-network extraction, cousub ICP anchoring,
greedy dedup, geodesic areas — is documented in
[Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md) and
[Georeferencing](../concepts/georeferencing.md); this page is the per-town digest
for the vector side, with each town's `README.md` treated as the authoritative
record of exact validation numbers (companion digest for the eight raster towns:
[Raster-Family Towns](raster-digitizers.md)).

The three towns split into two extraction sub-styles and — more consequentially —
two **placement** styles:

| Town | Sheets | Parcel encoding | Label source | Scale | Placement | Parcels | Containment | Placement error |
|---|---|---|---|---|---|---|---|---|
| [Pittston](../../src/me_pittston/README.md) | 13 rural R (1″=500′) + 26 urban U (1″=100′) + Index | Closed strokes: tan fill + dark-gray `(0.14)` boundary per parcel | OCR (all labels are vector outlines) | Scale bar OCR, per sheet group | **Shared-parcel RANSAC stitch** + spanning tree | 1,391 | 100% | **~17 m** (town-line→cousub median) |
| [Somerville](../../src/me_somerville/README.md) | Maps 1–10 (1″=400′) + inset Maps 11–16 (1″=100′) + Index | Faces of a shared-edge line network, kept by vector lot label | Extractable vector text | Per-sheet title scales | **Index "Map N" label-centre** placement | 407 | 100% | **~143 m** |
| [Farmingdale](../../src/me_farmingdale/README.md) | Maps 01–20 (labelled 200′) + Maps 21–33 (village) + Index | Faces of a shared-edge **black** line network | OCR (no font text) | **Scale bar, 2.20× the label** (FT_PER_PT = 6.116 ≈ 1″=440′) | **Reviewed Index cell-centre lookup** + cousub-as-GCP locks | 784 | 100% | **~130 m** interior (perimeter sheets GCP-locked) |

## The placement fork: why vector towns split in two

None of these PDFs carries embedded georeferencing, and the global anchor is always
a **trimmed rigid ICP of the drawn town line to the Census cousub boundary with the
foot→meter scale fixed at 0.3048** (free-scale ICP collapses). What differs is how
individual sheets are positioned *within* that anchor, and that is decided by one
property of the source data: **do adjacent sheets share parcels?**

- **Sheets that share parcels can be stitched.** Pittston's sheets are GIS tiles of
  one coordinate system related by a pure translation, and a parcel appears on its
  **home** sheet (white fill) and as a tan "Adjacent Map Parcel" copy on each
  neighbour. Matching the shared parcels' centroids recovers each inter-sheet
  translation exactly, so the whole town assembles into one local-feet frame — the
  best placement accuracy in the repo (~17 m).
- **Sheets that don't share parcels must be placed by index/grid.** Somerville shows
  neighbours as blank "Adjacent Maps" *shading* (no duplicated lots), and
  Farmingdale's 33 sheets tile the town with **zero** shared-parcel stitch edges.
  With no shared geometry there is nothing to RANSAC over, so both towns reconstruct
  the layout from an Index sheet — Somerville from its vector "Map N" label centres,
  Farmingdale from a *reviewed* cell-centre lookup — accepting ~130–143 m placement.

```mermaid
flowchart TD
    Q{"Do adjacent sheets share parcel geometry?"}
    Q -->|"yes (Pittston: home copy + tan adjacent copies)"| S["assemble.py: RANSAC over shared-parcel centroid offsets, MIN_SUPPORT edges, max-support spanning tree -> one local-feet frame"]
    Q -->|"no (Somerville, Farmingdale)"| I["Index sheet: Somerville vector Map-N label centres; Farmingdale reviewed SHEET_CENTERS_FRAC lookup"]
    S --> F["fit_cousub: trimmed rigid ICP of town line to Census cousub, scale fixed 0.3048 m/ft"]
    I --> F
    F --> D["cross-sheet dedup (Pittston/Somerville greedy coverage; Farmingdale painter's algorithm)"]
    D --> C["clip every parcel to the cousub -> 100% containment"]
    C --> O["WGS84 newline-delimited GeoJSON"]
```

Placement decision and shared post-fit stages for the three vector towns.

## Pittston — closed strokes, shared-parcel RANSAC stitch (`src/me_pittston/`)

**Extraction.** Every parcel — own (white-filled) *and* adjacent (tan-filled) — carries
a closed dark-gray `(0.14,0.14,0.14)` boundary stroke, so `extract.py` keys on the
stroke color, not the fill (`_closed_subpaths` closes subpaths whose endpoints
coincide within `EPS = 1.5` pt) — a tan-fill-only pass would miss all the white
own-parcels. Two filters then clean the candidate set: road/water faces are dropped by
testing candidate centroids against the gray road fill and blue water fills, and a
**leaf (container) filter** drops any closed stroke that traces a whole tax block — if
smaller candidates inside it cover more than 55% of its area, it is a container, not a
parcel. A **neatline divider** (detected from the long border lines) separates the map
face from the title-block collar, excluding the legend's tan swatch and the locator
inset. `ocr.py` recovers lot id + printed acreage by OCR of the outlined labels, since
the PDFs carry no extractable font text.

**Scale.** The drawn scale bar is a fixed 144 pt (2″) on every sheet; only the printed
number changes. OCR of the bar label gives **R-sheets 1″=500′ (`FT_PER_PT_RURAL =
500/72`) and U-sheets 1″=100′ (`FT_PER_PT_URBAN = 100/72`)** — exact per-sheet-group
scales (`config.ft_per_pt`).

**Assembly — the shared-parcel stitch.** Within a scale group every sheet shares scale
and orientation, so two sheets differ by a **pure translation**. `assemble.py`'s
`stitch()` matches parcels between two sheets by area (±2%) and perimeter (±4%),
RANSACs the centroid deltas (mode on a 25 ft grid, then mean of inliers within 60 ft),
and keeps an edge only with ≥ `MIN_SUPPORT = 4` matched parcels. Edges are verified
loop-consistent (R-1→R-2→R-7 == R-1→R-7 exactly), a max-support **spanning tree**
places the 13 R sheets into the common "town local feet" frame, and the 26 U sheets —
which barely overlap each other but each overlap the R coverage — are placed greedily
against the growing set of already-placed parcels (≥ 3 support each).

**Georeferencing and results.** `georeference.py` fits the assembled magenta town line
to the cousub by trimmed rigid ICP (rotation searched ±25°, scale fixed), lands the
**median town-line vertex 17 m** from the Census boundary (recovered rotation 0.33° —
the maps are essentially north-up), then runs a **greedy coverage dedup**: copies are
processed own-before-adjacent, largest-first, and a copy is dropped if kept parcels
already cover > `COVER_FRAC = 0.35` of it *or* it is a shape fingerprint (≈equal
area + perimeter, centroid within 500 ft) of a kept parcel — collapsing coarse-R/fine-U
copies of the same lot even when stitch error offsets them. An artifact pass drops
unlabeled thin loops (compactness < 0.12, e.g. roads or streams traced as polygons)
and tiny unlabeled boxes (< 0.05 ac). Final: **1,391 unique parcels**, 100% containment
(clipped to the cousub), ~90.2% coverage, area reconciliation **median ratio 1.005 /
median abs error 7.8%** against the printed acreage (n=503) — essentially unbiased, and
independent of georeferencing. Full numbers:
[README](../../src/me_pittston/README.md) and `qa/pittston/validation_report.json`.

## Somerville — line-network faces kept by lot labels (`src/me_somerville/`)

**Extraction.** Somerville's parcels are not individual closed shapes but the *faces*
of a shared-edge boundary **line network** (parcel boundaries, ROW, shoreline, town
line). `extract.py` gathers the boundary-colored segments (the `BOUNDARY_STROKES`
palette; the dominant short 2–5 pt strokes are wetland/adjacent stipple, harmless to
polygonization), **adds the exterior rings of fill regions** (water, wetland,
"Adjacent Maps" shading) as closing edges so lakefront lots whose lake side is the
shoreline close into faces, snaps the network to a 0.75-pt grid with
`shapely.set_precision`, and `polygonize`s it. The parcel test is the lot label: the
PDFs carry extractable vector text, so spans of 8–13 pt matching the lot-id regex are
assigned to their containing face — **faces without a lot label are roads/water and are
dropped**.

**Placement.** Neighbours appear as blank shading, so **sheets do NOT share parcels**
and the Pittston stitch does not apply. `assemble.py` reads the Index sheet's vector
"Map N" labels (≥40 pt glyphs at each sheet box's centre, y-flipped), places each
sheet's parcels at their true per-sheet scale (Maps 1–10 = 1″=400′, **insets Maps
11–16 = 1″=100′** detailing dense lakefront areas inside Map 5's extent) so each
map-face centre lands on its Index centre, and solves the single global
**feet-per-index-point** scale by a 1-D search (coarse 12–45, refined ±1) that minimizes
the median distance of the assembled town line to the cousub under small-rotation rigid
fits. The same `fit_cousub` trimmed-ICP (fixed 0.3048 m/ft) then anchors the frame:
**median ≈143 m**, rotation ≈ −0.7°. The greedy `dedup` (same own-first /
`COVER_FRAC = 0.35` logic as Pittston) collapses the inset↔main duplicate copies where
insets overlap Map 5. Result: **407 unique parcels**, 100% containment, ~70% coverage
(seam gaps from the approximate index placement), 37 overlap pairs (~84 ac, thin seam
slivers). **No area reconciliation** — these plats print no acreage on parcels.
[README](../../src/me_somerville/README.md) is the authoritative source.

## Farmingdale — scale-bar calibration and a reviewed Index lookup (`src/me_farmingdale/`)

**The printed scale lies by 2.20×.** The title block reads `1″ = 200′`, but the plotted
scale bar measures 200 ft = 32.7 pt, so the sheets were photo-reduced:
`FT_PER_PT_200 = 200.0/32.7 = 6.116` (~1″=440′), and the village Maps 21–33 halve to
3.058 (~1″=220′) — the same trap Windsor hit (400→500). Using the labelled scale made
every parcel 2.2× too small and left the sheets as isolated islands; the scale bar
fixed coverage ~5×. See [Scale Calibration](../concepts/scale-calibration.md).

**Workspace.** The maps are plotted north-up on the *Maine State Plane Coordinate Grid,
West Zone, NAD 1983 (US feet)*, so extraction maps every point through
`page.rotation_matrix` into display space (`/Rotate=90`) and `georeference.py` works in
**EPSG:26984** with **rotation fixed at 0** — the model is `world = s_idx·C(sheet) + B
+ O(point)`: per-sheet parcel geometry at its own known detail scale, one solved
Index-cell scale `s_idx` and translation `B`.

**Extraction — network + three filters.** Parcel walls are the black 0.72-pt strokes
(the dense 0.36-pt strokes are lot-number glyphs, never added); road ROW, water, and the
brown `(0.72,0.54,0)` municipal line join the network as closing edges, and
`_bridge_endpoints` closes hairline corner/T-junction gaps by connecting each endpoint
to its *single nearest* endpoint on a different segment within `BRIDGE_PT = 3.5` pt
(mutual-nearest bridging avoids the hairball a full snap grid would cause). Faces are
then filtered (`extract.py`, thresholds in `config.py`):

- **Text** — the big road/place-name labels (MANCHESTER, WEST GARDINER, HALLOWELL,
  street names) are stroked at parcel width, so their polygonized letter-counters are
  dropped by a **median-edge filter** (`MIN_MEDIAN_EDGE_FT = 16.0`): letter strokes are
  ~8–12 ft, real lot edges ≥ ~30 ft, and the median is rotation-invariant.
- **Gray roads** — a face whose boundary lies > `MAX_ROAD_FRAC = 0.50` on the buffered
  gray road ROW is dropped; a real road-fronting lot has only one side on the road.
- **Black road/ROW corridors** — local roads and the State-of-Maine / former Maine
  Central railroad ROW are drawn with the *same* black stroke as parcels and appear as
  the thin face *between* their two edge-lines: dropped when the face is very elongated
  (OBB aspect ≥ `ROAD_AR = 5`) **and** narrow (OBB short side < `ROAD_MAX_W_FT = 80` ft)
  **and** carries no lot label hugging it (which spares the genuine narrow remnant lot
  on Map32). Per-face visual QA confirmed 14/14 corridors removed.

**Placement.** The 33 detail sheets **do not share parcels**, and OCR of the bold Index
cell numbers is unreliable (only ~13/33 read — the same failure Newfield hit), so
`index.py` carries a **reviewed `SHEET_CENTERS_FRAC` lookup** (fraction of the Index
display page per Map##) cross-checked with `python3 index.py verify`, which renders
each sheet number plus its footprint rectangle over the Index
(`qa/farmingdale/index_placement_verify.png`). `georeference.py` then solves `s_idx`
+ `B` by fitting every sheet's brown town-line to the cousub (1-D search over `s_idx`,
trimmed-ICP translation), and finally uses the **cousub boundary as GCPs**: each
perimeter sheet's drawn town-line is snapped onto the boundary by a capped ICP
(≤350 m shift, only accepted if it improves the median residual), locking ~13 boundary
sheets absolutely. Deliberately, the global `s_idx`/`B` are *not* re-fit from those few
perimeter locks — that rescaled the tiled mosaic and scattered the ~20 interior sheets
that have no town-line of their own.

**Overlaps and clip.** Because the sheets tile without shared parcels, a
**painter's-algorithm** resolution replaces Pittston's greedy dedup: parcels are placed
in sheet order (largest-first within a sheet), each subtracts the union of already-kept
geometry, and a face >60% covered is dropped as a margin duplicate — guaranteeing a
**0-overlap fabric by construction**. Every parcel is then clipped to the cousub
exactly. Result: **784 in-town parcels** (902 raw faces → 876 disjoint → 784 after the
clip), 536 with an OCR'd lot id, 100% containment, **0 overlap pairs**, median parcel
capture ≈75–80% per sheet, ~34% town coverage (the balance is water, ROW, and large
rural tracts running off-sheet). Interior placement rests on the Index layout at
**~130 m**; the ~107 m town-line lock residual is the inherent gap between the *drawn*
municipal line and the generalized TIGER boundary. Known residue: two dashed paper-street
/ ROW strips absorbed into adjacent parcels (a dashed line fails to cut a face during
polygonization). [README](../../src/me_farmingdale/README.md) has the full record.

## Shared pipeline shape

The three stages differ from the raster family's shape (no render/vectorize; see the
[raster digest](raster-digitizers.md)), but the tail is identical:

```mermaid
flowchart LR
    DL["download.py"] --> EX["extract.py (vector geometry per sheet)"]
    EX --> AS["assemble.py / index.py (per-sheet placement)"]
    AS --> GR["georeference.py (town-line to cousub ICP, dedup, clip)"]
    GR --> VA["validate.py (geodesic areas, overlaps, containment, coverage)"]
    VA --> AP["build_app.py (Leaflet viewer.html)"]
```

Common invariants across all three: **areas are always geodesic** on GRS80
(`pyproj.Geod`), never planar (see
[Data Format and Area](../concepts/data-format-and-area.md)); **every parcel is clipped
to the cousub** for 100% containment; **roads, water, and lettering never become
parcels** (Pittston's stroke-interior test + artifact pass, Somerville's lot-label
requirement, Farmingdale's three filters); and placement error is **reported honestly**
— 17 m (Pittston, stitched) up to ~130–143 m (index-placed), output is
visualization-grade, not survey-grade. Validation metric definitions live in
[Validation and QA](../workflows/validation-and-qa.md).

## Where to go next

Each town's `README.md` is the authoritative record of its data facts, decisions, and
exact validation numbers:
[Pittston](../../src/me_pittston/README.md) ·
[Somerville](../../src/me_somerville/README.md) ·
[Farmingdale](../../src/me_farmingdale/README.md).
Related: [Georeferencing](../concepts/georeferencing.md) ·
[Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md) ·
[Scale Calibration](../concepts/scale-calibration.md) ·
[Validation and QA](../workflows/validation-and-qa.md) ·
[Labels and OCR](../concepts/labels-and-ocr.md) ·
[Raster-Family Towns](raster-digitizers.md).
