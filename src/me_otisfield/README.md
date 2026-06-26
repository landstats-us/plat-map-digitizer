# Otisfield, ME — Plat Map Digitizer

Turns the **Town of Otisfield, Maine** tax maps (John E. O'Donnell & Associates,
1969 property maps, raster) into **georeferenced parcel geometries**
(newline-delimited GeoJSON), anchored to the U.S. Census county subdivision and
validated against the information printed on the plats. A sibling of the
[`me_windsor`](../me_windsor/README.md), [`me_newfield`](../me_newfield/README.md),
[`me_cornish`](../me_cornish/README.md) and [`me_leeds`](../me_leeds/README.md)
raster layers in this repo.

> **Accuracy caveat.** These maps carry **no embedded georeferencing** — no GCPs,
> no coordinate grid ticks, no `/GEO`. Georeferencing is best-effort from the
> **town boundary + map scale + index sheet**, so the output is a digitized
> *approximation* for visualization and relative analysis, **not survey-grade**.
> Per-sheet placement error is ~100–300 m. Results are reported honestly below.

---

## Source data

- **Tax maps:** <https://jeodonnell.com/cama/otisfield/> → **37 PDFs** on
  `jeo-cama-files.s3.amazonaws.com/otisfield/` named `Otisfield 2026 <sheet>.PDF`
  (mixed-case extension; `R02` is `.pdf`). `download.py` fetches all and saves them
  as `<sheet>.pdf`.
  - **Cover, Index** (the Index shows the whole town + where each detail sheet sits)
  - **13 rural sheets** `R01`–`R13` (1 in = 500 ft)
  - **22 urban sheets** `U01`–`U21` + `U09A` (1 in = 100 ft, **except `U21` = 200 ft**)
- **Two raster classes** (same as Cornish): crisp **1-bit CCITT linework**
  (~17 600 × 14 050 px ≈ 587 dpi, with a sparse extractable vector-text layer and an
  embedded `/Measure` scale dict) vs **flattened RGB** (6000 × 4800, 200 dpi native,
  OCR-only). `render.py` rasterizes the whole page to grayscale at 300 dpi so both
  classes vectorize uniformly. Flattened sheets: `R12` + 15 urban sheets.
- **Boundary:** Census 2024 TIGER cousub **`COUSUBFP=55960`** (GEOID `2301755960`,
  **Oxford County 017**). Geodesic area **114,590,947 m² (28,316 ac)** =
  ALAND 103,412,686 + AWATER 11,178,247 (**9.75 % water**). Tall & narrow:
  UTM 19N ~10.8 km E–W × 18.1 km N–S, long axis tilted ~29° (NNW–SSE).
- **Water mask:** Oxford-County TIGER `AREAWATER` (`tl_2024_23017_areawater`) clipped
  to the cousub == AWATER (Thompson Lake on the E edge, Pleasant/Saturday/Moose/Little
  Ponds). Water is excluded from the fabric, so **coverage is measured against LAND**.

## Scale & orientation (calibrated, not assumed)

- **Scale** comes from each 1-bit sheet's embedded `/Measure` dict (rural `C` → 1 in =
  500 ft; urban → 100 ft; `U21` → 200 ft); flattened sheets fall back to the group
  scale. The Index legend confirms rural 1″=500′, urban 1″=100′.
- **Orientation.** The **Index is drawn north-up** (its silhouette fits the cousub at
  ~0° rotation), but the **detail sheets are windows of the tilted 1969 compilation**:
  their content is rotated ~**46°** from true north (measured from the sheets' north
  arrow; lot/road lines run lower-left→upper-right). `config.CONTENT_ROT_DEG` applies
  this when placing each sheet's parcels. (The exact tilt is uncertain in the
  35–46° range from independent measures — north arrow ≈46°, Index grid-lines ≈35°,
  cousub OBB ≈29°; rotation affects parcel-shape fidelity but not the coverage /
  containment / overlap metrics.)

## Pipeline (`run_all.py`)

```
download → render → calibrate → index → vectorize → labels → georeference → validate → build_app → qa_overlay
```

- **index.py** — sheet **centres** are a reviewed fractional lookup
  (`SHEET_CENTERS_FRAC`) read off the north-up Index and mapped through the **cousub's
  own UTM bounding box** (robust to the hand-drawn index outline not matching the
  Census shoreline). Verify with `python3 index.py overlay`.
- **vectorize.py** — **road-sealing watershed** (Newfield/Cornish/Leeds lineage):
  binarize ink → seal frontage/dash gaps + title-block/legend walls → distance-transform
  cores → `cv2.watershed` → `RETR_CCOMP` (nested lots become holes, never overlaps).
  Basins partition each sheet ⇒ disjoint by construction. Rejects **roads** (thin
  ribbons), **lettering**, slivers, and **container** basins (a curve enclosing ≥4 other
  basins) so roads/text never become parcels.
- **labels.py** — lot id + **acreage** (the maps print "51  92 AC") from the sparse
  vector-text layer fused with Tesseract OCR; attached to each basin by point-in-polygon.
  Implausible acreages (> 650 ac, OCR noise) are rejected.
- **georeference.py** — places each sheet's parcels (rotate by `CONTENT_ROT_DEG`,
  scale by per-sheet ft/px, translate to its Index centre); partitions the town into
  **exclusive territories** — **urban sheets own their neatline footprint** (split among
  overlapping urban sheets by Voronoi) and **rural sheets own the Voronoi cell of their
  centre minus the urban footprints** → urban village/lakeshore detail wins where it
  exists, rural fills the rest, adjacent sheets meet exactly along shared edges (no gaps,
  no overlaps). **Gap-fill** grows the disjoint parcels to close roads/seams **within
  LAND only** (never across water). Clips to the cousub; areas are **geodesic**.

## Results (2026-06-26)

`output/otisfield/parcels.geojsonl` — **1,263 parcels**, WGS84 GeoJSONL (one Feature
per line; the Index reports 1,427 contiguous-ownership parcels for reference).

| metric | value | target |
|---|---|---|
| Overlapping pairs | **0** (0.0 ac) | ~0 |
| Containment (area inside cousub) | **99.96 %** | ≥ 99 % |
| Coverage of **land** (cousub − water) | **94.8 %** | ≥ 90 % |
| Coverage of full cousub (incl. water) | 85.6 % | — |
| With OCR lot id / acreage | 431 / 362 | — |
| Invalid / multipart geometries | 0 / 0 | 0 |
| Acreage reconciliation (geodesic ÷ printed) | median **0.81**, 45 % within ±25 % | ~1.0 |

- **Total digitized land = 24,226 ac = 94.8 % of ALAND (25,554 ac)** — the aggregate
  area is captured correctly. The per-lot acreage median of 0.81 is dragged down by two
  effects, both rooted in the no-GCP ~100–300 m inter-sheet placement offset:
  (1) large rural lots that straddle a Voronoi territory boundary are split (the
  label-bearing piece is partial); (2) the watershed traces to the road *casing*, not the
  road centreline. Interior small/mid lots reconcile at ~0.83–0.87.
- **Roads, water, and lettering are not parcels** (user requirement): road ribbons,
  letter-loops and slivers are rejected in `vectorize.py`; Thompson Lake and the ponds
  are excluded by the TIGER water mask.
- **Adjacent sheets meet seamlessly** (territories partition the land → 0 overlaps, no
  gaps); lots that continue off a sheet edge are cut at the territory boundary and the
  pieces abut exactly (requirement 7/8).

QA in `qa/otisfield/`: `index_centers.png` / `index_fit.png` (placement),
`placed_by_sheet.png`, `placed_by_kind.png` (rural vs urban insets), `coverage.png`,
`vectorize/<sheet>.poly.png`. Viewer: `output/otisfield/viewer.html`.

### Honest limitations / next steps

- **Placement is ~100–300 m** (no ground control). This is the dominant error: it
  splits large boundary-straddling lots (hurting per-lot area reconciliation) and, for
  the **lakeshore urban sheets** (`U02`–`U10`), pushes some shore lots into the masked
  water so they're dropped — the **inland village insets** (Bolsters Mills, Saturday
  Pond, Pleasant Lake) integrate well, the lakeshore ones less so.
- To reach survey-grade area reconciliation would need either per-sheet ground control
  points or tight inter-sheet registration (chamfer-matching road networks, à la
  Cornish) so adjacent sheets' duplicated content coincides and lots are cut only at the
  true match lines.

## Run

```bash
python3 src/me_otisfield/download.py     # 37 PDFs + cousub 55960 + Oxford water mask
python3 src/me_otisfield/run_all.py      # full pipeline → output/otisfield/
# serve the viewer:
cd output/otisfield && python3 -m http.server 8000   # → http://localhost:8000/viewer.html
```
