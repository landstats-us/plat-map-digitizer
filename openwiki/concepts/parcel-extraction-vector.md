---
type: "Reference"
title: "Parcel extraction vector"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-ab908be40980ce0e469772b8
    resource: repo://src/me_farmingdale/config.py
  - id: openwiki-source-973788fd2ac0e10b56195ea8
    resource: repo://src/me_farmingdale/extract.py
  - id: openwiki-source-10a7c4ddef2f7ab38d07d401
    resource: repo://src/me_pittston/config.py
  - id: openwiki-source-d5598e86c9ba16d539aed960
    resource: repo://src/me_pittston/extract.py
  - id: openwiki-source-815e502d3bbb9ef627989c91
    resource: repo://src/me_somerville/config.py
  - id: openwiki-source-ba59a2e39948c00838fe29e5
    resource: repo://src/me_somerville/extract.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---


Three towns publish their tax maps as true vector PDFs, so `extract.py` can read
geometry directly from `page.get_drawings()` with no render, neatline, or
vectorization stage — see [Pipeline Stages](../architecture/pipeline-stages.md) for
where this branch sits. (The raster alternative is covered in
[Parcel Extraction: Raster](parcel-extraction-raster.md).) But "vector" hides two
fundamentally different parcel representations, each with its own extraction
strategy:

| Sub-style | Towns | Parcel encoding | Extraction move |
|---|---|---|---|
| **Closed strokes** | Pittston | each parcel = one tan fill + one closed dark-gray boundary stroke | collect closed strokes; drop containers |
| **Line-network faces** | Somerville, Farmingdale | boundaries form a shared-edge network; a parcel is a *face* | snap gaps, `polygonize`, keep faces |

<!-- openwiki: mermaid parse failed and this diagram was converted to a text fence so it does not break rendering. Fix the diagram source and restore the mermaid fence. Parser error: Parse error on line 2: ...lowchart TD sub Pitt["Pittston (clos Expecting 'SEMI', 'NEWLINE', 'EOF', 'AMP', 'START_LINK', 'LINK', 'LINK_ID', got 'NODE_STRING' -->
```text
flowchart TD
    sub Pitt["Pittston (closed strokes)"]
        P1["get_drawings"] --> P2["detect_neatline: map-face rect"]
        P2 --> P3["closed dark-gray (0.14) strokes -> polygons"]
        P3 --> P4["drop road/water faces, dedup"]
        P4 --> P5["leaf filter: drop strokes enclosing many parcels"]
        P5 --> P6["tag own vs adjacent by tan fill"]
    end
    sub Net["Somerville / Farmingdale (network)"]
        N1["get_drawings + text"] --> N2["collect boundary/wall strokes by color"]
        N2 --> N3["add closing edges: fills, road ROW, water, town line"]
        N3 --> N4["endpoint bridges + set_precision snap"]
        N4 --> N5["polygonize -> faces"]
        N5 --> N6{"face is a parcel?"}
        N6 -->|"Somerville: contains lot label"| N7["parcel"]
        N6 -->|"Farmingdale: area + road/text/ROW filters"| N7
    end
```

The two sub-styles: Pittston parcels are individually closed filled strokes
(collect closed dark-gray boundary strokes, drop container strokes that enclose
many parcels); Somerville/Farmingdale parcels are faces of a shared-edge network
(snap gaps with `shapely.set_precision`, `polygonize`, keep faces that survive the
label/geometric tests).

## Pittston: closed dark-gray boundary strokes (`src/me_pittston/extract.py`)

Pittston's 2025 maps draw *every* parcel — own (white-filled) and adjacent
(tan-filled) — with a closed dark-gray `(0.14, 0.14, 0.14)` boundary stroke
(`COL_PARCEL_STROKE`). The extractor keys on that stroke, not on the fill:
`is_parcel_stroke` selects the drawing color and `_closed_subpaths` yields
shapely polygons from any subpath whose first and last points coincide (within
`EPS = 1.5` pt). Collecting strokes rather than tan fills is what catches the
white own-parcels a fill-only pass would miss.

Several filters and passes turn the raw stroke set into parcels:

- **Neatline detection.** `detect_neatline` finds the map-face rectangle from long
  dark border lines (the full-height vertical divider before the title block is
  `x1`); everything right of it — legend, seal, north arrow, scale bar, and the
  locator inset with its mini-parcels — is collar and excluded by the `in_face`
  test on each polygon's representative point. This is what keeps the title-block
  legend swatches from becoming parcels.
- **Road/water rejection.** Filled water polygons (`COL_WATER_FILLS`) and road
  surfaces (`COL_ROAD_FILL`) are built into a `skip_tree`; a candidate parcel is
  dropped when its representative point is *contained* by one of them.
- **Dedup.** Candidates are processed largest-first; a candidate whose area and
  centroid are near-identical to an already-kept polygon is skipped (adjacent
  sheets re-draw shared boundaries).
- **Leaf filter.** The signature Pittston step: a dark closed stroke that traces a
  whole tax block encloses dozens of smaller parcels. For each kept polygon, the
  extractor sums the area of strictly smaller candidates it contains; if those
  cover more than 55 % of it (`inside > 0.55 * P.area`), the container is dropped.
  A real parcel is atomic, so it survives.
- **Own vs adjacent.** Surviving parcels are tested against a `tan_tree` of
  parcel fills: a representative point inside a tan polygon gets
  `origin: "adjacent"`, otherwise `"own"`.

Townline polylines (magenta detail-sheet / violet Index variants, checked with
wider color tolerances) are harvested as the georeferencing control, skipping the
locator-inset copy in the title block by the same `x_div` test. Output is
`data/work/<sheet>.extract.json` with `parcels`, `water`, `townline`, and the
detected `neatline_pt`. Pittston PDFs carry no extractable font text, so lot ids
come later from OCR (see [Labels and OCR](labels-and-ocr.md)).

## Somerville: label-driven face selection (`src/me_somerville/extract.py`)

Somerville's 2024 Property Maps draw parcel boundaries as a shared-edge network,
so no single closed path equals a parcel. The pipeline is:

1. **Find the map face.** The title block is on the *left*; `detect_divider` looks
   for a long vertical dark line in the left third of the page and treats everything
   right of it as map face (falling back to `0.135 * W`).
2. **Collect boundary strokes.** Any drawing whose stroke color matches one of the
   seven grays/blacks in `BOUNDARY_STROKES` contributes flattened segments
   (beziers chorded, rects expanded). Fill regions — water, wetland shading, and
   the "Adjacent Maps" shading (`COL_ADJACENT_FILL`) — have their exterior rings
   appended as extra segments, so lakefront lots whose lake side is a shoreline
   (not a parcel stroke) still close into faces.
3. **Snap and polygonize.** `unary_union`, then `shapely.set_precision(merged,
   C.SNAP_GRID_PT)` (0.75 pt) closes sub-pixel gaps, then `polygonize` produces the
   faces; faces outside the `MIN_PARCEL_FT2` … `0.7 * W * H` area band are cut.
4. **Keep labeled faces.** Because Somerville PDFs carry extractable vector text,
   `lot_labels` reads `page.get_text("dict")` and keeps spans matching the lot-id
   regex with font size in `LOT_FONT_MIN..LOT_FONT_MAX` (8–13 pt; road/place names
   are larger). Each label point is assigned to the first polygonized face that
   `contains` it, and only those faces become parcels, tagged with `lot_id`.
   Unlabeled faces (roads, water, hatch) are dropped implicitly — no explicit
   geometry filter is needed.

Water and adjacent-fill polygons are also emitted for context and origin tagging
(a parcel whose representative point sits in an adjacent fill is `origin:
"adjacent"`), and the heaviest line — stroke color `COL_TOWNLINE` with width
> `TOWNLINE_MIN_WIDTH` (1.5 pt) — is the town line for georeferencing. Both
`<sheet>.extract.json` and `<sheet>.ocr.json` (the lot tokens, for the shared
attribute assigner) are always written.

## Farmingdale: the network style with filters (`src/me_farmingdale/extract.py`)

Farmingdale repeats the polygonize approach but with three complications the
Somerville path doesn't have: the pages are `/Rotate=90`, there is no extractable
text, and the map face contains gray road ROW, blue water lines, a brown town
line, and large road/place-name labels drawn *in the same black as the parcels*.

**Display-space normalization.** Every point is mapped through
`page.rotation_matrix` before anything else, so all geometry is in north-up
display space matching `get_pixmap` (ground feet = display pt × `ft_per_pt`). The
map-face neatline is a fixed GIS template shared by every sheet, so it is
hardcoded (`NEATLINE = (236, 19, 1185, 772)`) rather than detected — per-sheet
detection is unreliable because some sheets draw a broken left border. Faces whose
centroid falls below `BAND_CUT_Y = 718` are dropped as legend/title-block
furniture (the bottom-band parcels also appear on the neighbouring sheet).

**Wall selection.** `collect` classifies each drawing by stroke color and width:
parcel "walls" are black strokes at `PARCEL_WIDTH` (0.72 pt) within `WIDTH_TOL`
(0.22), or the teal secondary-boundary color; gray `(0.6, 0.6, 0.6)` is road
ROW; blue is water; brown/gold is the town line. The width test is the *text
exclusion*: the dense black 0.36-pt strokes are lot-number glyph outlines and are
never added to the wall network. Green `(0,1,0)` on the detail sheets is sparse
centerline/driveway marks, deliberately not collected.

**Closing edges, bridging, and polygonizing.** Walls alone leave large lots open,
so road ROW, water, and town-line segments are added as *closing edges*.
`_bridge_endpoints` then adds short bridge segments: each endpoint is connected to
its **single nearest endpoint on a different segment** within `BRIDGE_PT` (3.5 pt,
mutual-nearest, deduped via a `cKDTree` query of up to 6 neighbours). Connecting
only the nearest neighbour — rather than every pair within tolerance — closes
corner and T-junction hairline gaps without exploding into a hairball or merging
parallel walls. The union is snapped with `set_precision(net, SNAP_GRID_PT = 0.8)`
and `polygonize`d. Water strokes are separately polygonized into a `water_geom`
used to drop pond faces.

**Face classification cascade.** Each face is tested in order (all thresholds in
`src/me_farmingdale/config.py`):

1. **Area band** — must fall between `MIN_PARCEL_FT2` (1,200 ft²) and
   `MAX_PARCEL_FT2` (12,000,000 ft²), converted through the per-sheet scale.
2. **Elongation** — drop faces with `length² / area > MAX_ELONGATION` (180): very
   thin road/ROW corridors. Set generously so long riverfront lots survive.
3. **Median-edge filter (text letter counters).** The big MANCHESTER / WEST
   GARDINER / HALLOWELL / street-name labels are drawn at the same 0.72-pt black
   width as parcels, so the *counters* of letters (holes in O/A/D/R/B…) polygonize
   into 1–2 acre pseudo-parcels. Their giveaway is a short median boundary edge:
   letter strokes are ≈8–12 ft while real lot edges (even small village ones) are
   ≥ ~30 ft. Faces whose median exterior edge is below `MIN_MEDIAN_EDGE_FT` (16 ft) are dropped; the statistic is rotation-invariant,
   so it catches angled labels too.
4. **Legend band** — centroid below `BAND_CUT_Y` is dropped.
5. **Gray-ROW fraction (cased roads).** A face whose exterior lies more than
   `MAX_ROAD_FRAC` (0.50) of its length within `ROAD_FRAC_EPS` (2 pt) of the
   buffered gray road ROW is a corridor/median/fork, not a parcel; a real
   road-fronting lot has only one side on the road (~0.25) and survives.
6. **Water fraction** — a face more than 80 % covered by `water_geom` is a pond.
7. **Black road/ROW corridor test.** The local roads and the State-of-Maine /
   former Maine Central railroad ROW along the Kennebec are drawn with the *same
   black stroke as parcels* (only the Turnpike casing is gray), so `road_buf`
   can't see them; they appear instead as the thin face *between* their two edge
   lines. A face is dropped if its minimum-rotated-rectangle aspect ratio
   (`long / short ≥ ROAD_AR`, 5.0) is high **and** its short side is narrow
   (`short × ft_per_pt < ROAD_MAX_W_FT`, 80 ft) **and no lot label sits on it** —
   a token inside the face bbox and within `ROAD_LABEL_SPARE_PT` (10 pt) of the
   polygon spares the face, marking a genuine narrow remnant lot (e.g. Map32 lot
   "9A"). A thin road sliver's neighbouring labels lie perpendicular to it and
   fall outside its narrow cross-range, so they don't spare it. Per-face visual QA
   verified this pair drops 14/14 road + ROW corridors while sparing the one real
   lot.

**OCR lot tokens.** With no vector text, `lot_tokens` renders the map face at
`RENDER_DPI` (300) and runs `pytesseract` (`--psm 11`), keeping tokens matching
`LOT_RE` (`\d{1,4}[A-Z]?(-\d{1,4}[A-Z]?)?`) with confidence ≥ 30. It subtracts a
`NOISE_TOKENS` set (scale-bar numbers, plot years, round distances), drops tokens
hugging the face edge within 26 pt (the adjacent-sheet "M14"-style references lose
their "M" under OCR and masquerade as lot ids), and drops anything below
`BAND_CUT_Y`. Tokens are cached in `<sheet>.ocr.json`; running with `NO_OCR=1`
skips OCR but *preserves* the cached tokens, so extraction geometry can be
re-tuned without losing lot labels. The same token list feeds the validate-stage
parcel-capture metric.

**Output.** `<sheet>.extract.json` carries the filtered parcels plus the raw wall
segments and town-line segments (both clipped to the face box) for downstream
stages; Farmingdale's detail sheets don't share parcels, so placement happens in
`index.py` from the Index sheet layout rather than a shared-parcel stitch (see
[Georeferencing](georeferencing.md)).

## Color-palette classification and per-town `config.py`

All three extractors follow the same pattern: each town's `config.py` records the
DeviceRGB triples observed in that town's PDFs, and `extract.py` classifies every
drawing by matching stroke/fill colors against them with a per-channel tolerance
(`COLOR_TOL` ~0.03–0.06, wider 0.10–0.12 for town lines and neatline detection).

- **Pittston** (`src/me_pittston/config.py`): `COL_PARCEL_FILL` tan
  `(0.92, 0.92, 0.86)`, `COL_PARCEL_STROKE` dark gray `(0.14, 0.14, 0.14)`,
  `COL_TOWNLINE` magenta `(0.83, 0.25, 0.83)` with a violet Index variant,
  three `COL_WATER_FILLS`, and `COL_ROAD_FILL` gray.
- **Somerville** (`src/me_somerville/config.py`): the network is defined by a list
  of seven `BOUNDARY_STROKES` grays/blacks rather than one color; the town line is
  selected by width (`> 1.5 pt`) not color alone; `COL_WATER_FILLS` and
  `COL_ADJACENT_FILL` distinguish context shading; `LOT_FONT_MIN/MAX` bracket the
  vector lot labels.
- **Farmingdale** (`src/me_farmingdale/config.py`): `COL_BLACK` parcel walls at a
  discriminating width (`PARCEL_WIDTH`/`WIDTH_TOL` separate 0.72-pt walls from
  0.36-pt glyphs), `COL_TEAL` secondary boundaries, `COL_ROAD` gray ROW,
  `COL_WATER` blue, `COL_TOWNLINE` brown/gold — plus the geometry thresholds
  (`BRIDGE_PT`, `SNAP_GRID_PT`, `MAX_ELONGATION`, `MAX_ROAD_FRAC`,
  `MIN_MEDIAN_EDGE_FT`, `ROAD_AR`, `ROAD_MAX_W_FT`, `ROAD_LABEL_SPARE_PT`).

The palette is also the extension point: a new color in a source PDF is ignored
until it is added to the relevant `config.py`, and per-town tuning of the
Farmingdale/Somerville thresholds happens entirely in config without touching
`extract.py`.

## Invariants and failure modes worth knowing

- **Pittston's leaf filter assumes parcels nest strictly**: a container is only
  dropped when smaller interior candidates cover > 55 % of it; a big legitimate
  parcel that happens to contain small interior artifacts survives because those
  artifacts don't reach the coverage threshold, and nested polygons within
  ~equal area (≥ 0.85×) are excluded from the sum so duplicates don't count.
- **Bridging is conservative by design**: nearest-neighbour-only bridging plus a
  modest snap grid closes gaps without the wholesale lot-merging a large snap grid
  would cause — over-bridging trades phantom road-parcels for merged lots.
- **Face selection differs in kind**: Somerville trusts the label (unlabeled faces
  are dropped), Farmingdale can't (no text), so it substitutes a cascade of
  geometric filters plus OCR-token sparing. A false negative in either direction
  (a lot whose label OCR missed, a road whose corridor fails the OBB test) shows
  up in the validate-stage capture/overlap metrics, not in extract itself.
- **Downstream contract**: `extract.py` writes page-point (Pittston/Somerville) or
  display-point (Farmingdale) geometry with `ft_per_pt` recorded per sheet; all
  ground-unit conversion happens downstream, and the scale calibration trap (Farmingdale's
  printed 1″=200′ is really ≈1″=440′, measured from the scale bar) is a config
  concern, not an extraction one.
