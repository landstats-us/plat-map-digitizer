# Temple, ME — Plat-Map Digitizer

Turns the Town of Temple's tax-map PDFs into georeferenced parcel geometries
(newline-delimited GeoJSON), anchored to the U.S. Census county-subdivision
boundary and validated against the acreages and dimensions printed on the plats.
A sibling of the other towns in this repo (see the top-level `README.md`); Temple
is in the **raster** (image-vectorization) family alongside Windsor / Newfield /
Cornish / Leeds.

> **Accuracy caveat.** These maps carry no embedded georeferencing (no GCPs, no
> coordinate grid, no `/Measure`). Placement is best-effort from the **town
> boundary + each sheet's printed scale**, so the output is a digitized
> *approximation* for visualization and relative analysis, **not survey-grade**.

## Source data

* **Maps:** https://townoftemple.org/tax-maps/ — 13 PDFs
  `Temple_2005-{R-001..R-009, U-001, U-002, U-004, U-006}.pdf`
  (U-003 and U-005 do not exist). Prepared by **Acme Engineering & Design, Inc.
  (Chesterville, ME), 1976**, digitized by **R. Mitchell & Associates (Temple,
  ME)**, updated by the town assessors through **December 2005**.
* Each page is **36×24 in landscape**, a single baked-in **1-bit CCITT raster**
  (~14400×9984 px). There are **no extractable vector paths, no text layer, and
  no `/Measure` scale dict** — so parcels come from image processing (watershed
  vectorization) and labels come entirely from **OCR**.
* **Boundary reference:** Census TIGER `tl_2024_23_cousub`, **cousubfp 75980**
  (GEOID 2300775980, **Franklin County 007**). Geodesic area **22,883 ac**
  (ALAND 22,735 ac; AWATER **0.65%** — eight small ponds: Staples, Drury,
  Varnum, Jessie, Grants, Mud, Holman, Ballard), masked from TIGER AREAWATER
  (`tl_2024_23007`).

## What makes Temple different

Two facts shaped the whole pipeline, and neither matches the other towns:

1. **Per-sheet scale that VARIES, and sheets that OVERLAP.** Each title block
   states its own scale: R1=500′, R3=500′; R2/R6/R7/R9=600′; **R4/R5/R8=800′**;
   urban U1/U2/U4=200′, U6=100′. The 800′ sheets each draw ~11,000 ac of in-town
   content — more than a third of the town — so the nine rural sheets are **not
   equal tiles; they overlap heavily**. Sizing 3×3 grid cells from the drawn
   extents blows the grid up to ~20 km wide and fails. The fix: keep each sheet
   at its **true ground scale** (correct areas) and *assign* it to its third of
   the town, cutting the overlap at the seams.

2. **The town — and its match-line grid — is tilted ~21° from UTM north.** The
   town's survey boundary edges run at ~24° (measured from the cousub geometry),
   and the maps are drawn page-axis-aligned to that survey grid (north-up *to the
   town*, not to UTM). So the 3×3 sheet grid is reconstructed in the **town's
   oriented frame** (φ≈21°, recovered by maximizing in-town coverage), not
   axis-aligned. Getting this wrong leaves the grid rotated off the town and
   coverage collapses.

Temple also **prints both per-lot acreages** ("154 AC.") **and frontage
dimensions** ("2,616.58′"), so unlike Leeds we can reconcile digitized areas
against the maps' own acreages (in addition to a dimension-length check).

## Sheet layout (reconstructed, no index sheet)

A 13-agent recon fan-out read every sheet's title scale and edge/match-line
labels; all 14 cardinal adjacencies are mutually symmetric, giving a unique 3×3
grid (high confidence). There is **no index/overview sheet**.

```
            col0 (W)      col1          col2 (E)
 row0 (N)   R1            R2            R3        ← MT. BLUE STATE PARK / AVON (STRONG at NE)
 row1       R4            R5 (centre)   R6        ← WELD / PERKINS PLT (W) · STRONG / FARMINGTON (E)
 row2 (S)   R7            R8            R9        ← WILTON (S) · FARMINGTON (SE)
```

Match-lines are **hard cuts**: a property straddling a seam is split and
renumbered per sheet (e.g. *"Total of R1-2, R4-1, R5-51 & R7-2 = 3294 AC"*), so
adjacent sheets do not duplicate parcels — placing each cell correctly makes the
split pieces abut.

The **four urban sheets (U1, U2, U4, U6) are village blow-ups of sub-areas of
R9** (R9 carries interior U-call-outs). They are vectorized (`data/temple/work/
U*.polys.json`, 90 village parcels) but are **not merged** into the primary
fabric: they have no town-boundary edges to anchor against (every edge reads
"R 9"), so any placement would be a guess that could introduce overlaps. The
village they enlarge is already represented (more coarsely, at 600′) in the R9
portion of the fabric. See "Urban sheets" below.

## Pipeline (`run_all.py`)

`download → render → calibrate → vectorize → labels → georeference → clip →
validate → qa_overlay → build_app`

* **render** — rasterize each page to grayscale at 300 dpi. Temple pages have no
  neatline rectangle, so the "face" is the near-full page; the bottom-centre
  title block and bottom-left assessor note are masked at vectorize time.
* **vectorize** — road-sealing **watershed** (binarize → seal hairline/dashed
  gaps → distance-transform cores → `cv2.watershed` → trace basins as a
  partition, so parcels are **disjoint by construction**). Rejects road ribbons,
  text-letter loops, slivers, and "container" basins (an outline enclosing ≥5
  other basins). Roads/lettering never become parcels; the land under a rejected
  road is reclaimed by the downstream gap-fill.
* **labels** — OCR lot ids, **acreages** (`<n> AC`), and frontage dimensions
  (541 lot ids / 289 acreages / 153 dimensions across the rural sheets).
* **georeference** — convert each sheet's parcels to true ground metres at its
  own scale; project the cousub onto the survey axes (φ), divide that **oriented
  bbox** into 3×3; anchor each sheet's labelled-content centroid to its third's
  centre; refine φ + a global shift to maximize labelled-parcel inside-count.
  (Using OCR-labelled parcels for the anchor ignores the off-town margin basins.)
* **clip** — per-sheet smallest-first disjoint → clip to oriented-third cell ∩
  LAND (cuts the overlapping big sheets at the straight seams → disjoint mosaic,
  adjacent sheets meet along the third-lines) → **gap-fill** within land (grow
  parcels to close roads/seams, never crossing water) → **abut-snap** (grow each
  parcel a sub-pixel margin then smallest-first subtract neighbours, clamped to
  land, so every parcel **touches** its neighbours with no gap and no overlap —
  100 % of parcels touch, median neighbour gap 0.00 m) → attach lot id / acreage
  (per-lot acreage nearest the lot id, ignoring cross-sheet roll-up totals) →
  WGS84 GeoJSONL.
* **validate** — overlaps, containment, coverage (land), **area reconciliation**
  vs printed acreages, dimension reconciliation. Areas are **geodesic** (GRS80).

## Results

`output/temple/parcels.geojsonl` — **705 parcels**, WGS84 GeoJSONL (one Feature
per line). Areas geodesic on the GRS80 ellipsoid. Numbers below were independently
re-derived (shapely + pyproj, geodesic) by an adversarial review, not just by the
project's own `validate.py`.

| Metric | Value | Target |
|---|---|---|
| Overlapping pairs / overlap area | **0 / 0.0 ac** | ~0 |
| Containment (parcel area inside cousub) | **100.0 %** | ≥ 99 % |
| Coverage of land | **99.9 %** | ≥ 90 % |
| Parcels touching ≥1 neighbour (≤0.5 m) | **100 %** (median gap 0.00 m) | no gaps |
| Invalid / multipart geometries | 0 / 0 | — |
| Parcels with OCR lot id / acreage | 286 / 194 | — |
| Grid orientation φ | 21° | — |
| Dimension check (digitized / printed) | median **0.955** (n=79) | ~1.0 |

**Area reconciliation** (digitized geodesic acres ÷ printed acreage) is honest
about a real limitation, so it is reported by lot size:

| Printed acreage | n | median ratio | within 25 % |
|---|---|---|---|
| 2–10 ac | 42 | **1.15** | 50 % |
| 10–50 ac | 77 | **0.93** | 60 % |
| 50–200 ac | 53 | 0.57 | 34 % |
| > 200 ac | 22 | 0.14 | 14 % |

Normal lots (≤ 50 ac — the bulk of the town) reconcile well, confirming the
scale and placement. **Large lots under-report** because (a) the biggest lots are
the cross-sheet *"Total of …"* properties whose printed acreage is the whole-
property total, not the single-sheet piece that is digitized; (b) big rural lots
are crossed by streams / old roads / contour dashes that the watershed treats as
boundaries, fragmenting one lot into several basins; and (c) a lot straddling a
seam is cut at the third-line. None of these affect coverage or the no-overlap
guarantee — they are an attribution/segmentation limitation of large rural lots.
(A length-on-length **dimension** check, which is immune to this fragmentation,
confirms the scale at median 0.955.)

QA renders in `qa/temple/`: `georef_fit.png` (grid vs cousub), `placed_by_map.png`
(seamless 3×3 tiling coloured by home sheet), `coverage.png` (covered vs
uncovered land), `vectorize/*.poly.png` (per-sheet vectorization), and
`validation_report.json`.

Viewer: `cd output/temple && python3 -m http.server 8000` →
`http://localhost:8000/viewer.html`.

## Honest limitations

* **Grid-level placement (~100–300 m).** With no GCPs, sheets are placed by the
  oriented 3×3 grid + town-boundary fit. Seams fall on the **third-lines**, not
  on the real (unknown) match-lines, so a lot crossing a third-line is cut there;
  the pieces still abut with no gap/overlap, but the cut is not the surveyed line.
* **Large-lot fragmentation / cross-sheet totals** — see the area table above.
* **Urban detail not merged** — the four U blow-ups are vectorized but not placed
  (no boundary control); the village is covered (coarsely) by R9.
* **Non-Census abutters** appear on the sheet edges (STRONG, PERKINS PLANTATION,
  WASHINGTON PLANTATION) in addition to AVON / WELD / WILTON / FARMINGTON; these
  are real Franklin-County neighbours and do not affect the geometry.

## Run

```bash
python3 src/me_temple/download.py     # 13 PDFs + cousub 75980 + Franklin water
python3 src/me_temple/run_all.py       # full pipeline → output/temple/
```
