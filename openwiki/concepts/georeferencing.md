---
type: "Reference"
title: "Georeferencing Without GCPs: Cousub Anchor and Sheet Placement"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-50652a7bccb08690534098c4
    resource: repo://src/me_cornish/assemble.py
  - id: openwiki-source-d832b004c9dc3b47dcd93382
    resource: repo://src/me_cornish/georeference.py
  - id: openwiki-source-bad9cf81b404a8f9d677928f
    resource: repo://src/me_cornish/README.md
  - id: openwiki-source-d6884bba14bd8ee3e4c95aad
    resource: repo://src/me_farmingdale/georeference.py
  - id: openwiki-source-33bf71fd96f59e583e286375
    resource: repo://src/me_farmingdale/index.py
  - id: openwiki-source-24c25b3c022211f94865787b
    resource: repo://src/me_farmingdale/README.md
  - id: openwiki-source-8fd6957df28e70e1c374cb7a
    resource: repo://src/me_leeds/georeference.py
  - id: openwiki-source-be335257f9e2a616c8efa41c
    resource: repo://src/me_leeds/README.md
  - id: openwiki-source-1d12d5427df6f2b48f88146b
    resource: repo://src/me_leeds/sheet_layout.py
  - id: openwiki-source-3edf66bc212378f35f64c192
    resource: repo://src/me_livermore/assemble.py
  - id: openwiki-source-b2993ce3b37d3200f2795327
    resource: repo://src/me_livermore/georeference.py
  - id: openwiki-source-50e7ba14fd1f9967512280b2
    resource: repo://src/me_livermore/index_layout.py
  - id: openwiki-source-f9973e50c45ccd9c30426407
    resource: repo://src/me_livermore/place_urban.py
  - id: openwiki-source-306badc987ddf8efe1c6f83e
    resource: repo://src/me_newfield/georeference.py
  - id: openwiki-source-1737299f4bec9a804773320d
    resource: repo://src/me_newfield/index.py
  - id: openwiki-source-40e22145b95f8f9844e02486
    resource: repo://src/me_parsonsfield/georeference.py
  - id: openwiki-source-7e3b9687c99871affc49b598
    resource: repo://src/me_parsonsfield/sheet_layout.py
  - id: openwiki-source-c0a6b4401f927a09f23799ed
    resource: repo://src/me_pittston/assemble.py
  - id: openwiki-source-de3bb0a25cf2cce3fc9cff00
    resource: repo://src/me_pittston/georeference.py
  - id: openwiki-source-5befb122216c47a90e1fad54
    resource: repo://src/me_pittston/README.md
  - id: openwiki-source-2ddcb69bfde8e03d212a0576
    resource: repo://src/me_somerville/assemble.py
  - id: openwiki-source-7e53731244bbb149231502b2
    resource: repo://src/me_somerville/georeference.py
  - id: openwiki-source-eb9b5066f47c027cc144d137
    resource: repo://src/me_somerville/README.md
  - id: openwiki-source-9d44161b1194d81b864ae0f6
    resource: repo://src/me_temple/georeference.py
  - id: openwiki-source-994a31a88247ead72a292f7f
    resource: repo://src/me_temple/README.md
  - id: openwiki-source-7421018f4790b82e3cf23028
    resource: repo://src/me_windsor/georeference.py
  - id: openwiki-source-9f549bbaea69da3f6f225148
    resource: repo://src/me_windsor/README.md
  - id: openwiki-source-5e4df0c0bbf71ed369d2cf37
    resource: repo://src/me_windsor/sheet_layout.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---


# Georeferencing Without GCPs: Cousub Anchor and Sheet Placement

None of the eleven town digitizers under `src/me_<town>/` has ground control: no
coordinate ticks, no embedded CRS, no `/Measure` on many sheets, and (for most) an
Index sheet only as a raster or a layout hint. The **global invariant** across the
whole repo is:

> **The town boundary is the only control.** Every package georeferences by fitting
> the drawn town silhouette or town line to the Census county-subdivision (cousub)
> polygon — a trimmed rigid/similarity ICP whose feet→meter scale is **FIXED** at
> `M_PER_FT` (0.3048), solving only the small map-north↔UTM-north rotation and the
> translation.

The scale is fixed because feet→meters is known exactly; a free-scale ICP on a
wiggly municipal boundary would collapse onto the boundary's own irregularities.
Only the vector towns with a drawn town line use the *rigid* variant
(`Pittston`, `Somerville`, `Farmingdale`: `fit_cousub()` / trimmed rigid ICP with
`scale_m_per_ft = M_PER_FT`); the raster towns that must derive scale from the
geometry (Cornish, Windsor, Newfield) use a *similarity* fit initialised from the
bounding box (`trimmed_icp` / `fit_overall`), which is why their scale signal is
separate (see [Scale Calibration](../concepts/scale-calibration.md)).

After the global anchor, each sheet gets an individual placement inside that frame.
That second step is where the towns diverge most, and the accuracy envelope runs
from **~17 m** (Pittston's shared-parcel stitch, where the Kennebec River edge locks
the fit) to **~130 m** (Farmingdale interior sheets placed by Index cell layout
alone).

## Anchor-then-place sequence

```mermaid
flowchart TD
    COUSUB["Census cousub boundary (UTM 19N) — the only control"] --> ANCHOR
    SHEETS["Per-sheet digitized parcels + drawn town line/silhouette"] --> ANCHOR
    ANCHOR["Global anchor: trimmed rigid/similarity ICP, feet-to-meter scale fixed at 0.3048"]
    ANCHOR --> CHOICE{"Which placement strategy does the source data allow?"}
    CHOICE -- "sheets share parcels (GIS tiles)" --> STITCH["Shared-parcel RANSAC stitch + spanning tree (Pittston)"]
    CHOICE -- "road networks matchable" --> CHAMFER["Chamfer road match, trimmed cost (Cornish, Livermore urban)"]
    CHOICE -- "index or grid layout known" --> GRID["Grid / index-cell placement (Windsor, Newfield, Parsonsfield, Somerville, Farmingdale, Livermore rural)"]
    CHOICE -- "overlapping sheets at varied scales" --> ORIENTED["Oriented-frame true-scale grid (Leeds dual-scale, Temple 3x3 at phi)"]
    STITCH --> POSE
    CHAMFER --> POSE
    GRID --> POSE
    ORIENTED --> POSE
    POSE["Refine pose: rotation + translation search maximizing settled/labelled parcel inside-count or town-line fit"]
    POSE --> CLIP["Clip fabric at match lines / cousub, partition overlaps"]
    CLIP --> OUT["WGS84 GeoJSONL parcels + georef fit artifact + QA overlay"]
```

*The universal sequence: anchor the drawn town to the cousub with fixed-scale
trimmed ICP, then pick a per-sheet placement strategy from what the source sheets
physically share, refine pose against the boundary, clip, and emit.*

## The global anchor: fixed-scale trimmed ICP

The anchor variants all share the same shape — resample the drawn boundary, then
iterate nearest-neighbour assignment with a trimming quantile so stray seam
segments and neighbour-town overhang are rejected:

- **Pittston / Somerville / Farmingdale** (`georeference.py::fit_cousub`): the
  assembled *town line* is fitted to the cousub ring by trimmed **rigid** ICP
  (`keep=0.75`, 60 iterations, `tricp`), with a coarse −25°…+25° rotation search in
  2° steps seeded by centroid alignment. Scale never moves:
  `scale_m_per_ft = M_PER_FT`. Trimming is what rejects stray magenta segments and
  seam mis-stitches; Pittston lands its median town-line vertex **17 m** from the
  Census boundary (inlier RMS 87 m over an ~8×13 km town), the wiggly Kennebec River
  edge locking it.
- **Cornish** (`assemble.py::fit_overall`): the whole-town *silhouette* from the
  Overall sheet is extracted from ink density (morphological close, largest
  connected component, `approxPolyDP`) and fitted with a bbox-initialised trimmed
  **similarity** ICP under a full 0–360° rotation sweep in 5° steps
  (`sim_fit`, keep 0.85). The result pins the world frame at trimmed-RMS ≈ 80 m over
  an 11 km town.
- **Windsor** (`georeference.py::trimmed_icp` / `fit_global`): same silhouette-ICP
  approach on the Overall sheet, giving rotation −12.9° from UTM grid north and
  global fit RMS ≈ 25 m; every detail sheet then inherits that rotation.
- **Newfield** (`index.py`): the *Index sheet's* town silhouette is fitted to the
  cousub (trimmed similarity ICP) to produce `T_idx` — the index-image→UTM transform
  whose ~7° rotation is the 1977 compilation's skew, shared by all 63 detail sheets.

Every anchor writes its pose (R, t, RMS/median, rotation) to the town's
`georef/` directory and renders a QA overlay (green cousub vs. red fitted outline),
so the fit is human-verifiable before any sheet placement runs.

## Per-sheet placement strategies

| Strategy | Towns | Key artifact | Absolute accuracy |
|---|---|---|---|
| Shared-parcel RANSAC stitch + spanning tree | Pittston | `assemble.py` → `offsets.json` | ~17 m |
| Chamfer road-network match (trimmed cost) | Cornish (all detail), Livermore urban (U sheets) | `assemble.py` / `place_urban.py` → `placement.json` | tens of m, seeded by index priors |
| Grid / index-cell placement | Windsor (3×4 TDF grid), Newfield (63 index centres + Voronoi), Parsonsfield (3×7 grid), Somerville (vector Index labels), Farmingdale (reviewed lookup), Livermore rural (index fractions) | `georeference.py` or `assemble.py` | ~100–143 m class |
| Oriented-frame / decoupled dual-scale grids | Leeds (dual-scale 6-row grid), Temple (oriented 3×3 at φ≈21°) | `georeference.py` → `fit.json` | bounded by grid + pose fit |

### Shared-parcel RANSAC stitch — Pittston (best accuracy)

Pittston's 41 sheets are tiles of one GIS layout: within each scale group (R =
1in:500ft, U = 1in:100ft) sheets share scale and orientation, so two sheets differ
by a **pure translation**, and each parcel is drawn twice — on its home sheet and as
a tan "adjacent map" copy on its neighbours. `assemble.py::stitch` recovers the
translation by matching parcels across a sheet pair (area within 2%, perimeter within
4%) and RANSAC-ing the centroid deltas (mode on a 25 ft grid, then mean of inliers
within 60 ft). `group_offsets` then builds a **max-support Prim spanning tree** per
scale group from the most-connected sheet, giving a loop-consistent per-sheet offset
(verified: R-1→R-2→R-7 equals R-1→R-7 exactly). The U (urban) tiles barely overlap
each other but each overlaps the R coverage, so they are placed greedily against the
growing assembled R fabric (best-support sheet each round). The resulting common
"town local feet" frame is what `georeference.py` anchors to the cousub. Cross-sheet
duplicate copies are then removed downstream by greedy coverage de-duplication
(`dedup`: drop a copy if kept parcels already cover >35% of it, or if it matches a
kept parcel's area+perimeter fingerprint) — which collapses the coarse-R/fine-U
"double vision" even when stitch error leaves the copies partially offset.

### Chamfer road match — Cornish, and Livermore's urban sheets

Sheets that share no parcels often still share their **road networks**, so both
towns chamfer-match long-line ink instead of parcels:

- **Cornish** (`assemble.py`): after the Overall silhouette anchor renders the
  Overall road network into a UTM distance-transform grid (6 m/px), each detail
  sheet's long-line network (`detail_lines`, keeping only components big enough to
  be roads rather than text/ticks) is matched with a **trimmed chamfer cost**
  (`chamfer_cost`: mean distance of the best-aligning 60% of road points, plus a
  penalty for points falling off-grid). The trimming is essential — each sheet draws
  neighbour-town content past the town line that has no match on the Overall. The
  local (dx, dy, θ) search is seeded by the sheet's Index-label prior
  (`INDEX_LABEL_FRAC`, the R-x label positions on the Index sheet) and refined in a
  second finer pass. `georeference.py` then consumes `placement.json` unchanged:
  it applies each sheet's pose, resolves cross-sheet overlaps with a first-wins
  planar partition, and writes GeoJSONL. Cornish explicitly documents the rejected
  alternative: a Parsonsfield-style anisotropic grid fit scores higher coverage but
  stretches sheets to fill uniform cells and fabricates a giant parcel to seal the
  centre, so fidelity wins over the coverage number.
- **Livermore urban** (`place_urban.py`): the 28 village blow-up sheets (1in=100ft,
  each a 5× enlargement of a sub-region already drawn on a rural sheet) are placed by
  chamfer-matching their line networks to a UTM reference grid built from **all the
  placed rural sheets'** long-line networks — a dense, already-georeferenced
  reference. Because the global compilation rotation is already solved, only a small
  (dx, dy, dθ) search around each sheet's village-cluster prior
  (`URBAN_CLUSTER_FRAC`: west = Brettuns Pond on R07, central = Round/Long Pond on
  R09) is needed; the poses are appended to `placement.json` with `kind="urban"` and
  `georeference.py` composites U parcels over the rural fabric inside each village
  footprint.

### Grid / index-cell placement — Windsor, Newfield, Parsonsfield, Somerville, Farmingdale, Livermore rural

When the sheets share neither parcels nor a matchable reference network, placement
falls back to the layout the maps themselves carry:

- **Windsor**: the verified 3×4 rural grid (`sheet_layout.RURAL_GRID`, cross-checked
  from per-sheet neighbour labels) is tiled inside the **de-rotated drawing frame**
  (TDF): the cousub polygon is rotated by −θ about its centroid so it sits
  axis-aligned, sheets are placed at cell centres with their exact `/Measure` plot
  scale, and the whole frame is rotated back by +θ. This avoids the
  gap/overstretch that dividing the tilt-inflated UTM bbox directly would cause.
  Urban sheets go to approximate village fractions (`URBAN_FRAC`). Placement is
  honestly reported as approximate — seams can be off by hundreds of feet, while
  parcel shape/area remain exact-scale.
- **Newfield**: `index.py` yields the rotation (Index silhouette fit) plus each of
  the 63 sheets' ground centres read as a **reviewed lookup table**
  (`SHEET_CENTERS_FRAC`, face-fraction); `georeference.py` maps each sheet's neatline
  centre onto its Index centre and clips the heavily-overlapping face tiles to
  **Voronoi cells** of those centres, so the fabric is disjoint by construction.
- **Parsonsfield**: no index map exists at all; the 3×7 rural grid is reconstructed
  from matchline edge-label OCR plus geography (`sheet_layout.py`, described in-code
  as "the project's biggest source of absolute-placement uncertainty"), the mosaic's
  bbox is similarity-fitted to the cousub bbox, and one portrait scan (R7) is
  rotated 90° CW first.
- **Somerville**: the Index carries **vector** "Map N" labels (72pt spans ≥40pt), so
  `assemble.py` reads the centres directly from `get_text`, searches the one global
  index→feet scale `s` so the assembled town lines match the cousub, and hands
  `offsets.json` to `georeference.py`'s fixed-scale rigid ICP. The result (~143 m
  median boundary fit, ~70% coverage) is explicitly attributed to the source data:
  sheets share no parcels (neighbours are blank "Adjacent Maps" shading).
- **Farmingdale**: the Index's 33 cells are positioned by a **reviewed lookup**
  (`index.py::SHEET_CENTERS_FRAC`) — OCR of the bold cell numbers read only ~13/33 —
  and verified by rendering the numbers at the lookup positions
  (`python3 index.py verify`). `georeference.py` fits the assembled town line to the
  cousub in Maine SP West with the same fixed-scale rigid ICP, resolves overlaps with
  a painter's algorithm, and clips to the boundary. Only the ~13 perimeter sheets
  that touch the boundary can be "GCP-locked" by their drawn town line (residual
  ~107 m); the ~20 interior sheets keep the Index-cell placement, because re-fitting
  the whole layout from the few perimeter locks scattered the interior sheets and
  cost coverage.
- **Livermore rural** (`assemble.py`): each R sheet's centre = its Index-label
  fraction (`index_layout.INDEX_LABEL_FRAC`, hand-read from a 10×10 overlay because
  OCR of the tiny "R-x" labels is unreliable), sheets sit N-up at true plot scale,
  and a single global pose (θ, translation) is solved by maximising the count of
  *settled* lots (≤150 ac) whose centroids land inside the cousub **land** mask —
  robust to the lopsided neighbour-town content that would fool an overlap objective.

### Oriented-frame grids — Leeds and Temple

Two towns have neither an index sheet nor shared parcels, so their grids must be
reconstructed and pinned by geometry alone:

- **Leeds — decoupled dual scale.** The 15-sheet match-line grid is reconstructed
  from per-sheet edge adjacency (`sheet_layout.py`, 6 rows tall) and placement uses
  **two scales at once** (`georeference.py::townframe_xy`):
  - **parcel scale** `s_parcel` (from the maps' own printed frontage dimensions,
    clamped ±12% of the printed 1in=500ft, fallback to geometry) makes intra-sheet
    parcel coordinates and therefore **areas** correct (~0.916–1.05, ~524 ft/in
    measured);
  - **layout scale** `s_layout` pins inter-sheet *spacing* so the 6 sheet-rows span
    the cousub's oriented-bbox long axis (`scale_from_geometry`, ≈0.92).
  Because `s_layout < s_parcel`, adjacent sheet faces overlap in the match-line
  strip — exactly what lets `clip.py` cut each sheet at its **match-line cell**
  (a grid-spacing rectangle centred on the sheet) so cells tile the town with no
  gaps or overlaps. The pose is set by translating the grid's **geometric** centre
  to the cousub centroid (unbiased by lopsided exterior content), then a bounded
  rotation (−13°…−8°, the compilation's ~−10° skew) + translation refine maximises
  the count of settled (≤120 ac) lots inside the cousub.
- **Temple — town-oriented 3×3 grid.** Temple's nine rural sheets are drawn at
  *different* scales (500/600/800 ft/in) and the 800′ sheets each draw ~11,000 ac of
  in-town content, so the sheets **overlap heavily** and are not equal tiles; sizing
  cells from drawn extents blows the grid to ~20 km wide. What is reliable is the
  reconstructed 3×3 adjacency topology, each sheet's true title-block scale, and the
  fact that the maps are north-up *to the town's own survey frame*, which runs
  **~21° off UTM north**. So `georeference.py` does a true-scale grid assignment:
  parcels convert to ground metres at their own sheet scale (areas correct); a
  coarse→fine search over the orientation φ (`PHI_COARSE` −88°…+88° in 4° steps, then
  ±5° at 1° steps) plus a global shift maximises the count of **OCR-labelled**
  parcel centroids inside the cousub (labelled parcels anchor the sheet's in-town
  content and ignore off-town margin basins); each sheet's content centroid is then
  anchored to the centre of its third of the cousub's **oriented** bounding box
  (`oriented_anchors`), and `clip.py` cuts every sheet at the straight third-lines
  (cell ∩ land) so the mosaic is disjoint with straight match-line seams. Getting φ
  wrong leaves the grid rotated off the town and coverage collapses.

## Failure modes to avoid

- **Never fit scale by IoU-to-land.** Both the Leeds and Livermore docstrings state
  it as a hard lesson: every Sewall/O'Donnell sheet *legitimately* draws content into
  its neighbours (neighbour-town lots, lopsided margin content), so an overlap/IoU
  penalty wrongly punishes correct sheets and the fit collapses. The working
  objectives are fixed-scale boundary ICP (vector towns) and settled/labelled-lot
  inside-count against a land mask (raster towns).
- **Free-scale ICP collapses.** On a wiggly municipal boundary the scale must be
  pinned to 0.3048 m/ft (feet→meters is exact); only rotation and translation are
  unknowns.
- **OCR of index/grid cell numbers is unreliable on these compressed scans** —
  Farmingdale reads ~13/33 cells, Newfield's bold sheet numbers compete with
  street-index text, and Livermore's tiny "R-x" labels are unreadable. The standard
  remedy is a **reviewed lookup table** of label fractions
  (`index.py`/`index_layout.py`/`sheet_layout.py` constants) verified by rendering
  the labels/lookup at their positions (`index.py verify`,
  `index.py overlay`, or the QA overlays), not by trusting OCR.
- **Unanchored orientation is fatal for tilted towns**: Temple's grid must be
  searched in the town's oriented frame, and Windsor's grid must be laid out in the
  de-rotated frame, or both lose coverage immediately.

## Where the numbers live

Placement artifacts are per-town and stage-ordered: `data/<town>/georef/` holds
`offsets.json` (assemble output), `placement.json` (chamfer/index output), or
`fit.json` (Leeds/Temple pose), plus `transforms.json` for the final anchor;
`qa/<town>/georef_fit.png` (or `global_fit.png`) is the always-present human
verification overlay. Because every stage reads only on-disk artifacts
([Pipeline Stages](../architecture/pipeline-stages.md)), any placement strategy can
be re-run independently against the same cousub control — the invariant that makes
the "only control is the boundary" contract safe to change.

## See also

- [Pipeline Stages](../architecture/pipeline-stages.md) — where georeference sits in the stage sequence.
- [Scale Calibration](../concepts/scale-calibration.md) — where each town's ft/px comes from.
- [Validation and QA](../workflows/validation-and-qa.md) — how the honest accuracy numbers are measured.
