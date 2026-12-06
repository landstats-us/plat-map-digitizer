---
type: operational-guide
title: Validation, QA Renders, and Acceptance Criteria
description: How every town's digitized parcel fabric is checked — standard metrics (overlaps, containment, coverage, area/dimension reconciliation), the qa/<town>/validation_report.json output, qa_overlay.py render checks, the water-excluded land coverage convention, and the target thresholds each town reports against.
tags: [validation, qa, coverage, containment, area-reconciliation, water-exclusion]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-6eb8f185d665a0e6f79a5c02
    resource: repo://qa/leeds/validation_report.json
  - id: openwiki-source-d2a6e983af224795d696cf9f
    resource: repo://qa/parsonsfield/validation_report.json
  - id: openwiki-source-c2468db6970b68838f38541f
    resource: repo://qa/validation_report.json
  - id: openwiki-source-50652a7bccb08690534098c4
    resource: repo://src/me_cornish/assemble.py
  - id: openwiki-source-7acba1de8dedb052c1ece28d
    resource: repo://src/me_cornish/clip.py
  - id: openwiki-source-d832b004c9dc3b47dcd93382
    resource: repo://src/me_cornish/georeference.py
  - id: openwiki-source-f3e0172b0e416e2b5fe5bb35
    resource: repo://src/me_cornish/validate.py
  - id: openwiki-source-9930de41dd9f1472703c0b3a
    resource: repo://src/me_farmingdale/qa_overlay.py
  - id: openwiki-source-aeb117dfc21743457840585b
    resource: repo://src/me_farmingdale/validate.py
  - id: openwiki-source-07fbc2aecdae6676d3381f58
    resource: repo://src/me_leeds/config.py
  - id: openwiki-source-f82d4e8df8d9a4ecb4820a5d
    resource: repo://src/me_leeds/qa_overlay.py
  - id: openwiki-source-be335257f9e2a616c8efa41c
    resource: repo://src/me_leeds/README.md
  - id: openwiki-source-285f56189f5b10a30d39bb0d
    resource: repo://src/me_leeds/validate.py
  - id: openwiki-source-1d4dfcfcf082af268b2f3cba
    resource: repo://src/me_livermore/README.md
  - id: openwiki-source-466dfcda75ddc2220d2e2394
    resource: repo://src/me_livermore/validate.py
  - id: openwiki-source-67cf6a4cb7ea9f6bd461b190
    resource: repo://src/me_otisfield/config.py
  - id: openwiki-source-2041f6e9ac531bc24881ddbc
    resource: repo://src/me_otisfield/qa_overlay.py
  - id: openwiki-source-266ec6cbacb1321e0b957dbc
    resource: repo://src/me_otisfield/run_all.py
  - id: openwiki-source-f6615a3d99b29b2c3155fec9
    resource: repo://src/me_otisfield/validate.py
  - id: openwiki-source-b2241096626282dfdd3ee416
    resource: repo://src/me_parsonsfield/README.md
  - id: openwiki-source-d2663f293dee15220897bec0
    resource: repo://src/me_parsonsfield/validate.py
  - id: openwiki-source-d76c575edf065fd06c65c05b
    resource: repo://src/me_pittston/qa_overlay.py
  - id: openwiki-source-76981ff1c6bf309a93ae674b
    resource: repo://src/me_pittston/validate.py
  - id: openwiki-source-7421018f4790b82e3cf23028
    resource: repo://src/me_windsor/georeference.py
  - id: openwiki-source-697329ab89a708ba5f148384
    resource: repo://src/me_windsor/qa_overlay.py
  - id: openwiki-source-70fce05d2beda8d7891cfd77
    resource: repo://src/me_windsor/validate.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Validation, QA Renders, and Acceptance Criteria

Every town digitizer ends its pipeline with two complementary QA mechanisms:

1. **Machine-readable metrics** — `validate.py` measures the final parcel fabric
   and writes `qa/<town>/validation_report.json` (plus a per-lot
   `output/<town>/area_reconciliation.csv`).
2. **Visual QA renders** — `qa_overlay.py` plus georeferencing-stage PNGs under
   `qa/<town>/` let a human eyeball placement, extraction, and coverage before
   trusting the numbers.

All real-world areas in both mechanisms are **geodesic on the GRS80 ellipsoid**
(`pyproj.Geod` via `geo_utils.geodesic_area_m2`), never planar/UTM — see
[Data Format and Areas](../concepts/data-format-and-area.md).

## Standard metric set (validate.py)

The town `validate.py` scripts are near-identical in structure (each is a
self-contained stage 5–8 depending on the town's pipeline length) and compute the
same core set of metrics:

| Metric | Definition | Target |
|---|---|---|
| **Overlaps** | pairwise parcel intersections > 50 m² via an `STRtree`; total pairs + acres | ~0 |
| **Containment** | fraction of parcel area inside the cousub; also counts parcels <50% inside (`parcels_mostly_outside`) | ≥ 99% (100% delivered everywhere after clipping) |
| **Coverage** | union of parcels clipped to the reference area ÷ reference area | ≥ 90% — of **land** for water-heavy towns, of full cousub otherwise |
| **Area / dimension reconciliation** | digitized map-scale area vs printed acreage, or drawn edge length vs printed frontage feet | median ratio ≈ 1.0 |
| **Validity** | invalid-repaired / multipart geometry counts, lot-id attachment | informational |

Containment reaches 100% because a clip stage intersects every parcel with the
cousub (and snaps thin boundary strips into bordering parcels), so the clipped
layer is ~100% inside by construction — the raw (pre-clip) layer is what actually
tests whether vectorization stayed on this side of the town line.

Windsor's validator additionally separates **within-sheet** overlaps (in page-pixel
space; region polygonization makes these disjoint by construction, so any hit is a
real bug) from **cross-sheet** georeferenced overlaps, which are "quantified, not
failed" — grid placement plus designed sheet overlap legitimately produces seam
intersections in UTM. Parsonsfield's report includes a `targets` block with
boolean pass flags (`containment>=99%`, `overlaps~0 (<1%)`, `boundary_traced>=99%`),
and coverage is recorded as a number rather than gated, because roads are excluded
by design (see *honest reporting* below).

```mermaid
flowchart TD
    A["load parcels.geojsonl"] --> B["validity: invalid/multipart counts"]
    B --> C["overlaps: STRtree pairwise intersections over 50 m2"]
    C --> D["containment: parcel area inside cousub"]
    D --> E["coverage: union clipped to cousub over land or cousub area"]
    E --> F{"map prints?"}
    F -- "acreage per lot" --> G["area reconciliation: map-scale area vs OCR'd acreage"]
    F -- "frontage dimensions" --> H["dimension reconciliation: drawn edge vs printed feet"]
    G --> I["qa town validation_report.json"]
    H --> I
```

*Validation flow in a town `validate.py` (Windsor / Leeds / Otisfield lineage).*

## The water-excluded land convention

Towns with significant open water do not parcel it, and measure coverage against
**land** rather than the full cousub polygon. The convention, stated in the
water-heavy towns' configs and validators:

- Water comes from the authoritative TIGER **AREAWATER** mask (county-level
  `tl_2024_23<cc>_areawater` shapefile, clipped to the town).
- `cousub − AREAWATER == TIGER ALAND` holds exactly, so ALAND (baked into each
  town's `config.py` as `ALAND_M2`) is the authoritative land area.
- Land = `cousub.difference(water)` is subtracted before the fabric is assembled
  (gap-fill grows parcels but never across water), and coverage is reported as
  `coverage_pct_of_land` alongside `coverage_pct_of_cousub` for reference.

The water-heavy towns and their water fractions: **Leeds ~7.7%** (Androscoggin
Lake / rivers, 2,149.6 ac of AWATER), **Otisfield ~9.75%** (Thompson Lake +
ponds), **Livermore ~4.5%** (Androscoggin River, Bartlett & Brettuns ponds).
Livermore's validator reports coverage against **both** the full cousub and the
land-only area; Leeds/Otisfield/Temple report `coverage_pct_of_land` as the gated
number. Leeds delivers 92.7% of land (85.5% of the full cousub, the difference
being unparcelled lake).

## QA render tooling

### qa_overlay.py

`qa_overlay.py` exists in nine of the eleven town packages and comes in two
flavours:

- **Vector towns** (Pittston, Somerville, Farmingdale): render the source PDF
  page with PyMuPDF, then draw extracted parcel rings and the town line on top in
  page-point space (`qa/pittston/overlay/<sheet>.png`,
  `qa/farmingdale/overlay_<sheet>.png`). Farmingdale adds a `fabric` mode that
  draws the whole georeferenced fabric over the cousub coloured by sheet. This
  checks **extraction** — did vector drawing capture every lot?
- **Raster towns** (Leeds, Otisfield, Temple): rasterize the placed fabric in
  UTM into a grid keyed to the cousub bbox and emit
  `placed_by_sheet.png` (parcels coloured by home sheet, golden-ratio hue
  spacing) plus a `coverage.png` (covered land brown, uncovered land red, water
  cyan). Otisfield adds `placed_by_kind.png` (rural vs urban sheets). This checks
  **placement and coverage**.

Run after clip/georeference — the Leeds/Otisfield docstrings name the stage
explicitly ("Run after clip.py" / "Run after georeference.py"), and
`run_all.py` includes `qa_overlay` in its stage list for Newfield, Otisfield, and
Temple.

### Georeferencing fit renders

The georeferencing stage renders its own check images: Windsor's `georeference.py`
writes `qa/georef/global_fit.png` — the transformed Overall outline (red) vs the
cousub (green) with RMS and rotation annotated — and
`me_windsor/qa_overlay.py` produces the town-wide `all_parcels_overlay.png`
(coloured by sheet over the cousub, `qa/georef/`). Cornish's `assemble.py` writes
`qa/cornish/georef/overall_fit.png` and `placement.png`. Per-sheet vectorization
overlays land under `qa/frames/*.frame.png` and `qa/vectorize/*.poly.png`. A
multi-agent review artifact, `qa/sheet_qa_review.json`, records vision-agent
scores (1–5) of vectorized-parcels-over-plat overlays per sheet for the 17-sheet
town, with top failure themes (missed large parcels leaking into the road network,
over-segmentation, dashed boundaries).

## Area and dimension reconciliation

Reconciliation is treated as the strongest correctness signal because it is
**independent of georeferencing** — it validates vectorization plus the calibrated
scale alone. Two variants exist:

- **Acreage reconciliation** (Windsor, Pittston, Cornish, Otisfield, Livermore):
  for every parcel whose plat carries a printed acreage, compare the digitized
  *map-scale* area (`area_acres_scale`, deliberately the original scale area so
  overlap-partitioning and clipping cannot inflate it) against the OCR'd label.
  Reports median/mean ratio, median absolute % error, and counts within 10/25/50%
  to `output/<town>/area_reconciliation.csv`. Windsor's repo-level
  `qa/validation_report.json` shows median ratio 0.934 with 84.2% of lots within
  ±25%.
- **Dimension reconciliation** (Leeds, Temple): these maps print boundary frontage
  **dimensions** in feet, not acreages. Each OCR'd dimension token (100–3000 ft)
  is matched to the nearest drawn parcel edge of similar length at the fitted
  scale, and the length ratio should be ≈1.0. Leeds' report (n=455) gives median
  ratio 0.984, confirming the fitted ~524 ft/in ground scale against the title's
  1″=500′. See [Scale Calibration](../concepts/scale-calibration.md).

## Honest reporting norms

The repo treats a coverage shortfall as a finding to **report as measured**, not
to hide or fabricate away:

- **Parsonsfield** reports *two* coverage modes for the same fabric: **~35%**
  (lots only, roads/water/gaps excluded by the standing "no roads as parcels"
  requirement) and **~99%** (lots-to-centreline mode). The ~35% is explained in
  the town README as a capture limitation — the faint 1976 linework leaks gapped
  lots into the road network, so excluding roads also drops them — and its
  validation report carries coverage un-gated with an explanatory `targets` entry.
- **Cornish** leaves uncaptured, open-boundary lots as **honest gaps** rather than
  sealing them: `clip.py` merges only thin (≤250 m) boundary strips and explicitly
  does not fabricate large interior gaps into parcels, and the alternative
  grid-fit placement that would raise the coverage number by "sealing the
  uncaptured centre with a giant fabricated parcel" is rejected as less faithful.
- **Water-adjacent edges**: Livermore's `boundary_match` metric excludes
  water-adjacent perimeter from the trace score, because parcels correctly stop at
  the river/ponds rather than the political line running through them.
- Cross-sheet seam overlaps are quantified and reported, not suppressed
  (Windsor: 373 pairs / 187.9 ac recorded in the report).

The summary table of delivered containment/coverage per town lives in the
[repository README](../../README.md); per-town caveats are in each
`src/me_<town>/README.md`. For how these stages are invoked and where artifacts
land, see [Running a Town Pipeline End-to-End](run-pipeline.md) and
[Raster Digitizers](../towns/raster-digitizers.md).
