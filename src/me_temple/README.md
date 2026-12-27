# Temple, ME — Plat-Map Digitizer

Turns the Town of Temple's 13 tax-map PDFs (`R1..R9` rural + `U1, U2, U4, U6`
urban village blow-ups) into a georeferenced, topologically clean, 2026-CAMA-linked
parcel fabric anchored to Census TIGER `tl_2024_23_cousub` (GEOID `2300775980`,
Franklin County `23007`, cousubfp `75980`) and loaded into `acquire.temple_me`.

> **Accuracy caveat.** The 2005 tax-map PDFs contain pure 1-bit CCITT rasters
> (no embedded GeoPDF viewports, no vector paths, no text layer, no `/Measure`).
> Placement uses exact rigid 1:1 title-block scale jigsaw fitting of all 9 rural
> sheets to the town boundary (plus urban cutout IoU fitting into `R9`), so the
> output is suitable for visualization and parcel-level analysis, **not survey-grade**.

## Source data

* **Tax maps:** `Temple_2005-{R-001..R-009, U-001, U-002, U-004, U-006}.pdf`
  (`https://townoftemple.org/tax-maps/`; `U-003` and `U-005` do not exist).
  Prepared by **Acme Engineering & Design, Inc. (Chesterville, ME), 1976**,
  digitized by **R. Mitchell & Associates (Temple, ME)**, updated through
  **December 2005**. Checked all 13 PDFs: 0 extractable drawings, 0 text, no
  GeoPDF `/VP` or `/Measure` metadata (`R7` raw bytes only match `/VP` inside
  compressed CCITT stream; page dict `/VP` is `null`). Note: `townoftemple.org`
  is currently behind SiteGround `sg-captcha`, so the local cached 2005 PDFs
  in `data/temple/pdfs/` were reused without attempting to bypass the gate.
* **2026 assessing / tax roll:** Live **John E. O'Donnell & Associates** CAMA
  portal at `https://jeodonnell.com/cama/temple/` (HTTP 200, no anti-bot gate;
  **703/703** property assessment cards fetched to
  `data/temple/reference/jeo_cama_cards.jsonl`). Tax Year **2026**, committed
  **2026-10-08**, tax rate **0.010000** (10.00 mills), certified ratio **1.00**,
  due **2026-11-30**. Also downloaded
  `Temple-2025-Values-for-website.xlsx` (718 rows, 2025 revaluation values) for
  cross-checking.
  * 2026 CAMA totals: **$48,990,391** land + **$52,187,242** building =
    **$101,177,633** total real value; **$5,998,470** exemptions; **$95,179,163**
    net taxable value; **$949,737.77** last committed tax (**702/703** accounts
    match `net * 0.01` to the penny; sole exception is `R-06-070-A`, `$205,386`
    net / `$0.00` last committed tax); **22,656.08** taxed acres (99.65% of
    TIGER `ALAND`).
* **Maine GeoLibrary check:** Temple is absent from
  `Maine_Parcels_Organized_Towns/FeatureServer/10` (neighbors Farmington,
  Strong, Wilton, Weld, and Carthage are present).
* **Boundary & water reference:** Census TIGER `tl_2024_23_cousub` (`cousubfp
  75980`, geodesic **22,883.0 ac**; `ALAND` **22,735.3 ac**) and
  `tl_2024_23007_areawater` (**9 waterbodies, 147.6 ac**: Staples, Drury,
  Varnum, Jessie, Grants, Mud, Holman, Ballard, plus one unnamed 1.5 ac pond).

## Key 2026-12-27 upgrades

1. **Replaced 3x3 bbox-third cuts with exact rigid 1:1 jigsaw mosaic (`solve_mosaic.py`).**
   Earlier documentation assumed the 1"=800' sheets overlapped heavily because
   giant `edge_touch` page-margin basins were counted (~11,700 ac each).
   Filtering only true page margins (`edge_touch` and `area > 500 ac` or span
   `> 70%`) keeps real edge-touching lots (`R6-2`, `R6-78`, `R6-84`) and reveals
   that `R1..R9` form a disjoint 9-piece jigsaw totaling ~22,757 ac (with `R2`
   Lot 11 restored) at exact 1:1 title-block scale (each outer edge matches
   TIGER to `< 0.6%`). Independent per-sheet optimization converged tightly to
   `theta ≈ 20.7°–22.2°` (`theta0 = 21.5°`, `scale = 1.0000`), achieving
   **98.84% exact pre-fill coverage**, **85.1 ac outside**, and **66.8 ac
   pre-clip overlap**.
2. **Merged all 4 urban village sheets (`U1, U2, U4, U6`) into `R9` (`place_urban.py`).**
   Matched each urban silhouette directly into its verified `R9` placeholder
   cutout basins at true 1:1 scale (1"=200' for `U1/U2/U4`, 1"=100' for `U6`,
   handling `U2`'s `-21.70°` page rotation):
   * `U1`: IoU **0.9061**, `Δθ = +0.10°` (40 parcels, 94.6 ac)
   * `U2`: IoU **0.9732**, `Δθ = -21.70°` (11 parcels, 41.9 ac)
   * `U4`: IoU **0.9096**, `Δθ = -0.25°` (20 parcels, 49.8 ac)
   * `U6`: IoU **0.9426**, `Δθ = -0.50°` (16 parcels, 28.5 ac)
3. **Fixed `geo_utils.load_water_utm()`.** Previously loaded only
   `features[0]` (the unnamed 1.5 ac pond); now unions all 9 waterbodies
   (**147.6 ac**).
4. **Restored `R2` Lot 11 (~496 ac).** Recovered from `R2`'s interior silhouette
   hole after the watershed container filter dropped it.
5. **Fixed post-difference hole-filling overlap bug & switched export to 8 decimals.**
   Prevented `_strip_hole_slivers()` from closing `< 2,000 m²` nested child
   parcel holes, and added a final UTM zero-overlap pass plus `ndigits=8`
   GeoJSONL export -> **0 overlaps > 1 m²** in both Shapely UTM and PostGIS
   `::geography`.
6. **Added per-parcel `glm-ocr` labeling (`ocr_glm_labels.py`) & 2026 CAMA join
   (`join_and_load.py`).** Masked per-parcel crops from the pristine sheet
   rasters (3 concurrent workers, cached in `data/temple/work/glm_ocr_cache.json`),
   parsed with hallucination / colon-dimension / cross-sheet `"Total of"`
   self-reference filters, and linked to the 703 2026 CAMA accounts (3-tier:
   `exact_glm` -> truncated-suffix/unique-acreage -> area-guarded `exact_tess`),
   attaching sub-accounts (including all 82 `R-02-002-*` sub-accounts totaling
   5,375 ac / $3.15M) into `secondary_accounts` JSONB. Owners come strictly from
   CAMA and pass a title-block boilerplate scrubber (`0` scrubbed).

## Results (`acquire.temple_me` & `qa/temple/validation_report.json`)

| Metric | Value |
|---|---|
| Parcels loaded (`acquire.temple_me`) | **879** (`id integer primary key`, unique `parcelid`) |
| Invalid / empty / bad SRID geometries | **0 / 0 / 0** (`MultiPolygon, 4326`) |
| Overlapping pairs > 1 m² (Shapely & PostGIS) | **0 / 0.0 m²** |
| Empty non-water hole slivers (< 2,000 m²) | **2** |
| Total geodesic area (PostGIS & GeoJSONL) | **22,702.8 ac** (**99.86%** of `ALAND` 22,735.3 ac) |
| Containment inside TIGER cousub | **100.0%** |
| Coverage of land | **99.86%** (99.21% of full cousub incl. ponds) |
| Area check (digitized / CAMA effective ac) | median **0.941** (n=368; 52.4% within ±25%) |
| Tax year | **2026** (committed `2026-10-08`, rate 10.00 mills) |
| Linked accounts (incl. `secondary_accounts`) | **562 / 703** (**79.9%**: 397 primary + 165 secondary; 73 split pieces share owner) |
| Linked total real value | **$77,567,217 / $101,177,633** (**76.7%**) |
| Rows with owner (`acquire.temple_me`) | **470 / 879** (**53.5%**) |

Notes on remaining unmatched CAMA accounts (141): includes utility account
`R-01-000` (`CENTRAL MAINE POWER`, $1,674,703, 0 ac, non-parcel), cross-sheet
`$0` pointer records, and post-2005 splits/subdivisions not drawn on the 2005
tax maps (especially small pondfront lots on `R8` and `R6`).

## Pipeline scripts

* `fetch_cama.py` — downloads and parses all 703 2026 CAMA cards from `jeodonnell.com/cama/temple/`
* `solve_mosaic.py` — rigid 1:1 9-sheet jigsaw placement (`fit_mosaic.json`, `qa/temple/mosaic_fit.png`)
* `place_urban.py` — snaps `U1, U2, U4, U6` into `R9`'s cutout holes (`fit_urban.json`, `qa/temple/urban_in_r9.png`)
* `clip.py` — assembles all 13 sheets, restores `R2` Lot 11, excludes all 9 ponds, snaps topology
* `ocr_glm_labels.py` — runs local `glm-ocr` (<= 3 workers, cached) on masked per-parcel crops
* `join_and_load.py` — links parcels to 2026 CAMA, enforces 0-overlap UTM polish, writes `qa/temple/final_parcels_vs_tiger.png` + `qa/temple/validation_report.json`, loads `acquire.temple_me`
* `qa_overlay.py` — `PathPatch` renders of `placed_by_map.png` and `coverage.png`

QA artifacts: `qa/temple/final_parcels_vs_tiger.png`, `qa/temple/mosaic_fit.png`,
`qa/temple/urban_in_r9.png`, `qa/temple/placed_by_map.png`,
`qa/temple/coverage.png`, `qa/temple/validation_report.json`.
