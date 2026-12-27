# Chester, Maine (`me_chester`)

Digitizer for the **Town of Chester, Maine** (Penobscot County, TIGER cousub
`2301912525`, ~29,335.3 ac) 2026 tax maps (`INDEX.pdf` + `MAP_1.pdf` through
`MAP_16.pdf`, CAI Technologies 2021 plot with assessor handwritten updates
scanned July 2026), linked to the **2026 Valuation Book** (`ValuationBook.PDF`,
dated `06-26-2026`, 81 pages).

## Sources

- Tax Maps page: `http://hamlinassociatesinc.com/Chester/ListFilesvb.aspx`
- Maps: `INDEX.pdf` (`1"=2,400'`, 10800×7248 1-bit CCITTFaxDecode) + `MAP_1.pdf`..`MAP_4.pdf` (`1"=600'`, `2.000 ft/px`) + `MAP_5.pdf`..`MAP_16.pdf` (`1"=400'`, `1.333 ft/px`)
- Valuation Book: `http://hamlinassociatesinc.com/Chester/Docs/ValuationBook.PDF`
  (Microsoft Access "Maine Tax Book", 542 accounts: 511 real estate on Maps 1–16 + 31 personal property on Map 17; `0` real estate parcels on Map 15)

## Pipeline design

1. **`parse_tax_roll.py`** — parses all 542 accounts from `ValuationBook.PDF` and reconciles exact dollar-for-dollar, penny-for-penny against Page 80 Grand Totals (land `$124,473,705`, building `$54,864,400`, total `$179,338,105`, exempt `$12,065,730`, net `$167,272,375`, personal prop `$2,780,240`, personal tax `$27,246.34`, grand total tax `$1,666,515.59` — all `diff = 0 / 0.00`).
2. **`georef_index.py`** — inverse-Chamfer registration of `INDEX.pdf` (thick sheet boxes masked out) to Chester's TIGER 2024 boundary + roads (`EPSG:26919`), yielding exact `2.4384 m/px` (`8.000 ft/px`, `1"=2,400'`), `theta = 0.090°`, boundary median residual **`0.0 m`** (p75 `4.3 m`, p90 `25.0 m`), road median residual **`14.6 m`**.
3. **`georef_sheets.py`** — detects all 16 non-overlapping rectangular sheet neatlines on `INDEX.pdf` and registers every `MAP_1..MAP_16` scan directly to `INDEX.pdf` via multi-scale angle+scale `TM_CCOEFF_NORMED` (`0.588–0.845` correlation across all 16 sheets, `aniso = 1.0000`, deskewing `-0.41°` to `+0.25°` scanner rotation).
4. **`vectorize.py`** — 2× `INTER_AREA` downsample suppresses light tree-growth stipple, detects dense Penobscot River / Medunkeunk Stream stipple fills as water walls, preserves printed + hand-drawn lines, bridges dashed lines, and filters adjacent-sheet stippled masks (`stipple_p40 >= 0.035`). Parallelized across 8 workers (~8s for all 16 sheets).
5. **Visual labeling & surgical fixes** — all active white polygons visually read and verified against `tax_roll_2026.json` (`map_{7,8,9,11,12,13,14,16}.labels.json`). Note: local `glm-ocr` was tested first but echoed its prompt example `"24-1"` on handwritten cursive, so high-res labeled quadrant overlays were read directly for accuracy. `sheet_fixes/build_easy_sheets.py` builds Maps `1, 2, 3, 4, 5, 6, 10, 15` using `cv2.medianBlur(3)` stipple-immune extraction (recovering `4-1..4-15`, `M3 L1` = `3-1`, power-line strips `6-1-1`/`6-2-1`/`10-3`). `sheet_fixes/patch_merged_and_missing.py` splits 20+ merged lots and recovers stippled active lots (`9-51`, `9-52`, `13-24`) plus cross-sheet continuations (`M6 L1/L2`, `M12 L58`, `M10 L1/L5`, `M14 L15/L22/L26`, `M3 L4`, `M7 L30/L42`, `M9 L2/L10`).
6. **`clip_merge.py`** — clips to TIGER 2024 Chester boundary, enforces strict zero-overlap in UTM + post-dissolve WGS84 `grid_size=1e-7`, dissolves multi-part lots across sheet seams, strips non-parcel interior holes (`<= 1.0 ac`, 411 removed), rolls `-97`/`-98`/`-99` sub-accounts (mobile homes/leased buildings/utility sub-accounts) into `secondary_accounts` JSONB, writes `output/chester/parcels.geojsonl` + `output/chester/sheets/map_*.geojsonl` + `qa/chester/final_parcels_vs_tiger.png`.
7. **`validate.py`** & **`load_db.py`** — writes `qa/chester/validation_report.json` and loads `acquire.chester_me` (`id integer primary key`, GiST + attribute indexes).

## Validation results

| Metric | Value |
|---|---|
| Final parcel features | **487** (0 duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Total digitized area | **27,763.47 ac** (`94.64%` of 29,335.25 ac TIGER; `98.7%` of 28,130.6 ac Valuation Book) |
| TIGER containment | **100.0000%** |
| With lot label | **486 / 487 (99.8%)** |
| Tax-roll linked parcels | **473 / 487** (all exact matches; 0 loose) |
| RE accounts linked | **489 / 511 (95.69%)** (excludes 31 Map 17 personal property accounts) |
| RE value linked | **$177,011,045 / $179,336,005 (98.70%)** |
| RE tax linked | **$1,620,196.10 / $1,639,248.67 (98.84%)** |
| Area ratio (`calcacres / taxacres`, n=467) | **med = 0.897**, p10 = 0.390, p90 = 1.404 (`55.2%` within ±25%) |

### Remaining unlinked RE accounts (22 / 511, 1.30% of value)

- Utility/railroad corridors & off-sheet strips: `3-2` (Eastern Main Railroad, 40 ac), `6-1-2` (MEPCO, 39.8 ac), `12-84` (MEPCO, clipped off W edge of Map 12), `14-23-1`, `14-35-1`, `14-35-2` (Evergreen Gen Lead).
- Probable alias / unmapped on 2021 scan: `13-14-1` (duplicate owner+ac of `13-18`), `9-14-1`, `8-99`, `10-5-1` (3.0 ac).
- Small dense roadfront lots swallowed by handwriting/merged boxes: `7-12`, `7-13`, `11-12`, `12-11`, `12-28`, `12-35`, `12-41`, `12-42`, `12-49`, `12-51`, `12-63`, `14-18`.

## Outputs

- `output/chester/parcels.geojsonl` — merged GeoJSONL
- `output/chester/sheets/map_*.geojsonl` — per-sheet GeoJSONLs
- `qa/chester/validation_report.json` — machine-readable validation metrics
- `qa/chester/index_georef_check.png`, `qa/chester/sheet_georef_mosaic.png`, `qa/chester/final_parcels_vs_tiger.png`
- Postgres table: **`acquire.chester_me`** (`id integer primary key`, `EPSG:4326` `MultiPolygon`)
