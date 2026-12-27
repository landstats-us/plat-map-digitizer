# Shirley, Maine — Tax-Map Digitizer (`me_shirley`)

Digitizes all **11 scanned James W. Sewall Company tax-map sheets** (dated Apr 01, 2007; Maps `1`–`4` base quadrants at `1"=1000'±`, Maps `5`–`9` rural/corridor insets at `1"=500'±`, Maps `10`–`11` village details at `1"=100'±`) for the **Town of Shirley** (Piscataquis County, FIPS `23021`, cousub `2302168140`), reconciles them against the **2025 Real Estate Tax Commitment Book** (TRIO / ActiveReports 11, mil rate `12.800`, committed Sep 2, 2025), enforces strict zero-overlap topology, and loads **`acquire.shirley_me`**.

## Sources

- **Official website:** <https://shirleymaine.org/>
- **Taxes / Maps page:** <https://shirleymaine.org/taxes/>
- **Tax maps (11 single-page Canon-scanned PDFs, 2550×3300 JPEG at 300 dpi, plus combined PDF):**
  - Combined: <https://shirleymaine.org/wp-content/uploads/2023/09/Tax-Maps-Combined.pdf>
  - Individual: `https://shirleymaine.org/wp-content/uploads/2023/09/Tax-Map-{1..11}.pdf`
  - Note: Map `2` is rotated 90° CCW; all other sheets are rotated 90° CW.
- **2025 Real Estate Tax Commitment Book (73-page TRIO PDF, mil rate `12.800`):**
  <https://shirleymaine.org/wp-content/uploads/2025/09/CommitmentBook-2025.pdf>
  - **398 unique accounts** (`0` page mismatches, exact penny reconciliation: land `$23,596,900`, building `$24,141,500`, exempt `$2,076,400`, total **`$45,662,000`**, tax **`$584,473.60`**; total assessed acres `31,137.23 ac`).
- **Reference boundary & control (`graybase` Postgres):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302168140'`, `34,650.15 ac`)
  - `tiger_data.me_edges` (`313` road + `616` hydro edges)
- **Statewide GIS check:** `Maine_Parcels_Organized_Towns` FeatureServer layer `10` returns `0` features for Shirley. `maineassessment.com/shirley` returns HTTP `404`.

## Pipeline

1. **`parse_tax_roll.py`:** Parses and penny-reconciles all 73 pages of the 2025 Commitment Book, extracting situs-embedded map-lot codes for 8 of the 9 accounts lacking a standalone map-lot column (leaving 1 unmapped account: `#452`, `CONFLUENCE PROPERTY MANAGEMENT, LLC`, `2.5 ac`, `$38,400`), and parsing multi-lot codes (`05-001 & 2`, `09-017-01 & 02`, `11-011 & 12`, `02-014 & 015`, `09-017-05 & 04`).
2. **Image extraction & deskew (`data/shirley/work/deskewed/`):** Raw 2550×3300 JPEGs extracted losslessly, rotated upright (Map `2` +90°, others −90°), and deskewed by horizontal/vertical frame projection (`-0.12°` to `+4.45°`).
3. **`vectorize.py`:** Thresholds faint Canon lines (`roi < 240`), pre-closes 3×3 breaks, drops isolated text glyphs, bridges collinear dashes and match lines via `cKDTree`, seals with 5×5 close + 3×3 dilate, and extracts polygons excluding title/legend/background.
4. **`georeference.py`:** Visual GCP similarity fits anchored to exact TIGER town-boundary corners and road intersections (`West Rd × North Rd`, `West Rd × South St`, `West Rd × Lower/Upper Shirley Corner Rd`, `Greenville Rd × Moosehead Lake Rd`, `North Rd × T3R5`, `Greenville Rd × Monson`), followed by chamfer refinement in `EPSG:26919` (`med = 9.55–19.1 m`). Map `9` is aligned directly to the Greenville notch & `M4` Greenville Rd (`in_town_frac = 0.9998`, `0.1592 px/ft`, `theta = +9.8°`).
5. **`ocr_labels.py` + `label_overrides.json`:** First-pass local `glm-ocr` (`<= 4` workers) on masked parcel crops, followed by visual audit across all 11 cropped label QA sheets (`qa/shirley/labels/crop_1..11.png`) and acreage cross-checks. Cleared bogus single-digit OCR `"1"` hits, dropped non-parcel road/R/W/pond/X'd-out-lot blobs, and added base-tract polygons (`add_polys`) for Shirley's 3 large timberlands (`04-002`, `03-003`, `03-004`).
6. **`clip_merge.py`:** Enforces priority **Maps `10`–`11` > Maps `5`–`9` > Maps `1`–`4`**, progressive difference subtraction, interior-hole sliver removal (`< 50 m²`), multi-part dissolve per `(map, lot)`, post-WGS84-snap strict zero-overlap enforcement, and `secondary_accounts` JSONB rollup.
7. **`validate.py` & `load_db.py`:** Produces `qa/shirley/validation_report.json` + `qa/shirley/final_parcels_vs_tiger.png` and loads `acquire.shirley_me` (`id integer primary key`, `EPSG:4326` `MultiPolygon`).

## Validation summary (`qa/shirley/validation_report.json`)

| Metric | Value |
|---|---|
| Final parcel features | **259** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.00 m²`) |
| Interior hole slivers (`< 50 m²`) | **0** |
| Total digitized area | **34,651.63 ac / 34,650.15 ac TIGER (100.00%)** |
| Containment (`2302168140`) | **99.9956%** |
| Labeled parcels | **196 / 259 (75.7%)** |
| Linked parcels | **190 / 259 (190 exact)** |
| Linked 2025 roll accounts | **189 / 398 (47.49%)** |
| Linked 2025 roll assessed value | **$27,832,000 / $45,662,000 (60.95%)** |
| Area ratio (`calcacres / taxacres`, `n=189`) | **median = 0.873**, p10 = `0.518`, p90 = `1.879`, `43.4%` within ±25% |
| Postgres table | **`acquire.shirley_me`** (`259` rows, `EPSG:4326` `MultiPolygon`, `id integer primary key`) |

### By map

| Map | Parcels | Area (ac) | Linked Parcels | Roll Accounts |
|---:|---:|---:|---:|---:|
| `2` | 6 | 243.99 | 6 | 22 |
| `3` | 6 | 23,455.35 | 6 | 10 |
| `4` | 2 | 8,460.47 | 2 | 2 |
| `5` | 52 | 741.70 | 33 | 60 |
| `6` | 62 | 605.95 | 35 | 93 |
| `7` | 40 | 715.13 | 31 | 81 |
| `8` | 3 | 43.79 | 3 | 5 |
| `9` | 51 | 345.74 | 42 | 72 |
| `10` | 23 | 20.92 | 20 | 23 |
| `11` | 14 | 18.58 | 12 | 18 |

## Known caveats / second-pass opportunities

- **18-year vintage gap (Apr 2007 scans vs Sep 2025 roll):** Post-2007 subdivisions (e.g., `01-004-5..12` = `916 ac` on West Bog Rd, `05-023-*`, `06-001*`, `07-014-*`, `09-019-*`) and unsealed faint-line rural rectangles (`02-008` `490 ac`, `02-009` `317 ac`, `05-016` `331 ac`, `06-001` `257.9 ac`, `06-024` `75 ac`, `07-33A` `163.1 ac`) remain unsplit inside the base tracts (`03-004` calc `17,774 ac` vs `11,200 ac` roll; `04-002` calc `8,474 ac` vs `7,588 ac`; `03-003` calc `4,248 ac` vs `4,330 ac`).
- **Base-tract fill includes waterbodies & public road ROWs:** Because `03-004` fills the residual town geometry not covered by higher-priority Maps `5`–`11` and vectorized `Map 2`–`4` parcels, total digitized area matches TIGER (`34,651.6 ac` vs `34,650.2 ac`) rather than taxable roll acreage (`31,137.2 ac`).
- **Merged / unsealed lots on Map `9` & `11`:** e.g., `9-19-16` currently combines faint-divider strips `19-13..19-18` (`59.8 ac`), and `07-014-01` (`$960,700`, Central Maine Power transmission corridor) is unmapped as a standalone polygon.
- **Exempt / unmapped:** `10-24` (Cemetery), `11-3` (exempt/unassessed), and account `#452` (`CONFLUENCE PROPERTY MANAGEMENT, LLC`, no map-lot code on roll).
- **19 `missing_acres` / `-ON` leased sub-accounts** (`02-007A-ON`, `02-008A-ON`, `03-003A-ON`, `03-003B-ON`, etc.).
