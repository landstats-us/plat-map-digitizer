# Garland, Maine (`me_garland`)

Digitizer for the **Town of Garland, Maine** (Penobscot County,
`county_geoid=23019`, TIGER cousub `2301927190`), **LatLong Logic LLC / Sewall**
300 DPI digital-export RGB raster tax maps (`town_map_1.pdf`–`town_map_13.pdf`
+ `town_map_legend.pdf`, assessment date April 1, 2025, printed March 11, 2026),
linked to the **2025 Real Estate Tax Commitment Book** (printed July 10, 2025).

## Sources

- Tax Maps page: `https://www.garlandmaine.net/taxassessor` (hosted via Munibit /
  `app.membershipware.com/api/public/mwjsResources`; raw PDFs fetched from
  `viewBlob` without `rf=t`):
  - `town_map_legend.pdf`: town-wide 13-sheet index map (`11"×17"`, 300 DPI)
  - `town_map_1.pdf`–`town_map_12.pdf`: main 3×4 grid (`~1" = 1,111'`,
    `0.2705–0.274 px/ft`, `3300×5100` rotated 270° → `5100×3300` landscape)
  - `town_map_13.pdf`: Garland village inset (`~1" = 400'`, `0.711–0.733 px/ft`)
- Assessing portal: `https://www.maineassessment.com/garland`
  - **Used:** `2025 Real Estate Tax Commitment Book A-Z` (174 pp, selectable text,
    mil rate `14.200`, matches the April 1, 2025 map assessment date):
    `https://www.maineassessment.com/_files/ugd/85f57f_1f608222301d4ae0bf028969d03b175c.pdf`
  - Note: The `2026 Real Estate Commitment Book A-Z` (45 MB, 174 pp,
    `Microsoft: Print To PDF`) is curve-only with no embedded text layer.
- Reference layers: `public.scratch_me_cousub` (`2301927190`, `24,281.03 ac`),
  `tiger_data.me_edges` (480 roads), `tiger_data.me_faces` (12 water polygons).

## Key findings & pipeline design

1. **Two-stage Chamfer georeferencing (`georef.py`).**
   `town_map_legend.pdf` is rotated 90° CCW to north-up (`legend_north.png`),
   extracts all 13 bold-bordered `Map index boundary` polygons, and fits a
   6-DOF affine transform to TIGER `2301927190` + 480 roads + water bodies:
   **`IoU = 0.99524`**, `theta = -10.694°`, `road_med = 7.09 m`,
   `bdy_med = 0.0 m`, `legend_ac = 24,206.0 ac` vs `24,261.7 ac` TIGER UTM.
   Each individual sheet (`1–13`) is locked onto the georeferenced index
   linework with **`0.0–3.8 m` median error** (`p90 = 7.6–18.6 m`).
2. **Pure RGB color separation (`vectorize.py`).**
   Garland's LatLong Logic renders cleanly separate into 3 channels:
   - **Deep blue** (`b - r > 28, b - g > 6`): property lines & pond shorelines
   - **Black / dark gray** (`gray < 200, sat < 60`): road casings & blend pixels
   - **Red** (`r - b > 22, r - g > 18`): isolated lot labels (excluded from walls!)
   Closing at `5×5` seals knockout gaps between blue parcel lines and black road
   casings. On `map_13`, the full map frame is vectorized (excluding neighbor
   `P/O` lots in `clip_merge.py`) to retain `13-1`, `13-2`, `13-2-1`, `13-2-2`,
   and `13-3` south of Garland Pond.
3. **Red-channel isolated OCR (`ocr_labels.py`, capped at `<= 4` workers).**
   Lot labels are cropped strictly from the **red channel** (rendered black on
   white with zero line, dimension, or acreage clutter) and read by local
   `glm-ocr`, falling back to grayscale only for black `P/O` labels. Raw `[RED]`
   tokens preserve `P/O` flags and resolve faint-hyphen drops (`351` → `35-1`,
   `54.2` → `54-2`, `25 2` → `25-2`, etc.) only when uniquely supported by the
   sheet's tax-roll lot set and acreage check.
4. **Visual QA overrides (`data/garland/work/qa_overrides.json`).**
   Contact-sheet inspection (`final_audit_1.png`, `final_audit_2.png`) verified
   59 non-parcel drops (Garland Pond, `KOLM LANE`, road strips, dimension
   loops), 34 label/continuation fixes (vertical/diagonal labels, `p/o` splits,
   `1:307` `1-5`, `1:314` `1-65`, `8:74` `8-27-1`, `12:82` `12-12`, `12:53`
   `12-21`, `11:103` `11-18-2`), and 10 unsplit/building-only `secondary_accounts`
   attachments (`1-25-2`, `2-27-1`, `2-33-2`, `4-10-2`, `5-11-0-1`, `6-11-6`,
   `8-12-0-1`, `10-2-0-1`, `12-14-3`, `12-21-6`).
5. **Dissolve, interior-hole sliver guard, and WGS84 zero-overlap (`clip_merge.py`).**
   Dissolves **37** multi-part / cross-sheet lots, strips **47** non-parcel
   interior-hole slivers (`area < 200 m²` or `compact < 0.25`), and enforces
   WGS84 7-dp precision difference yielding **0 overlaps (`max = 0.00 m²`)**.

## 2025 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact penny-for-penny match against PDF `Final Totals`:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 977 (969 w/ map-lot, 8 lease/utility) | 977 (968 distinct lots) | Exact |
| Land | $31,984,260 | $31,984,260 | Exact |
| Building | $65,668,390 | $65,668,390 | Exact |
| Exempt | $8,678,250 | $8,678,250 | Exact |
| Assessment | $88,974,400 | $88,974,400 | Exact |
| Tax | $1,263,436.46 | $1,263,436.46 | Exact |

*(Normalized typo `002--43-003` → `2-43-3` via collapsed hyphens. Duplicate key
`6-25-1` has 2 accounts in the book.)*

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **1,107** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Total area | **22,608.76 ac** (`93.11%` of 24,281.03 ac TIGER town; ponds & roads excluded) |
| TIGER 2024 containment | **99.9171%** |
| With lot label | **1,002 / 1,107 (90.5%)** |
| Tax-roll linked parcels | **936 / 1,107** (`936` exact, `0` loose) |
| Distinct lots linked | **936 / 968 (96.69%)** primary / **944 / 968 (97.52%)** incl. secondary |
| Accounts linked | **945 / 969 (97.52%)** mapped / **945 / 977** total |
| Parcel value linked | **$85,203,980 / $88,685,670 (96.07%)** (`$84,488,270` primary) |
| Total book value linked | **$85,203,980 / $88,974,400 (95.76%)** |
| Tax linked | **$1,209,896.49 / $1,259,336.50 (96.07%)** (`$1,263,436.46` total book) |
| Area ratio (`calc_ac / book_ac`, n=936) | **med = 0.898**, p10 = 0.647, p90 = 1.062 (`79.3%` within ±25%) |

### By sheet

| Sheet | Parcels | Area (ac) | Lots Linked (incl. secondary) |
|---|---:|---:|---:|
| Map 1 | 176 | 2,230.1 | 169 / 173 (97.7%) |
| Map 2 | 102 | 1,632.1 | 93 / 95 (97.9%) |
| Map 3 | 114 | 2,084.0 | 110 / 110 (100.0%) |
| Map 4 | 90 | 1,845.1 | 76 / 82 (92.7%) |
| Map 5 | 35 | 1,219.4 | 34 / 36 (94.4%) |
| Map 6 | 102 | 1,896.5 | 83 / 83 (100.0%) |
| Map 7 | 57 | 1,670.0 | 46 / 47 (97.9%) |
| Map 8 | 94 | 2,444.6 | 77 / 77 (100.0%) |
| Map 9 | 91 | 2,100.3 | 56 / 57 (98.2%) |
| Map 10 | 80 | 2,013.8 | 72 / 74 (97.3%) |
| Map 11 | 44 | 1,362.2 | 35 / 37 (94.6%) |
| Map 12 | 55 | 1,906.9 | 38 / 39 (97.4%) |
| Map 13 | 67 | 203.8 | 55 / 58 (94.8%) |

## Caveats & unlinked accounts

- **24 unlinked mapped accounts** (`$3.48M` total, of which **`$2.11M` (60.6%) is
  2 town-wide electric utilities**: `acct=775` `VERSANT POWER` `$1,796,200` and
  `acct=776` `Central Maine Power Co.` `$316,200`). Remaining 22 small/merged
  lots (`1-3-1`, `1-6`, `1-33-10`, `1-35-15`, `2-19`, `2-43-3`, `4-1`, `4-6-2`,
  `4-34-1`, `4-38-1`, `4-41-1`, `4-43-3`, `5-8`, `5-11-1`, `7-25-8`, `9-21-6`,
  `10-6`, `10-15`, `11-3-1-1`, `11-10-1`, `12-21-4`, `13-47-1-A`) can be
  split/attached in a follow-up micro-pass.
- **8 unmapped accounts without map-lot** (`$288,730`): 7 leased-land / mobile
  home accounts (`LEASE` lines) + `acct=958` Northern New England Telephone.
- **Tax-exempt / absent parcels (~3,700 ac, primarily Maps 9 & 12):** Large
  cleanly-digitized parcels (`9-11` 581 ac, `9-14` 319 ac, `9-15` 205 ac,
  `12-27` 195 ac, `12-26` 174 ac, `12-7` 163 ac, `12-25` 160 ac, `12-28-1`
  155 ac, `12-24` 105 ac, `7-7` 175 ac, `6-18` 97 ac, etc.) do not appear in
  the 2025 or 2023 *taxable* real-estate commitment books (Garland's commitment
  book has 0 occurrences of `Town of Garland` / `State of Maine` / `Inland`).
- **2026 Commitment Book:** `garland_2026_re_commitment.pdf` is a curve-only
  print-to-PDF with no text layer; `2025` matches the April 1, 2025 map date.

## Outputs

- `output/garland/parcels.geojsonl` — merged 1,107-feature newline-delimited GeoJSON
- `output/garland/sheets/map_{1..13}.geojsonl` — per-sheet GeoJSONLs
- `qa/garland/validation_report.json` — machine-readable validation metrics
- `qa/garland/georef_sheets_vs_tiger.png` — 13-sheet index + sheet frames vs TIGER 2024
- `qa/garland/final_parcels_vs_tiger.png` — final 1,107 parcels vs TIGER 2024
- Postgres table: **`acquire.garland_me`** (`1,107` rows, `EPSG:4326` `MultiPolygon`, GiST + attribute indexes)

## Direct Gemini Vision Re-Digitization (2026-12-27)

All 13 sheets (`1`–`13`) were re-digitized directly from `raw.png` via Gemini vision
(`src/me_garland/prep_direct.py`, `direct_helper.py`, `assemble_direct.py`) to
eliminate jagged raster-watershed edges and clipped parcels (including repairing
`2-47-1`'s missing north L-arm, `10-21`'s southern triangle to Dover Rd, the
`6-25-2` roll typo on account `1194`, own-sheet sub-lot prefix handling for
`3-1`/`5-1`/`5-2`/`11-1`, and `-0-1` sub-account nesting on `8-12`, `10-2`, `5-11`).
Sheet `2` uses `parcels_raw.json` (avoiding 10-px snap slivers); unlabeled
neighbor-edge polygons on rural sheets `1`–`12` are clipped to `sheet_polys.json`
(`+0.5 m` buffer).

| Metric | Previous (automated) | Direct Gemini Vision |
|---|---:|---:|
| Features / polygons | 1,107 | **1,049** (after `ADJ_SHEETS` P/O guard) |
| Vertices / polygon | 40.1 | **12.3** live (avg `st_npoints` on `publish.parcel_layer`) |
| Invalid geometries | 0 | **0** |
| Parcel acres | 22,608.8 ac | **23,653.1 ac** (`23,709.5 ac` live incl. 2 border rows; 8 Bangor orphans removed) |
| Unclipped TIGER containment | — | **99.763%** |
| E911 inside / ≤ 15 m | — | **95.91% / 99.55%** |
| Mapped roll accounts linked | 945 / 969 (97.52%) | **965 / 969 (99.59%)** (`965/967 = 99.79%` non-utility) |
| Non-utility assessed value | — | **$86.56M / $86.57M (99.98%)** (`97.60%` incl. 2 utilities) |
| Area ratio median (`calc / book`) | 0.898 (79.3% ±25%) | **0.9882 (82.64% ±25%)** |
| Live `publish.parcel_cousub_coverage` `w_cov` | 60.56 | **63.75 (+3.19)** (`1,051` rows, `0` owned missing `ownertype`, `max_bbox_ac = 894.1`) |

Only 4 mapped accounts remain unlinked: town-wide utilities `13-99-99-98` (VERSANT
POWER, `$1.80M`) and `13-99-99-97` (CMP, `$316K`), plus `2-43-3` (`9.6 ac`, `$9,600`,
behind `2-43`) and `1-33-10` (`30.0 ac`, `$6,380`, undrawn on Map 1).

## Running

```bash
python3 src/me_garland/parse_tax_roll.py   # Parse & reconcile 2025 commitment book
python3 src/me_garland/prep_direct.py      # Prepare E911/water/gridded sheet PNGs
python3 src/me_garland/assemble_direct.py  # Assemble 13 sheets, clip/dissolve, join roll
python3 src/me_garland/load_db.py          # Load acquire.garland_me
```
