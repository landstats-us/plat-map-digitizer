# Passadumkeag, Maine (`me_passadumkeag`)

Digitizer for the **Town of Passadumkeag, Maine** (Penobscot County, TIGER
cousub `2301957045`), built from the town's official 9-sheet James W. Sewall
Company tax map series (1975 base, republished as the updated 2024 tax map PDFs)
and linked to the **2025 Real Estate Tax Commitment Report** (`358` real estate
accounts + `6` personal property accounts).

## Sources

- Official Town Website: `https://www.townofpassadumkeag.org/`
- Tax Maps page: `https://www.townofpassadumkeag.org/tax-info/tax-maps`
  - `Cover Pdf` (`cover.pdf`): 1975 property map index
  - `Map 01`–`Map 08` (`1" = 500'`): 4×2 grid covering the full town (`~9150×7160 px` pure grayscale binary scans embedded inside 17"×11" PDF wrappers; raw embedded images extracted losslessly via PyMuPDF to preserve exact square pixels)
  - `Map 09` (`1" = 100'`): Passadumkeag Village Detail (subset of Map 3, `9120×7146 px`, `2.971 px/ft`)
- Tax Commitments page: `https://www.townofpassadumkeag.org/tax-info/tax-commitments`
  - `2025 Commitment Report Pdf` (`commitment_2025.pdf`, 51 pages, born-digital rotated table)
  - (Also archived: `commitment_2024.pdf`)

## Pipeline overview

1. **`parse_tax_roll.py`** — Extracts all words using PyMuPDF visual coordinates
   (`page.rotation_matrix`), fixes PDF ligature glyphs (`Ɵ=ti`, `Ʃ=tt`, `ﬀ=ff`,
   `ﬁ=fi`, `ƫ=tti`, `ƞ=tf`), handles wrapped rows (`Map01Lot16A- / 01, 02`), and
   parses all `364` accounts (`358` real estate, `6` personal property; `0`
   internal `L + B - Exempt != Taxable` errors). Building value matches the
   printed PDF `TOTALS` line to `$0.00` (`$17,901,598.49`); the PDF `TOTALS`
   footer excludes the `15` fully-exempt accounts (`sum = $2,624,985.00`,
   exact difference `$5,751,626.00 - $2,624,985.00 = $3,126,641.00`).
2. **`georef.py`** — Fits rigid 2D similarity transforms (`scale`, `theta`, `tx`,
   `ty` — zero shear/warp) from raw binary pixels to `EPSG:26919` (NAD83 / UTM
   zone 19N):
   - Maps `1–8` (`1" = 500'`): explicit-simplex Nelder-Mead truncated-L1 Chamfer
     alignment against TIGER `2301957045` town boundary + key TIGER roads
     (`US Hwy 2`, `Main Rd`, `Caribou Rd`, `Goulds Ridge Rd`, `St John Rd`,
     `Pleasant St`, `Union St`, `Pine St`, `Oak St`).
     - Road median residuals: `1.95 m` (Map 3), `1.96 m` (Map 2), `2.80 m`
       (Map 5), `3.88 m` (Map 6), `3.91 m` (Map 1), `13.47 m` (Map 4).
     - Boundary median residuals: `0.0 m` (Map 8), `2.0 m` (Map 7), `5.6 m`
       (Map 3), `5.7 m` (Map 1), `5.8 m` (Map 4), `7.6 m` (Map 5), `7.8 m`
       (Map 2), `11.6 m` (Map 6).
   - Map `9` (`1" = 100'`): 8 exact TIGER street-intersection GCPs (`rms = 3.67 m`,
     `max = 7.01 m`, `m/px = 0.10259` = `2.971 px/ft`, `1" = 101.0 ft`).
3. **`vectorize.py`** — Strips extreme outer margins (preserving all town lines
   and parcel walls), applies verified `MANUAL_BRIDGES` strictly for dashed
   match-line gaps and open brook stubs, seals 1-px cracks (`close 5×5 + dilate
   3×3`), bridges collinear straight dashes, extracts exterior white contours
   with `+3.2 px` wall-centerline compensation, and writes `map_*.polys.json` +
   numbered debug overlays (`qa/passadumkeag/vectorize/map_*.poly.png`).
4. **`clip_merge.py`** — Applies visually verified `ID -> canonical_key` labels
   across all 9 sheets (`469` labeled pieces), bisects 4 merged/hooked lots
   (`Map 8 #15` → `8-2-3`/`8-2-4`, `Map 8 #17` → `8-2-6`/`8-2-8`,
   `Map 9 #19` → `9-45`/`9-44`, `Map 9 #32` → `9-23`/`9-22`), dissolves `70`
   multi-part and cross-sheet `P/O` continuations (`P/O 4-5`, `P/O 3-45`,
   `P/O 5-51A`, `P/O 4-1`, `P/O 2-22/23/24A`, `P/O 4-18`, `P/O 8-8`, `P/O 3-40`,
   `P/O 3-1B`), attaches `7` post-1975 / unsplit deed accounts under
   `secondary_accounts` JSONB (`1-10D`, `1-16A-2`, `2-22A`, `2-22B`, `3-1`,
   `3-39`, `8-6B`), gives `Map 9` village priority over `Map 3`, enforces
   disjoint planar partition in UTM and WGS84 7-dp (`0` overlaps), and runs the
   interior-hole seam-sliver guard (`< 200 m²` or `compact < 0.25` removed
   unless housing a real parcel).
5. **`validate.py`** — Independently validates geometry, overlaps, interior
   holes, TIGER containment, acreage ratios, and tax-roll linkage; writes
   `qa/passadumkeag/validation_report.json` and
   `qa/passadumkeag/final_parcels_vs_tiger.png`.
6. **`load_db.py`** — Loads `acquire.passadumkeag_me` (`id integer primary key`,
   `EPSG:4326` `MultiPolygon`, GiST + attribute indexes).

## Validation results (`qa/passadumkeag/validation_report.json`)

| Metric | Value |
|---|---|
| Final parcel features | **352** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Interior holes | **6** (`0` small `< 200 m²`) |
| Total area | **13,963.05 ac** (`94.59%` of `14,761.67 ac` TIGER town; book = `13,826.0 ac`, `+0.99%`) |
| TIGER 2024 containment | **99.8009%** (authoritative Sewall town boundary preserved) |
| With lot label | **352 / 352 (100.0%)** |
| Tax-roll linked parcels | **351 / 352 (99.7%)** (`351` exact, `0` loose) |
| Distinct RE lots linked | **351 / 358 (98.04%)** primary / **358 / 358 (100.00%)** incl. secondary (`9/9` sheets at 100%) |
| RE value linked | **$27,856,013.53 / $27,856,013.53 (100.00%)** |
| RE tax linked | **$574,723.45 / $574,723.45 (100.00%)** |
| Area ratio (`calc_ac / book_ac`, n=351) | **med = 1.014**, p10 = 0.578, p90 = 1.735 (`64.1%` within ±25%) |

### Known caveats / follow-up

- **Map 2 / Map 4 horizontal seam strip (~140 m)** across `N ≈ 5,001,600–5,002,300`
  (`4-5`, `2-22C`, `4-1`): Map 4's Chamfer fit converged at `0.50379 m/px`
  (`-1.5%` relative to the `0.511–0.513 m/px` scale of the other 7 sheets),
  leaving a narrow white band between the south and middle sheet rows. A future
  joint multi-sheet similarity solve locking all 8 sheets to a common scale
  (`~0.512 m/px`) would close this seam completely.
- **Map 8 Lot 3 (`ME-PASSADUMKEAG-8-3`, `215.2 ac`)**: clearly drawn on 1975
  Map 8 but absent from the 2025 commitment roll; retained with `tax_roll_match =
  'unmatched'` and explanatory `note`.
- **1975-to-2025 parcel-line drift**: although median `calc / book` ratio is
  `1.014` and total town area agrees within `+0.99%`, individual lots reflect
  post-1975 lot-line adjustments, merged old lots, and historic deed-acreage
  estimates (`p10 = 0.578`, `p90 = 1.735`). The town's website notes that the
  2024 republication replaced 1975 maps.

## Outputs

- `output/passadumkeag/parcels.geojsonl` — merged 352-feature GeoJSONL
- `output/passadumkeag/sheets/map_{1..9}.geojsonl` — per-sheet GeoJSONLs
- `qa/passadumkeag/validation_report.json` — machine-readable validation metrics
- `qa/passadumkeag/georef_mosaic_vs_tiger.png` — georeferenced sheets 1–8 vs TIGER
- `qa/passadumkeag/georef_village_vs_tiger.png` — Map 9 village vs TIGER streets
- `qa/passadumkeag/final_parcels_vs_tiger.png` — final 352 merged parcels + village inset vs TIGER
- Postgres table: **`acquire.passadumkeag_me`** (`352` rows, `EPSG:4326` `MultiPolygon`)

## Running

```bash
python3 src/me_passadumkeag/parse_tax_roll.py  # Parse 2025 commitment report PDF
python3 src/me_passadumkeag/georef.py          # Rigid similarity georeferencing (Maps 1-9)
python3 src/me_passadumkeag/vectorize.py       # Vectorize binary PNGs with exact bridges
python3 src/me_passadumkeag/clip_merge.py      # Label, split, dissolve, zero-overlap, join roll
python3 src/me_passadumkeag/validate.py        # Validate geometry, coverage & roll linkage
python3 src/me_passadumkeag/load_db.py         # Load acquire.passadumkeag_me
```
