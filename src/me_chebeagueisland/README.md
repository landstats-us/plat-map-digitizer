# Chebeague Island, Maine (`me_chebeagueisland`)

Digitizer for the **Town of Chebeague Island, Maine** (Cumberland County,
TIGER cousub `2300512300`) pure born-digital **Esri ArcGIS Pro 3.0.2 GeoPDF**
tax maps (`I01`–`I07`, `I09`–`I11`; there is no `I08` sheet; effective date
April 1, 2022), linked to the **2027 Real Estate Tax Commitment Book**
(dated `08/10/2026`, TRIO `12.010` format).

## Sources

- Official website: `https://www.townofchebeagueisland.org`
- Tax Maps page: `https://www.townofchebeagueisland.org/index.asp?SEC=91F203C8-856C-4338-B7CB-B4D32630C656`
  - 10 ArcGIS Pro 3.0.2 GeoPDF sheets (`TaxMaps_11x17_I01(1).pdf`–`I07`, `I09`–`I11`),
    plus `ToCI_Tax_Map_Index(1)(1).png`
  - Scales: `1" = 500'` (`I07`), `600'` (`I02`, `I03`, `I05`, `I06`), `700'` (`I01`, `I04`),
    `800'` (`I09`), `900'` (`I11`), `1400'` (`I10`); rotated `-33.00°`
- 2027 Real Estate Tax Commitment Book (from Tax Billing page `SEC=CBC09B0B-7586-4CE7-87C3-C1F588CC3E94`):
  `RE_COMMITMENT_BOOK2027.pdf` (138 pages, 694 accounts)
- Outer-island property tax cards (used for the 3 tax-exempt State of Maine `I11` islands):
  `I09-001_to_I11-003.pdf`

## Pipeline design

1. **Direct GeoPDF georeferencing (`extract_all.py`).**
   Each PDF carries an Esri `/VP` `11x17Map` viewport in
   `NAD_1983_StatePlane_Maine_West_FIPS_1802_Feet` with `/GPTS` and `/LPTS`.
   Fitting an affine matrix directly from `/VP` yields **0.26–0.88 ft** corner
   residuals and **0.39–1.63 ft** cross-sheet parcel alignment (`IoU = 0.967–0.994`),
   with **99.8548%** containment inside TIGER/PostGIS cousub `2300512300`.
2. **Vector OCG layer separation + embedded text extraction (no OCR needed).**
   - Extracts polygons from `layer == "Tax Parcels"` (`f` / `fs`).
   - Excludes town-wide road right-of-way polygons that duplicate `layer == "Roads"`.
   - Isolates each active sheet by filtering out polygons mostly covered by the
     opaque grey `layer == "TaxMaps"` neighbor-sheet mask.
   - Assigns embedded `Arial-BoldMT` lot labels (plus `I1..I11` prefixes, green
     `0x38a800` deeded acres, and `CCLT` annotations) via `taxmapanno` leader-line
     endpoints first, then strict polygon containment.
3. **Verified fixes, dissolve, hole guard & zero-overlap (`clip_merge.py`).**
   - 6 verified leader-line disambiguations / shoreline placements: `I03` `seq=2060 → 130B`,
     `seq=2150 → 135`; `I04` `seq=1464 → 122`, `seq=1462 → 125`, `seq=1468 → 126`,
     `seq=1526 → 137` (verified directly against PDF geometry, leader `seq=1123`,
     and commitment-book acreage).
   - 3 unsplit multi-label polygons on the 2022 map preserved without inventing lines:
     `I03-65` (`acct 277: I03-065,41,42`), `I04-99` (primary + `I04-94` secondary),
     `I04-110` (primary + `I04-104` secondary).
   - Dissolved **8** hooked/multi-part lots (`I01-62`, `I02-27`, `I04-26`, `I06-17`,
     `I06-18`, `I07-3`, `I07-61`, `I10-7`).
   - Interior-hole sliver guard (`area < 200 m²` or compactness `< 0.25`): `0` holes filled.
   - WGS84 7-dp zero-overlap enforcement adjusted `54` tiny seam boundaries
     (**0 overlaps > 1 m²**, `max = 0.00 m²`).
   - Attached **14** post-2022 child-split keys (**15** accounts: `I03-107C-1`, `I01-019D`, `I01-010-C`,
     `I03-026-001`, `I01-068-001`, `I07-015-001` ×2, `I09-001-001`, `I02-042-1`,
     `I01-008-001`, `I05-007B`, `I06-030A-01`, `I01-019C`, `I03-107A-01`,
     `I03-146-002`) to their 2022 parent lots (`parent_split` promoted to primary on
     otherwise-unlinked `I03-107C` and `I03-26`, else `secondary_accounts`).
   - Annotated the **3** State of Maine tax-exempt outer islands on `I11`
     (`I11-1` Stockman, `I11-2` Bangs, `I11-3` Crow) from `I09-001_to_I11-003.pdf`
     (`tax_roll_match = 'exempt_card'`, `tax_account = NULL` so taxable commitment
     totals stay exact).

## 2027 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact dollar-for-dollar, penny-for-penny match against printed `Final Totals`:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 694 | 694 (694 with map-lot, 692 with acres) | Exact |
| Land | $212,894,600 | $212,894,600 | Exact |
| Building | $122,080,000 | $122,080,000 | Exact |
| Exempt | $2,505,560 | $2,505,560 | Exact |
| Assessment | $332,469,040 | $332,469,040 | Exact |
| Tax | $3,992,953.50 | $3,992,953.50 | Exact |

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **840** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Total land area | **2,117.89 ac** (`13.48%` of 15,711.94 ac water-inclusive TIGER town) |
| TIGER/PostGIS containment | **99.8548%** |
| With lot label | **731 / 840 (87.0%)** (remainder are CCLT/ROW/tiny outer rocks) |
| Tax-roll linked parcels | **674 / 840** (`exact=672`, `loose=0`, `parent_split=2`, `exempt_card=3`) |
| Distinct lots linked | **686 / 701 (97.86%)** primary / **700 / 701 (99.86%)** incl. secondary (`8/9` populated sheets at `100%`) |
| Accounts linked | **692 / 693 (99.86%)** mapped / **692 / 694** total |
| Mapped parcel value linked | **$330,471,090 / $330,697,740 (99.93%)** (`99.40%` of total book) |
| Mapped tax linked | **$3,968,958.12 / $3,971,680.19 (99.93%)** |
| Area ratio (`calc_ac / book_ac`, n=674) | **med = 1.007**, p10 = 0.823, p90 = 1.288 (`84.3%` within ±25%) |

### Unlinked commitment-book accounts (2 / 694)

- `acct=711` (`I00-001`, `$1,771,300`, `1.00 ac`, `CENTRAL MAINE POWER CO.`, `TOWN WIDE`):
  non-parcel utility assessment.
- `acct=263` (`I03-053`, `$226,650`, `0.14 ac`, `230 SOUTH ROAD`, `ROBINSON EVERETT E; ROBINSON JOAN B`):
  omitted from the April 1, 2022 `I03` map PDF (no geometry drawn; not synthesized).

## Outputs

- `output/chebeagueisland/parcels.geojsonl` — merged 840-feature newline-delimited GeoJSON
- `output/chebeagueisland/sheets/map_{I01..I07,I09..I11}.geojsonl` — per-sheet GeoJSONLs
- `qa/chebeagueisland/validation_report.json` — machine-readable validation metrics
- `qa/chebeagueisland/final_parcels_vs_tiger.png` — full-town + main-island visual QA plot
- Postgres table: **`acquire.chebeagueisland_me`** (`840` rows, `EPSG:4326` `MultiPolygon`, `id integer primary key`, GiST + attribute indexes)

## Running

```bash
python3 src/me_chebeagueisland/parse_tax_roll.py  # Parse & reconcile 2027 commitment book + I11 cards
python3 src/me_chebeagueisland/extract_all.py     # Extract GeoPDF vectors & labels from I01-I07, I09-I11
python3 src/me_chebeagueisland/clip_merge.py      # Apply fixes, dissolve, zero-overlap, join tax roll, QA plot
python3 src/me_chebeagueisland/validate.py        # Geometry, coverage & tax-roll linkage checks
python3 src/me_chebeagueisland/load_db.py         # Load acquire.chebeagueisland_me
```
