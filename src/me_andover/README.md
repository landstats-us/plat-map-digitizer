# Andover, Maine (`me_andover`)

Pure-vector digitizer for the **Town of Andover, Maine** (Oxford County,
`county_geoid=23017`, TIGER 2024 cousub `2301701325`, `town_ac=36,772.7`),
built from the April 1, 2026 John E. O'Donnell & Associates **ArcMap GeoPDF**
tax maps (`Andover_2026_001.pdf` through `Andover_2026_017.pdf` +
`Andover_IndexMap.pdf`) and linked to all **963** individual 2026 JEO Online
Assessing property cards.

## Sources

- Official town website: `https://www.andovermaine.gov/`
- Assessing portal & tax maps: `https://jeodonnell.com/cama/andover/`
- Tax map PDFs (17 sheets + Index + Cover):
  `https://jeo-cama-files.s3.amazonaws.com/andover/Andover%202026%20001.pdf` ..
  `017.pdf`, `Andover%20IndexMap.pdf`, `Andover_Cover_Page.pdf`
  - Scales: `1"=500'` (001–010, 012–015), `1"=600'` (011), `1"=100'` (016, 017
    village insets), `1"=2166.4'` (IndexMap)
- Tax roll / property cards (2026): individual JEO pages
  `https://jeodonnell.com/cama/andover/<Key>/` (no standalone commitment PDF
  published online; all 963 accounts fetched with 0 errors)
- Database target: `acquire.andover_me` (`id integer primary key`, EPSG:4326
  `MultiPolygon`)

## Pipeline & key findings

1. **Sub-meter embedded ArcMap GeoPDF georeferencing (`georef.py`).** Every
   sheet embeds `/VP /BBox /Measure /Subtype /GEO` (`GPTS`/`LPTS`) in
   `NAD_1983_StatePlane_Maine_West_FIPS_1802_Feet`. Affine residuals into UTM 19N
   (`EPSG:26919`) are **0.034–0.369 m** on sheets 001–017 and **0.405 m** on
   `Andover_IndexMap.pdf`. ArcMap `LPTS` uses top-down `y` (`ly=0` north).
   `IndexMap`'s `14153_METWP24_Andover_Outline_SP` matches TIGER 2024 cousub
   `2301701325` at **IoU = 0.9999** (`36,761.44 ac` vs `36,760.88 ac` UTM /
   `36,772.67 ac` geodesic).
2. **Authoritative detail-sheet pure-vector extraction (`extract_vector.py`).**
   Diffing all 17 detail sheets against `Andover_IndexMap.pdf` revealed that
   `IndexMap` omits at least two 2026 splits (`002-007-D`, 15 Ac on sheet 002;
   `005-006`, 20 Ac carved from `005-006-A` on sheet 005). Accordingly, the
   geometry bank extracts **direct closed `TaxPar` GIS polygons** from sheets
   001–017 (highest-scale active white polygons win, automatically excluding
   road corridors and grayed-out `(225,225,225)` neighboring maps), stitching
   ArcMap 1024-vertex-split rings. `IndexMap` is used **solely** as a fallback
   for 36 giant/frame-clipped parcels (`+15,296.4 ac`), differenced cleanly
   against the newer detail-sheet polygons.
3. **Vector labels + `TieBars` + active-sheet filtering (`extract_vector.py`).**
   Lot numbers and acreages are read directly from `ArialMT` vector text spans
   (no OCR), paired block-first to avoid cross-lot acreage swaps, filtered
   against each sheet's uniform `(225,225,225)` gray mask so neighbor-sheet
   labels never pollute active sheets, and propagated across road/brook splits
   via the `TieBars` double-headed arrow layer (11 links).
4. **Full 2026 CAMA card ingestion (`fetch_cama.py`, `parse_tax_roll.py`).**
   963/963 accounts fetched (`with_acct=963`, `with_taxacres=963`,
   `with_tax=963`):
   - 951 parcel accounts, 11 `-ON` building-on-leased-land accounts, 1 utility
     account (`000-001`, Central Maine Power Company, `$2,751,024`)
   - `total_real_value = $97,715,162` (exact match to JEO summary table)
   - `exempt_value = $7,121,236`, `net_taxable_value = $90,593,926`
   - `total_tax_amount = $2,019,749.23` (`parcel_taxacres = 36,047.41 ac`)
5. **Topological hygiene & strict zero-overlap (`clip_merge.py`).**
   Multi-part lots sharing a canonical key are dissolved into `MultiPolygon`
   features (27 dissolves). An interior-hole sliver guard removes seam/drafting
   holes `< 200 m²` or `compact < 0.25` not enclosing another parcel while
   preserving real nested lots and ponds. Planar partitioning (labeled/matched
   first, smallest first) plus an iterative WGS84 7dp snap guard yields **0**
   pairwise overlaps `> 1 m²` in both Shapely and PostGIS `geography`.
6. **Verified aliases (`KEY_ALIASES` / `SECONDARY_PARENT_MAP`).**
   17 print-vs-CAMA key aliases were verified directly against PDF sheet crops
   and `tax_roll_2026.json` (e.g. `11-78`/`11-80` → `11-78-0` `$1.26M`,
   `11-18`/`11-19` → `11-18-19` `$421k`, `11-1-1` → `11-4` `$258k`,
   `3-16-1A0` → `3-16-1-A` `$204k`, `3-16-ON` → `3-16-2`, `10-6` → `10-5`,
   `10-6-2` → `10-6-D`, `13-1`/`13-2` → `10-9`, `9-14-15` → `9-14`,
   `14-27-A`/`14-27-B` → `14-27-A-B`, `14-39`/`14-40` → `14-39-40`,
   `17-39` → `17-39-A`). Two secondary attachments preserve value without
   guessing split lines: `8-31-1-ON` (`$60,107`, building on leased land) on
   `8-31`, and `16-34` (`$102,567`, unsplit cross-map lot inside `17-34`).

## Validation results (`validate.py` & PostGIS)

| Metric | Value |
|---|---|
| Final parcel features | **1,084** (0 duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps `> 1 m²` | **0** (`max = 0.00 m²`, verified in PostGIS) |
| Total digitized area | **36,393.19 ac** (`98.97%` of `36,772.67 ac` TIGER 2024) |
| Containment | **99.9950%** (TIGER 2024) / **99.9974%** (`IndexOutline`) |
| With lot label | **1,010 / 1,084 (93.2%)** |
| Tax-roll linked parcels | **929 / 1,084** (all exact matches) |
| Distinct tax-roll lots linked | **930 / 951 (97.79%)** (`929` primary + `1` secondary `16-34`) |
| Accounts linked (parcel + `-ON`) | **941 / 962 (97.82%)** (`941 / 963` total incl. utility) |
| Parcel + `-ON` value linked | **$94,036,224 / $94,964,138 (99.02%)** (`96.24%` of total book) |
| Parcel + `-ON` tax linked | **$1,940,381.28 / $1,958,401.39 (99.08%)** |
| Area ratio (`calc / CAMA`, n=914) | **med = 0.997**, p10 = 0.677, p90 = 1.363 (`73.4%` within ±25%) |
| Area ratio (`calc / map`, n=838) | **med = 0.986**, p10 = 0.576, p90 = 1.315 (`72.1%` within ±25%) |

### By map sheet

| Sheet | Parcels | Calc Acres | Primary Lots Linked |
|---|---:|---:|---:|
| 001 | 3 | 609.5 | 2 / 2 |
| 002 | 90 | 2,092.6 | 66 / 67 |
| 003 | 63 | 1,705.6 | 58 / 63 |
| 004 | 4 | 5,458.0 | 3 / 3 |
| 005 | 92 | 2,027.4 | 73 / 74 |
| 006 | 88 | 2,467.5 | 71 / 72 |
| 007 | 3 | 4,644.0 | 1 / 1 |
| 008 | 84 | 2,581.6 | 70 / 71 |
| 009 | 87 | 3,245.8 | 75 / 76 |
| 010 | 33 | 2,170.7 | 27 / 28 |
| 011 | 144 | 2,376.0 | 135 / 141 |
| 012 | 102 | 3,298.9 | 96 / 100 |
| 013 | 6 | 599.6 | 2 / 2 |
| 014 | 96 | 2,195.0 | 82 / 82 |
| 015 | 62 | 635.5 | 55 / 55 |
| 016 | 53 | 70.2 | 50 / 51 (51/51 incl. sec `16-34`) |
| 017 | 69 | 65.8 | 63 / 63 |

## Known caveats / data anomalies

- **JEO CAMA acreage swap on `6-8-1` vs `6-9`:** Official Map 006 prints
  `8-1 / 25.65 Ac` inside the `28.03 ac` polygon and `9 / 1.23 Ac` inside the
  `1.12 ac` polygon, matching geometry. JEO CAMA swaps their `taxacres`
  (`006-008-001 = 1.23 Ac`, `006-009 = 25.65 Ac`). Both records are preserved as
  published without altering source values.
- **Unmatched 2026 map subdivisions / `UNK` / river corridors:** Map 006
  `6-43-D..K` (subdivided from `6-43-C`), Map 014 `14-12-1..8`, and Map 009
  `9-35`/`9-36`/`9-42` (subdivided from `9-34`) appear as polygons on the 2026
  maps but are not yet broken out separately in CAMA. A few `UNK` / bog / Ellis
  River `TaxPar` polygons (`12-UNL005` 255.5 ac, `15-UNL004` 115.4 ac,
  `14-UNL001` 49.3 ac, and Ellis River channel in village zoom) remain
  unlabeled as drawn.
- **21 unlinked parcel accounts (`$927,914`, ~0.98% of parcel value):** Mostly
  small/zero-acreage or hyphenation/label-missing lots (`003-018-007` `$191k`,
  `011-050-A-001` `$113k`, `011-060` `$92k`, `011-035-A-001` `$79k`,
  `008-042-001` `$74k`, `012-016-003-D` `$66k`, etc.), plus 1 non-parcel utility
  account (`000-001`, CMP, `$2,751,024`).
- **`11-78` / `11-80`:** Both print `21.1 Ac` on sheet 011 (`011-080` absent in
  CAMA; `11-78` has a `TieBar` toward `11-81-1` `Swasey / Wood Products`), so
  `11-78` and `11-80` are dissolved to `11-78-0` (`27.2 ac`).
- **Source tax-roll URL:** Individual JEO property card pages are stored in
  `tax_roll_url`. No town-published commitment PDF exists online.
- **Verify `003-016-002`:** Map prints `16-ON / 1.84 Ac`; CAMA has
  `003-016-002` (`1.84 Ac`, `$33,355`) and no `003-016-ON`.

## Running

```bash
cd /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer/src/me_andover
python3 fetch_cama.py
python3 parse_tax_roll.py
python3 georef.py
python3 extract_vector.py   # caches taxpar_bank.json; pass --rebuild-bank to refresh
python3 clip_merge.py
python3 validate.py
python3 load_db.py
```
