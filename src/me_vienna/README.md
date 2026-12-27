# Vienna, Maine (`me_vienna`)

Digitizer for the **Town of Vienna, Maine** (Kennebec County, `county_geoid=23011`,
TIGER cousub `2301179025`) **April 1, 2026** tax maps (Version 26.2, updated
10/23/2026 by York Hill Surveying), linked to the **2018 Real Estate Tax
Commitment Book** (latest downloadable commitment book on `viennamaine.org`).

## Sources

- Official website / Documents page: `https://viennamaine.org/drupal-54/`
- Tax Maps PDF (11 Arch D 36"×24" raster pages, 5400×3600 lossless LZW at 150 DPI,
  `1" = 400'`, Map 1 index + Maps 2–11):
  `https://viennamaine.org/sites/default/files/taxmaps/Vienna_Tax_Maps_20260401_rev_26.2.pdf`
- Tax Commitment Book (2018, 91 pages, text PDF, exact reconciliation):
  `https://viennamaine.org/sites/default/files/clerk/2018_Tax_Committment_Book.pdf`
- Reference data:
  - Town boundary: `public.scratch_me_cousub` (`cosbidfp = '2301179025'`, `16,321.90 ac`)
  - Roads, waterbodies, and addresses: `public.overture_road`, `public.overture_water`,
    `public.overture_address`

## Pipeline design

1. **Panel extraction & vectorization (`vectorize.py`).** Extracts 12 panels from
   the 10 parcel pages (Map 5 split into `5A`/`5B` and Map 9 split into main `9` +
   Egypt Pond insert `9I`). Keeps neutral dark ink (`gray < 225`, `sat < 35`) to
   drop colored annotations (e.g., Map 9 purple conservation easement arrow). Bridges
   dashed private roads / town borders and applies explicit `CLOSING_LINES` strictly
   along drafted match lines and town boundaries where lettering or dash gaps break
   outer loops.
2. **Chamfer georeferencing (`georef.py`).** Registers each of the 12 panels
   independently into `EPSG:26919` (NAD83 / UTM 19N) using scale-bar-calibrated
   pixel scales (`~0.3757 px/ft`, `599–603 px / 1600 ft`) and north-arrow bearings
   against Overture roads + Overture pond/stream shorelines + TIGER town boundary
   (Map 7 anchored on the Jesse Ladd Rd × Kimball Pond Rd intersection; Map 9
   north-arrow sign corrected from `-96.6°` to `+83.4°`).
3. **Label OCR (`ocr_labels.py`).** Runs local `glm-ocr` (`<= 4` workers) on masked
   crops (up to `1350px` max dim) with a prompt containing no example lot numbers.
   Detects cross-sheet `P/O M<map> L<lot>` references so split parcels dissolve across
   sheets into single `MultiPolygon` features.
4. **2018 Tax Commitment reconciliation (`parse_tax_roll.py`).** Parses all 628
   accounts (625 with map-lot, 624 distinct keys; 3 missing map-lots include CMP
   `000-000-01`) with exact dollar-for-dollar, penny-for-penny reconciliation against
   printed `Final Totals`:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Land | `$32,108,750` | `$32,108,750` | Exact |
| Building | `$33,258,728` | `$33,258,728` | Exact |
| Exempt | `$4,455,400` | `$4,455,400` | Exact |
| Assessment | `$60,912,078` | `$60,912,078` | Exact |
| Tax | `$1,166,465.43` | `$1,166,465.43` | Exact |

5. **Merge, zero-overlap & sliver-hole guards (`clip_merge.py`).** Excludes waterbody
   interiors via `vienna_water.geojson` (265 dropped) plus verified waterbody/pond
   drops in `data/vienna/work/label_overrides.json`, applies a disjoint planar
   partition in UTM 19N (verified-first, labeled-first, smallest-first), dissolves
   77 multi-part / cross-sheet lots into single `MultiPolygon`s, removes 454
   non-parcel interior holes (text counters/symbols/slivers), runs a strict two-pass
   WGS84 overlap elimination + `< 220 m²` hole guard, and joins tax-roll records
   via exact → loose → unambiguous pond/subdivision suffix-stripped lookup.

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **690** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.00 m²`, verified in PostGIS geography) |
| Sliver interior holes (`< 200 m²`) | **0** |
| Total digitized area | **13,930.65 ac** (`85.35%` of `16,321.90 ac` TIGER town) |
| TIGER containment | **99.8094%** |
| Labeled parcels | **475 / 690 (68.8%)** |
| Tax-roll linked parcels | **385 / 690** (`exact=306`, `loose=20`, `suffix=59`) |
| 2018 accounts linked | **382 / 625 (61.12%)** (`381 / 624` distinct lots, `61.06%`) |
| 2018 assessment linked | **$34,904,631 / $60,912,078 (57.30%)** |
| 2018 tax linked | **$668,423.17 / $1,166,465.43 (57.30%)** |
| Area ratio (`calc_ac / book_ac`, n=311) | **med = 0.939**, p10 = 0.378, p90 = 1.904 (`56.6%` within ±25%) |

### By map

| Map | Parcels | Area (ac) | With lot | Linked lots | Linked accts |
|---|---:|---:|---:|---:|---:|
| Map 2 | 83 | 1,820.8 | 62 | 55 / 75 | 55 / 75 |
| Map 3 | 63 | 344.6 | 45 | 40 / 65 | 40 / 65 |
| Map 4 | 29 | 2,366.6 | 10 | 5 / 5 | 5 / 5 |
| Map 5 | 50 | 1,415.6 | 45 | 38 / 54 | 38 / 54 |
| Map 6 | 92 | 1,815.1 | 69 | 60 / 83 | 61 / 84 |
| Map 7 | 39 | 718.4 | 27 | 17 / 30 | 17 / 30 |
| Map 8 | 53 | 1,140.4 | 36 | 26 / 40 | 26 / 40 |
| Map 9 | 35 | 1,665.6 | 23 | 18 / 33 | 18 / 33 |
| Map 10 | 139 | 1,230.5 | 81 | 66 / 134 | 66 / 134 |
| Map 11 | 107 | 1,413.1 | 77 | 56 / 105 | 56 / 105 |

*(Note: `Map 4` includes the dissolved Kennebec Highlands parcel `4-1` spanning
Maps 3 and 4, which is state-owned tax-exempt land.)*

## Caveats / Follow-up

- **8-year vintage gap on commitment book.** `viennamaine.org` only publishes the
  **2018** Real Estate Tax Commitment Book online (newer commitment books must be
  requested from the Town Clerk at `ClerkTax@Viennamaine.org`). Many unlinked Map 10
  and Map 11 parcels are post-2018 splits or waterfront subdivision lots coded
  with compound tags (`011-000-V25+26`, `010-001-W+2W`, etc.).
- **Unsealed small gaps.** A small gap west of Flying Pond on Map 10 (around the
  dashed shore boundary of Black Pond / `P.O. M11/L55`) and minor thin sliver areas
  around the Rome / New Sharon corner of Map 4 account for most of the remaining
  uncovered land area beyond open ponds (~1,000+ ac of water).
- **Large lot OCR / manual verification.** Some dense shore subdivisions on Maps 3,
  10, and 11 (Kimball Pond, Flying Pond, Vienna Shores, Herrin Woods Rd) and small
  unlabeled parcels could be refined further if a current 2026 commitment book is
  obtained.

## Outputs

- `output/vienna/parcels.geojsonl` — merged 690-feature newline-delimited GeoJSON
- `output/vienna/sheets/map_{2..11}.geojsonl` — per-map GeoJSONLs
- `qa/vienna/georef_full.png` — all 12 panels projected over Overture roads/water & TIGER
- `qa/vienna/final_parcels_vs_tiger.png` — final 690 parcels vs TIGER 2024 boundary
- `qa/vienna/validation_report.json` — machine-readable validation metrics
- Postgres table: **`acquire.vienna_me`** (`690` rows, `id integer primary key`, `EPSG:4326` `MultiPolygon`, GiST + attribute indexes)

## Running

```bash
python3 src/me_vienna/parse_tax_roll.py   # Parse & reconcile 2018 commitment book
python3 src/me_vienna/vectorize.py --dbg  # Vectorize all 12 panels
python3 src/me_vienna/georef.py           # Chamfer georeference against Overture + TIGER
python3 src/me_vienna/ocr_labels.py       # OCR labels via local glm-ocr (<= 4 workers)
python3 src/me_vienna/clip_merge.py buffer # Merge, dissolve, zero-overlap, join tax roll
python3 src/me_vienna/validate.py         # Validate & plot final_parcels_vs_tiger.png
python3 src/me_vienna/load_db.py          # Load acquire.vienna_me
```
