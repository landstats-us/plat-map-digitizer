# Edinburg, Maine (`me_edinburg`)

Digitized parcel layer for **Town of Edinburg, Penobscot County, Maine** (`county_geoid=23019`, `cosbidfp=2301922710`, TIGER town area `22,405.9 ac`).

## Sources

- **Official website:** https://edinburgmaine.org/real-estate-and-personal-property/
- **Tax maps PDF (6 pages, James W. Sewall Company, 1976 base, scanned Feb 2021, uploaded Oct 2025):**
  `http://hamlinassociatesinc.com/Edinburg/Maps/Edinburg%20Tax%20Maps.pdf` (49 MB, 600 DPI raster scans; Index + Maps 1–5; Maps 1–2 at `1" = 1000'`, Maps 3–5 at `1" = 500'`).
- **Real estate valuation book (24 pages, dated 2026-10-23, "Maine Tax Book" layout):**
  `http://hamlinassociatesinc.com/Edinburg/Docs/ValuationBook.PDF` (161 accounts; exact reconciliation to page 24 Grand Totals: land `$8,573,186`, buildings `$11,024,160`, total `$19,597,346`, exempt `$1,426,900`, net `$18,170,446`, personal `$0`, tax `$261,654.36`, sum acres `21,509.54`).
- **Property record cards (`LandCard.aspx`):**
  `http://hamlinassociatesinc.com/Edinburg/LandCard.aspx` — all `161/161` accounts scraped and cached (`data/edinburg/work/landcards_html/` → `landcards_2026.json`). Exact `161/161` key match with `ValuationBook.PDF`; supplies situs addresses (`74`), sales history (`48` cards; `46` latest transfer dates, `20` priced deeds > `$100`), deed book/page (`48`), property type (`EX:59, OT:19, PL:1, RE:71, TG:11`), Tree Growth breakdowns, and transfer notes.
- **Building construction cards (`BuildingCard.aspx`):**
  `http://hamlinassociatesinc.com/Edinburg/BuildingCard.aspx` — all `161/161` accounts scraped and cached (`data/edinburg/work/buildingcards_html/` → `buildingcards_2026.json`). Supplies building area including mobile-home `L×W` (`81` cards, `10` mobile homes), floors (`82`), full baths (`36`), half/2pc baths (`15`), heating/roof/foundation/exterior (`72`). `Year Built` and `Bedrooms` are blank across all 161 cards on the site.
- **Reference geometry:**
  - Town boundary: `tiger_data.me_cousub` (`cosbidfp = '2301922710'`) -> `data/edinburg/reference/edinburg_boundary.geojson`
  - Roads & hydro: `tiger.edges` (`statefp='23'`, `countyfp='019'`) -> `data/edinburg/reference/edinburg_edges.geojson`
  - Maine E911 address points (`58` points) & road centerlines (`76` features) -> `data/edinburg/reference/e911_{addresses,roads}_edinburg.geojson`

## Pipeline

1. `config.py` — paths, constants, CRS (`EPSG:26919` work, `EPSG:4326` output), source URLs.
2. `geo_utils.py` — boundary IO, CRS transforms, GRS80 geodesic area, precision-safe WGS84 cleanup, GeoJSONL IO.
3. `parse_tax_roll.py` — parses `ValuationBook.PDF` into `data/edinburg/work/tax_roll_2026.json` with exact reconciliation against page 24 totals.
4. `tiger_control.py` — builds `EPSG:26919` chamfer distance-transform grids from TIGER boundary, I-95, Route 116, and hydro.
5. `calibrate.py` — detects neatlines and north-arrow angles on 300-DPI grayscale sheets.
6. `georef.py` — similarity-transform chamfer georeferencing anchored on straight land borders (Lagrange W, Argyle S, Howland N), I-95, and Route 116 (excludes Penobscot River midline offset).
   - Map 1 (`1"=1000'`): `m/px=1.00597`, `th=+12.95°`, median error `3.84 m` (`i95`, `rte116`, `south`).
   - Map 2 (`1"=1000'`): `m/px=1.00597`, `th=+12.89°`, median error `5.51 m` (`north=0.0 m`, `i95=9.35 m`).
   - Map 3 (`1"=500'`): `m/px=0.50796`, `th=+14.28°`, median error `1.94 m` (`85.6% <= 10 m`).
   - Map 4 (`1"=500'`): `m/px=0.50810`, `th=+15.77°`, median error `0.00 m` (`p90=5.57 m`, `93.5% <= 10 m`).
   - Map 5 (`1"=500'`): `m/px=0.50927`, `th=+14.65°`, median error `3.89 m` (`north=2.92 m`).
7. `vectorize.py` — extracts parcel basins on 300-DPI scans (`thresh=175`, tight pasted-table exclusion masks, morphological closing for dashed lines/faint riverbanks, seal lines for `P/O 4-13`/`P/O 4-14`).
8. `clean_lots.py` — extracts highlighter-free pure-black outer basins (`thresh=120`, `RETR_EXTERNAL`) so `clip_merge.py` upgrades highlighted/text-bitten lots without losing faint pencil boundaries.
9. `clip_merge.py` — extracts baseline ink-hugging parcel basins across Maps 1–5 (with gap-fills for `2-6` and `4-13`/`4-14-1`).
10. `scrape_landcards.py` & `scrape_buildingcards.py` — scrapes and parses all 161 `LandCard.aspx` and 161 `BuildingCard.aspx` ASP.NET `FormView1_*` pages (`--reparse` supported offline from cached HTML).
11. `direct_helper.py` & `direct_digitize.py` — gridded verification crop helper and analytical straight-edge polygon utilities.
12. `build_final.py` — **final production builder** combining `clip_merge.py` ink basins with:
    - Analytical straight-edge shared-node replacements for shattered River Oak parcels (`1-1`, `1-2`, `1-3`, `1-4-RO`, `1-14`) strictly east of Route 116 and Robbins Sub `1-4-2` (`0.53 ac` vs `0.52 ac` roll),
    - Carved straight-edge penciled sub-lots (`4-49`, `4-50`, `4-51`, `5-2`, `5-4-2`, `5-55`, `5-17` — with vertical scan-grid seam bridging on `5-55`/`5-17`),
    - Fake interior text/arrow/swamp hole removal (`min_hole=2,500 m²` ex-`1-5`, `400 m²` on `1-5`), detached sliver pruning (`4-13`, `4-45`, `4-48`), mitre-join notch healing, spike pruning, nearly-collinear vertex collapse, clean `1-5` rebuild from simplified I-95/Rte 116 corridors, `shapely.coverage_simplify(tolerance=3.5 m)`, and planar zero-overlap enforcement,
    - Full join of `ValuationBook.PDF` + `LandCard.aspx` + `BuildingCard.aspx` (normalizing `EDDINGBURG`/`EDINSBURG` → `EDINBURG` and excluding nominal `≤$100` sales from `sale_amt`).
    Writes `output/edinburg/parcels.geojsonl`, `qa/edinburg/validation_report.json`, and `qa/edinburg/final_parcels_vs_tiger.png`.
13. `load_db.py` — loads `acquire.edinburg_me` (`152` rows, all CAMA columns including `cama_card` JSONB).
14. `ingest_23019.sql` — additive-only ingest/merge/enrich/publish into Penobscot County (`23019`, `strictness=2`) via `combine.parcel_merge_into_squash`, `combine.parcel_enrich_parcel`, `catalog.update_county_product_statistics`, and `publish.parcel_publish_enriched_geoid('23019')`.

## Results (Live Published `2301922710`)

| Metric | Before | After |
|---|---:|---:|
| `acquire.edinburg_me` rows / `publish` parcels | 146 | **152** |
| Vertices total (`build_final.py`) | 16,459 (`112.7/poly`) | **4,201** (`27.64/poly`; **14.01/poly** ex-`1-5`) |
| Live PostGIS `avg_pts` / `max_pts` | 114.5 / 8,334 | **29.1 / 2,149** (-74.6% / -74.2%) |
| Acute corners `<25°` ex-`1-5` | — | **6** across 151 parcels (`0` invalid) |
| Overlaps `>1 m²` (max overlap) | — | **0** (`0.3721 m²` max) |
| E911 inside / ≤15 m | — | **98.28%** (57/58) / **100.0%** (58/58) |
| Land accounts linked (value / tax) | 158/158 | **159/159** (`98.16%` val, `98.01%` tax) |
| Area ratio median (`±25%`) | — | **0.944** (`68.03%`, `p10=0.548`, `p90=1.233`) |
| Live `usedesc` (replaces garbage PADUS tag) | 30 (20%) | **149 (98%)** |
| Live `parceladdr` / `book`+`page` | 57 / 27 | **71 (47%) / 40 (26%)** (`0` spelling typos) |
| Live `saleamt` / `saledate` | 0 / 0 | **16 (11%) / 38 (25%)** |
| Live `bldgsqft` / `numfloors` / `heating`+`roof`+`foundation`+`siding` | 0 | **78 (51%) / 79 (52%) / 70 (46%)** |
| Live `fullbaths` / `halfbaths` | 0 / 0 | **35 (23%) / 15 (10%)** |
| Live `publish.parcel_cousub_coverage` `weighted_coverage` | 58.76 | **69.95** (**+11.19**) |

## Notes & Known Caveats

- **`02-06-00-00` (`NORTHEAST WILDERNESS TRUST`):** ValuationBook lists `26.25 ac`, `$40,813` Tree Growth value (`~$155/ac` at `262.5 ac`, matching `Penobscot Forest LLC` at `~$180/ac`). The penciled parcel boundary on Map 2 encloses `261.18 ac`, strongly indicating a decimal-point typo (`26.25` vs `262.5`) in the valuation book.
- **`05-09-00-00`:** `ValuationBook.PDF` total value `$49,250` vs `LandCard.aspx` `$52,250`; ValuationBook kept as the authoritative committed roll.
- **`01-05-00-00` (`PENOBSCOT FOREST LLC`):** Covers Maps 1 & 2 timberland (`19,092.0 ac` tax roll). Computed residual inside TIGER town boundary minus mapped parcels, I-95 ROW (`68 m` total), and Route 116 ROW (`22 m` total) is `19,408.31 ac` (`+1.7%`), reflecting river margin and minor unmapped road corridors. `1-5` holds `2,086` of `4,201` total vertices (mostly river/town/highway corridors; `37` of `47` acute corners `<25°` have arms `>25 m` at real highway/lot intersections).
- **Unlinked non-land accounts (2 / 161):**
  - `01-99-00-00` (`VERSANT POWER`, `0.0 ac`, `$357,340`): utility transmission line corridor (no parcel polygon).
  - `99-99-01-00` (`FEENEY, KERN`, no acreage, `$4,000` building only): unmapped camp/building-only account.
- **Secondary / co-located / unmapped split accounts (11 accounts):** Attached under `secondary_accounts` JSONB on their parent parcel (`1-4-1-1`, `4-46-1` [2024 split], `4-50-1`, `4-50-1-99` [trailer], `4-51-1` [2022 deed to `4-46`], `5-9-1`, `5-9-1-1`, `5-9-1-2` [2024 splits], `5-30-2-1`, `5-46-1` [2024 split], `5-47-1` [shared `606 EDINBURG RD`]).
- **Unmatched small map polygons (4):** `1-4-RO` (River Oak Lot 4), `4-3-W` (small unnamed parcel west of Route 116 on Map 4), `4-49` (penciled 6-ac lot north of `4-47`), `5-45` (Map 5 Lot 45 riverside, `3.66 ac`).
- **One residual PADUS tag:** `1` of `152` parcels in `combine.parcel_enriched` still inherits `'aboriginal_land,protected'` from spatial enrichment.
- **Map 4 × Map 5 seam:** Small ~30–40 m visual offset between independently georeferenced 1976 Sewall sheets at the `4-13A`/`4-14A` match line; zero overlaps > `1 m²` enforced by planar partition.
