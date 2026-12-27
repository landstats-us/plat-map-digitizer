# Edinburg, Maine (`me_edinburg`)

Digitized parcel layer for **Town of Edinburg, Penobscot County, Maine** (`county_geoid=23019`, `cosbidfp=2301922710`, TIGER town area `22,405.9 ac`).

## Sources

- **Official website:** https://edinburgmaine.org/real-estate-and-personal-property/
- **Tax maps PDF (6 pages, James W. Sewall Company, 1976 base, scanned Feb 2021, uploaded Oct 2025):**
  `http://hamlinassociatesinc.com/Edinburg/Maps/Edinburg%20Tax%20Maps.pdf` (49 MB, 600 DPI raster scans; Index + Maps 1–5; Maps 1–2 at `1" = 1000'`, Maps 3–5 at `1" = 500'`).
- **Real estate valuation book (24 pages, dated 2026-10-23, "Maine Tax Book" layout):**
  `http://hamlinassociatesinc.com/Edinburg/Docs/ValuationBook.PDF` (161 accounts; exact reconciliation to page 24 Grand Totals: land `$8,573,186`, buildings `$11,024,160`, total `$19,597,346`, exempt `$1,426,900`, net `$18,170,446`, personal `$0`, tax `$261,654.36`, sum acres `21,509.54`).
- **Reference geometry:**
  - Town boundary: `public.scratch_me_cousub` (`cosbidfp = '2301922710'`) -> `data/edinburg/reference/edinburg_boundary.geojson`
  - Roads & hydro: `tiger.edges` (`statefp='23'`, `countyfp='019'`) -> `data/edinburg/reference/edinburg_edges.geojson`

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
9. `clip_merge.py` — explicit visually-verified polygon-to-`map-lot` mapping across Maps 1–5, exact gap-fills for `2-6` (penciled NW Map 2 boundary) and `4-13`/`4-14-1` (Map 4 north portions dissolved with Map 5 `P/O 4-13`/`P/O 4-14`), residual `1-5` (Penobscot Forest LLC timberland = TIGER town minus mapped parcels, I-95 ROW, Route 116 ROW), interior-hole sliver guard, disjoint planar partition, and 2026 ValuationBook join (primary + `secondary_accounts`).
10. `validate.py` — independent QA metrics, `qa/edinburg/validation_report.json`, and `qa/edinburg/final_parcels_vs_tiger.png`.
11. `load_db.py` — loads `acquire.edinburg_me` (`id integer primary key`, `geom geometry(MultiPolygon, 4326) not null`).

## Notes & Known Caveats

- **`02-06-00-00` (`NORTHEAST WILDERNESS TRUST`):** ValuationBook lists `26.25 ac`, `$40,813` Tree Growth value (`~$155/ac` at `262.5 ac`, matching `Penobscot Forest LLC` at `~$180/ac`). The penciled parcel boundary on Map 2 encloses `261.18 ac`, strongly indicating a decimal-point typo (`26.25` vs `262.5`) in the valuation book.
- **`01-05-00-00` (`PENOBSCOT FOREST LLC`):** Covers Maps 1 & 2 timberland (`19,092.0 ac` tax roll). Computed residual inside TIGER town boundary minus mapped parcels, I-95 ROW (`68 m` total), and Route 116 ROW (`22 m` total) is `~19,414 ac` (`+1.7%`), reflecting included Penobscot River water margin west of the town centerline and minor unmapped road corridors.
- **Unlinked non-land accounts (2 / 161):**
  - `01-99-00-00` (`VERSANT POWER`, `0.0 ac`, `$357,340`): utility transmission line corridor (no parcel polygon).
  - `99-99-01-00` (`FEENEY, KERN`, no acreage, `$4,000` building only): unmapped camp/building-only account.
- **Secondary / co-located / unsplit accounts (16 accounts):** Attached under `secondary_accounts` JSONB on their parent parcel (`1-4-1-1`, `4-46-1`, `4-50`, `4-50-1`, `4-50-1-99`, `4-51`, `4-51-1`, `5-2`, `5-4-2`, `5-9-1`, `5-9-1-1`, `5-9-1-2`, `5-30-2-1`, `5-46-1`, `5-47-1`, `5-55`).
- **Unmatched small map polygons (3):** `1-4-RO` (River Oak Lot 4), `4-3-W` (small unnamed parcel west of Route 116 on Map 4), `5-45` (Map 5 Lot 45 riverside, `3.66 ac`).
- **Map 4 × Map 5 seam:** Small ~30–40 m visual offset between independently georeferenced 1976 Sewall sheets at the `4-13A`/`4-14A` match line; zero overlaps enforced by planar partition.
