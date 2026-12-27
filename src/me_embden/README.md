# Embden, Maine (`acquire.embden_me`)

Pure-vector digitization of the Town of Embden, Somerset County, Maine (`county_geoid=23025`, `cosbidfp=2302523410`) from born-digital Esri ArcGIS GeoPDF tax maps (`Digitally updated thru April 1, 2019`, printed `8/14/2019`, compiled by Sackett & Brake Survey and updated by Eastern Mapping Services) linked to the 2026 Real Estate Tax Commitment Book (`08/28/2026`).

## Sources

- **Municipal tax maps page**: <https://embden.maine.gov/town-departments/tax-collector/tax-maps/>
- **Municipal tax collector page**: <https://embden.maine.gov/town-departments/tax-collector/>
- **Index map**: `data/embden/raw/Index.pdf` (`1"=1,750'` Esri ArcGIS GeoPDF with 35 `Map_Poly` tile polygons and 1,624 unclipped `Parcel_Poly` polygons)
- **Tax maps**: `data/embden/raw/Map-01.pdf` .. `Map-35.pdf` (Maps 1–12 at `1"=500'`, Embden/Hancock Pond shoreland inset Maps 13–33 at `1"=100'`, Maps 34–35 at `1"=400'`; all GeoPDFs with `/VP` `/Measure` `Layers` affine transforms in `NAD_1983_StatePlane_Maine_West_FIPS_1802_Feet`)
- **2026 Real Estate Tax Commitment Book**: `data/embden/raw/2026-RE-Commitment-Book.pdf` (1,534 accounts, mil rate `9.050`, reconciled exact dollar-for-dollar: Land `$259,655,900`, Building `$183,196,300`, Exempt `$8,194,870`, Total `$434,657,330`, Tax `$3,933,652.01`)
- **Reference boundary**: `data/embden/reference/embden_boundary.geojson` (`public.scratch_me_cousub` where `cosbidfp = '2302523410'`, `27,814.69` ac UTM / `27,833.25` ac geodesic)

## Pipeline (`src/me_embden/`)

1. `parse_tax_roll.py` — parses `2026-RE-Commitment-Book.pdf` via `pdftotext -layout` into `data/embden/work/tax_roll_2026.json` and enforces exact dollar-for-dollar reconciliation against printed `Final Totals`. Handles accounts without an `Acres` line, trailing notes (`NOTE`, `(SEE NOTE)`), building-only `-ON`/` ON` accounts, combined lots (`&`, `,`, `THRU`, `(OLD...)`, cross-map `&005-46-1`), and 4-level parcel IDs (`001-012-001-001`).
2. `georef.py` — parses exact ArcGIS 10.x UTF-16BE `<Layers>` `/VP` `/Measure` GeoPDF affine transforms (`EPSG:26919`, max residual `0.027–0.339 m`) for `Index.pdf` and `Map-01..35.pdf`, plus extracts the 35 `Map_Poly` tile polygons from `Index.pdf`.
3. `extract_vector.py` — parses raw `/OC /MCx BDC ... EMC` content streams to extract exact straight-segment `Parcel_Poly` polygons (stroke `0.96 pt`, excluding `0.8 0.8 0.8` roads, `0.745 0.91 1` water, and `1 0.745 0.745` Maine Central railroad fills; multi-ring polygons with holes decoded via even-odd `symmetric_difference`), `Leader_Line` arrows, `Hook_Line` tie-hooks, and isolated `All_Anno` text labels (`LOT 21-X` supported).
4. `clip_merge.py` — reassigns spilled multi-labels into touching unlabeled parcels using tax-roll acreage + proximity (`35` moved), attaches tax-verified leftover labels (`23-24`, etc.), merges all 35 sheets hierarchically (`1"=100'` > `1"=400'` > `1"=500'`), recovers 11 unclipped continuation pieces (`1,132 ac` total, notably `10-13` `+793.62 ac`, `8-6` `+172.51 ac`, `6-69` `+130.71 ac`, `6-2` `+22.99 ac`, `10-21` `+9.00 ac`) present in `Index.pdf` `Parcel_Poly` but clipped out of individual map exports, dissolves same-key multi-piece lots, fills pinhole interiors `<= 100 m²`, joins `tax_roll_2026.json` (primary + `secondary_accounts` JSONB + documented typo `034-0515 -> 34-51`), and enforces zero pairwise overlap after WGS84 `1e-7°` quantization.
5. `validate.py` — writes `qa/embden/validation_report.json` and `qa/embden/final_parcels_vs_tiger.png`.
6. `load_db.py` — loads `output/embden/parcels.geojsonl` into `acquire.embden_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Summary (`qa/embden/validation_report.json`)

- **Features**: `1,614` (`1,485` exact primary matches, `1` loose match [`34-51` ↔ `034-0515`], `61` unmatched labeled parcels, `67` unlabeled faces)
- **Tax accounts linked**: `1,530 / 1,534` (`99.74%`; primary + `secondary_accounts`: `69` `parent_split`, `13` `building_only_on`, `10` `unsplit_sibling_label`, `1` `same_key_additional`)
- **Total calcacres**: `24,920.29 ac` (GRS80 geodesic) vs `23,718.91 ac` tax roll and `27,814.69 ac` TIGER UTM (`IoU = 0.88277`, `88.87%` covered; remainder is Embden/Sandy/Hancock/Fahi/Mud/Boynton Ponds, Kennebec & Carrabassett Rivers, roads, and Maine Central railroad)
- **Area ratio** (`taxacres >= 0.5 ac`, `n=1,286`): median `0.9997`, within ±10% `81.3%`, ±20% `87.4%`, ±35% `90.1%`
- **Topology**: `0` invalid, `0` empty, `0` pairwise overlaps `> 0.5 m²`

## Caveats / Follow-up

- **Map vintage gap (2019 vs 2026)**: The town's downloadable tax maps are dated April 1, 2019, while the commitment book is August 28, 2026. `69` post-2019 split accounts are attached to their parent parcels via `secondary_accounts` (`link_type = "parent_split"`) until Embden publishes updated tax maps.
- **4 unlinked 2026 accounts**:
  - `acct=1601` (`New England Clean Energy Connect`, `$39,924,100`): utility transmission corridor with no map/lot or acreage in the commitment book.
  - `acct=1089` (`009-050`, `0.74 ac`, `723 KENNEBEC RIVER ROAD`): label `50` sits in the river/edge outside the parcel cluster on `Map-09`.
  - `acct=1508` (`034-012-002`, `1.46 ac`, `PERKINS ROAD`) and `acct=1617` (`034-012-002-001`, `1.46 ac`, `SOUTH SHORE DRIVE`): post-2019 splits whose parent `34-12` is not separately labeled on `Map-34`.
- **Documented typo**: `acct=894` (`034-0515`, `1.79 ac`, `40 LOON ROAD`) is matched to `34-51` (`1.83 ac`) with `tax_roll_match = 'loose'`.
- **Interior holes**: `24-UNL-0` (`9.89 ac`, Pine Bluff Campground common land) retains 24 genuine interior holes (`0.04–0.14 ac`) occupied by individual campsite lots `24-1-1`..`24-1-32`. Three small holes (`6-47-5` `0.78 ac`, `12-10` `0.95 ac`, `22-UNL-3` `0.59 ac`) reflect small enclosed features/ponds in the source vectors.
- **61 unmatched labeled parcels**: primarily exempt/town/utility parcels (e.g., `10-21` `433 ac`, `9-65` `421 ac`, `9-34` `122 ac`, `12-1` `119 ac`, `12-20` `83 ac`, CMP corridor slices on Maps 03/09/12 whose 540.57 ac tax roll entry sits under `6-2`), plus minor 2019–2026 numbering shifts.
