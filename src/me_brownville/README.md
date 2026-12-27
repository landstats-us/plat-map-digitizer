# Brownville, Maine (`acquire.brownville_me`)

Pure-vector digitization of the Town of Brownville, Piscataquis County, Maine (`county_geoid=23021`, `cosbidfp=2302108325`) from born-digital Esri ArcGIS Pro 3.6.1 GeoPDF tax maps (`Assessment date: April 1, 2025`, print date `03/16/2026`, updated by LatLong Logic, LLC) linked to the 2026 Real Estate Tax Commitment Book (`04/01/2026`).

## Sources

- **Municipal tax info page**: <https://www.brownville.org/tax-information>
- **Index map**: `data/brownville/raw/index_map.pdf` (1"=1,750' Esri ArcGIS Pro GeoPDF with 22 `Mapindex` tile polygons)
- **Tax maps**: `data/brownville/raw/map_01.pdf` .. `map_22.pdf` (Maps 1–12 at `1"=500'`, village/junction inset Maps 13–22 at `1"=100'`, all GeoPDFs with `/VP` `/Measure` affine transforms in `NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet`)
- **2026 Real Estate Tax Commitment Book**: `data/brownville/raw/2026_re_commitment_book.pdf` (1,292 accounts, mil rate `15.500`, reconciled exact dollar-for-dollar: Land `$33,803,000`, Building `$98,475,700`, Exempt `$16,564,600`, Assessment `$115,714,100`, Tax `$1,793,568.55`)
- **Owners by Map/Lot report** (cross-check): `data/brownville/raw/owners_by_map_lot.pdf` (`12/16/2026`)
- **Reference boundary**: `data/brownville/reference/brownville_boundary.geojson` (`public.scratch_me_cousub` where `cosbidfp = '2302108325'`, `28,374.5` ac UTM / `28,397.2` ac geodesic)

## Pipeline (`src/me_brownville/`)

1. `parse_tax_roll.py` — parses `2026_re_commitment_book.pdf` via `pdftotext -layout` into `data/brownville/work/tax_roll_2026.json` and verifies exact dollar-for-dollar reconciliation against printed `Final Totals`. Handles combined `&` map-lot codes (`001-034&035`, `019-020&29A`, etc.).
2. `georef.py` — extracts exact ArcGIS Pro 3.6.1 `/VP` GeoPDF affine transforms (`EPSG:26919`, max residual `0.024–0.290 m`) for `index_map.pdf` and `map_01..22.pdf`, plus the 22 zero-overlap `Mapindex` tile polygons from `index_map.pdf`.
3. `extract_vector.py` — strips heavy `SHZoning` / `New Group Layer` Form XObjects in-memory (~0.02–0.06s per sheet), polygonizes `Parcels`, `Parcels (Outside)`, `Roads (Parcels)`, `Water (Parcels)`, `Railroads (Parcels)`, and `Adjacent_Twps` across each sheet's full `Tax Map` viewport (`vp_poly`), excludes water/road/railroad/adjacent-town masks, assigns exact red `#E60000` vector labels (`Parcel_ID_Anno` / `Part_of_Lot_Anno`), merges multiline `P/O` labels, and propagates across `Misc_Lines` black `w=0.8` tie-hooks.
4. `clip_merge.py` — merges all 22 sheets hierarchically (Tier 0: `1"=100'` own-sheet, Tier 1: `1"=500'` own-sheet, Tier 2: same-sheet lowercase `p/o`, Tier 3: cross-sheet `P/O` inside `Mapindex[s]`, Tier 4: remaining unlabeled tile faces `>= 100 m²`), dissolves multi-piece `P/O` lots by `canonical_key`, fills tiny enclosed numeric holes (`<= 100 m²`), joins `tax_roll_2026.json` (primary + `secondary_accounts` JSONB for building-only `Z`/`99`/`98`, mobile-home park, tower, utility, combined, and post-April-2025 splits), and enforces zero pairwise overlap after WGS84 roundtrip.
5. `validate.py` — writes `qa/brownville/validation_report.json` and `qa/brownville/final_parcels_vs_tiger.png`.
6. `load_db.py` — loads `output/brownville/parcels.geojsonl` into `acquire.brownville_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Summary (`qa/brownville/validation_report.json`)

- **Features**: `1,314` (`1,247` exact primary tax-roll matches, `0` loose matches, `11` unmatched labeled parcels, `56` unlabeled/UNK faces including village alleys and `12-UNL-719`)
- **Tax accounts linked**: `1,290 / 1,292` (`99.85%`; primary + `secondary_accounts`)
- **Total calcacres**: `27,433.56 ac` (GRS80 geodesic) vs `27,505.76 ac` tax roll (`-0.26%`) and `28,374.49 ac` TIGER boundary (`IoU = 0.95115`, `95.84%` covered; remainder is roads, railroads, Pleasant River, and ponds)
- **Area ratio** (`taxacres >= 0.5 ac`, `n=828`): median `1.0027`, within ±10% `61.1%`, ±20% `80.8%`, ±35% `90.6%`
- **Topology**: `0` invalid, `0` empty, `0` pairwise overlaps `> 0.5 m²`; only `2` interior holes `> 10 m²` (real ponds inside `2-75` [`22.79 ac`, Abbee Pond] and `6-14` [`23.61 ac`])

## Caveats / Follow-up

- **2 unlinked 2026 accounts**:
  - `10-14-2-3` (`1.87 ac`, `412 DAVIS ST`, `AMES, KEITH N II`): likely corresponds to unmatched Map 10 face `10-14-2` (`0.85 ac`) and/or `10-14-3` (`3.47 ac`).
  - `1-86-2` (`0.25 ac`, `PLEASANT ST`, `WOOD, PAUL A & ANNA K`): label sits `25.2 m` outside an unlabeled sliver near the Milo town line on `map_01`.
- **11 unmatched labeled parcels**: `1-83-3-B`, `2-19-2`, `4-59-A`, `4-59-B`, `6-3-2`, `6-7-A`, `7-47-3`, `10-14-2`, `10-14-3`, `16-45-1`, `18-79` (likely unassessed/exempt, historic combined-lot labels, or minor map/roll numbering discrepancies).
- **Unsplit multi-label faces**: 16 faces contain multiple distinct red labels with no drawn interior boundary on the April 1, 2025 PDF (e.g., `1-38-1 | 38-2`, `4-29 | 30`, `6-15..15-6`, `P/O 5-16 | P/O 5-16-A`); sibling tax accounts are attached cleanly under `secondary_accounts`.
- **Post-April-2025 splits**: `1-11-A`/`1-11-B`, `2-27-2C`, `20-1-A`, `5-12-2B`, `6-13-B`, and `7-34-A` are linked under their parent parcel's `secondary_accounts` JSONB until the town publishes updated 2026 tax maps.
