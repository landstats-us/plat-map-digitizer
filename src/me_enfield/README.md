# Town of Enfield, Maine (`acquire.enfield_me`)

Official town GIS vector parcels joined to the 2027 Real Estate Tax Commitment Book for **Enfield, Maine** (`county_geoid=23019`, `cosbidfp=2301923620`, Penobscot County).

## Sources

- **Town website:** `https://www.enfieldmaine.org/`
- **Property & Zoning Maps page:** `https://www.enfieldmaine.org/government/code_enforcement/property_and_zoning_maps.php`
- **ArcGIS Experience Builder viewer:** `https://experience.arcgis.com/experience/8cb6477518fe4a48867bc9ec14892b12`
- **ArcGIS Web Map:** `https://enfieldme.maps.arcgis.com/home/item.html?id=1ddca776b57f485897a5d070d4636d5a`
- **Authoritative parcel FeatureServer (used):** `https://services8.arcgis.com/jqm5HC8ZxsAxibf0/arcgis/rest/services/Enfield_Parcels_2025/FeatureServer/0` (layer `EnfieldParcels2026_Joined`, 1,465 polygons, native `EPSG:26847` NAD83 / Maine East ftUS, exported to `EPSG:4326` GeoJSON in `data/enfield/raw/enfield_parcels_2026.geojson`)
- **Archival PDF tax maps (downloaded for reference only):** `https://www.enfieldmaine.org/Documents/Government/Property%20and%20Zoning%20Maps/Property%20tax%20maps%202021.pdf` (31 scanned pages, April 1, 2021 — older than the official GIS FeatureServer)
- **Tax billing page:** `https://www.enfieldmaine.org/government/tax_collector/property_tax_billing.php`
- **2027 Real Estate Commitment Book (used):** `https://www.enfieldmaine.org/Documents/Tax%20Collector/2027%20RE%20CommitmentBook.pdf` (247 pages, committed August 18, 2026, mil rate 16.900, printed August 19, 2026)
- **TIGER town boundary:** `public.scratch_me_cousub` (`cosbidfp = '2301923620'`, 21,116.44 ac)

## Pipeline

Run from `src/me_enfield/`:

```bash
python3 parse_tax_roll.py   # Parse 2027 RE commitment book; verify exact $ reconciliation
python3 clip_merge.py       # Clean official GIS parcels, enforce 0 overlaps + hole guard, join roll
python3 validate.py         # Validate geometry/overlaps/holes/linkage, render QA PNG & JSON report
python3 load_db.py          # Load acquire.enfield_me (id integer primary key)
```

## Cleaning & Topology Rules

1. Repaired 1 self-intersecting polygon (`OID 808`, `015-055-B`) via `make_valid` + `buffer(0)`.
2. Dropped 2 non-parcel `ROAD` ROW strips (`OID 1463`, `1464`); retained 3 exempt `CEMETERY` polygons (`OID 801`, `803`, `1304`) as `CEMETERY-1..3`.
3. Collapsed 28 stacked secondary `-ON`/`-0N`/`ON` building-on-leased-land and duplicate geometry rows (`003-002` ×4, `019-028` ×4, retired `018-034-00B` on `018-034`, and misjoined `OID 1416` `009-007` stacked on `005-040-B`), preserving every secondary 2027 tax-roll account in `secondary_accounts` JSONB (including `acct 1123` `009-007` on `5-40B`).
4. Carved 2 strictly contained child parcels out of parent polygons (`9-1` out of `9-2`; `5-5-1A` out of `5-5A`).
5. Unioned disjoint multi-part polygons sharing the same canonical map-lot key (`9-3`, `12-1`, `5-30L`, `5-30J`, `3-1C`) into single `MultiPolygon` rows.
6. Resolved 48 tiny boundary slivers (`192.4 m²` total in UTM) plus 4 WGS84 rounding overlaps (`<= 2 m²`) by subtracting overlaps from the larger polygon; wrote GeoJSONL at 8-decimal precision (`~1 mm`).
7. Absorbed 25 microscopic interior-hole slivers (`<= 25 m²`) into the adjacent parcel with the longest shared boundary; left larger real gaps/ponds/road ROWs open.
8. Joined 2027 commitment book by `canonical_key`, with account-number fallback (links `acct 1304` `SHERMAN HEIGHTS, LLC` -> `002-021-A`, whose book row omits map-lot).

## Validation Summary

- **Output table:** `acquire.enfield_me` (`1,427` rows, `0` duplicate `parcelid`, `0` invalid/empty)
- **Overlaps > 1 m²:** `0` (`max = 0.00 m²`)
- **Interior holes:** `<= 25 m²` slivers = `9` (post-UTM/WGS84 union), `> 25 m²` = `10` (`0.046–4.123 ac`, real ponds/gaps/ROWs)
- **Total parcel area:** `17,313.47 ac` / `21,116.44 ac` TIGER town (`81.99%`; open interior is Cold Stream Pond)
- **TIGER containment:** `99.7580%` (authoritative town GIS boundaries preserved unclipped)
- **2027 commitment book reconciliation:** exact dollar-for-dollar (`$137,757,300` land + `$143,952,000` building - `$11,256,100` exempt = `$270,453,200` assessment, `$4,570,659.08` tax)
- **Tax-roll linkage:** `1,379 / 1,385` distinct lots (`99.57%`), `1,400 / 1,406` non-utility accounts (`99.57%`), `1,400 / 1,408` total accounts (`99.43%`)
- **Assessed value linked:** `$256,028,200 / $257,037,300` non-utility (`99.61%`), `$256,028,200 / $270,453,200` total (`94.67%`; `$13.42M` is 2 utility/power-line accounts: Versant Power & Maine Electric Power)
- **Area ratio (`calcacres / taxacres`):** `n=1,419`, median `1.004`, p10 `0.800`, p90 `1.273`, within ±25%: `85.5%`
- **Match breakdown:** `1,378` exact, `1` account fallback, `45` GIS-only exempt/cemetery, `3` unmatched GIS-only (`2-12`, `2-17`, `16-32A` — no owner/account in GIS)

## Caveats / Follow-up

- **8 unlinked 2027 commitment-book accounts:**
  - 2 utility accounts (`acct 25` Versant Power `$9.41M`, `acct 30` Maine Electric Power `$4.00M`, `situs=VARIOUS`, no map-lot)
  - 5 April 2026 splits not yet split in the Spring 2025 GIS snapshot (`acct 1786` `006-011-00A`, `acct 1787` `001-013-00G`, `acct 1791` `006-002-00A`, `acct 1797` `009-002-00A` split from `9-2`, `acct 1799` `005-040-B1` split from `5-40B`)
  - 1 missing lot in GIS (`acct 379` `014-010`, `0.50 ac`, `$31,300`, `S AND B - WEST ENFIELD, LLC`)
- **Misjoined GIS stack:** `OID 1416` in the town's FeatureServer carries `PID=005-040-B` with `Map_Lot=009-007` and `Account_Number=1123` (`0.17 ac` Cold Stream Pond). It was collapsed onto `5-40B` with `acct 1123` preserved in `secondary_accounts` so zero tax value is lost and zero overlap remains.
- **3 unattributed GIS polygons:** `2-12` (`1.16 ac`), `2-17` (`20.54 ac`), and `16-32A` (`0.60 ac`) have no `Account_Number` or `Owner_s_Name` in the town GIS and no match in the 2027 commitment book (likely exempt/common/wetland tracts).
- **QA artifacts:** `qa/enfield/final_parcels_vs_tiger.png`, `qa/enfield/validation_report.json`.
