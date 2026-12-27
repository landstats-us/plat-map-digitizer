# Otis, Maine (`acquire.otis_me`)

Official municipal parcel layer and 2027 Real Estate Tax Commitment Book ingestion pipeline for the **Town of Otis, Hancock County, Maine** (`county_geoid=23009`, `cosbidfp=2300955890`).

## Sources

- **Town website**: `https://townofotis.com/`
- **ArcGIS FeatureServer**: `https://services6.arcgis.com/sUTGVJQpZEsbqdVy/arcgis/rest/services/otis_parcel_2025_Final/FeatureServer/0`
  - Service item: `638a0e8e95f54364b2843f800a83742b` (`otis_parcel_2026_Final`, owner `TownofOtis`, layer `otis_parcel_2026_FinalFile_Joined`, data modified `2026-11-19`)
  - Raw features: `1,101` (downloaded to `data/otis/raw/otis_parcels_raw.geojson`, native SR WKID `102388`/`6348`, queried in `EPSG:4326`)
- **2027 Real Estate Tax Commitment Book PDF**: `https://townofotis.com/wp-content/uploads/2026/10/2027-Commitment-Map-Lot.pdf`
  - Generated `2026-10-29`, 195 pages, ActiveReports 11 vector text (`data/otis/raw/2027_commitment_map_lot.pdf`)
  - Exact dollar-for-dollar reconciliation against printed Final Totals (page 195):
    - Land: `$149,868,900`
    - Building: `$75,112,400`
    - Exempt: `$4,050,960`
    - Taxable Assessment: `$220,930,340`
    - Tax: `$2,341,861.54`
  - Note: All `1,037` accounts present in both the FeatureServer and the 2027 commitment PDF match identically across `Land_Val`, `Bldg_Val`, `Exempt`, `Taxable`, `Acres`, and `Map_Lot` (`0` diffs).
- **Town boundary reference**: `public.scratch_me_cousub` (`cosbidfp='2300955890'`, `18,290.44` acres TIGER boundary)

## Pipeline

Run from `src/me_otis/`:

```bash
python3 fetch_reference.py      # TIGER boundary, neighbors, Overture roads & water
python3 fetch_featureserver.py  # Live FeatureServer GeoJSON + 2027 commitment PDF
python3 parse_tax_roll.py       # Parse PDF -> data/otis/work/tax_roll_2027.json (verifies exact $)
python3 clip_merge.py           # Clean geometries & reconcile -> output/otis/parcels.geojsonl
python3 validate.py             # QA checks, validation_report.json, final_parcels_vs_tiger.png
python3 load_db.py              # Load into acquire.otis_me (id integer primary key)
```

## Cleaning & Reconciliation Notes

1. **Null / unlabeled features**: Dropped `1` null-geometry record (`OID 802`) and `29` unlabeled no-account polygons (`14` fully inside attributed parcels, `12` narrow ROW/edge slivers including a `16.23`-acre road strip `OID 1088`, and `3` tiny Burnt Pond islands). Retained the `4` labeled `Common` polygons (`U07-051`, `U05-COMMON-1`, `U05-COMMON-2`, `U03-COMMON-1`).
2. **Invalid raw geometries**: Repaired `7` invalid polygons in `EPSG:26919` via `buffer(0)`.
3. **`MAP_BK_LOT` priority join fixes**: Resolved `4` GIS table-join mismatches deterministically by preferring `MAP_BK_LOT` when it matches a 2027 commitment-book canonical key:
   - `OID 1067` (`0U6-008-001`, joined to `U06-008` / acct `468`) -> `U06-008.1`, acct `1113`
   - `OID 1022` (`0R5-002-002`, joined to `R05-002.01` / acct `511`) -> `R05-002.2`, acct `1114`
   - `OID 1023` (`0R5-002-007`, joined to `R05-002.01` / acct `511`) -> `R05-002.7`, acct `1115`
   - `OID 718` (`0R3-009-000`, `106.14` ac, joined to `R03-003` / acct `805`) -> merged into `R03-009`, acct `849` (bringing `R03-009` from `326` ac to `432` ac vs `419` taxed acres)
4. **Stacked secondary accounts**: Collapsed `17` alpha-suffixed stacked polygons (`R06-005B`, `R10-025A`, `R10-034.2A`, `R11-001A`, `R11-003A`, `U01-030A/B/C`, `U01-033A`, `U02-037A`, `U02-046A/B/C/D`, `U03-007A/B`, `U05-005A`) onto their base parcel's `secondary_accounts` JSONB array.
5. **Multi-part unions**: Unioned `6` disjoint multi-part parcel groups (`R11-100` Versant Power x7, `U01-020` x4, `R03-009` x2, `R11-003` x2, `R12-013.6` x2, `U09-110` x2) into single `MultiPolygon` rows.
6. **Tax-exempt GIS-only parcels**: Retained all `14` tax-exempt properties (`13` Town of Otis + Otis Baptist Church; `$6,717,700` gross exempt value, `$0` taxable) omitted from the taxable commitment book.
7. **Schema convention**: `total_value` stores **taxable assessment** (`land_value + building_value - exempt_value`), matching `me_rome` / `me_enfield` and the PDF's `Assessment` column.
8. **Topology cleanup**: Resolved all overlaps `> 0.01 m²` in `EPSG:26919` by subtracting intersections from the larger-area polygon (preserving smaller subdivided lots such as `R12-013.7` / `R12-013.6` inside `R12-026`, `R03-001.1` inside `R03-001`, and `U04-033` inside `R04-005`) and absorbed `10` interior-hole cracks `<= 25 m²`. Coordinates are written with `1e-9` degree precision to preserve topology across WGS84 round-tripping.

## Output & Verification

- Table: `acquire.otis_me` (`1,041` rows across `22` map sheets `R01`–`R13`, `U01`–`U09`)
- GeoJSONL: `output/otis/parcels.geojsonl` + per-sheet files in `output/otis/sheets/`
- QA artifacts: `qa/otis/validation_report.json`, `qa/otis/final_parcels_vs_tiger.png`
- Coverage: `16,429.95` ac (`89.83%` of `18,290.44` ac TIGER town; excluded water is mainly Beech Hill Pond, Green Lake corner, Springy Pond, and Burnt Pond). `99.38%` containment inside TIGER boundary.
- Reconciliation: `1,040 / 1,040` (`100.00%`) 2027 commitment-book accounts, `$220,930,340 / $220,930,340` (`100.00%`) taxable value, `$2,341,861.54 / $2,341,861.54` (`100.00%`) tax.
- Area ratio (calc / taxed acres): median `1.010`, p10 `0.780`, p90 `1.356`, `81.0%` within `±25%`.
- Topology QA (`EPSG:26919` + PostGIS): `0` invalid, `0` empty, `0` duplicate `parcelid`s, `0` overlaps `> 1 m²` (`4` round-trip edge slivers between `0.010` and `0.0216 m²` after `1e-9°` WGS84 serialization), `0` per-parcel interior holes `< 25 m²` (union has `64` microscopic rounding cracks `< 0.13 m²`).
