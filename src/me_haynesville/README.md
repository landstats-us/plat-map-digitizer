# Haynesville, Maine (`acquire.haynesville_me`)

Vector tax-map digitization and 2026 commitment-book join for the **Town of Haynesville, Aroostook County, Maine** (`county_geoid=23003`, `cosbidfp=2300332195`).

## Sources

- **Official website**: https://haynesvilleme.gov/
- **2026 Tax Maps (CAI Technologies / ArcGIS Pro 3.5 GeoPDFs, revised April 1, 2026)**: https://haynesvilleme.gov/2026-tax-maps
  - `2026_Tax_Map_INDEX.pdf` (`Production_Index`, `max_resid = 0.249 m`)
  - `2026_Tax_Map_1.pdf` (`1" = 1000'`, `max_resid = 0.059 m`)
  - `2026_Tax_Map_2.pdf` (`1" = 1000'`, `max_resid = 0.056 m`)
  - `2026_Tax_Map_3.pdf` (`1" = 500'`, `max_resid = 0.270 m`)
  - `2026_Tax_Map_4.pdf` (`1" = 500'`, `max_resid = 0.295 m`)
  - `2026_Tax_Map_5.pdf` (`1" = 200'`, `max_resid = 0.303 m`)
- **2026 Real Estate Tax Commitment Book (By Map and Lot, TRIO, 38 pages, 213 accounts)**: https://haynesvilleme.gov/tax-commitments
  - Column totals reconciled to printed `Final Totals` to the exact penny (`land=$13,757,010`, `building=$5,874,240`, `exempt=$856,000`, `total=$18,775,250`, `tax=$276,935.04`, `sum_acres=26,974.2`).
- **Maine Statewide Organized Towns Parcels FeatureServer**: checked (`0` Haynesville features as of 2026-12-27).
- **Town boundary reference**: `public.scratch_me_cousub` (`cosbidfp = '2300332195'`, `26,811.31` ac).

## Pipeline

```bash
python3 src/me_haynesville/parse_tax_roll.py     # -> data/haynesville/work/tax_roll_2026.json
python3 src/me_haynesville/extract_georef.py     # -> georef.json, map_index_tiles.json, extracted_sheets.json
python3 src/me_haynesville/clip_merge.py         # -> output/haynesville/parcels.geojsonl & haynesville_parcels.geojson
python3 src/me_haynesville/validate.py           # -> qa/haynesville/validation_report.json & final_parcels_vs_tiger.png
python3 src/me_haynesville/load_db.py            # -> acquire.haynesville_me (id integer primary key)
```

### Method Notes

1. **GeoPDF transforms (`extract_georef.py`)**: Exact Esri ArcGIS Pro `/VP` `/Measure /Subtype /GEO` viewports in `NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet`, projected to EPSG:26919 (NAD83 / UTM 19N) with max corner residuals `0.056–0.303 m`.
2. **Vector polygonization**: Noded from `ParcelLines` (solid `0.85`/`1.45` and dashed `0.85` lot/lease lines), `Town Boundary`, `WaterLines`, `WaterPolys`, and `INDEX` `IndexDisplay` sheet tiles (plus Bell Field River Road dashed `MiscLines` on Map 2). GEOS `union_all` snap-rounding (`0.05 m`, `0.25 m` on Map 4) and `2.0 m` dangling-endpoint bridging close sub-meter CAD undershoots without distorting lot vertices.
   - Map 1 lot `4-2`: closes the 3-sided dashed `(L)` leased-lot box along the Map 1/Map 2 tile boundary so its leader line stays inside `4-2` (`0.70 ac`) instead of leaking into `P/O 2-8`.
   - Map 2 `11-2`/`11-4`: closes the `~15 m` gap where the West Branch Mattawamkeag River `WaterPoly` terminates just south of the Forkstown town line.
3. **Leader-line label assignment**: Embedded `Arial-BoldMT` lot tokens assigned via `ParcelText` elbow leaders (`len(items) >= 2`) anchored to filled black dots or `ESRIDefaultMarker` `!` glyphs (Map 2), then direct containment, plus `P/O` text labels.
4. **Split-lot resolution & zero-overlap guard (`clip_merge.py`)**: Brook/road/pipeline-split portions verified by `Z` tie-bars and `P/O` labels (e.g., `P/O 2-8` across Map 1/2, `P/O 2-14` & `P/O 2-12` on Map 2, `2-10` tied to `2-9`, road-split `3-7`, `3-11`, `3-13`, `3-14-1`, and wetland-split `5-25`) are dissolved as `MultiPolygon`s. Clipped to the TIGER `cousub` boundary with strict zero-overlap enforcement in both UTM and rounded WGS84 output coordinates (`ndigits=8`), plus an interior-hole sliver guard (`< 200 m²` holes removed unless occupied by an embedded parcel such as `4-2-2`).

## Validation Summary (`qa/haynesville/validation_report.json`)

- **Parcels**: `257` (`12` Map 1, `36` Map 2, `60` Map 3, `119` Map 4, `30` Map 5)
- **Tax-roll linkage**: `210 / 210` (`100.0%`) non-utility 2026 accounts linked (`214` parcel rows have a primary account; 3 utility distribution-line accounts `99-06..99-08` have no parcel geometry)
- **Topology**: `0` invalid, `0` empty, `0` duplicate `parcelid`s, `0` overlap pairs (`0.000 m²`)
- **Boundary fit**: `IoU = 0.9796`, coverage `97.96%` of `26,811.31` ac (remaining ~2% is the Mattawamkeag River channel and road rights-of-way)
- **Acreage**: `sum(calcacres) = 26,263.1` ac vs `sum(taxacres) = 26,974.2` ac; single-parcel `area_ratio` median `1.008`, IQR `[0.950, 1.083]`

## Caveats & Follow-up Notes

- **5 combined tax accounts** (`002-002&004`, `002-012&014`, `004-001 & 003-016`, `004-010-1 & 2`, `004-028-004&5`) link to both constituent parcel rows (`tax_roll_match = 'exact_combined'`), with `area_ratio` computed using their summed `calcacres`.
- **`005-004-0011` -> `5-4-1`**: Commitment book prints `005-004-0011` (`0.38 ac`) for Map 5 lot `4-1` (`0.43 ac`).
- **`004-011-003` -> `4-11-1` (`secondary_accounts`)**: `4-11-3` (`3.00 ac`, McLaughlin) is not drawn separately on Map 4; `4-11-1` (`2.00 ac`, same owner) measures `5.00 ac` on the map (`2.00 + 3.00 ac`).
- **`1-5-1` / `1-5-5`**: Map 1 shows `5-1` and `5-5` without a solid divider; `001-005-001` is absent from the 2026 tax roll, so the combined polygon is assigned to `1-5-5`.
- **`3-20-1`**: Extracted from the greyed inset corner of Map 4 (`0.45 ac` vs `0.50 ac`, zero overlap with Map 3).
- **`4-35-1`**: Trimmed along the open East Branch Mattawamkeag River channel below `y = 5078750` (`20.20 ac` vs `12.50 ac`).
- **Notable deed-vs-map discrepancies** left faithful to the PDF linework: `4-2` (`3.48 ac` vs `38.40 ac`; adjacent unassessed `4-2-1` is ~35 ac), `4-35` (`10.81 ac` vs `50.20 ac`), `5-1` (`1.05 ac` vs `4.86 ac`), `1-5-2` (`0.70 ac` vs `4.15 ac`).
- **Unmatched parcels (`43`)**: Municipal/exempt (`M`) lots (`2-8M`, `3-14-3M`, `3-26M`, `5-5M`, `5-18M`, `5-21M`, `5-27M`) and unassessed subdivision/open lots (including `2-7`, `3-1-4..6`, `3-22`, `3-23-3`, `3-33-2`, `4-2-1`, `4-15-1`, `4-30`, `4-34-1..3`, `4-37`, `4-40-1..21` except `4-40-9`, `4-41-8`, `5-2`).
