# Stetson, Maine — Plat-Map Digitizer (`acquire.stetson_me`)

## Overview
Digitized parcel layer for the Town of Stetson, Penobscot County, ME (`GEOID 2301974055`, `cousubfp 74055`) combining the 12 rural sheets (Maps 1–12, 1"=500') and 5 village/lake inset sheets (Maps 51–55, 1"=100') joined to the 2026/2027 Real Estate Tax Commitment Book PDF.

## Sources Verified (checked 2026-12-27)
- **Tax Maps (2014, latest available):** `http://www.stetsonmaine.net/taxmaps.html` (`Stetson_4_20_10/`, 18 PDFs: `1.pdf`–`12.pdf`, `51.pdf`–`55.pdf`, `Index.pdf`).
  - All 18 remote PDFs have `Last-Modified: Fri, 13 Nov 2020 18:32:12–22 GMT` and exact byte-for-byte identical `Content-Length` to `data/stetson/raw/`.
  - `https://www.maineassessment.com/stetson` hosts the identical `Stetson Tax Maps 2014 Index` (`247,015` bytes) and `Index Map 1 to 55` (`3,072,341` bytes), uploaded `2026-10-16`.
- **Tax Commitment Book (2026/2027, latest available):** `https://www.maineassessment.com/_files/ugd/85f57f_e5683559dcc84783b258e2ddfdb042da.pdf` (`2027 Real Estate Commitment Book Map and Lot (4/1/2026)`, printed header `2026/2027 TAXES`, created `2026-10-16 10:10:09 EDT`, `445,408` bytes, `189` pages).
  - Exact byte-size match to local `data/stetson/reference/stetson_commitment_maplot.pdf`.
  - Exact penny-for-penny reconciliation against Final Totals on page 189: Land `$39,685,600`, Building `$74,654,900`, Exempt `$6,621,250`, Assessment `$107,719,250`, Tax `$1,863,544.11` (`1,042` accounts; `1,041` parcel accounts + `1` utility `000-000` Central Maine Power Co. at `$2,447,300`).
- **Other portals checked (no Stetson data):** `http://hamlinassociatesinc.com/`, `https://www.jeodonnell.com/`, `https://www.nmgis.com/`, Maine GeoLibrary `Maine_Parcels_Organized_Towns/FeatureServer/10` (`count=0`), ArcGIS Online search for Stetson parcels/tax maps (0 results).

## Pipeline & Key Updates (2026-12-27)
Run from `src/me_stetson/`:
1. `parse_tax_roll.py` — Parses the 2026/2027 commitment PDF and verifies exact penny reconciliation. Fixes applied:
   - Inherit hyphenated sublot prefix across `&` in `expand_map_lots()`: `011-003-2&3` (`acct=432`, Kozerow, `$293,350`) now expands to `11-3-2` and `11-3-3` instead of wrongly overwriting `11-3` (restoring `11-3` to true owner `acct=846`, Lyon & Walker, `51.6 ac`); `004-028-6& A3` (`acct=1043`) now expands to `4-28-6` and `4-28-A3`.
   - Attach all 20 situs-verified leased-land / mobile-home / building-on-land-of unit-only accounts (`-Z`, `-Z1`, `-Z3`, `-Z4`, `-1Z2`, `-AZ`, `-A2Z`, `-AZ3`, `-01Z`, `-02Z`, `-05Z`, `-15Z`, `-D1Z`, `-10Z`, `-01-ON`; `$1,096,000`) to their exact host parcel inside `secondary_accounts` (`is_unit_only=True`, keeping the landowner as primary).
   - Attach all 4 undivided 1/4-interest share accounts on Lot `53-25` (`053-025-10`–`-40`, `152 Everetts Ln`, `$11,900` total) to unmatched polygon `53-25` (`acct=73` primary, `-10`/`-20`/`-30` secondary).
2. `build_topology.py` — Shared-arc Euclidean Voronoi coverage (`1.5 m/px`, `d_max=18.0 m`, water-masked, `simplify_tol=2.0 m`). Fixes applied:
   - `_apply_seed_patches()` splits `map_5` parcel `151` (`5-27-2`) along the fitted `481'` diagonal wall (`y = 0.87351*x - 2821.24`) into `5-27-2` (`28 Lapoint Rd`, `6.01 ac` calc vs `5.16 ac` roll) and `5-27-3` (`22 Lapoint Rd`, `3.57 ac` calc vs `2.83 ac` roll, `$160,000`).
   - Adds Birch Island `7-43` (`$15,300`) from the exact Pleasant Lake interior ring in `stetson_water.geojson`, Bus Rd waterfront lots `7-45` (`$64,300`), `7-46` (`$36,700`), `7-48` (`$54,800`) traced from `map_7.png`, and Cobbs Rd wedge `8-27` (`$43,100`) traced from `map_8.png`.
   - `PARCEL_ALIASES` (`tax_roll_match='loose'`): binds `51-4` → `051-001` (`$136,700`, verified by E911 `35 LAKINS RD` strictly inside `51-4`), `2-6` → `002-006-01` + `002-006-2` (`$65,000`, `67.97 ac` vs `61 ac` map), `9-P/O 10-13A` → `10-13-A`, and `9-P/O 10-7` → `10-7`.
3. `validate.py` — Independently validates geometry, topology, E911 proximity, area ratios, and linkage; writes `qa/stetson/validation_report.json`.
4. `render_qa.py` — Renders hole-aware `PathPatch` QA plots: `qa/stetson/final_parcels.png`, `qa/stetson/final_lake_zoom.png`, and `qa/stetson/patch_verification.png`.
5. `load_db.py` — Loads `output/stetson/parcels.geojsonl` into `acquire.stetson_me` with `id integer primary key` (non-serial).

## Validation Metrics (`qa/stetson/validation_report.json`)
| Metric | Before | After |
| --- | ---: | ---: |
| Parcels | 1,024 | **1,030** |
| Invalid / empty geometries | 0 | **0** |
| Overlaps > 1 m² | 0 | **0** (max 0.00 m²) |
| Total acres (% of ALAND 22,407.71 ac) | 21,894.03 (97.71%) | **21,895.36 (97.71%)** |
| TIGER containment | 100.0000% | **100.0000%** |
| Water overlap | 32.20 ac | 32.27 ac |
| E911 inside / ≤25 m (of 569) | 555 (97.5%) / 567 | **555 (97.5%) / 567** |
| Parcels linked to tax roll | 963 / 1,024 (94.0%) | **975 / 1,030 (94.7%)** (`exact=969`, `loose=6`) |
| Parcel accounts linked (of 1,041) | 959 (92.1%) | **992 (95.3%)** |
| Assessment linked (total / non-utility) | $100,102,550 (92.93% / 95.09%) | **$101,786,350 (94.49% / 96.69%)** |
| Unlinked non-utility accounts | 82 | **49** (`$3,485,600`) |

## Remaining Unlinked Accounts (50 total)
- **1 utility account (`$2,447,300`):** `000-000` Central Maine Power Co. (distribution property, no parcel polygon).
- **48 post-2014 subdivision/split child accounts:** Their parent 2014 map polygons are already linked (e.g., `007-024-B`/`C` inside `7-24`, `008-006-E3` inside `8-6-E1`, `012-027-02`/`02-01` inside `12-27-1`, `008-032-11` inside `8-32`, `001-015-08-1`/`-2` inside `1-15-8`, etc.). Splitting those without newer tax maps would require fabricating boundaries not drawn on the 2014 sheets.
- **1 small account not drawn on the 2014 map:** `012-029` (`$9,500`, `2.0 ac`, Billings Rd, Merrill).

Full list of remaining unlinked accounts is recorded in `qa/stetson/validation_report.json`.
