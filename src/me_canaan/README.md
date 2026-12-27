# Canaan, Maine (`me_canaan`)

Pure-vector digitizer for the **Town of Canaan, Maine** (Somerset County,
`county_geoid=23025`, TIGER cousub `2302509935`, `26,939.97 ac` in `EPSG:26919`)
from the official 29-page **AutoCAD 2022/2023 born-digital vector tax-map PDF**
(`Tax Maps Full Set`, May 2023, prepared by Central Maine Surveying 1979 and
updated by R.J. Butler), linked to the **2026 Real Estate Tax Commitment Book**
(`08/11/2026`, TRIO / ActiveReports, mil rate `11.400`).

## Sources

- **Official website:** <https://www.townofcanaan.com>
- **Property Taxes & Tax Maps page:** <https://www.townofcanaan.com/1207/Property-Taxes>
- **Tax Maps Full Set (PDF, 29 pp, OCG layers preserved on Index sheets):**
  <https://www.townofcanaan.com/DocumentCenter/View/326>
  - `p02` (`Index 1`, `1"=1320'`), `p05` (`Index All`, `1"=2640'`, `/VP` `36.664 ft/pt`) with embedded `_GIS-E911RDS`, `_GIS-HYD24P`, `Town Boundary`, and `Tax Map Boundary` layers
  - 24 detail sheets: `U1`–`U3` (`1"=100'`), `U4` (`1"=500'`), `01`–`14` (`1"=500'`), `01A`, `04A`, `07A`, `08A`, `08B`, `10A` (`1"=100'`)
  - Native searchable/extractable `ArialMT` vector lot labels (no OCR required)
- **Tax Map Index (PDF):** <https://www.townofcanaan.com/DocumentCenter/View/327>
- **2026 Real Estate Tax Commitment Book (PDF, 287 pp, 08/11/2026):**
  <https://www.townofcanaan.com/DocumentCenter/View/405/2026-RE-Commitment-Book->
  (note: `/DocumentCenter/View/390` is text-identical across all 287 pages)
  - **1,666 unique accounts** (`1,665` non-utility map/lot accounts + `1` utility account `000-000` Central Maine Power, `$4,342,200`), incl. `23` `&`-combined multi-lot records and `49` `-ON` leased/building-only accounts
  - **0 page mismatches, exact penny reconciliation** against printed `Final Totals`:
    - Land: `$78,363,700`
    - Building: `$169,835,800`
    - Exempt: `$25,457,700`
    - Total assessment: `$222,741,800` (`$218,399,600` non-utility)
    - Tax: `$2,539,256.52`
- **Maine GeoLibrary check:** `Maine_Parcels_Organized_Towns/FeatureServer/10` returned `0` parcels for Canaan; KVCOG hosts no public Canaan parcel FeatureServer.

## Methodology

1. **`parse_tax_roll.py`:** Parses all 287 pages of `commitment_2026.pdf`, expands `&`-combined multi-lot keys (`010-042-A&B`, `010-030-07A & 08A`, etc.), and reconciles every page total and `Final Totals` to the exact cent.
2. **`extract_index.py`:** Exports TIGER 2024 roads (`853`), hydro (`176`), and permanent water faces (`19`, `964.1 ac`) from PostGIS; fits `Index All` (`p05`) into `EPSG:26919` (`scale_ratio = 1.00102`, `θ = 5.020°`, **`rd_med = 6.77 m`**, `bdy_med = 18.05 m`); exports embedded `_GIS-E911RDS`, `_GIS-HYD24P`, `Town Boundary`, `Tax Map Boundary`, and 24 sheet label anchors.
3. **`extract_sheets.py`:** Applies `page.rotation_matrix` (`rot=270`), uses exact `/VP /Measure /X /C` scale (printed `1"=500'` fallback on `Map 13`), dynamically excludes legend/locus/title/scale-bar/border boxes and sub-inset frames (`Map 01` Carrabassett Heights, `Map 02` Enlarged Plan, `Map 10` Detail 10-1 & `part of Lot 30`), filters exploded `< 18 pt` woods-trail dashes on timberland sheets `13`/`14`, extracts `1,553` native `ArialMT` lot labels (incl. `8.5–11.5 pt` alphanumeric `24C*` labels and stacked two-line `24`+`B1`/`C1` merges) plus `Part of Map X Lot Y` cross-sheet labels.
4. **`georeference.py`:** Two-stage fixed-scale alignment in `EPSG:26919`:
   - Stage 1 (`U4`, `01`–`14`): road-corridor + hydro + town-boundary chamfer/Nelder-Mead (`θ ≈ 8.0°–11.1°`, `rc_med = 4.0–14.9 m` on most sheets).
   - Stage 2 (`U1`–`U3`, `01A`, `04A`, `07A`, `08A`, `08B`, `10A`): aligns `1"=100'` insets directly against georeferenced parent-sheet parcel boundaries (`U1: 1.3 m`, `10A: 2.5 m` at `θ=65.0°`, `01A: 3.3 m`, `08A: 3.7 m`, `08B: 6.2 m`, `U3: 8.2 m`, `07A: 8.6 m` at `θ=95.4°`, `04A: 10.1 m`, `U2: 12.1 m`).
5. **`polygonize_label.py`:** Endpoint snapping (`0.8 pt`), unconditional T-junction overshoot snapping (`<= 1.5 pt`, `+0.05 pt` extension so GEOS always nodes crossings), collinear dash bridging (`<= 20–45 pt`), forward ray closure (`<= 5–20 pt`), and TIGER town-boundary closure on rural sheets (`1"=500'`). Filters tiny `< 80 m²` artifacts, road corridors, and permanent water while preserving labeled lots.
6. **`clip_merge.py`:** Priority-2 village/pond insets (`U1`–`U4`, `01A`, `04A`, `07A`, `08A`, `08B`, `10A`) override priority-1 rural sheets; dissolves cross-sheet / `Part of Map X Lot Y` parts; clips to `canaan_boundary.geojson` and subtracts TIGER permanent water; runs interior-hole sliver guard (`area < 200 m²` or `compact < 0.25`) *before* iterative 7-decimal-place WGS84 overlap shaving (`eps = 2e-6°`); joins 2026 commitment book and records merged `multi_labels` (`91`) and MHP/`-ON`/building-only sub-accounts (`71`) under `secondary_accounts` without double-counting primary assessed value.
7. **`validate.py` & `load_db.py`:** Independent Shapely + PostGIS geometry, overlap, hole-sliver, containment, area-ratio, and tax-roll validation; loads `acquire.canaan_me` (`id integer primary key`, `MultiPolygon`, `EPSG:4326`, GiST + attribute indexes).

## Validation Results (`validate.py` + PostGIS)

| Metric | Value |
|---|---|
| Parcels loaded (`acquire.canaan_me`) | **1,926** (`0` duplicate `parcelid`s) |
| Invalid / empty | **0 / 0** (Shapely & PostGIS `ST_IsValid`) |
| Pairwise overlaps (`> 1 m²`) | **0** (Shapely `max = 0.24 m²`; PostGIS `overlaps_gt_1m2 = 0`) |
| Sliver holes (`< 200 m²` or `compact < 0.25`) | **2** (`2-UNLAB-027` `156.9 m²`, `U1-27B` `228.1 m²`, both occupied by small polygons) |
| Total digitized area | **24,312.22 ac** / `26,939.97 ac` TIGER (**90.25%**, ~**93.6%** of land excl. `964.1 ac` water) |
| TIGER containment | **100.0000%** |
| With lot label | **1,391 / 1,926 (72.2%)** |
| Primary roll links | **1,310** (`945` exact, `365` loose) + `42` `multi_lot_part` |
| Unique accounts linked (incl. `secondary_accounts`) | **1,507 / 1,665** non-utility (**90.51%**) |
| Value linked (non-utility) | **$198,634,500 / $218,399,600 (90.95%)** (`$183.4M` primary) |
| Value linked (total book incl. `$4.34M` CMP) | **$198,634,500 / $222,741,800 (89.18%)** |
| Area ratio (`calcacres / taxacres`, `n = 1,308`) | **median `0.999`**, p10 `0.626`, p90 `1.258`, **76.4%** within ±25% |

All 5 clean pond/subdivision insets reached 100% label placement with `multi=0` and `unplaced=0`: `01A` (`5/5`), `04A` (`24/24`), `07A` (`20/20`), `08A` (`34/34`), `08B` (`44/44`).

## Remaining Caveats / Follow-Up

- ~6 open-seam/unclosed polygons remain as white gaps on `final_parcels_vs_tiger.png` (notably `11-20`/`12-10` north-center, `8-14-1` west of Sibley Pond, `6-5`/`6-44`, `7-103`, `4-11`, and a small rectangle along `05`/`06`), plus ~59 unplaced labels across rural sheets (`07: 11`, `08: 10`, `12: 6`, `09: 5`, `U1: 5`, `10: 4`, `11: 4`).
- `Map 01` Carrabassett Heights inset (`1"=200'`), `Map 02` Enlarged Plan (`1"=300'`), and `Map 10` `DETAIL 10-1` / `part of Lot 30` were excluded from main-sheet vector extraction; `24C*` sublabels on main `Map 02` were recovered, while `10-54..57` and `1-6-1..8` can be added as dedicated sub-inset transforms.
- `U2` (`par_med = 12.1 m`), `U3` (`8.2 m`), `04A` (`10.1 m`), and `Map 13` (`θ = 11.1°`) could be tightened by another few meters with manual tie points.
- `158` non-utility accounts remain unlinked (mostly unsplit sub-lots like `1-6-1`, `2-24-C-*`, `11-20`, `7-103`, `8-14-1`, `10-54..57`, plus a few MHP spaces).

## Repro

```bash
cd src/me_canaan
python3 parse_tax_roll.py
python3 extract_index.py
python3 extract_sheets.py
python3 georeference.py
python3 polygonize_label.py
python3 clip_merge.py
python3 validate.py
python3 load_db.py
```
