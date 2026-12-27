# Sebec, Maine (`acquire.sebec_me`)

Pure-vector CAD tax-map digitization and 2026 Real Estate Tax Commitment Book linkage for the Town of Sebec, Piscataquis County, Maine (`county_geoid=23021`, `cosbidfp=2302166950`, TIGER town area `24,191.93 ac`).

## Sources

- **Town website:** <https://townofsebec.com/>
- **Tax maps page:** <https://townofsebec.com/tax-maps.html>
- **Primary vector source (used):** [`sebec_tax_map_full_map_key-2026-model.pdf`](https://townofsebec.com/uploads/1/3/0/7/130756851/sebec_tax_map_full_map_key-2026-model.pdf) — single-page BricsCAD 25.2.09 PDF (`2592 x 1728 pt`, created `2026-02-16`, 18 OCG CAD layers, 5,558 vector drawings, 0 raster images, 2,507 native vector text spans). Preferred over individual `sebec_tax_map_1..10.pdf` sheets (which are older December 2020 AutoCAD 2018 exports).
- **Also downloaded for reference:** `sebec_tax_map_1.pdf` .. `sebec_tax_map_10.pdf` (2020), `2026_real_estate_commitment_book.pdf`, `2025_map-lot.pdf`.
- **Tax roll source (used):** [`2026_map___lot_commitment_book.pdf`](https://townofsebec.com/uploads/1/3/0/7/130756851/2026_map___lot_commitment_book.pdf) — 139 pages, printed `09/29/2026`, 829 accounts (829 with map-lot, 810 with acreage), exact dollar-for-dollar reconciliation against printed Final Totals (`$83,739,700` land, `$80,033,300` building, `$5,342,100` exempt, `$158,430,900` assessment, `$1,346,662.65` tax).
- **Reference layers (from `landstats` DB):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302166950'`) → `data/sebec/reference/sebec_boundary.geojson`
  - `public.overture_road` → `data/sebec/reference/overture_roads.geojson` (271 features)
  - `public.overture_water` → `data/sebec/reference/overture_water.geojson` (48 features)

## Pipeline (`src/me_sebec/`)

Run in order from `src/me_sebec/`:

1. `parse_tax_roll.py` — parses `2026_map___lot_commitment_book.pdf` via `pdftotext -layout` (handling `"ON"` secondary building/lease accounts such as `04-010-2 "ON" 10` and `05-072-ON`) into `data/sebec/intermediate/tax_roll_2026.json`. Verified exact reconciliation (`Reconciled: True`).
2. `extract_cad.py` — extracts y-flipped CAD line/cubic-curve/rect segments grouped by layer (`L-PARCEL`, `L-ROAD`, `L-RIVER*`, `L-WATER*`, `HIGH WATER MARK`, `SECTION LINE`, `L-SECTION LINE`, `TOWN LINE`, `MATCH LINE`) and all native text spans into `cad_segments.json` / `cad_labels.json`.
3. `georeference.py` — fits a global 6-parameter affine transform followed by a smooth, regularized Thin-Plate Spline (`RBFInterpolator`, `smoothing=2.0e5`, `584` well-distributed control samples) aligning CAD `L-ROAD` + water shorelines + straight outer town lines to `overture_roads.geojson`, `overture_water.geojson`, and `sebec_boundary.geojson`. Outputs `georef_model.json` and `qa/sebec/georef_tps_overlay.png` (median residual: roads `23.7 m`, water `26.4 m`; Jacobian scale `sqrt(det)` strictly positive in `[5.834, 6.803] m/pt`, median `6.395 m/pt`).
4. `polygonize.py` — closes CAD drafting gaps (`<= 0.35 pt` micro-snaps, `2,049` colinear dash bridges, `1,823` snap/ray bridges, `874` water Bézier curve micro-snaps), nodes with `shapely.union_all(..., grid_size=0.005)`, and polygonizes into `cad_faces.json` (`1,626` raw faces: `1,076` parcel, `76` road, `38` water, `56` tiny) with overview and zoomed QA plots.
5. `label_match.py` — filters non-parcel regions (roads, water, Sebec Lake bays, neighbor-town margins, blank sheet-gap voids), transforms to `EPSG:26919` / `EPSG:4326`, parses native labels (`P/O`, split `P/O` + `m-l`, `LOT x - y ac`, `LOT x`, acreage, bare lot IDs), assigns tax-roll keys with primary-sheet priority, subdivision-lot disambiguation, `P/O` parent joining, and unclaimed exact primary-sheet fallback, then dissolves split `P/O` parts into single `MultiPolygon` records.
6. `clip_merge.py` — enforces zero-overlap topology via pairwise difference (prioritizing tax-linked and area-verified parcels), fills tiny enclosed interior slivers (`<= 200 m^2`), recomputes geodesic `calcacres` / `area_ratio`, and writes `output/sebec/parcels.geojsonl`.
7. `validate.py` — computes geometry, overlap, containment, tax-roll linkage, and area-ratio metrics into `qa/sebec/validation_report.json` and renders `qa/sebec/final_parcels_vs_tiger.png`.
8. `load_db.py` — loads `output/sebec/parcels.geojsonl` into `acquire.sebec_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Metrics (`qa/sebec/validation_report.json`)

| Metric | Value |
|---|---|
| Parcels (`acquire.sebec_me`) | `979` (`0` duplicate parcelids, `0` invalid, `0` empty) |
| Overlaps (`> 1 m^2`) | `0` (`max = 0.00 m^2`, verified in both Shapely and PostGIS) |
| Total digitized area | `21,786.23 ac` / `24,191.93 ac` TIGER (`90.06%`) |
| TIGER containment | `100.0000%` |
| With lot label / taxacres | `807 / 979` (`82.4%`) / `803 / 979` (`82.0%`) |
| Tax-roll linked parcels | `747 / 979` (`exact=743`, `loose=4`) |
| Distinct non-utility lots linked | `747 / 817` (`91.43%`) |
| Accounts linked | `756 / 827` non-utility (`91.41%`) / `756 / 829` total |
| Parcel assessed value linked | `$142,531,800 / $155,772,900` (`91.50%`) |
| Total book assessed value linked | `$142,531,800 / $158,430,900` (`89.96%`, incl. `$2.66M` utility accts `99-001` & `99-999`) |
| Parcel tax linked | `$1,211,520.30 / $1,324,069.65` (`91.50%`) |
| Area ratio (`calcacres / taxacres`) | `n=803`, median `1.024`, p10 `0.635`, p90 `1.370`, within ±25%: `591/803` (`73.6%`) |

### By Map Sheet

| Map | Parcels | Calc Acres | Lots Linked / Total |
|---|---|---|---|
| 1 | 200 | 1,562.9 | 153 / 158 (96.8%) |
| 2 | 48 | 2,223.5 | 26 / 27 (96.3%) |
| 3 | 140 | 2,523.0 | 122 / 131 (93.1%) |
| 4 | 24 | 2,001.4 | 15 / 16 (93.8%) |
| 5 | 194 | 3,016.2 | 153 / 180 (85.0%) |
| 6 | 55 | 1,767.9 | 42 / 44 (95.5%) |
| 7 | 127 | 2,116.9 | 105 / 117 (89.7%) |
| 8 | 20 | 1,913.0 | 13 / 15 (86.7%) |
| 9 | 92 | 3,076.2 | 50 / 56 (89.3%) |
| 10 | 79 | 1,585.2 | 68 / 73 (93.2%) |

## Caveats & Follow-up

- **Sheet-gap corridors in the BricsCAD key map:** `sebec_tax_map_full_map_key-2026-model.pdf` places `MAP 6` slightly north of `MAP 7` and west of `MAP 9`, leaving a narrow L-shaped empty corridor (`fid=69`, no real land gap) and two minor unclosed faces (`P/O 8-7` on Map 8 and one lot on Map 3), visible as white gaps in `qa/sebec/final_parcels_vs_tiger.png`.
- **High-value unlinked special accounts:**
  - `05-084A` (`$2,641,500`, Dichotomy Sebec Hydro LLC, `ac=None`): hydro dam facility label sits inside the `5-98` polygon border at Sebec Village; not separately polygonized on the CAD parcel layer.
  - `05-073A`–`05-073G` (`~$1.22M` across 7 accounts, `ac=None`): leased camp/condo accounts on lot `5-73` with no parent `05-073` tax account.
  - Utility accounts `99-001` (Central Maine Power, `$36,500`) and `99-999` (Versant Power, `$2,621,500`) have no polygon geometry.
- **Large western Map 2 orange polygon:** `U-2-278` (`~493 ac`) contains `COLONEL'S ROAD` / tower annotation without a clean lot label; likely a portion of adjacent timberland (`1-9` / `2-5` / `2-8`).
- **Back-lot tie bars (`ANNO-SYMB`):** Sebec Lake north-shore lots (`1-14..25`, `1-81..93`) connect small shoreline lots across the road to back lots via arrow tie-bars; front lots are matched to their primary tax keys, so `area_ratio` can be `< 0.7` on those lakefront lots.
- **Not run:** `combine.*` and `publish.*` were intentionally not touched.
