# Town of Lagrange, Maine — Tax Map Digitizer

Digitizes the Town of Lagrange, ME (Penobscot County, `county_geoid=23019`, `cosbidfp=2301937760`, ~31,688 ac TIGER 2024) from the town's official 7 raster tax map PDFs and links polygons to the **2026 Real Estate & Personal Property Tax Commitment Book**.

## Sources

- **Town website / Tax Info:** https://lagrangeme.com/tax-info/
- **Tax maps (Maps 1–7, `1" = 660'`, ~400 DPI 1-bit bilevel PNG embedded in PDF):**
  - `https://lagrangeme.com/wp-content/uploads/2023/05/TaxMap1.pdf` .. `TaxMap7.pdf`
- **2026 Commitment Book (99 pages, selectable text, Mill Rate 12.85, printed Dec 1, 2026):**
  - `https://lagrangeme.com/download/86/2026/971/2026-tax_commitment.pdf`
  - Downloaded to `data/lagrange/raw/` alongside supplemental town files (`2022-commitment-part1.pdf`, `2022-commitment-part2.pdf`, `911-by-map-lot.pdf`, `911-by-street-name.pdf`, `assessment-cert.pdf`).
- **Reference boundary & control geometry:** `public.scratch_me_cousub` (`cosbidfp='2301937760'`) and `tiger_data.me_edges` (roads, railroads, water), saved in `data/lagrange/reference/`.

## Pipeline

Run from `plat-map-digitizer/`:

1. `python3 src/me_lagrange/parse_tax_roll.py`
   - Extracts 680 accounts (661 with valid map/lot/section, 648 distinct parcel keys) from `2026-tax_commitment.pdf`.
   - Reconciles against printed Page 97 totals: tax `$704,378.65` (diff `$0.00`), land `$31,466,563` vs `$31,466,534` (`+$29`), building `$27,973,082` vs `$27,973,079` (`+$3`), tree growth `$2,488,935` vs `$2,488,932` (`+$3`), exempt `$5,130,640` vs `$5,130,638` (`+$2`), personal `$506,487` vs `$506,486` (`+$1`), acres `31,572.99` vs `31,600.49` (`-27.5` due to one unmapped `$0.00` `24 /` 30.5 ac row).
2. `python3 src/me_lagrange/georef.py`
   - Rotates each sheet upright into the Lagrange township frame (`M1/M3/M5/M7`: `0°`, `M2/M4`: `90° CCW`, `M6`: `90° CW`; township rotation `-12.20°` from UTM 19N).
   - Detects straight town-boundary lines to remove scan skew, anchors outer corners to TIGER 2024 corners (`SW`, `SE`, `NW`, `NE`), and refines dense sheets (`M1/M3/M5/M6/M7`) against TIGER roads/rails/boundary via reverse Chamfer (edge residuals 0–74 ft on W/N/S lines; `M1` median road/rail/boundary error `26.3 ft`, `M3` `13.4 ft`, `M5` `39.8 ft`, `M7` `52.0 ft`).
3. `python3 src/me_lagrange/vectorize.py --dbg`
   - Vectorizes all 7 sheets in upright rotated space at full 400 DPI resolution, filtering isolated text specks before closing, bridging dashed lines, sealing outer boundaries with the TIGER town boundary, and dropping road corridors and container frames. Saves rings in raw pixel coordinates matching `georef.json`.
   - Includes explicit single-line tract seals on `M2` (transmission/tract corridor separating `2-1-B&J` and `2-1-H&M` plus the `M2/M4` seam) and `M1` (east edge of `120-1` / `19` at `x=11499`).
4. `python3 src/me_lagrange/ocr_labels.py` (capped at `<= 4` workers against local `glm-ocr`), followed by `--reparse` and `--retry-ink`.
   - Crops upright rotated polygons so `M2`, `M4`, and `M6` are read right-side-up.
   - Parses `Map/Lot/Section` codes, `P.O. MAP X LOT Y` tags, stacked multi-line codes, dot-separated lot numbers, missing/misread leading map digits, tract names, and unique owner+acreage matches while strongly weighting polygon/roll acreage agreement.
5. `python3 src/me_lagrange/clip_merge.py`
   - Projects to EPSG:26919, clips to `lagrange_boundary.geojson`, runs exact-roll-first + labeled-first + smallest-first planar partitioning, dissolves genuine multi-part/cross-sheet lots with a distance/acreage duplicate guard, removes `1,341` non-parcel interior holes (text counters/symbols), and executes a final WGS84 precision-snap cleanup loop guaranteeing zero overlaps `> 1 m²`.
6. `python3 src/me_lagrange/validate.py`
   - Writes `qa/lagrange/validation_report.json` and `qa/lagrange/final_parcels_vs_tiger.png`.
7. `python3 src/me_lagrange/load_db.py`
   - Loads `acquire.lagrange_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Summary

| Metric | Value |
| --- | --- |
| Output polygons | 766 (duplicate `parcelid`: 0) |
| Invalid / empty | 0 / 0 |
| Overlaps `> 1 m²` (Shapely & PostGIS) | 0 (max `0.00 m²`) |
| Tiny empty interior holes `< 5,000 m²` | 0 (1,341 removed; 351 genuine parcel/large holes kept) |
| Total digitized area | 30,751.30 ac / 31,688.29 ac TIGER (97.04%) |
| TIGER 2024 containment | 100.0000% |
| With lot label | 441 / 766 (57.6%) |
| With `taxacres` | 398 / 766 (52.0%) |
| Exact tax-roll linked parcels | 359 / 766 (359 distinct lots / 648 = 55.40%) |
| Accounts linked | 370 / 661 parcel accounts (55.98%) |
| Assessment linked | $35,607,996 / $59,946,100 (59.40%) |
| Tax linked | $423,819.95 / $704,378.65 (60.17%) |
| Area ratio (`calcacres / taxacres`) | median `0.973`, p10 `0.325`, p90 `1.788`, within ±25%: `51.8%` |

### By Sheet

| Map | Polygons | Calc Acres | Lots Linked / Roll | Accounts Linked / Roll |
| --- | ---: | ---: | ---: | ---: |
| 1 | 177 | 6,308.0 | 56 / 112 | 59 / 115 |
| 2 | 22 | 6,744.8 | 3 / 3 | 3 / 3 |
| 3 | 235 | 5,669.0 | 111 / 193 | 115 / 198 |
| 4 | 20 | 1,195.9 | 7 / 13 | 7 / 13 |
| 5 | 184 | 5,172.9 | 110 / 205 | 112 / 208 |
| 6 | 39 | 1,794.1 | 28 / 45 | 29 / 46 |
| 7 | 89 | 3,866.5 | 44 / 77 | 45 / 78 |

## Known Caveats / Follow-Up

- **Unmatched large tract polygon on Map 3:** `Woodman Tract` (`3-117`, 1,213 ac and `3-117-1`, 874 ac) plus `3-107-108` (236 ac) flooded with the lower-right `MAP 2` / title margin on `TaxMap3.pdf`, leaving the eastern strip of Map 3 present geometrically but unlabeled (`unmatched`).
- **Remaining unlinked accounts:** Primarily handwritten/crowded 1–5 ac village lots (132 of 308 unlinked accounts) and `PO`/side-table lots, plus 18 personal-property-only `99/`/`999/` accounts and 1 unmapped `$0.00` account (`24 /`, 30.5 ac).
- **No `combine.*` or `publish.*` writes performed.** Downstream enrichment/publish is left to the repo coordinator.
