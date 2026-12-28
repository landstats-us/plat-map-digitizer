# Town of Hartland, ME (`2302531740`)

Digitizes all **29 tax maps** (`Hartland_Tax_Map_0_Index.pdf`, `Hartland_Tax_Map_1.pdf`–`Hartland_Tax_Map_29.pdf` incl. `24-25`) and the **2027 Map and Lot Commitment Book** (`Hartland_2027_Map_and_Lot_Book.pdf`, 286 pages) for the Town of Hartland, Somerset County, Maine (`2302531740`), prepared by R.J. Butler & Heart of Maine Surveying (Oct. 2023).

Source: <https://townofhartlandme.com/real-estate-taxes>

## Method — Pure AutoCAD Vector Shared-Arc Fabric

Rather than rasterizing individual plots (which introduces staircasing, seam drift, and jagged edges), all parcel polygons come directly from the **AutoCAD OCG vector layers** inside `Hartland_Tax_Map_0_Index.pdf` (main map + 2.67× Downtown Inset covering Maps 17–23), excluding non-property layers (`Vectors-Roads that aren't Property Lines`, text, borders, scale bars).

1. **Commitment book** (`parse_tax_roll.py`): Parses all **1,652 accounts** with **$0.00 diff** against the printed book totals (Land `$126,030,200`, Bldg `$182,429,700`, Exempt `$11,094,020`, Total `$297,365,880`, Tax `$3,122,341.74`; `1,628/1,652` with `taxacres`, sum `26,343.26 ac`).
2. **Base CAD extraction & georeferencing** (`extract_cad.py`): Clusters only the `0.12 pt` plotter quantization step (`tight_tol=0.17 pt`) plus degree-1 T-junction snapping (`_snap_dangles`). Conformal 4-DOF similarity fit to `tiger_data.me_cousub` (`2302531740`) in `EPSG:26919` (`+0.127%` scale, `9.2421°` rotation; Downtown→Main exact `3/8` scale, `0.194 pt` median residual).
3. **Sheet registration** (`label_vector_sheets.py`, `register_raster_sheets.py`): Registers all 18 born-digital vector PDFs and 10 raster CCITT plots (11 panels), anchored and verified against county E911 `situs_addr` points. Notable sheet title-block discrepancies caught:
   - `Map 3`: printed `1"=520'`, actual CAD plot `1"=500'`.
   - `Map 12`: printed `1"=1000'` (overview inset only), actual main panel `1"=200'` (plus Chickadee Ln inset straddling the Harmony line).
   - `Map 23`: printed `1"=100'`, actual CAD plot `1"=200'` (`15/15` E911 inside crop, `4.13 m` median).
   - `Map 24`: shared `25-53` border proves `1"=200'`, matching `Map 25`.
4. **10-shard visual digitization & audit**: 10 parallel Gemini subagents visually inspected zoomed overlays for all 29 maps, verifying every `fid -> parcelid` assignment against the PDF sheets, `taxacres`, hook arrows, multi-lot `combined_lots`, and E911 points (`data/me_hartland/work/shards/shard_*.json`, gitignored).
5. **Progressive CAD gap closure** (`recover_gaps.py`): Runs tighter-then-looser degree-1 closure passes (`tol=0.28 / 0.40 / 0.65 pt`) on `Map 0` strictly in unclaimed space outside verified base polygons, recovering **82 pure-CAD straight-edged parcels** that had `0.18–1.5 pt` `WaterBody` or endpoint gaps (including `5-1`, `8-5`, `8-7`, `8-8`, `8-28`, `9-43`, `11-1-7`, `11-1-9`, `11-6`, `12-2`, `12-4`, `12-4-2`, `12-22`, `10-26-7`, `10-26-10`, `10-28`, `10-29`, `10-22-7`, all 11 `Map 26` shoreline lots, `Map 24/25` Great Moose Lake lots, `Map 28` `42/43/54/71`, `29-21`, and splitting `fid 4` `450.8 ac` into `1-14`, `1-15`, `1-16`, `2-26`, `2-32`, `2-35`, `2-36`, `13-6`).
6. **Reconciliation & publish** (`reconcile.py`, `load_db.py`, `ingest_23025.sql`): Unions multi-part `fid`s into one `MultiPolygon` per parcel, attaches merged/building-only (`-99`/`-98`/`-ON`/`-TOWER`) accounts via `secondary_accounts`, loads `acquire.hartland_me`, and publishes through `combine.parcel_merge_into_squash('23025', 'hartland_me', 2)` → `combine.parcel_enrich_parcel` → `catalog.update_county_product_statistics` → `publish.parcel_publish_enriched_geoid('23025')`.

Also includes `acquire/src/source_handlers/me_hartland_23025.py` (`ME_HARTLAND_23025`).

## Final QA & Published Coverage

| Metric | Value |
|---|---|
| Published polygons (`acquire.hartland_me` / `publish.parcel_cousub_coverage`) | **1,552** (1,529 matched roll + 23 non-roll/exempt) |
| Primary roll accounts | **1,529 / 1,652 (92.6%)** |
| Primary + secondary roll accounts | **1,634 / 1,652 (98.9%)** |
| Assessed value (primary / primary+secondary) | **$268.96M (90.4%) / $281.60M (94.7%)** of $297.37M |
| Total area (`calcacres`) | **22,729.6 ac** (**95.7%** of TIGER `23,754.0 ac` ALAND) |
| Area ratio `0.55..1.80` | **1,411 / 1,526 (92.5%, median `1.004`)** |
| Topology | **0 invalid**, **0 empty**, **0 overlaps > 1 m²** (`max = 0.0 m²`) |
| Smoothness (AutoCAD shared-arc) | **21.6 verts/poly**, **0.31 sharp spikes (<20°)/poly** |
| E911 (all 1,099 points) | **994 inside (90.4%)**, **1,088 <= 15 m (99.0%)** |
| E911 (exact `situs_addr` match) | **854 / 920 <= 15 m (92.8%)** |
| Live `weighted_coverage` (`2302531740`) | **66.85** (`100%` parcelid, `99%` owner/land/impr/total, `100%` taxacres, `93%` addr, taxyear `2027`) |

QA renders: `qa/me_hartland/final_full_town.png`, `qa/me_hartland/cad_georef_vs_tiger.png`, `qa/me_hartland/gap_verify_1.png`, `qa/me_hartland/raster_reg_*.png`.

## Remaining 18 Unattached Accounts

Non-spatial utility (`1-100`), unclosed/post-map tiny splits or lake/river-front gaps (`3-27`, `7-35-1`, `8-30`, `9-45`, `10-30-2`, `10-33`, `10-7`, `12-1`, `12-14-13`, `12-30-3`, `14-19`, `18-79`, `20-39`, `20-40`, `23-13`, `23-13-4-3`, `26-2-15`). Note `20-39`/`20-40` were intentionally kept out of the Sebasticook River container `fid 366`.
