# Leeds, ME — Plat-Map Digitizer

Digitizes the **Town of Leeds** property tax maps (2026-08-17 WordPress uploads,
15 Sewall sheets), anchors them to Census TIGER roads, railroad, boundaries, and
AREAWATER (`cousubfp=38565`, Androscoggin County, GEOID `2300138565`), joins them
with the **2027 Real Estate Tax Commitment Book** (dated `08/20/2026`, mil rate
`12.700`), and loads `acquire.leeds_me`.

## Sources

- **Source page**: <https://townofleeds.com/tax-information/>
- **Tax maps (2026-08-17, uploaded 2026-09-29)**:
  `https://townofleeds.com/wp-content/uploads/2026/09/MAP-{1..15}.pdf`
  - Prepared by **James W. Sewall Company (Old Town, ME)**.
  - Each PDF embeds a single crisp `12200×10000` 1-bit **CCITTFaxDecode** raster
    on a `30.50 × 23.88 in` page (no vector paths, no text layer, no GeoPDF `/VP`
    or `/Measure`). Supersedes the legacy `2025-11-10` GoDaddy scans in
    `data/leeds/pdfs/`, which lacked 2026 lot splits (e.g., Map 1 `13A`, `13B`,
    `14A`, `14B`, `20B`, `36-3`, `36-3A`, `53-1`; Map 9 `1A-2..1A-6`).
  - **Maps 1–14**: `SCALE 1 INCH = 500 ± FEET` (6-row base grid).
  - **Map 15**: `SCALE 1 INCH = 200 ± FEET` — an **inset** detail sheet (2.5×
    zoom) of Map 12's Androscoggin Lake north shore (Lakeshore Drive).
- **2027 Real Estate Tax Commitment Book**:
  `https://townofleeds.com/wp-content/uploads/2026/09/2027-Commitment-book.pdf`
  - 286 pages, native text (TRIO format), dated `08/20/2026`, mil rate `12.700`.
  - **Reconciles to the penny** across all 286 page subtotals and final totals:
    - `1,703` total accounts (`1,700` mappable across `1,660` unique base
      parcelids, `39` `-ON`/`-SOLAR` secondary accounts, `3` utility accounts:
      `0000-FPL`, `0000-CMP`, `000-NECEC`).
    - Land: `$175,643,100` | Building: `$219,083,200` | Exempt: `$29,035,700` |
      Total Assessment: `$365,690,600` | Tax: `$4,644,270.62`.

## Pipeline (`src/me_leeds/`)

1. `download.py` — Fetches `MAP-1..15.pdf`, `2027-Commitment-book.pdf`, TIGER
   cousub (`38565`), and Androscoggin County `AREAWATER`.
2. `parse_roll.py` — Coordinate-based TRIO PDF parser → `data/leeds/tax_roll/roll_2027.json`
   with exact page and grand-total reconciliation, exemptions, deeds, situs,
   mailing addresses, and `-ON`/`-SOLAR`/fractional ownership grouping.
3. `render.py` / `calibrate.py` — Renders all 15 sheets at 300 DPI (`9150×7163`),
   detects neatlines, and records per-sheet nominal scale (`500 ft/in` for 1–14,
   `200 ft/in` for Map 15).
4. `vectorize.py` — Single-threaded 150-DPI effective watershed vectorization
   (rings scaled back to full 300-DPI coordinates) with corner-restricted
   title-block/legend masking (`textblock_walls`). Outputs `4,145` pre-assembly
   polygons (`data/leeds/work/<sheet>.polys.json`).
5. `georeference.py` + `fix_georef_sheets.py` — TIGER-anchored per-sheet
   similarity fit against `tiger_data.me_edges` (`S1200`/`S1400` roads, `R1011`
   Maine Central Railroad, `P0001`/`P0002` boundaries) and `AREAWATER`
   shorelines (restricted to `cousub + 150 m` for edge sheets). Map 15 is
   registered directly onto Map 12 via blurred-ink template matching (`corr=0.541`)
   and refined against TIGER Lakeshore Dr / Androscoggin Lake shoreline.
   - Median chamfer error: **30.7 m** (mean **33.7 m**, **70.7%** ≤ 30 m; best
     sheets: Map 6 `14.8 m / 89.0%`, Map 5 `16.3 m / 85.8%`, Map 1 `18.7 m / 80.9%`,
     Map 12 `20.0 m / 81.1%`). Median `theta = 0.0°` (previous legacy fit was
     `-8.5°` with Map 15 misplaced in Wayne).
6. `clip.py` — Voronoi-clips base sheets 1–14, gives **Map 15 strict priority**
   over Map 12 along the Androscoggin Lake north shore, gap-fills within `LAND`
   (`cousub − TIGER AREAWATER`, `max_grow = 260 m`) so water is excluded, and
   enforces `0` overlaps > 1 m². Outputs `output/leeds/parcels.geojsonl` (`3,224`
   polygons across all 15 sheets, including `99` on Map 15).
7. `labels_and_join.py` — Runs local `glm-ocr` (`<= 3` concurrent workers, cached
   in `data/leeds/work/glm_ocr_cache_v2.json`) on untouched crisp 1-bit masked
   polygon crops (preserving hyphens, apostrophes, and decimals), with Pass 2
   1:1 text-box montages for large parcels and Pass 3 high-res (`1408 px`) +
   rotated (`-35°` for Map 15) retries. Matches canonically against `roll_2027.json`
   without stripping digit-digit hyphens, nests secondary/`-ON`/`-SOLAR` accounts
   in `secondary_accounts`, and marks zoning-split fragments `is_partial=true` so
   assessed value is never double-counted.
8. `validate.py`, `qa_final.py`, `qa_overlay.py`, `build_app.py` — Writes
   `qa/leeds/validation_report.json`, `qa/leeds/final_parcels_vs_tiger.png`,
   `qa/leeds/placed_by_sheet.png`, `qa/leeds/coverage.png`, and `output/leeds/viewer.html`.
9. `load_db.py` — Loads `acquire.leeds_me` (`id integer PRIMARY KEY`, valid
   EPSG:4326 `MultiPolygon`, `geom` GiST and `parcelid` btree indexes, schema
   aligned with `acquire.etna_me`).

## Final Results (`acquire.leeds_me`, `qa/leeds/validation_report.json`)

| Metric | Value |
|---|---|
| Parcels loaded (`acquire.leeds_me`) | **3,224** (all 15 sheets; M15 = 99) |
| Invalid geometries / multipart | **0 / 0** |
| Overlaps > 1 m² (Python & PostGIS) | **0 pairs / 0.0 m²** |
| Containment inside TIGER cousub | **100.0 %** |
| Geodesic sum vs TIGER ALAND (`25,634.2 ac`) | **23,492.9 ac (91.65 %)** |
| Unique base roll parcelids linked | **994 / 1,660 (59.9 %)** |
| Mappable roll accounts linked (incl. secondary) | **1,019 / 1,700 (59.94 %)** |
| Total linked assessed value (FY27) | **$180,995,600 / $365,690,600 (49.49 %)** |
| Tax year / mil rate / commitment date | **2027 / 12.700 / 08/20/2026** |
| Duplicate `parcelid`s (zoning/split fragments) | 139 (value on primary only; `is_partial=true` on splits) |

*Note:* Primary rows in `acquire.leeds_me` sum to `$180,716,900`; the remaining
`$278,700` of linked assessed value lives in `secondary_accounts` JSONB.

## Known Limitations

- Thick Sewall zoning-overlay curves (`LR`, `RR`, `PA`, `RP`, `GR`, `C`, `SP`)
  remain in the watershed mask, splitting some large rural lots into multiple
  polygons (`3,224` polygons vs `1,660` unique roll lots). Split fragments
  matching the same lot are flagged `is_partial=true` with null financial
  fields to avoid double-counting.
- Unmatched parcels are primarily unlabeled zoning-split fragments, town/exempt
  strips, tiny slivers, or large rural parcels with rotated/faint/crowded text
  (plus `14-23-SOLAR`, `$7.84M`, nested under unlinked lot `14-23`, and utility
  accounts `0000-FPL`, `0000-CMP`, `000-NECEC` which have no tax-map polygons).
- Map 15 has `99` polygons inside Leeds land (vs `110` roll accounts); small
  shorefront lots along Lakeshore Drive remain challenging for automated OCR
  where angled lot IDs touch adjacent dimensions (`60 / 110` linked).
