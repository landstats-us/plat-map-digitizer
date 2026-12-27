# Livermore, ME — Plat-Map Digitizer

Digitizes the **Town of Livermore, Maine** (Androscoggin County, GEOID `2300140665`,
`cousubfp = 40665`) **2026** tax maps, joins them to the **2026** John E. O'Donnell &
Associates CAMA real estate tax roll (committed `2026-09-22`, tax rate `0.020950`,
certified ratio `0.59`), validates topology and reconciliation, and loads
`acquire.livermore_me`.

> All data/output/QA is namespaced under `data/livermore`, `output/livermore`,
> `qa/livermore`. Not to be confused with separate **Livermore Falls** (`cousubfp = 40770`).

## Data sources
- **Tax maps (2026)**: <https://jeodonnell.com/cama/livermore/> — 45 PDFs hosted on
  `jeo-cama-files.s3.amazonaws.com/livermore/` (`Livermore 2026 <sheet>.PDF`):
  `Cover`, `Index`, `Overall`, `R01..R14` (rural, **1 in = 500 ft**), `U01..U28`
  (urban village blow-ups, **1 in = 100 ft**).
  - 14 sheets updated July 2026 (`2026-07-14`): `R01–R04, R06–R08, R11–R12, U19–U21,
    U24–U25` (`U19, U20, U21, U24` upgraded from flattened scans to 1-bit CCITT 600 dpi
    AutoCAD Map 3D 2023 plots with `/Measure` dicts and vector text).
  - 14 flattened sheets (`Index, Overall, U02, U04–U06, U08, U12, U14–U15, U17–U18,
    U23, U28`) upgraded from 4500×3600 grayscale to **9000×7200 RGB** (~300 dpi).
  - No GeoPDF `/GPTS` viewports; parcel linework is baked raster inside each sheet.
  - Maine GeoLibrary (`Maine_Parcels_Organized_Towns/FeatureServer/10`) does **not**
    contain Livermore (`TOWN='Livermore'` returns 0 features; only Livermore Falls is present).
- **2026 Real Estate Tax Roll (CAMA)**: <https://jeodonnell.com/cama/livermore/>
  - Embedded summary table (`jeo_cama_summary.json`) + all **1,862** individual property
    assessment cards (`jeo_cards.jsonl`, 0 fetch errors).
  - Reconciles to **$0 difference**: 1,862/1,862 accounts, 1,862 unique Trio Account #s,
    land `$85,315,154` + building `$152,802,208` = total real value **`$238,117,362`**,
    exempt `$19,228,061`, net taxable `$218,889,301`, committed tax **`$4,585,731.19`**
    (expected at `0.020950` mill rate: `$4,585,730.86`, `$0.33` rounding difference;
    0 mismatches > `$0.05`). Includes 23 `-ON` building-only accounts, 2 `999-*` utility
    accounts (`$3,050,535`), and 81 Tree Growth accounts.
- **Boundary / water / roads**: Census TIGER 2024 `tl_2024_23_cousub` (`40665`),
  `tl_2024_23001_areawater`, and `tl_2024_23001_roads` (clipped to `data/livermore/reference/`).
  Cousub geodesic area = **25,212.6 ac** (land 24,076.9 ac; water 1,135.7 ac ≈ 4.5%).

## Pipeline (`src/me_livermore/`)
| stage | module | what it does |
|---|---|---|
| 0 | `download.py` | fetch 2026 PDFs; extract TIGER cousub & water |
| 0b | `fetch_cama.py` | fetch all 1,862 2026 JEO CAMA property cards |
| 0c | `parse_tax_roll.py` | reconcile counts/values/tax and normalize map-lot aliases |
| 1 | `render.py` | rasterize sheets @ 300 dpi + detect neatline frames (fixed `U02/U08/U23/U28` via dilated projection) |
| 2 | `calibrate.py` | read true plot scale from embedded `/Measure` dict |
| 3 | `vectorize.py` | **clean-wall watershed**: close hairline+dashed gaps, drop isolated text/speck blobs before DT seeding & watershed so text never splits lots or spawns noise blobs (`0.25 ac` rural floor, `0.04 ac` urban floor) |
| 4 | `labels.py` | exact PDF vector text + cached local **`glm-ocr`** (capped at 3 concurrent workers) over masked interior parcel crops |
| 5 | `index_layout.py`, `place_tiger.py` | register `Index_2026` to TIGER (0.88 px / ~9 m error), read exact UTM priors for all 42 sheets across all **4 village clusters** (`U01–U06`, `U07–U12`, `U13–U24`, `U25–U28`), then fit per-sheet `(cx, cy, theta)` via `cv2.matchTemplate` Gaussian-kernel chamfer against TIGER roads + water + boundary |
| 6 | `georeference.py` | `RES=2.5 m/px` seamless fabric: drop 48 blank sheet-collar polygons, two-pass Voronoi+empty-fill compositing, tight 12 m urban footprint, planar partition, protect labeled lots in `dissolve_slivers()`, drop interior-hole slivers < 50 m², `set_precision(1e-7)` + `make_valid` |
| 7 | `join_tax_roll.py` | multi-pass per-sheet join (`exact_lot`, `candidate_lot`, `fuzzy_lot`, `-ON` secondary attachment) with `map_acres/taxacres` collision disambiguation and unique `parcelid` enforcement |
| 8 | `validate.py`, `render_qa.py` | strict validation (overlaps > 1 m², interior-hole slivers, duplicate `parcelid`, geodesic areas) + `qa/livermore/final_parcels_vs_tiger.png` (`matplotlib PathPatch` + `Path([exterior, *interiors])`) |
| 9 | `load_db.py` | load `acquire.livermore_me` (`id integer primary key`, valid EPSG:4326 `MultiPolygon`) |

## Key 2026 improvements over 2025 draft
- **Fixed urban cluster placement**: the 2025 pipeline crammed all 28 `U` sheets into 2 fake points (up to 5.9 km off!). All 42 sheets now register individually against TIGER 2024 roads, water, and town boundary across the 4 true village clusters (including `U08` at `-35.5°`, `U15` at `+47.5°`, `U27` at `+63.5°`, `U28` at `+48°`, `R01` at `-11°`, `R03–R14` at `+6.5°..+11°`).
- **Clean-wall vectorization**: cut rural junk fragmentation by ~2–3× (e.g., `R09`: 521 → 177 polygons) and recovered full village blocks (`U08`: 13 → 84 polygons, `U13`: 17 → 77).
- **Collar filtering + 2.5 m fabric**: removed 48 blank `edge_touch` sheet-collar polygons (up to 127 ac) that were overwriting real parcels around the ponds.
- **2026 CAMA join**: jumped from 0 linked DB records / 412 raw OCR lot IDs to **1,334 linked accounts (71.64%)** and **`$171,699,200` linked value (72.11%)**.

## Direct Gemini Vision Digitization (2026-12-27 — Active Production Layer)

The automated `2.5 m/px` rasterize → `cv2.dilate(3×3)` → independent `simplify(1.2)` → `resolve_overlaps` pipeline left jagged wavy lines and pond-shore blobs around Brettuns, Round, and Long Ponds. All **42/42 sheets** (`R01–R14`, `U01–U28`, rendered at 300 DPI preserving 2026 AutoCAD vector edits) were re-digitized directly via Gemini vision (`prep_direct.py`, `direct_helper.py`, `assemble_direct.py`), georeferenced against Maine E911 roads/addresses + TIGER water/boundaries, and assembled with strict `U`-over-`R` priority, ascending-area carve-outs, smooth curved pond shorelines, and `AREAWATER` exclusion.

| Metric | Old Automated | Direct Gemini Vision |
|---|---|---|
| Polygons loaded (`acquire.livermore_me`) | 2,539 | **1,872** (straight edges, smooth shorelines) |
| Invalid geometries | 0 | **0** |
| PostGIS overlaps > 1 m² | 0 | 9 tiny rounding slivers (total `16.3 m²`) |
| Unclipped TIGER containment | — | **99.975 %** |
| Maine E911 addresses (n=1,258) | — | **90.94 %** strictly inside / **98.41 %** ≤ 15 m |
| Parcel acres vs ALAND (`24,063.2 ac`) | 24,089.5 ac | **22,424.5 ac (93.19 %)** |
| Mappable 2026 CAMA accounts linked | 1,334 / 1,862 (71.6 %) | **1,857 / 1,860 (99.84 %)** |
| Non-utility assessed value linked | $171.70M / $238.12M | **$234,919,454 / $235,066,827 (99.94 %)** |
| Area ratio median (n=1,718) | 0.935 (`69.2 %` ±25%) | **0.9802** (`77.65 %` within ±25 %) |

*Primary rows sum to `$233,132,794`; remaining linked value lives in `secondary_accounts` JSONB (`-ON`, `-T`, `U15-5-*` condos). Only `3` mappable accounts remain unlinked (`U08-016`, `R05-025`, `U15-013`, `$147,373` total); two `999-*` utility accounts total `$3,050,535`.*

### Automated Script Fixes Applied from Lessons Learned
- `vectorize.py`: preserves full 300-DPI linework (no `2×` downsampling; bold lines intentionally retained on O'Donnell urban maps where pond shorelines and major roads share the thick pen!), drops aggressive diagonal closing, and uses `shared.plat_cleanup.drop_isolated_symbols`.
- `place_tiger.py`: upgrades reference grid to `4.0 m/px` (from `6.0 m/px`) and prefers Maine E911 roads when present.
- `georeference.py`: replaces `2.5 m/px` rasterize → `dilate(3×3)` → independent `simplify(1.2)` → `resolve_overlaps` with `shared.plat_cleanup.build_shared_arc_coverage` (`1.5 m/px`, tight `d_max=12m`, pair-targeted arc relaxation floored at `1.10 m`), slashing automated vertex count from `189,019` (`74.4`/poly) → `80,096` (`31.5`/poly) with `0` invalid and `0` overlaps.

## Legacy Automated Results (`qa/livermore/validation_report.json` & `acquire.livermore_me`, superseded)
- **Parcels loaded**: **2,539** (`id` integer primary key, unique `parcelid`, `taxyear = 2026`).
- **Invalid geometries**: **0** (0 empty, 0 bad SRID, 0 multipart).
- **Interior holes**: 62 (0 slivers < 50 m²).
- **Overlaps > 1 m²**: **0 pairs / 0.0 m²** (verified in both Shapely and PostGIS).
- **Containment**: **100.0%** inside TIGER 2024 cousub `40665`.
- **Acres vs TIGER ALAND**: **100.05%** (`24,089.5 ac` PostGIS geodesic vs `24,076.9 ac` land; 95.55% of full cousub incl. water).
- **Boundary match**: **0.02%** land uncovered (`4.6 ac`); **100.0%** of land perimeter within 5 m.
- **Area reconciliation**:
  - OCR acreage (`n=845`): median ratio **0.943**, mean **1.096**, median abs error **9.0%**, **74.1%** within ±25%.
  - Linked CAMA `taxacres` (`n=1,249`): median ratio **0.935**, median abs error **10.8%**, **69.2%** within ±25%.
- **Tax-roll link**: **1,316** primary parcels (`exact_lot`: 1,265, `candidate_lot`: 31, `fuzzy_lot`: 20) + **18** linked `-ON` building secondary accounts = **1,334 / 1,862 accounts (71.64%)**; **`$171,418,308` primary + `$280,892` secondary = `$171,699,200 / $238,117,362` (72.11%)**.
  (Two unmapped `999-*` utility accounts total `$3,050,535`.)

## Limitations (honest)
- No embedded GeoPDF `/GPTS` ground control or grid ticks — placement is TIGER-anchored per-sheet chamfer matching at true plot scale, generally within tens of meters along roads/shorelines rather than survey-grade.
- Lots-to-centreline watershed + gap-fill absorbs road corridors into flanking lots.
- Remaining unmatched parcels are primarily cemeteries, unassessed strips, subdivisions where dashed lines merged/split slightly, or rotated/crowded lot labels that `glm-ocr` could not disambiguate cleanly.
