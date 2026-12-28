# Parsonsfield, ME — Tax-Map Digitizer & 2026 Tax Roll Join

Digitizes all **35 sheets** of the Town of Parsonsfield, Maine **2025 tax maps** (37
panels: rural `R1`–`R21` + urban insets `U1`–`U14`, with dual-inset sheets `U6` and
`U7` split into `U6a`/`U6b` and `U7a`/`U7b`), georeferences every panel directly to
EPSG:26919 (UTM 19N) via **Maine E911 address points** joined through the **2026 Real
Estate Tax Commitment Book**, builds a topology-clean EPSG:4326 parcel layer with
**0 invalid geometries** and **0 overlaps > 1 m²**, and loads `acquire.parsonsfield_me`.

---

## Sources & Vintage

| Dataset | Source | Vintage / Notes |
|---|---|---|
| Tax maps (35 sheets: `R1`–`R21`, `U1`–`U14`) | `https://www.parsonsfield.org/1208/2025-Tax-Maps` (per-sheet PDFs saved in `data/parsonsfield/reference/sheet_urls.json`) | 2025 Tax Maps (scanned 1970 John E. O'Donnell & Associates drawings; CivicPlus serves directly with HTTP 200 — no Cloudflare gate). All 35 cached PDFs match live server byte sizes exactly (35/35). |
| RE Tax Commitment Book | `https://www.parsonsfield.org/DocumentCenter/View/1736/Real-Estate-Commitment-Book-2026` | **2026 Taxes** (09/29/2026, mil rate `17.600`, 339 pages, born-digital TRIO PDF). Cached at `data/parsonsfield/reference/re_commitment_2026.pdf`. |
| E911 Address Points | Maine GeoLibrary `Maine_E911_Addresses_Feature` (`NG_ADDRESSESgiscommonE911`) | 1,392 Parsonsfield rooftop/driveway points (`EPSG:4326`), 1,155 matched to 2026 tax-roll situs addresses. |
| Lakes / Ponds & Hydrography | Maine GeoLibrary `Lakes_and_Ponds_Maine` + Census TIGERweb `Hydro` | Used to exclude enclosed waterbodies (Long Pond, West Pond, Randall Pond). |
| Reference Boundary & Roads | Census TIGER `tl_2024_23_cousub` (`GEOID=2303156870`, `ALAND=152,514,239 m²` / `37,687.1 ac`) + TIGERweb `Transportation` | Clip boundary and visual QA overlay. |

> **Check against Maine GeoLibrary Statewide Parcels:** `Maine_Parcels_Organized_Towns` returned `0` parcels for Parsonsfield. The town has no published digital parcel GIS layer; `re_commitment_2026.pdf` is newer than the appendix pages inside the map PDFs (Jan/Apr 2026).

---

## Key Findings (v2 Upgrade over v1)

1. **No Cloudflare block.** The migrated CivicEngage site (`parsonsfield.org/1208/2025-Tax-Maps` and `/1273/2026-Tax-Bills`) serves all PDFs directly via standard HTTP GET.
2. **v1 `sheet_layout.py` was completely wrong.** The old pipeline forced `R1`–`R21` into a 3×7 grid with `R1` at top-left `(0,0)`. Matchlines and E911 coordinates prove `R1` is the **NE** corner (Hiram/Cornish), `R3` is NW (Porter/Effingham), and southern rows span **4** sheets E–W (`R10-R11-R12-R13`, `R17-R16-R15-R14`, `R18-R19-R20-R21`).
3. **v1 rotated `R7` backward** (`R7` requires **90° CW**, not CCW, saved as `R7_upright.png`).
4. **Urban insets `U1`–`U14` hold 411/1,800 accounts (22.8%).** Splitting dual-inset sheets `U6` and `U7` into `U6a/b` and `U7a/b` enabled independent RANSAC fits at `0.153–0.255 m/px` (median residuals **3.7–13.9 m**).
5. **Dashed lines and white-out gaps caused v1's 34.8% coverage.** Closing dashes *before* CC filtering (`k_dash=11` rural, `7` urban) plus `cKDTree` collinear dangling-line bridging (`vectorize_v2.py`) preserves dashed roads/matchlines and raised coverage to **53.7% of ALAND** (`20,224.3 ac` geodesic).
6. **True scale recovered from E911.** Landscape rural sheets scan at **~0.868 m/px** (`~1,139 ft/in` at 400 dpi, 18 sheets agreeing within ±2%); `R7` scans at `1.069 m/px` (0.80× letter print); urban insets scan at `~0.174 m/px` (~5× rural).
7. **Hole preservation fix.** Running `min_hole_area=2.0` in EPSG:4326 degrees previously deleted every interior hole (causing 118 overlaps). Passing `min_hole_area=0.0` in degrees and trimming pairwise in UTM yields **0 overlaps > 1 m²** in both Shapely and PostGIS.

---

## v2 Pipeline (`src/me_parsonsfield/`)

```bash
cd src/me_parsonsfield
python3 parse_roll.py           # Parse & reconcile 2026 RE Commitment Book (1,800 accts)
python3 vectorize_v2.py --dbg   # Extract polygons from all 37 panels -> work/*.polys_v2.json
python3 ocr_sheets.py           # RapidOCR (CPU) lot & acreage labels -> work/*.ocr.json
python3 georef_e911.py          # 2-point RANSAC similarity fit to E911 -> georef/transforms_v2.json
python3 refine_transforms.py    # Solve sparse panels R10 (NH line + E911), U1, U13; scale-constrain R11
python3 build_parcels_v2.py     # Join roll, subtract overlaps, clip, validate, render QA PNG
PGHOST=graybase PGDATABASE=landstats PGUSER=claude python3 load_db.py
```

| Script | Role |
|---|---|
| `parse_roll.py` | Splits TRIO commitment PDF on horizontal rule lines, reconciles every page and Final Totals to the exact penny (`$220,138,443` total value, `$3,874,436.65` tax, `1,800` unique accounts / `1,800` unique parcelids), merges wrapped ZIP+4 lines. |
| `vectorize_v2.py` | Consensus neatline crop (`frames_v2.json`), `R7` 90° CW upright raster, `U6a/b` & `U7a/b` split, dash-join close before CC filtering, `cKDTree` collinear dangling-line bridging, hole-safe contour polygonization. |
| `ocr_sheets.py` | CPU-only RapidOCR (full-sheet + 2×2 overlapping tiles) cached in `data/parsonsfield/work/<panel>.ocr.json`. |
| `georef_e911.py` | Matches OCR lot labels and unique acreage labels to E911-geolocated roll accounts; 2-point RANSAC similarity fit (uniform scale + rotation + translation) into `EPSG:26919`. |
| `refine_transforms.py` | Anchors `R10` (1 E911 pt) on NH border + `250 Middle Rd` + median rural scale, fits `U1` (4 centroids) and `U13` (5 centroids), scale-constrains `R11` (4 inliers). |
| `build_parcels_v2.py` | Precedence-ordered (`U*` before `R*`) overlap elimination, waterbody exclusion, 4-tier matching (`ocr+e911`, `ocr_exact`, `e911_pip`, `e911_near`, `acreage_match`), EPSG:4326 hole-safe precision snapping, pairwise overlap sweep, validation report, and `PathPatch` QA plot. |
| `load_db.py` | Creates and loads `acquire.parsonsfield_me` (`id integer PRIMARY KEY`, valid `EPSG:4326` `MultiPolygon`, GiST + btree indexes) and verifies row count, validity, IDs, and PostGIS overlaps. |

---

## Results (`qa/parsonsfield/validation_report.json` & `acquire.parsonsfield_me`)

| Metric | Value |
|---|---|
| Target DB table | `acquire.parsonsfield_me` (`id integer PRIMARY KEY`, NOT serial) |
| Tax year | `2026` (mil rate `17.600`, reconciled to exact penny) |
| Commitment book totals | `1,800` unique accounts (`1,800` unique parcelids), Land `$108,187,327`, Building `$128,475,412`, Exempt `$16,524,296`, Total `$220,138,443`, Tax `$3,874,436.65` |
| Solved panels | `37 / 37` (`0` unsolved) |
| Total digitized parcels | `3,727` (`1,133` matched, `2,594` unmatched) |
| Geodesic digitized area | `20,224.3 ac` (**53.66%** of TIGER `ALAND` `37,687.1 ac`; `52.74%` of cousub including water) |
| Containment (raw / clipped) | **99.72%** raw (before clipping) / **100.0%** clipped |
| Overlaps > 1 m² | **0** (`0.0 m²`, verified in Shapely and PostGIS) |
| Invalid geometries | **0** |
| Duplicate `parcelid`s | **0** |
| Boilerplate in owner names | **0** (born-digital TRIO PDF) |
| Linked accounts | **1,133 / 1,800 (62.94%)** (`ocr+e911`: 311, `ocr_exact`: 341, `e911_pip`: 316, `e911_near`: 148, `acreage_match`: 17) |
| Linked assessed value | **$155,321,775 / $220,138,443 (70.56%)** |
| Area ratio median (calc / tax) | `0.793` (`44.7%` within ±25%) |

QA plot: [`qa/parsonsfield/final_parcels_vs_tiger.png`](../../qa/parsonsfield/final_parcels_vs_tiger.png) — rendered via `matplotlib` `PathPatch` + `Path([exterior, *interiors])`.

---

## Direct Gemini Vision Re-Digitization (2026-12-27)

All 37 panels (`R1`–`R21`, `U1`–`U5`, `U6a`/`U6b`, `U7a`/`U7b`, `U8`–`U14`) were
re-digitized directly from scanned plates via Gemini vision
(`src/me_parsonsfield/prep_direct.py`, `direct_helper.py`, `assemble_direct.py`),
recovering the un-enclosed Scott Paper / Leavitt Forest mega-tracts (`R4-20`,
`R9-25`, `R10-5`, `R11-17`, `R12-21`, `R15-9`, `R17-37` + `P/O R17-37`),
cross-sheet continuations (`P/O R-6-29`, `P/O R-18-13`, `U6b P/O 024/025`), and
Ossipee River islands (`U1` lots `3` and `5-B`).

| Metric | Previous (v2 automated) | Direct Gemini Vision |
|---|---:|---:|
| Polygons | 3,727 | **1,824** |
| Vertices / polygon | — | **10.0** (18,233 verts, 178 spikes `< 25°`) |
| Invalid geometries | 0 | **0** |
| Parcel acres (`% ALAND`) | 20,224.3 ac (53.66%) | **35,032.4 ac (93.17%)** (`35,040.0 ac` live) |
| Unclipped TIGER containment | 99.72% | **99.866%** |
| E911 inside / ≤ 15 m | — | **89.94% / 98.42%** |
| Roll accounts linked | 1,133 / 1,800 (62.94%) | **1,792 / 1,800 (99.56%)** |
| Assessed value linked | $155.3M / $220.1M (70.56%) | **$219.96M / $220.14M (99.92%)** |
| Area ratio median (`calc / tax`) | 0.793 (44.7% ±25%) | **0.9792 (74.83% ±25%)** |
| Live `publish.parcel_cousub_coverage` `w_cov` | 28.95 | **65.44 (+36.49)** (`1,824` rows, `0` missing `ownertype`) |

Only 8 roll accounts remain unlinked (6 blank-acreage/$0 accounts plus `R07-007`
`$91.6K` and `R07-008` `$88.9K` absorbed into `R07-006`). Blank white gaps visible
inside `R13`, `R15`, `R16`, `R19`, and `R21` correspond to unlabeled blank/swamp
areas on the 1970 scans.

```bash
python3 src/me_parsonsfield/prep_direct.py      # Prepare E911/water/gridded panel PNGs
python3 src/me_parsonsfield/assemble_direct.py  # Assemble 37 panels, parse P/O, join roll
python3 src/me_parsonsfield/load_db.py          # Load acquire.parsonsfield_me
```

## Honest Limitations

- **Un-enclosed mega-tracts:** Large timberland tracts with wide dashed/open sheet-edge matchlines (principally Scott Paper Co. Compartments #1–#7 on `R10`, `R11`, `R12`, `R15`, `R16`, `R17` plus `R13` lot `2` / `54` and `R4`) remain open in the raster linework, accounting for most of the uncaptured town area (very few E911 structures sit in those areas).
- **Unmatched polygons (`2,594`):** Includes vacant parcels lacking numbered `situs_addr` (no E911 point) where RapidOCR missed/garbled small hand-lettered lot numbers, plus minor un-attributed remnants after `U*`/`R*` cuts and road/cutout pockets. They remain honestly marked `tax_roll_match = 'unmatched'` with NULL owner/value.
- **Residual positional uncertainty:** Urban insets align to `~4–14 m` median residual (`U1`: `29 m`); rural sheets align to `~21–44 m` median residual (`R11`: `50 m`, `R10`: single E911 point + NH line anchor). Not survey-grade cadastre.
