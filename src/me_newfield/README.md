# Newfield, ME — Plat Map Digitizer

Turns the Town of Newfield, Maine **tax maps** (65 scanned PDFs: Maps 1–63 + Index + Overview)
into **georeferenced, tax-roll-joined parcel geometries** (GeoJSONL + PostGIS `acquire.newfield_me`),
using the U.S. Census county subdivision (`cousubfp=48750`, `geoid=2303148750`, York County) as the
georeferencing reference and the official **2026 Real Estate Tax Commitment Book** (revaluation year,
created August 12, 2026; mill rate `$7.630/$1,000`). All real-world areas are measured
**geodesically on the GRS80 ellipsoid**, never a flat projection.

## Sources

- **Tax maps** (checked live 2026-12-27; all 65 URLs/timestamps match `data/newfield/pdf_manifest.tsv`,
  including Map 39 updated `2025-02-11`): <https://newfieldme.org/tax_maps.php>
  - Raster scans of John E. O'Donnell & Associates (Auburn, ME, 1977) photogrammetric property maps
    (1584×2448 RGB image per page, no vector paths, no embedded text, no `/VP` GeoPDF viewports).
- **2026 Real Estate Tax Commitment Book (Map/Lot order, 316 pages, ActiveReports 11, created 2026-08-12)**:
  <https://newfieldme.org/Document%20Center/Department/Tax%20Collector/2026/Real%20Estate%20Commitment%20Book%202026%20MapLot.pdf?t=202608201150460>
  - Downloaded to `data/newfield/tax_roll/2026_re_commitment_maplot.pdf` (alongside account-number book,
    2026 reval letter, and 2026 comparison spreadsheet).
  - Reconciles **100% across all 316 pages** (`0` page mismatches, `1,768` unique accounts,
    `0` missing map/lots including all 39 combined `MM-LLL & LLL` accounts):
    - Land: `$294,245,700`
    - Building: `$310,830,200`
    - Exempt: `$10,496,000`
    - Total Assessment: `$594,579,900`
    - Tax: `$4,536,645.25`
  - Note: Maps 37, 41, 55, and 56 have 0 standalone accounts in the 2026 commitment book (large
    conservation/exempt/cross-sheet tracts assessed on neighboring sheets or exempt); Map 0 holds
    1 utility account (`0-000`, Central Maine Power Co., `$4,303,300`).

## Pipeline (`src/me_newfield/`)

```
download → render → calibrate → index → vectorize → ocr → parse_tax_roll → ocr_match → georeference → clip → validate → qa_final → load_db
```

Key modules:

| Module | Role |
|---|---|
| `download.py` | Fetch the 65 tax-map PDFs + TIGER cousub (`2303148750`) |
| `render.py` | Render each page at 300 dpi and detect the map-face neatline |
| `calibrate.py` | Measure each sheet's printed `"SCALE IN FEET 0-200-400"` bar (`ft/px ≈ 1.487`) |
| `index.py` | Fit the Index town silhouette → cousub (`RMS = 86.2 m`, `rotation = 7.203°`); **63 verified `SHEET_CENTERS_FRAC`** corrected against the Index grid |
| `vectorize.py` | Watershed tiling with **`INK_THRESH=215`, `k=7`, `dash=19`, `neck=6`** (+ automatic threshold escalation for faint scans such as Map 4), splitting previously merged rural lots (`4,366` pre-assembly polygons) |
| `ocr.py` | Cached Tesseract `--psm 11` token extraction (`data/newfield/work/<sheet>.ocr.json`) |
| `parse_tax_roll.py` | Parse `2026_re_commitment_maplot.pdf` into `data/newfield/tax_roll/tax_roll_2026.json` with exact page-by-page and grand-total reconciliation, expanding `MM-LLL & LLL` combined lots into `alias_parcelids` |
| `ocr_match.py` | Two-stage per-parcel OCR + 2026 tax-roll matcher: Stage A reuses cached Tesseract tokens, Stage B calls local `glm-ocr` (`<= 3` concurrent workers, cached in `data/newfield/work/<sheet>.glm_labels.json`) on white-masked single-parcel crops, Stage C scores 1-to-1 lot assignments with acreage reconciliation + unique-acreage fallback (`1,456 / 1,806` matched pre-assembly, `80.6%`) |
| `georeference.py` | Assemble polygons with pre-gap-fill OCR/tax-roll matches, keeping **matched tax-roll parcels whole** (clipped only to cousub, ahead of Voronoi-clipped blank neighbor margins), gap-fill at 3 m resolution, enforce strict disjointness (`0` overlaps `> 1 m²`), drop tiny interior-hole slivers (`< 20 m²`), and join 2026 roll attributes without double-counting `combined_alias` lots |
| `clip.py` | Clip fabric to TIGER cousub (`100.00%` containment) |
| `validate.py` | Geodesic area reconciliation, strict overlap checks (`> 1 m²`, `> 50 m²`, all), containment, coverage vs ALAND, and tax-roll join stats → `qa/newfield/validation_report.json` |
| `qa_final.py` | Render `qa/newfield/final_parcels_vs_tiger.png` using `matplotlib` `PathPatch` + compound `Path([exterior, *interiors])` |
| `load_db.py` | Load `output/newfield/parcels.geojsonl` into `acquire.newfield_me` (`id integer PRIMARY KEY`, valid EPSG:4326 `MultiPolygon`, GiST + attribute indexes) |

## Outputs & Final Results (2026-12-27)

- **DB table**: `acquire.newfield_me` — **3,344 rows**, `id` `1..3344` (`integer PRIMARY KEY`), `0` invalid geometries, `0` empty geometries, `0` duplicate `parcelid`s, `0` boilerplate owner names
- **Geometry & topology**:
  - Overlaps `> 1 m²`: **0** (verified in both Shapely geodesic and PostGIS `geography`)
  - Any areal overlap: **0** (`0.0 m²` max)
  - TIGER containment: **100.00%**
  - In-town geodesic area: **19,857.3 ac** (**96.15%** of TIGER ALAND `20,652.5 ac`; **92.8%** of total town `21,398.6 ac` including water)
  - Area reconciliation (`n = 735` labeled parcels): median ratio **0.924**, mean ratio **0.976**, median abs. error **11.5%**, **66.4%** within ±25%
- **2026 tax-roll join** (`taxyear = 2026`, `reconciled = true`):
  - **1,379 / 1,768** distinct accounts linked (**78.00%**), plus **10** `combined_alias` lots linked to owner/situs without double-counting value (`1,389` distinct `parcelid`s)
  - Linked assessed value: **$464,534,200 / $594,579,900** (**78.13%**)
- **QA artifacts**: `qa/newfield/final_parcels_vs_tiger.png`, `qa/newfield/validation_report.json`, `output/newfield/area_reconciliation.csv`

## Direct Gemini Vision Re-Digitization (2026-12-27)

All 63 tax sheets (`Map_1`–`Map_63`) were re-digitized directly from `raw.png` via
Gemini vision (`src/me_newfield/prep_direct.py`, `direct_helper.py`,
`assemble_direct.py`), replacing jagged watershed polygons with straight shared-arc
geometries, cross-sheet `P/O` continuation parsing (`P/O 18-21` Game Management
Area across Maps 33/34/40/41/42/55/56, `P/O 21-1`, `P/O 35-9`, `P/O 36-1`,
`P/O 57-1/57-2`, `P/O 58-1/58-4`, etc.), and an `ISLAND_LOTS` guard preserving 8
real shoreline/island lots (`57-9`, `61-13/14`, `62-99`, `63-55/56/66/67`) that
generalized Census `AREAWATER` completely erased.

| Metric | Previous (automated) | Direct Gemini Vision |
|---|---:|---:|
| Polygons | 3,344 | **1,817** (`1,819` live incl. 2 border rows) |
| Vertices / polygon | — | **7.84** (14,242 verts, 85 spikes `< 25°`) |
| Invalid geometries | 0 | **0** |
| Parcel acres (`% ALAND`) | 19,857.3 ac (96.15%) | **18,448.7 ac (89.35%)** (`18,453.4 ac` live) |
| Unclipped TIGER containment | 100.00% clipped | **99.86%** unclipped |
| E911 inside / ≤ 15 m | — | **93.62% / 99.07%** |
| Mappable roll accounts linked | 1,379 / 1,768 (78.00%) | **1,760 / 1,767 (99.60%)** |
| Assessed value linked | $464.5M / $594.6M (78.13%) | **$588.34M / $590.28M (99.67%)** |
| Area ratio median (`calc / tax`) | 0.924 (66.4% ±25%) | **0.9679 (76.81% ±25%)** |
| Live `publish.parcel_cousub_coverage` `w_cov` | 36.11 | **66.29 (+30.18)** (`1,819` rows, `0` missing `ownertype`) |

Only 7 mappable accounts remain unlinked (`45-15`, `32-4-1-3-A`, `54-70-1`,
`49-8`, `49-8-1`, `20-42`, `17-12`) — all post-1977 splits, `NO PARCEL` notes, or
the combined `49-8-2` lot on the 1977 scan. Remaining narrow white strips are
untraced `M.L.` overlap margins between adjacent 1977 sheets.

```bash
python3 src/me_newfield/prep_direct.py      # Prepare E911/water/gridded sheet PNGs
python3 src/me_newfield/assemble_direct.py  # Assemble 63 sheets, parse P/O, join roll
python3 src/me_newfield/load_db.py          # Load acquire.newfield_me
```

## Limitations

- The 1977 tax maps are ~144 dpi raster scans without embedded coordinates; sheet placement relies on the fitted Index silhouette (`RMS = 86.2 m`) and uniform scale-bar calibration (`ft/px ≈ 1.487`).
- Post-1977 subdivisions (e.g., `1-8-2`, `1-11-2`, `1-15-1-1`), cross-sheet giant tracts (Maps 37, 41, 55, 56), and non-parcel utility account `0-000` account for most unmatched roll accounts.
- A small number of large rural/multi-sheet parcels (e.g., `36-1` Carroll Materials LLC, `46-5`) match a smaller corner or split polygon on one sheet whose `calcacres` is below `taxacres`.
- Because `fill_gaps` grows parcels to cover inter-sheet seams and road corridors, individual parcel footprints are high-fidelity approximations rather than survey-grade cadastre.
