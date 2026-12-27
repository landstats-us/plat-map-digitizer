# Farmingdale, ME — Plat Map Digitizer

Turns the Town of Farmingdale, Maine **April 1, 2026 tax maps** (monochrome vector PDFs)
into a seamless, georeferenced parcel layer joined with the **FY2026/2027 Real Estate Tax
Commitment Book** (`taxyear = 2027`, committed August 5, 2026 after the 2026 town-wide
revaluation), validated against Census TIGER (`cousubfp=24670`, `geoid=2301124670`,
Kennebec County), and loaded into `acquire.farmingdale_me`.

## Official Sources

- **Tax Maps (April 1, 2026)**: <https://www.farmingdalemaine.org/index.asp?SEC=1669CBB4-D22B-4FA7-A38F-65D7C1185D74>
  - `Map00Index_Final.pdf` + 9 multi-page bundles (`Maps_1_to_4.pdf` through `Maps_32_to_33.pdf`, 33 detail sheets total), split into `data/farmingdale/pdfs_2026/sheets/`.
  - Note: earlier November 2024 individual PDFs remain under `data/farmingdale/pdfs/` and are used strictly as semantic masks (red = north-arrow template to drop; gray = road ROW edges).
- **Real Estate Tax Commitment Book (FY2026/2027)**: <https://www.farmingdalemaine.org/vertical/sites/%7B32B44972-31FB-40C4-A8E7-7D872AE7C7A6%7D/uploads/2027_RE_Alpha_Tax_Commitment_Book.pdf>
  - Committed `2026-08-05`, mil rate `11.500`, 249 pages, **1,454 accounts** reconciled to `$0.00` on every page and grand total:
    - Land: `$141,527,500`
    - Building: `$327,355,700`
    - Exempt: `$42,095,800`
    - Net Assessment: `$426,787,400`
    - Tax: `$4,908,055.10`

## Key Technical Findings (2026 Upgrade)

1. **Grid rotation is `-13.020°` (NOT `0.0°`).** Every sheet's red north arrow points `-13.02°` from page-up (Maine State Plane West grid north). Fitting the Index road network to TIGER `tiger.edges` (`S1100`, `S1200`, `S1400`) recovered **`rot = -13.020°`** and **`scale = 30.5685 ft/pt`** (within `0.03%` of the embedded PDF `/VP /Measure /X = 30.55931 ft/pt`), with **`9.3 m` median road residual**.
2. **Embedded `/VP /Measure` scales are authoritative** (maps are photo-reduced `2.20×` from the printed label):
   - `Index`: `30.55931 ft/pt` (~`1″ = 2200′`)
   - `Map01..Map20`: `6.11186 ft/pt` (~`1″ = 440′`, exact `5:1` to Index)
   - `Map21..Map33`: `3.05593 ft/pt` (~`1″ = 220′`, exact `10:1` to Index)
3. **All 33 detail sheets lock onto `Map00Index_Final.pdf` to sub-pixel precision** (`0.6–13.5 m`) via template cross-correlation + vector ICP (`data/farmingdale/georef/index_match_2026.json`).
4. **Full-page seamless polygonization replaces per-sheet clipping.** Assembling all 33 sheets into one `EPSG:26984` network before polygonizing closes cross-sheet rural parcels, avoids cropping `Map12`, `Map13`, `Map18`, `Map23`, and `Map31` at the old hardcoded `x=238` neatline, strips repeated template furniture (`>= 3` sheets) plus 2024 red north arrows, splits street-leaked mega-faces along TIGER roads, and applies a safe interior-hole sliver guard (filling empty holes `< 800 m²` only when unoccupied by another parcel). Town coverage jumped from **`34.1%` (784 parcels)** to **`91.9%` (`94.4%` vs `ALAND`, 1,293 parcels)** with **`0` overlaps > `1 m²`** and **`0` invalid geometries**.
5. **Cached local `glm-ocr` (`<= 3` concurrent workers) + Trio roll reconciliation.** Masked polygon crops are OCR'd via `http://localhost:8000/v1/chat/completions` (`model: glm-ocr`, cached in `data/farmingdale/work/glm_parcel_labels.json`) across 3 passes (primary sheet, secondary covering sheets, hi-res large lots `>= 4 ac`), combined with cached 2024 Tesseract tokens (`data/farmingdale/work/*.ocr.json`), and matched globally using normalized lot codes (including `-A`/`-B`/`-F` sublots and glued house+lot tokens), `situs_addr` house numbers, and geodesic `calcacres` vs `taxacres`. Secondary `-"ON"` (solar/storage) and leased-land/MHP sub-accounts are attached in `secondary_accounts` JSONB.

## Pipeline (`src/me_farmingdale/`)

| Script | Role |
|---|---|
| `config.py` | Paths, April 2026 bundle URLs, FY26/27 roll URL, exact `/VP` scales, `-13.020°` rotation, FIPS |
| `parse_commitment.py` | Parse `2027_RE_Alpha_Tax_Commitment_Book.pdf` -> `data/farmingdale/roll/commitment_2027.json` (100% page + grand-total reconciliation) |
| `build_fabric.py` | Assemble all 33 April 2026 sheets into seamless `EPSG:26984`, polygonize, drop road/rail/water/letter-counter corridors, guard interior holes -> `data/farmingdale/work/clean_faces_spwest.geojsonl` |
| `label_and_join.py` | Cached `glm-ocr` (`max_workers=3`) + 2024 OCR tokens + global roll assignment + disjoint enforcement -> `output/farmingdale/parcels.geojsonl` |
| `qa_report.py` | Render `qa/farmingdale/final_parcels_vs_tiger.png` (`PathPatch + Path([exterior, *interiors])`), write `qa/farmingdale/validation_report.json`, update `output/farmingdale/parcels_view.geojsonl` |
| `load_db.py` | Load `acquire.farmingdale_me` (`id integer PRIMARY KEY`, `MultiPolygon` `EPSG:4326`, GiST + btree indexes) and verify counts/validity/overlaps |

*(Legacy 2024 scripts `download.py`, `extract.py`, `index.py`, `assemble.py`, `georeference.py`, `validate.py`, `qa_overlay.py`, `build_app.py`, `run_all.py` remain in the directory for reference.)*

## Results (measured — see `qa/farmingdale/validation_report.json`)

| Metric | 2024 Baseline | April 2026 + FY26/27 Upgrade |
|---|---:|---:|
| Parcels | 784 | **1,293** |
| Geodesic parcel area | 2,521.5 ac | **6,787.1 ac** |
| Acres vs TIGER `ALAND` (7,193.1 ac) | 35.1% | **94.4%** |
| Total town coverage (incl. water) | 34.1% | **91.9%** |
| TIGER cousub containment | 100.0% | **100.0%** |
| Overlaps `> 1 m²` | 0 | **0** (`0.0 m²`) |
| Invalid geometries | 0 | **0** |
| Duplicate `parcelid` | — | **0** |
| Interior holes preserved | 0 | **27** |
| Linked primary parcels (owner/value) | 0 (no roll) | **954** (+ **71** secondary = **1,025 / 1,454** roll accounts, **70.5%**) |
| Linked assessed value | — | **`$265,326,200` / `$426,787,400`** (**62.2%** total; **70.3%** excl. `$49.53M` CMP transmission utility) |
| Tax year | — | **`2027`** (FY2026/2027, assessed Apr 1, 2026) |
| DB table | *(none)* | **`acquire.farmingdale_me`** |

## Known Limitations

- **Unmapped utility corridors:** `Central Maine Power` transmission account (`09-016-A`, `$49,530,600`, `11.6%` of total roll value), `Summit Natural Gas` (`00-000`, `$589,200`), and `Buckeye Pipe` (`40-13`) do not correspond to single discrete parcel polygons.
- **Unmatched polygons (`339` / `1,293`):** Primarily large rural woodland tracts whose labels were tiny/obscured or spanned multiple sheets, dense village lots where OCR merged neighboring digits/dimensions, and a few utility/ROW/easement remnants.
- **Merged / unclosed edge cases:** A few large rural parcels (e.g., SW `Map01`, `Map02`, `Map12`, `Map13`) remain merged where interior division lines are dashed or gapped across sheet boundaries; `Map29` `Browns Island` (`29-007`) is present as an unmatched island polygon.
- **Not a survey-grade cadastre:** Georeferenced via Index vector match + TIGER roads (`9.3 m` median road residual); suitable for land-analytics and visualization.
