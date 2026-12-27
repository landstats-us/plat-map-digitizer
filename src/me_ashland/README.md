# Ashland, Maine (`me_ashland`)

Digitizer for the **Town of Ashland, Maine** (Aroostook County, FIPS `23003`,
TIGER cousub `2300301710`, `52,150.58 ac` TIGER boundary) from all **53 James W.
Sewall Company tax map sheets** (`01`–`36` rural at `1" = 400'`, `37`–`53`
village/inset at `1" = 100'`) and `Ashland List of Maps.pdf` (1978 index),
linked to the **1,243 public municipal tax card PDFs** (2021 assessment year).

## Sources

- Official website: <https://townofashland.org/>
- Code Enforcement / Assessing menu: <https://townofashland.org/departments/code-enforcement/#Assessing>
- Tax Maps Google Drive folder (55 files: `Ashland List of Maps.pdf`, `Ashland Map 1.pdf`–`Ashland Map 53.pdf`, `Zoning Map.jpg`):
  <https://drive.google.com/drive/folders/1HdNvU0_3k5OIDYuxfl4U1K1wHwvONK0e>
  - All 54 map PDFs contain native `9000 × 7200` 1-bit CCITT raster images at `300 dpi` (`30" × 24"`).
  - Note: Ashland is **not** present in Maine GeoLibrary's statewide `Maine_Parcels_Organized_Towns` ArcGIS FeatureServer (`count = 0`).
- Tax Cards Google Drive folder (52 subfolders, `1,243` text-selectable PDF cards, `1,238` unique `Map Lot` parcels, `2021` tax year):
  <https://drive.google.com/drive/folders/1aziGM9LOjF7yW-2ZBm5Qh9Kv6sPONPmv>
  - Total Roll Value (`2021`): **`$73,181,900`**; Sum Acreage: **`49,302.08 ac`** (`1,202` cards with acreage).
  - Folders for Maps `12`, `29`, `33`, `34` are empty and Map `35` is absent because those border sheets consist primarily of `P/O` continuations of large timberland parcels whose tax cards reside on neighboring sheets (e.g. `025-001` `3,094 ac`, `030-001` `2,009 ac`, `016-004` `1,349 ac`).
- Reference layers: `public.scratch_me_cousub` (`2300301710`), `tiger_data.me_edges` (`395` roads, `31` rail segments, `179` hydro segments), and `tiger_data.me_faces`.

## Pipeline Architecture

1. **`parse_tax_roll.py`** — Coordinate-based PyMuPDF parser extracting all `1,243` tax card PDFs (`0` skipped) into `data/ashland/intermediate/tax_roll.json` (`1,238` unique parcels, `100%` with owner and 2021 total value).
2. **`georef_index.py`** — Inverse-Chamfer fit of `index.png` against TIGER boundary, rail, hydro, and roads (`med_m = 12.7 m` across all 4 layers).
3. **`georef_sheets.py`** — Two-stage similarity fit for all 53 sheets locked around the empirical Sewall `30" × 24"` @ `300 dpi` scale (`scale_mul ≈ 1.0054`, `±1.2%`), using tax-card street-name filtering (`situs_addr`) and dual-curb corridor loss for village sheets (`37`–`53`) and boundary-weighted Chamfer for rural sheets (`01`–`36`). Sheet `53` is anchored specifically to the Frenchville Rd bend inside Map `28` (`med_m = 2.5 m`).
4. **`vectorize.py`** — Three-tier closing extractor (`ksz=7/5` solid lines, `ksz=27/19` short dashes/text gaps, directional `HV 85/55` dashed match-line & lot-line closer) preserving nested island parcels and flagging elongated road/rail/river corridors. Yields `1,811` raw polygons (`55,805.8 ac` pre-dedup).
5. **`ocr_labels.py`** — Local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at `4` workers) on white-masked, eroded interior text-cluster crops (`22.5 poly/s`, cached in `data/ashland/intermediate/ocr_cache.json`).
6. **`clip_merge.py`** — Filters `glm-ocr` markdown/LaTeX hallucinations, matches labels to `tax_roll.json` (`matched`, `matched_ocrfix`, `matched_area_1edit`, `matched_part`, `po_matched`), runs 1-to-1 best-area deduplication to prevent frontage dimensions (`66'`, `75'`, `132'`, etc.) from stealing tax cards, prioritizes `1" = 100'` village sheets over `1" = 400'` rural sheets, clips strictly inside `2300301710` (`-2 cm` tuck), strips interior-hole slivers `< 10 m²`, and enforces an iterative WGS84 `1e-7` precision zero-overlap guard.
7. **`validate.py` / `load_db.py`** — Verifies topology, overlaps, containment, and area ratios; renders `qa/ashland/final_parcels_vs_tiger.png`, `final_village_vs_tiger.png`, and `final_sheridan_vs_tiger.png`; and loads `acquire.ashland_me` (`id integer primary key`).

## Validation Summary (`qa/ashland/validation_report.json`)

- **Parcels loaded (`acquire.ashland_me`):** `1,641` (`1,173` labeled)
- **Linked to 2021 tax cards:** `1,022` polygons (`941` exact, `18` 1-edit area-guided, `5` OCR-fix, `33` multi-part, `25` `P/O` continuations)
- **Unique tax accounts matched:** `957 / 1,238` (`77.3%`; `79.6%` of the `1,202` acreage-bearing cards)
- **Total mapped area:** `48,101.58 ac` of `52,150.58 ac` TIGER boundary (**`92.24%`**; tax roll sum = `49,302.08 ac`)
- **TIGER `2300301710` containment:** **`100.0%`** (`outside_area_m2 = 0.0`)
- **Invalid / empty geometries:** **`0` / `0`**
- **Interior-hole slivers (`< 10 m²`):** **`0`**
- **Pairwise overlaps (`> 0.01 m²`):** **`0`** (`sum = 0.0 m²`, `max = 0.0 m²`)
- **Area ratio (`calcacres / taxacres`, `n=964`):** median **`0.9919`**, **`75.83%`** within `±25%`, **`84.02%`** within `±50%`

## Caveats & Follow-Up

- **Tax year:** Public Google Drive tax cards carry **`2021`** valuations; no newer downloadable real-estate commitment book was published on `townofashland.org`.
- **Leased-land buildings (`-ON`):** `24` tax cards carry `-ON` suffixes (and `36` total cards have `0`/blank acreage) with no standalone land polygon on the tax maps.
- **Unclosed rural sheet strips (~4,049 ac total including Aroostook River, ponds, roads, and B&A rail):** A few faint/wide-gap rectangular border strips on Maps `03`, `04`, `07`, `11`, `15`, `26`, `30`, `35` remain white rather than fabricating unverified lines.
- **Unmatched polygons (`619`):** Includes unnumbered town/water/rail parcels, `P/O` border continuations on timberland maps (`12`, `29`, `33`, `34`, `35`) whose `P/O` labels were faint or omitted inside the crop, and small unlinked village/rural parcels whose labels were obscured by dimensions or faint scans.
- **Scope:** `combine.*`, `publish.*`, root `README.md`, and other town directories were left untouched.
