# St. Albans, Maine (`acquire.stalbans_me`)

Pure-vector digitization of the **Town of St. Albans, Maine** (Somerset County, FIPS `23025`, TIGER cousub `2302564850`, TIGER area `30,143.73 ac`) from 30 born-digital **Autodesk AutoCAD Map 3D 2015** vector tax-map PDFs (`albans-01.pdf`–`albans-30.pdf` plus `albansindex.pdf`, prepared by Aerial Survey and Photo, Inc., Norridgewock, Maine, April 1, 2024; `albans-30.pdf` splits into 3 panels `30A`, `30B`, `30C` = 32 logical sheets), joined to the **2026 Real Estate Tax Commitment Book** (`08/26/2026`, mil rate `12.900`).

## Sources

- **Official website:** <https://townofstalbans.net>
- **Real Estate / Tax Maps page:** <https://townofstalbans.net/pages/real-estate>
- **Index map:** `data/stalbans/raw/albansindex.pdf` (`1"=2,000'`, `/VP /Measure` `60.79408 ft/pt`)
- **Tax maps:** `data/stalbans/raw/albans-01.pdf` .. `albans-30.pdf` (`01`–`20` rural at `1"=400'`, `/Measure` `12.15882 ft/pt`; `21`–`29` and `30A/30B/30C` village/lakefront insets at `1"=200'`, `/Measure` `6.07611 ft/pt`)
- **2026 Real Estate Tax Commitment Book:** `data/stalbans/raw/2026-re-commitment-book-map.lot.pdf` (332 pp, printed `08/26/2026`, mil rate `12.900`)
- **Reference layers:** `public.scratch_me_cousub` (`cosbidfp = '2302564850'`), `tiger_data.me_edges` (roads + hydro), `tiger_data.me_faces` (permanent water: Big Indian Lake, Great Moose Lake, Little Indian Pond, Halfmoon Pond, Weymouth Pond, Footman Bog)

## 2026 Commitment Book Reconciliation (`parse_tax_roll.py`)

Exact dollar-for-dollar, penny-for-penny match against printed `Final Totals` (`0` page mismatches across all 332 pages):

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 1,917 | 1,917 (`1,916` w/ map-lot) | Exact |
| Land | `$124,533,800` | `$124,533,800` | Exact |
| Building | `$167,617,300` | `$167,617,300` | Exact |
| Exempt | `$17,697,600` | `$17,697,600` | Exact |
| Assessment | `$274,453,500` | `$274,453,500` | Exact |
| Tax | `$3,540,452.38` | `$3,540,452.38` | Exact |

Only 1 account lacks a map/lot code: acct `1928` (`TOWN OF ST. ALBANS`, `$0`, exempt municipal property).

## Pipeline (`src/me_stalbans/`)

1. `parse_tax_roll.py` — parses ActiveReports/TRIO 2026 commitment book (including `030A`, `030B`, `030C` sub-map codes and `"ON"2` leased-building suffix) with exact cent reconciliation.
2. `extract_sheet.py` — extracts AutoCAD vector layers across all 32 logical sheets (`albans-30.pdf` split along vertical `lw=1.08` panel dividers at `x=461.44` and `x=813.40 pt`), handles `albans-02`/`albans-05` road width quirk (`lw=0.96` instead of `lw=0.72`), chains exploded `lw=0.72` dash-dot-dot lake shorelines into continuous curves, bridges `lw=1.08` town-boundary dashes, and excludes title blocks, legend, and stray top-left CAD artifacts on `01`/`14`.
3. `georeference.py` — aligns `albansindex.pdf` and all 32 sheets into `EPSG:26919` using fixed embedded `/VP /Measure` scales, FFT cross-correlation over `(theta, tx, ty)` with wide rotation sweeps for rotated shoreline/village insets (`21`–`27` around `-35°..-43°`, `28` `+7.9°`, `29` `+90.0°`, `30A/B/C` `-1°..+2°`), zone bounds for `M14` and `30A/30B/30C`, and Nelder-Mead chamfer refinement against TIGER roads, water shorelines, and town boundary (`5.0–10.0 m` median road error on most sheets).
4. `polygonize_sheet.py` — polygonizes `boundary_048 + roads + shoreline + town_bdy` with tight snap (`0.85 pt`), forward ray (`8.0/11.0 pt`), and collinear endpoint-to-endpoint bridge (`<=18 pt`) across subdivision diamonds/dimension labels; drops water bodies (`>=70%` TIGER water), road corridors, and tiny slivers; isolates floating `lw=0.48` parcel-number glyph strokes.
5. `label_sheet.py` — two-pass labeling via local `glm-ocr` (`<=4` workers, SHA1 cached, zero example lot numbers in prompt): Pass 1 crops isolated `lw=0.48` glyphs 8× oversampled; Pass 2 falls back to tight high-DPI source PDF crops for unmatched polygons `>=0.06 ac`. Achieved `1,758 / 1,926` (`91.3%`) per-sheet roll-verified labels.
6. `clip_merge.py` — merges all 32 sheets with `1"=200'` insets (`21`–`29`, `30A`–`30C`) taking priority over rural sheets (`01`–`20`), subtracts TIGER water bodies, clips to `stalbans_boundary.geojson`, strips non-parcel interior-hole slivers (`area < 200 m²` or `compact < 0.25`), and runs WGS84 7-dp zero-overlap guard.
7. `recover_gaps.py` — world-space cross-sheet gap closure inside `cousub_utm - claimed_union - tiger_water` (recovers `203` polygons / `7,900.1 ac` across open dashed matchlines), strips circular north-arrow holes (`area < 3,500 m²`, `compact >= 0.90`), OCR-labels recovered gap polygons using transformed floating strokes from all 32 sheets, attaches `72` unsplit multi-lot `secondary_accounts` (where interior dividing lines are dashed `lw=0.24` private ROW/easements), strips 1 microscopic post-rounding pinhole (`M16-36`, `0.02 m²`), and re-verifies WGS84 7-dp zero overlap.
8. `validate.py` — writes `qa/stalbans/validation_report.json` and `qa/stalbans/final_parcels_vs_tiger.png`.
9. `load_db.py` — loads `output/stalbans/parcels.geojsonl` into `acquire.stalbans_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Summary (`qa/stalbans/validation_report.json`)

| Metric | Value |
|---|---|
| Final parcels (`acquire.stalbans_me`) | **2,125** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.00 m²`) |
| Interior hole slivers (`< 200 m²` or `compact < 0.25`) | **0** |
| Total digitized area | **28,299.98 ac** / `30,143.73 ac` TIGER (**93.88%**, nearly all non-water/non-road land) |
| TIGER containment | **100.0000%** |
| With lot label | **1,842 / 2,125** (`86.7%`) |
| Tax-roll linked parcels | **1,566 / 2,125** (`1,566` exact primary, `15` `multi_lot_part`) |
| Accounts linked (incl. `secondary_accounts`) | **1,657 / 1,916** w/ map-lot (**86.48%**) \| `1,657 / 1,917` total |
| Assessed value linked | **`$242,102,920` / `$274,453,500` (88.21%)** (`$228,851,370` primary) |
| Area ratio (`calcacres / taxacres`, `n=1,566`) | **median `1.003`**, p10 `0.727`, p90 `1.267` (**80.7% within ±25%**) |

## Caveats / Follow-up

- **Unlinked 2026 accounts (`259` of `1,916` with map/lot, ~`11.8%` of value):** primarily post-April-2024 splits (`006-011-01-01..03`, `002-015-01..05`), tiny/building-only sub-accounts (`-ON`, `ac=None`), lots divided only by dashed `lw=0.24` private ROW/easement lines (`30B` lots `1..18` where `1..5` and `14..18` share strips), and a few unsplit multi-lot gap polygons.
- **Large unsplit world-gap polygons (`source_sheets` includes `'world_gap_recovery'`):** `M08-42A` (`1,096.7 ac` vs `632.0 ac` deed, merged with neighboring `40B` across an open dashed line), `M17-9` (`878.3 ac` vs `111.0 ac`, merged with neighboring `M17/M18` open forestland), `M05-22` (`323.1 ac` vs `0.52 ac`, absorbed unlabeled surrounding acreage on `M05`), and `M15-52B` (`230.0 ac` vs `0.67 ac`, absorbed adjacent `M15-49` / `52-1` east of Little Indian Pond). These preserve full geometric coverage without overlapping neighbors and are flagged for optional pass-2 visual splitting against source PDFs.
- **Map vintage gap:** tax maps are dated **April 1, 2024**, while the commitment book is **August 26, 2026**, explaining ~2+ years of newer lot splits.

## Running

```bash
cd src/me_stalbans
python3 parse_tax_roll.py
python3 extract_sheet.py --all
python3 georeference.py
python3 polygonize_sheet.py --all
python3 label_sheet.py --all
python3 clip_merge.py
python3 recover_gaps.py
python3 validate.py
python3 load_db.py
```
