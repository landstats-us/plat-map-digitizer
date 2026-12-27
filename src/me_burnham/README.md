# Burnham, Maine (`me_burnham`)

Digitizer for the **Town of Burnham, Maine** (Waldo County, FIPS `23027`,
TIGER cousub `2302709270`) 22-page James W. Sewall Company tax-map PDF
(`TAX_MAPS.pdf`, updated April 1, 2022), joined to the **2026 Real Estate Tax
Commitment Book** (printed August 21, 2026, mil rate **`20.050`**), and loaded
into `acquire.burnham_me`.

## Sources

- **Resources page:** `https://burnham-maine.us/resources`
- **Tax maps PDF (22 pp, 300 dpi native grayscale raster, 17"×11"):**
  `https://img1.wsimg.com/blobby/go/a5fbdd84-2eca-4232-90f1-4d64925d1775/downloads/TAX%20MAPS.pdf?ver=1662654232637`
  - Page 1: Property Map Index (`Index Plan`)
  - Pages 2–14: Rural maps `1`–`13` (`1" = 500'`, reduced `17/36` onto `11"×17"`)
  - Pages 15–16: Burnham Village insets `14`–`15` (`1" = 100'`)
  - Pages 17–22: Lake Winnecook shoreline insets `16`–`21` (`1" = 100'`)
- **2026 Real Estate Tax Commitment Book (196 pp, embedded digital text):**
  `https://img1.wsimg.com/blobby/go/a5fbdd84-2eca-4232-90f1-4d64925d1775/downloads/458ce555-7fc9-4fb6-93ee-09ba240cc9d5/2026%20RE%20COM.%20BK..pdf?ver=1787321547696`
- **Reference layers:** `public.scratch_me_cousub` (`2302709270`,
  `26,363.2 ac` total incl. `1,492.5 ac` water = `24,870.7 ac` land),
  `tiger_data.me_edges` (629 roads), `tiger_data.me_faces` (25 water bodies).

## 2026 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact cent-for-cent match against printed `Final Totals` (`0` page mismatches
across all 196 pages):

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 1,156 (1,154 w/ map-lot) | 1,156 (1,154 w/ map-lot) | Exact |
| Land | $55,589,100 | $55,589,100 | Exact |
| Building | $76,944,700 | $76,944,700 | Exact |
| Exempt | $8,106,300 | $8,106,300 | Exact |
| Total Assessment | $124,427,500 | $124,427,500 | Exact |
| Tax | $2,494,774.29 | $2,494,774.29 | Exact |

Only 2 accounts lack map/lot identifiers in the book: acct `1074`
(`RAYESKI JR., RAYMOND`, `$63,800`, p.154) and acct `295`
(`SAVAGE, SHANE & SAVAGE, JOHN`, `$137,500`, p.164).

## Pipeline design

1. **`rectify_sheets.py`** deskews all 22 pages (`±0.4°–1.1°`) using pure rigid
   rotations fitted to the left/right outer neatline borders (`0.38–0.73 px` RMS)
   so aspect ratio is preserved cleanly.
2. **`georeference.py`** fits the Index Plan to the TIGER town boundary
   (`29.2 m` median error), extracts sheet-center priors and north-arrow angles
   (including rotated shoreline insets `16`–`21`: `-70.2°`, `-70.6°`, `-59.6°`,
   `+30.9°`, `-67.9°`, `-91.6°`), and aligns all 21 sheets via truncated-L1
   inverse-Chamfer against TIGER roads, water shorelines, and town boundaries
   (typical median residuals **`1.2–16.0 m`**). Map `4` was finalized with a
   pure-translation shift (`s=0.922 px/m, θ=0°`) pinned to the TIGER Clinton
   corner.
3. **`vectorize.py`** extracts closed white parcel basins (`INK_THRESH=215`
   rural / `205` inset). Rural maps `1`–`13` use 1-px oriented closing kernels
   (`ks=17` at `0°/90°/±45°`) to seal dashed perimeter matchlines without
   thickening corners; shoreline insets `16, 19, 20, 21` use `ks=9` to close
   5–8 px dimension breaks while preserving 25–40 px Z-hook dashed merges
   (e.g., Map 18 lot `22`).
4. **`ocr_labels.py`** runs local `glm-ocr` (`http://localhost:8000/v1/chat/completions`,
   strictly capped at `4` workers) with a zero-example prompt and contrast boost.
5. **`src/me_burnham/sheet_overrides.json`** records visually verified label
   assignments, cross-sheet `P/O M-L` links, river/railroad/exterior drops
   (e.g., Map `8` `id=0` 531 ac Pittsfield exterior; Map `4` I-95 corridor),
   Map `6` `P/O 3-41` (`219.6 ac`), and Map `12` `P/O 11-17` (`1,053.1 ac`
   combined NE forestland), plus tax-roll-verified swaps (`6-46`, `6-36-2`,
   `6-32B`, `8-26`, `8-14-1..17-1`, `4-32`, `12-4`, `13-12C`, `9-22-1B`).
6. **`clip_merge.py`** gives `1"=100'` insets (`14`–`21`) precedence over
   rural sheets (`1`–`13`), dissolves matching `parcelid`s across sheet seams
   (`P/O`), fills non-parcel interior sliver holes (`<120 m²`), drops seam
   slivers (`<30 m²`), runs a post-WGS84 precision zero-overlap pass, and joins
   the 2026 commitment book (exact match, then unique same-map hyphen-normalized
   match, then parent sub-account rollup into `secondary_accounts`).
7. **`validate.py`** audits geometry validity, overlaps, hole slivers, TIGER
   containment, tax-roll linkage, and area ratios, and renders
   `qa/burnham/final_parcels_vs_tiger.png`.
8. **`load_db.py`** creates and loads **`acquire.burnham_me`**.

## Validation results (`qa/burnham/validation_report.json`)

| Metric | Value |
|---|---|
| Final parcels | **1,413** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.277 m²`) |
| Interior hole slivers (`< 50 m²`) | **0** |
| Total digitized area | **20,366.92 ac** (`77.2%` of `26,383.7 ac` TIGER total; **`81.9%`** of `24,870.7 ac` land area excl. `1,492.5 ac` water) |
| Containment inside TIGER 2024 | **97.703%** |
| With lot label | **798 / 1,413** (**`20,077.9 ac` / `20,366.9 ac` = `98.6%` of digitized area**) |
| Linked 2026 tax-roll accounts | **776 / 1,154** (`67.24%` of map-lot accounts) |
| Linked assessment value | **$88,854,200 / $124,427,500** (`71.41%`) |
| Linked tax dollars | **$1,781,528.71 / $2,494,774.29** (`71.41%`) |
| `calcacres / taxacres` (`n = 776`) | **median = 0.867**, p10 = 0.357, p90 = 2.172 (48.3% within ±25%) |
| Postgres table | **`acquire.burnham_me`** (`1,413` rows, `EPSG:4326` `MultiPolygon`) |

## Known caveats & follow-up opportunities

- **Unlinked accounts (380 total, 378 with map-lot):** primarily small
  post-2022 splits not drawn on the April 2022 map set, sub-accounts (`-ON`,
  `-SOL`), dense small-lot frontage clusters on Maps `3`, `4`, `5`, `6`, `8`,
  `9`, `14`, and `18` where `1"=500'` digits sit tight against dimensions, and
  unlabeled parcels inside `sheet_overrides.json` still awaiting pass-2 review.
- **Unrecovered land patches (~3,000 ac):** Map `12` `4B` (`203 ac`, open
  bottom matchline), western half of Map `6` `P/O 3-41` (~`280 ac`), Map `5`
  `4A` (`80 ac`, open corner), and small road/bog gaps along sheet seams.
- **Area-ratio tail (`p10=0.357, p90=2.172`):** a subset of `1"=500'` rural
  parcels still reflect split/combined parcels between the 1972/2022 Sewall
  linework and the 2026 commitment book (e.g., `4-12`/`4-13` printed on Map 4
  vs `4-27`/`4-32` in the 2026 roll; `8-26` swamp; `3-41` partial) plus minor
  OCR/label typos in dense clusters. Further visual pass-2 QA on Maps `3`–`9`
  and `12` will lift both `pct_ml_accounts_linked` (toward `85–92%`) and
  `pct_within_25` (toward `75%+`).
- **Map `4`:** slight ~100 m residual at the SW Clinton corner due to scanner
  paper shear between the 1972 Sewall sheet and 2024 TIGER; Sebasticook River
  and Clinton/Pittsfield corners align cleanly.

## Running

```bash
python3 src/me_burnham/parse_tax_roll.py   # Parse & reconcile 2026 commitment book
python3 src/me_burnham/rectify_sheets.py   # Deskew 22 neatlines
python3 src/me_burnham/georeference.py     # Inverse-Chamfer georeference Maps 1-21
python3 src/me_burnham/vectorize.py        # Extract candidate parcel basins
python3 src/me_burnham/ocr_labels.py       # Local glm-ocr (<=4 workers)
python3 src/me_burnham/clip_merge.py       # Precedence merge + overrides + tax roll
python3 src/me_burnham/validate.py         # Validate & render final_parcels_vs_tiger.png
python3 src/me_burnham/load_db.py          # Load acquire.burnham_me
```
