# Alton, Maine (`me_alton`)

Digitizer for the **Town of Alton, Maine** (Penobscot County, FIPS `23019`,
TIGER cousub `2301901115`, `27,235.53 ac`) from 8 scanned **400 dpi 1-bit
CCITTFaxDecode** tax-map PDFs (`1" = 500'`, prepared 1988 by Forrest Smart,
Surveyor, revised 1997/2002, digitally scanned 2021), linked to the **2026 Real
Estate Tax Commitment Book** (`07/15/2026`, TRIO / ActiveReports, mil rate
`10.750`).

## Sources

- **Tax Information & Maps page:**
  <https://www.altonmaine.org/government/tax-information.php>
  - `alton-2021-01-17953.pdf`, `alton-2021-02.pdf`–`alton-2021-08.pdf`
    (4×2 grid, single-page 34″–36″×24″–25″, 400.00 dpi 1-bit grayscale strips,
    `0.8000 px/ft` nominal)
  - `2021-trio-map-lot.xls` (574 rows, 2021 Trio Database Map/Lot list)
- **2026 Real Estate Tax Commitment Book:**
  <https://www.altonmaine.org/_cmsupl/tax/2026-re-commitmentbook.pdf>
  - 103 pages, `07/15/2026`, mil rate `10.750`, **613 accounts** (613 unique)
  - Exact reconciliation (`0` page mismatches): land `$25,361,279`, building
    `$50,027,733`, exempt `$12,103,727`, total **`$63,285,285`**, tax
    **`$680,316.94`**
  - Excludes 2 blank `$0` records (`612`, `776`), unmapped trailer-park record
    (`619`, `$13,686`), utility map 99 (`495`, `99-16-00-00`, `$0`), and town-wide
    electric utility `01-99-00-00` (Versant Power, `$1,934,821`), leaving **608
    real-estate accounts** (`$61,336,778`).
- **TIGER reference (`graybase`):** `public.scratch_me_cousub` (`2301901115`,
  `27,235.53 ac`) and `tiger_data.me_edges` (`614` edges: `412` road, `23`
  Bangor & Aroostook Railroad, `179` hydro).

## Pipeline

1. **`parse_tax_roll.py`** — parses and reconciles `2026-re-commitmentbook.pdf`
   (`0` page mismatches) and `2021-trio-map-lot.xls`.
2. **`calibrate.py`** — detects the 4 outer frame borders on all 8 sheets and
   applies perspective homography rectification (removing `-0.91°` to `+0.58°`
   roller-scan skew and minor trapezoid distortion) into `data/alton/work/deskewed/`.
3. **`georeference.py` + `refine_georef.py`** — chamfer distance-transform
   matching of text-filtered linework against TIGER boundary, roads, rail, and
   hydrography in EPSG:26919 (`theta ≈ +10.49°` to `+11.32°` CCW matching
   magnetic `N 07° E` ~1987, `scale = 494.3–504.5'/in`, inlier median
   **`9.3–16.9 m`**).
4. **`vectorize.py`** — connected-component text/circle/tuft filtering,
   collinear dash bridging, 1-2 px hairline welding (Maps 4 & 7), targeted
   `SEAM_CLOSURES` for Maps 4 & 7, and sealed outer sheet borders (`border = 0`
   on all 8 sheets).
5. **`ocr_labels.py`** — local `glm-ocr` (`<= 4` workers) with LaTeX
   `\textcircled{...}` extraction and interior-text-cluster crops for huge
   timberland tracts.
6. **`clip_merge.py`** — absorbs 89 enclosed Forrest Smart lot-number circles
   (`0.06–0.65 ac`, `compact >= 0.62`), fills circle holes, applies verified
   `label_overrides.json`, clips strictly to TIGER `2301901115`, dissolves
   cross-sheet `P/O` tracts (`1-1`, `4-6`, `1-10`, `3-4`), rolls up sub/on
   mobile-home accounts (e.g. `08-58-*` Street's Trailer Park, `-00-99`/`-98`/`-97`),
   strips interior-hole slivers (`< 150 m²`), and enforces strict zero overlaps.
7. **`validate.py` + `load_db.py`** — independent QA metrics (`qa/alton/validation_report.json`)
   and PostGIS load into `acquire.alton_me` (`id integer primary key`).

## Final validation (`acquire.alton_me`)

- **Parcels:** **684** (`invalid = 0`, `empty = 0`, `29,651` vertices)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`, verified in both Shapely and PostGIS)
- **Interior-hole slivers (< 50 m²):** **0** (`484` genuine holes preserved)
- **Total digitized area:** **26,267.09 ac / 27,235.53 ac TIGER** (**96.44%**;
  roads, I-95, railroad, and ponds remain open)
- **Containment (TIGER Alton):** **99.9981%**
- **With lot label:** 434 / 684 (**63.5%**)
- **With taxacres:** 337 / 684 (**49.3%**)
- **2026 commitment linkage:** 339 / 684 parcels (**49.6%**), **380 / 608**
  real-estate accounts (**62.50%**), **`$40,603,891 / $61,336,778` (66.20%)**
- **Geodesic `calcacres / taxacres` (`n = 337`):** median **`0.916`**, p10
  `0.067`, p90 `2.186`, **46.0% within ±25%**
  - Major tracts: `1-1` `11,441.1 ac` vs `11,308.0 ac` (`1.012`), `4-6`
    `2,546.2 ac` vs `3,095.0 ac` (`0.823`), `4-22-2` `84.4 ac` vs `86.9 ac`
    (`0.971`), `6-47` `209.1 ac` vs `212.0 ac` (`0.986`), `6-51` `95.4 ac` vs
    `93.0 ac` (`1.026`), `7-62` `122.1 ac` vs `130.0 ac` (`0.939`), `7-86`
    `479.0 ac` vs `526.0 ac` (`0.911`).
- **QA renders:** `qa/alton/final_parcels_vs_tiger.png`,
  `qa/alton/georef_full.png`, `qa/alton/calibrate_frames.png`,
  `qa/alton/vectorize/map_1..8.poly.png`

## Caveats / follow-up

- Town website notes *"Interactive Tax Map (ARGIS) — This feature is in the works
  and will be available soon."* Maine GeoLibrary
  `Maine_Parcels_Organized_Towns/FeatureServer/10` currently returns `0` rows
  for Alton.
- Lot `2-12` (`162 ac`, *"These 8 landowners all hold 1/8 interest in this lot
  168 ac.±"*) is preserved as an unlabeled/unmatched polygon because it is not
  billed as a single account on the 2026 commitment roll.
- ~228 smaller roadside lots (primarily along Map 8 Bennoch/Old Stagecoach Rd,
  Map 6 Alton Tannery/Bennoch Rd, and Map 7 Hudson/West Old Town Rd) did not
  auto-match their 2026 roll ID on the first OCR pass; follow-up targeted OCR
  or manual `label_overrides.json` entries can lift account linkage toward
  `> 90%`.
- Map 2's `PART OF MAP 1` overlap strip (`id=1`) is mapped to `P/O 1-10` to
  bridge the narrow north-central seam between Map 1 and Map 2 without leaving
  a ~300 ac blank gap; small carved-out Map 1 lots take strict priority over it.
- Map 8 `INSET #1` (Argyle/Old Town panhandle detail) sits inside `8-137` and is
  left as part of `8-137` / `8-136`.

## Repro

```bash
cd src/me_alton
python3 parse_tax_roll.py
python3 calibrate.py
python3 georeference.py
python3 refine_georef.py
python3 vectorize.py --dbg
python3 ocr_labels.py
python3 clip_merge.py
python3 validate.py
python3 load_db.py
```
