# Montville, Maine — Tax-Map Digitizer

Digitizes all **53 scanned 1″=200′ tax-map sheets** (`01`–`49`, `51`–`54`; no
Map 50) drafted by Austin Engineering Co. for the **Town of Montville** (Waldo
County, FIPS `23027`, cousub `2302746790`), fills the unmapped NE interior of
Gene Letourneau (Frye Mountain) WMA (`13-99`) from the official MDIFW surveyed
WMA boundary, reconciles against the **2026 Real Estate Tax Commitment Book**
(printed July 13, 2026), loads `acquire.montville_me`, and runs through the
`acquire` pipeline via `ME_MONTVILLE_23027`.

## Sources

- **Tax maps (2021 scanned PDF, 55 pp, 300 dpi native grayscale, created 2021-11-15):**
  <https://www.montvillemaine.org/_files/ugd/3de6cf_3d273cb8e715498aa0e7924e08259f5e.pdf>
  - Page 0: Cover; Page 1: `Index Plan` (`7×13` uniform rectangular grid, `NO MAP # 50`,
    no tax-map sheets drafted for the central-NE interior of Frye Mountain WMA)
  - Pages 2–50: Maps `1`–`49`; Pages 51–54: Maps `51`–`54` (36″×24.6″, `1"=200'`)
- **Commitment book (2026 ActiveReports 11 / TRIO Real Estate Tax Commitment Book, created 2026-07-13):**
  <https://www.montvillemaine.org/_files/ugd/3de6cf_133b310242ba4929a9c6e7e2e6292d78.pdf>
  - `195` pages, mil rate **`18.04`**
  - **1,092 accounts** (`1,092` unique; **`1,084`** with map/lot, including all
    20 Whispering Pines MHP lots `037-012-2(LOT 1..20)`, plus **`8`** without a
    structured `Map/Lot` line — 6 of which explicitly list their map/lots inside
    `situs_addr` and 1 confirmed via consecutive deed/address)
  - Reconciled totals (`0` page mismatches): land `$39,132,600`, building
    `$80,669,500`, exempt `$11,895,148`, total **`$107,906,952`**, tax
    **`$1,946,641.55`**
- **Unmapped Frye Mountain WMA reference (`data/montville/reference/frye_wma_mdifw.geojson`):**
  Official Maine DIFW `MaineDIFW_WildlifeManagementAreas` FeatureServer
  (`PROJECT='Gene Letourneau (Frye Mountain) WMA'`, `IFW_ID='0333001'`, edited
  Sept 2023 from surveyed polyline data; 5,138.3 ac total, 3,360.3 ac in
  Montville). Used solely via exact `difference()` to fill the **1,328.24 ac**
  unmapped NE interior of `13-99` where no Austin Engineering sheet exists.
- **Main page:** <https://www.montvillemaine.org/taxcollector> (verified live
  2026-12-27; page `<lastmod>2026-12-21</lastmod>` still links to the exact same
  2021 Tax Maps PDF, 2026 Commitment Book PDF, and older 2025 Commitment Book;
  direct HEAD on `_files/ugd/` returns Cloudflare `cf-mitigated: challenge`
  HTTP 403). Checked `maineassessment.com`, `hamlinassociatesinc.com`,
  `nmgis.com`, `jeodonnell.com`, and Maine GeoLibrary
  `Maine_Parcels_Organized_Towns` FeatureServer (`count=0` for Montville).
- **Reference layers:** TIGER `tiger_data.me_cousub` (`2302746790`,
  `ALAND` 110,494,938 m² = 27,303.89 ac; `AWATER` 1,241,716 m²; total incl.
  water 27,610.63 ac), `tiger_data.me_edges` (452 roads), and
  `tiger_data.me_faces` (13 water bodies).

## Rectification & inverse-Chamfer mosaic georeference

1. **`render_and_rectify.py`** renders each of the 53 map pages at `150 dpi`
   grayscale, fits all 4 outer black neatline borders robustly, and
   perspective-warps each sheet to canonical `3600×2400` px.
2. **`mosaic_georef.py`** places all 53 sheets onto the exact `7×13` Index
   Plan grid (`col`: 0..12 = N→S, `row`: 0..6 = E→W) and optimizes a rigid
   isotropic 4-DOF similarity transform (`sc_mul = 0.9852`, `aspect_mul = 1.0000`,
   `theta = 6.289°`, `tx = -254.0 m`, `ty = -479.4 m`) via inverse-Chamfer
   projection of all **452 TIGER roads + town boundary** onto the mosaic ink
   distance transform:
   - **Median road error:** **`15.2 m`** across the full 111.65 km² town
   - **Median town-boundary error:** **`25.0 m`**
   - **Drawn ink inside TIGER boundary:** **`95.62%`**
   - **Final parcel containment (TIGER):** **`99.0067%`**

## Vectorization, sheet verification & linkage audit

`vectorize.py` extracts closed white parcel basins (`INK_THRESH=222`, 3×3
elliptical close `iter=2`, small text-loop hole fill `<1,800 px²`, DP simplify
`1.2 px`), and every sheet (`01`–`49`, `51`–`54`) has a reproducible, visually
verified script in `src/me_montville/sheet_fixes/<S>.py`.

### Dec 2026 audit & improvements

- **Frye Mountain WMA (`13-99`):** Reassigned `6-UNK-002` (94.8 ac, labeled
  "Frye Mountain State Game Management Area" on sheet 06) and `24-UNK-002`
  (11.3 ac, "State" south of Morrill Rd on sheet 24) to `13-99`, and filled the
  **1,328.24 ac** unmapped NE interior from MDIFW `IFW_ID 0333001` via exact
  difference (0 overlap; total `13-99` = `3,337.46 ac` vs 3,360.3 ac MDIFW in
  Montville; town `ALAND` coverage rose from **`91.30%` → `96.17%`**).
- **Sheet 26 & 32 Ledge Pond fixes:**
  - Recovered missing lot **`32-14`** (dropped below `MIN_FACE_PX` by bold digit
    `14` ink; digitized from exact 5× scan corners) and fixed `32-15-16`
    (Z-hooked on scan; previously mislabeled `14-15` + separate `16`), matching
    `acct 323` (`Fuller, Loren & Terri A.`, `"Ledge Pond Rd. 032-015 & 016"`,
    deed `B1708P126`).
  - Labeled `32-UNK-001` as **`32-55`**, matching `acct 373` (`Fuller, Loren &
    Terri A.`, deed `B1708P126`, adjacent to Fuller's `056TO059`).
  - Dissolved cross-sheet `32-45` & `32-46` (sheet 26) into Z-hooked
    **`32-45-46`** (`acct 129`, `"29 Blessing Drive 032-045 & 046"`), and
    dissolved `32-47` corner (sheet 32) into **`26-47`** (`acct 127` with
    `26-48`, `"Ledge Pond 032-047 & 048"`).
- **Verified explicit tax-roll links (`clip_merge.py`):**
  - `EXTRA_PARENT_LINKS`: added **`4-3-A` → `4-3`** (`acct 1173`, `72.9 ac`,
    same owner Patricia S Ashland; `14.6 + 72.9 = 87.5 ac` vs `94.74 ac` drawn).
  - `EXTRA_PID_TO_ACCT` (multi-lot secondary rows carry `owner`/`tax_account`/
    `deed_ref` with `NULL` values so `SUM(total_value)` never double-counts):
    - `21-9`, `21-10`, `21-11` → `acct 744` (`"Howard Road 021-009, 10 & 11"`, `182.0 ac`, `$87,800`)
    - `26-91`, `26-92`, `26-93` → `acct 130` (`"Blessing Dr. lots 026-091, 92 & 93"`, `0.6 ac`, `$9,600`)
    - `26-47`, `26-48` → `acct 127` (`"Ledge Pond 032-047 & 048"`, `0.46 ac`, `$10,400`)
    - `32-12-13` → `acct 761` (`"Ledge Pond 032-012 & 013"`, `0.28 ac`, `$7,500`)
    - `32-15-16` → `acct 323` (`"Ledge Pond Rd. 032-015 & 016"`, `0.18 ac`, `$5,900`, `B1708P126`)
    - `32-45-46` → `acct 129` (`"29 Blessing Drive 032-045 & 046"`, `0.75 ac`, `$59,800`)
    - `47-17-1` → `acct 733` (`"110 N TROTTING PARK"`, `15.0 ac`, `$181,100`, Beach, deed `B3757P168` consecutive with adjacent `48-45-3` `B3757P167`)
    - `25-10-1`, `25-10-2` → `acct 655` (`025-010`, `12.0 ac`, `$94,800`, `32 DARCI LANE`, Lamont)
    - `25-4-1-2-1-3` → `acct 184` (`025-004-1-2-1-1`, `9.0 ac`, `$17,600`, Thompson)
    - `44-5` → `acct 1170` (`044-005-2-2`, `13.0 ac`, `$33,900`, Eccleston, deed `B5095P306` shared with adjacent `44-5-2`)
- **Interior-hole sliver guard:** drops micro-holes `< 25 m²` (`0` remaining).

## Final validation (`validate.py` / `output/montville/validation_report.json`)

- **Parcels:** **1,148** (net `-5` vs 1,153 after dissolving 6 duplicate
  fragments into `13-99`, `32-45-46`, `26-47`, `32-15-16` and recovering
  missing lot `32-14`; `Invalid/empty: 0`, `Tiny holes <25 m²: 0`)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`)
- **Containment (TIGER Montville):** **`99.0067%`**
- **Total digitized area:** **`26,256.86 ac`** (**`96.17%`** of `ALAND`
  27,303.89 ac; `95.10%` of total 27,610.63 ac incl. water)
- **With lot label:** `1,139 / 1,148` (`99.2%`)
- **With owner / value:** `1,030 / 1,148` (`89.7%`) owner; `1,024 / 1,148`
  (`89.2%`) non-null value (`6` `multi_lot_secondary` rows hold `NULL` value to
  avoid double-counting)
- **Linked 2026 commitment book:** **`1,051 / 1,084`** map/lot accounts
  (**`97.0%`**); **`1,058 / 1,092`** ALL accounts (**`96.9%`**);
  **`$102,829,552 / $107,906,952`** (**`95.29%`** total; **`98.25%`** excluding
  the 4 town-wide `060-*` utility accounts totaling `$3.25M`)
- **Geodesic `calcacres / taxacres` (`n = 1,004`):** median **`0.935`** (p10
  `0.642`, p90 `1.286`, `74.3%` within ±25%)
- **QA plot:** `qa/montville/final_parcels_qa.png` (hole-aware `PathPatch`)

## Remaining unlinked accounts (`output/montville/reconciliation_2026.json`)

- **4 town-wide utility accounts (`060-*`, `$3,251,000`):** `060-001`, `060-004`,
  `060-005` (CMP `$2,788,700`), `060-009` (Verizon cell tower).
- **29 remaining unlinked real-estate accounts:** 17 post-2021 deeded splits
  not yet drawn on the 2021 map set (`6-16-1`, `7-25-1`, `7-33-1-2`, `8-6-1`,
  `13-6-1`, `14-7-1-2`, `26-16-1`, `28-7-1`, `28-7-2`, `31-17-1`, `38-2-1-3`,
  `47-10-1-3`, `48-28-2`, `51-21-1`, `53-23-1`, plus pre-2021 unsplit parcels
  `8-2-2`, `9-10-1`, `21-3-1`, `34-6-1-1`, `40-4-3`, `40-10-1`, `40-13-2`,
  `40-14-1`, `40-14-4`, `44-1-1`, `47-14-2`), unlocated legacy accounts
  `6-20` (25 ac, Narrow Gauge Rd) and `26-32` (1 ac, Ledge Pond), and `$0`
  account `45-ETE` (Maritime Energy).
- **1 roll account without map/lot:** `acct 531` (`4.0 ac`, `$18,700`, `"ceme"`,
  Tolman).

## Repro

```bash
cd src/me_montville
python3 parse_tax_roll.py       # parse & reconcile 2026 Commitment Book
python3 render_and_rectify.py   # render 150 dpi & perspective-warp 53 neatlines
python3 mosaic_georef.py        # fit 7x13 grid via inverse-Chamfer to TIGER
python3 vectorize.py            # extract raw white-basin polygons
for f in sheet_fixes/*.py; do python3 "$f"; done
python3 clip_merge.py           # stitch across seams, fill 13-99 WMA, roll rollup
python3 validate.py             # independent validation + hole-aware QA plot
python3 load_db.py              # load acquire.montville_me (id integer primary key)

# Run through the acquire Ray pipeline:
cd ../../../acquire
python runner.py --url 'montville://23027/montville_me' --handler_name ME_MONTVILLE_23027 --geoid 23027 --tail
```
