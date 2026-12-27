# Millinocket, Maine (`me_millinocket`)

Digitizer for the **Town of Millinocket, Maine** (Penobscot County, FIPS
`23019`, TIGER cousub `2301945810`, ~11,648 ac) from all **27 scanned Coolong
Land Surveys tax map sheets** (`R01`–`R08` at `1" = 500'` and `U01`–`U19` at
`1" = 100'`, plus `R07`'s `1" = 300'` subdivision inset) and `Tax-Map-Index.pdf`,
linked to the **FY27 (4-1-26) Real Estate Tax Commitment Book**.

## Sources

- Official website: <https://millinocket.org/>
- Assessing / Tax Maps portal: <https://millinocket.org/assessing/>
  - Tax Map Index: `Tax-Map-Index.pdf` (17"×11" reduced from `1" = 1500'`)
  - Rural maps: `Map-R01.pdf`–`Map-R06.pdf`, `Map-R08.pdf` (`2019/03`), `Map-R07.pdf` (`2024/08` update with `1" = 300'` Old Medway Rd inset)
  - Urban maps: `Map-U01.pdf`–`Map-U19.pdf` (`2019/03`)
  - Note: Millinocket is **not** present in Maine GeoLibrary's statewide `Maine_Parcels_Organized_Towns` ArcGIS FeatureServer (only East Millinocket, geocode `19170`, is published there).
- Tax roll / Commitment Book (FY27, April 1, 2026):
  <https://millinocket.org/wp-content/uploads/2026/10/Real-Estate-Commitment-BK-4-1-26-FY27.pdf>
  - `448` pages, mil rate **`20.900`**
  - **`2,501`** accounts (`2,501` unique, **`2,501`** with map/lot, `2,400` with printed acres)
  - Exact penny-for-penny reconciliation (`0` page mismatches):
    land `$87,478,700`, building `$343,406,100`, exempt `$93,990,200`,
    total **`$336,894,600`**, tax **`$7,041,097.14`** (including recovery of
    ActiveReports-truncated decimal on Great Lakes Hydro acct `2058` from its
    installment lines).
- Companion listings: `Map-Lot-Listing-4-1-26.pdf`, `Street-Listing-4-1-26.pdf`
- Reference layers: `public.scratch_me_cousub` (`2301945810`),
  `tiger_data.me_edges` (774 roads, 65 rail, 117 hydro), and
  `tiger_data.me_faces` (46 water polygons).

## Pipeline Architecture

1. **`render_sheets.py`** — Renders all 27 sheets + `Tax-Map-Index.pdf` at `200 dpi`
   grayscale (rotating portrait `Map-R07.pdf` 90° CW) and exports TIGER reference
   features in `EPSG:26919` (UTM 19N).
2. **`parse_tax_roll.py`** — Parses the FY27 Commitment Book (`pdftotext -layout`),
   expands composite map/lot keys (`&`, `,`, `+`), and verifies exact page and
   final total reconciliation.
3. **`georef_index.py` / `georef_sheets.py` / `refine_urban.py`** — Empirical
   reduction factor across the 17"×11" tabloid scans is `scale_mul ≈ 2.175`
   (verified on both `Tax-Map-Index` span and `U03` 50'/60' lot pitch). Each
   sheet's Coolong compass rose angle is detected automatically (verified visually
   in `qa/millinocket/compass_roses_verified.png`), paired with 1995 Millinocket
   magnetic declination (`~16.8° W`) and `Street-Listing` × TIGER pairwise
   intersection anchors. Urban sheets are refined via dual-curb corridor loss
   (centerlines in white corridors with ±hw normals hitting curb lines); `U10`
   uses a 7-point street-intersection similarity fit (`resid = 5–21 m`).
4. **`vectorize.py` / `vectorize_rural_large.py` / `extract_r07_inset.py`** —
   Contour vectorization (`thresh=215`, `MORPH_CLOSE 3×3 iter=2`) extracts
   urban/small parcels; a dedicated dashed-line closing pass (`11×11 iter=2`)
   recovers large rural timberland, mill, airport, and river lots on `R01`,
   `R04`–`R08` (`rural_overrides.py`); `extract_r07_inset.py` extracts the
   `1" = 300'` Old Medway Rd subdivision (`3-1`–`3-24`).
5. **`ocr_labels.py`** — Labels parcel interiors with local `glm-ocr`
   (`http://localhost:8000/v1/chat/completions`, capped at `4` workers) using a
   plain-text prompt, eroded interior crops (stripping frontage dimensions), and
   cubic upscaling.
6. **`clip_merge.py`** — Links OCR labels to FY27 accounts (exact, loose,
   composite, and area-guided 1-edit repair), drops neatline margin ribbons,
   restores urban close erosion (`buffer(0.42)`), clips to `2301945810`, and runs
   an iterative WGS84 `1e-7` precision zero-overlap guard.
7. **`validate.py` / `load_db.py`** — Validates geometry, pairwise overlaps,
   TIGER containment, and area ratios; renders `qa/millinocket/final_parcels_vs_tiger.png`;
   and loads `acquire.millinocket_me` (`id integer primary key`).

## Validation Summary (`qa/millinocket/validation_report.json`)

- **Parcels loaded (`acquire.millinocket_me`):** `2,363` (`1,986` labeled)
- **Linked to FY27 tax roll:** `1,841` parcels (`1,748 / 2,501` unique accounts)
- **Invalid / empty geometries:** `0`
- **Pairwise overlaps (> 0.01 m²):** `0` (`sum = 0.00 m²`, `max = 0.00 m²`)
- **TIGER `2301945810` containment:** `100.00%` (`5,321.41 ac` of `11,647.96 ac`)
- **Area ratio (`calcacres / taxacres`):** median **`0.932`**, `84.2%` within ±25%, `89.3%` within ±50%

## Caveats & Follow-Up

- **`R02`/`R03` southern peninsula (~2,147 ac land):** Drawn on `Map-R02.pdf` and
  `Map-R03.pdf` as open dashed continuations of `R06-001` (`Our Katahdin`,
  `1,225.19 ac`) and surrounding flowage/timberland (`U11-009-OTH` Great Lakes
  Hydro `888.20 ac`, `R04-009` Cassidy Timberlands `2,322 ac` balance). Left
  open rather than fabricating unmapped interior lot lines.
- **`KTP-*` (80 accounts):** Kelley's Mobile Home Park individual mobile homes
  on leased pads; no standalone polygons exist on the tax maps.
- **`U19` (0 FY27 accounts):** Lies just north of the TIGER `2301945810`
  northern township line and is clipped out to maintain `100%` TIGER containment.
- **Unmatched / unlabeled faces (522):** Includes unnumbered park/utility/right-of-way
  remnants, small slivers, and a handful of faint/hand-annotated labels (notably
  on `U10`, `U16`, and `U18`).
- **`R06-001-002` / `R01-021-2` / `R01-021-A`:** Rural sub-splits drawn without
  closed solid borders were consolidated into parent blocks (`R06-001`, `R01-021`)
  rather than guessed; future manual GIS refinement can split them using deed
  descriptions.
- **`combine.*` / `publish.*`:** Untouched per task scope.
