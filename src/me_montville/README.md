# Montville, Maine — Tax-Map Digitizer

Digitizes all **53 scanned 1″=200′ tax-map sheets** (`01`–`49`, `51`–`54`; no
Map 50) drafted by Austin Engineering Co. for the **Town of Montville** (Waldo
County, FIPS `23027`, cousub `2302746790`), reconciles them against the **2026
Real Estate Tax Commitment Book** (printed July 13, 2026), loads
`acquire.montville_me`, and runs through the `acquire` pipeline via
`ME_MONTVILLE_23027`.

## Sources

- **Tax maps (2021 scanned PDF, 55 pp, 300 dpi native grayscale):**
  <https://www.montvillemaine.org/_files/ugd/3de6cf_3d273cb8e715498aa0e7924e08259f5e.pdf>
  - Page 0: Cover; Page 1: `Index Plan` (`7×13` uniform rectangular grid, `NO MAP # 50`)
  - Pages 2–50: Maps `1`–`49`; Pages 51–54: Maps `51`–`54` (36″×24.6″, `1"=200'`)
- **Commitment book (2026 ActiveReports 11 / TRIO Real Estate Tax Commitment Book):**
  <https://www.montvillemaine.org/_files/ugd/3de6cf_133b310242ba4929a9c6e7e2e6292d78.pdf>
  - `195` pages, mil rate **`18.04`**
  - **1,092 accounts** (`1,092` unique; **`1,084`** with map/lot, including all
    20 Whispering Pines MHP lots `037-012-2(LOT 1..20)`)
  - Reconciled totals (`0` page mismatches): land `$39,132,600`, building
    `$80,669,500`, exempt `$11,895,148`, total **`$107,906,952`**, tax
    **`$1,946,641.55`**
- **Main page:** <https://www.montvillemaine.org/taxcollector>
- **Reference layers:** TIGER `tiger_data.me_cousub` (`2302746790`,
  `ALAND` 110,494,938 m² = 27,303.9 ac; `AWATER` 1,241,716 m²; total incl.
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
   - **Final parcel containment (TIGER):** **`98.9538%`**

## Vectorization & 10-subagent sheet verification

`vectorize.py` extracts closed white parcel basins (`INK_THRESH=222`, 3×3
elliptical close `iter=2`, small text-loop hole fill `<1,800 px²`, DP simplify
`1.2 px`), and every sheet (`01`–`49`, `51`–`54`) has a reproducible, visually
verified script in `src/me_montville/sheet_fixes/<S>.py` that:
- Labels every parcel from the crisp rectified scan (`qa/montville/<S>_verified.png`)
- Tags cross-sheet matchline partials with `owner_sheet` so `clip_merge.py`
  dissolves them seamlessly across sheet seams (e.g., `33-1` Kingdom Land LLC
  dissolves across sheets `27`/`32`/`33`/`38`/`39` to `1,035.0 ac` vs `1,033.0 ac` roll!)
- Recovers parcels dropped by `buffer(0)` MultiPolygon returns or faint scan
  breaks (including **98** Ledge Pond camp lots on sheet `32`!)
- Verifies **0 invalid polygons** and **0 internal overlaps** per sheet.

## Final validation (`validate.py`)

- **Parcels:** **1,153** (`Invalid/empty: 0`)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`)
- **Containment (TIGER Montville):** **`98.9538%`**
- **Total digitized area:** **`24,927.53 ac`** (`91.3%` of `ALAND` 27,303.9 ac;
  `90.28%` incl. water — the un-inked NE corner of **Frye Mountain WMA `13-99`**
  accounts for ~765 ac of the gap: `1,959.5` drawn vs `2,725.0 ac` roll)
- **With lot label:** `1,141 / 1,153` (`99.0%`)
- **Linked 2026 commitment book:** `1,013 / 1,153` parcels, **`1,046 / 1,084`**
  map/lot accounts (**`96.5%`**), **`$102,236,452 / $107,906,952`** (**`94.75%`**
  total; **`97.7%`** excluding the 4 town-wide `060-*` utility accounts totaling
  `$3.25M`)
- **Geodesic `calcacres / taxacres` (`n = 994`):** median **`0.937`** (p10
  `0.644`, p90 `1.291`, `74.5%` within ±25%; Maine assessing practice often
  includes road ROW in tax acres)

## Remaining unlinked accounts

- **4 town-wide utility accounts (`060-*`, `$3,251,000`):** `060-001` Maritimes
  & Northeast Pipeline, `060-004` Buckeye Pipe Line, `060-005` Central Maine
  Power (`$2,788,700`), `060-009` Verizon Wireless.
- **34 unlinked real-estate accounts (`output/montville/reconciliation_2026.json`):**
  primarily post-2021 splits not yet drawn on the 2021 map set (e.g., `4-3-A`,
  `6-16-1`, `7-33-1-2`, `8-6-1`, `13-6-1`, `14-7-1-2`, `28-7-1`, `28-7-2`,
  `31-17-1`, `34-6-1-1`, `38-2-1-3`, `40-4-3`, `40-10-1`, `40-13-2`, `40-14-1`,
  `40-14-4`, `44-1-1`, `47-10-1-3`, `47-14-2`, `48-28-2`, `51-21-1`, `53-23-1`).
- **8 roll accounts without map/lot:** `acct 744` (`182 ac`, `"Howard Road
  021-009, 10 & 11"`), `acct 531` (cemetery), `acct 733`, plus 5 Ledge Pond /
  Blessing Drive accounts (`127`, `129`, `130`, `323`, `761`).

## Repro

```bash
cd src/me_montville
python3 parse_tax_roll.py       # parse & reconcile 2026 Commitment Book
python3 render_and_rectify.py   # render 150 dpi & perspective-warp 53 neatlines
python3 mosaic_georef.py        # fit 7x13 grid via inverse-Chamfer to TIGER
python3 vectorize.py            # extract raw white-basin polygons
for f in sheet_fixes/*.py; do python3 "$f"; done
python3 clip_merge.py           # stitch across seams, dissolve, roll rollup
python3 validate.py             # independent geometry & roll validation
python3 load_db.py              # load acquire.montville_me

# Run through the acquire Ray pipeline:
cd ../../../acquire
python runner.py --url 'montville://23027/montville_me' --handler_name ME_MONTVILLE_23027 --geoid 23027 --tail
```
