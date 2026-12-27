# Lee, Maine (`me_lee`)

Digitizer for the **Town of Lee, Maine** (Penobscot County, `county_geoid=23019`,
`cosbidfp=2301938530`) **24 scanned James W. Sewall Co. tax-map sheets**
(`01`–`12` rural at `1″=500′ ±`, `13`–`24` village/lakefront insets at
`1″=100′ ±`, plus Index Plan page 0; originally 1976, revised April 1,
1992–1993), linked to the **2025 Real Estate Tax Commitment Book** (TRIO
15.200, printed August 12, 2025).

## Sources

- **Tax maps page:** <https://townofleemaine.com/tax-maps/>
- **Tax maps master PDF (25 pp, ~74 MB, 14400×9650 scanned grayscale):**
  <https://townofleemaine.com/wp-content/uploads/2021/10/tax-maps-town-of-lee.pdf>
  - Page 0: `PROPERTY MAP INDEX` (`3×4` rural grid: N `[10,11,12]`, `[7,8,9]`, `[4,5,6]`, S `[1,2,3]`)
  - Pages 1–12: Rural maps `1`–`12` (`1″=500′ ±`)
  - Pages 13–24: Inset maps `13`–`24` (`1″=100′ ±`) covering Mattakeunk Pond / Silver Lake (`13`–`18`, `24`) and Lee Village / Route 6 (`19`–`23`)
- **Tax commitment page:** <https://townofleemaine.com/tax-commitment/>
- **2025 Real Estate Tax Commitment PDF (206 pp, mil rate `15.200`):**
  <https://townofleemaine.com/wp-content/uploads/2025/09/2025-re-commitment.pdf>
- **Reference layers:** `public.scratch_me_cousub` (`2301938530`, `25,447.1 ac` total; `tiger_data.me_cousub` `ALAND = 24,745.8 ac`, `AWATER = 701.3 ac`), `tiger_data.me_edges` (`402` roads), `tiger_data.me_faces` (`17` water polygons).

## 2025 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact penny-for-penny match against printed `Final Totals` (`0` page mismatches):

| Metric | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 1,225 (1,223 w/ map-lot) | 1,225 (1,223 w/ map-lot) | Exact |
| Land | $61,121,000 | $61,121,000 | Exact |
| Building | $83,032,800 | $83,032,800 | Exact |
| Exempt | $17,194,020 | $17,194,020 | Exact |
| Total Assessment | $126,959,780 | $126,959,780 | Exact |
| Tax | $1,929,788.54 | $1,929,788.54 | Exact |

The 2 accounts without map/lot are electric utilities: `479` (`EASTERN MAINE ELECTRIC & COOPERATIVE INC`, `$18,200`) and `417` (`VERSANT POWER`, `$2,007,700`).

## Pipeline design

1. **`rectify_sheets.py`** — Detects the shared outer mylar neatline border across all 24 scanned sheets at 150 DPI (`5400×3600 px`) via RANSAC-style strip fitting and perspective-rectifies to `4436×3484 px` (`skew <= 0.53°`, width Δ `<= 1.4 px`).
2. **`mosaic_georef.py`** — Lee's 1790s Penobscot County town lines are rotated **`+13.43°` CCW** from UTM 19N North. Fits all 12 rural sheets (`01`–`12`) via inverse-Chamfer to TIGER roads, town boundary, and water bodies at nominal `1″=500′` scale (`1.0148 m/px`, `sc_mul` median `1.0000`), with seam alignment bringing `M10`/`M11`/`M12` `WINN` borders within `<= 5.1 m` of TIGER and `M09` aligned between `M06` and `M12`.
3. **`georef_insets.py`** — Fits all 12 `1″=100′` inset maps (`13`–`24`, `0.2030 m/px`) around their north-arrow headings and rural cutout centers to TIGER roads/shorelines (`1.9–11.0 m` median road/water error). `M21` (Lee Village four-corners) uses an exact 2-point TIGER road-intersection similarity (`Lee Rd × Winn Rd` and `Lee Rd × Dam Rd`, `th = -60.61°`, `sc = 0.9824×`).
4. **`vectorize.py`** — Extracts closed white parcel basins (`INK_THRESH=230`, 3×3 elliptical close `iter=1`, text-loop hole fill) with surgical matchline seal strokes for dashed/open edges on `01`, `03`, `05`, `06`, `09`, `11`, `12` (`M09` `9-4`, `M12` `P/O 9-4`, `M01` `1-2`/`1-28`/`P/O 2-19`, `M06` `6-31`, `M11` `11-8`/`11-8A`).
5. **`ocr_labels.py`** — Reads lot numbers using local `glm-ocr` (`<= 4` workers) with a hyphen/suffix-preserving lot regex (`10-A` ↔ `10A`, `51-A`, `1-C`, `28-4A`, `12-A`).
6. **`clip_merge.py`** — Punches out high-res insets (`13`–`24`) ahead of rural sheets (`01`–`12`), dissolves same-`parcelid` cross-sheet `P/O` parcels (`9-4`, `2-19`, `12-1`, etc.), strips spurious interior sliver holes (`< 500 m²` or `area/perim < 2.0 m` and `< 2,000 m²` not enclosing another parcel), clips to TIGER `2301938530`, enforces strict zero pairwise overlap in `EPSG:4326`, and joins `tax_roll_2025.json`.
7. **`validate.py` & `load_db.py`** — Writes `qa/lee/validation_report.json`, `qa/lee/final_parcels_vs_tiger.png`, and loads **`acquire.lee_me`** (`id integer primary key`, `MultiPolygon` `EPSG:4326`, GiST + attribute indexes).

## Validation results (`qa/lee/validation_report.json`)

| Metric | Value |
|---|---:|
| Final parcel features | **1,061** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.0000 m²`) |
| Interior holes (after sliver guard) | **69** (`30` spurious holes removed) |
| Total digitized area | **22,859.60 ac** (`89.83%` of `25,447.14 ac` TIGER total; **`92.38%`** of `24,745.8 ac` land) |
| Containment (TIGER `2301938530`) | **100.0000%** |
| With lot label | **877 / 1,061 (82.7%)** |
| Tax-roll linked parcels | **813 / 1,061** |
| Map/lot accounts linked | **830 / 1,223 (67.87%)** |
| Total assessment linked | **$81,430,580 / $126,959,780 (64.14%)** |
| Area ratio (`calcacres / taxacres`, n=813) | **med = 0.931**, p10 = 0.559, p90 = 1.394 (**69.9%** within ±25%) |

## Caveats & follow-up opportunities

- **1992–1993 map vintage vs. 2025 tax roll:** Because Lee's official online tax maps were last revised April 1, 1992–1993, post-1993 subdivisions and faint hand-drawn pencil splits (e.g., `M10` `18-1..7`/`19-1..8`/`3-B07..5-B06`, `M02` `63-C-8..12`/`38-4..14`, `M04` `11-9..11-K`, `M05` `11-1..11-13`, `M06` `24-2..24-7`/`7-1..7-11`, `M07` `14-1..14-7`/`15-B..15-I`, `M08` `35-1..35-12`) account for most of the `393` unlinked roll accounts. Newer town maps would be required to draw those lot lines.
- **Minor remaining unclosed pockets (~4–5% of land):** `M05`↔`M08` horizontal seam band (`~142 ac` near `Mallets Mill Rd`), `M08`↔`M09` vertical strip (`~119 ac`), `M06` SE corner (`6-33`/`6-33B`), `M09`↔`M12` thin strip (`~90 ac`), and `M03` SW corner (`P/O 2-64`). The rest of the gap vs. `25,447 ac` is `~701 ac` of lakes/ponds (`Mattakeunk`, `Merrill`, `Bill Green`, `House`, `Cobb`, `No 3`, `Weir`, `Egg`, `Mill`) and road rights-of-way.
- **Additional manual OCR audit:** ~184 polygons remain unlabeled and some `11`/small-lot OCR misses remain on `M13`–`M24` and rural sheets; visual per-sheet `sheet_fixes` could raise account linkage from `67.9%` toward `~80–85%` on pre-1993 parcels.

## Outputs

- `output/lee/parcels.geojsonl` — 1,061-feature merged newline-delimited GeoJSON
- `qa/lee/validation_report.json` — machine-readable validation metrics
- `qa/lee/mosaic_tiger_check.png`, `qa/lee/insets_tiger_check.png`, `qa/lee/final_parcels_vs_tiger.png` — visual QA overlays
- `data/lee/work/manual_overrides.json` — verified polygon-ID label overrides
- Postgres table: **`acquire.lee_me`** (`1,061` rows, `EPSG:4326` `MultiPolygon`)

## Running

```bash
python3 src/me_lee/parse_tax_roll.py   # parse & reconcile 2025 commitment book
python3 src/me_lee/rectify_sheets.py   # de-skew & rectify all 24 sheets @ 150 dpi
python3 src/me_lee/mosaic_georef.py    # fit 12 rural sheets (+13.43° town grid)
python3 src/me_lee/georef_insets.py    # fit 12 1"=100' insets to TIGER + cutouts
python3 src/me_lee/vectorize.py        # extract raw parcel basins w/ seal lines
python3 src/me_lee/ocr_labels.py       # OCR lot labels via local glm-ocr (<=4 workers)
python3 src/me_lee/clip_merge.py       # merge, dissolve, zero-overlap, roll join
python3 src/me_lee/validate.py         # validate geometry/coverage & QA plot
python3 src/me_lee/load_db.py          # load acquire.lee_me
```
