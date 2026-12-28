# Sangerville, Maine — Tax-Map Digitizer

Digitizes all 23 tax-map sheets (`INDEX.pdf` + `MAP 1.pdf`–`MAP 23.pdf`, prepared by James W. Sewall Company, Old Town, Maine, 1973 base, uploaded 2026-07-29) for the **Town of Sangerville** (Piscataquis County, `county_geoid=23021`, `cosbidfp=2302165865`), reconciles them against the **2026 Real Estate Valuation Book** (`ValuationBook.PDF`, dated `06-28-2026`), builds a zero-overlap shared-arc planar topology, and loads `acquire.sangerville_me`.

## Sources

- **Official town website:** <https://sangervilleme.com/>
- **Assessing portal (Hamlin Associates Inc., HTTP only — TLS 1.3 resets connection):**
  - Tax maps listing: <http://hamlinassociatesinc.com/Sangerville/ListFilesvb.aspx>
  - Map PDFs (24 files: `INDEX.pdf` + `MAP 1.pdf`–`MAP 23.pdf`, 300.00 dpi `DeviceGray`, `~9000×7525 px`):
    <http://hamlinassociatesinc.com/Sangerville/Maps/>
    - Maps `1`–`12`: rural `1" = 500'` (`0.600 px/ft`, 4×3 grid covering the town)
    - Maps `13`–`17`: Center Pond shoreline detail `1" = 100'` (`3.000 px/ft`)
    - Map `18`: Manhanock Pond west shore detail `1" = 100'` (`3.000 px/ft`)
    - Map `19`: south of Sangerville village (North Dexter Rd / Main St) detail `1" = 100'`
    - Map `20`: village west (McPheters Rd / Pleasant Ave / Thomas Rd) `1" = 100'` (note: bottom-right inset box *"INSERT TO DEPICT ENLARGED LOT 1"* is `1" = 200'` and is masked out during vectorization)
    - Maps `21`–`23`: village center (Pleasant Ave / Maple St / Church St / School St / Mill St / Douty Hill Rd / Piscataquis River) `1" = 100'`
- **Valuation book (`ValuationBook.PDF`, 188 pp, `Maine Tax Book`, `06-28-2026`):**
  <http://hamlinassociatesinc.com/Sangerville/Docs/ValuationBook.PDF>
  - **1,292 accounts** total: **1,263 real-estate accounts** on Maps `1`–`23` (excl. 27 personal-property accounts on Map `24` and 2 town-wide Central Maine Power utility accounts `01-99` `$5,180,640` & `01-98` `$117,750`).
  - Reconciled totals vs page 187 Grand Totals:
    - Building value: `$121,503,040` (`0` diff)
    - Exempt value: `$17,532,198` (`0` diff)
    - Personal value: `$426,570` (`0` diff)
    - Personal tax: `$5,895.21` (`0` diff)
    - Total tax: `$2,263,174.09` (`0` diff)
    - Real tax: `$2,257,278.91` vs `$2,257,278.88` (`+$0.03` rounding)
    - Land / Total / Net: `$59,363,386.00` / `$180,866,426.00` / `$163,334,228.00` (`-$0.40` rounding vs `.40` printed total)
- **Reference control (`graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302165865'`, `25,396.47 ac`; `tiger_data.me_cousub` `ALAND = 99,500,208 m²` = `24,587.0 ac`, `AWATER = 3,356,425 m²` = `829.4 ac`)
  - `tiger_data.me_edges` (`851` edges: `531` road + `320` hydro)

## Pipeline & key decisions

1. **Calibration (`calibrate.py`):** Detects outer neatlines (with refined right-border threshold so Map `11` is not clipped at an interior N–S road line and Map `14`/`20`/`22` faint left borders do not fall back to `250 px`) and north-arrow angles (`+9.53°` to `+10.83°` on 19 sheets; `M5`/`M13`/`M23` absent -> fallback `+10.1°`; `M20` drawn tilted `-1.50°` and confirmed at `-0.30°` by chamfer matching against McPheters Rd / Pleasant Ave / Thomas Rd).
2. **Vectorization (`vectorize.py`):** Masks out the `1"=200'` *"Enlarged Lot 1"* inset box on `map_20`, closes collinear dashes and Sewall match lines, and applies visually verified `SEAM_CLOSURES` on `map_4`, `map_5`, `map_6`, `map_15` (including 12 Hough-extracted slanted vertical dividers splitting lots `12`–`1`), `map_16`, and `map_20`.
3. **Georeferencing (`georeference.py`):** Rigid fixed-scale Gaussian-inlier chamfer matching in `EPSG:26919` against TIGER boundary + roads + hydro. All 12 rural sheets locked with `in_town_frac = 1.000`, `med_bdy = 0.0–5.73 m`, `med_rh = 8.6–15.19 m`. Detail sheets `M13`–`M17` were anchored using Valuation Book situs street names (Anderson Rd for `M16`, Center Pond Rd for `M13`, Clukey Rd for `M14`, Hayman/Bearce Rd for `M15`, Camp Rd for `M17`); `M19` was anchored to North Dexter Rd / Main St south of `M21`.
4. **OCR + visual audit (`ocr_labels.py`, `label_overrides.json`):** Local `glm-ocr` (capped at `4` workers) extracted initial labels across all 23 sheets (~1m41s). Six 48-tile contact sheets (`qa/sangerville/label_qa/page_1..6.png`) audited all 270 non-roll/unlabeled polygons: `82` dropped road/stream/letter-counter/Marr Pond water slivers and `83` verified label overrides (mostly dimension-number and `T-G` timber-growth misreads).
5. **Zero-overlap shared-arc topology (`build_topology.py`):** Detail sheets `13`–`23` take strict priority over rural cutouts `1`–`12`; cross-sheet `P/O` parts dissolve by `(map, lot)`. A `1.5 m/px` Euclidean Voronoi (`d_max = 4.0 m`) plus Chaikin smoothing, endpoint-pinned shared-arc Douglas-Peucker, interior-hole sliver guard (`196` seed holes dropped), and a two-stage post-WGS84 + UTM zero-overlap difference sweep enforce `0` pairwise overlaps `> 1 m²`.

## Per-sheet summary

| Map | Parcels | Area (ac) | Labeled | Linked |
|---:|---:|---:|---:|---:|
| `1` | 67 | 1,500.42 | 65 | 63 |
| `2` | 58 | 1,973.79 | 50 | 49 |
| `3` | 53 | 1,747.30 | 44 | 44 |
| `4` | 101 | 2,403.92 | 96 | 96 |
| `5` | 70 | 2,070.83 | 68 | 68 |
| `6` | 32 | 1,701.95 | 27 | 26 |
| `7` | 120 | 2,142.21 | 115 | 107 |
| `8` | 64 | 2,367.05 | 60 | 59 |
| `9` | 76 | 2,184.27 | 68 | 65 |
| `10` | 75 | 1,193.02 | 65 | 58 |
| `11` | 84 | 2,221.08 | 79 | 79 |
| `12` | 66 | 1,604.90 | 56 | 55 |
| `13` | 25 | 25.43 | 25 | 23 |
| `14` | 12 | 7.30 | 12 | 11 |
| `15` | 24 | 16.10 | 24 | 24 |
| `16` | 25 | 26.25 | 24 | 23 |
| `17` | 23 | 16.76 | 23 | 21 |
| `18` | 14 | 24.03 | 13 | 13 |
| `19` | 15 | 45.55 | 15 | 15 |
| `20` | 18 | 65.76 | 18 | 18 |
| `21` | 49 | 47.33 | 46 | 43 |
| `22` | 31 | 52.66 | 31 | 29 |
| `23` | 72 | 87.82 | 72 | 72 |
| **Total** | **1,174** | **23,525.84** | **1,096 (93.4%)** | **1,061 (90.4%)** |

## Final validation (`validate.py`)

- **Parcels:** **1,174** (`invalid = 0`, `empty = 0`, `interior_holes = 10`, `47,705` vertices)
- **Overlaps (> 1 m²):** **0** (`max_overlap_m2 = 0.0000`)
- **Total digitized area:** **23,525.84 ac / 25,396.47 ac** (**92.63%** of total cousub; **95.7%** of `ALAND` excluding `829.4 ac` water)
- **Containment (TIGER Sangerville):** **100.0000%**
- **With lot label:** 1,096 / 1,174 (**93.4%**)
- **With taxacres:** 1,060 / 1,174 (**90.3%**)
- **2026 Valuation Book linkage:** 1,061 / 1,174 parcels (**90.4%**), **1,072 / 1,263** real-estate accounts (**84.88%**), **`$148,030,338 / $175,568,036` (84.32%)**
- **Geodesic `calcacres / taxacres` (`n = 1,059`):** median **`1.031`**, p10 `0.697`, p90 `1.419`, **74.32% within ±25%**
- **Database:** loaded into `acquire.sangerville_me` (`1,174` rows, `id integer primary key`, `1,059` distinct primary accounts, `invalid = 0`, `empty = 0`)
- **QA renders:** `qa/sangerville/final_parcels_vs_tiger.png`, `qa/sangerville/georef_full.png`, `qa/sangerville/georef_village.png`, `qa/sangerville/georef_center_pond.png`, `qa/sangerville/north_arrows.png`, `qa/sangerville/label_qa/page_1..6.png`

## Caveats & follow-up opportunities

- A few rural/village lots merged across faint/dashed internal lines (`3-28-1` encloses `25`, `26-1`, `26-2`, `28`, `29`; `22-28-31` encloses `22-32` Charles A. Dean Memorial Hospital `$1,951,990` and `23-27`; `22-9` encloses `22-12` Sangerville–Guilford Water District `$697,730`; `8-206` merged `9`/`10`/`14`). Adding surgical line splits in `SEAM_CLOSURES` would split these and lift account/value linkage above `90%`.
- Four small white gaps remain visible in `final_parcels_vs_tiger.png`: `M4` lot `7` (Parkman border), `M5` lots `14`/`17` (SW of Center Pond), `M6` edge, and `M12` lot `2` (`P/O 11-19-2`).
- `M19` lot `14-2` (`$452,490`, 6.51 ac) and `M20` lot `7` (`$310,900`, 11.0 ac) leaked off their outer edges and can be closed with 2 additional seam lines.

## Direct Gemini Vision Re-Digitization (2026-12-27)

All 23 sheets (`1`–`23`) were re-digitized directly from `raw.png` via Gemini vision
with analytical straight-line fitting and shared corner intersections
(`src/me_sangerville/prep_direct.py`, `direct_helper.py`, `assemble_direct.py`),
closing the SW-of-Center-Pond ~180 ac gap (`5-7`, `5-14`, `5-14-1`, `5-14-2`), fixing
large prior Chamfer georef offsets on `14` (~453 m S), `15` (~710 m NW), `17` (~73 m N),
`18` (~650 m S onto wrong shore), `19` (~150 m N), and `21`–`23` (7–41 m), and adding
`3` ↔ `12` (`P/O 12-36` RR = `27.03 / 26.6 ac`) and `10` ↔ `18` (`P/O 18-9` = `3.46 / 3.57 ac`)
to `ADJ_SHEETS`.

| Metric | Previous (automated) | Direct Gemini Vision |
|---|---:|---:|
| Features / polygons | 1,174 | **1,247** (1,293 polygons) |
| Vertices / polygon | 38.6 (`avg_pts` 40.6 live) | **13.08** (`16,916` verts, `135` spikes `< 25°`; live `avg_pts` **14.6**) |
| Invalid geometries | 0 | **0** |
| Parcel acres | 23,525.8 ac | **23,616.5 ac** (`23,635.1 ac` live) |
| Unclipped TIGER containment | — | **99.889%** |
| E911 inside / ≤ 15 m | — | **79.53% / 99.21%** |
| Mapped roll accounts linked | 1,072 / 1,263 (84.88%) | **1,251 / 1,263 (99.05%)** |
| Assessed value linked | $148.03M / $175.57M (84.32%) | **$174.74M / $175.57M (99.53%)** |
| Area ratio median (`calc / book`) | 1.031 (74.32% ±25%) | **0.9906 (81.54% ±25%)** |
| Live `publish.parcel_cousub_coverage` `w_cov` | 56.63 | **61.10 (+4.47)** (`1,248` rows, `0` owned missing `ownertype`) |

Only 12 roll accounts remain unlinked: 7 off-sheet `16-*` back lots (`$695K`), `10-26-2`
(undrawn split inside `10-26`), and 4 small `7-*` accounts (`7-44-1`, `7-34-1`, `7-67`, `7-53-21`).

## Repro

```bash
python3 src/me_sangerville/prep_direct.py
python3 src/me_sangerville/assemble_direct.py
python3 src/me_sangerville/load_db.py
```
