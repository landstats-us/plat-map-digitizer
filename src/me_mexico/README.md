# Mexico, Maine (`me_mexico`)

Digitizer for the **Town of Mexico, Maine** (Oxford County, FIPS `23017`,
TIGER cousub `2301745285`) 27-sheet James W. Sewall / CAI Technologies scanned
tax-map set (`TAX-MAPS.pdf`, 29 pp., May 2016 Adobe Illustrator export of
12,000 × 9,550 px 1-bit scans + vector revision overlays), linked to the
**2023 Real Estate Tax Commitment Book** (printed September 15, 2023; mil rate
`29.200`).

## Sources

- Official website: `https://mexicomaine.net/`
- Tax maps PDF (29 pp.: p1 Property Map Index, pp2–28 Maps 1–27, p29 Base Map):
  `https://mexicomaine.net/wp-content/uploads/2024/08/TAX-MAPS.pdf`
  - Scales verified via OCR of title blocks: Maps `1–9` at `1" = 500'`,
    Maps `10, 26, 27` at `1" = 200'`, Maps `11–25` at `1" = 100'`.
- 2023 Real Estate Tax Commitment Book (262 pp., ActiveReports 11):
  `https://mexicomaine.net/wp-content/uploads/2024/08/CommitmentBook.pdf`
- Reference layers: `public.scratch_me_cousub` (`2301745285`, `15,088.38 ac`),
  `tiger_data.me_edges` (567 roads, 118 hydro), and `tiger_data.me_faces` (16 water polygons).

## 2023 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact dollar-for-dollar, penny-for-penny match against printed `Final Totals`
with **0 page mismatches** across all 262 pages:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 1,558 (1,557 w/ map-lot after `&`/MHP recovery, 1 utility `100-100`, 1 situs-only `acct 682`) | 1,558 | Exact |
| Land | $37,911,741 | $37,911,741 | Exact |
| Building | $88,917,253 | $88,917,253 | Exact |
| Exempt | $16,254,000 | $16,254,000 | Exact |
| Assessment | $110,574,994 | $110,574,994 | Exact |
| Tax | $3,228,789.82 | $3,228,789.82 | Exact |

Multi-lot (`&`) and mobile-home park unit references embedded in owner/situs
columns (`4/4&8`, `4/6&9`, `5/2&7`, `23/97A&B`, `20/6&7`, `16/14A #21/#27`) are
recovered explicitly inside `parse_tax_roll.py`.

## Pipeline design

1. **`georef_basemap.py`**: Aligns `basemap.png` / `index.png` to TIGER 2024
   UTM 19N (`EPSG:26919`) using the north-arrow prior (`-62.98°`) and scale bar,
   achieving **0.0 m median boundary error** (p90 `4.0 m`), **5.8 m median road
   error**, and **4.0 m median hydro error** (`sx/sy = 0.99893`).
2. **`georef_sheets.py` + `georef_refine.py` + neighbor/corner locks**:
   Georeferences all 27 sheets (`s01`–`s27`) using printed scales, detected
   north-arrow bearings (`~29°–37°`), index-map centers, and truncated Gaussian
   Chamfer matching against TIGER roads/hydro/boundary.
   - Rural `s05` locked against named TIGER roads (`Backkingdom Rd`, `Welch Rd`,
     `Thompson Hill Rd`): **med = 3.9 m** (`deg = 30.62°`, `sc_mul = 1.0031`).
   - Rural `s03` locked directly to `s04`'s shared `P/O 4-4` corners
     (`deg = 30.462°`, `ratio = 1.0146`).
   - Urban `s10` shifted into the TIGER `Webb River` corner (`91.1%` contained;
     `100%` of interior clipped cleanly).
   - Most village sheets (`s14, s16, s18, s20, s22, s23, s24, s26`) lock at
     **1.8–4.2 m median road error**.
3. **`vectorize.py`**: Extracts closed white parcel basins from rendered
   grayscale PNGs (`150 dpi` rural, `200 dpi` urban), seals collinear dashed
   match lines on rural sheets with conservative `HoughLinesP`
   (`minLineLength=280, threshold=160, maxLineGap=75`), preserves outer neatlines,
   and applies minimal verified frame/dashed closures on `s04`, `s05`, `s07`,
   `s11`, `s13` (`13-1` Walmart), and `s24` (`24-26` Lovejoy Trailer Park).
4. **`ocr_labels.py` + bold-only re-OCR**: Masks each polygon interior and
   calls local `glm-ocr` (`<= 4` workers) with `"Text Recognition:"`. On dense
   urban sheets (`s22`, `s23`, etc.) where thin 911 curb house numbers appeared
   alongside bold tax-lot numbers, stroke-width filtering + substring recovery
   corrected **105** multi-number labels (e.g., `s22`: 44, `s23`: 60).
5. **`clip_merge.py`**: Applies priority layering (`100'/in > 200'/in > 500'/in`),
   merges cross-sheet `P/O` continuations (`6-1-15`, `5-33`, `4-4`, `4-8`, `1-10`,
   etc.), links primary + `secondary_accounts` JSONB (including MHP parks
   `16-14A`, `12-18`, `24-26`), drops tiny spurious interior-hole slivers, clips
   softly to TIGER (`+20 m`), and enforces zero overlaps `> 1 m²` in both UTM and
   snapped WGS84 7-dp precision.

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **2,094** (`0` duplicate `parcelid`s; `1,154` labeled, `940` unlabeled) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.906 m²`) |
| Total digitized area | **10,948.77 ac** (`72.56%` of 15,088.38 ac TIGER town) |
| TIGER 2024 containment | **99.78%** |
| Tax-roll non-utility accounts linked | **1,203 / 1,556 (77.31%)** (`1,083` primary + `120` secondary) |
| Distinct non-utility lots linked (incl. sec) | **1,190 / 1,554 (76.58%)** |
| Non-utility assessed value linked | **$87,760,636 / $104,866,141 (83.69%)** |
| Non-utility tax linked | **$2,562,610.57 / $3,062,091.31 (83.69%)** |
| Area ratio (`calc_ac / tax_ac`, `n = 19` w/ stated acres) | **med = 0.867**, p10 = `0.207`, p90 = `1.004` (`63.2%` within ±25%) |

Notable high-value parcels verified & linked: `13-1` Walmart (`$7.20M`), `21-11A`
Sun Valley Association (`$1.29M`), `1-10` N.D. Paper (`$6.42M`), `11-3` Pleasant
River Partners (`$686.7k`), `4-4`/`4-8` Climate Forest LLC (`$507.3k`,
`2,309 ac`), `5-33` Bayroot LLC (`$305.4k`, `947 ac`), `16-14A` Worldlink MHP
(incl. ~30 unit sub-accounts), and `24-26` Lovejoy Trailer Park (9 accounts).

## Caveats & follow-up opportunities

- **Rural coverage gaps (~27% of town area):** Several large dashed-boundary
  rural woodland pockets remain unclosed/open on `s04` (NE bank/riverbend,
  `4-1`/`4-3`), `s05`/`s03` seam (`5-46` and adjacent `P/O 3-1`), and `s06`/`s05`
  center gap, plus small roadside lots on `1"=500'` rural sheets (`s01, s02, s05,
  s07, s09`) account for a large share of the remaining `353` unlinked accounts
  and `940` unlabeled polygons. A focused per-sheet manual-fix pass (like
  `me_montville/sheet_fixes/`) would close those remaining rural gaps and label
  the roadside strips.
- **Map/roll vintage gap:** The downloadable tax map PDF is a May 2016 export of
  1978 Sewall base sheets with vector updates, while the Commitment Book is from
  September 2023.
- **Unmapped/situs-only accounts:** `100-100` (Central Maine Power, `$5.64M`,
  town-wide utility lines) and `acct 682` (Susan Gaudet, `155 Swift River Road`,
  no map/lot printed).
- **Area ratio sample:** Mexico's Commitment Book only prints acreage for tree-
  growth / large acreage accounts (`n = 19` linked with stated `Acres`).

## Outputs & repro

- `output/mexico/parcels.geojsonl` — merged 2,094-feature WGS84 GeoJSONL
- `output/mexico/tax_roll_2023.json` — parsed & reconciled 2023 commitment book
- `qa/mexico/validation_report.json` — validation metrics JSON
- `qa/mexico/final_parcels_vs_tiger.png` — final parcels vs TIGER 2024 plot
- `qa/mexico/mosaic_all27_color.png` — 27-sheet UTM georeference mosaic
- Postgres table: **`acquire.mexico_me`** (`id integer primary key`, `MultiPolygon`, `EPSG:4326`)

```bash
cd plat-map-digitizer
python3 src/me_mexico/parse_tax_roll.py
python3 src/me_mexico/georef_basemap.py
python3 src/me_mexico/georef_sheets.py
python3 src/me_mexico/georef_refine.py
python3 src/me_mexico/vectorize.py --dbg
python3 src/me_mexico/ocr_labels.py
python3 src/me_mexico/clip_merge.py
python3 src/me_mexico/validate.py
python3 src/me_mexico/load_db.py
```
