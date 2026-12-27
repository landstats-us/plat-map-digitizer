# Town of Etna, Maine — Tax-Map Digitizer (`me_etna`)

Digitizes the 8 Perry Land Surveying AutoCAD vector tax maps (June 17, 2022) for
the **Town of Etna, Penobscot County, Maine** (`GEOID 23019`, cousub
`2301923865`) and reconciles them against both the **2022** (exact map vintage)
and **2026** (latest assessment/ownership) Real Estate Tax Commitment Books.

## Sources

- **Tax maps (8 sheets, `Map-1-2022.pdf`–`Map-8-2022.pdf`, `Map-5-2022-1.pdf`):**
  <https://www.townofetna.com/town-services/taxes-and-assessing/>
  - Producer: `PScript5.dll` / Acrobat Distiller 10.1.16 (`2592×1728 pt` upright,
    `rotation=270`), pure vector linework (0 embedded text spans, 0 images, no
    GeoPDF metadata).
  - Nominal scale bar: `144.00 pt = 800 ft` (`1" = 400'`, exact
    `1.693337 m/pt`).
  - **Plot-scale discovery on `M01`:** Although `Map-1-2022.pdf` carries the
    same `144.00 pt = 800 ft` title-block scale bar as `M02`–`M08`, direct
    vector comparison of the shared `21-1`–`21-4` subdivision block proves
    `M01` was plotted at **`92.07%`** (`1" ≈ 434.45 ft`, uniform scale factor
    `1.086131×` relative to `M02`–`M08`). Printed dimension `2452'` on Lots
    `16`/`17` measures `2453'` after applying this correction.
- **Tax commitment books (TRIO, <https://www.maineassessment.com/etna>):**
  - **2022** (mil rate `16.000`, 143 pp): `860` accounts (`860` with map/lot,
    `$69,675,980` taxable, `$1,114,815.68` tax, exact to the cent, 0 page
    mismatches).
  - **2026** (mil rate `18.500`, 150 pp): `880` accounts (`879` with map/lot,
    `$75,267,010` taxable, `$1,392,440.64` tax, exact to the cent, 0 page
    mismatches).
  - Map 9 (`009-001`–`009-070`, `49` accounts, `$915,120`) is **Camp Etna**
    (Etna Spiritualist Association): 1 land-owning parent (`9-1`, `30.0 ac`) +
    48 leased-cottage accounts (`$0` land value). There is no standalone Map 9
    vector PDF; `9-1` appears directly on `Map 8` labeled `SEE MAP 9` (separate
    from `8-92`). An archival scanned PDF uploaded April 29, 2024
    (`data/etna/pdfs/Tax-Maps-2024-scan-incl-Map9.pdf`, from
    `/wp-content/uploads/2024/04/Tax-Maps.pdf`) contains scanned copies of the
    same June 17, 2022 Maps 1–8 plus **Map 9** (Camp Etna, Oct 2014, Perry Land
    Surveying, `1" = 80'`, showing the leased cottage footprints inside `9-1`).
  - Utility account `099-001` (`acct 564`, Central Maine Power lines,
    `$3,486,000` in 2022 / `$2,483,640` in 2026) has no parcel polygon.

## Pipeline

Run from `src/me_etna/`:

1. `parse_tax_roll.py` — parses both 2022 and 2026 TRIO commitment books with
   full page/final-total reconciliation and emits `M01..M08.expected_roll.json`.
2. `extract_sheet.py` — extracts vector parcel boundaries (teal/magenta/blue
   `w=0.72` + black `w=1.02` strokes), separates the pure parcel-ID glyph layer
   (`diag < 25 pt`), runs single-pass `RapidOCR` (bounded to 2 threads), snaps
   AutoCAD T-junction dangles, and saves `M0X.raw_polys.json` + QA renders.
3. `georeference.py` — stitches equal-scale `M02`–`M08` via their distinct
   solid AutoCAD overlap hatch masks (`0.28 pt` / `0.47 m` max loop-closure
   residual, `0.00 pt` median error on 7 of 8 pairs), fits `M01`'s exact uniform
   scale (`1.086131×`) against `M02` (`0.00 pt` median error), and locks the
   rigid mosaic (fixed `1"=400'`) to Penobscot County TIGER `2301923865`
   (`theta = +11.723°`, `med_road = 14.3 m`; rigid beat similarity `1.00083×`
   and affine `0.9975×/1.0016×`).
4. `sheet_fixes/M01.py`–`M08.py` — reproducible per-sheet scripts verified
   visually against high-res PDF renders and zoomed cluster crops. Handles:
   - Exact Z-hook stroke exclusions and parcel dissolves (`18-2`, `19-1-2`,
     `2-19-2`, `2-23`, `4-54`, `6-16+32`, `7-65`, `7-20-1`, `8-44`, `8-82`,
     `8-89`, etc.)
   - Short (`diag < 25 pt`) structural boundary stubs and road-step closures
   - Multi-label face splits (e.g., `M03` `17-5` driveway curves, `M05` `29-4/5`
     dashed brook centerline, `M07` `10-4/14` gray rear line)
   - Cross-sheet `P/O` recovery (`P/O MAP 1 LOT 6` incl. `21.38 ac` `M01`/`M03`
     olive-mask lobe → `1-6` = `901.7 vs 896.0 ac`, `P/O MAP 1 LOT 16` → `1-16`
     = `220.4 vs 218.0 ac`, `P/O MAP 3 LOT 1` + `M04` `4-1` → `3-1` =
     `302.6 vs 314.0 ac`, `P/O MAP 4 LOT 25` on `M02`, `P/O MAP 5 LOT 28` on
     `M05`, `P/O MAP 8 LOT 120` on `M06` → `8-120` = `81.9 vs 75.5 ac`, and
     Camp Etna `9-1` on `M08` = `26.1 vs 30.0 ac`)
   - Two persistent `M08` map-vs-roll label swaps (`55↔59`, `95↔95A`) resolved
     to match both rolls. For `77`/`77-1` and `80`/`80-1`, the **2026** roll
     corrected the **2022** roll's reversal to match `Map 8`'s printed labels
     (`8-77` = `28.81 ac` Bellefleur, `8-77-1` = `2.19 ac` Leighton, `8-80` =
     `52.20 ac` Smith, `8-80-1` = `2.24 ac` McDonough); `M08.py` retains the
     printed labels and `clip_merge.py` maps their 2022 account overrides.
   - Exclusion of I-95 / town road ROWs, `ETNA POND` water, adjacent-sheet
     colored masks, and outer-town margins (Plymouth, Newport, Stetson, Carmel,
     Dixmont) while keeping dashed utility/easement lines from splitting fee
     parcels (`MAINE CENTRAL RAILROAD` `8-121` preserved as a real lot).
5. `clip_merge.py` — dissolves same-key cross-sheet `P/O` partials, clips to
   TIGER boundary + `30 m` survey buffer, guarantees zero overlaps via STRtree
   difference, fills empty interior-hole seam slivers `< 500 m²` (removed `6`
   slivers on `1-6`, `6-5-1`, `8-120`, `8-41-2` while preserving `6-11`'s real
   enclave hole for `6-14`), links 2022 accounts (incl.
   `ACCOUNT_OVERRIDE_BY_PID`, `SHARED_ACCOUNT_BY_PID`, and
   `EXTRA_SECONDARY_BY_PID` for unmapped sub-accounts/trailers/cell towers and
   all 48 Camp Etna cottages on `9-1`), enriches active rows from the 2026 book
   (applying override/shared account IDs before `parcelid` fallback so
   `1-12.1`, `4-5`, `5-23-3`, `6-2`, `6-3`, `6-11`, `6-20-1` stay on 2026), and
   renders the hole-aware `PathPatch` QA sheet `qa/etna/etna_qa_overview.png`.
6. `validate.py` — checks validity, pairwise overlaps, interior holes, TIGER
   containment, area ratios, and roll reconciliation; writes
   `output/etna/validation_report.json`.
7. `load_db.py` — loads `output/etna/parcels.geojsonl` into `acquire.etna_me`.

## Results

| Metric | Value |
|---|---|
| Final parcels | **790** (`788/790` = `99.7%` labeled) |
| Invalid / empty / overlaps (>1 m²) | **0** / **0** / **0** (`max = 0.00 m²`) |
| Interior holes | **1** (real enclave `6-11` → `6-14`; `6` seam slivers filled) |
| Total area | **15,071.35 ac** / `15,903.68 ac` (`94.77%`; remainder = I-95/road ROWs + Etna Pond) |
| TIGER containment | **99.7268%** |
| 2022 roll accounts (`M01`–`M08`) | **807 / 810** (`99.63%`) |
| 2022 roll accounts (incl. Map 9 Camp Etna) | **856 / 860** (`99.53%`) |
| 2022 taxable value linked | **$66,002,550 / $69,675,980** (`94.73%`; **`99.72%`** excl. CMP utility `099-001` `$3,486,000`) |
| 2026 roll accounts enriched | **783** (`779` active rows at `taxyear=2026`, `7` at `taxyear=2022`, `4` unmatched/unlabeled) |
| Area ratio (`calcacres / taxacres`) | median **1.000**, p10 `0.863`, p90 `1.149`, **692/786 (88.0%)** within ±25% |

### Per-Sheet Breakdown

| Sheet | Parcels | Area (ac) | Labeled | Linked |
|---|---:|---:|---:|---:|
| M01 | 57 | 1,422.4 | 57 | 57 |
| M02 | 110 | 1,935.5 | 109 | 109 |
| M03 | 56 | 2,102.5 | 56 | 55 |
| M04 | 65 | 1,855.3 | 65 | 65 |
| M05 | 91 | 1,962.2 | 91 | 91 |
| M06 | 60 | 1,747.9 | 60 | 60 |
| M07 | 164 | 2,061.3 | 164 | 163 |
| M08 | 187 | 1,984.3 | 186 | 186 |

### Verified Source Gaps

- **Unlinked 2022 `M01`–`M08` accounts (3):** `2-18-2` (`acct 1092`, `2.0 ac`,
  `$185,040`, 342 Old County Rd — unplatted on 2022 PDF), `4-15-1` (`acct 412`,
  `4.28 ac`, `$2,390`, Dixmont Rd — unplatted on 2022 PDF), and `4-30`
  (`acct 811`, `10.0 ac`, `$0`, State of Maine — inside I-95 ROW).
- **Unlinked `099-001` (1):** CMP distribution lines (`$3,486,000` in 2022 /
  `$2,483,640` in 2026).
- **Unlinked map polygons (4):** `3-21-5` (`17.05 ac`), `7-55` (`0.50 ac`),
  `2-UNK-001` (`0.24 ac` 53-ft strip east of lot `2-27`), and `8-UNK-001`
  (`16.08 ac` north of Maine Central RR west of `8-36`).
