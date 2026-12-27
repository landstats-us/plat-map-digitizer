# Harmony, Maine (`me_harmony`)

Digitizer for the **Town of Harmony, Maine** (Somerset County, FIPS `23025`,
TIGER cousub `2302531355`, `25,804.48 ac` geodesic / `ALAND 24,745.7 ac` +
`AWATER 1,058.8 ac`) tax maps (`INDEX.pdf` + `MAP 1`–`MAP 18`, excluding
nonexistent Maps `7` and `15`; prepared by Paul Herrick and North Kennebec
Regional Planning Commission, scanned July 2026), linked to the **2026 Valuation
Book** (`ValuationBook.PDF`, dated `10-08-2026`, 150 pages).

## Sources

- Portal: `http://hamlinassociatesinc.com/Harmony/`
- Tax maps page: `http://hamlinassociatesinc.com/Harmony/ListFilesvb.aspx`
  - 15 PDFs (all `1728×1732–1743 pt`, 300 dpi `7200×7215–7262 px` 1-bit CCITT/DeviceGray):
    `INDEX.pdf`, `MAP 1..5.pdf`, `MAP 6 AND 11.pdf`, `MAP 8..10.pdf`, `MAP 12..14.pdf`,
    `MAP 16 AND 17.pdf`, `MAP 18.pdf`
  - Scales: `1" = 660 ± ft` (`0.67056 m/px`) rural; `1" = 220 ± ft` (`0.22352 m/px`) village (`MAP 18`)
  - Insets: `MAP 10` (`1"=220'` peninsula inset for lots `38–47`), `MAP 17` (unprinted-scale Great Moose Lake shoreline inset for lots `7–19-1`)
  - Probing `MAP 7`, `11`, `15`, `17`, `19`, `20` returned HTTP 404; Valuation Book has no Map `07` or `15` accounts.
- Valuation Book: `http://hamlinassociatesinc.com/Harmony/Docs/ValuationBook.PDF`
  - Microsoft Access "Maine Tax Book", `10-08-2026`, 150 pages
  - **1,026 accounts**: **1,011** non-utility real-estate accounts on Maps `1–6, 8–14, 16–18`,
    **1** utility account (`1-99`, Central Maine Power, `$3,056,760`, `0.0 ac`),
    **14** personal-property-only accounts on Map `20`
  - Note: `4-99`, `9-99`, and `18-99` are real taxable land parcels, not utilities.
- Reference layers (`tiger_data` on `graybase`): `public.scratch_me_cousub` (`2302531355`),
  `tiger_data.me_edges` (`329` roads, `89` streams), `tiger_data.me_faces` (`17` water polygons, `lwflag = 'P'`).

## Pipeline

1. **`parse_tax_roll.py`** — parses all 1,026 accounts from `ValuationBook.PDF` to `data/harmony/tax_roll_2026.json`. Exact reconciliation against Page 149 Grand Totals on `building_value` (`$74,821,300`, diff `0`), `exempt_value` (`$11,655,130`, diff `0`), `pers_value` (`$211,630`, diff `0`), `pers_tax` (`$2,835.84`, diff `0.00`). Small `+$50` land-value delta (`$38,774,088` parsed vs `$38,774,038` summary; `+$0.68` tax delta). Sum of RE `taxacres` = `24,104.51 ac`.
2. **`prepare_sheets.py`** — extracts full-res PNGs, splits multi-map sheets (`6`/`11`, `16`/`17`, `10_inset`, `17_inset`), removes outer page neatlines, title blocks, legends, and north arrows (safe margin ROIs only).
3. **`georeference.py`** — distance-transform chamfer matching (`EPSG:26919`) against TIGER boundary, roads, streams, and water shorelines. `map_1` pinned at its NW town-border corner (`1"=660'`, `theta=+11.40°`), `map_9` refit centered on `map_18` (`theta=+10.00°`), `map_18` locked cleanly to village streets (`theta=+9.50°`, `rd_med=5.08 m`), `map_10_inset` and `map_17_inset` scaled to their lot `taxacres` (`254.0` and `303.2 ft/in`, `map_17_inset` pinned along the Hartland town line).
4. **`vectorize.py`** — 2× `INTER_AREA` downsample, noise-speck removal preserving dash segments, morphological closing, `seam_closures.json` closures for dashed/open sheet lines on Maps `1, 4, 8, 13, 16, 17, 18`, white-region connected-components extraction, TIGER road/stream/water ribbon filtering.
5. **`ocr_labels.py`** — local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, `<= 4` workers) on masked polygon interior ink-cluster crops with full-polygon fallback and area-ratio tie-breaking, plus visual review of flagged/duplicate/mismatched polygons stored in `label_overrides.json`.
6. **`clip_merge.py`** — priority merge (`18`, `10_inset`, `17_inset` over rural sheets), digit-counter interior hole stripping (`< 1.0 ac` before overlap carving; `< 50 m²` micro-sliver guard post-difference), clip to TIGER boundary, cross-sheet dissolve by canonical on-roll `(map, lot)`, strict zero-overlap carving in UTM + WGS84 `grid_size=1e-7`, `-97/-98/-99` sub-account roll-up into `secondary_accounts`, writes `output/harmony/parcels.geojsonl` + `output/harmony/sheets/map_*.geojsonl`.
7. **`validate.py`** & **`load_db.py`** — writes `qa/harmony/validation_report.json` + `qa/harmony/final_parcels_vs_tiger.png` and loads `acquire.harmony_me` (`id integer primary key`, GiST + attribute indexes).

## Validation summary (`qa/harmony/validation_report.json`)

| Metric | Value |
|---|---|
| Final parcel features | **869** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.265 m²`) |
| Interior holes / slivers `< 50 m²` | **20 / 0** |
| Total digitized area | **20,706.61 ac** (`80.24%` of `25,804.48 ac` TIGER incl. `1,059 ac` Great Moose Lake water; `83.7%` of `ALAND`; `85.9%` of `24,104.51 ac` roll `taxacres`) |
| TIGER containment | **100.0000%** |
| With lot label | **851 / 869** (`97.9%`) |
| Linked parcels | **845 / 869** (`97.2%`, all exact matches) |
| Non-utility RE accounts linked | **858 / 1,011** (`84.87%`) |
| Non-utility RE value linked | **$97,262,558 / $110,538,628** (`87.99%`) |
| Non-utility RE tax linked | **$1,167,029.15 / $1,326,124.25** (`88.00%`) |
| Area ratio (`calcacres / taxacres`, `n=843`) | **median `0.900`**, p10 `0.481`, p90 `1.265` (`64.7%` within ±25%) |

## Known caveats & follow-up opportunities

- **Small unmapped / sheet-seam gaps (~1,400 ac roll delta):**
  - `17-6` (`Hearts in Harmony ME, LLC`) lists `1,856.0 ac` on the tax roll vs `786.4 ac` inside Harmony's `MAP 17` footprint (`~1,070 ac` delta; likely multi-town or legacy deeded acreage).
  - `14-18` (`Castlelands in Harmony ME, LLC`) lists `450.2 ac` vs `123.3 ac` mapped north of Lake Como (`~327 ac` delta).
  - Narrow strip between `map_1` (`1.000×`) and `map_2` (`0.963×`) plus minor edge gaps along `map_9` / `map_4` / `map_13` / `map_16` seams (small scale drift between legacy hand-drafted sheets).
- **`16-12` / `16-13`:** the drafted `MAP 16` labels (`13` on the `46.6 ac` parcel, `12` on the `14.7 ac` parcel) appear inverted relative to the 2026 Valuation Book (`16-12` = `49.3 ac`, `16-13` = `8.0 ac`); labels currently follow the map ink.
- **153 unlinked non-utility RE accounts (`12.0%` of value):** mostly small roadfront/village lots (`< 2 ac`), `-97/-98/-99` sub-accounts whose parent parcel wasn't separately matched, and minor split lots merged inside adjacent closures.
- **`ValuationBook.PDF` summary delta:** parsed sum of all 1,026 accounts differs by `+$50` in land value (`+$0.68` total tax) from Page 149 Grand Totals.
