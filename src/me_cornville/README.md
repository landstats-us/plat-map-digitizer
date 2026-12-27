# Cornville, Maine (`me_cornville`)

Digitizer for the **Town of Cornville, Maine** (Somerset County, TIGER cousub `2302514555`, ~26,201.56 ac) tax maps (`INDEX.pdf` + `MAP_1.pdf` through `MAP_12.pdf`, L. Amazeen 1999 base scanned July 2026), linked to the **2026 Valuation Book** (`ValuationBook.PDF`, dated `08-04-2026`, 150 pages).

## Sources

- Official Town Website: <https://www.townofcornville.com>
- Assessing Portal (Hamlin Associates): <http://hamlinassociatesinc.com/Cornville/>
- Tax Maps Page: <http://hamlinassociatesinc.com/Cornville/ListFilesvb.aspx>
  - `INDEX.pdf` (9000×7234 1-bit CCITT, ~`1"=1,670'`) + `MAP_1.pdf`..`MAP_12.pdf` (9000×~7200 1-bit CCITT, `1"=500'`, 300 DPI)
- Valuation Book: <http://hamlinassociatesinc.com/Cornville/Docs/ValuationBook.PDF>
  - Microsoft Access "Maine Tax Book", 1,023 accounts (1,022 real estate on Maps 1–12 including 11 `-98`/`-99` sub-accounts, plus 1 utility account `01-100-00-00` Central Maine Power `$13,893,230`, `0.0` ac).
- Maine GeoLibrary check: `Maine_Parcels_Organized_Towns/FeatureServer/10` returned `0` features for `CORNVILLE`.
- Reference geometry: `public.scratch_me_cousub` (`cosbidfp='2302514555'`) and Census TIGER 2024 edges (`tl_2024_23025_edges.zip`, 358 road + 88 hydro segments).

## Pipeline

1. **`parse_tax_roll.py`** — parses all 1,023 accounts from `ValuationBook.PDF` and reconciles against Page 149 Grand Totals (`land=$64,360,655`, `building=$96,587,880`, `total=$160,948,535`, `exempt=$10,663,220`, `net=$150,285,315`, `personal=$162,200`, `personal_tax=$1,643.09` all diff `$0`; `total_tax=$1,524,033.39` vs `$1,524,033.37`, `+$0.02` rounding across 1,023 accounts).
2. **`georef_index.py`** — inverse-Chamfer registration of `INDEX.pdf` to TIGER 2024 boundary + roads + hydro (`EPSG:26919`), yielding `1.6996 m/px` (`1"=1,672.9'`), `theta=9.18°`, boundary median residual **`6.5 m`**, road median residual **`9.3 m`**.
3. **`vectorize.py`** — parallel lossless 2× block-OR pooling of all 12 pure black-on-white 1-bit scans, connected-component text removal, dashed-line bridging, `MORPH_RECT(11,11)` gap closure (preserving crisp walls while closing axis-aligned scan/corner breaks), plus minimal verified surgical closures on `MAP_8` (Wesserunsett Stream / lot 10 edge) and `MAP_6` (lot 38/63 west edge).
4. **`georef_sheets.py`** — directly registers all 12 sheets against TIGER 2024 boundary + roads + hydro (`EPSG:26919`), achieving `0.0–6.4 m` boundary median residuals across perimeter sheets (`M1: 2.87m`, `M2: 2.87m`, `M3: 0.00m`, `M4: 2.87m`, `M5: 2.87m`, `M8: 2.87m`, `M9: 6.35m`, `M10: 5.73m`, `M12: 5.73m`), `99.9–100.0%` inside town boundary.
5. **`ocr_labels.py`** — local `glm-ocr` (`<= 4` workers) with native-resolution interior text-cluster crops for large parcels (>= 15 ac), zero numeric examples in prompts.
6. **Visual verification (`data/cornville/work/map_*.overrides.json`)** — visually inspected all 12 full-sheet overlays (`v_map_*.png`, `v2_map_*.png`) and 5 dense mini-lot zooms (`M1` lot 44, `M4` Barker Pond, `M8` lot 59-2, `M9` Acorn/Red Oak Dr, `M12` lot 53-2). Dropped Barker Pond (`M4 #43`), Smith Pond (`M9 #63`), outer margins, and road slivers; corrected OCR typos/single-digit collisions and mapped cross-sheet `P/O` continuations (`P/O 2-1`, `P/O 5-41`, `P/O 6-38`, `P/O 6-60`, `P/O 7-24`, `P/O 7-29`, `P/O 8-7`, `P/O 8-15`, `P/O 2-43`, `P/O 11-27`).
7. **`clip_merge.py`** — clips to TIGER Cornville boundary, enforces strict zero-overlap priority in UTM + post-dissolve WGS84 `1e-7` precision snap, dissolves multi-part lots across seams, strips non-parcel interior holes (`<= 1.0 ac`, 337 removed), rolls `-98`/`-99` sub-accounts into `secondary_accounts` JSONB, writes `output/cornville/parcels.geojsonl` and `output/cornville/sheets/map_*.geojsonl`.
8. **`validate.py`** & **`load_db.py`** — writes `qa/cornville/validation_report.json`, renders `qa/cornville/final_parcels_vs_tiger.png`, and loads **`acquire.cornville_me`** (`id integer primary key`, GiST + attribute indexes).

## Validation Results

| Metric | Value |
|---|---|
| Final parcel features | **1,121** (0 duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.0000 m²`, verified in both `validate.py` and PostGIS) |
| Interior holes remaining | **29** (337 non-parcel slivers <= 1.0 ac stripped) |
| Total digitized area | **23,179.91 ac** (`88.47%` of 26,201.56 ac TIGER; `91.1%` of Valuation Book RE acres) |
| TIGER containment | **100.0000%** |
| With lot label | **874 / 1,121 (78.0%)** |
| Linked parcels | **847 / 1,121 (75.6%)** |
| RE accounts linked | **857 / 1,022 (83.86%)** (excludes utility `01-100-00-00`) |
| RE value linked | **$125,195,920 / $147,055,305 (85.14%)** |
| RE tax linked | **$1,182,617.09 / $1,383,294.97 (85.49%)** |
| `calcacres / taxacres` (`n=845`) | **median = 0.910**, p10 = 0.457, p90 = 1.534 (`60.2%` within ±25%) |

## Known Caveats / Follow-Up

- **1999-to-2026 map/roll renumbering**: Cornville's online PDFs are scanned 1999 L. Amazeen base sheets without recent parcel-split drafting updates, so some printed lot numbers (e.g., `1-27`, `7-5-1`, `7-26`, `7-29`, `8-70`, `9-3`, `11-1`, `11-27`) no longer appear verbatim in the 2026 Valuation Book and remain unlinked rather than guessed.
- **Unmapped utility account**: `01-100-00-00` (Central Maine Power, `$13,893,230`, `0.0` ac) has no standalone polygon; the physical corridor is linked to `5-41` (`244.45` ac).
- **Remaining small roadfront lots / splits (~165 accounts, ~14.9% of RE value)**: mostly small dense sub-lots (Acorn/Red Oak Dr on Map 9, Shadagee/James Rd splits on Map 12, Map 6/8 roadfront strips) or 2000–2026 subdivisions not yet drawn on the 1999 scans.
- **Outputs**: `output/cornville/parcels.geojsonl`, `output/cornville/sheets/map_*.geojsonl`, `qa/cornville/validation_report.json`, `qa/cornville/final_parcels_vs_tiger.png`, `qa/cornville/georef_full.png`, `qa/cornville/index_georef_check.png`, and Postgres table **`acquire.cornville_me`**.
