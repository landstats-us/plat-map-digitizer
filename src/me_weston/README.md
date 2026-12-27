# Weston, Maine — Tax-Map Digitizer

Digitizes all **20 tax map sheets** (`Weston_2015-001.pdf`–`019.pdf`, `013A.pdf`) plus **6 extracted `1" = 200'` inset subdivisions** (`10_i1`, `11_i1`, `14_i1`, `19_i1`, `19_i2`, `19_i3`) for the **Town of Weston** (Aroostook County, FIPS `23003`, `cosbidfp=2300383785`), reconciles them against the **2026 Real Estate Tax Commitment Book** (`2026-RE-Commitment-Book-1.pdf`, dated `09/04/2026`), enforces zero-overlap shared-arc topology with an interior-hole sliver guard, and loads `acquire.weston_me`.

## Sources

- **Official website:** <https://townofweston.net/>
- **Tax maps page (22 PDFs, 400 dpi 1-bit CCITT scans, rendered at 300 dpi DeviceGray):**
  <https://townofweston.net/tax-maps/>
  (`http://townofwestonnet.ipower.com/wp-content/uploads/2017/06/Weston_2015-{Cover,001..019,013A}.pdf` plus `Map-019-Inset-3.pdf`)
  - Maps `1`–`16`: rural grid (`1" = 400' ±`, `0.750 px/ft` at 300 dpi) — James W. Sewall Company, Old Town, ME
  - Maps `13A` (Scott Appraisal Services), `17` (Davenport Cove), `18` (Brackett Lake W), `19` (Longfellow/Deering Lake W): detail sheets (`1" = 200' ±`, `1.500 px/ft` at 300 dpi)
  - 6 extracted `1" = 200'` insets: `10_i1` (Foss-Church Sub Div, `10-35..50`), `11_i1` (Little River Cove, `11-10, 16..38`), `14_i1` (G.P. Cedar Point Sub Div, `14-17..26`), `19_i1` (G.P. Deering Lake Sub Div, `19-21..29`), `19_i2` (Lakeville Shores, `19-30..36`), `19_i3` (Deering Lake Acres, `P/O 13-25A/B/C`)
- **2026 Real Estate Tax Commitment Book (TRIO format, 134 pp, `09/04/2026`):**
  <https://townofweston.net/tax-commitments/>
  (`https://townofweston.net/wp-content/uploads/2026/09/2026-RE-Commitment-Book-1.pdf`)
  - **662 accounts** (**661** real-estate parcel accounts excluding utility `099-003` `$373,700`)
  - Exact **`$0` / `$0.00`** reconciliation against p. 134 Final Totals: land `$56,847,000`, building `$49,944,200`, exempt `$2,295,000`, total `$104,496,200`, tax `$1,285,303.26`
  - Roll acreage sum (`564/662` accounts): **`17,289.47 ac`**
- **Reference control (`graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp='2300383785'`, **`25,940.96 ac`** including East Grand Lake, Brackett Lake, Longfellow/Deering Lake, Faulkner Lake, and Sucker Lake)
  - `tiger_data.me_edges` (`580` edges: `525` roads, `55` hydro)

## Pipeline

1. **`parse_tax_roll.py`** — Fixed-column TRIO commitment book parser with `$0.00` exact reconciliation and `&`-joined multi-lot expansion.
2. **`calibrate.py`** — Detects inner neatlines, measures Sewall north-arrow tilts (`+11.7°` to `+14.5°` rural/detail; `+43.2°` on rotated `M17`), and renders `qa/weston/title_blocks.png` and `qa/weston/north_arrows.png`.
3. **`vectorize.py` & `extract_insets.py`** — Bridges collinear dashes/match lines, masks inset boxes on `M10/M11/M14/M19`, applies visually verified `SEAM_CLOSURES` (`M2, M4, M6, M8, M9, M10, M11, M12, M14, M16, M13A`), and extracts the 6 `1" = 200'` inset sub-sheets.
4. **`georeference.py`, `georef_refine.py`, `georef_fix_last.py`** — Rigid fixed-scale Gaussian-inlier chamfer matching in `EPSG:26919`: rural outer sheets locked to TIGER boundary + roads + hydro (`med_bdy = 0.0–8.6 m`); `M17` locked onto `M4+M7` Davenport Cove (`med = 3.82 m`); `M18` locked onto `M10` Brackett Lake west shore; `M14_i1` locked onto `M14` (`med = 2.74 m`); `11_i1` locked onto `M11` (`med = 3.82 m`); `M9` and the 4 `M13`/`M10` East Shore insets placed flush against their callout boxes on `M6`/`M10`/`M13`.
5. **`ocr_labels.py` & `label_overrides.json`** — Local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at `4` workers) across all 20 main sheets + 6 insets, followed by visually verified overrides in `src/me_weston/label_overrides.json` (notably `M7` Dark Cove `12..39`, `M18` Brackett Lake `1..43A`, `M17` Davenport Cove, `10_i1`, `11_i1`, `19_i1`, `19_i2`, `19_i3`, `13A`, `8:7 -> P/O 11-1`, `12:6 -> P/O 15-29`, `4:10 -> 1`, `5:3 -> 4`, and dropping dummy boxes / `Sucker Lake`).
6. **`build_topology.py`** — Priority order: 6 insets -> 4 detail sheets (`13A, 17, 18, 19`) -> 16 rural sheets (`1–16`). Cross-sheet `P/O` dissolve, `1.5 m/px` Euclidean Voronoi (`d_max = 4.0 m`), shared-arc Chaikin + DP simplification with area-loss recovery guard (recovering multi-part `15-29`), interior-hole sliver guard before final WGS84 zero-overlap subtraction, and microscopic (`< ~25 m²`) fragment removal.
7. **`validate.py` & `load_db.py`** — Writes `qa/weston/validation_report.json`, renders `qa/weston/final_parcels_vs_tiger.png`, and loads `acquire.weston_me` (`id integer primary key`).

## Final validation (`acquire.weston_me`)

- **Parcels:** **690** (`invalid = 0`, `empty = 0`, `53` interior holes, `51,203` vertices)
- **Overlaps (`> 1 m²`):** **0** (`max = 0.0000 m²`, verified in Python and PostGIS)
- **Total digitized area:** **16,310.55 ac / 25,940.96 ac** TIGER town (**62.88%**, East Grand / Brackett / Longfellow / Faulkner / Sucker Lakes remain open water); **94.34%** of the `17,289.47 ac` taxed acreage
- **Containment (TIGER Weston):** **100.0000%**
- **With lot label:** 602 / 690 (**87.2%**)
- **With taxacres:** 464 / 690 (**67.2%**)
- **2026 commitment-book linkage:** 536 / 690 parcels (**77.7%**; `514` distinct primary accounts), **549 / 661** real-estate accounts (**83.06%**), **`$90,987,400 / $104,122,500` (87.38%)**
- **Geodesic `calcacres / taxacres` (`n = 464`):** median **`0.997`**, p10 `0.461`, p90 `1.567`, **58.6%** within ±25%
- **Database:** `acquire.weston_me` loaded (`690` rows, `690` distinct `parcelid`, `16,310.56 ac`, `invalid = 0`, `empty = 0`, `overlaps_gt_1m2 = 0`)
- **QA renders:** `qa/weston/final_parcels_vs_tiger.png`, `qa/weston/georef_full.png`, `qa/weston/georef_details.png`, `qa/weston/georef_m13_insets.png`, `qa/weston/north_arrows.png`, `qa/weston/title_blocks.png`

## Caveats / follow-up

- **Unplatted western timber gap (`015-029`):** `M12` (`P/O 15-29`) and `M9` omit the Bancroft town boundary and interior lines for part of Shirley Foss's `2,509 ac` tract (`15-29` currently covers `~870 ac` across `M12`/`M15`/`M10`; `M9`'s `P/O 15-29` top-left area remains open).
- **112 unlinked accounts (`$13.14M`, `12.62%`):** concentrated on `M13` (`39` accounts, mostly `013-025-A-002..006` and `013-025-D..Q` sub-lots around Deering Lake Acres / Little River Cove not yet individually mapped from `Map-019-Inset-3.pdf` and `M13`), plus `010-034`/`010-034-001` behind CF Loop, and scattered small/subdivided lots on `M1`, `M3`, `M4`, `M7`, `M15`, `M19`.
- **Utility exclusion:** `099-003` (`$373,700`) excluded from parcel polygons.
- **`area_ratio` spread (p10 `0.461` / p90 `1.567`):** driven primarily by partial multi-sheet timber parcels (`11-1` `2,418 vs 3,540.5 ac`, `15-29` `870 vs 2,509 ac`, `3-8` `967 vs 1,234 ac`) and unsplit rural Z-hook lots (`1"=400'` base scanned from 2015 PDFs vs 2026 commitment book); median is **`0.997`**.

## Repro

```bash
cd src/me_weston
python3 parse_tax_roll.py
python3 calibrate.py
python3 vectorize.py --dbg
python3 extract_insets.py
python3 georeference.py
python3 georef_refine.py
python3 georef_fix_last.py   # note: inline final shift for M9, M18, 10_i1, 19_i1..i3 is saved in data/weston/work/georef.json
python3 ocr_labels.py 1 2 3 4 5 6 7 8 9 10 11 12 13 13A 14 15 16 17 18 19 10_i1 11_i1 14_i1 19_i1 19_i2 19_i3
python3 build_topology.py
python3 validate.py
python3 load_db.py
```
