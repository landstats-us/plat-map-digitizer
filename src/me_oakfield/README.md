# Oakfield, Maine — Tax-Map Digitizer

Digitizes the 27 downloadable official Town of Oakfield, Maine (Aroostook County, `county_geoid=23003`, `cosbidfp=2300354385`, `22,965.9 ac` in `EPSG:26919` / `22,981.6 ac` geodesic) property tax maps and reconciles them against the 2020 Real Estate Tax Commitment Book into `acquire.oakfield_me`.

## Sources

- **Official website:** `https://www.oakfieldme.org/`
- **Online Forms / Tax Maps page:** `https://www.oakfieldme.org/online-forms`
- **Tax maps (27 individual PDFs + `TaxMapIndex.pdf`):** James W. Sewall Company 1971 base (Maps `13A, 16, 16A, 23A, 24, 25` by Eastern Mapping Services), revised by H.R. Dickey 2005-04-01; uploaded as ~18 MB 150-DPI 8-bit grayscale JPEG scans (`~4,706 × 3,702 px`, PDFlib 4.0.3, 2010-06-30):
  - Rural (`1" = 500'`, ~0.30 px/ft): Maps `1–8, 10–12` (**11 sheets**; **Map `9` is missing online**)
  - Village / West strip insets (`1" = 100'`, ~1.50 px/ft): Maps `14, 15, 16, 16A, 17, 18, 19, 20, 21` (**9 sheets**)
  - Lake shoreline insets (`1" = 100'`, ~1.50 px/ft): Skitacook Lake (`13, 13A`), Spaulding Lake (`22, 23, 23A`), Timoney Lake (`24, 25`) (**7 sheets**; **Map `22A` is missing online**, though a small slice appears inside Map `22`)
- **Live GIS check:** Absent (`count=0`) from Maine GeoLibrary `Maine_Parcels_Organized_Towns/FeatureServer/10`. Absent from `maineassessment.com` and `http://hamlinassociatesinc.com/`.
- **2020 Real Estate Tax Commitment Book (TRIO PDF, 106 pages, latest published online):** `https://www.oakfieldme.org/index.asp?SEC=8C25C788-A16D-4B56-ADAC-981FED3FA5F1` → `.../uploads/2020taxcommitt.pdf`
  - Parsed **765 accounts** (0 blank), **757 with map-lot** (`756` distinct; `2` utility-line accounts on map `99` excluded from parcel coverage denominator → **755 parcel accounts**), `21,491.24 ac` total
  - Exact penny checksum match to PDF Final Totals: `$22,628,200` land, `$25,523,819` building, `$6,561,900` exempt, `$41,590,119` total, `$792,707.57` tax

## Pipeline (`src/me_oakfield/`)

1. `fetch_reference.py` — Exports Oakfield boundary (`public.scratch_me_cousub`), 8 neighboring towns, `public.overture_road` (421), `tiger.roads` (237), `public.overture_water` (43 features / 17 polys), and `public.usgs_nhdplus` (122 streams).
2. `parse_tax_roll.py` — TRIO PDF parser → `data/oakfield/work/tax_roll_2020.json` (handles Oakfield `013A-001`, `22A-012`, `23A-012`, dot sub-lots `008-13.6`, and `004 010-C` variants).
3. `render_sheets.py` — Renders all 27 PDFs at native 150 DPI grayscale, deskews by outer neatline, flat-field normalizes background illumination, detects neatline `frame_box` peaks, and writes `data/oakfield/work/calibration.json`.
4. `georeference.py` — Chamfer distance-transform matching against town boundary, Overture roads, Overture water shorelines, and NHD streams using visually verified north-arrow rotations (`M22, M23, M23A, M24, M25` rotated **-90° CW**; `M16, M16A` ~`-5°..-8°`; rural sheets `~0°`, `med = 9.6 m`; insets `med = 5.5–7.6 m`).
5. `vectorize.py` — Connected-component text stripping, dash/match-line bridging, morphological gap sealing (`gap_px=21` rural / `9` inset), contour polygonization without erasing bottom-corner parcel ink → `data/oakfield/work/map_<sheet>.polys.json` (1,372 polygons, `21,002.5 ac` pre-clip).
6. `ocr_labels.py` — Local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at 4 workers) with 2× upscaled interior ink-cluster crops for large tracts.
7. `label_overrides.json` — 119 visually and area-ratio verified overrides across rural Maps `1–8, 10–12` (including water drops on `M12` and exterior margin drop on `M2`).
8. `clip_merge.py` — Inset-over-rural precedence, Sewall numeric-to-TRIO-letter sub-lot aliasing (`1..26 -> A..Z`, documented directly on Map 1), area-ratio primary account assignment, 4-cm hairline UTM subtraction before WGS84 `1e-7` snap, interior-hole sliver stripping (`< 150 m²`), strict TIGER clipping, and QA plot (`qa/oakfield/final_parcels_vs_tiger.png`).
9. `validate.py` — Writes `qa/oakfield/validation_report.json`.
10. `load_db.py` — Loads `acquire.oakfield_me` (`id integer primary key`, GiST + attribute indexes).

## Final Metrics (`qa/oakfield/validation_report.json`)

| Metric | Value |
| --- | --- |
| Polygons loaded (`acquire.oakfield_me`) | **1,314** |
| Invalid / empty geometries | **0 / 0** |
| Overlap pairs `> 0.05 m²` (`sum` / `max`) | **0** (`0.0 m²` / `0.0 m²`) |
| Interior-hole slivers `< 150 m²` | **0** (of 323 total holes) |
| Polygons with lot label | **704** |
| Linked tax-roll accounts (primary / incl. secondary) | **433 / 439** of 755 (**58.15%** overall; **61.14%** of available sheets) |
| Value / tax coverage | **63.38% / 63.38%** |
| Total calculated parcel area | **18,832.3 ac** (**81.95%** of town incl. missing Map 9 & water) |
| TIGER `2300354385` containment | **100.0%** |
| Area ratio (`calcacres / taxacres`) | median **0.912** (**75.8%** within `[0.5, 2.0]`, `n=335`) |

## Known Caveats & Follow-Up

- **Missing PDFs on `oakfieldme.org`:** **Tax Map 09** (east edge / Meduxnekeag Lake, 24 accounts / `648.9 ac` / `$724,800` in 2020 roll) and **Tax Map 22A** (northwest Spaulding Lake cove, 13 accounts) are not linked on the town's Online Forms page. Obtaining them from the Oakfield Town Office (`207-757-8479`) would close the east-central white gap.
- **Open tract on Map 12 (`P/O 6-1`):** Between Timoney Lake and Carson Pond (~650 ac) on Map 12, the lot shares an open shoreline edge with inset 24/25 on the rural sheet scan and leaked into the sheet exterior during connected-component polygonization; manual closure or copying the shared edge from `Map 11` / `M24` would recover that strip.
- **Remaining unlinked accounts:** 316 accounts (279 on available sheets), primarily small carve-outs on rural Maps `1, 4, 7, 8, 11` (`27/35/44/43/23`) and dense lake-lot frontage on `22, 23, 24, 25`. Additional visual overrides or a higher-resolution re-scan would lift coverage above 80%.
- **Vintage gap:** Tax maps are 2005-revised Sewall/Eastern Mapping scans; the latest published commitment book on the website is **2020** (no 2021–2026 PDFs posted).
