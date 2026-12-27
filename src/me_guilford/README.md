# Guilford, Maine — Tax-Map Digitizer

Digitizes the official Town of Guilford, Maine (Piscataquis County, `county_geoid=23021`, `cosbidfp=2302130095`, ~22,832.9 ac in `EPSG:26919` / 22,850.8 ac geodesic) property tax maps and reconciles them against the 2025 Real Estate Tax Commitment Book into `acquire.guilford_me`.

## Sources

- **Official website:** `https://townofguilford.com/`
- **Tax information page:** `https://townofguilford.com/departments/town-office/tax-information/`
- **Tax maps (21-page combined PDF, index + Maps 1–20):** `https://townofguilford.com/wp-content/uploads/Tax_Map_Guilford_combined-1.pdf` (James W. Sewall Company 1973 base, revised & reprinted by CAI Technologies; uploaded 2019-03-06; embedded 12,000 × ~9,620 px 1-bit CCITTFaxDecode scans at **400.02 DPI** across 30" × 24" map areas; 9 sheets also contain CAI PDF vector white-out/line revision overlays, baked in during rendering)
  - Maps 1–9: Rural (`1" = 500'`, ~0.80 px/ft)
  - Maps 10–16: Village insets (`1" = 100'`, ~4.00 px/ft)
  - Maps 17–19: First & Second Davis Pond insets (`1" = 100'`, ~4.00 px/ft)
  - Map 20: Salmon Stream Pond inset (`1" = 200'`, ~2.00 px/ft)
- **Live GIS check:** Absent (`count=0`) from Maine GeoLibrary `Maine_Parcels_Organized_Towns/FeatureServer/10`. `guilford.mapxpress.net` is Guilford, Connecticut (ignored).
- **2025 Real Estate Tax Commitment Book (TRIO PDF, 204 pages):** `https://townofguilford.com/wp-content/uploads/2025_Guilford_Commitment_Book.pdf` (uploaded 2026-03-13)
  - Parsed 1,114 accounts (2 blank skipped; 1 `TRIO ACCOUNT FOR TESTING` without map-lot), **1,113 distinct map-lot keys**, `21,684.21 ac` total
  - Exact checksum match to PDF Final Totals: `$52,001,600` land, `$150,865,200` building, `$46,193,700` exempt, `$156,673,100` total, `$2,492,669.77` tax

## Pipeline (`src/me_guilford/`)

1. `fetch_reference.py` — Exports Guilford boundary (`public.scratch_me_cousub`), 7 neighboring towns, `public.overture_road` (367), `tiger.roads` (229), `public.overture_water` (58 features / 26 polys), and `public.usgs_nhdplus` (227 streams).
2. `parse_tax_roll.py` — Column-coordinate TRIO PDF parser → `data/guilford/work/tax_roll_2025.json` (also parses 16 map-lot strings wrapped into the situs field and flags 12 `-ON` building-on-leased-land accounts).
3. `render_sheets.py` — Renders PDF pages 2–21 clipped to each page's `img_rect` at 400 DPI grayscale (preserving CAI vector revisions), detects outer neatlines, deskews, and writes `data/guilford/work/calibration.json`.
4. `georeference.py` & `refine_georef.py` — Chamfer distance-transform matching against town boundary, Overture roads, Overture water shorelines, and NHD streams (`Maps 1–9` rural median residual `9.6 m` along the `+10.62°` township survey angle; `Maps 10–19` village/pond insets `2.9–5.7 m`; `Map 20` matched directly to its `Map 5` cutout at `2.9 m`, `200.3'/in`).
5. `vectorize.py` — Connected-component text stripping, collinear dash/match-line bridging, morphological gap sealing, and contour polygonization with inset/rural-scaled area filters → `data/guilford/work/map_<s>.polys.json` (1,755 polygons).
6. `ocr_labels.py` — Local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at 4 workers) with native 1:1 400-DPI interior ink-cluster crops for large rural polygons plus `P/0`/`P10` normalization and dimension filtering.
7. `label_overrides.json` — 25 visually verified overrides for major rural tracts (>50 ac) and water bodies (`Big Bennett Pond`, `Salmon Stream Pond`), including `M9:2` (`P/O 4-22`, 947 ac), `M8:48` (`8-1`, 258 ac), `M5:38/36/31`, `M1:53/38`, `M4:32/55`, `M6:26/23/21`, `M7:9/8/12-2C`, `M9:1/9/12`, `M2:67-1`.
8. `clip_merge.py` — Inset-over-rural precedence, area-ratio primary account assignment, 4-cm hairline UTM subtraction before WGS84 `1e-7` precision snap (guaranteeing zero overlaps), interior-hole sliver stripping (`< 150 m²`), strict TIGER boundary clipping, reconciliation, and QA plot generation (`qa/guilford/final_parcels_vs_tiger.png`).
9. `validate.py` — Writes `qa/guilford/validation_report.json`.
10. `load_db.py` — Loads `acquire.guilford_me` (`id integer primary key`, GiST + attribute indexes).

## Final Metrics (`qa/guilford/validation_report.json`)

| Metric | Value |
| --- | --- |
| Polygons loaded (`acquire.guilford_me`) | **1,703** |
| Invalid / empty geometries | **0 / 0** |
| Overlap pairs `> 0.05 m²` (`sum` / `max`) | **0** (`0.0 m²` / `0.0 m²`) |
| Interior-hole slivers `< 150 m²` | **0** (of 341 total holes) |
| Polygons with lot label | **1,111** |
| Linked tax-roll accounts (primary / incl. secondary) | **797 / 809** of 1,113 (**72.69%**) |
| Value / tax coverage | **73.29% / 73.29%** |
| Total calculated parcel area | **20,318.7 ac** (**88.92%** of town) |
| TIGER `2302130095` containment | **100.0%** |
| Area ratio (`calcacres / taxacres`) | median **0.956** (**83.1%** within `[0.5, 2.0]`, `n=794`) |

## Known Caveats & Follow-Up

- **304 unlinked 2025 commitment accounts:** Primarily concentrated on rural Maps 1–4 (`24/50/33/31`, e.g., `1-29` 488 ac, `1-55` 110.5 ac, `7-4-3` 242 ac, `4-26` 180 ac, `9-1-2` 185.2 ac), Map 11 (`22`), Map 15 (`20`), Map 18 (`23` camp-lot frontage labels where `50'` dimensions collided with lot `50` and blocks `R1–R4` remained merged), and Map 20 (`11`). Targeted visual overrides + splitting unclosed rural margin strips would lift account coverage into the 90%+ range.
- **Unclosed sheet-edge strips (`P/O 4-22`, `P/O 5-43`, `5-12`):** Open match-line margins on rural Maps 4, 5, 6, 7, 8, and 9 caused a handful of perimeter strips to merge with the outer blank sheet background and drop under `border_bg`/`huge`, leaving narrow rectangular white bands along parts of the M4–M5, M5–M8, and M7–M8 seams and over `5-12` (~261 ac) / `M5` south edge.
- **Vintage difference:** Tax maps are 2019-uploaded Sewall 1973 revisions; the tax roll is September 2025, so newer splits/lot consolidations may appear in the roll without matching linework on the map PDF.
