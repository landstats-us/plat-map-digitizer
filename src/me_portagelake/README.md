# Portage Lake, Maine (`2300360300`) — Plat-Map Digitizer

Digitized tax parcels for the **Town of Portage Lake, Aroostook County, Maine** (`county_geoid=23003`, `cosbidfp=2300360300`, TIGER total area `22,117.1 ac`, Portage Lake water `2,284.5 ac`, land target `19,832.6 ac`), linked to the **2026 Real Estate Tax Commitment Book**.

## Sources

- **Tax maps page**: <https://townofportage.org/tax-info-forms/tax-maps/>
  - 28 monochrome 1-bit CAD tax-map PDFs (300 DPI scanned sheets, rotated 270°, Just Value Associates PLLC / Bridgham Engineering & Land Surveying; base maps `1–9` at reduced `1"=600'`, inset `1A` at `1"=150'`, inset `4A` at `1"=50'`, shoreline/village insets `10–24` at `1"=100'`, plus `Portage-Lake-Tax-Maps-Key.pdf` and `tax_map_22_garagelots.pdf` zoomed schematic legend).
- **2026 Real Estate Tax Commitment Book**: <https://townofportage.org/wp-content/uploads/2026/07/RE-Commitment-Book-2026.pdf>
  - 122 pages, 704 accounts, verified exact totals: Land `$44,120,420`, Building `$57,968,180`, Exempt `$3,876,000`, Assessment `$98,212,600`, Tax `$1,142,212.72`.
- **Maine GeoLibrary** (`Maine_Parcels_Organized_Towns/FeatureServer/10`): checked — **0 parcels** for Portage Lake (both `TOWN` query and bounding-box spatial query).
- **Town boundary & TIGER reference**: `public.scratch_me_cousub` (`cosbidfp = '2300360300'`) and `tiger.edges` / `tiger.faces` (`23003`) exported to `data/portagelake/reference/`.

## Pipeline (`src/me_portagelake/`)

1. `config.py` / `geo_utils.py` — paths, sheet registry, `EPSG:4326` ↔ `EPSG:26919` transforms, GRS80 geodesic area.
2. `parse_tax_roll.py` — parses `RE-Commitment-Book-2026.pdf` into `data/portagelake/work/tax_roll_2026.json` (`704/704` accounts with map-lot keys, Tree Growth acreages, exact penny-level totals match).
3. `georef_base.py` — georeferences base sheets `1–9` (`~1.15–1.17 m/px`) to `EPSG:26919` via verified TIGER intersections/town-corner anchors and bounded chamfer refinement (`2.3–11.6 m` median feature error on rich sheets `1, 2, 4, 5, 8`).
4. `georef_insets.py` — georeferences all 17 inset sheets (`1A`, `4A`, `10–24`) using scale-bar `m_per_px`, north-arrow orientations, georeferenced base-sheet linework, and TIGER shoreline/roads (`6.0–16.2 m` median base error).
5. `extract_polygons.py` — filters text/swamp symbols from 300 DPI sheets, bridges dash-dot town/match lines on base sheets, seals town boundary on base sheets, bridges collinear white-out 911-number gaps (`max_gap=260 px`), and extracts disjoint pixel-space polygons (retaining compact Map 22 garage lots).
6. `ocr_labels.py` — masked-polygon OCR using local `glm-ocr` (capped at 4 workers) after Tesseract, matching both lot numbers and 911 house numbers (`situs_addr`) plus preserving raw deed/owner text for fallback linkage.
7. `clip_merge.py` — merges insets over base maps in resolution priority order (`4A` → `10–24` → `1A` → `1–9`), clips to `portagelake_boundary.geojson`, drops Portage Lake water closures, links `P/O X-Y` multi-part timberlands, deed-ref annotations, and `ON <lot>` secondary accounts, and enforces strict WGS84 zero-overlap + interior-hole sliver guard (`min_hole_m2=25`).
8. `validate.py` — computes coverage, containment, overlap, and tax-roll linkage metrics; writes `qa/portagelake/validation_report.json` and `qa/portagelake/final_parcels_vs_tiger.png`.
9. `load_db.py` — loads `output/portagelake/parcels.geojsonl` into `acquire.portagelake_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Summary (`qa/portagelake/validation_report.json`)

| Metric | Value |
| --- | --- |
| Parcels | **970** (`0` duplicate `parcelid`s, `0` invalid/empty) |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.00 m²`) |
| Total digitized area | **17,323.9 ac** (`87.4%` of `19,832.6 ac` TIGER land / `78.3%` of `22,117.1 ac` town total) |
| TIGER town containment | **100.0000%** |
| Labeled parcels | **598 / 970** (`61.6%`) |
| Tree Growth `taxacres` populated | **35 / 970** |
| Tax-roll linked parcels | **546 / 970** (`exact=502`, `loose=37`, `deed_ref=2`, `po_ref=5`) |
| Commitment accounts linked | **465 / 704** (`66.1%`, `457` distinct primary + secondary `ON`-lot accounts) |
| Assessment linked | **$65,688,410 / $98,212,600** (`66.9%`) |
| Tax linked | **$763,956.36 / $1,142,212.72** (`66.9%`) |
| Database table | `acquire.portagelake_me` (`970` rows) |

## Caveats & Follow-Up

- **No printed parcel acreages** on the tax maps (only Tree Growth accounts in the commitment book carry deeded/enrolled acreage; all parcels carry geodesic `calcacres`).
- **Map 22 Garage Lots (`tax_map_22_garagelots.pdf`)** is a zoomed legend schematic of the garage-lot strip already embedded in `tax_map_22.pdf`; garage lots inside Map 22 were vectorized from `tax_map_22`, though some ultra-narrow lots sit at the edge of OCR readability.
- **Unmatched tax accounts** (~239 accounts / `$32.5M`) are primarily: utility assessment (`01-00` Versant Power, `$960.5k`), `02-on 1-A` (`$4.52M` Maine Woods Co. — parent lot `02-1A` on Map 2 wasn't read as `1A`/`3152-63` by `glm-ocr`), `02-on 1-B` (`$1.03M`), `02-ON-17` (`$303.6k`), shoreline parcels split/merged since the 2015–2016 map scans, and unlabeled road/public/exempt polygons (`State of Maine D.O.T.`, `Town of Portage Lake`).
- **Remaining white land gaps** (`~2,500 ac`, `12.6%` of land): mostly `Map 7` swamp/brook edges, `Map 2` `Lot 18/19` (Country Club Ave), `Map 5` east edge (`Lot 20`/`15`/`11`), and `Map 6`/`3` corner margins around white-out/road corridors.
- Not yet integrated into `combine.*` or `publish.*` (out of scope here).
