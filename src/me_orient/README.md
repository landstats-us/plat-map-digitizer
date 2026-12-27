# Orient, Maine (`2300355435`) Plat-Map Digitizer

Digitizes the 19 municipal tax maps (James W. Sewall Company) for the Town of Orient, Aroostook County, Maine (`county_geoid=23003`, `cosbidfp=2300355435`, `acquire.orient_me`), joins them to the 2026 Real Estate Tax Commitment Book, validates topology, and loads PostGIS.

## Sources

Orient shares municipal administration with the neighboring Town of Weston, so all official documents are hosted on Weston's site:

- **Official site:** `https://townofweston.net/`
- **Tax maps page (19 PDFs, Maps 1–19):** `https://townofweston.net/orient-tax-maps/`
  - Note: Map 16 filename omits the hyphen (`Tax-Map16.pdf`); Map 1 is `Tax-Map-1-2.pdf`.
  - Maps 1–2 are RGB JPEG scans inside 17"x11" PDFs (`rot=270`); Maps 3–19 are crisp 1-bit PNG scans (`2200x3260` rotated upright to `~3255x2200`).
- **2026 RE Tax Commitment Book (81 pp., Trio format):** `https://townofweston.net/wp-content/uploads/2026/10/Orient-26-Commitment-Book.pdf`
  - 2025 book also downloaded for reference (`http://townofweston.net/wp-content/uploads/2025/10/Orient-Commitment-Book-2025.pdf`).
- **Reference GIS layers (`data/orient/reference/`):**
  - Town & neighbor boundaries: PostGIS `public.scratch_me_cousub` (`cosbidfp='2300355435'`).
  - Roads: Census TIGERweb Transportation layers 3 (US Route 1) and 8 (local roads).
  - Hydrography: USGS NHD MapServer layers 6 (flowlines) and 12 (waterbodies, incl. Grand Lake, Longfellow Lake, Longley Lake, and islands) + TIGERweb Hydro layers 0 & 1.
  - Maine Parcels Organized Towns FeatureServer confirmed `count=0` for `ORIENT`.

## Pipeline (`src/me_orient/`)

1. `parse_tax_roll.py` — Parses `Orient-26-Commitment-Book.pdf` into `data/orient/intermediate/tax_roll_2026.json` (428 accounts, 449 unique map-lots incl. multi-lot expansions, `totals_match=True` to the dollar/penny: Land `$37,022,500`, Building `$35,037,400`, Exempt `$3,746,100`, Total `$68,313,800`, Tax `$843,676.39`).
2. `extract_images.py` — Extracts full-resolution upright grayscale + binarized images (`sheet_01.png`..`sheet_19.png`).
3. `chamfer_refiner.py` & `georef.py` — Georeferences all 20 frames (Maps 01–19 plus the Map 06 right-hand inset) in `EPSG:26919` using GCPs, north-arrow-locked coarse-to-fine distance-transform (chamfer) matching against TIGER roads + town boundary + NHD shorelines, and visual overlay verification (`qa/orient/georef/ov_*.png`). Map 17 was anchored directly to a 6-point Boundary Road + Grand Lake shoreline fit (`rd=16.9m`, `sh=34.4m`).
4. `vectorize.py` — Removes tiny specks/stipples, applies directional collinear closing (`L=25`, 18 angles) plus targeted pixel bridges (`EXTRA_BRIDGES`) to seal scan/text gaps, filters open water and narrow road ribbons, expands parcel seeds back onto ink centerlines via EDT, and writes zero-overlap per-frame candidates (`data/orient/intermediate/candidates/`) plus `qa/orient/vec/vec_*.png`.
5. `ocr_labels.py` — Helper calling local `glm-ocr` (`<= 4` workers) on rotated, polygon-masked crops (cached in `ocr_cache.json`). Because `glm-ocr` frequently returned `'005'` on tiny 1-bit scans, final labels were visually audited across all `vec_*.png` sheets and recorded in `data/orient/intermediate/label_overrides.json`.
6. `clip_merge.py` — Merges all digitized sheets in priority order (`08`–`19` > `06_inset` > `02`–`07` > `01`), constructs Map 01 timberland remainders (`001-001`, `001-002`, `001-011`) and Grand Lake islands (`001-003`, `001-004`, `001-005`) from town land minus higher-priority sheets and US Route 1 / Peters Cove Road, enforces strict zero-overlap cookie-cutting, absorbs 680 interior pinhole slivers (`< 400 m2`), unions split fragments with identical `parcelid`, joins the 2026 commitment book, and writes `output/orient/orient_parcels.geojsonl` & `.geojson` in `EPSG:4326`.
7. `validate.py` — Checks geometry validity, overlaps (`STRtree`), interior-hole slivers, town/land coverage, and area ratios; outputs `qa/orient/validation_report.json` and `qa/orient/final_parcels_vs_tiger.png`.
8. `load_db.py` — Loads `acquire.orient_me` (`id integer primary key`, GiST & btree indexes).

## Validation Summary (`qa/orient/validation_report.json`)

- **PostGIS table:** `acquire.orient_me` — **312 rows**, `invalid=0`, `empty=0`
- **Tax-roll linkage:** **311 / 312** (`99.7%`, 299 distinct primary accounts; only `013-036` is absent from the 2026 book)
- **Topology:** `overlap_pairs=0` (`0.0 m2`), `outside_boundary_m2=0.0`, `interior_hole_slivers_lt_400m2=4` (`2.98 m2` total)
- **Coverage:** `22,635.03 ac` (**99.78%** of `22,684.21 ac` town land ex-NHD lakes; **94.06%** of `24,065.27 ac` total town boundary)
- **Area ratio (`calcacres / taxacres`, n=310):** median `0.839`, p10 `0.236`, p90 `1.481`, `122` within ±20%, `169` within ±35%.

## Known Caveats & Follow-Up

- **312 vs. 446 map-lots in 2026 book:** Approximately 134 lots were either absorbed into neighboring merged polygons across faint/dashed lines (e.g., `002-012`, `003-004`/`010`/`012`/`016`, `004-008`/`009`, `005-014`/`026`, `006-001`–`004`/`010`, `007-001-B`/`003`–`005`/`006-A`, `010-001`/`017`, `013-021`/`023`, `015-002`/`021`/`022`/`024`, `016-001`/`021`/`022`/`025`, `017-007`/`008`, `018-001`–`005`/`014`), omitted as unmapped small Map 01 lots (`001-002-A`, `001-006`–`010`, `001-011-A`–`013`), or lie in the unclosed `06_inset` (`006-019`, `006-020`, `006-021`). Utility corridors (`099-002`, `099-005`) and test card (`020-200`) are not polygon lots.
- **Scale/clipping spread on Maps 03, 08, 17, 18, 19:** Empirical `sqrt(taxacres/calcacres)` implies a nearly uniform Sewall scan scale of `~0.341 m/px` (`100 ft/in` sheets) and `~1.35 m/px` (`400 ft/in` sheets). Sheets `03` (`1.216`), `08` (`0.293`), `17` (`0.300`), and `19` (`0.287`) chamfer-fitted slightly smaller, yielding ratios around `0.68–0.80`; `018-018`/`018-019` and `019-013` also extend beyond sheet neatlines. A follow-up pass locking those four sheets to `0.341`/`1.35 m/px` and splitting merged multi-lot candidates (e.g., `002-012`, `006-019`–`021`, `017-007`/`008`, `018-001`–`005`) will push `within_20pct` and lot count much higher.
- **`001-004` Bear Island:** Mapped from the NHD waterbody hole (`14.71 ac`) vs. tax roll `3.43 ac` (ratio `4.29`).
- **`013-036`:** Drawn on Map 13 (`0.52 ac`) but has no matching record in the 2026 commitment book.
- **4 residual corner pinholes (`2.98 m2` total):** Sub-1 m2 edge artifacts remaining after sliver absorption + `make_valid`.
