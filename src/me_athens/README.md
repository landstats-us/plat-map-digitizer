# Athens, Maine (`acquire.athens_me`)

Digitized parcel polygons for the **Town of Athens, Somerset County, Maine** (`cosbidfp = 2302501885`, `county_geoid = 23025`, TIGER 2024 area `27,907.64 ac`), joined to the **2026 Real Estate Tax Commitment Book** (`mil rate = 19.000`).

## Sources

- **Town resources page**: <https://www.athens.maine.gov/resources>
- **Tax Map Index**: <https://www.athens.maine.gov/wp-content/uploads/2020/04/Tax-Map-Index.pdf>
- **Tax Map PDFs (Maps 1–17)**: `https://www.athens.maine.gov/wp-content/uploads/2020/04/ATHENS-{1..17}.pdf`
  - Maps 1–14: Rural sheets (`1" = 500'`, James W. Sewall Company, 300-DPI 1-bit JBIG2 scans)
  - Map 15: Athens Village inset (`1" = 200'`)
  - Map 16: West Athens inset (`1" = 200'`)
  - Map 17: Wentworth Pond inset (`1" = 200'`)
- **2026 Real Estate Tax Commitment Book (by Map & Lot)**: <https://www.athens.maine.gov/wp-content/uploads/2026/11/2026RealEstateCommitmentBookbyMap.pdf> (162 pages, 962 accounts, exact printed-total reconciliation: Land `$53,171,030`, Building `$41,448,206`, Exempt `$6,019,770`, Total `$88,599,466`, Tax `$1,683,390.18`).
- **Town boundary**: `public.scratch_me_cousub` (`cosbidfp = '2302501885'`) -> `data/athens/reference/athens_boundary.geojson`.
- **Georeferencing reference**: Census TIGERweb Transportation (L6/L8) and Hydro (L0/L1) in `data/athens/reference/`.
- Checked `maineassessment.com`, `hamlinassociatesinc.com`, KVCOG ArcGIS Online, and Maine GeoLibrary `Maine_Parcels_Organized_Towns` Layer 10 (`count = 0` for Athens); no public ArcGIS FeatureServer or KMZ contains Athens parcels.

## Pipeline (`src/me_athens/`)

1. `parse_tax_roll.py` — parses `2026RealEstateCommitmentBookbyMap.pdf`, handles multi-lot accounts (`MULTI_LOT_OVERRIDES`), trailing `*` markers, and utility `999-999`, verifies exact column sums against printed `Final Totals`, writes `data/athens/work/tax_roll_2026.json` and `map_XX.expected_roll.json`.
2. `prepare_sheets.py` — extracts native 300-DPI rasters (`map_XX_full.png`) via `pdfimages` and area-downscaled 150-DPI work sheets (`map_XX_work.png`), recording inner neatline bounds in `data/athens/work/sheet_meta.json`.
3. `georeference.py` — coarse-to-fine Gaussian chamfer matching of long linework ink against TIGER roads, streams, water shorelines, and town boundary into `EPSG:26919` (NAD83 / UTM 19N). All 17 sheets aligned around `theta ≈ +8.7°..+11.5°`, `scale ≈ 0.982x..1.018x` nominal.
4. `vectorize.py` — closes dashed matchlines/borders with thin oriented closing kernels, extracts white parcel basins (`RETR_CCOMP`), classifies road/water ribbons, saves `data/athens/work/map_XX.raw_polys.json` + `qa/athens/vec/map_XX.png`.
5. `ocr_labels.py` — clustered 300-DPI text-box cropping + local `glm-ocr` (`<= 4` workers) + interior-hole OCR recovery for `P/O` and large lot labels swallowed as holes.
6. `sheet_overrides.json` — visually verified manual labels (Z-hook halves, cross-sheet `P/O` parts, CMP corridor `@1-27-A`, OCR fixes such as `111 -> 11` and `121 -> 21`) and artifact drops (road text boxes, stray neatline fragments).
7. `clip_merge.py` — merges Insets (15–17) first, then Rural (1–14), dissolves same `parcelid`, enforces zero pairwise overlaps (UTM sequential difference + post-WGS84-rounding check), removes non-parcel interior holes `< 120 m²`, drops stray exterior unlabeled artifacts (`< 25%` inside town), and links the 2026 tax roll (alpha-only hyphen normalization, never collapsing numeric segments).
8. `validate.py` — validates geometry, pairwise overlaps, hole slivers, containment, acreage ratios, and tax-roll rollup (`qa/athens/validation_report.json` + `qa/athens/final_parcels_vs_tiger.png`).
9. `load_db.py` — loads `output/athens/parcels.geojsonl` into `acquire.athens_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Metrics

| Metric | Value |
| --- | --- |
| Output polygons | `1,562` |
| Duplicate `parcelid` | `0` |
| Invalid / empty geometries | `0 / 0` |
| Pairwise overlaps `> 1 m²` | `0` (max `0.514 m²`) |
| Small hole slivers `< 50 m²` | `0` |
| Total calculated area | `25,052.82 ac` (`89.77%` of `27,907.64 ac` TIGER town; remaining ~10% is roads, streams, ponds, and unmapped gaps) |
| Boundary containment | `99.8911%` |
| Labeled polygons | `691` |
| Linked parcels / accounts | `613` parcels / `638` of `961` non-utility mapped roll accounts (`66.39%`) |
| Linked non-utility value | `$49,930,855 / $73,309,687` (`68.11%`) |
| Area ratio (`calc / tax`, `n = 594`) | median `0.922`, p10 `0.388`, p90 `1.702`, `57.1%` within ±25% |

## Caveats & Follow-Up

- **324 unlinked roll accounts** are predominantly: (a) small post-map subdivisions / tiny camp lots (e.g., Great Moose Lake `5-12-1..12-18`, Map 15 village infill, Map 2 Brighton Rd `16-*`), and (b) tiny rural lots whose printed numbers touch/overlap boundary ink or sit outside tight basin masks.
- **Unmatched mapped labels** (e.g., `4-14`, `11-13-8`, `11-6-1`, `13-11-2`, `10-26`, `15-34`, `15-82`, `16-32`, `16-19`, `17-16`, `17-17`) are absent as standalone accounts in the 2026 taxable commitment book (tax-exempt municipal/academy/conservation lots or combined under neighboring tax accounts).
- **CMP utility T&D** (`999-999`, `$15,289,779`) has no parcel geometry; CMP's mapped fee corridor (`1-27-A`, `$1,165,001`) IS linked and dissolved across Maps 1, 2, 3, 4, 6, 7, 8, 9, 10, and 12 (`269.3 ac` mapped vs `412.2 ac` taxed).
- **Commitment book typo**: account `907` lists `030-020-001` (no Map 30 exists; likely `003-020-001` or `013-020-001`).
- **Map 16 cutout / Map 1 south tip**: small white gap east of Map 16 (unmapped cutout edge on Map 9) and narrow unclosed stream-tip corner on southern Map 1.
