# Frenchville, Maine — Tax Map Digitization

Vector-exact parcel extraction for **Frenchville, Maine** (Aroostook County, `county_geoid=23003`, `cosbidfp=2300326735`, `acquire.frenchville_me`).

## Sources
- **Official website:** https://frenchville.org/
- **Tax maps page:** https://frenchville.org/departments/financial-services/tax-assessor/maps/
- **Tax maps Google Drive folder (24 PDFs):** `Index.pdf`, `Index_Ariel_Photo.pdf`, `Tax_Map_1.pdf` .. `Tax_Map_21.pdf`, `Tax_Map_8A.pdf` (Esri ArcGIS Pro 2.8.2 vector exports prepared by Northern Maine GIS, updated April 1, 2023, with town assessor PDF annotations through 2026).
  - https://drive.google.com/drive/folders/1xPcRZeqlm0D8EZqDVIJvKU8gyc6Q-x41?usp=sharing
- **Real estate tax commitment book (2026):** `2026_Real_Estate_Commitment_Book.pdf` (179 pages, TRIO format, dated July 15, 2026, mil rate 14.500)
  - https://frenchville.org/departments/financial-services/tax-assessor/commitment-book/
- **Tax cards folder (not ingested here):** https://drive.google.com/drive/folders/18MecnKbcvb9NwAlVDkWQEecSPC2w94y7?usp=drive_link
- **Reference boundary:** `public.scratch_me_cousub` (`cosbidfp = '2300326735'`, 18,534.03 acres).
- **Reference roads:** Census TIGERweb Transportation MapServer layers 3, 8, 9 (326 features).

## Pipeline (`src/me_frenchville/`)
1. `config.py` — paths, constants, sheet RGB zone map, canonical `MM-LLL[ SUFFIX]` ID formatting.
2. `geo_utils.py` — WGS84 (`EPSG:4326`) / NAD83 UTM 19N (`EPSG:26919`) transforms, geodesic area, 7dp rounding, GeoJSONL I/O.
3. `parse_tax_roll.py` — parses all 1,057 accounts from `2026_Real_Estate_Commitment_Book.pdf` with **exact $0.00 diff** against printed Final Totals (Land `$36,042,100`, Building `$97,190,600`, Exempt `$31,341,600`, Total `$101,891,100`, Tax `$1,477,422.55`; 1,029 unique Map-Lot parcel IDs, 28 non-mapped lease/utility/town accounts).
4. `georeference.py` — rotates `Index.pdf` by `+1.0°`, registers all 22/22 `Tax_Map_*.pdf` sheets directly to `Index.pdf` via length-angle voting + Hough translation + bounded-scale similarity ICP (**99.5%–100.0% vertex inliers on every sheet**, ~0.43m median error limited by `Index.pdf` coordinate rounding), fits `Index_rot1 -> EPSG:26919` against Frenchville TIGER roads & boundary (`scale_ratio=1.000258`, `rot_deg=0.0194°`, `Tax_Map_6` road centerline median residual `2.21m`), and extracts all 22/22 exact sheet zone polygons (union `18,284.22 ac`).
5. `extract_sheet.py` — extracts brown `(0.659, 0.439, 0)` `w=2.0` vector lot linework (`l`, `c`, `qu`, `re`), incorporates town assessor post-2023 split `Line` annotations (gold, black, and Sheet 8 red `60 C` box) plus Sheet 8 black `59`/`59C`/`60` dividers, polygonizes within each sheet zone, assigns bold/FreeText lot labels, and reassigns tiny-lot spillover labels using adjacent unlabeled polygons matched against commitment-book acreage.
6. `clip_merge.py` — applies documented lot combinations (`09-014` & `09-014 A` -> `09-013`; `14-017` -> `14-016`), prioritizes inset (`1"=100'`) sheets (`8A`, `12`–`21`) and smaller nested lots, enforces zero overlaps and removes tiny sliver parts/pinholes (`< 4 m²` / `< 2 m²`), joins the 2026 commitment book, and outputs `output/frenchville/frenchville_parcels.geojsonl` and `.geojson`.
7. `validate.py` — writes `qa/frenchville/validation_report.json` and renders `qa/frenchville/final_parcels_vs_tiger.png`.
8. `load_db.py` — creates and populates `acquire.frenchville_me` (`id integer primary key`, `MultiPolygon`, `EPSG:4326`, GiST + attribute indexes).

```bash
cd /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer
python3 src/me_frenchville/parse_tax_roll.py
python3 src/me_frenchville/georeference.py
python3 src/me_frenchville/extract_sheet.py
python3 src/me_frenchville/clip_merge.py
python3 src/me_frenchville/validate.py
python3 src/me_frenchville/load_db.py
```

## Validation Summary (`acquire.frenchville_me`)
- **Parcels loaded:** `1,012` (`0` duplicate IDs, `0` invalid, `0` empty)
- **2026 commitment book match:** `1,007 / 1,029` unique parcel IDs (`97.86%`; 13 of 22 sheets at 100%)
- **Total calculated area:** `17,697.63 ac` (taxed book total: `17,790.56 ac`; TIGER cousub: `18,534.04 ac` incl. St. John River channel to international thalweg & road ROWs)
- **Area ratio (`calcacres / taxacres`):** median `1.0050`, `79.56%` within `0.80–1.25`
- **Overlaps (PostGIS):** `0` pairs > `1 m²` (`0.0 m²`); `5` sub-m² pairs > `0.1 m²` (`0.784 m²` total from `1e-7°` coordinate quantization)
- **TIGER cousub coverage:** `93.62%` (`346.0 ac` outside TIGER cousub along generalized west/south land borders; road alignment residual ~`2.2m` median on Map 6)

## Caveats & Follow-up
- **5 extra map parcels** not in 2026 commitment book (`06-008 D`, `10-001`, `10-001 B`, `21-029 A-1`, `21-036 A`): appear on the April 2023 vector maps (likely exempt/merged/renumbered since 2023).
- **22 book parcel IDs missing polygons** (`03-020 A`, `03-030`, `03-040`, `05-013 A`, `05-032`, `05-046 A`, `05-047 A`, `06-015 A`, `06-020 C`, `07-005`, `07-007`, `07-033 B`, `08-059`, `08-060 C`, `09-017 A–D`, `10-036 B`, `10-036 J`, `13-008`, `15-016`), plus `9` `multi_label_parent_review` polygons (`03-039`, `05-030`, `06-021`, `07-012 A`, `07-033`, `08-059 C`, `09-017`, `10-016 E`, `10-036`). Mostly tiny airport lease squares (`09-017 A–D`), post-2023 splits whose annotation lines didn't fully bisect the parent polygon (`08-060 C`, `08-059`, `07-033 B`), or labels absent/unmatched on the 2023 PDF (`05-046 A`).
- **28 non-mapped commitment-book accounts** (town/club/leased buildings, cell tower, solar farm, unmapped rights) have no Map-Lot in the commitment book.
- `576` tiny interior sliver holes `< 200 m²` (median `0.43 m²`) appear in the dissolved parcel union due to minor double-digitized ArcGIS lot gaps and road seams.
- Tax cards folder on Google Drive is available if richer building/valuation attributes are ever needed.
