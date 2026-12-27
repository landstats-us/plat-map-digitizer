# Byron, Maine Plat-Map Digitizer (`src/me_byron`)

**Status:** `PARTIAL` (full town-wide parcel geometry extracted from born-digital
AutoCAD vector Index PDF; inline lot/owner/acreage/deed attributes attached only
for **Map 1** and **Map 18** because individual sheets 2–17 and the Real Estate
Tax Commitment Book are not published online).

## Sources

| Resource | Status | URL / Notes |
|---|---|---|
| Official town website | None | Listed only on `maine.gov` / River Valley Chamber directories |
| Live GIS / GeoLibrary | Not present | Absent from `Maine_Parcels_Organized_Towns/FeatureServer/10`, AxisGIS, MapGeo, VGSI, Avitar, CAI, and `jeodonnell.com/online-assessing/` |
| Tax commitment book | Not online | No standalone PDF or online assessing portal found |
| Index tax map (2023) | Downloaded | `https://jeodonnell.com/wp-content/uploads/2024/03/Byron2023-Index.pdf` (AutoCAD Map 3D 2023 vector PDF, rev. April 1, 2023; full town parcel linework, no lot numbers) |
| Map 18 (2023) | Downloaded | `https://jeodonnell.com/wp-content/uploads/2024/03/Byron2023-Map18.pdf` (AutoCAD Map 3D 2023 vector PDF, digital map sample) |
| Map 1 (2012) | Downloaded | `https://jeodonnell.com/wp-content/uploads/2016/03/Byron-Map001.pdf` (AutoCAD Map 3D 2011 vector PDF; Maps 002–020 return HTTP 404) |
| Overall street map (2012) | Downloaded | `https://jeodonnell.com/wp-content/uploads/2016/03/Byron-Overall.pdf` (reference only, no parcel lines) |
| Map 8 & 18 excerpt (2021) | Downloaded | `http://www.kerseyre.com/docs/realestate/Byron-1642-tax-maps.pdf` (2-page scan, reference only) |

## Pipeline

1. `parse_tax_roll.py` — records missing commitment book and extracts embedded
   vector text spans (`lot`, `owner`, `taxacres`, `deed_ref`) from
   `Byron2023-Map18.pdf` and `Byron-Map001.pdf` into
   `data/byron/work/inline_labels.json`.
2. `georef.py` — detects the 4 straight town-boundary lines in
   `Byron2023-Index.pdf`, intersects them to get the 4 town corners, fits a
   6-parameter affine transform to Census TIGER 2024 (`cosbidfp = 2301709550`,
   `public.scratch_me_cousub`), and verifies against the printed `0–1600–3200 ft`
   scale bar (`6.54957 m/pt` vs fitted `6.55050 m/pt`, `0.014%` difference;
   corner RMS `13.38 m`, town boundary IoU `0.9972`).
3. `extract_vector.py` — extracts magenta parcel lines (`RGB 1,0,1`), road ROW
   lines (brown/yellow/pink), and blue hydrography (`RGB 0,0,1`) in EPSG:26919;
   drops 737 isolated magenta Z-hook segments using magenta-only connectivity;
   prunes dangling interior mountain brooks while preserving Garland Pond
   (`292.78 ac`), Roxbury Pond margin, and Swift River banks; bridges quantized
   PDF T-junctions (`<= 4.0 m`) and extends parcel dangles strictly along their
   bearing (`<= 45 m`); polygonizes and classifies parcels vs water vs road ROW
   corridors.
4. `clip_merge.py` — merges 16 micro-slivers (`< 0.03 ac`), runs the
   interior-hole sliver guard (filling 35 unintended holes `< 0.25 ac`), enforces
   zero pairwise overlaps (`> 1 m²`), dynamically aligns `Byron2023-Map18.pdf`
   (`17` matched long magenta edges, sub-`1.5 m` residual) and
   `Byron-Map001.pdf` (rigid ICP, `331/376` inliers `< 1.5 pt`, median
   `0.41 pt` / `2.7 m`), joins inline labels, and writes
   `output/byron/parcels.geojsonl` + `output/byron/sheets/`.
5. `validate.py` — validates geometry validity, duplicate IDs, zero overlaps,
   interior holes, TIGER containment/coverage, and area ratios; outputs
   `qa/byron/validation_report.json` and `qa/byron/final_parcels_vs_tiger.png`.
6. `load_db.py` — loads `output/byron/parcels.geojsonl` into `acquire.byron_me`
   with `id integer primary key`, GiST index, and standard Maine columns.

## Validation Summary

- **Parcels:** `489` (`0` duplicate `parcelid`, `0` invalid/empty, `0` overlaps `> 1 m²`)
- **Area:** `33,163.63 ac` / `33,639.14 ac` TIGER town (`98.59%`; `292.78 ac` Garland Pond + Swift River channels + road ROW corridors excluded)
- **TIGER containment:** `99.8139%` (boundary IoU `0.99719`, affine RMS `13.38 m`)
- **Interior holes:** `7` legitimate water/road holes `>= 0.25 ac` (largest `292.8 ac` Garland Pond), `0` slivers in `10–1000 m²`, `90` tiny WGS84 `1e-7°` rounding seams (`< 10 m²`, max `3.52 m²`)
- **Inline labels (Map 1 & Map 18):** `41/489` parcels labeled (`39` with `taxacres` & `owner`, `28` area-verified within `0.55–1.65×`), median area ratio `0.941`, `26/39` (`66.7%`) within ±25%

## Caveats

- Individual tax map sheets **2–7 and 9–17** are not publicly downloadable, so
  most parcels outside Maps 1 and 18 carry crisp AutoCAD Index geometry with
  nearest-label sheet estimates (`<map>-IDX-<nnn>`) and `NULL` lot, owner,
  `taxacres`, and assessed values.
- `Byron2023-Index.pdf` does not stroke every minor village lane (e.g., Noyes
  Road / Campground Lane) or subdivision split shown on the higher-scale 2012
  `Byron-Map001.pdf`; when multiple inline labels fall inside a single Index
  polygon, the best area-matching label is kept and flagged in `note`.
- `Map 1` and `Map 18` margin abutters (e.g., Map 2/11 lots on Map 1, Map
  12/15/16/17 lots on Map 18) inherit the nearest Index sheet number in `map`
  with the source label retained in `label_raw` and `source_sheets`.
- Because no Real Estate Tax Commitment Book exists online, `tax_roll_match` is
  set to `'no_roll_online'` and all valuation/tax columns are `NULL`.
