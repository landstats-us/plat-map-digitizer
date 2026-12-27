# Grand Isle, Maine (`2300328590`)

Digitized parcel polygons and embedded map-label attributes for **Grand Isle town**, Aroostook County, Maine (`county_geoid=23003`, `cosbidfp=2300328590`).

## Sources

- **Website:** `https://grandislemaine.com/`
- **Tax maps:** `https://grandislemaine.com/tax-maps` — 12 AutoCAD-exported pure-vector PDFs (2018 revision by Matthew MacDonald, Land Surveyor, Madawaska; Maps 1–7 rural `1"=500'`/`1"=1000'`, Maps 8–12 village/Lille insets `1"=100'`).
- **Commitment book:** None published online (Maine ePayment is payment-only); parcel ID (`map/lot`), owner name, and Northern Aroostook Registry deed reference (`book/page`) are extracted directly from the vector PDFs via local `glm-ocr` (`<= 4` workers).

## Pipeline

1. `parse_tax_roll.py` — writes metadata noting no online commitment book.
2. `extract_vectors.py` — extracts vector linework by PDF color/layer.
3. `georeference.py` — registers rural mosaic (Maps 1–7) and village insets (Maps 8–12) to `EPSG:26919`.
4. `polygonize_sheets.py` — polygonizes rural sheets and village insets.
5. `clip_merge.py` — merges Tier 2 village insets over Tier 1 rural sheets clipped to `public.scratch_me_cousub` (`2300328590`) with precomputed river/boundary buffers, zero overlaps, and interior-hole sliver cleanup.
6. `ocr_labels.py` — renders each parcel from PyMuPDF and extracts `map/lot`, `owner`, and `deed_ref` with local `glm-ocr`.
7. `validate.py` — writes `qa/grandisle/validation_report.json` and hole-aware `qa/grandisle/final_parcels_vs_tiger.png`.
8. `load_db.py` — loads `acquire.grandisle_me` (`id integer primary key`, `geom geometry(MultiPolygon, 4326)`).

## Validation Summary (`acquire.grandisle_me`)

- **Parcels:** `616` (`280` inset, `336` rural), `21,985.0 ac` (`22,000.2 ac` PostGIS geography) / `22,638.9 ac` TIGER (`97.1%`)
- **TIGER containment:** `100.0000%`
- **Topology:** `0` invalid in PostGIS, `0` empty, `0` overlaps `> 0.01 m²` in Shapely and `0` `> 1 m²` in PostGIS (`0.0 m²`), `0` interior-hole slivers `< 200 m²`
- **Attribution:** `519/616` (`84.3%`) labeled `map/lot`, `523/616` (`84.9%`) owners (7 legend-boilerplate OCR hits scrubbed to `NULL`; `UNK_7_281` set to `28/1` Allagash Timberlands LP `1150/158` after visual inspection of Map 7), `437/616` (`70.9%`) deed references

## Caveats / Follow-Up

- No online tax commitment book exists, so assessed values, `taxacres`, mailing addresses, and situs addresses are `NULL`.
- `28/1` (`9,538.6 ac` on Map 7) leaves two interior grid-bounded lots (`20/1` Maine Woodlands Realty Co. and `20/2` Susan K. Dernlan) merged with it because their east lot-line separator is on the faint township grid; `UNK_2_282` (`1,293.3 ac` on Map 2) is a multi-hole remainder behind village insets.
- 53 `map/lot` IDs span multiple disjoint polygons across inset/rural seams or road/rail splits (kept separate rather than dissolving away road/water gaps).
