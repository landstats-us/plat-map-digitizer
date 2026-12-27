# New Canada, Maine — Tax Parcel Digitization

- **Municipality:** Town of New Canada, Aroostook County, Maine
- **FIPS / GEOID:** `county_geoid=23003`, `cosbidfp=2300348575`
- **Database Table:** `acquire.newcanada_me` (`id integer primary key`, `EPSG:4326` MultiPolygons)
- **Source Tax Maps:** Northern Maine GIS (`https://www.nmgis.com/`), *2026 Tax Map Set* (`https://www.nmgis.com/_files/ugd/40a5c6_ae4cd8fc205e4f02a3e64db148f5a243.pdf`), updated April 2026, exported from Esri ArcGIS Pro 3.7 as a 7-page geospatial PDF (`EPSG:26919`, NAD83 / UTM zone 19N)
- **Cross-Check Reference:** Northern Maine GIS `Tax_Parcel_Sample` ArcGIS FeatureServer (Map 1 only, 27 features; `https://services8.arcgis.com/tP1IS9NvZ4FqQDt6/arcgis/rest/services/Tax_Parcel_Sample/FeatureServer/0`)
- **Tax Commitment Book:** None published online (New Canada has no standalone municipal website; records are held at the New Canada Town Office, 1809 Caribou Rd). Owner names and deed Book/Page references come directly from the embedded map-face labels and `"Tax Lot Information"` vector tables in `2026_Tax_Map_Set.pdf`.

## Pipeline

Run from `plat-map-digitizer/`:

```bash
PYTHONPATH=src python3 -m me_newcanada.parse_tax_roll   # Embedded sheet tables -> sheet_tables.json (187 rows, 185 unique map-lots)
PYTHONPATH=src python3 -m me_newcanada.extract_geopdf   # GeoPDF Page 1 Tax Lot polygons, sheet index, waterbodies, Pages 3-7 hooks
PYTHONPATH=src python3 -m me_newcanada.label_parcels    # Embedded label extraction, hook propagation, table join, verified overrides
PYTHONPATH=src python3 -m me_newcanada.clip_merge       # Dissolve hooked multi-part lots, clip to TIGER, zero-overlap & sliver-hole guard
PYTHONPATH=src python3 -m me_newcanada.validate         # Topology, gap, and NMGIS sample checks + QA plots
PYTHONPATH=src python3 -m me_newcanada.load_db          # Load acquire.newcanada_me on graybase
```

## Results & Validation

See `qa/newcanada/validation_report.json` and `qa/newcanada/final_parcels_vs_tiger.png`:

- **Parcels:** 302 unique tax lots (dissolved from 309 raw PDF `Tax Lot` vector polygons; 7 legitimate hooked 2-part lots: `1-12`, `1-7C`, `2A-11`, `2A-23A`, `2B-43`, `2C-134A`, `3-14`)
- **By sheet:** Map 1 = 25, Map 2A = 82, Map 2B = 94, Map 2C = 69, Map 3 = 32
- **Attributes:** Owner populated 301/302 (99.67%), Deed Book/Page populated 295/302 (97.68%)
- **Topology:** 0 invalid/empty, 0 duplicate IDs or `parcelid`s, 0 overlaps > 0.01 m², 0 interior sliver holes < 50 m², 0.0000 ac outside TIGER boundary
- **Area & gaps:** 22,680.92 ac parcels vs. 23,260.14 ac PostGIS TIGER boundary (97.51%); remaining 579.22 ac gap = 400.85 ac waterbodies (Sly Brook Lakes, California Pond, Daigle Pond) + 178.37 ac public road rights-of-way
- **NMGIS Map 1 FeatureServer cross-check (`EPSG:26919`):** 25/26 exact `parcelid` matches, median part IoU = **0.99735**, min part IoU = **0.96879**

## Caveats

- `taxacres`, `area_ratio`, assessed values, mailing addresses, and situs addresses are `NULL` because no tax commitment book or assessment roll is published online for New Canada.
- One 0.26 ac triangular polygon in the `Tax Lot` layer at the Emerson School Rd / Caribou Rd junction on Map 3 has no label on the PDF and is preserved as `parcelid = '3-UNL-290'` (`confidence = 'unlabeled'`, `owner = NULL`).
- Five lots (`1-11`, `1-13` State of Maine Public Lot, `2B-29`, `2B-33`, `2B-100`) display `Book --- Page ---` on the 2026 PDF and have `deed_ref = NULL`. `2C-124A` (`Daigle, Clarence, Estate of`) has no deed reference listed on Map 2C.
- The hooked 1.47 ac north-of-Sly-Brook parcel on Map 1 is dissolved into `1-12` per the 2026 PDF's land hook (it was labeled `1-12A` in the older NMGIS FeatureServer sample).
