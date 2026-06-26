# Pittston, ME — Plat Map Digitizer

Turns the Town of Pittston, Maine **2025 tax maps** (vector PDFs) into
**georeferenced parcel geometries** (newline-delimited GeoJSON), using the U.S.
Census county subdivision (`cousubfp=59110`, Pittston town, Kennebec County) as the
georeferencing reference, and validates the result against the information printed
on the plats.

Source: <https://www.pittstonmaine.org/> → Tax Maps (41 PDFs, "as of October 2025").

---

## What the data actually is (and why the pipeline is shaped this way)

Unlike a scanned raster map, **Pittston's tax maps are true vector PDFs** — a modern
GIS product. The title block says it all: *"Maps originally compiled in 1975 by John
E. O'Donnell & Associates. Digitally updated thru April 1, 2025 by Eastern Mapping
Services, Newburgh, Maine."* (Same 1970s survey lineage as the neighbouring Windsor
maps, but re-digitized into a vector parcel fabric.)

| Aspect | Finding | Consequence |
|---|---|---|
| Parcel linework | real **PDF vector paths** (each parcel = a tan fill + a dark-gray `(0.14)` boundary stroke) | read geometry **directly** from the page — no raster vectorization |
| Labels | **no extractable font text** — all labels are vector outlines | lot id / acreage recovered by **OCR** of the rendered sheet |
| Scale | a fixed 144 pt scale bar; the printed number gives **R-sheets 1″=500′, U-sheets 1″=100′** | exact, per-sheet-group scale (matches the O'Donnell lineage) |
| Georeferencing | none embedded (no `/Measure`, no `/GEO`) | fit the drawn **municipal town line** to the cousub boundary |
| Sheets | 13 rural (R-1…R-13, 1″=500′) + 26 urban (U-1…U-26, 1″=100′) + Index | one GIS layout tiled; sheets share scale & orientation |
| Own vs adjacent | a parcel is white on its **home** sheet, tan ("Adjacent Map Parcel") on neighbours | dedup keeps one copy; home = the sheet where it is "own" |
| Area | **geodesic** (GRS80 ellipsoid), never planar projection | all real-world areas via `pyproj.Geod` |

### Key findings

1. **The linework is vector, not raster.** `page.get_drawings()` returns the parcel
   boundaries as paths. Parcels extract as clean, **disjoint** polygons.
2. **The map face background is one big white rectangle; *every* parcel carries a
   dark-gray `(0.14,0.14,0.14)` boundary stroke** (own=white-fill, adjacent=tan-fill).
   So parcels are collected from those closed boundary strokes — this catches the
   white own-parcels that a tan-fill-only pass would miss.
3. **Sheets are tiles of one coordinate system related by a pure translation.**
   Two sheets are aligned by RANSAC over the centroids of the parcels they share;
   the translations are loop-consistent (R-1→R-2→R-7 == R-1→R-7), so the whole town
   assembles into one local feet frame by a spanning tree, then a single fit to the
   cousub. The U (urban) tiles barely overlap each other but each overlaps the R
   coverage, so they are placed against the assembled R fabric.
4. **The drawn town line is the georeferencing control.** Fitting it to the cousub
   boundary by **trimmed rigid ICP** (scale fixed at 0.3048 m/ft; only the small
   map-north→UTM rotation + translation unknown) lands the median town-line vertex
   **17 m** from the Census boundary — the wiggly Kennebec River edge locks it.
5. **Container boundaries are dropped.** Some dark closed strokes trace a whole tax
   block (enclosing dozens of parcels); a "leaf filter" removes any candidate that is
   mostly subdivided by smaller candidates inside it.

## Pipeline (`src/me_pittston/`)

```
download → extract → ocr → assemble → georeference → validate → build_app
```

```bash
pip install -r ../../requirements.txt     # + system: gdal, poppler, tesseract
cd src/me_pittston
python3 download.py        # stage 0 (network): 41 PDFs + Census cousub 59110
python3 run_all.py         # stages 1-6
```

| Module | Role |
|---|---|
| `config.py` | paths, sheet lists, scales, vector palette, Census FIPS, CRS |
| `download.py` | fetch the 41 tax-map PDFs + extract the Pittston cousub (WGS84 + UTM19N) |
| `extract.py` | vector parcels (dark-gray closed boundaries; own/adjacent by tan fill), town line, water; leaf filter; neatline divider |
| `ocr.py` | OCR the outlined labels → lot id + acreage (page-point coords) |
| `assemble.py` | stitch sheets into one common feet frame via shared-parcel RANSAC translations + spanning tree |
| `georeference.py` | trimmed-ICP town-line→cousub fit, greedy coverage dedup, **drop non-parcel artifacts** (unlabeled thin roads/streams + tiny label/marker fragments), **clip to cousub boundary**, → WGS84 GeoJSONL |
| `geo_utils.py` | CRS transforms, **geodesic area**, similarity/ICP, GeoJSONL IO |
| `validate.py` | area reconciliation, overlaps, containment, coverage (all areas geodesic) |
| `build_app.py` | Leaflet `viewer.html` + thinned `parcels_view.geojsonl` + boundary |
| `qa_overlay.py` | render a sheet with extracted parcels overlaid (extraction QA) |

## Outputs (`output/pittston/`)

Parcels are **newline-delimited GeoJSON** (`.geojsonl`): one RFC-7946 `Feature` per
line, coords rounded to 7 dp (~1 cm), read natively by GDAL `GeoJSONSeq` / QGIS /
BigQuery (`ogr2ogr out.gpkg parcels.geojsonl`).

- `parcels.geojsonl` — **1,391 unique parcels** (clipped to the town boundary),
  WGS84, with `lot_id`, `acreage_label`, `area_acres_geom` (geodesic, clipped),
  `area_acres_scale` (map-scale), `area_acres_full` (pre-clip), `sheet` (home),
  `origin`, `clipped`, `n_sheets`
- `parcels_<SHEET>.geojsonl` — per home sheet
- `area_reconciliation.csv` — digitized vs labeled acreage, per labeled parcel
- `viewer.html` — interactive Leaflet map; `pittston_boundary.geojson` — the cousub

```bash
cd output/pittston && python3 -m http.server 8000   # → http://localhost:8000/viewer.html
```

## Results (measured — see `qa/pittston/validation_report.json`)

- **Georeference**: town-line→cousub median **17 m**, inlier RMS **87 m** over an
  ~8×13 km town; recovered map rotation **0.33°** off UTM grid north (i.e. the maps
  are drawn essentially north-up).
- **Area reconciliation** (digitized vs the acreage printed on the plat, n=503):
  **median ratio 1.005** (digitized ≈ labeled), **median abs. error 7.8 %**, **73 %
  within ±25 %**, 293 within ±10 %. Independent of georeferencing — it validates the
  vector extraction + scale, and it is essentially unbiased (vs Windsor's 0.93).
- **Roads / labels are not parcels**: every parcel comes from a closed boundary
  stroke whose interior is land (road `0.77` and water faces are dropped); a final
  pass removes any unlabeled **thin** loop (a road/lane or stream traced as a polygon,
  e.g. "Country Ln") and any **tiny** unlabeled box (a marker or character-outline
  fragment). 10 such artifacts were dropped on the 2025 maps.
- **Overlaps**: **173 pairs / 166 acres** (~0.8 % of town), and these are now almost
  all thin seam slivers — only ~11 pairs exceed 30 % overlap. A **greedy coverage
  de-duplication** (keep the most complete copy first; drop any copy already >35 %
  covered by kept parcels) collapses the coarse-R/fine-U copies of the same lot even
  when they are offset by stitch error, removing the earlier overlap "double vision"
  in the river-village area.
- **Containment**: **100 %** — the fabric is **clipped to the cousub boundary**, so
  parcels along the town line follow it exactly and nothing overhangs into a
  neighbour town or the Kennebec.
- **Coverage**: **90.2 %** of the town (incl. water) is covered by parcels; the
  balance is the Kennebec River + ponds (AWATER ≈ 3.9 %), road right-of-ways, and a
  few parcels whose boundary was not a clean closed stroke.
- **Geodesic area**: cousub = **86,597,058.8 m² (21,398.6 ac)** on the GRS80
  ellipsoid (Census ALAND 83,328,106 m² + AWATER 3,268,946 m²); all parcel areas are
  measured the same way, never on a flat projection.

## Honest limitations

The maps carry **no embedded ground control**, so absolute positional accuracy rests
on the town-line→cousub fit (median 17 m) plus the exact plot scale; individual
parcel **shape and area are exact-scale and validated** (median ratio 1.005). The
weakest spots are the village fringe, where the same parcel appears on both a coarse
R sheet and a fine U sheet offset by a stitch error — most are de-duplicated, but a
few partial overlaps remain. ~10 % of parcels lack an OCR'd acreage label (small lots
with no printed acreage, or OCR misses). Treat the output as a high-fidelity digitized
approximation for visualization and relative analysis, not a survey-grade cadastre.
