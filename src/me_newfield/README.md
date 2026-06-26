# Newfield, ME — Plat Map Digitizer

Turns the Town of Newfield, Maine **tax maps** (scanned/plotted PDFs) into
**georeferenced parcel geometries** (newline-delimited GeoJSON), using the U.S.
Census county subdivision (`cousubfp=48750`, Newfield town, York County) boundary
as the georeferencing reference, and validates the result against the information
printed on the plats. All real-world areas are measured **geodesically on the
GRS80 ellipsoid**, never a flat projection.

Source: <https://newfieldme.org/tax_maps.php> (65 PDFs: Maps 1–63 + Index + Overview).

---

## What the data actually is (and why the pipeline is shaped this way)

The PDFs are **raster scans** of the John E. O'Donnell & Associates (Auburn ME,
**1977**) photogrammetric property maps — the same surveyor lineage as the Windsor
(1976) and Pittston (1975) layers in this repo, but unlike Pittston's modern vector
GIS PDFs these are images. Inspection of all 65 (uniform):

| Aspect | Finding | Consequence |
|---|---|---|
| Page content | a single **1584×2448 RGB image** per page (no vector paths, no text, no `/Measure`, no `/GEO`); page 1224×792 pt, `/Rotate 270` | parcels must be **vectorized by image processing** (like me_windsor) |
| Effective resolution | the embedded image is ≈**144 dpi** for this 17×11 in page (a "compressed" web edition) | linework is coarse; small lots are marginal |
| Scale | every sheet's printed **"SCALE IN FEET 0-200-400"** bar measures **269 ± 2 px** ⇒ **ft/px = 1.487** at 300 dpi, identical on all 63 sheets | one shared scale; the original paper scale (1"=200', per the Index legend) was photo-reduced into the page |
| Orientation | all sheets are windows of one compilation, so they share orientation; the compilation is rotated **≈7.2°** from UTM grid north (recovered from the Index fit) | sheet assembly = pure translation + one global rotation |
| Layout | 63 numbered detail sheets tile the town in an **irregular** arrangement shown on the **Index** sheet (cols A–F, rows 1–5); numbering is not spatial | per-sheet placement comes from the Index |
| Georeferencing | **none embedded**; the only town-wide control is the Index/Overview town silhouette | fit that silhouette to the **Census cousub** |
| Area | must be **geodesic** (ellipsoidal); UTM planar understates the town by ~19,000 m² | all real-world areas via `pyproj.Geod` on GRS80 |

### Critical findings worth remembering

1. **Raster, not vectors.** Every page is one flat RGB image — `get_drawings()` returns nothing. Everything is image processing (the Pittston vector path does not apply here).
2. **The scale bar is the only scale source.** No `/Measure` dict (Windsor) or vector geometry (Pittston). The drawn bar (269 px = 400 ft) gives ft/px = 1.487 — uniform across all 63 sheets, so they share scale *and* orientation.
3. **The Index is the layout key.** It's the one artifact showing the whole town *and* where each sheet sits. Its town silhouette fits the cousub (RMS ≈ 86 m, rotation ≈ 7.2°); each sheet's ground centre is read from its printed number on the Index.
4. **OCR of the Index sheet numbers is unreliable** on this compressed scan (too much competing street-index text), so the sheet-centre table (`index.SHEET_CENTERS_FRAC`) is a **reviewed lookup**, verified with `python3 index.py overlay`.
5. **Measure area on the ellipsoid.** Cousub geodesic area = **86,597,222 m² (21,398.6 ac)** — matches TIGER ALAND+AWATER (86,597,215 m²) to 7 m²; UTM planar = 86,578,258 m² (≈19,000 m² low).
6. **A town parcel layer must be clipped to the municipal boundary** — every sheet draws past the town line into Parsonsfield / Limerick / Waterboro / Shapleigh / Acton / Wakefield NH for matchline context; those are not Newfield parcels.

## Pipeline (`src/me_newfield/`)

```
download → render → calibrate → index → vectorize → ocr → georeference → clip → validate → build_app → qa_overlay
```

```bash
pip install -r ../../requirements.txt     # + system: gdal, poppler, tesseract
cd src/me_newfield
python3 download.py                        # stage 0 (network): 65 PDFs + TIGER cousub
python3 run_all.py                         # stages 1–9
```

| Module | Role |
|---|---|
| `download.py` | fetch the 65 PDFs (Revize CDN, follows 302) + extract Newfield cousub (48750) → WGS84 + UTM19N |
| `render.py` | render each page @300 dpi; detect the map-face **neatline** (consensus across sheets, excludes the bottom title strip) |
| `calibrate.py` | measure the **scale bar** per sheet → ft/px |
| `index.py` | fit the **Index town silhouette → cousub** (trimmed similarity ICP) ⇒ rotation/scale/offset; place each sheet's ground centre from its Index number |
| `vectorize.py` | **watershed tiling**: seal gaps → distance-transform cores over the whole background → `cv2.watershed`, keeping basins that are real lots. Large rural parcels can't leak away (region-polygonization that "drops the largest background = road" lost them → ~44% coverage; watershed → ~95%). RETR_CCOMP holes keep nested parcels disjoint. **Road corridors / casing strips and slivers are rejected** (a basin that is a thin ribbon — narrow inscribed radius + low compactness — is not a lot); the dropped land is re-absorbed into the flanking lots by the gap-fill, so roads become part of adjacent lots, never standalone parcels. Label text stays inside its parcel (ink islands in the white region) so it never forms a parcel. |
| `ocr.py` | OCR lot-number + acreage labels baked in the raster (acreage drives area reconciliation) |
| `georeference.py` | place every sheet (Index centre + shared rotation + per-sheet scale) → UTM; clip each sheet to its **Voronoi cell** (exclusive footprint → no cross-sheet overlap); make each sheet internally disjoint (subtract nested parcels → clean holes); **gap-fill** (grow parcels by nearest-parcel assignment so the fabric covers the whole town); attach labels; → WGS84 GeoJSONL |
| `clip.py` | clip the fabric to the cousub (drop neighbour-town content, clip straddlers) → boundary parcels match the town line exactly, 100% in-town |
| `validate.py` | area reconciliation, overlaps, containment, coverage — **all areas geodesic on GRS80** |
| `build_app.py` | thinned `parcels_view.geojsonl` + Leaflet `viewer.html` |
| `geo_utils.py` | CRS transforms; geodesic area; similarity/ICP fit; GeoJSONL IO |

## Outputs (`output/newfield/`)

Parcels are **newline-delimited GeoJSON** (`.geojsonl`): one RFC-7946 `Feature` per
line, coords rounded to 7 dp (~1 cm). Streamable, diff-friendly, read natively by
GDAL's `GeoJSONSeq` driver / QGIS / BigQuery (`ogr2ogr out.gpkg parcels.geojsonl`).

- `parcels.geojsonl` — **2,094 town-bounded parcels** (clipped to cousub), WGS84, with
  `lot_id`, `acreage_label`, `area_acres_geom` (geodesic, placed/clipped),
  `area_acres_scale` (map-scale, full parcel), `area_acres_full`, `sheet`, `clipped`, `edge_touch`
- `parcels_unclipped.geojsonl` — the disjoint full-town fabric before the boundary clip
- `parcels_Map_<N>.geojsonl` — per-sheet
- `area_reconciliation.csv` — digitized vs labeled acreage, per labeled parcel
- `viewer.html` + `parcels_view.geojsonl` — interactive Leaflet map
- `newfield_boundary.geojson` — the cousub reference (a FeatureCollection)

```bash
cd output/newfield && python3 -m http.server 8000   # open http://localhost:8000/viewer.html
```

## Results (measured, see `qa/newfield/validation_report.json`)

- **Global georeference fit** of the Index town silhouette to the cousub: **RMS ≈ 86 m**
  over a 13.4 km-wide town (~0.6%); compilation rotated **≈7.2°** from UTM grid north.
- **No overlaps**: the fabric is **disjoint** — watershed basins partition each sheet, each sheet is
  clipped to its exclusive Voronoi cell, and within-sheet nesting is resolved into clean holes — so
  **0 overlapping pairs** (0 m² total, both bars in `validation_report.json`).
- **Containment**: **99.99%** of digitized parcel area lies inside the cousub; boundary parcels are
  clipped to the cousub line so they **match the town boundary exactly**.
- **Town coverage**: **≈94.9%** of the town land area — watershed tiling + gap-fill grow parcels to
  cover essentially the whole town (the remainder is the ~3 m carved seams between parcels + edge
  rounding).
- **Area reconciliation** (digitized map-scale area vs labeled acreage, n≈272): **median ratio 0.94**,
  **median abs. error ≈13%**, **~58% within ±25%**. Independent of georeferencing; validates
  vectorization + scale. Caveat: watershed parcels tile to road centrelines, so some areas run high.
- **Geodesic area**: cousub = **86,597,222 m² (21,398.6 ac)**, matching TIGER to 7 m².

## Honest limitations

The maps carry **no ground control** (no coordinate ticks, no embedded CRS) and are a
**low-resolution (~144 dpi) compressed** edition, so **absolute positional accuracy of individual
parcels is approximate**: the global fit to cousub and the exact scale-bar scale are solid, but
per-sheet placement is anchored at the Index sheet-number centres (≈hundreds of feet), so seams can
be off. Because the watershed tiles each sheet to road centrelines and the gap-fill grows parcels to
cover the town, **individual parcel boundaries follow the drawn lot lines but absorb adjacent road
corridors / unmapped strips**, so a parcel's footprint and area can run larger than the surveyed lot.
Treat the output as a high-fidelity digitized **approximation** for visualization and relative
analysis, not a survey-grade cadastre. Natural next steps: manual ground-control points per sheet and
overlap-based seam stitching to tighten absolute placement.
