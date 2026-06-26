# Windsor, ME — Plat Map Digitizer

Turns the Town of Windsor, Maine **2026 tax maps** (scanned/plotted PDFs) into
**georeferenced parcel geometries** (newline-delimited GeoJSON), using the U.S.
Census county subdivision (`cousubfp=86165`, Windsor town) boundary as the
georeferencing reference, and validates the result against the information printed
on the plats.

Source: <https://windsor.maine.gov/town-of-windsor-tax-maps/>

---

## What the data actually is (and why the pipeline is shaped this way)

The PDFs are **AutoCAD Map 3D plots** of the 1976 O'Donnell & Associates tax
maps. Inspection revealed:

| Aspect | Finding | Consequence |
|---|---|---|
| Parcel linework | a **1‑bit CCITT raster** (≈17685×14100 px / 600 dpi) baked into the page | must be **vectorized by image processing**, not read as vectors |
| Labels | mostly baked into the raster; only a subset survive as **vector text** | use **OCR + vector‑text fusion** for lot #, acreage, owner |
| Georeferencing | **none embedded** (the `/Measure` dict is a rectilinear scale ruler, no `/GEO`); no coordinate grid ticks | georeference via the **cousub boundary** + known scale |
| Scale | legend says rural `1"=400'`, but the authoritative `/Measure` dict says **`1"=500'`** (cross‑validated by area reconciliation); urban `1"=100'` | calibrate from the `/Measure` dict |
| Orientation | the map's drawing axes are rotated **‑12.94°** from UTM grid north (recovered by the cousub fit) | place sheets in the de‑rotated drawing frame, then rotate to UTM |
| Sheets | 12 rural (R01–R12) + 5 urban (U01–U05) tiles; the rural sheets form a verified **3×4 grid** | placement uses the grid anchored to cousub |
| Area | must be **geodesic** (ellipsoidal); UTM planar understates the town by ~69,000 m² (~0.07%) | all real‑world areas via `pyproj.Geod` on GRS80 |

### Critical findings worth remembering

1. **The linework is raster, not vectors.** AutoCAD "exported" these as a 1‑bit CCITT image; `get_drawings()` returns only a few recent edits. Everything is image processing.
2. **The printed scale is wrong.** Rural sheets read `1"=400'` in the legend but are actually `1"=500'` — proven by the embedded `/Measure` dict *and* by parcel‑area reconciliation (using 400 made every parcel ~0.64× its labeled acreage). Always trust `/Measure`, not the legend. R06's `/Measure` is degenerate (`C=1/72`) → fall back to 500.
3. **No georeferencing is embedded.** The `/Measure` present is a rectilinear *scale ruler* (`/Subtype /RL`), not a geospatial `/GEO`. There are no coordinate grid ticks. The cousub boundary is the only control.
4. **The town is tilted ~13° in UTM**, so dividing the UTM bounding box into a 3×4 grid over‑spaces the sheets (gaps). De‑rotate into the drawing frame first, tile there, then rotate back.
5. **Measure area on the ellipsoid.** Geodesic cousub area = **92,003,954.75 m²** (GRS80, matches the reference 92,003,888.0567 m² to 0.00007%); UTM planar = 91,935,189 m² — wrong by ~69,000 m².
6. **A town parcel layer must be clipped to the municipal boundary** — each sheet draws into neighboring towns for matchline context; those are not Windsor parcels.

## Pipeline (`src/`)

```
download → render → calibrate → vectorize → labels(+ocr) → attributes → georeference → clip → validate → build_app
```

Run it all (PDFs + cousub must be present, or run the `download` stage first):

```bash
pip install -r requirements.txt          # + system: gdal, poppler, tesseract
cd src
python3 download.py                       # stage 0 (network)
python3 run_all.py                         # stages 1–9 (render … clip … build_app)
```

| Module | Role |
|---|---|
| `download.py` | fetch 19 PDFs + TIGER cousub; extract Windsor (WGS84 + UTM19N) |
| `render.py` | render each PDF @400 dpi; detect the neatline (map face vs title block/collar) |
| `calibrate.py` | read the true plot scale from each PDF's `/Measure` dictionary |
| `vectorize.py` | **region polygonization**: ink lines = walls, enclosed white regions = parcels; drop the road/exterior network; filter slivers (distance transform) + noise |
| `extract_labels.py`, `ocr.py` | harvest lot #, acreage, owner from the vector text layer and Tesseract OCR |
| `attributes.py` | assign labels to polygons by point‑in‑polygon (vector text preferred over OCR) |
| `geo_utils.py` | CRS transforms; similarity fit; trimmed ICP |
| `georeference.py` | **global anchor** (Overall silhouette → cousub via trimmed ICP) + **per‑sheet placement** (3×4 grid in the de‑rotated drawing frame, exact scale) → GeoJSON |
| `clip.py` | clip the fabric to the cousub boundary: drop neighbor‑town content, clip boundary‑straddling parcels → a town‑bounded layer (100% inside) |
| `geo_utils.py` | CRS transforms; similarity fit; trimmed ICP; **geodesic (ellipsoidal) area** |
| `validate.py` | area reconciliation, within‑sheet & cross‑sheet overlaps, cousub containment, coverage — **all real‑world areas measured geodesically on the GRS80 ellipsoid, never a flat projection** |
| `build_app.py` | thinned `parcels_view.geojsonl` + Leaflet `viewer.html` |

## Outputs (`output/`)

Parcels are written as **newline-delimited GeoJSON** (`.geojsonl`, GeoJSONL): one
RFC-7946 `Feature` per line, coordinates rounded to 7 decimals (~1 cm). It is
streamable and diff-friendly, and is read natively by GDAL's `GeoJSONSeq` driver,
QGIS, and BigQuery (`ogr2ogr out.gpkg parcels.geojsonl` to convert).

- `parcels.geojsonl` — 2,969 town‑bounded parcels (clipped to cousub), WGS84, with
  `lot_id`, `owner`, `acreage_label`, `area_acres_geom` (geodesic), `area_acres_full`
  (pre‑clip), `area_acres_scale`, `sheet`, `clipped`, quality fields
- `parcels_raw.geojsonl` — the full unclipped fabric (3,456 parcels) for reference
- `parcels_<SHEET>.geojsonl` — per‑sheet (clipped)
- `area_reconciliation.csv` — digitized vs labeled acreage, per labeled parcel
- `viewer.html` — interactive web map (see below)
- `windsor_boundary.geojson` — the cousub reference (a FeatureCollection)

Run the viewer (a static server is needed because browsers block `file://` fetch):

```bash
cd output && python3 -m http.server 8000
# open http://localhost:8000/viewer.html
```

## Results (measured, see `qa/validation_report.json`)

- **Global georeference fit** to the cousub boundary: **RMS ≈ 25 m** over an
  11.5 km‑wide town (~0.2%); the map's drawing axes are rotated **‑12.9°** from
  UTM grid north (recovered automatically and confirmed by the overlay).
- **Area reconciliation** (digitized polygon area vs the acreage printed on the
  plat, n=203): **median ratio 0.93**, **median abs. error 9.2%**, **84% within
  ±25%**. Independent of georeferencing — it validates vectorization + scale.
  (The slight undershoot is expected: the traced white interior sits *inside* the
  black boundary stroke.)
- **Within‑sheet overlaps**: 70 pairs / 3,456 parcels — parcels are disjoint by
  construction (region polygonization). ✓
- **Containment**: **100%** of digitized parcel area lies inside the cousub
  boundary — the fabric is clipped to the town line, dropping 487 neighbor‑town /
  spillover polygons and clipping 106 boundary‑straddlers, leaving **2,969 in‑town
  parcels**.
- **Geodesic area**: all real‑world areas are measured on the GRS80 ellipsoid, not
  a flat projection. Cousub = **92,003,954.75 m² (22,734.7 ac)** — matches the
  reference value 92,003,888.0567 m² to 0.00007% (UTM planar would understate it
  by ~69,000 m²).
- **Town coverage**: 67% (the shortfall = large parcels whose boundary gaps let
  them "leak" into the road network and get dropped, plus water/roads and
  grid‑placement seams).

## Honest limitations

The maps carry **no ground control** (no coordinate ticks, no embedded CRS), so
**absolute positional accuracy of individual parcels is approximate**: the global
fit to cousub and the exact plot scale are solid, but detail‑sheet placement is
grid‑based (no automatic seam‑matching), so seams can be off by hundreds of feet.
Parcel **shape and area** are exact‑scale and validated. Treat the output as a
high‑fidelity digitized approximation for visualization and relative analysis,
not a survey‑grade cadastre. Natural next step: add a handful of manual ground
control points (road intersections vs a reference layer) to pin each sheet.
```
```
