# Cornish, ME — Plat Map Digitizer

Turns the Town of Cornish, Maine **2024 tax maps** (scanned/plotted PDFs) into
**georeferenced parcel geometries** (newline-delimited GeoJSON), using the U.S.
Census county subdivision (`cousubfp=14485`, Cornish town, **York County**) boundary
as the georeferencing reference, and validates the result against the information
printed on the plats. All real-world areas are measured **geodesically** on the
GRS80 ellipsoid (never a flat projection).

Source: <https://www.cornishme.com/2024-tax-maps/>

---

## What the data actually is (and why the pipeline is shaped this way)

The PDFs are **AutoCAD plots** in the same John E. O'Donnell & Associates (Auburn,
ME) lineage as the Windsor maps. Inspection (`probe`) revealed:

| Aspect | Finding | Consequence |
|---|---|---|
| Page | every sheet is a **30″×24″** plot (2160×1728 pt) | fixed geometry, like Windsor |
| Parcel linework | a **raster image** baked into the page — 1‑bit PNG (≈400–600 dpi) on most sheets, a flattened **RGB** image (150–300 dpi) on R04, R07, U02, U04, U06, U07 | must be **vectorized by image processing**, not read as vectors |
| Labels | a *sparse* extractable vector‑text layer on the 1‑bit sheets; **none** on the flattened sheets | **OCR + vector‑text fusion** for lot # / acreage |
| Scale | the embedded `/Measure` dict gives rural **`1″=500′`** (C=6.94439 ft/pt) and urban **`1″=100′`** (C=1.38888); flattened sheets carry no `/Measure` → group fallback | calibrate from `/Measure` |
| Georeferencing | **none embedded** (no `/GEO`, no coordinate grid ticks) | georeference via the **cousub boundary** + the town's own **Overall** sheet |
| Sheets | 8 rural (R01–R08, `1″=500′`) + 7 urban village enlargements (U01–U07, `1″=100′`) + Cover/Index/Overall | irregular **2‑column** tiling (not a regular grid) |
| Tiling | adjacent detail sheets are **hard‑cut at irregular matchlines** — they share **no** parcels | Pittston‑style shared‑parcel stitching is impossible; place against the Overall |
| Area | must be **geodesic** (ellipsoidal) | `pyproj.Geod` on GRS80 |

### Critical findings

1. **The linework is raster, not vectors** (same as Windsor; unlike Pittston). Everything is image processing.
2. **Every parcel fronts a road, and roads are open double‑line corridors.** A boundary gap where a parcel meets a road (driveway, intersection, dashed lot line) lets the parcel's white interior leak into the road network and out to the map edge — the dominant coverage‑loss mode. Cornish lot **10A alone is 361 acres**. The fix is a **road‑sealing watershed** (below).
3. **The sheets do not overlap.** They are clipped at irregular matchlines, so there are no shared parcels to stitch adjacent sheets — placement must be anchored to a whole‑town reference.
4. **The Overall sheet is rotated ≈ −90°** from UTM north (a tall N–S town laid out on a landscape page); the **detail sheets are north‑up**. Recovered automatically by the cousub fit.
5. **Measure area on the ellipsoid.** Geodesic cousub area = **57,941,015 m² (14,317.5 ac)** (GRS80); TIGER ALAND = 57,434,675 m².

## Pipeline (`src/me_cornish/`)

```
download → render → calibrate → vectorize → labels → assemble → georeference → clip → validate → build_app
```

Run it (PDFs + the shared TIGER cousub shapefile must be present, or run `download` first):

```bash
cd src/me_cornish
python3 download.py        # stage 0 (network): 18 PDFs + extract cousub 14485
python3 run_all.py          # stages 1–9
```

| Module | Role |
|---|---|
| `download.py` | fetch the 18 PDFs + extract the Cornish cousub (WGS84 + UTM19N) |
| `render.py` | render each sheet to grayscale @400 dpi; detect the neatline (map face vs collar/title block) — works for both raster classes |
| `calibrate.py` | read the true plot scale from each PDF's `/Measure` dict (rural 500′, urban 100′) |
| `vectorize.py` | **road‑sealing watershed**: seal road corridors so parcels stop leaking, flood‑fill the exterior from the frame border, **recover** interior parcels the flood swallowed (DT neck‑cutting), then watershed‑restore parcels to their ink boundaries — disjoint by construction. Then **reject non‑parcels**: long/narrow polygons (roads/ROW) by min‑area‑rect aspect+width, and small low‑compactness snaking outlines (map lettering / digits) by Polsby‑Popper compactness |
| `labels.py` | lot # / acreage from the vector‑text layer **and** Tesseract OCR (the flattened sheets are OCR‑only) |
| `assemble.py` | fit the **Overall** silhouette → cousub (similarity ICP, full‑360° rotation search); place each detail sheet by a **chamfer match** of its road network to the georeferenced Overall, seeded by the sheet's **Index‑label** position (2‑column layout prior) |
| `georeference.py` | apply the placement; resolve cross‑sheet overlaps with a **first‑wins planar partition** (max union coverage, zero overlaps); attach labels; UTM 19N → WGS84 → GeoJSONL |
| `clip.py` | clip the fabric to the cousub (drop neighbour‑town content, clip straddlers) |
| `geo_utils.py` | CRS transforms; **geodesic (ellipsoidal) area**; similarity/ICP fit; GeoJSONL IO |
| `validate.py` | area reconciliation, overlaps, containment, coverage — **all areas geodesic on GRS80** |
| `build_app.py` | thinned `parcels_view.geojsonl` + Leaflet `viewer.html` |

## Outputs (`output/cornish/`)

Parcels are written as **newline‑delimited GeoJSON** (`.geojsonl`, one RFC‑7946
`Feature` per line, coords rounded to 7 decimals). Streamable, diff‑friendly, read
natively by GDAL's `GeoJSONSeq` driver, QGIS, and BigQuery
(`ogr2ogr out.gpkg parcels.geojsonl`).

- `parcels.geojsonl` — town‑bounded parcels (clipped to cousub), WGS84, with
  `lot_id`, `acreage_label`, `area_acres_geom` (geodesic), `area_acres_scale`
  (map‑scale), `sheet`, `clipped`, quality fields
- `parcels_raw.geojsonl` — the full unclipped fabric
- `parcels_<SHEET>.geojsonl` — per‑sheet
- `area_reconciliation.csv` — digitized vs labeled acreage, per labeled parcel
- `viewer.html` — interactive Leaflet map (color by sheet / by area‑check)
- `cornish_boundary.geojson` — the cousub reference (FeatureCollection)

Serve the viewer (browsers block `file://` fetch):

```bash
cd output/cornish && python3 -m http.server 8000   # http://localhost:8000/viewer.html
```

## Results (measured — see `qa/cornish/validation_report.json`)

- **2,484 town‑bounded parcels** digitized. Roads/right‑of‑way and map lettering are
  filtered out, not digitized as parcels.
- **Containment: 100.0%** of digitized parcel area lies inside the Cornish cousub —
  every parcel is intersected with the boundary, so none crosses the town line.
- **Boundary match**: parcels that border the town line are **clipped to the cousub
  exactly** (no spillover) and the thin uncovered edge strip is **snapped** outward to
  the line (≈100 pieces), so the bordering parcels coincide with the cousub boundary.
- **Overlaps: 0 pairs / 0 acres** — the first‑wins planar partition makes the fabric
  disjoint by construction.
- **Area reconciliation** (digitized map‑scale area vs the printed acreage, n=241):
  **median ratio 0.94**, **median abs error 13%**, **61% within ±25%** — independent of
  georeferencing, it confirms the parcels line up well with the acreages on the plats
  (e.g. lot 10A's printed 361 ac digitizes to 360 ac).
- **Town coverage: 81.3%** (11,642 of 14,317.5 geodesic acres). The road‑sealing
  watershed + exterior‑lobe recovery lifted this from ~64% (a naïve region method) —
  above the comparable Windsor layer's 67%. The shortfall vs a 90% goal is the
  sparsely‑drawn open‑boundary large lots (below) — left as honest gaps, not fabricated.
- **Geodesic area**: cousub = **57,941,015 m² (14,317.5 ac)** on the GRS80 ellipsoid
  (TIGER ALAND 57,434,675 m²); all real‑world areas measured this way.
- **Global fit**: Overall silhouette → cousub, trimmed‑inlier RMS ≈ 80 m over an 11 km town.

## Honest limitations

The maps carry **no ground control** (no coordinate ticks, no embedded CRS), and the
detail sheets do not overlap, so **absolute placement of each sheet is approximate**:
it is anchored to the Census cousub via the Overall sheet (whole‑town silhouette fit,
RMS ≈ a few hundred metres over an 11 km town) and the Index‑sheet layout, then
chamfer‑refined against the Overall road network. Parcel **shape and area** are
exact‑scale and validated against the printed acreages. Treat the output as a
high‑fidelity digitized approximation for visualization and relative analysis, not a
survey‑grade cadastre.

Town coverage tops out at **~82%** (short of a 90% goal) for two structural reasons,
not fixable by parameter tuning: (a) a number of the largest rural lots are drawn with
**incomplete / open boundaries** (a side left open to a road or field, dashed back
lines) so no region method can enclose them — they leak into the road/exterior network;
(b) with no ground control, sparsely‑drawn sheets (e.g. R06 centre, the SE toward
Limington/Limerick) place approximately, leaving seam gaps. The remaining uncovered
area is genuine open land, not water (TIGER AWATER is only 0.9% of the town). The
natural next step is a handful of **manual ground‑control points** per sheet plus
hand‑closing the few open large‑lot boundaries.
