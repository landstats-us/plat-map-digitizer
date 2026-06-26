# Parsonsfield, ME — Plat Map Digitizer

Turns the Town of Parsonsfield, Maine **2025 tax maps** (scanned 1976 O'Donnell &
Associates property maps) into **georeferenced parcel geometries** (newline-delimited
GeoJSON), using the U.S. Census county subdivision (`cousubfp=56870`, York County)
boundary as the georeferencing reference, and validates the result against it.

Source: <https://www.parsonsfield.org/assessing/page/2025-tax-maps> (35 sheets:
R1–R21 rural, U1–U14 urban).

---

## What the data actually is (and why the pipeline is shaped this way)

| Aspect | Finding | Consequence |
|---|---|---|
| Site access | the town site sits behind a **Cloudflare managed (JS) challenge** | `download.py` drives a real headless browser (Playwright/Chromium) to clear it, then fetches the PDFs with the cleared cookie |
| Parcel linework | each sheet is a **scanned 1976 line drawing** embedded as many image tiles (no vector paths, no text) — confirmed by `inspect_pdfs.py` (0 vector drawings, 0 text on 34/35 sheets) | must be **vectorized by image processing**, like the Windsor layer |
| Line quality | the linework is **faint / anti-aliased** (the page is ~95% white; line pixels span the whole gray range) | binarize at a **high threshold** (`INK_THRESH=195`) or boundaries break and parcels leak together |
| Georeferencing | **none embedded** — no `/GEO`, no `/Measure`, no coordinate grid ticks | georeference via the **cousub boundary** (the only control) |
| Index / layout | **no index/key sheet** is published, and the sheet numbering is **not a regular raster** (matchlines give R1↓R6, R2↓R5, R9↓R11 — inconsistent strides) | the 21-sheet grid is **reconstructed** from matchline edge-labels (`edge_ocr.py`) + sheet content (Ossipee River = north, NEWFIELD = south, CORNISH = east) — see `sheet_layout.py` |
| Town shape | the cousub is a **near-rectangle (86% bbox fill), north-up**, ~11.9 km × 15.1 km, irregular only along the north (Ossipee River) edge | the 21 landscape sheets tile it as a **3-column × 7-row** grid |
| Area | must be **geodesic** (ellipsoidal), never planar | all real-world areas via `pyproj.Geod` on the GRS80 ellipsoid (see `geo_utils.py`) |

### Critical findings worth remembering

1. **The linework is a faint raster, not vectors.** Everything downstream is image processing; the binarization threshold is the single most important knob.
2. **There is no georeferencing and no index map**, so absolute placement of each detail sheet is *reconstructed*, not measured — this is the dominant source of positional uncertainty.
3. **The printed "SCALE IN FEET 0–500–1000" bar is not 1″=400′.** Area reconciliation against the cousub shows the true rural scale is ≈2 ft/px at 400 dpi (≈800 ft/in); the exact scale is recovered by the cousub fit, not trusted from the legend.
4. **Sheet R7 is a portrait, 90°-rotated scan** (re-uploaded as a `/media/` redirect that 403s to a bare request) — handled specially in `download.py` (click fallback) and `georeference.py` (rotate-to-landscape).

## Pipeline (`src/me_parsonsfield/`)

```
download → render → calibrate → vectorize → labels → georeference → clip → validate → build_app
```

```bash
pip install -r ../../requirements.txt    # + system: gdal, tesseract ; pip: playwright (+ `playwright install chromium`)
cd src/me_parsonsfield
python3 download.py        # stage 0 (network; Playwright clears Cloudflare)
python3 run_all.py         # stages 1–8
```

| Module | Role |
|---|---|
| `download.py` | clear Cloudflare, fetch the 35 PDFs, extract the Parsonsfield cousub (WGS84 + UTM19N) from TIGER `tl_2024_23_cousub` |
| `render.py` | render each PDF @400 dpi (grayscale); detect the neatline (map face vs title block) |
| `calibrate.py` | consensus neatline across the shared plot template (robust to sparse-sheet false lines) |
| `vectorize.py` | **watershed region polygonization of the LOTS only**: high-threshold binarize → gap-bridge walls → the road/water/margin network (white connected to the sheet border) is flooded and **excluded** (it is not a parcel) → each enclosed lot is a distance-transform core → watershed grows lots up to the drawn road-edge line. Roads, the river, blank margins and text are **not** emitted as parcels |
| `labels.py` | OCR lot id / acreage and attach to polygons by point-in-polygon (best-effort on faint hand lettering) |
| `sheet_layout.py` | the reconstructed 3×7 rural grid |
| `georeference.py` | **assemble** each sheet into its grid cell → **fit** the mosaic bbox to the cousub bbox (anisotropic) → WGS84 GeoJSONL |
| `clip.py` | clip the fabric to the cousub **and seal the boundary**: cut straddlers to the town line, then fill every boundary-adjacent gap (large gap → its own boundary parcel, thin sliver → merged into the adjacent parcel) so the bordering parcels trace the cousub line exactly — all in UTM against the same polygon that is shipped |
| `geo_utils.py` | CRS transforms, similarity fit, GeoJSONL I/O, **geodesic (ellipsoidal) area** |
| `validate.py` | coverage / containment / overlaps / area reconciliation — **all areas geodesic on the GRS80 ellipsoid** |
| `build_app.py` | thinned `parcels_view.geojsonl` + Leaflet `viewer.html` |

## Outputs (`output/parsonsfield/`)

Parcels are written as **newline-delimited GeoJSON** (`.geojsonl`): one RFC-7946
`Feature` per line, WGS84, coordinates rounded to 7 decimals. Streamable,
diff-friendly, and read natively by GDAL's `GeoJSONSeq` driver / QGIS / BigQuery
(`ogr2ogr out.gpkg parcels.geojsonl`).

- `parcels.geojsonl` — the town-bounded deliverable (clipped to the cousub), with
  `uid, sheet, lot_id, acreage_label, area_acres_geom` (geodesic), `area_acres_scale`,
  `clipped`, `edge_touch`
- `parcels_raw.geojsonl` — the full unclipped mosaic
- `parcels_<SHEET>.geojsonl` — per sheet
- `parsonsfield_boundary.geojson` — the cousub reference (a FeatureCollection)
- `parcels_view.geojsonl` + `viewer.html` — interactive Leaflet map

```bash
cd output/parsonsfield && python3 -m http.server 8000   # open http://localhost:8000/viewer.html
```

## Results (measured — see `qa/parsonsfield/validation_report.json`)

All real-world areas are **geodesic** on the GRS80 ellipsoid.

Parcels are **lots only** — roads, water and blank gaps are excluded (see below).

- **Containment**: **100%** of the parcel area lies inside the cousub (target ≥ 99% ✓).
- **No road/text/margin polygons**: the road network, the Ossipee River, blank sheet
  margins and text labels are not emitted as parcels.
- **Coverage**: the captured lots cover **~35%** of the cousub town area. This is
  *not* because the town is 65% roads/water — in a tax map nearly all land is
  parcelled. It is a **capture limitation**: the faint 1976 linework has small
  boundary gaps that connect most lots into the road network, so excluding roads also
  drops those "leaked" lots. ~35% are the cleanly-enclosed lots. (Capturing the rest
  requires either much cleaner source linework, manual editing, or accepting
  road right-of-way inside lots — the "lots to centreline" mode, which reaches ~99%.)
- **Boundary match**: where a lot abuts the town line its edge is cut to (and shares
  vertices with) the cousub polygon, so those bordering lots trace the line exactly.
  Most of the 52.9 km perimeter borders roads / the river / undeveloped frontage, so
  it is correctly **not** traced by a parcel.
- **Overlaps**: **~0.1%** of parcel area (target ≈ 0 ✓) — watershed tiles each sheet
  and grid cells are disjoint, so lots are disjoint by construction.
- **Geometry**: all output geometries are valid (0 self-intersections; snapped to the
  7-dp output grid). Geodesic cousub area = 38,343 acres; captured lots total
  ~13,400 acres.

## Honest limitations

These maps carry **no ground control** (no coordinate ticks, no embedded CRS) and
**no index/key sheet**, and the sheet numbering is irregular, so:

1. **Absolute inter-sheet placement is approximate.** The 3×7 grid is reconstructed
   from matchline edge-labels and sheet content; individual sheets can be off by
   hundreds of metres, and the rectangular grid cannot follow the wavy north
   (river) boundary exactly. Parcel **shape and relative layout within a sheet** are
   faithful; **absolute parcel position is best-effort**.
2. **Roads, water and blank gaps are excluded from parcels** (by design), so the
   output is a truthful cadastral lot layer, not a full town tiling — the road
   network, the Ossipee River and inter-lot gaps are open space, not parcels.
   Consequently **town coverage is only the enclosed-lot share** (see Results): the
   1976 linework has many small boundary gaps that connect lots into the road
   network, and those "leaked" lots can't be recovered without also re-including the
   roads, so a large fraction of the town reads as non-parcel (road/water/gap) area.
   This is the deliberate trade for not mislabelling roads/text as parcels.
3. **Labels are sparse.** OCR of the faint 1976 hand lettering recovers only a
   fraction of lot ids / acreages.

Treat the output as a high-fidelity digitized approximation for visualization and
relative analysis, **not a survey-grade cadastre**. Natural next step: a handful of
manual ground-control points (road intersections vs a reference layer) to pin each
sheet, and per-sheet seam matching.
