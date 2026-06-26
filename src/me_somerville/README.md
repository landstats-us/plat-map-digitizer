# Somerville, ME — Plat Map Digitizer

Turns the Town of Somerville, Maine **2024 "Property Maps"** (vector PDFs) into
**georeferenced parcel geometries** (newline-delimited GeoJSON), using the U.S.
Census county subdivision (`cousubfp=69645`, Somerville town, Lincoln County) as the
georeferencing reference, and validates the result.

Source: <https://www.somervillemaine.org/home/services/addressing-officer-tax-assessment>
— 16 map sheets + an index, hosted on Google Drive, made by **Northern Geomantics,
Inc.** (Bradford NH), April 2024.

---

## What the data is (and how it differs from the Pittston maps)

Somerville's sheets are vector PDFs, but the parcel representation is different from
Pittston's, so the extractor is different:

| Aspect | Finding | Consequence |
|---|---|---|
| Parcel linework | a shared-edge **boundary line NETWORK** (not per-parcel closed strokes); parcels are the **faces** of that network | **polygonize** the network and keep the faces |
| Which faces are parcels | each parcel carries a vector **lot-number label**; roads/water faces do not | keep faces that contain a lot label (and tag it) |
| Labels | Somerville PDFs **do carry extractable vector text** (lot numbers ~10 pt) | no OCR needed |
| Scale | printed per sheet: **Maps 1–10 = 1″=400′**, inset **Maps 11–16 = 1″=100′** | per-sheet scale (insets detail dense/lakefront areas inside Map 5) |
| Cross-sheet ties | neighbours are shown as blank **"Adjacent Maps"** shading — **sheets do NOT share parcels** | the Pittston shared-parcel stitch does **not** apply |
| Layout control | no coordinate grid/ticks; the **Index** carries a vector "Map N" label at each sheet's box centre | place sheets from the **Index label positions** |
| Town line | a heavy line (`width>1.5`, gray `0.2`) on perimeter sheets | the only georeferencing control → fit to the cousub |
| Area | **geodesic** (GRS80 ellipsoid) | `pyproj.Geod`, never planar |

### Key findings

1. **Parcels are faces of a line network.** Boundary segments are gathered (parcel,
   ROW, shoreline, town line) and snapped to a sub-pixel grid (`set_precision`,
   0.75 pt) to close tiny gaps, then `polygonize`d. **Fill-region rings (water,
   wetland, "Adjacent Maps" shading) are added as closing edges** so lakefront lots,
   whose lake side is the shoreline rather than a parcel stroke, close into faces.
2. **Hatch vs boundary.** The dominant short strokes (median 2–5 pt) are wetland /
   adjacent stipple, not boundaries — but they don't break polygonization, so the
   network is taken whole and only **lot-labelled faces** are kept as parcels.
3. **The sheets don't overlap in content**, so they can't be stitched by shared
   parcels (as Pittston was). They are placed by the **Index**: the vector "Map N"
   label at each box centre gives the sheet's relative world centre; one global
   "feet-per-index-point" scale is solved so the assembled town line best matches the
   cousub shape.
4. **Insets 11–16 (1″=100′) detail areas inside Map 5** and so overlap it; those
   duplicate copies are de-duplicated by polygon overlap.

## Pipeline (`src/me_somerville/`)

```
download → extract → assemble → georeference → validate → build_app
```

```bash
pip install -r ../../requirements.txt          # + system: gdal, poppler
cd src/me_somerville
python3 download.py        # stage 0 (network): 16 PDFs + index + cousub 69645
python3 run_all.py         # stages 1-5
```

| Module | Role |
|---|---|
| `config.py` | paths, sheet lists, per-sheet scales, vector palette, Census FIPS, CRS |
| `download.py` | fetch the Google-Drive PDFs + extract the Somerville cousub |
| `extract.py` | polygonize the boundary network (gap-snapped, fill-rings closed), keep lot-labelled faces, town line, water; vector lot labels |
| `assemble.py` | place sheets from the Index "Map N" label centres; solve the index→feet scale against the cousub |
| `georeference.py` | trimmed-ICP town-line→cousub fit, greedy coverage dedup (inset↔main), **clip to cousub boundary**, → WGS84 GeoJSONL |
| `geo_utils.py` | CRS transforms, **geodesic area**, similarity/ICP, GeoJSONL IO |
| `validate.py` | overlaps, containment, coverage (geodesic) |
| `build_app.py` | Leaflet `viewer.html` + thinned `parcels_view.geojsonl` + boundary |
| `qa_overlay.py` | render a sheet with extracted parcels overlaid (extraction QA) |

## Outputs (`output/somerville/`)

- `parcels.geojsonl` — **407 unique parcels** (clipped to the town boundary), WGS84,
  with `lot_id`, `area_acres_geom` (geodesic, clipped), `area_acres_scale`,
  `area_acres_full` (pre-clip), `sheet` (home), `origin`, `clipped`, `n_sheets`
- `parcels_<SHEET>.geojsonl` — per home sheet
- `viewer.html` + `somerville_boundary.geojson`

```bash
cd output/somerville && python3 -m http.server 8000   # → http://localhost:8000/viewer.html
```

## Results (measured — see `qa/somerville/validation_report.json`)

- **Per-sheet extraction is strong**: nearly every lot-labelled parcel is recovered
  as a clean polygon (e.g. Map 3: 77 parcels; the lakefront strips on the inset
  sheets close correctly against the shoreline).
- **Georeference**: town-line→cousub median **≈143 m**, rotation ≈ −0.7° off UTM grid
  north. This is coarser than Pittston (17 m) **by the nature of the source data** —
  see the limitation below.
- **407 unique parcels**; **containment 100 %** — the fabric is **clipped to the
  cousub boundary**, so boundary parcels follow the town line exactly; **coverage
  ≈70 %** of the town area (seam gaps from the approximate index placement).
- **Overlaps**: 37 pairs / ~84 acres — thin inset↔main seam slivers (greedy coverage
  de-duplication removes the substantial duplicates).
- **No area reconciliation**: these plats print **no acreage** on parcels, so there is
  no labeled area to reconcile against (Pittston printed acreage; Somerville does not).
- **Geodesic area**: cousub = **59,079,208 m² (14,599 ac)** (Census ALAND 56,817,709
  + AWATER 2,261,495); all parcel areas measured on the GRS80 ellipsoid.

## Honest limitations

Somerville's source data is **fundamentally weaker for georeferencing than Pittston's**:
the sheets share no parcels (neighbours are blank "Adjacent Maps" shading), there is
no coordinate grid, and the index is a raster image with only vector label points. So
sheets are placed by their Index label centres at one global scale — accurate to
roughly a map-sheet fraction, which leaves **visible seam gaps/overlaps (~70 %
coverage)** and a **~143 m** boundary fit. Individual parcel **shape and size are
exact-scale** (read straight from the vectors at the printed 1″=400′ / 1″=100′), and
the per-sheet topology is clean. Treat the output as a digitized approximation for
visualization and relative analysis, not a survey-grade cadastre. The clear path to
improvement is per-sheet ground control (e.g. align each perimeter sheet's town line,
or a few road-intersection GCPs, to a reference layer).
