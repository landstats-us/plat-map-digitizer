# Livermore, ME — Plat-Map Digitizer

Digitizes the **Town of Livermore, Maine** (Androscoggin County) 2025 tax maps into
georeferenced, newline-delimited GeoJSON parcel geometries, anchored to the U.S. Census
county-subdivision boundary (**cousubfp = 40665**, GEOID 2300140665) and validated for
no-overlap, containment, coverage, area and edge-tiling.

> Sibling layer to `me_windsor` / `me_cornish` / `me_newfield` etc. in the same repo;
> all data/output/QA is namespaced under `data/livermore`, `output/livermore`,
> `qa/livermore`. Not to be confused with the separate **Livermore Falls** (cousubfp 40770).

## Data sources
- **Tax maps**: https://jeodonnell.com/cama/livermore/ — 45 PDFs by John E. O'Donnell &
  Associates (Auburn, ME), 2025, hosted on `jeo-cama-files.s3.amazonaws.com/livermore/`:
  `Cover`, `Index`, `Overall`, `R01..R14` (rural, **1in = 500ft**), `U01..U28` (urban
  village blow-ups, **1in = 100ft**). 30×24 in pages.
  - The parcel **linework is a baked raster** (1-bit CCITT @~600 dpi on most sheets, a
    flattened RGB image @150 dpi on some) — *not* extractable vector paths. So parcels
    are recovered by image processing + OCR (the Windsor/Cornish/Newfield raster path).
  - Scale is read from each sheet's embedded PDF `/Measure` dict (rural C≈6.944 → 500
    ft/in; urban C≈1.389 → 100 ft/in); flattened sheets fall back to the group scale.
- **Boundary / water**: Census TIGER 2024 `tl_2024_23_cousub` (Livermore = 40665) and
  `tl_2024_23001_areawater` (Androscoggin County, clipped to the cousub). Cousub geodesic
  area = **25,212.6 ac** (land 24,076.9 ac; in-town water 1,135.7 ac ≈ 4.5%, mostly the
  Androscoggin River on the east + Round/Long/Brettuns Ponds).

## Pipeline (`run_all.py`)
| stage | module | what it does |
|---|---|---|
| 0 | `download.py` | fetch the 45 PDFs; extract cousub (40665) + in-town water |
| 1 | `render.py` | rasterize each sheet to grayscale @300 dpi; detect the neatline frame |
| 2 | `calibrate.py` | read the true plot scale from each `/Measure` dict |
| 3 | `vectorize.py` | **lots-to-centreline watershed** → parcel polygons (rings + holes) |
| 4 | `labels.py` | lot id / acreage from the vector-text layer + Tesseract OCR |
| 5 | `assemble.py` | place the 14 rural sheets: Index-prior layout + global pose fit |
| 5b | `place_urban.py` | place the 28 urban sheets by chamfer to the rural line grid |
| 6 | `georeference.py` | Voronoi clip + gap-fill + urban overlay + planar partition → GeoJSONL |
| 7 | `validate.py` | overlaps, containment, coverage, area recon, boundary match |
| 8 | `build_app.py` | Leaflet viewer + thinned GeoJSON + boundary |

Run: `cd src/me_livermore && python3 run_all.py` (add `download` to also fetch). QA
overlays via `python3 qa_overlay.py`.

## Method highlights
- **Vectorize = lots-to-centreline watershed** (Newfield/Parsonsfield lineage, chosen to
  satisfy *both* ≥90 % coverage *and* "no roads/text as parcels"): bridge gaps → distance-
  transform the white space → seed one core per lot (cores split at the narrow road/
  boundary necks) → `cv2.watershed` tiles the whole face into disjoint basins → **reject**
  road corridors (long & narrow), text/lettering (small & low-compactness) and slivers.
  Rejected land is reabsorbed into the flanking lots by the gap-fill, so roads become part
  of adjacent lots (never their own parcel) and coverage stays high.
- **Placement (no GCPs)**: rural sheets sit at their Index-label positions (a reviewed
  lookup in `index_layout.py`) at true plot scale; a single global rotation θ≈−2° +
  translation is solved by maximising the count of settled lots inside the cousub. Urban
  sheets are chamfer-matched to a line-reference grid built from the placed rural sheets.
- **Fabric (`georeference.py`)** is a single seamless raster tiling that *guarantees* the
  hard requirements by construction: per-sheet **Voronoi** clip (no cross-sheet double-
  count) → **gap-fill** every empty land pixel to its nearest lot → **urban overlay**
  (high-detail U parcels replace coarse R inside village footprints) → clip to the cousub
  and drop water → re-vectorise (1-px grow so neighbours overlap) → **first-wins planar
  partition** so adjacent parcels *share* their boundary exactly (touch, zero overlap),
  across former map seams too → **dissolve slivers** (any &lt;14 m-wide or long-and-narrow
  road-casing/boundary sliver is merged into its longest-adjacent lot). Areas are
  **geodesic** (GRS80 ellipsoid).

## Results (`qa/livermore/validation_report.json`)
- **3,511 parcels** (14 rural + 28 urban sheets), WGS84 GeoJSONL.
- **Overlaps: 0 pairs / 0 ac.**
- **Containment: 100 %** of parcel area inside the cousub (target ≥99 %).
- **Coverage: 95.5 % of the cousub / 100 % of land** (target ≥90 %).
- **Edge tiling (reqs 7–8):** uncovered land **0.06 %** (15.5 ac of thin residue);
  **100 %** of the *land* portion of the town perimeter is within 5 m of a parcel (water-
  adjacent perimeter excluded — parcels correctly stop at the river/ponds). Adjacent
  parcels share edges; edge lots run to the town line.
- **No roads/text as parcels (req 6):** road-like geometries (aspect &gt;6, &lt;25 m wide)
  = **0.11 %**; text-like = 0.03 %.
- **Area reconciliation** (digitized map-scale area vs OCR'd "X AC" labels, n≈300):
  **median ratio 0.96, median abs error ≈12 %**, ~62 % within ±25 %.
- 0 invalid geometries; areas measured geodesically.
- **Independently audited** by a 6-agent adversarial workflow (each re-derives a metric
  from scratch): all six dimensions PASS (overlaps, containment, coverage, edge-tiling,
  no-roads/text, CRS/identity); cousub area cross-checks Census ALAND+AWATER to ~10 m².

## Requirement mapping
1. ✅ all 45 PDFs downloaded (`download.py`).
2. ✅ cousub 40665 extracted as the reference.
3. ✅ newline-delimited GeoJSON parcels built from the plat linework, in the cousub frame.
4. ✅ 0 overlaps; parcels align to the town boundary; areas reconciled to labels (median 0.96).
5. ✅ **ellipsoidal** (geodesic GRS80) areas; **100 %** contained; **95.5 %/100 % land** coverage.
6. ✅ roads & alphanumeric labels rejected in `vectorize.py` (never emitted as parcels).
7. ✅ open/edge lots extend to the map/town edge (gap-fill to the cousub; 100 % land perimeter).
8. ✅ one continuous fabric → adjacent parcels touch with no gaps (0.06 % land uncovered).

## Output (`output/livermore/`)
- `parcels.geojsonl` — one RFC-7946 Feature per line (props: `id, sheet, kind, lot_id,
  acreage_label, area_acres_geom` [geodesic], `area_acres_scale` [map-scale], `edge_touch`).
- `parcels_<sheet>.geojsonl` — per-sheet; `parcels_view.geojsonl` — thinned + `qflag`.
- `livermore_boundary.geojson` — the exact cousub parcels were clipped to (WGS84).
- `area_reconciliation.csv`, `viewer.html` (Leaflet). Serve: `cd output/livermore &&
  python3 -m http.server 8000` → `viewer.html`.

## Limitations (honest)
- **Placement is approximate** — these O'Donnell sheets carry no ground-control or grid
  ticks, so inter-sheet registration is best-effort (Index-prior + pose fit + chamfer);
  absolute parcel positions can be off by tens–hundreds of metres. The fabric is a
  visualization-grade digitization, not survey-grade.
- **Coverage runs to road centrelines** — the lots-to-centreline watershed + gap-fill
  assign road/right-of-way land to the flanking lots, so individual lot footprints/areas
  run a little large (the price of ≥90 % coverage with no standalone road polygons).
- **Urban sheets** are placed by chamfer (self-similar village blow-ups can register
  imperfectly); village detail is improved over rural-only but locally approximate.
- A handful of large rural lots with gappy drawn boundaries get **merged** by the
  watershed (the area-recon outliers, ratio ≫1); the median area is unaffected.
