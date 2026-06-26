# Leeds, ME — Plat-Map Digitizer

Turns the **Town of Leeds** property tax maps into georeferenced parcel geometries
(newline-delimited GeoJSON), anchored to the U.S. Census county-subdivision
(`cousubfp=38565`, Androscoggin County) and validated against the cousub boundary
and the dimensions printed on the plats. A sibling of the Windsor / Newfield /
Cornish raster digitizers in this repo.

```bash
python3 src/me_leeds/download.py    # 15 PDFs + cousub + TIGER water
python3 src/me_leeds/run_all.py     # full pipeline → output/leeds/
cd output/leeds && python3 -m http.server 8000   # → http://localhost:8000/viewer.html
```

## The source maps

- Source page: <https://townofleeds.com/tax-information> — **15 sheets**, "Map 1"…"Map 15"
  (GoDaddy/wsimg blobby storage; per-file UUIDs pinned in `download.py`).
- Vendor **James W. Sewall Company (Old Town, ME)** — "PROPERTY MAP / TOWN OF LEEDS /
  ANDROSCOGGIN COUNTY, MAINE / SCALE 1 INCH = 500 ± FEET". Each PDF is a **single
  baked-in grayscale raster** (~12200×10000 px on a 30.5×24.25 in page); NO vector
  paths, NO text layer, NO `/Measure` dict. So this is the **image-vectorization +
  OCR** pipeline (like Windsor/Newfield/Cornish), not the Pittston vector path.
- **No index sheet and no overall sheet** — all 15 are detail sheets. Each prints a
  **lot id** per parcel (`18`, `20A`, `59-1`, `22B`) and **frontage dimensions** in
  feet (`314.60'`, `1770'`); there are **no acreages**. Maps also carry **zoning
  overlay** letters/curves (LR, RR, GR, C, SP, PA) — explicitly "OUTDATED" per the
  legend, and **not parcels**.

## Town facts (TIGER `tl_2024_23_cousub`, GEOID 2300138565)

- Leeds is a **tall, narrow** town: UTM-19N bbox ≈ **9.9 km E-W × 18.4 km N-S**,
  long axis tilted **~10° off grid north** (the map compilation skew).
- Geodesic area **112,437,175 m² (27,784 ac)** — matches TIGER ALAND+AWATER to 9 m².
  **Water is 7.7%**: Androscoggin Lake (1374 ac), Androscoggin River (488 ac), Dead
  River, Allen Stream, ponds. `cousub − TIGER AREAWATER == ALAND` exactly, so the
  AREAWATER mask is authoritative.
- Neighbours (drawn on the edge sheets): **WALES/GREENE** (SW), **MONMOUTH** (E/SE),
  **WAYNE** (E), **TURNER** (W, along the Androscoggin River), **LIVERMORE /
  LIVERMORE FALLS** (N).

## How it works (`run_all.py` stages)

`download → render → calibrate → vectorize → labels → georeference → clip → validate → build_app`

- **render** rasterizes each sheet to grayscale and detects the **outer neatline**.
- **vectorize** = road-sealing **watershed** (the Newfield/Cornish method): binarize
  ink → seal gaps → distance-transform cores → `cv2.watershed` → trace basins
  (`RETR_CCOMP`). Three Leeds-specific rejections so roads / text / zoning are **not**
  parcels (requirement): (1) a **dense-ink mask** seals the bottom-corner *title
  block* + *legend* and the *stippled water* so they don't vectorize; (2) a
  **container filter** drops any basin that encloses ≥4 other basins — this kills the
  **zoning-district boundary curves** (big rounded blobs around the LR/RR/PA letters)
  and block-outline strokes; (3) road corridors / slivers / letter-loops are dropped
  by inscribed-radius + compactness, their land reclaimed by the gap-fill.
- **labels** OCRs lot ids + frontage dimensions (line-stripped glyph layer → Tesseract
  psm 11). No acreages exist on these maps.
- **georeference** reconstructs the **15-sheet grid** with no index sheet, from the
  per-sheet match-line adjacency (read off every edge of all 15 sheets and
  cross-validated — see `sheet_layout.py`):

  ```
  row5 (N):        13  14
  row4:      11    12  15
  row3:       8     9  10
  row2:       5     6   7
  row1:       2     3   4
  row0 (S):         1
  ```

  Placement uses **two decoupled scales**, which is the key Leeds decision:
  - **parcel scale** (`scale_parcel ≈ 1.05`, ~**524 ft/in**) is calibrated from the
    maps' **own printed frontage dimensions** (median printed-ft / drawn-ft), so
    parcel **areas** are right. The printed "1 in = 500 ft" is essentially correct
    (the dimension-reconciliation median ratio is **0.98**).
  - **layout scale** (`scale_layout ≈ 0.92`) is the inter-sheet **spacing**, pinned so
    the 6 sheet-rows span the cousub's oriented-bbox long axis. Because
    `layout < parcel`, adjacent sheet faces **overlap in the match-line strip**
    (Sewall draws past the match line onto both sheets) — exactly what lets the strip
    be cut cleanly later.

  The global pose (rotation θ ≈ −8.5°, translation) is solved by centring the grid's
  **geometric** centre on the cousub centroid (unbiased by lopsided exterior content)
  + a small bounded refine maximising settled-lot inside-count. The scale is **not**
  fit by footprint IoU — that collapses, because every Sewall sheet legitimately draws
  neighbour-town content that an overlap penalty wrongly punishes.
- **clip** applies the transform; makes each sheet internally disjoint
  (smallest-first painter → nested lots kept, enclosing lot gets a clean hole); clips
  each sheet to its **match-line cell** (a grid-spacing rectangle centred on the
  sheet, so cells tile exactly → adjacent maps **touch perfectly, no gaps/overlap**,
  and a lot drawn on two sheets is cut at the seam with the halves abutting); **gap-
  fills within LAND** (nearest-parcel grow to close roads/seams/removed-zoning gaps,
  never crossing water); clips to the cousub; attaches lot ids; writes WGS84 GeoJSONL.
  **Water is excluded throughout** (TIGER AREAWATER) so the lake/rivers are never
  parcelled and coverage is measured against land.

## Results (`output/leeds/`, `qa/leeds/`)

`parcels.geojsonl` = **2,183 town-bounded parcels** (WGS84, one Feature per line),
plus per-sheet files, `parcels_view.geojsonl`, `leeds_boundary.geojson`,
`leeds_water.geojson`, `viewer.html`, `dimension_reconciliation.csv`.

| metric | value | target |
|---|---|---|
| Overlapping pairs / area | **0 / 0 ac** | ~0 |
| Containment (area inside cousub) | **100.0 %** | ≥ 99 % |
| Coverage of **land** (cousub − water) | **92.7 %** | ≥ 90 % |
| Coverage of full cousub (incl. water) | 85.5 % | — |
| Dimension reconciliation (drawn / printed) | **median 0.98** (n=455) | ≈ 1.0 |
| Parcels with OCR lot id | 644 / 2,183 | — |
| Areas | **geodesic (GRS80)** | always |

All real-world areas are **geodesic on the GRS80 ellipsoid** (`pyproj.Geod`), never
planar/UTM. QA renders: `qa/leeds/placed_by_sheet.png` (the 15 cells tiling the town),
`qa/leeds/coverage.png` (covered land vs water vs gaps), `qa/leeds/georef_fit.png`,
`qa/leeds/vectorize/*.poly.png`.

## Honest limitations

- **No GCPs / no index sheet**, so placement is best-effort from the boundary + the
  reconstructed match-line grid; per-sheet error is in the ~100 m range (this is a
  digitized *approximation* for visualization, not survey-grade).
- The watershed **tiles parcels to road centrelines** and the gap-fill absorbs road
  corridors / removed-zoning gaps into the flanking lots — standard assessor-map
  behaviour, but it means boundary parcels run a little large and there are no
  standalone road polygons (by design — roads must not be parcels).
- The **NE corner is mostly Androscoggin Lake** (sheets 10, 14, 15 are largely water /
  Wayne), so they contribute few land parcels — correct, not a gap.
- Lot-id OCR on these heavy-linework scans is ~30 % recall and noisy; it is an
  attribute aid, not authoritative.
