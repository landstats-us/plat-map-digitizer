# Maine Plat-Map Digitizer

Turns municipal **tax-map PDFs** for towns in Maine into **georeferenced parcel
geometries** (newline-delimited GeoJSON), anchored to the U.S. Census county
subdivision ("cousub") town boundary, and validated against the information
printed on the plats.

Each town is a self-contained digitizer under `src/me_<town>/`. They share a
common goal, output format, and a library of reusable techniques, but differ in
the *kind* of PDF they start from (scanned raster vs. born-digital vector) and in
how sheets are positioned without ground control.

---

## The towns

All towns are in Maine. Boundary reference is the Census 2024 TIGER cousub
(`tl_2024_23_cousub`).

| Town | Dir | County (cousubfp) | Source maps | PDF kind | Parcels | Containment | Coverage |
|---|---|---|---|---|---|---|---|
| **Windsor** | [`me_windsor`](src/me_windsor/README.md) | Kennebec (86165) | O'Donnell 1976, AutoCAD plot | Raster (1-bit CCITT) | 2,969 | 100% | ~67% |
| **Newfield** | [`me_newfield`](src/me_newfield/README.md) | York (48750) | O'Donnell 1977 | Raster (RGB scan) | 2,094 | 99.99% | ~95% |
| **Parsonsfield** | [`me_parsonsfield`](src/me_parsonsfield/README.md) | York (56870) | O'Donnell 1976 | Raster (faint scan) | — | 100% | ~35% / ~99%¹ |
| **Cornish** | [`me_cornish`](src/me_cornish/README.md) | York (14485) | O'Donnell 2024 | Raster (mixed 1-bit/RGB) | 2,484 | 100% | ~81% |
| **Leeds** | [`me_leeds`](src/me_leeds/README.md) | Androscoggin (38565) | James W. Sewall, 1"=500' | Raster (grayscale scan) | 2,183 | 100% | ~93%² |
| **Otisfield** | [`me_otisfield`](src/me_otisfield/README.md) | Oxford (55960) | O'Donnell 1969 | Raster (mixed 1-bit/RGB) | 1,263 | 99.96% | ~95%² |
| **Pittston** | [`me_pittston`](src/me_pittston/README.md) | Kennebec (59110) | O'Donnell 1975 / updated 2025 | Vector | 1,391 | 100% | ~90% |
| **Somerville** | [`me_somerville`](src/me_somerville/README.md) | Lincoln (69645) | Northern Geomantics 2024 | Vector | 407 | 100% | ~70% |
| **Farmingdale** | [`me_farmingdale`](src/me_farmingdale/README.md) | Kennebec (24670) | 2024 (CivicPlus) | Vector | 784 | 100% | ~34% |
| **Temple** | [`me_temple`](src/me_temple/README.md) | Franklin (75980) | Acme/Mitchell 1976→2005 | Raster (1-bit CCITT) | 705 | 100% | ~99.9%³ |
| **Livermore** | [`me_livermore`](src/me_livermore/README.md) | Androscoggin (40665) | O'Donnell 2025 | Raster (mixed 1-bit/RGB) | 3,511 | 100% | 95.5% / ~100% land² |
| **Winterport** | [`me_winterport`](src/me_winterport/README.md) | Waldo (86760) | Aerial Survey & Photo 2023 | Vector | 2,190 | 99.9999% | 91.0% land |
| **Belmont** | [`me_belmont`](src/me_belmont/README.md) | Waldo (04125) | ArcMap GeoPDF 2026 | Raster+GeoPDF (300 dpi color) | 639 | 100%⁴ | 95.5% land⁴ |
| **Prospect** | [`me_prospect`](src/me_prospect/README.md) | Waldo (61210) | ArcGIS Pro 2026 GeoPDF | Vector (GeoPDF) | 603 | 99.89%⁵ | 99.6% land⁵ |
| **Morrill** | [`me_morrill`](src/me_morrill/README.md) | Waldo (47245) | CAI / ArcMap GeoPDF 2024 | Vector (GeoPDF) | 591 | 99.2%⁶ | 93.8%⁶ |
| **Waldo** | `me_waldo` | Waldo (79480) | O'Donnell 1977 / upd. 2026 | Raster (grayscale scan) | 688 | 100% | 99.3%⁴ |
| **Stockton Springs** | [`me_stocktonsprings`](src/me_stocktonsprings/README.md) | Waldo (74475) | ArcGIS GeoPDF 2025 | Vector (GeoPDF) | 1,535 | 99.86%⁷ | 95.4% land⁷ |
| **Kenduskeag** | [`me_kenduskeag`](src/me_kenduskeag/README.md) | Penobscot (36325) | Sewall 1973 / upd. 2025 | Raster (300 dpi grayscale) | 692 | 100%⁸ | 96.0% ALAND⁸ |
| **Montville** | [`me_montville`](src/me_montville/README.md) | Waldo (46790) | Austin Engineering 2021 (`1"=200'`) | Raster (grayscale scan) | 1,153 | 98.95%⁸ | 91.3% land⁸ |
| **Newport** | [`me_newport`](src/me_newport/README.md) | Penobscot (49065) | QGIS Vector 2025 (`1"=500'/100'`) | Vector (outlined text) | 2,183 | 99.59%⁹ | 77.0%⁹ |
| **Stetson** | `me_stetson` | Penobscot (74055) | O'Donnell 1976 / upd. 2014 (`1"=500'/100'`) | Raster (1-bit CCITT) | 1,024 | 100%¹⁰ | 97.7% land¹⁰ |
| **Exeter** | [`me_exeter`](src/me_exeter/README.md) | Penobscot (24110) | Plisga & Day 2026 (`1"=500'/200'`) | Vector (CAD) | 836 | 99.79%¹¹ | 96.47%¹¹ |
| **Etna** | [`me_etna`](src/me_etna/README.md) | Penobscot (23865) | Perry Land Surveying 2022 (`1"=400'`) | Vector (CAD) | 790 | 99.73%¹² | 94.77%¹² |

⁴ Belmont's 2026 ArcMap GeoPDFs carry embedded `/VP` `/Measure /Subtype /GEO`
viewports (0.05–0.31 m residual, `1" = 500'`). Containment is 100% against the
official `Index_2026.pdf` sheet union (`98.90%` vs TIGER 2024, which shifts
~70–100 m inward at the NW corner). 627/631 tax-roll lots (`99.37%`) and
`99.87%` of assessed value (`$98.97M / $99.10M`) are linked to the reconciled
2026 Real Estate Tax Commitment Book.

⁵ Prospect's 12 ArcGIS Pro 3.6.1 GeoPDFs carry embedded `/VP`
`/Measure /Subtype /GEO` viewports in Maine East State Plane feet
(`0.0024–0.2793 m` affine fit residual in EPSG:26919). Polygons are kept
unclipped against TIGER 2024's generalized town line (`99.8928%` containment,
`99.6%` of `ALAND` after cross-sheet `P/O 10-9-1`, `P/O 3-1`, and `P/O 8-9`
recovery), linking 617/620 map/lot accounts (`99.52%`) and `99.95%` of
real-estate parcel value (`$107.52M / $107.57M` excluding town-wide CMP
utility account `01-99`).

⁶ Morrill's 11 CAI Technologies GeoPDFs (April 2024) are pure born-digital
vector PDFs with `0.03–0.28 m` affine residuals (`1" = 400'`, village inset
`mo11` at `1" = 200'`). Authoritative CAI `Town Boundary` is preserved
(`99.22%` inside TIGER 2024, which shifts south on the north border).
`596/601` distinct lots (`99.17%` incl. secondary/post-2024 splits; `578/601`
primary) and `99.97%` of non-utility parcel value (`$90.52M / $90.55M`) are
linked to the reconciled 2026 Real Estate Tax Commitment Book.

⁹ Newport's 32 QGIS Qt 5.15.2 vector PDFs (updated April 1, 2025; no embedded
GeoPDF) lock to `Index_Map.pdf` (`IoU = 0.98238` vs TIGER `2301949065`) at
`0.13–0.37 m` (`1" = 100'` sheets, incl. rotated Sebasticook Lake cutouts
`Map_25`–`Map_29` solved via rigid 2D pair matching) and `1.06–1.47 m`
(`1" = 500'` rural sheets), extracting PDF `qu` quads and OCRing isolated
dark-red glyph outlines via `glm-ocr`. `77.0%` total town area (`18,213.7 ac` /
`23,663.1 ac`) reflects Sebasticook Lake (excluded). Links `2,306/2,308`
accounts (`99.91%`), `2,292/2,294` distinct lots (`99.91%` incl. campground/MHP
and unsplit deed attachments), and `$448,031,880 / $448,031,980` (`100.00%`,
only `$100` unlinked) with area ratio median `1.006` (`90.4%` within ±25%).

¹⁰ Stetson's 17 1-bit CCITT sheets (`1`–`12` rural at `1"=500'`, `51`–`55`
urban/lakefront insets at `1"=100'`, `stetsonmaine.net`) are georeferenced to
TIGER boundary + roads + rail + Overture water shorelines (Pleasant Lake, Etna
Pond, Mud Pond, Lost Pond excluded; island `54-1` preserved), manually audited
across all 17 sheets, and rebuilt with the zero-leak `1.5 m/px` Euclidean
Voronoi + Chaikin + endpoint-pinned shared-arc DP builder (`0` invalid, `0`
overlaps, `47` spikes >135°, `97.5%` of E911 addresses inside). Loads
`acquire.stetson_me` (`1,024` rows, `21,894.0 ac` / `22,407.7 ac` ALAND),
linking `959/1,041` parcel accounts (`92.1%`, `$100.10M / $107.72M` = `92.93%`
assessed value; remaining 82 are `-Z/-ON`/undivided-interest accounts,
post-2014 splits, and a few tiny unextracted/merged lots) to the reconciled
2026/2027 Real Estate Commitment Book (`maineassessment.com/stetson`).

² Coverage is of **land** (cousub − water): Leeds is 7.7% water (Androscoggin Lake) and
Otisfield 9.75% (Thompson Lake + ponds), excluded via TIGER AREAWATER and not parcelled.

¹ Parsonsfield coverage depends on mode — see "the roads question" below. All
overlap counts are ~0; see each town README for exact validation numbers.

³ Temple's nine rural sheets vary in scale (500′/600′/800′) and **overlap** rather
than tile, and the town (and its match-line grid) is tilted ~21° from UTM north, so
sheets are placed by a **true-scale 3×3 grid in the town's oriented frame** and clipped
at the seams. Coverage is of land. The four urban (U) sheets are village blow-ups of R9
and are vectorized but not merged (no boundary control). See its README.

⁴ Waldo's 6 sheets (2026 PDFs `1.pdf`–`6.pdf`) are georeferenced at fixed scale
to TIGER boundary + roads + Belfast & Moosehead RR (2.0–5.7 m median boundary error;
100% of 338 Waldo E911 addresses within 30 m, 98.2% within 15 m), rebuilt via
`build_topology.py` (zero-leak 1.5 m/px Euclidean Voronoi, `d_max = 18 m`, + Chaikin
smoothing + endpoint-pinned shared-arc DP `tol = 2.2 m`: **688** unique parcels,
**12,263.6 ac / 99.3%** coverage, **12,752** vertices, **8** sharp spikes town-wide,
**0** overlaps, **0** invalid; parcels meet at the road centerline while leaving the
wide Maine Electric corridor open), and linked to the reconciled 2026 commitment book
(586 / 589 parcel accounts = 99.5%; median single-lot area ratio 1.058, 86.1% within
±25%). Loaded into `acquire.waldo_me` and squashed/enriched/published in county `23027`.

⁷ Stockton Springs' 15 ArcGIS GeoPDFs (`R1`–`R7`, `U1`, `U2`, `U34`, `U5`–`U9`,
issued `4/1/2025`) carry embedded `/VP` indirect `/Measure /Subtype /GEO`
viewports in Maine East State Plane feet (`0.0267–0.2797 m` affine residual in
EPSG:26919). Zero overlaps (`max = 0.00 m²`), `99.8570%` TIGER containment,
`95.4%` of `ALAND` (`11,985.50 / 12,568.0 ac`), **1,635/1,642** 2026 commitment
accounts linked (`99.57%`), and **`99.97%` of assessed value
(`$288.08M / $288.16M`)**. Loaded into `acquire.stocktonsprings_me`.

⁸ Kenduskeag's 11-page `Full-Set-2.pdf` (Index + Maps `1`–`9` at `1"=400'` +
village inset Map `10` at `1"=100'`, James W. Sewall Co.) is rigidly
georeferenced at fixed 300 dpi scale to TIGER boundary + roads + Kenduskeag
Stream (`0.00–5.81 m` median boundary residual; Map `5`'s mis-pasted `+44.75°`
north arrow corrected to `+10.35°`), rebuilt via `1.0 m/px` Euclidean Voronoi
(`d_max = 3.5 m`) + Chaikin + shared-arc DP (**692** parcels, **0** overlaps,
**0** invalid, **10,291.34 / 10,722.32 ac `ALAND` = 95.98%**, **100.0000%**
containment, `median calc/taxacres = 1.029`, `76.6%` within ±25%). Linked to
the reconciled 2026 Real Estate Tax Commitment Book (**820/855** real-estate
accounts = `95.91%`, **`$132.51M / $137.53M` = `96.35%`** excl. blank `#953`
and Map `11` utilities). Loaded into `acquire.kenduskeag_me`.

⁸ Montville's 53 scanned `1"=200'` sheets (`01`–`49`, `51`–`54`; no Map 50)
are perspective-rectified to their neatlines, tiled onto the `7×13` Index Plan
grid, and fitted to TIGER 2024 roads (452) + town boundary via inverse-Chamfer
optimization (`15.2 m` median road error, `25.0 m` median boundary error,
`sc_mul = 0.9852`, `theta = 6.289°`). Zero overlaps (`max = 0.00 m²`),
`98.9538%` TIGER containment, `91.3%` of `ALAND` (`24,927.53 / 27,303.9 ac`,
reflecting ~765 un-inked NE acres of Frye Mountain WMA `13-99`), **1,046/1,084**
2026 commitment accounts linked (`96.5%`), and `94.75%` of total value
(`97.7%` excluding the 4 town-wide `060-*` utility accounts). Loaded into
`acquire.montville_me`.

¹¹ Exeter's 13 Plisga & Day CAD vector sheets (`M01`–`M12` at `1"=500'`,
Exeter Corners inset `M13` at `1"=200'`, revised Jan 2026) lock to
`Exeter_Map_Index_2026.pdf` (`14.3 m` median road error vs TIGER `2301924110`;
`2.9–12.7 m` per-sheet edge error) with `M13` pinned directly to `M08`'s Cider
Hill Rd / Exeter Rd SW ROW corner (`0.00–0.97 m`). Zero overlaps (`max = 0.00 m²`),
`99.7874%` TIGER containment, `96.47%` of town area (`23,823.18 / 24,695.35 ac`),
**843/846** map/lot accounts (`+ 2` recovered `no_ml` = **845 accounts**), and
**`$100.95M / $105.08M` (96.07% total; 99.92% excluding `$4.05M` CMP/Emera
utilities)**. Loaded into `acquire.exeter_me`.

¹² Etna's 8 Perry Land Surveying AutoCAD vector PDFs (`Map-1-2022.pdf`–
`Map-8-2022.pdf`, `Map-5-2022-1.pdf`, June 17, 2022) are stitched via their
distinct solid overlap hatch masks (`0.28 pt` / `0.47 m` max loop-closure
residual across `M02`–`M08`; `M01`'s `92.07%` plot scale recovered to
`1.086131×`, `0.00 pt` median error vs `M02`) and rigidly fitted to TIGER
`2301923865` (`theta = +11.723°`, `med_road = 14.3 m`). Zero overlaps
(`max = 0.00 m²`), `99.7268%` containment, `94.77%` of town area
(`15,071.31 / 15,903.68 ac`; remainder = I-95/road ROWs + Etna Pond),
**856/860** 2022 commitment accounts linked (`807/810` `M01`–`M08` + `49/49`
Camp Etna Map 9 on `9-1`; **`94.73%` total, `99.72%` excl. CMP `099-001`**),
and **780** accounts enriched from the 2026 book (area ratio median `1.000`,
`87.5%` within ±25%). Loaded into `acquire.etna_me`.

---

## Two families of map

The single biggest factor in how a town's pipeline is shaped is whether the PDF
contains real vector geometry or just a picture.

### Raster maps (Windsor, Newfield, Parsonsfield, Cornish, Leeds)

The parcel linework is a **baked-in image** (a 1-bit CCITT or flattened RGB
raster) — `page.get_drawings()` returns nothing useful. These are recovered by
**image processing**:

- **Vectorize by watershed.** Binarize the ink → seal boundary gaps → seed
  parcel cores by distance transform → `cv2.watershed` → trace basins to
  polygons (`RETR_CCOMP` so nested parcels become holes, not overlaps). This
  recovers large rural lots that a naive "drop the largest background region =
  road" approach loses to leakage.
- **Cornish adds road-sealing + neck-cutting.** Every parcel fronts a road, and a
  single boundary gap leaks a parcel into the open road corridor (this was
  Windsor's ~67% coverage ceiling). Cornish seals road corridors so parcels
  disconnect, floods the exterior from the frame, then *recovers* swallowed
  interior parcels by cutting at distance-transform "necks" — lifting capture
  ~64% → ~82%.
- **Labels come from OCR** (the text is part of the image), sometimes fused with
  the few surviving vector glyphs.

### Vector maps (Pittston, Somerville, Farmingdale)

Geometry is read **directly** from `page.get_drawings()` — no image processing.
Two sub-styles:

- **Closed-stroke fills (Pittston):** each parcel is a tan-filled, dark-gray
  closed boundary stroke → extract the closed strokes, drop "container" strokes
  that enclose many parcels.
- **Shared-edge line network (Somerville, Farmingdale):** parcels are the *faces*
  of a line network, not individual closed shapes → collect boundary segments +
  fill rings, snap gaps with `shapely.set_precision`, `polygonize`, and keep the
  faces that contain a lot label.

---

## How sheets get positioned (the hard part)

With no GCPs, the **town boundary is the only control**. The global anchor is
always a fit of the *drawn town silhouette / town line* to the cousub by a
**trimmed rigid/similarity ICP with the foot→meter scale fixed** (search rotation
+ translation only — free-scale ICP collapses). How individual sheets are placed
within that anchor depends on the data:

- **Shared-parcel stitch (Pittston):** GIS-tiled sheets share identical parcels
  across seams → solve a pure-translation stitch by RANSAC over shared parcels.
  Best accuracy (~17 m).
- **Chamfer match (Cornish):** sheets share no parcels, but their road networks
  do → place each sheet by chamfer-matching its roads to the georeferenced
  Overall sheet, seeded by its index-label position.
- **Grid / index placement (Windsor, Newfield, Parsonsfield, Somerville,
  Farmingdale):** reconstruct the sheet layout from an index sheet or matchline
  labels and drop each sheet into its cell. Coarsest placement (~130 m); OCR of
  index cell numbers is unreliable on these scans, so the layout is a *reviewed
  lookup*, verified with each town's `index.py`/`sheet_layout.py overlay`.

**Scale is calibrated from the map, never assumed from the legend.** Windsor's legend
says `1"=400'` but the embedded `/Measure` dict proves `1"=500'`; Farmingdale's title
says `1"=200'` but the plotted scale **bar** measures `1"=440'`. Leeds has no
`/Measure` dict and no scale bar, so its scale is calibrated from the maps' own
printed **frontage dimensions** (drawn edge length vs printed feet) — which confirm
the title's `1"=500'`. Always trust the `/Measure` dict, the scale bar, or the printed
dimensions over the title text.

**Leeds also decouples two scales** (a first for this repo): a *parcel* scale (from the
dimensions, for correct areas) and a smaller *layout* scale (the inter-sheet spacing,
so the reconstructed 6×3 sheet grid fits the cousub). Adjacent Sewall sheets overlap in
the match-line strip, so the spacing is tighter than a full face; each sheet is clipped
to its match-line cell and the halves of a straddling lot abut exactly.

---

## The roads question

A standing user requirement across all towns: **do not detect roads, water, or
alphanumeric characters as parcels.** This is genuinely hard on these maps and
each town carries filters for it:

- **Roads/ROW:** drop long, narrow faces (high oriented-bbox aspect ratio + small
  short-side width) with no lot label.
- **Text/lettering:** big road and place-name labels are stroked at the same line
  width as parcels, so letter counters (the holes in O/A/D/B) polygonize into fake
  1–2 ac parcels → drop faces whose median boundary edge is too short (letter
  strokes are ~8–12 ft; real lot edges ≥ ~30 ft) or whose compactness is low at
  small area (keep large *irregular* lots — river-following woodlots are real).

- **Zoning + water (Leeds):** Leeds maps overprint **zoning-district boundary curves**
  (big rounded blobs around the LR/RR/PA letters) that close into giant fake parcels —
  dropped by a *container filter* (a basin enclosing ≥4 other basins is not a lot).
  **Water** (Androscoggin Lake / rivers, 7.7%) is excluded with the authoritative TIGER
  AREAWATER mask (`cousub − AREAWATER == ALAND`), so it is never parcelled.

This trades coverage for correctness. On the faint raster towns (Parsonsfield),
excluding roads also drops the many lots whose gapped boundaries leak into the
road network — which is why Parsonsfield reports both a "lots-to-centreline"
(~99%) and an "exclude-roads" (~35%) coverage.

---

## Repository layout

```
src/me_<town>/        self-contained digitizer per town (run_all.py orchestrates)
  download.py           fetch tax-map PDFs from the town site
  render.py             rasterize pages (raster towns) / extract (vector towns)
  calibrate.py          scale + neatline from /Measure dict or scale bar
  vectorize.py|extract  parcels from ink (raster) or drawings (vector)
  labels.py / ocr.py    lot id, acreage, owner — OCR and/or vector text
  georeference.py       cousub-ICP anchor + per-sheet placement
  clip.py               clip parcels to the cousub line (containment 100%)
  validate.py           overlaps, containment, area/boundary reconciliation
  build_app.py          per-town Leaflet viewer.html
  geo_utils.py          shared helpers (copied per town; see below)
  README.md             town-specific data facts, decisions, and results

data/<town>/          source PDFs + regenerable intermediates (gitignored)
  reference/            shared TIGER cousub shapefile
output/<town>/        parcels.geojsonl, per-sheet files, viewer.html, area CSV
                        (Windsor's outputs live at output/ root — it was first)
qa/<town>/            overlay/QA renders
requirements.txt      Python deps
```

Each town's modules import their siblings **flatly** (`import config as C`); run a
stage standalone from inside the package dir, or run the whole pipeline with
`python3 src/me_<town>/run_all.py`.

`geo_utils.py` is duplicated into each town package rather than shared from a
common module — the reusable core is the **technique**, not a single import. Key
shared helpers: `write_geojsonl`/`read_geojsonl` (the output format) and
`geodesic_area_m2`/`geodesic_acres`.

---

## Output format

Parcels are written as **newline-delimited GeoJSON** (`.geojsonl` — one `Feature`
per line, coordinates rounded to 7 dp), not a `FeatureCollection`. It is readable,
diffable, and GDAL reads it as `GeoJSONSeq`. The per-town `viewer.html` parses it
client-side. Town boundary files stay `FeatureCollection`.

> **Gotcha:** rounding coords to 7 dp on write can re-introduce self-intersections
> that `make_valid` fixed in projected space. Re-snap with
> `shapely.set_precision(geo, 1e-7)` and re-`make_valid` *after* converting to
> WGS84, so the written geometry is valid.

## Area is always geodesic

All real-world areas are measured **on the ellipsoid** with
`pyproj.Geod(ellps="GRS80")`, never in a projected CRS (UTM / State Plane) or as
planar lon/lat. Projected CRSs distort area; geodesic area matches authoritative
figures (Census ALAND, e.g. Windsor's reference 92,003,888.06 m² matches to
0.00007%). Geometry *operations* (intersection/union) may run in a projected CRS
for robustness, but the resulting **area** is measured geodesically.

---

## Setup

Python 3.11+ plus system tools: **GDAL CLI** (`ogr2ogr`), **poppler**
(`pdfinfo`/`pdftoppm`), **tesseract** (OCR).

```bash
pip install -r requirements.txt
playwright install chromium   # only for me_parsonsfield (Cloudflare challenge)
```

Then per town:

```bash
python3 src/me_<town>/download.py    # fetch the PDFs
python3 src/me_<town>/run_all.py      # full pipeline → output/<town>/
```

See each town's README for source URLs, data quirks, the decisions behind its
pipeline, and exact validation numbers.

---

## License

Creative Commons Attribution-**NonCommercial** 4.0 International ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) — see [LICENSE](LICENSE). For commercial licensing, contact [hello@landstats.com](mailto:hello@landstats.com).
