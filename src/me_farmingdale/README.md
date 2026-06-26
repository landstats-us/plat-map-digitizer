# Farmingdale, ME — Plat Map Digitizer

Turns the Town of Farmingdale, Maine **2024 tax maps** (vector PDFs) into
**georeferenced parcel geometries** (newline-delimited GeoJSON), using the U.S.
Census county subdivision (`cousubfp=24670`, Farmingdale town, Kennebec County) as the
georeferencing reference, and validates the result against the plats and that boundary.

Source: <https://www.farmingdalemaine.org/> → Tax Maps (Nov. 2024): 33 detail sheets +
an Index, all revised April 1, 2024.

---

## What the data actually is (and why the pipeline is shaped this way)

Farmingdale's tax maps are **vector PDFs**, but — unlike the neighbouring Pittston layer
where each parcel is a closed filled polygon — **a parcel here is a FACE of a shared-edge
black line network** (the Somerville situation). They share the 1970s John E. O'Donnell &
Associates survey lineage, re-plotted onto the Maine GIS orthophoto base.

| Aspect | Finding | Consequence |
|---|---|---|
| Parcel linework | **black vector strokes (width 0.72 pt)** forming a shared-edge network; dense 0.36-pt strokes are lot-number glyphs | **polygonize** the wall network into faces; ignore the 0.36 text strokes |
| Labels | **no extractable font text** | lot ids recovered by **OCR** of the rendered sheet |
| Scale | the title block says `1″=200′` (village `1″=100′`) but the plotted **scale bar measures 200 ft = 32.7 pt ⇒ the maps are really ≈`1″=440′` / `1″=220′`** (a 2.20× photo-reduction) | **calibrate from the scale bar, never the printed label** (same trap as Windsor's 400→500) |
| CRS | title block: *"Maine State Plane Coordinate Grid; West Zone; NAD 1983; US Feet"*, north-up; **no embedded `/GEO`** | work in **EPSG:26984** (Maine SP West); page→ground is pure scale + translation, **rotation = 0** |
| Tiling | 33 detail sheets that **do NOT share parcels** (0 shared-parcel stitch edges) — they tile without overlap | can't stitch like Pittston; place each sheet by the **Index** sheet layout |
| Town line | the **brown (0.72,0.54,0) line** = the municipal boundary (follows Cobbossee Stream on the W, the Kennebec on the E) | fit it to the cousub for the global anchor + per-sheet snap |
| Area | **geodesic** (GRS80 ellipsoid), never planar | all real-world areas via `pyproj.Geod` |

### Key findings

1. **The printed scale is wrong by 2.20×.** The scale bar is authoritative: 200 ft = 32.7 pt
   ⇒ `FT_PER_PT = 6.116` (≈`1″=440′`). Using the labelled 200′ made every parcel 2.2× too
   small and left the sheets as isolated islands; the scale bar fixed coverage ~5×.
2. **The linework is a network, not closed polygons.** Faces are recovered by polygonizing
   the black walls + road ROW + water + the brown town line, with **endpoint-bridging** to
   close the hairline gaps (corners, dashed lines) that otherwise stop large lots closing.
   **Roads and text are kept out of the parcels** by three filters:
   - *text* — the 0.36-pt lot-number/dimension glyphs are never added to the wall network,
     and the big road/place-name LABELS (MANCHESTER, WEST GARDINER, HALLOWELL, street names),
     which *are* drawn at the 0.72-pt parcel width, have their polygonized letter-counters
     dropped by a **median-edge filter** (letter strokes are ≈8–12 ft; a real lot edge is
     ≥ ~30 ft — rotation-invariant, so it catches angled labels too);
   - *gray roads* — a face whose boundary lies mostly on the **gray** road right-of-way is
     dropped (the Turnpike casing; a real road-fronting lot keeps only one side on the road);
   - *black road/ROW corridors* — the **local** roads (Northern Ave, the discontinued Bowman
     St, parcel-frontage ROW gaps) and the **State-of-Maine / former Maine Central railroad
     ROW** along the Kennebec are drawn with the *same black stroke as parcels*, so they show
     up as the thin face *between* their two edge-lines. These are dropped by a geometry test
     — **very elongated (OBB aspect ratio ≥ 5) AND narrow (OBB width < 80 ft) AND no lot
     label on the face** — which a per-face visual QA confirmed removes 14/14 such corridors
     while sparing the one genuine narrow remnant lot (whose own label hugs it).
3. **Sheets don't share parcels**, so they're placed by the **Index** (a reviewed
   `SHEET_CENTERS_FRAC` lookup — OCR of the bold cell numbers is unreliable on the 1000′
   Index, the same problem the Newfield layer hit). The Index-cell scale is *solved*, not
   assumed.
4. **Border parcels are clipped to the cousub exactly**, so any parcel that straddles the
   municipal line takes that line as its outer edge (containment → 100 %).
5. **Measure area on the ellipsoid.** Cousub geodesic area = **29,902,444 m² (7,389 ac)**,
   matching Census ALAND+AWATER (29,902,441 m²) to 3 m².

## Pipeline (`src/me_farmingdale/`)

```
download → extract → index → georeference → validate → build_app
```

```bash
pip install -r ../../requirements.txt     # + system: gdal, poppler, tesseract
cd src/me_farmingdale
python3 download.py        # stage 0 (network): 34 PDFs + Census cousub 24670
python3 run_all.py         # stages 1-5
```

| Module | Role |
|---|---|
| `config.py` | paths, sheet lists, **scale-bar-calibrated** scales, vector palette, FIPS, CRS |
| `download.py` | fetch the 33 tax-map PDFs + Index; extract the cousub (WGS84 / UTM19N / SP-West) |
| `extract.py` | polygonize the black wall network (+road/water/town-line closing edges, endpoint-bridging) → parcel faces; **reject ROADS** (gray-ROW fraction + a thin-elongated-corridor test for black-stroked roads/railroad ROW) and **TEXT** (0.36-pt glyphs never added; label letter-counters dropped by a median-edge filter); OCR lot ids |
| `index.py` | place every sheet in one ground frame via the reviewed Index cell-centre lookup (`index.py verify` renders the check) |
| `georeference.py` | solve the Index→cousub scale from the brown town line; use the **cousub boundary as GCPs** — snap each perimeter sheet's drawn town-line onto the cousub for an absolute per-sheet lock; painter's-algorithm disjoint resolution; **exact clip to cousub**; → WGS84 GeoJSONL |
| `geo_utils.py` | CRS transforms, **geodesic area**, similarity/ICP, GeoJSONL IO |
| `validate.py` | parcel capture (lot labels inside a parcel), overlaps, containment, town coverage — all geodesic |
| `build_app.py` | Leaflet `viewer.html` + thinned `parcels_view.geojsonl` + boundary |
| `qa_overlay.py` | per-sheet extraction overlays + the whole fabric over the cousub |

## Outputs (`output/farmingdale/`)

Parcels are **newline-delimited GeoJSON** (`.geojsonl`): one RFC-7946 `Feature` per line,
coords rounded to 7 dp, read natively by GDAL `GeoJSONSeq` / QGIS / BigQuery
(`ogr2ogr out.gpkg parcels.geojsonl`).

- `parcels.geojsonl` — unique parcels, WGS84, with `lot_id`, `area_acres_geom` (geodesic),
  `area_acres_scale` (map-scale), `sheet`
- `parcels_<MapNN>.geojsonl` — per source sheet
- `viewer.html` — interactive Leaflet map; `farmingdale_boundary.geojson` — the cousub

```bash
cd output/farmingdale && python3 -m http.server 8000   # → http://localhost:8000/viewer.html
```

## Results (measured — see `qa/farmingdale/validation_report.json`)

- **Parcels**: **784** in-town parcels (902 raw faces → 876 disjoint → 784 after the exact
  cousub clip), 536 with an OCR'd lot id.
- **Containment**: **100 %** of digitized parcel area lies inside the cousub (border
  parcels are clipped to the municipal line exactly).
- **Overlaps**: **0 pairs** — disjoint by construction (painter's-algorithm resolution).
- **Road / text false positives**: a per-face visual QA of all 33 sheets reduced the
  baseline of **5 road + ~40 text** false positives to **≈0** — the median-edge filter
  clears the label letter-counters, and the thin-corridor filter clears the black-stroked
  road & railroad-ROW corridors. The only residue is **two paper-street / ROW strips
  absorbed into an adjacent parcel** (Map06 Caldwell Dr, Map25 24′ ROW), where a *dashed*
  road line has gaps and so fails to cut the face — these inflate one neighbouring parcel
  rather than standing as phantom road-parcels (see limitations).
- **Parcel capture**: a visual QA of all 33 sheets (one agent per sheet) put the **median
  captured fraction at ≈75–80 %** of the parcels drawn on each sheet; the OCR-label proxy
  is **62 %** (1387 of 2226 lot labels fall inside a captured parcel).
- **Town coverage**: ≈**34 %** of the town *area* is covered by parcels — the balance is
  road right-of-way, the Kennebec River + Cobbossee Stream + ponds, and large rural/forest
  tracts whose boundaries extend off-sheet (see limitations).
- **Geodesic area**: cousub = **29,902,444 m² (7,389 ac)** on the GRS80 ellipsoid.

### Using the cousub boundary as GCPs

The Census boundary is the only ground truth available, so it is used as the control:
1. its overall extent solves the Index-cell scale (where the sheets sit);
2. **each perimeter sheet's drawn town-line is snapped onto it** (13 sheets locked), giving
   those sheets an absolute position rather than just an Index-layout estimate;
3. **every parcel is clipped to it exactly**, so border parcels coincide with the line.

Only the ~13 sheets that actually touch the boundary can be GCP-locked directly; the ~20
interior sheets have no boundary of their own, so they keep the Index-layout placement
(re-fitting the whole layout from the few perimeter locks scattered the interior sheets
and cost coverage, so it was not used). The town-line lock residual (~107 m) is the
inherent gap between the *drawn* municipal line — which traces the Cobbossee Stream / Kennebec
River centrelines — and the generalized TIGER boundary; the exact clip makes border parcels
match TIGER regardless.

## Honest limitations

The maps carry **no embedded ground control** and the detail sheets **do not share
parcels**, so interior placement rests on the Index cell layout (~130 m); perimeter sheets
are locked to the cousub boundary (GCPs). The
dominant coverage gap is **large rural parcels**: their boundaries are long, gapped, and
frequently run off the sheet edge onto a neighbour, so they don't close into a face — the
northern third of the town (sheets 16–19) is the sparsest. Small/medium developed lots are
captured well and trace the drawn boundaries closely. Treat the output as a high-fidelity
digitized approximation for visualization and relative analysis, **not** a survey-grade
cadastre. Coverage-by-area is far below the parcel-capture rate because much of Farmingdale
is water, road, and large undeveloped tracts rather than discrete small parcels.

Two **dashed paper-streets / ROW strips** (Map06 Caldwell Dr curve, Map25 the labelled
"24′ ROW") are *absorbed into the adjacent parcel* rather than left white: a dashed line has
gaps, so it does not cut a closed face during polygonization, and the abutting lot's fill
grows across it. The road-corridor filter only removes a road that polygonizes into its *own*
thin face; it cannot carve a dashed strip back out of a parcel it merged into. The effect is
a slightly over-sized neighbouring parcel, not a phantom road-parcel. Reliably splitting these
would require treating dashed road centrelines as cutting barriers, which risks fragmenting
genuine parcels, so it is left as a known minor over-merge.
