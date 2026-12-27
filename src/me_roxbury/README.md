# Roxbury, Maine Plat-Map Digitizer

Digitized parcel polygons for the **Town of Roxbury, Maine** (Oxford County,
`county_geoid=23017`, `cosbidfp=2301764185`, TIGER 2024 area `28,241.48 ac`),
loaded into `acquire.roxbury_me`.

## Sources

- **Official website:** https://roxburymaine.com/
- **Tax maps page:** https://roxburymaine.com/residents___visitors/real_estate__taxes/tax_maps.php
- **Map PDFs:** 13 tax map sheets (`MAP 1.pdf`–`MAP 13.pdf`) plus `INDEX.pdf`,
  hosted as direct downloads under
  `https://roxburymaine.com/Document%20Center/Residents/Real%20Estatel%20Taxes/Tax%20Maps/`
  (Sackett & Brake Survey, Inc., Skowhegan, ME, 1983 base survey, dated through Nov 1, 2011;
  300 DPI monochrome scans stored rotated 90° CW in portrait PDFs).
- **Real-estate tax commitment book / tax roll:** None posted online (checked
  `tax_maps.php`, `real_estate__taxes/index.php`, `document_center/index.php`,
  `departments/tax_collector.php`, and the 2025 Annual Report; no commitment book PDF
  was found). `tax_roll_match` is set to `'unavailable'`.
- **Reference geometry:**
  - Town boundary & neighbor triple-points from `public.scratch_me_cousub` (`cosbidfp = '2301764185'`)
  - Roads, Swift River / Ellis River, and street intersections from OpenStreetMap Overpass API
  - Waterbodies (Ellis Pond, Bunker Pond, Birch Pond, Muskrat Pond) from Census TIGERweb Hydro

## Sheet Layout & Georeferencing (`EPSG:26919`)

Each sheet's 1.5-inch printed scale bar was measured directly (`162 ± 4 px`):
- Base quadrant sheets `1–4` (`1" = 1000'`, `~2.82 m/px`), oriented ~28° CCW relative to UTM north:
  seeded from exact neighbor triple-points + OSM/TIGER points and refined via `ref -> ink`
  distance-transform matching (median error `2.8–18.3 m` at `~2.8 m/px`).
- Inset sheets `5–11, 13` (`1" = 100'`, `~0.28 m/px`) and `12` (`1" = 400'`, `~1.12 m/px`):
  seeded from exact printed scale bars + OSM road intersections / triple-point `v4` / base cutouts
  and refined via bounded `ref -> ink` distance-transform matching (median error `2.2–7.6 m`).

## Pipeline

1. `parse_tax_roll.py` — records `unavailable_online` tax-roll manifest + lot normalization helpers.
2. `georef.py` / `georef_insets.py` — georeference base sheets (`1–4`) and insets (`5–13`).
3. `vectorize.py` — full-ink threshold (`205`), morphological closing (`5` base, `7` Map 12, `13`
   `1"=100'` insets), surgical match-line/whiteout seals (`data/roxbury/work/seal_lines.json`),
   and road/container filtering.
4. `ocr_labels.py` — local `glm-ocr` (`<= 4` workers) on cropped parcel images; retry hallucinations
   scrubbed strictly to clean first-pass reads, plus visual verification of major parcels in
   `data/roxbury/work/manual_overrides.json` (including cross-sheet P/O continuations `PO:3-5`,
   `PO:3-28`, `PO:1-11`, `PO:1-12` and base-sheet `M12` cutout removal).
5. `clip_merge.py` — inset priority masking, proximity-guarded dissolve of multi-part/P/O lots,
   interior-hole sliver guard, zero-overlap planar partition in UTM and final WGS84 7-dp polish,
   and clip to the TIGER Roxbury town boundary.
6. `validate.py` — independent QA metrics, `qa/roxbury/validation_report.json`, and
   `qa/roxbury/final_parcels_vs_tiger.png`.
7. `load_db.py` — loads `output/roxbury/parcels.geojsonl` into `acquire.roxbury_me`.

## Caveats & Follow-up

- No public tax commitment book is available online, so parcels carry digitized geometry,
  `parcelid`, `map`, `lot` (where cleanly read/verified), and `calcacres` without owner/valuation
  attributes. Obtaining a tax commitment book from the Roxbury Town Office would allow linking
  owner, land/building value, and deeded acreage.
- Only clean first-pass `glm-ocr` reads and visually verified `manual_overrides.json` entries are
  retained (`399/1,028` parcels labeled = `24,331.5 / 26,000.3 ac`, **`93.6%`** of total digitized
  area); remaining smaller unlabeled fragments (`_U###`) are chiefly minor inset lots, river/road
  triangles, or cross-sheet edge pieces.
- A narrow (~200 m) horizontal seam along the `M1/M4` match line reflects slight 1983 Sackett &
  Brake sheet-edge survey divergence relative to TIGER when both sheets are scale-locked to their
  printed bars; Ellis Pond (`~919 ac` TIGER) accounts for most of the remaining unparceled interior
  area (`26,000.27 ac` digitized / `28,241.48 ac` TIGER = `92.06%`). One tiny interior hole remains
  in the post-clip check after preserving exact disjoint inset-lot boundaries (`0` overlaps > 1 m²
  in both Shapely and PostGIS).
