# Otisfield, ME — Plat Map Digitizer

Turns the **Town of Otisfield, Maine** tax maps (John E. O'Donnell & Associates,
1969 property map lineage, 2026 revision PDFs) into **georeferenced parcel
geometries** joined to the **FY2027 Real Estate Tax Commitment Book** (2026
assessment year, committed `08/05/2026`), anchored to the U.S. Census TIGER 2024
county subdivision (`cousubfp=55960`, GEOID `2301755960`, Oxford County),
AREAWATER mask, and road network, and loaded into PostGIS table
**`acquire.otisfield_me`**.

> **Accuracy caveat.** These tax maps carry **no embedded georeferencing** (no
> GCPs, no coordinate grid ticks, no `/GEO`). Placement is anchored via
> `tax_roll_2027.json` `situs_addr` streets joined to TIGER 2024 roads,
> AREAWATER shorelines, and per-sheet verified north-arrow rotations, with
> minimal land-snapping shifts on lakeshore urban sheets. Output is a digitized
> approximation suitable for visualization and aggregate analysis, **not
> survey-grade**.

---

## Source data

- **Tax maps:** <https://jeodonnell.com/cama/otisfield/> — **37 PDFs** on
  `jeo-cama-files.s3.amazonaws.com/otisfield/` (`Otisfield 2026 <sheet>.PDF`;
  `R02` is `.pdf`), all uploaded `2026-06-17` (verified zero size diffs on S3
  `2026-12-27`), plus `Otisfield 2026 Overall_Zoning` saved for reference:
  - `Cover`, `Index`
  - **13 rural sheets** `R01`–`R13` (`1 in = 500 ft`)
  - **22 urban sheets** `U01`–`U21` + `U09A` (`1 in = 100 ft`, **except `U20`
    and `U21` = `200 ft`** — `U20` was flattened RGB without `/Measure` and
    was corrected from 100 to 200 ft/in via its printed scale bar and a
    `4.08×` acreage-ratio verification)
- **Two raster classes:** crisp 1-bit CCITT linework (sparse vector text +
  `/Measure` scale dict) vs **16 flattened RGB scans** (`R12`, `U02`–`U05`,
  `U07`, `U09A`, `U11`–`U16`, `U18`–`U20`; 200 dpi native, OCR-only).
- **Real Estate Tax Commitment Book:**
  `data/otisfield/reference/2027_RE_Commitment.pdf`
  (<https://otisfieldparcelreview.org/docs/2027_RE_Commitment.pdf>, 344 pages,
  TRIO print date `09/23/2026`, tax rate `9.600` mills, FY2027 / 2026 assessment
  year, committed `08/05/2026`). Cross-checked dollar-for-dollar against the
  signed 2026 Municipal Tax Rate Calculation Standard Form
  (`Otisfield_2027_SIGNED_Commitment_papers.pdf`, Line 1 = `$696,016,355`, rate
  `0.009600`).
  - **Reconciliation (344/344 pages, 0 mismatches, exact grand total):**
    - Accounts: **1,956 unique** (1,953 with map/lot + 3 town-wide utility
      accounts totaling `$18,269,130`: CMP `213`, CMP `214`, Portland Natural
      Gas Transmission `1599`)
    - Land: `$401,671,395` | Building: `$319,986,987` | Exempt: `$25,642,027`
    - Taxable Assessment: **`$696,016,355`** (`$677,747,225` mapped)
    - Tax: **`$6,681,756.90`** | Deeded Acres: `24,434.9 ac`
- **Census reference:** TIGER 2024 `tl_2024_23_cousub` (`COUSUBFP=55960`,
  GEOID `2301755960`), `ALAND = 103,412,686 m²` (`25,553.8 ac`),
  `AWATER = 11,178,247 m²` (`2,762.2 ac`, `9.75%` water), Oxford County
  `tl_2024_23017_areawater`, and `tl_2024_23017_roads` (clipped to Otisfield).

---

## Pipeline (`src/me_otisfield/`)

```
download → render → calibrate → parse_tax_roll → index → vectorize → labels → labels_glm → georeference → validate → render_qa → build_app → load_db
```

Key upgrades over the June 2026 baseline:
1. **`parse_tax_roll.py`** — parses all 344 pages of `2027_RE_Commitment.pdf`
   with exact page-total and final-total reconciliation (`0` mismatches, `0`
   duplicate accounts, `0` duplicate parcelids, `taxyear=2026`).
2. **`calibrate.py` / `config.py`** — verified `U20 = 200 ft/in` (scale bar +
   `4.08×` acreage check; baseline had `U20` at `100 ft/in`, off by `4×` area).
3. **`vectorize.py`** — fixed neatline detection (baseline fell back to
   `y1=6192` on 15 sheets, clipping the bottom ~9% of parcels), raised
   `INK_THRESH=200` on flattened RGB scans so anti-aliased linework stays
   watertight, switched to wall-enhanced distance-surface watershed at 150 dpi
   with adaptive core necks (fixing `U11` from `21` → `115` parcels and `U02`
   from `22` → `48` waterfront lots; pre-assembly total `2,235` → **`3,711`**),
   added urban-aware lot floors (`0.04 ac`, `9 ft` sliver halfwidth), and
   guarded interior holes against slivers.
4. **`labels_glm.py`** — reuses PDF vector text + cached Tesseract tokens
   (`labels.py`), canonicalizes lot IDs against the commitment-book catalog,
   guards dropped-decimal acreages (e.g., U09 `.52 AC` vs `52 AC`), and runs
   targeted local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, `<= 3`
   concurrent workers, cached in `work/<sheet>.glm_cache.json`) on unlabeled
   parcel crops. Roll matches jumped from `549` → **`1,412 / 1,945` (`72.6%`)**
   pre-assembly.
5. **`index.py` / `georeference.py`** — replaced broken Index bbox fractions
   (which placed `U02`–`U10` 1–2 km off in Oxford/Thompson Lake) with
   TIGER-road/AREAWATER centers joined via commitment-book `situs_addr`,
   individually verified per-sheet north-arrow rotations (`U02 = 110°`,
   `U12 = -68°`, `U13 = -78°`, `U16 = 4°`, `U18 = 4°`, etc., rural `45°`),
   minimal land-snapping shifts on lakeshore urban sheets (`data/otisfield/georef/centers_refined.json`),
   urban-over-rural assembly with roll-matched priority on seams (no blind
   rural Voronoi walls dropping matched seam parcels), land-only gap-fill
   excluding Thompson Lake and all ponds, strict planar 0-overlap cleanup, and
   `set_precision` + `make_valid` EPSG:4326 export.
6. **`validate.py` / `render_qa.py` / `load_db.py`** — strict `> 1 m²` overlap
   check, hole-sliver audit, `PathPatch` compound-ring QA render
   (`qa/otisfield/final_parcels_vs_tiger.png`), and PostGIS load to
   `acquire.otisfield_me` (`id integer PRIMARY KEY`, `geom geometry(MultiPolygon, 4326) NOT NULL`).

---

## Results (`2026-12-27`)

See `qa/otisfield/validation_report.json` and
`qa/otisfield/final_parcels_vs_tiger.png`.

| Metric | Value |
|---|---|
| DB table | `acquire.otisfield_me` |
| Parcels loaded | **3,029** (`id` 1..3029, unique integer PK) |
| Invalid / empty / multipart / hole slivers | **0 / 0 / 0 / 0** |
| Overlaps `> 1 m²` | **0** (`0.0 m²`) |
| Duplicate `parcelid`s / boilerplate owners | **0 / 0** |
| Containment inside TIGER cousub | **99.953%** |
| Land coverage (excl. water) | **92.21%** (`23,574.8 ac` sum geodesic = **92.26%** of `ALAND`) |
| Linked tax-roll accounts | **1,358 / 1,953** mapped (**69.53%**; **69.43%** of 1,956 total; 1,351 primary + 7 secondary) |
| Linked assessed value | **`$485,940,425`** (**71.70%** of `$677,747,225` mapped; **69.82%** of `$696,016,355` total) |
| Tax year | **2026** (FY2027 commitment, committed `08/05/2026`) |
| Area reconciliation vs `taxacres` (n=1,260) | median ratio **0.755**, mean **1.113**, 39.8% within ±25% |
| Area reconciliation vs printed map label (n=952) | median ratio **0.812**, mean **0.844**, 46.5% within ±25% |
| With lot id / map acreage / taxacres | 1,481 / 952 / 1,260 |
| Viewer | `output/otisfield/viewer.html` |

---

## Run

```bash
cd src/me_otisfield
python3 parse_tax_roll.py       # 344-page FY27 RE commitment -> work/tax_roll_2027.json
python3 calibrate.py            # /Measure + verified U20=200 ft/in override
python3 index.py                # TIGER road/water anchored centers + per-sheet rotations
python3 vectorize.py            # 150-dpi distance-surface watershed -> 3,711 polys
python3 labels_glm.py           # cached OCR + roll-aware matching + local glm-ocr (<=3 workers)
python3 georeference.py         # place, seam priority, land gap-fill, 0-overlap, roll join
python3 validate.py             # qa/otisfield/validation_report.json
python3 render_qa.py            # qa/otisfield/final_parcels_vs_tiger.png
python3 build_app.py            # output/otisfield/viewer.html
PGHOST=graybase PGDATABASE=landstats PGUSER=claude python3 load_db.py
```

---

## Direct Gemini Vision Re-Digitization (`2026-12-27`, live)

Replaced the jagged 150-DPI watershed + unbounded `4.0 m/px` Voronoi output (`3,029` polygons, `554` sharp spikes `< 25°`, `69.5%` linked, `w_cov = 38.30`) with direct Gemini vision reading across all **35 parcel sheets** (`R01–R13` at `500 ft/in`, `U01–U19`/`U09A` at `100 ft/in`, `U20`/`U21` at `200 ft/in`, rendered at 300 DPI via `prep_direct.py`, traced with `direct_helper.py`, assembled via `assemble_direct.py` with `U03/transform_inset.json`, `P/O` cross-sheet mapping, and preservation of all 8 Thompson Lake islands).

- **DB table:** `acquire.otisfield_me` — **`2,004` rows**, `0` invalid, `0` empty, `23,992.8 ac` (`93.93%` of ALAND)
- **Live `publish.parcel_layer` / `publish.parcel_cousub_coverage` (`2301755960`):** `w_cov` **`38.30` → `66.00` (`+27.70`)**, `2,004` rows, `0` invalid, `0` missing `ownertype` (`1,918/1,918`), `taxyear = 2026`
- **Geometry & alignment:** `8.2` verts/poly (`16,371` verts vs `35,925`), `99.774%` unclipped TIGER containment, `98.61%` E911 ≤ 15 m (`88.7%` inside), area ratio median **`0.9777`** (`77.51%` ±25%, `n = 1,796`)
- **FY27 roll reconciliation:** **`1,946 / 1,953` (`99.64%`)** mapped accounts linked (excl. 3 town-wide utilities), **`$677,741,345 / $677,747,225` (`100.00%`, only `$5,880` unlinked)** assessed value (primary + secondary JSONB incl. `-ON` / `-LEASE` / unmapped sub-accounts)
- **Automated scripts upgraded:** `vectorize.py` (native 300 DPI, `drop_isolated_symbols`, Leeds container area-ratio guard) and `georeference.py` (`shared.plat_cleanup.build_shared_arc_coverage`, `1.5 m/px`, `d_max = 15 m`).
- **QA:** `qa/otisfield/final_parcels_vs_tiger.png`, `qa/otisfield/direct_zoom_panels.png`, `qa/otisfield/validation_report.json`.
