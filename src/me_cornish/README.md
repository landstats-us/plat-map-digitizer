# Cornish, ME — Plat Map Digitizer

Turns the Town of Cornish, Maine **2024 tax maps** (15 parcel sheets: `R01`–`R08`
rural `1″=500′` and `U01`–`U07` urban `1″=100′`) into **georeferenced, topologically
clean parcel geometries** joined to the **2026 Real Estate Tax Commitment Book**,
and loads them into `acquire.cornish_me` on `graybase/landstats`.

## Sources & Vintage

- **Tax Maps (2024):** <https://www.cornishme.com/2024-tax-maps/>
  (`https://www.cornishme.com/wp-content/uploads/2024/09/Cornish-2024-<sheet>.pdf`,
  18 sheets including Cover/Index/Overall).
  - Checked town site WordPress REST API (`pages` & `media`): no 2025 or 2026 PDF
    tax maps are published.
  - On 2026-11-02 the town posted a new AxisGIS link (`https://www.axisgis.com/CornishME/`),
    which loads Google reCAPTCHA and references a private/inaccessible ArcGIS Online
    web map (`13cefeab647e4f9a9a33c08089df1c21`). Maine GeoLibrary parcel services
    (`Maine_Parcels_Organized_Towns`) do not include Cornish (adjacent towns only:
    Hiram, Baldwin, Limington, Limerick).
  - Inspection of all 18 2024 PDFs confirmed zero embedded `/GEO` viewports;
    1-bit AutoCAD raster sheets carry `/VP` + `/Measure` (no vector parcel paths),
    and flattened RGB sheets (`R04, R07, U02, U04, U06, U07, Cover, Index, Overall`)
    carry a single raster image only.
- **Tax Commitment Book (2026):**
  <https://www.cornishme.com/wp-content/uploads/2026/07/2026-Real-Estate-Commitment-Book.pdf>
  (190 pages, generated `2026-07-16`, committed `2026-08-01`, mill rate **$10.25/$1,000**).
  - Note: ActiveReports erroneously prints `"2026 PERSONAL PROPERTY"` in the running
    header, though the title (`Real Estate Tax Commitment Book - 10.250`) and body
    contain Land, Building, Acres, and Map-Lot real estate accounts.
  - Parsed and reconciled **exactly** across every page total and final total:
    - Accounts: **1,043** (0 missing map-lot, 0 duplicates, 0 arithmetic errors)
    - Land: **$85,454,700**
    - Building: **$209,528,300**
    - Exemptions: **$21,915,000**
    - Total Assessed Value: **$273,068,000**
    - Total Tax: **$2,798,949.50**
    - Deeded Acres: **13,865.98 ac**
- **Reference Boundary & Roads:** TIGER `cousub` (`cosbidfp=2303114485`,
  `ALAND = 57,434,675 m² = 14,192.4 ac`, geodesic area = `14,317.5 ac`),
  `combine.overturemaps_road` (353 segments in Cornish + buffer), and
  `tiger.edges` (`hydroflg='Y'`, 117 segments).

## Pipeline (`src/me_cornish/`)

### Base Raster Pipeline (reused outputs in `data/cornish/raster/` & `work/`)
- `download.py` — fetch 2024 PDFs + extract TIGER cousub
- `render.py` — render sheets @400 dpi + detect neatline
- `calibrate.py` — read `/Measure` plot scale (rural 500′, urban 100′)
- `vectorize.py` — road-sealing watershed polygonization
- `labels.py` — vector text + Tesseract baseline tokens

### 2026 Upgrade Pipeline
1. **`parse_tax_roll.py`** — parses `2026-Real-Estate-Commitment-Book.pdf` via
   `pdftotext -layout` with per-page and grand-total reconciliation into
   `data/cornish/tax_roll_2026.json`.
2. **`georef_roads.py`** — anchors all 15 sheets to exact named road intersections
   from `combine.overturemaps_road` and chamfer-matches road/river corridors against
   Overture roads + TIGER hydrography across each sheet's true north-arrow rotation
   (`-46°` to `+30°`, fixing the old `[-4°, +4°]` limit and piled-up urban priors).
   Writes `data/cornish/georef/placement.json` + `qa/cornish/georef/roads_fit_{all,urban}.png`.
3. **`build_fabric.py`** — applies `placement.json` (`scale_adj` included), drops
   `RETR_EXTERNAL` background wrapper slabs produced by `cv2.findContours` (polygons
   containing `>= 3` smaller polygons totaling `>= 25%` of area, or `>= 2` totaling
   `>= 60%`), restores `R01-10` (685 ac), gives **urban sheets strict priority over
   rural sheets**, clips strictly to TIGER cousub, strips interior-hole slivers `< 50 m²`,
   and repairs/carves rounding overlaps after 7-decimal WGS84 rounding.
4. **`label_glm.py`** — runs local `glm-ocr` (`PROMPT = "Text Recognition:"`,
   pure-white exterior masking, blank-interior skip, `<= 3` concurrent workers,
   incremental cache at `data/cornish/work/glm_ocr_cache.json`) across `2,018`
   OCR-eligible parcel crops.
5. **`join_and_qa.py`** — strips edge dimension tokens (`100'`, `175'±`), road names,
   and match-line labels (`R-1`, `U-2`, `M.L.`), normalizes OCR quirks (`"10 C"`→`"10C"`,
   `"IOC"`→`"10C"`), drops non-parcel polygons (`Haley Pond`, river corridors, boilerplate
   margins, tiny unlabeled scraps), performs best-first 1-to-1 joining against the
   2026 commitment book with area-consistency guards (`split_part` secondary polygons
   keep `tax_account = NULL` / `total_value = NULL` so value is never double-counted),
   writes `output/cornish/parcels.geojsonl`, `output/cornish/area_reconciliation.csv`,
   `qa/cornish/validation_report.json`, and renders `qa/cornish/final_parcels_vs_tiger.png`
   via matplotlib `PathPatch` + `Path([exterior, *interiors])`.
6. **`load_db.py`** — loads `acquire.cornish_me` (`id integer PRIMARY KEY`,
   `geom geometry(MultiPolygon,4326) NOT NULL`, `ST_Multi(ST_CollectionExtract(ST_MakeValid(...), 3))`,
   GiST + B-tree indexes, `ANALYZE`) and verifies PostGIS invariants.

```bash
cd src/me_cornish
python3 parse_tax_roll.py
python3 georef_roads.py
python3 build_fabric.py
python3 label_glm.py
python3 join_and_qa.py
python3 load_db.py
```

## Validation & Results (`qa/cornish/validation_report.json`, verified in PostGIS)

- **Database table:** `acquire.cornish_me` (**2,069** rows, unique `id integer PRIMARY KEY`)
- **Invalid geometries:** **0** (both Shapely and PostGIS after `ST_MakeValid` on 1 self-intersection `id=553`)
- **Overlaps > 1 m²:** **0** (`0.0 m²` in both Shapely and PostGIS)
- **Duplicate primary `parcelid`s:** **0**
- **Geodesic area:** **12,957.9 ac** (`91.3%` of TIGER ALAND `14,192.4 ac`,
  `90.5%` of geodesic cousub `14,317.5 ac`; up from `81.3%` / `11,642.1 ac`)
- **TIGER containment:** **100.00%** (0 parcels mostly outside)
- **2026 Tax Roll Link:**
  - Linked accounts: **733 / 1,043 (70.3%)** — `exact`: 701, `acreage_unique`: 21,
    `norm_match`: 8, `ocr_fuzzy`: 3 (`split_part`: 108 non-value-bearing split polygons)
  - Linked assessed value: **$203,919,400 / $273,068,000 (74.7%)**
  - Linked owner boilerplate hits: **0**
- **Area reconciliation (`n=775`):** median ratio **0.932**, median abs error **12.4%**,
  **67.9%** within ±25%

## Known Limitations

- The 2024 PDFs remain the latest publicly accessible maps (the town's 2026-11
  AxisGIS viewer is reCAPTCHA-gated with a private ArcGIS item).
- `build_fabric.py` leaves genuine non-parcel spaces (Haley Pond, river corridors,
  wide road rights-of-way, and small open-boundary gaps) un-filled.

---

## Direct Gemini Vision Re-Digitization (`2026-12-27`, squashed)

Replaced the automated raster watershed output (`2,069` polygons, `733/1,043 = 70.3%` linked, `74.7%` value) with direct Gemini vision reading across all **15 parcel sheets** (`R01–R08` at `500 ft/in`, `U01–U07` at `100 ft/in`, 300 DPI via `prep_direct.py`, traced via `direct_helper.py`, assembled via `assemble_direct.py` including `P/O R03-31` + `P/O R01-34B` closing the central `159.4 ac` gap).

- **DB table:** `acquire.cornish_me` — **`1,026` rows**, `0` invalid, `13,199.7 ac` (`93.03%` of ALAND), squashed into `combine.parcel_squashed_23031` (pending York County `23031` publish with Parsonsfield + Newfield)
- **Geometry & alignment:** `8.1` verts/poly, `99.607%` unclipped TIGER containment, `98.64%` E911 ≤ 15 m (`92.61%` inside), area ratio median **`0.9783`** (`77.44%` ±25%)
- **2026 roll reconciliation:** **`1,025 / 1,043` (`98.27%`)** accounts linked, **`$271,118,600 / $273,068,000` (`99.29%`)** assessed value (`$270.30M` primary + secondary JSONB)
- **QA:** `qa/cornish/final_parcels_vs_tiger.png`, `qa/cornish/validation_report.json`.
