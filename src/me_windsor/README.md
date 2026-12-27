# Windsor, ME — Plat Map Digitizer

Re-digitizes the Town of Windsor, Maine (`geoid=2301186165`, Kennebec County `23011`,
`cousubfp=86165`) **2025/Jan-2026 tax maps** (`Windsor-2025-*.pdf`, 12 rural sheets
`R01–R12` + 5 urban enlargement sheets `U01–U05`), georeferences every sheet directly
against **Maine E911 address points** (`MAP_BK_LOT` + situs addresses), enriches parcel
labels via **vector text + selective local `glm-ocr` + Tesseract fusion**, joins the
**2026–2027 Real Estate Tax Commitment Book** (`2027-CommitmentBook.pdf`, FY27,
taxyear `2026`), enforces strict topology (0 invalid, 0 overlaps > 1 m², 0 duplicate
`parcelid`s), and loads **`acquire.windsor_me`**.

## Sources

- **Tax Maps (latest published):** <https://windsor.maine.gov/town-of-windsor-tax-maps/>
  (`Windsor-2025-{Index,Overall,R01..R12,U01..U05}.pdf`, uploaded `2026-01-27`).
  Each sheet is a `2160×1728 pt` AutoCAD Map 3D plot with embedded 1-bit CCITT raster
  linework (~600 dpi) and rectilinear `/Measure` `/RL` scale rulers (NO embedded `/GEO`
  projection). Rural scale is `1"=500'` (printed legend erroneously reads `1"=400'`;
  `R06` has a degenerate `/Measure` ruler so it falls back to `500'`). Urban scale is `1"=100'`.
- **Tax Commitment Book (FY27):**
  <https://windsor.maine.gov/wp-content/uploads/2026/09/2027-CommitmentBook.pdf>
  (dated `2026-09-18`, 294 pages, 1,687 unique accounts, tax rate `9.900` mil).
  Reconciles to **$0.00** against Final Totals across all 294 pages:
  Land `$340,476,700`, Building `$291,167,500`, Exempt `$35,037,200`,
  Total Taxable `$596,607,000`, Tax `$5,906,409.30`.
- **Ground Control & Reference:**
  - Census TIGER 2024 county subdivision (`tl_2024_23_cousub.shp`, `2301186165`):
    `ALAND = 89,732,632 m²` (`22,173.4 ac`), `AWATER = 2,271,316 m²`, total `22,734.7 ac`.
  - Maine E911 Addresses (`Maine_E911_Addresses_Feature`): 1,246 Windsor points
    (1,189 matched to FY27 `parcelid`s with 0 points exceeding 150 m spread).
  - Maine E911 Roads (`Maine_E911_Roads_Feature`) & Maine Lakes (`MaineLakes`).
  - Note: Windsor is absent from `Maine_Parcels_Organized_Towns` (0 rows).

## Pipeline (`src/me_windsor/`)

| Script | Role |
|---|---|
| `config.py` | Central paths (`data/windsor/`, `output/windsor/`, `qa/windsor/`), URLs, CRS, DB table |
| `parse_tax_roll.py` | Parses `2027-CommitmentBook.pdf` with exact page- and final-total reconciliation |
| `e911_gcps.py` | Matches Maine E911 address points to FY27 `parcelid`s (`1,189` GCPs) |
| `vectorize.py` | Hybrid multi-scale Euclidean disk-closing polygonizer (`100 dpi` primary + `50 dpi` leak recovery; rescues `+972.9 ac` on `R06`, `+132.1 ac` on `R10`, `+78.0 ac` on `R12`) |
| `glm_ocr.py` | Selective cached `glm-ocr` runner (`max_workers=3`) with markdown/HTML/boilerplate scrubbing and inline lot/owner/acreage parsing |
| `georef_and_link.py` | `init` (E911 RANSAC rigid fit locked to `/Measure` scale), `ocr` (selective `glm-ocr`), `build` (refined 17/17 sheet fit, FY27 roll linking + owner/acreage fallback, `-TDS`/`-T` secondary-account rollup, open-matchline recovery for `R04-51` and `R07-27`, priority overlap removal, `cousub` clip, post-rounding validity/overlap cleanup) |
| `validate.py` | Topology, overlaps > 1 m², geodesic containment/coverage, tax roll linkage, and area reconciliation → `qa/windsor/validation_report.json` |
| `plot_qa.py` | Renders `qa/windsor/final_parcels_vs_tiger.png` with `matplotlib` `PathPatch` + `Path([exterior, *interiors])` |
| `load_db.py` | Loads `output/windsor/parcels.geojsonl` into `acquire.windsor_me` (`id integer PRIMARY KEY`, valid `MultiPolygon EPSG:4326`, gist/btree indexes) |

## Final Results (`qa/windsor/validation_report.json`)

- **Parcels loaded (`acquire.windsor_me`):** `2,340` (`id` 1..2340, unique `id`, 0 invalid, 0 empty, 0 bad SRID, 0 duplicate `parcelid`s)
- **Georeferencing:** 17/17 sheets locked via `e911_ransac` (15/17 rural/urban sheets at `0.0 m` median point-to-polygon error; `U03` `3.3 m`, `R02` `5.0 m`)
- **Coverage:** `18,910.5 ac` (`85.28%` of TIGER `ALAND` `22,173.4 ac`), **`100.0%` containment** inside `2301186165`
- **Topology (Shapely/GEOS):** `0` invalid geometries, `0` overlaps > 1 m² (`0.0 m²` total)
- **Tax-roll linkage (FY27, `taxyear=2026`):**
  - `1,060 / 1,653` unique parcelids linked (`64.1%`)
  - `1,146 / 1,687` total accounts linked including 85 rolled-up `-TDS`/`-T` secondary accounts (`67.9%`; e.g., CMP's `$208,680,000` `R06-43-TDS` substation rolled up onto `R06-43`)
  - **`$467,257,700 / $596,607,000` assessed value linked (`78.3%`)**
- **Area reconciliation (unclipped linked parcels, n=1,040):** median ratio `0.826`, median abs. error `20.4%`, `57.9%` within ±25%

## Known limitations

- The underlying 1976 O'Donnell linework has no coordinate ticks; although E911 RANSAC places each sheet accurately (0–5 m median point-to-polygon error), individual parcel edges retain raster/scale tolerances.
- Two large open-matchline tracts were recovered morphologically from enclosed `cousub - (parcels ∪ lakes)` voids with near-exact tax-roll areas: `R04-51` (`1,610.4 ac` vs `1,632.0 ac` State of Maine, adjacent to `R03-34`) and `R07-27` (`846.4 ac` vs `861.0 ac` Fforde).
- Major remaining unlinked accounts are linear/unmapped utilities (`R06-13` MEPCO `$11.97M`, `R00-0-NECEC` `$9.0M`, `R00-0` pipeline `$3.68M`) and parcels whose small raster labels or open borders lacked a unique E911/OCR match.
- PostGIS reports 2 boundary-touch slivers (`1.14–1.15 m²`) after `4326→26919` transform/geography rounding where GEOS reports `0.0 m²`.
