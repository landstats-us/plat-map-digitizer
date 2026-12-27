# Belmont, Maine (`me_belmont`)

Digitizer for the **Town of Belmont, Maine** (Waldo County, TIGER cousub
`2302704125`) 2026 Esri ArcMap GeoPDF tax maps (`Map_1_2026.pdf` through
`Map_5_2026.pdf` + `Index_2026.pdf`), linked to the **2026 Real Estate Tax
Commitment (by Name)** PDF.

## Sources

- Index & Tax Maps page: `https://belmontme.org/taxinformation`
- Maps: `Map_1_2026.pdf` .. `Map_5_2026.pdf` + `Index_2026.pdf` (Esri ArcMap
  10.6.1 GeoPDF, 36"×24" pages, `1" = 500'`, issued April 1, 2026)
- Tax Commitment Book (by Name):
  `https://belmontme.org/vertical/sites/%7BC19B53D7-544C-4F30-965E-E8ADF50EF747%7D/uploads/2026_RE_Tax_Commitment_-_Name.pdf`

## Key findings & pipeline design

1. **Embedded Esri GeoPDF georeferencing (sub-meter).** Unlike earlier scanned
   Maine towns in this repo, all 5 Belmont maps and `Index_2026.pdf` embed
   `/VP` `/Layers` `/Measure /Subtype /GEO` viewports in
   `NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet`. Affine residuals into UTM 19N
   (`EPSG:26919`) are **0.046–0.312 m**, calibrated scale is
   **`1" = 499.81–499.91 ft`** (`0.6001–0.6002 px/ft` at 300 DPI).
   > **Gotcha:** ArcMap `LPTS` uses top-down `y` (`ly=0` is north, `ly=1` is
   > south).
2. **Exact sheet clipping from `Index_2026.pdf`.** The `Map` layer of
   `Index_2026.pdf` contains the 5 exact vector sheet polygons (`IoU = 0.9484`
   against TIGER 2024 cousub, carving out Tilden Pond in the center).
   Clipping uses these official Index sheet polygons rather than TIGER 2024
   because Census TIGER shifts ~70–100 m inward at the NW corner
   (Belmont/Morrill/Searsmont), which would clip or delete real Belmont parcels
   on Joy Lane / White Pine Lane (`4-37-10`, `4-37-40`, `4-39`, `4-40-10`, etc.).
3. **Color-separated vectorization + blue-overprint repair.** Neutral dark ink
   (`gray < 185`, `sat < 45`, excluding blue) drops blue swamp hatching, brooks,
   and Tilden Pond shoreline while keeping thin `0.48 pt` anti-aliased parcel
   lines. ArcMap draws blue streams/swamps *on top of* black parcel lines, so
   `vectorize.py` repairs crossing gaps strictly inside `dilate(is_blue, 5)`.
   Non-parcel text-counter interior holes (`0`/`6`/`8`/`9` loops not enclosing
   another parcel) and elongated non-parcel trail slivers (`comp < 0.15`, e.g.,
   2 woods-trail cutouts inside `5-27`) are removed cleanly in `clip_merge.py`
   (**327** removed; only `3-50`'s genuine `3-50-10` enclave hole remains).
4. **OCR + visual verification across 5 concurrent sheet workers.** Lot labels
   and acreages are read by local `glm-ocr` (`http://localhost:8000/v1/chat/completions`),
   then cross-checked against `tax_roll_2026.json` per sheet and visually
   verified on 300 DPI source crops for every missing/duplicate/outlier lot.
5. **Multi-part dissolve & 1:1 tax-roll join.** 15 genuine multi-part lots
   (Z-hook/road-split parcels sharing the same `map-lot` label on Maps 1, 2,
   and 3) are dissolved into single `MultiPolygon` features so `parcelid` is
   unique and tax assessments are never double-counted. Secondary accounts
   (mobile homes, buildings on leased land, etc., e.g. Map 5 Lot `9`'s 38-unit
   mobile home park) are stored in `secondary_accounts` JSONB.

## 2026 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact dollar-for-dollar, penny-for-penny match against the PDF's printed
`Final Totals`:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 696 (631 distinct lots) | 696 (696 with map-lot) | Exact |
| Land | $31,256,432 | $31,256,432 | Exact |
| Building | $75,041,187 | $75,041,187 | Exact |
| Exempt | $7,198,613 | $7,198,613 | Exact |
| Assessment | $99,099,006 | $99,099,006 | Exact |
| Tax | $1,536,034.84 | $1,536,034.84 | Exact |

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **639** (0 duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Total area | **8,411.24 ac** (`95.52%` of 8,805.5 ac Index land; `92.63%` of 9,080.47 ac TIGER town) |
| Containment | **100.0000%** (Index 2026) / **98.8971%** (TIGER 2024) |
| Tax-roll linked parcels | **627 / 639** (all exact matches; 0 loose) |
| Distinct tax-roll lots linked | **627 / 631 (99.37%)** |
| Tax-roll accounts linked | **692 / 696 (99.43%)** |
| Assessment linked | **$98,965,535 / $99,099,006 (99.87%)** |
| Tax dollars linked | **$1,533,966.04 / $1,536,034.84 (99.87%)** |
| Area ratio (`calc_ac / book_ac`, n=628) | **med = 0.983**, p10 = 0.811, p90 = 1.112 (**89.5%** within ±25%) |

### By sheet

| Sheet | Parcels | Area (ac) / Sheet (ac) | Lots Linked | Accounts Linked |
|---|---:|---:|---:|---:|
| Map 1 | 134 | 1,541.0 / 1,621.8 | 133 / 134 | 136 / 137 |
| Map 2 | 99 | 1,864.7 / 1,946.5 | 96 / 98 | 97 / 99 |
| Map 3 | 158 | 1,887.8 / 1,978.9 | 151 / 152 | 160 / 161 |
| Map 4 | 152 | 1,750.8 / 1,833.5 | 151 / 151 | 165 / 165 |
| Map 5 | 96 | 1,367.0 / 1,424.9 | 96 / 96 | 134 / 134 |

### Remaining unlinked tax-roll accounts (4 / 696)

- `1-01-30-01` (0.03 ac, $540, `DOODY, PAUL C`): tiny sliver triangle inside `1-20`.
- `2-34-30-01` (1.10 ac, $83,928, `DYER, LARRY III`): no dividing line drawn on 2026 PDF (label sits inside `2-34`).
- `2-43-30-01` ($0, `Maine Coast Heritage Trust`): not labeled anywhere on Map 2.
- `3-19-23-01` (2.20 ac, $49,003, `Clark, Ben`): no dividing line drawn on 2026 PDF (label sits inside `3-19-20`).

### Notable source-map typos verified against tax roll

- Map 5 prints `37-20 / 14.17 AC` (west) **and** `37-20 / 5 AC` (south); tax roll confirms the west parcel is `5-37-30` (14.17 ac).
- Map 5 prints `11-10 / 34.5 AC` (farm field) **and** `12 / 34.5 AC` (road box); tax roll has no `5-11-10` — both belong to `5-12` (Bahner Farm, 34.5 ac).

## Outputs

- `output/belmont/parcels.geojsonl` — merged 639-feature newline-delimited GeoJSON
- `output/belmont/sheets/map_{1..5}.geojsonl` — per-sheet GeoJSONLs
- `qa/belmont/validation_report.json` — machine-readable validation metrics
- `qa/belmont/georef_sheets_vs_tiger.png` — GeoPDF Index sheet polygons vs TIGER 2024
- `qa/belmont/final_parcels_vs_tiger.png` — final 639 merged parcels vs TIGER 2024
- Postgres table: **`acquire.belmont_me`** (639 rows, `EPSG:4326` `MultiPolygon`, GiST + attribute indexes)

## Freshness & update audit (2026-12-27)

- All 8 PDFs on `https://belmontme.org/taxinformation` match local `data/belmont/raw/`
  byte-for-byte via SHA-256:
  - `2026_RE_Tax_Commitment_-_Name.pdf` (269,410 B, `Last-Modified: Mon, 24 Aug 2026 13:45:47 GMT`, created `2026-08-04`)
  - `2026_RE_Tax_Commitment_-_MapLot.pdf` (266,491 B, `Last-Modified: Mon, 24 Aug 2026 13:46:02 GMT`, created `2026-08-04`)
  - `Index_2026.pdf` (1,330,854 B, `Last-Modified: Mon, 30 Nov 2026 16:30:30 GMT`, created `2026-11-30`)
  - `Map_1_2026.pdf`..`Map_5_2026.pdf` (1,795,959–2,648,558 B, `Last-Modified: Mon, 30 Nov 2026 16:30:42–16:31:20 GMT`, created `2026-11-30`)
- Probed 2027 URLs (`Index_2027.pdf`, `Map_1_2027.pdf`, `2027_RE_Tax_Commitment_-_Name.pdf`, `2027_RE_Tax_Commitment.pdf`) -> HTTP 404.
- Checked `belmontme.org/revaluation` (2021 docs only), `/staffdirectory`, `/sitemap`,
  `http://hamlinassociatesinc.com/` (Belmont not listed), `jeodonnell.com` (no Belmont),
  ArcGIS Hub API & `gis.maine.gov` REST (no Belmont/Waldo parcel layer), and `www.jfryan.net` (DNS fail).
  `maineassessment.com`, `nmgis.com`, and `maine.gov/dacf/.../Belmont.shtml` returned HTTP 403 (not bypassed).
- Fixed interior-hole sliver guard in `clip_merge.py` (added compactness check `comp >= 0.15` for holes ≥ 2,000 m² containing no parcel), removing 2 elongated woods-trail cutouts inside `5-27` (3,470 m² `comp=0.0602` and 2,223 m² `comp=0.0639`; `5-27` `498.723 -> 500.131 ac`, `ST_NRings 3 -> 1`), re-ran `validate.py`, regenerated PathPatch hole-aware `qa/belmont/final_parcels_vs_tiger.png`, and reloaded `acquire.belmont_me` (`id integer primary key`).

## Running

```bash
python3 src/me_belmont/georef.py          # GeoPDF transforms + sheet polygons + 300 DPI PNGs
python3 src/me_belmont/parse_tax_roll.py  # Parse & reconcile 2026 commitment book
python3 src/me_belmont/vectorize.py --dbg # Vectorize all 5 sheets
python3 src/me_belmont/ocr_labels.py      # OCR lot labels & acreages via local glm-ocr
python3 src/me_belmont/clip_merge.py      # Merge, dissolve, join tax roll -> GeoJSONL
python3 src/me_belmont/validate.py        # Validate geometry, coverage, & linkage
python3 src/me_belmont/load_db.py         # Load acquire.belmont_me
```
