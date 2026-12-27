# Newport, Maine (`me_newport`)

Digitizer for the **Town of Newport, Maine** (Penobscot County, TIGER cousub
`2301949065`) pure born-digital vector **QGIS Qt 5.15.2** tax maps
(`Map_1.pdf`–`Map_32.pdf` + `Index_Map.pdf`, digitally updated thru April 1,
2025), linked to the **2026–2027 Real Estate Tax Commitment Book**.

## Sources

- Tax Maps page: `https://newportme.org/taxmaps` (`Index_Map.pdf`, `Map_1.pdf`–`Map_32.pdf`; page labeled "Updated January 2026", PDF `CreationDate` Jan 15–16, 2026, HTTP `Last-Modified` Jan 22, 2026; title block prints "Digitally updated thru April 1, 2025 by Eastern Mapping Services")
  - QGIS Qt 5.15.2 vector PDFs (no embedded GeoPDF, outlined vector text), `1" = 500'` (`Map_1`–`Map_12`) and `1" = 100'` (`Map_13`–`Map_32`)
- 2026–2027 Real Estate Tax Commitment Book (from `https://newportme.org/assessor`):
  `CommitmentBook_26-27.pdf` (415 pages, ActiveReports 11, PDF `CreationDate` Aug 12, 2026, HTTP `Last-Modified` Aug 17, 2026)

## Key findings & pipeline design

1. **Two-stage vector georeferencing (with rotated lakefront sheet solver).**
   `extract_all.py` extracts all `2,245` green parcel polygons from `Index_Map.pdf`
   and fits a similarity transform to TIGER `2301949065` (**`IoU = 0.98238`**,
   `1" = 1498.92 ft`, `theta = 10.289°`, `dx = 30.6 m`, `dy = 40.4 m`).
   - North-up sheets (`1–24`, `30–32`) lock rigidly onto the `Index_Map` fabric
     at `1" = 500'` (`1.06–1.47 m` median centroid error) or `1" = 100'`
     (`0.13–0.29 m`).
   - Rotated Sebasticook Lake shoreline sheets (`25–29`) automatically fall back
     to rigid 2D polygon-pair matching over `(theta, tx, ty)` with Procrustes
     refinement: `Map_25` (`-70.49°`, `0.21 m`), `Map_26` (`-70.50°`, `0.37 m`),
     `Map_27` (`-70.49°`, `0.32 m`), `Map_28` (`-15.73°`, `0.23 m`), `Map_29`
     (`-28.07°`, `0.22 m`).
2. **Vector extraction including PDF quad (`qu`) primitives + isolated glyph OCR.**
   QGIS exports `1,774` rectangular/4-sided parcel lots as PDF `qu` (Quad) items
   alongside `248k` line segments; extracting both and polygonizing at `0.15 pt`
   precision recovers the full parcel fabric cleanly. Dark-red outlined vector
   lot labels (`fill ~(0.66, 0.08, 0.08)`, `2,244` total) are rendered
   black-on-white individually and read via local `glm-ocr` with zero line or
   dimension clutter (`2,028/2,293 = 88.4%` first-pass match before sub-account
   attachment).
3. **5 concurrent subagents covering all 32 sheets** (`1–6`, `7–12`, `13–18`,
   `19–25`, `26–32`) audited every multi-label, unplaced, unlabeled, missing,
   extra, and area-ratio outlier against source PDF crops:
   - Split multi-label blocks along exact PDF dashed/historic lines (`2-28-4/5`,
     `2-26-1/22`, `2-62-2-A/2`, `2-62-3/62`, `2-61-4/1`, `3-27/28`, `4-17/17-1`,
     `6-20/20-1`, `29-9/10`).
   - Paired red lot-hook continuations across roads/corridors (incl. all 10
     south-of-Grove-Street parcels on `Map_22`, `Map_24 id=16` → `23-3`,
     `7-54-4`, `10-37`, `11-45-2`, `11-21-4`, `12-7A`, `2-14`, `5-1`, `5-4-1`,
     `6-47`).
   - Fixed PDF duplicate/swapped labels (`7-2-1/2-2`, `7-47-B/47-D`,
     `11-40/40-6`, `6-15-A`, `7-57`, `9-4-5`), extracted `10-43` RR vector
     polygon, labeled RR corridors `14-61` and `20-22`, and removed
     road/ROW/water/title-block artifacts.
   - Hyphen-normalized alpha suffixes (`17A` → `17-A`, `103A` → `103-A`, etc.)
     to match commitment-book keys.
   - Recorded **123** campground/MHP/building-only sub-accounts (`77` `1-14-*`
     Tent Village, `24` `4-21-*` Gilman MHP, `12` `14-36-*` Willow Dr MHP,
     `4` `18-16-*`, plus `2-22-5/9`, `2-42-2`, `4-34-4`, `15-60-1`, `18-77`).
4. **Dissolve, seam-sliver hole guard, unsplit deed attachments & WGS84 zero-overlap.**
   `clip_merge.py` dissolves **57** multi-part / cross-sheet lots, runs the
   non-parcel interior-hole guard (`area < 200 m²` or `compact < 0.25`; all 12
   remaining holes are real enclaves/islands/ponds `>= 295.7 m²`,
   `compact >= 0.30`), skips the coarse `1"=500'` twin `7-72` in favor of
   `1"=100'` `25-39` (`acct=664`, `025-039,007-072`), maps `acct=2674`
   (unparsed `map_lot_raw`, `214.0 ac` Palmer Rd) to `3-15` (`214.87 ac`),
   attaches 20 verified unsplit deed/post-map splits under `secondary_accounts`,
   uses exact canonical map-lot matching only (removing hyphen-stripping loose
   collisions that previously let `12-1-1` steal `acct=947` from `12-11` and
   attached unrelated `secondary_accounts` to `5-83`, `21-4`, and `23-5`),
   and enforces WGS84 7-dp zero-overlap (**0 overlaps**, `max = 0.00 m²`).

## 2026–2027 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact dollar-for-dollar, penny-for-penny match against PDF `Final Totals`:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 2,308 | 2,308 (2,294 distinct keys incl. `acct=2674` → `3-15`) | Exact |
| Land | $148,754,300 | $148,754,300 | Exact |
| Building | $340,039,600 | $340,039,600 | Exact |
| Exempt | $40,761,920 | $40,761,920 | Exact |
| Assessment | $448,031,980 | $448,031,980 | Exact |
| Tax | $7,661,350.60 | $7,661,350.60 | Exact |

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **2,183** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Total area | **18,213.72 ac** (`76.97%` of 23,663.10 ac TIGER town; Sebasticook Lake excluded) |
| TIGER 2024 containment | **99.5882%** (authoritative `Index_Map.pdf` frame preserved) |
| With lot label | **2,168 / 2,183 (99.3%)** |
| Tax-roll linked parcels | **2,139 / 2,183** (`2,148` exact, `0` loose) |
| Distinct lots linked | **2,149 / 2,294 (93.68%)** primary / **2,292 / 2,294 (99.91%)** incl. secondary (`30/32` sheets at 100%) |
| Accounts linked | **2,306 / 2,308 (99.91%)** |
| Assessed value linked | **$448,031,880 / $448,031,980 (100.00%)** (`$431,642,490` primary; only `$100` unlinked) |
| Tax linked | **$7,661,348.89 / $7,661,350.60 (100.00%)** (only `$1.71` unlinked) |
| Area ratio (`calc_ac / book_ac`, n=2,136) | **med = 1.006**, p10 = 0.837, p90 = 1.212 (`90.4%` within ±25%) |

### Unlinked accounts (2 / 2,308, totaling $100)

- `acct=343` (`004-023-010`, `0.06 ac`, `$100`, Libby Hill Rd): tiny unmapped parcel.
- `acct=2023` (`015-035`, `0.05 ac`, `$0`, `TOWN OF NEWPORT`, Main St): unmapped municipal strip.

## Outputs

- `output/newport/parcels.geojsonl` — merged 2,183-feature newline-delimited GeoJSON
- `output/newport/sheets/map_{1..32}.geojsonl` — per-sheet GeoJSONLs
- `qa/newport/validation_report.json` — machine-readable validation metrics
- `qa/newport/georef_sheets_vs_tiger.png` — first-pass georeferenced sheets vs TIGER 2024
- `qa/newport/final_parcels_vs_tiger.png` — final 2,183 merged parcels vs TIGER 2024
- Postgres table: **`acquire.newport_me`** (`2,183` rows, `EPSG:4326` `MultiPolygon`, GiST + attribute indexes)

## Running

```bash
python3 src/me_newport/parse_tax_roll.py  # Parse & reconcile 2026-2027 commitment book
python3 src/me_newport/extract_all.py     # Georef Index_Map + Map_1..32 + OCR red lot labels
python3 src/me_newport/clip_merge.py      # Dissolve lots, zero-overlap guard, join tax roll
python3 src/me_newport/validate.py        # Geometry, coverage & tax-roll linkage checks
python3 src/me_newport/load_db.py         # Load acquire.newport_me
```
