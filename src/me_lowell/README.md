# Lowell, Maine (`me_lowell`)

Digitizer for the **Town of Lowell, Maine** (Penobscot County, `county_geoid=23019`,
cousub `2301941435`) 2021 scanned James W. Sewall Co. tax maps (`map01.pdf` ..
`map14.pdf`), linked to the **2026 Real Estate Tax Commitment Book** (mil rate
`11.300`), and loaded into **`acquire.lowell_me`**.

## Sources

- Official website: <https://lowellme.org/>
- Tax maps page: <https://lowellme.org/tax-info/>
  - 14 single-page 1-bit B&W scanned PDFs (`TOSHIBA e-STUDIO2510AC`, 17"x11"
    tabloid, `3392x2192` native px, dated `APR 1 - 2021`, James W. Sewall Co.,
    Old Town, ME):
    - `map01.pdf` (town overview + `12A` inset, `23` large rural lots)
    - `map02.pdf` .. `map06.pdf` (`1"=500'` main sheets + `P/O 2-32` inset)
    - `map07.pdf` (`1"=200'` Cold Stream Pond / Webb Cove West)
    - `map08.pdf` .. `map11.pdf` (`1"=400'` Cold Stream Pond, Lincoln/Burlington)
    - `map12.pdf` (`1"=200'` North Shore Estates, Escutarsis Pond)
    - `map13.pdf` (`1"=200'` West Shore Estates + circular inset lots `17`/`18`)
    - `map14.pdf` (`1"=100'` Spruce Point Estates, Escutarsis Pond)
- 2026 Real Estate Tax Commitment Book (ActiveReports 11 / TRIO, 115 pp):
  <https://lowellme.org/download/198/2026-committment-documents/1770/2026-commitment-book.pdf>
- Reference layers: `public.scratch_me_cousub` (`2301941435`, `25,744.24 ac`
  geodesic / `25,724.66 ac` planar UTM), `tiger_data.me_edges` (`317` roads,
  `52` hydro edges), `tiger_data.me_faces` (`21` water polygons).

## 2026 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact penny-for-penny match against printed `Final Totals` (`0` page mismatches):

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 633 (`631` w/ map-lot) | 633 (`631` w/ map-lot) | Exact |
| Land | $47,798,139 | $47,798,139 | Exact |
| Building | $64,202,694 | $64,202,694 | Exact |
| Exempt | $3,273,265 | $3,273,265 | Exact |
| Total Assessment | $108,727,568 | $108,727,568 | Exact |
| Tax (`11.300` mil) | $1,228,621.47 | $1,228,621.47 | Exact |

Only 2 accounts lack a map-lot: `acct 606` (`VERSANT POWER`, `$1,384,809`
town-wide utility) and `acct 418` (`DELTORTO, JOSEPH`, `62 WEBB COVE DRIVE`,
`0.81 ac`, `$681,537`). Space-separated (`013 003`, `011 021C`, `008 008A`,
`011 018-3 ON`) and multi-lot shorthand (`004-,25,26,27,`, `004-001&002`,
`006-002 & 028`, `006-008 & 024`, `002-018&019`, `010-011&011B`) notations are
normalized cleanly.

## Pipeline & georeferencing

1. **`rectify.py`** detects each sheet's outer neatline quad via Huber line
   fitting and perspective-warps to canonical `2640x2140` px.
2. **`georef.py`** fits a 4-DOF similarity transform per sheet into `EPSG:26919`
   (UTM 19N) seeded by verified road-intersection/town-corner GCPs and refined
   via inverse-Chamfer projection of TIGER roads, town boundary, and pond
   shorelines (e.g. `map04`: `3.9 m`, `map03`: `6.1 m`, `map02`: `9.1 m`,
   `map14`: `12.1 m`, `map07`: `13.8 m` median Chamfer error). `map10` is
   seam-anchored directly to `map11` + TIGER (`Lincoln`, `James Jipson Rd`,
   `Greenbush Ln`, `Cold Stream Pond`). Inset transforms are registered separately
   for `01_inset` (`12A`, `12.55 ac`) and `13_inset` (lots `17`/`18`).
3. **`vectorize.py`** + **`seal_and_reocr.py`** close 1-bit scan gaps and run
   local `glm-ocr` (`<= 4` workers) on extracted white-basin polygons.
4. **`build_all_sheets.py`** builds verified per-sheet `fixed.json` files
   (dissolving multi-part lots, including `P/O 5-11`/`P/O 5-12` from `map04` and
   `P/O 10-6` from `map09`, and visually verifying all 14 sheets in
   `qa/lowell/verified/mapXX_verified.png`).
5. **`clip_merge.py`** dissolves cross-sheet partials, enforces strict
   zero-overlap priority trimming (including post-`set_precision` rounding pass)
   and an interior-hole sliver guard (`< 120 m²`), and joins 2026 tax-roll
   records without double-counting.
6. **`validate.py`** verifies geometry, topology, coverage, containment, and
   tax-roll linkage, writing `qa/lowell/validation_report.json` and
   `qa/lowell/final_parcels_vs_tiger.png`.
7. **`load_db.py`** loads `acquire.lowell_me` (`id integer primary key`,
   `MultiPolygon` `EPSG:4326`, GiST + attribute indexes).

## Outputs

- `output/lowell/parcels.geojsonl` — merged final parcels
- `output/lowell/sheets/map_{01..14}.geojsonl` — per-sheet GeoJSONLs
- `output/lowell/tax_roll_2026.json` — reconciled 2026 commitment book
- `output/lowell/reconciliation_2026.json` — unlinked accounts report
- `qa/lowell/validation_report.json` — validation metrics
- `qa/lowell/final_parcels_vs_tiger.png` — final full-town QA plot
- Postgres table: **`acquire.lowell_me`**

## Caveats & follow-up

- **Post-2021 subdivisions / small unclosed camp lots:** `2-6-003..013` (11
  Chickadee Ln lots created after the April 2021 scan), tiny Escutarsis Pond
  shoreline camp lots on `map06` (`9..22`, `29..34`, `8A..8F`), tiny Webb Cove
  camp lots on `map10` (`23-3..23-12`, `24-A01..A04`), and `11-18A..18D` remain
  unlinked in `reconciliation_2026.json` (plus `acct 606` utility and
  `acct 418` missing map-lot).
- **TIGER Enfield town line:** Along Cold Stream Pond (Maps 8, 9, and 10),
  Census TIGER places the Enfield/Lowell line ~150–250 m east of the Sewall
  tax-map line; sheets are registered to TIGER roads and pond shorelines.
- **Unmapped parcels / acreage notes:** `map02` `2-5`/`2-45`, `map04` `4-26`/`4-27`
  (merged into `4-25` in the 2026 roll as `004-,25,26,27,`), and `map13` `13-14`
  reflect minor map-vs-roll differences. A follow-up pass could hand-digitize
  the remaining ~100 tiny camp lots on `map06`/`map02`/`map03`/`map10` and fill
  the remaining `map01` swamp/interior-road gaps.

## Repro

```bash
python3 src/me_lowell/parse_tax_roll.py
python3 src/me_lowell/rectify.py
python3 src/me_lowell/georef.py
python3 src/me_lowell/vectorize.py
python3 src/me_lowell/ocr_labels.py
python3 src/me_lowell/seal_and_reocr.py
python3 src/me_lowell/build_all_sheets.py
python3 src/me_lowell/clip_merge.py
python3 src/me_lowell/validate.py
python3 src/me_lowell/load_db.py
```
