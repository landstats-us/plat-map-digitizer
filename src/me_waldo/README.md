# Town of Waldo, Maine — Tax Map & 2026 Commitment Book Digitizer

- **GEOID / COUSUBFP**: `2302779480` (Waldo County `23027`, Maine)
- **DB Table**: `acquire.waldo_me` (`id integer primary key`, `geom geometry(MultiPolygon, 4326)`)
- **Output**: `output/waldo/parcels.geojsonl`, `output/waldo/validation_report.json`
- **QA Plots**: `qa/waldo/waldo_parcels_qa.png` (hole-aware `PathPatch`), `qa/waldo/georef_full.png`, `qa/waldo/vectorize/map_1..6.poly.png`

## Sources & Vintage Verification (checked 2026-12-27)

Checked official website (`https://townofwaldomaine.com/downloads/` and WP-JSON media API `https://townofwaldomaine.com/wp-json/wp/v2/media?per_page=100`), plus `maineassessment.com`, `hamlinassociatesinc.com`, `nmgis.com`, `jeodonnell.com`, and Maine GeoLibrary. No newer maps or commitment book exist online; local copies match remote headers byte-for-byte:

| Source | URL | Remote Last-Modified | Bytes | SHA-256 (prefix) |
|---|---|---|---|---|
| Map 1 | `https://townofwaldomaine.com/wp-content/uploads/2026/10/1.pdf` | 2026-10-12 20:02:01 GMT | 5,242,400 | `06372224968e...` |
| Map 2 | `https://townofwaldomaine.com/wp-content/uploads/2026/10/2.pdf` | 2026-10-12 20:01:44 GMT | 4,792,614 | `012989857fbc...` |
| Map 3 | `https://townofwaldomaine.com/wp-content/uploads/2026/10/3.pdf` | 2026-10-12 20:01:53 GMT | 3,807,786 | `5f1e8cfb2dba...` |
| Map 4 | `https://townofwaldomaine.com/wp-content/uploads/2026/10/4.pdf` | 2026-10-12 20:01:35 GMT | 3,446,410 | `f3ea79dc317a...` |
| Map 5 | `https://townofwaldomaine.com/wp-content/uploads/2026/10/5.pdf` | 2026-10-12 20:01:17 GMT | 3,734,842 | `a270027ebc0b...` |
| Map 6 | `https://townofwaldomaine.com/wp-content/uploads/2026/10/6.pdf` | 2026-10-12 20:01:27 GMT | 5,275,679 | `04d03ab35a02...` |
| 2026 RE Commitment Book | `https://townofwaldomaine.com/wp-content/uploads/2026/11/2026-re-commitment-book.pdf` | 2026-11-05 18:42:01 GMT | 176,136 | `e56c20160eb7...` |

Note: PDF creation dates for `1.pdf`–`6.pdf` are `2026-09-08` (John E. O'Donnell & Associates 1977 photogrammetric base, updated annually). The 2026 commitment book (`08/18/2026`, 101 pages, mil rate `13.900`) parses **593 accounts** (589 parcel accounts + 4 utility accounts with no map-lot) with exact `$0.00` reconciliation across all 5 grand totals:
- Land: `$55,769,500`
- Building: `$51,180,900`
- Exempt: `$6,218,560`
- Assessment: `$100,731,840`
- Tax: `$1,400,172.52`

## Pipeline

1. `vectorize.py` — neatline/scale-bar calibration + contour extraction from `data/waldo/raw/map_{1..6}_2026.jpeg`.
2. `ocr_labels.py` — OCR parcel labels into `data/waldo/work/map_{1..6}.labels.json`.
3. `georeference.py` — align sheets to TIGER roads & cousub boundary (`data/waldo/work/georef.json`).
4. `parse_tax_roll.py` — parse & reconcile 2026 RE commitment book (`data/waldo/work/tax_roll_2026.json`).
5. `build_topology.py` — zero-leak Euclidean Voronoi shared-arc coverage (`data/waldo/work/parcels_raw_topo.geojsonl`) + automatic invocation of `reconcile.py` using `src/me_waldo/reconcile_rules.json` to emit `output/waldo/parcels.geojsonl`.
6. `validate.py` — independent Shapely/GRS80 validation, `output/waldo/validation_report.json`, and `qa/waldo/waldo_parcels_qa.png`.
7. `load_db.py` — load `output/waldo/parcels.geojsonl` into `acquire.waldo_me`.

## Root-Cause Audit of Original Unattributed Rows (688 -> 611)

The prior live load (`688` rows, `578` linked = `84.0%`, `$83.66M` = `83.05%`) had **110 unattributed rows** (`972.10 ac`). Visual inspection against raw 2026 sheets, `overall.jpeg`, and 2024–2026 commitment books identified five distinct causes, all fixed deterministically in `src/me_waldo/reconcile_rules.json` + `src/me_waldo/reconcile.py`:

1. **Public road / R/W / river-island polygons dropped (11 rows, ~31 ac)**: `1-U26` (Route 137 / Waterville Rd, 11.0 ac), `1-U24` (Birches Rd / Cross Ln / Waterville Rd intersection, 8.6 ac), `1-U22` & `1-U19` (Ford Gay Rd, 8.1 ac), `1-U16` (50' R/W), `1-U14` (Waterville Rd R/W), `1-U9` (Passagassawakeag River island), `1-U7` (Savage Rd / river sliver), `2-U4`/`2-U5` (R/W), `6-U10` (Route 131 sliver).
2. **Match-line spillovers & 2025→2026 consolidation merged (9 rows → parent lots)**:
   - `4-U3` (`45.85 ac`, labeled `1-87.1 M.L.`) → `1-87.2` (`110.81 + 45.85 = 156.66` vs `155.82 ac`, `+0.5%`).
   - `5-U15`/`5-U10`/`5-U14`/`5-U7` (`87.33 ac`, `6-15 M.L.`) → `6-15` (`78.57 + 87.33 = 165.90` vs `155.0 ac`, `+7.0%`).
   - `5-U9` (`6.20 ac`, `6-12 M.L.`) → `6-12` (`4.72 + 6.20 = 10.93` vs `12.0 ac`).
   - `5-U2` (`0.43 ac`, `6-14 M.L.`) → `6-14` (`5.66 + 0.43 = 6.09` vs `5.5 ac`).
   - `5-7.1` (`68.2 ac` map) + `5-7.3` (`115.0 ac` map; `acct 551` in 2025 book, Aldus) → `5-7.42` (`acct 429`, Kote R. Aldus: `78.62 ac` in 2025 → `193.62 ac` in 2026 exact match; dissolved `calc = 208.44 ac`, ratio `1.077`).
   - Map 5/6 rotation seam wedge (`24.82 ac`) → `6-19` (`109.58 → 134.40` vs `155.0 ac`).
3. **Blank & swamp/corner over-splits merged (16 rows → parent lots)**:
   - `6-U33` (`33.10 ac`) + `6-U25` (`5.03 ac`) → `6-5` (`46.69 + 38.13 = 84.82` vs `80.0 ac`, `+6.0%`).
   - `6-U32` (`30.61 ac`) → `6-2` (`3.43 + 30.61 = 34.04` vs `31.0 ac`, `+9.8%`, collinear west of railroad).
   - `6-U14` → `6-47.1` (`130.08` vs `126.0 ac`), `1-U18`/`1-U5`/`1-U1` → `1-84.3` (`33.80` vs `33.0 ac`), `1-U25` → `1-86` (`37.16` vs `38.0 ac`), `1-U21`/`1-U12` → `1-85` (`30.67` vs `24.0 ac`, bounded by `85`'s straight lot lines), `1-U23` → `1-18.1` (`118.12` vs `119.0 ac`), plus `1-U15`→`1-5.1`, `1-U4`→`1-12.1`, `1-U3`→`1-71`, `1-U2`→`1-61.3`, `1-U10`→`1-50`, `1-U17`→`1-63`, `6-U4`→`6-52.3`.
4. **Utility fee corridors dissolved & linked (+`$11,246,500`, +`11.16` pts)**:
   - `UTIL-MEC` (`acct 296`, Maine Electric Company, `193.0 ac`, `$5,765,900`, `tax_roll_match='utility'`): 16 polygons on Maps 3 & 6 plus the `38.90 ac` Map 2 corridor gap (`155.82 ac`, ratio `0.807`).
   - `UTIL-CMP` (`acct 68`, Central Maine Power Co., `96.5 ac`, `$5,480,600`, `tax_roll_match='utility'`): 8 polygons on Maps 5 & 6 incl. `18 AC C.M.P.` (`118.81 ac`, ratio `1.231`).
5. **Railroad / CMP easement ROW consolidated (`18` slivers → `1` feature)**: `RR-ROW` (`45.43 ac`, Belfast & Moosehead Lake Railroad / CMP Easement, unlinked ROW).

## Validation Results (Before vs. After)

| Metric | Prior | Reconciled |
|---|---:|---:|
| Parcels | 688 | **611** |
| Invalid / empty | 0 | **0** |
| Overlaps > 1 m² | 0 (`0.00 m²`) | **0 (`0.00 m²`)** |
| Total area vs TIGER (`12,351.77 ac`) | 12,262.90 ac (99.28%) | **12,293.54 ac (99.53%)** |
| TIGER containment | 100.0000% | **100.0000%** |
| With lot label | 593/688 (86.2%) | **593/611 (97.1%)** |
| Linked parcels (`own %`) | 578/688 (84.01%) | **580/611 (94.93%)** |
| Accounts linked | 586/593 (98.82%) | **588/593 (99.16%)** |
| Assessment linked (`val %`) | $83,660,140 (83.05%) | **$94,906,640 (94.22%)** |
| Mappable assessment (excl. pipeline) | — | **99.74%** |
| 1-lot area ratio median (p10..p90) | 1.058 (0.875..1.296) | **1.059 (0.888..1.291)** |
| 1-lot area ratio within ±25% | 491/570 (86.1%) | **494/566 (87.3%)** |

## Remaining Unlinked Items

- **5 unlinked 2026 commitment-book accounts**:
  - `acct 302` (`$5,477,200`) & `acct 303` (`$100,000`): Maritimes & Northeast Pipeline (subsurface gas pipeline easements, no acreage or parcel polygon on tax maps).
  - `acct 623` (`06-052.7`, `9.3 ac`, `$205,900`, Tipping/Skoog): recent split carved from `06-052.4` (`13.7 ac` on map vs `4.1 ac` + `9.3 ac` = `13.4 ac` on roll; line not yet drawn on Oct 2026 map).
  - `acct 611` (`01-038.4`, `2.0 ac`, `$42,000`, Hawley): split not yet drawn on Oct 2026 map.
  - `acct 3` (`01-035.2`, `0.25 ac`, `$100`, Aldus): tiny parcel absent as distinct polygon on Oct 2026 map.
- **31 unlinked polygons (`277.65 ac`)**: 1 consolidated railroad ROW (`RR-ROW`, `45.43 ac`), 7 exempt cemeteries (`1-U13`, `1-U20`, `2-U7`, `3-U1`, `4-U2`, `5-U1`, `6-U15`), 16 mapped lots absent from the 2024–2026 taxable commitment books (`1-18.1` `118.1 ac`, `1-93.1` `33.9 ac`, `6-58` `9.2 ac`, `1-91.2` `7.5 ac`, `3-20.5` `7.1 ac`, `2-62` `5.8 ac`, `3-19` `4.8 ac`, `6-32.1` `4.0 ac`, `2-24.2` `4.0 ac`, `1-93.2` `3.2 ac`, `1-17.4` `2.5 ac`, `2-U6`/`8.2` `1.6 ac`, `1-3` `0.6 ac`, `6-20` `0.6 ac`, `2-U3`/`32` `0.4 ac`, `4-U1`/`22.3` `0.2 ac`), 2 unnumbered strips/easements (`5-U12` `11.5 ac`, `2-U8` `5.2 ac`), and 5 small residual slivers (`1-U6`, `1-U8`, `1-U11`, `2-U1`, `2-U2`).
