# Town of Cambridge, Maine (`2302509655`) — Tax Map Digitizer

Digitized parcel coverage and 2026 valuation-book linkage for **Cambridge, Somerset County, Maine** (`county_geoid=23025`, `cosbidfp=2302509655`, TIGER town area `12,400.79 ac`).

## Sources

- **Official Website:** https://cambridgemaine.com
- **Assessing Portal:** http://hamlinassociatesinc.com/cambridge/ (Hamlin Associates, Inc.)
- **Tax Maps (10 raster PDFs):** http://hamlinassociatesinc.com/cambridge/ListFilesvb.aspx
  - Prepared by North Kennebec Regional Planning Commission & Harold Dowse
  - Maps `1`, `3`–`10`: rural `1" = 660' ±` (300 dpi scans, `10800×7240` px; ~90% bound-atlas reproduction factor → effective `~1.11×` scale, ~`0.4095 px/ft` / `1" ≈ 733'`)
  - Map `2`: Cambridge Village / Cambridge Pond blow-up `1" = 330' ±` (effective `~1.088×` scale)
  - Note: Cambridge is **not** present in the Maine GeoLibrary `Maine_Parcels_Organized_Towns` ArcGIS FeatureServer (`count=0`, verified across `Parcels`, `UMaineParcels`, and `Parcels_From_FGDB_TWM`).
- **Tax Roll / Valuation Book (`07-01-2026`, 72 pp.):** http://hamlinassociatesinc.com/cambridge/Docs/ValuationBook.PDF
  - Exact `$0.00` reconciliation across all 9 grand totals (`478` accounts: `461` real parcel accounts, `16` personal property accounts on map `11`, `1` CMP utility corridor `01-00-00-00` for `$1,575,770`).
  - Land `$19,966,622`, Buildings `$31,309,720`, Total `$51,276,342`, Exempt `$5,776,820`, Net `$45,499,522`, Personal `$67,340`, Real Tax `$658,833.11`, Personal Tax `$975.08`, Total Tax `$659,808.19`.
- **Reference Data:** `public.scratch_me_cousub` (`cosbidfp = '2302509655'`), `tiger_data.me_edges` (`350` edges: `240` roads, `110` hydro).

## Pipeline

1. `parse_tax_roll.py` — Extracts and reconciles all 478 accounts from `ValuationBook.PDF` into `data/cambridge/work/tax_roll_2026.json`.
2. `calibrate.py` — Detects inner neatlines (skipping left black binding strip), vertical scanner fold creases, and north arrows.
3. `vectorize.py` — Connected-component line filtering, dash/match-line bridging, `SEAM_CLOSURES` (Map `3` lots `13` / `10-1`), title-block/legend/Map-9-inset exclusions, contour extraction.
4. `georeference.py` — Rigid similarity alignment to TIGER boundary, roads, and hydro in `EPSG:26919`, accounting for the ~`1.11×` reproduction factor and per-sheet drafting tilt (`-3.9°` to `+4.7°`).
5. `ocr_labels.py` — Local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at `<= 4` workers) with tax-roll lot + owner surname ranking, plus `label_overrides.json` for visually verified handwritten OCR fixes and waterbody/sliver drops (e.g., Cambridge Pond `5:20`).
6. `build_topology.py` — Shared-arc planar coverage (Map `2` takes priority over rural sheets; cross-sheet `P/O` lots dissolve into parent `(map, lot)`), strict post-WGS84 zero-overlap enforcement, and interior-hole sliver guard.
7. `validate.py` — Produces `qa/cambridge/validation_report.json` and `qa/cambridge/final_parcels_vs_tiger.png`.
8. `load_db.py` — Loads validated MultiPolygons (`id integer primary key`, `EPSG:4326`) into `acquire.cambridge_me`.

## Validation & Database Metrics

| Metric | Value |
|---|---|
| DB Table | `acquire.cambridge_me` (`id integer primary key`) |
| Parcels / Rows | `402` (`invalid=0`, `empty=0`, `holes=11`, `vertices=36,521`) |
| Pairwise Overlaps (`> 1 m²`) | `0` (`max=0.0000 m²`, verified in Python and PostGIS) |
| Total Digitized Area | `11,267.97 ac` / `12,400.79 ac` TIGER (`90.86%`) |
| Boundary Containment | `100.0000%` inside TIGER Cambridge |
| Labeled / With `taxacres` | `402/402 (100.0%)` / `390/402 (97.0%)` |
| Linked Parcels | `398/402 (99.0%)` |
| Linked Real Accounts | `400/461 (86.77%)` |
| Linked Assessed Value | `$43,341,892 / $49,700,572 (87.21%)` |
| `calcacres / taxacres` (`n=390`) | median `0.977`, p10 `0.633`, p90 `1.480`, within ±25% `69.2%` |

### Per-Sheet Summary

| Map | Parcels | Acres | Labeled | Linked |
|---:|---:|---:|---:|---:|
| 1 | 30 | 623.11 | 30 | 30 |
| 2 | 49 | 155.97 | 49 | 48 |
| 3 | 23 | 768.32 | 23 | 23 |
| 4 | 107 | 2,593.88 | 107 | 106 |
| 5 | 41 | 1,831.46 | 41 | 40 |
| 6 | 32 | 1,078.94 | 32 | 31 |
| 7 | 51 | 1,179.33 | 51 | 51 |
| 8 | 12 | 1,262.80 | 12 | 12 |
| 9 | 45 | 1,359.27 | 45 | 45 |
| 10 | 12 | 414.82 | 12 | 12 |

## Caveats & Follow-Up

- **61 unlinked real accounts (`$6.36M`)**: predominantly small roadside/village lots (`0.1–7 ac`) merged across thin hand-drawn lines or unclosed along map edges, plus `08-12-01-00` (`379 ac`, `$362,870`, clipped on Map 8's west edge and drawn as an unclosed `P/O` continuation on Map 5), `07-08-01-02` (`487 ac`, `$325,470`, Cambridge Farm LLC aggregate parcel), `09-12-00-00` (`12 ac`, `$32,940`, narrow CMP corridor strip on Map 9's east edge), and several `-0-99` leased-building accounts without separate mapped polygons (`07-24-00-99`, `08-10-00-99`, `04-31-00-99`).
- **Map 9 eastern inset**: an unlabeled continuation strip east of CMP lot `12` bordering Ripley is excluded via `EXCLUDE_RECTS["9"]`.
- **Map 4–8 seam**: small drafting gap along the vertical sheet seam east of Maps 4/5 and west of Maps 7/8 (`d_max_m=4.0` preserves clean parcel shapes rather than stretching boundaries across roads).
