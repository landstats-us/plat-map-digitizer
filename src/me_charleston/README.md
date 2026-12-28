# Charleston, Maine — Tax-Map Digitizer

Digitizes all **14 tax map sheets** (plus `INDEX.pdf`, 1975 James W. Sewall Company base, updated July 29, 2026) for the **Town of Charleston** (Penobscot County, FIPS `23019`, `cosbidfp=2301912105`), reconciles them against the **2026 Valuation Book** (`ValuationBook.PDF`, dated `08-06-2026`), builds a zero-overlap shared-arc planar topology with interior-hole sliver guard, and loads `acquire.charleston_me`.

## Sources

- **Official town website:** <https://www.charlestonmaine.com/> (assessor link redirects to Hamlin Associates, Inc.)
- **Assessor portal & tax maps (1-bit 300.00 dpi `9000×7500..7512` px, `30"×25"`):**
  <http://hamlinassociatesinc.com/Charleston/ListFilesvb.aspx>
  - Note: `hamlinassociates.net` serves archived/rebuilt HTML stubs; live municipal PDFs are hosted on **`hamlinassociatesinc.com`**.
  - `INDEX.pdf` + `MAP 1.pdf`–`MAP 12.pdf` (`1" = 500' ±`, `0.600 px/ft`, 4×3 rural grid)
  - `MAP 13.pdf` & `MAP 14.pdf` (`1" = 100' ±`, `3.000 px/ft`, village blow-ups cut out of Map `8`)
- **Valuation book (Maine Tax Book layout, 138 pp, `08-06-2026`):**
  <http://hamlinassociatesinc.com/Charleston/Docs/ValuationBook.PDF>
  - **945 accounts** (926 real-estate parcel accounts across Maps `1`–`14`, excluding 17 Map `15` personal-property accounts, `01-99-00-00` Versant Power utility `$4,307,200`, and `10-06-00-99` Fairpoint leased equipment `$144,280`)
  - Exact `$0.00` reconciliation against p. 137 Grand Totals: land `$47,948,413`, building `$130,954,160`, total **`$178,902,573`**, exempt `$56,213,401`, net `$122,689,172`, personal `$182,730`, total tax `$1,314,729.72` (vs `$1,314,729.27`, `+$0.45` rounding across 945 rows)
  - Roll acreage sum across 879 accounts with acreage: **`25,313.4 ac`**
- **Reference control (PostGIS `graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp='2301912105'`, **`25,961.96 ac`**)
  - `tiger_data.me_edges` (351 road edges + 157 hydro edges)

## Pipeline

1. **`parse_tax_roll.py`** — Fixed-column word extraction from `ValuationBook.PDF` (left-aligned acreage at `x≈159.5` guarded against ZIP rows containing state codes).
2. **`calibrate.py`** — Detects inner neatlines (constrained to `<5.5%` left margin so Map `4`'s vertical Garland border isn't mistaken for the frame) and measures exact Sewall north-arrow shaft tilts (`+9.68°` to `+11.87°` rural; `-1.18°` and `+0.39°` village).
3. **`vectorize.py`** — Filters text/marsh tufts, bridges collinear dashes and match-line dashes, applies visually verified `SEAM_CLOSURES` for dashed outer match lines (Maps `1`, `2`, `4`, `6`, `8`, `9`, `11`, `12`).
4. **`georeference.py`** — Fixed-scale Gaussian-inlier chamfer registration against TIGER town boundary, roads, and hydro in `EPSG:26919`. Map `14` is locked directly pond-to-pond onto Map `8`'s `P.O. MAP 14` cutout (`p=80`, UTM `496658.2, 4992959.2`, `θ=+10.91°`).
5. **`ocr_labels.py`** — Local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at `4` workers) with elongated-lot rotation retry and center-crop fallback, refined by visually verified `label_overrides.json` (`37` dropped road/stream/pond slivers, `170` lot overrides).
6. **`build_topology.py`** — Village priority (Maps `13` & `14` over Map `8`), `MANUAL_SPLITS` for `8:158` (`34-1`, `35` Higgins Classical Institute `31.79 ac` vs `31.50 ac` roll, `36`), cross-sheet `P/O` dissolve, `1.5 m/px` Euclidean Voronoi (`d_max=4.0 m`, keeping roads/brooks open), shared-arc Chaikin + Douglas-Peucker simplification, interior-hole sliver guard **before** final WGS84 zero-overlap pass, and `-9x` sub-account rollup.
7. **`validate.py` & `load_db.py`** — Writes `qa/charleston/validation_report.json`, renders `qa/charleston/final_parcels_vs_tiger.png`, and loads `acquire.charleston_me` (`id integer primary key`).

## Per-sheet summary

| Map | Parcels | Acres | Labeled | Linked |
|---:|---:|---:|---:|---:|
| `1` | 75 | 1,697.87 | 64 | 62 |
| `2` | 99 | 1,528.84 | 89 | 87 |
| `3` | 78 | 2,048.73 | 68 | 66 |
| `4` | 98 | 2,572.70 | 91 | 87 |
| `5` | 117 | 2,644.79 | 104 | 91 |
| `6` | 68 | 2,156.45 | 61 | 58 |
| `7` | 113 | 2,420.29 | 103 | 101 |
| `8` | 108 | 2,241.15 | 94 | 86 |
| `9` | 50 | 1,902.70 | 46 | 43 |
| `10` | 24 | 1,849.67 | 21 | 19 |
| `11` | 46 | 2,120.58 | 40 | 39 |
| `12` | 31 | 2,012.24 | 21 | 20 |
| `13` | 20 | 22.05 | 20 | 20 |
| `14` | 12 | 21.96 | 12 | 12 |
| **Total** | **939** | **25,240.01** | **834 (88.8%)** | **791 (84.2%)** |

## Final validation (`acquire.charleston_me`)

- **Parcels:** **939** (`invalid = 0`, `empty = 0`, `14` real enclave interior holes, `28,561` vertices)
- **Overlaps (`> 1 m²`):** **0** (`max = 0.0000 m²`, verified in both Python validation and PostGIS)
- **Total area:** **25,239.99 ac / 25,961.96 ac** (**97.22%**; vs Valuation Book `25,313.4 ac` = **99.71%**)
- **Containment (TIGER Charleston):** **100.0000%**
- **With lot label:** 834 / 939 (**88.8%**)
- **With taxacres:** 784 / 939 (**83.5%**; **99.1%** of linked parcels)
- **2026 valuation-book linkage:** 791 / 939 parcels (**84.2%**), **833 / 926** real-estate accounts (**89.96%**), **`$161,365,535 / $174,451,093` (92.50%)**
- **Geodesic `calcacres / taxacres` (`n = 784`):** median **`1.016`**, p10 `0.784`, p90 `1.301`, **79.7% within ±25%**
- **Key landmarks verified:** `8-35` Higgins Classical Institute (`31.79` vs `31.50 ac`, `$4,493,100`), `10-6` State of Maine Correctional Facility (`$4,566,400`), `10-7` State of Maine SHS 11 (`283.75` vs `288.00 ac`, `$174,960`), `12-3` Maine Electric Power Co (`187.06` vs `191.90 ac`, `$173,258`)

## Caveats / follow-up

- Two small unplatted/cutout seam pockets remain visible in `qa/charleston/final_parcels_vs_tiger.png` (edge triangle between `M10`/`M11`/`M7` and `P/O 6-42` box between `M9`/`M6`).
- 93 minor/unmatched accounts (`7.50%` of real-estate value, `$13.09M`) remain unlinked in `output/charleston/reconciliation_2026.json` — mostly Z-arrow fragments, tiny frontage splits, and non-matching sub-lot numbers (`-9x` trailers/leased structures without matching map labels).
- Map `15` (17 personal-property accounts), `01-99-00-00` (Versant Power transmission/distribution lines, `$4,307,200`), and `10-06-00-99` (Fairpoint leased equipment, `$144,280`) are intentionally excluded from parcel polygons.
- Map `12` registered cleanly at `θ = +13.60°` (`+2°` more CCW than Maps `1`–`11`), matching the tilted scan of that sheet along Atkinson/Bradford lines and North/Libby Rds.
- Note on `data/charleston/` and `output/charleston/`: `qa/charleston/final_parcels_vs_tiger.png` shows `100%` containment and clean road/brook corridors.

## Direct Gemini Vision Re-Digitization (2026-12-27)

All 14 sheets (`1`–`14`) were re-digitized directly from `raw.png` via Gemini vision
with analytical straight-line fitting and shared corner intersections
(`src/me_charleston/prep_direct.py`, `direct_helper.py`, `assemble_direct.py`),
eliminating jagged raster edges and random notches. Village sheets `13` (`med=0.76 m`)
and `14` (`med=0.41 m`) were refit to E911 road centerlines and matchline corners.

| Metric | Previous (automated) | Direct Gemini Vision |
|---|---:|---:|
| Features / polygons | 939 | **886** (904 polygons) |
| Vertices / polygon | 28.0 (`avg_pts` 30.4 live) | **9.7** (`8,765` verts, `44` spikes `< 25°`; live `avg_pts` **10.9**) |
| Invalid geometries | 0 | **0** |
| Parcel acres | 25,240.0 ac | **25,340.0 ac** (`25,360.3 ac` live) |
| Unclipped TIGER containment | — | **99.78%** |
| E911 inside / ≤ 15 m | — | **92.82% / 99.45%** |
| Mapped roll accounts linked | 833 / 926 (89.96%) | **923 / 926 (99.68%)** |
| Assessed value linked | $161.37M / $174.45M (92.50%) | **$174.06M / $174.45M (99.77%)** |
| Area ratio median (`calc / book`) | 1.016 (79.7% ±25%) | **1.0062 (84.31% ±25%)** |
| Live `publish.parcel_cousub_coverage` `w_cov` | 56.48 | **63.98 (+7.50)** (`886` rows, `0` owned missing `ownertype`) |

Only 3 sub-accounts remain unlinked: `2-37-3-99`, `2-37-2-99`, and `4-21-1-89`.

## Repro

```bash
cd src/me_charleston
python3 parse_tax_roll.py && python3 prep_direct.py
python3 assemble_direct.py && python3 load_db.py
```
