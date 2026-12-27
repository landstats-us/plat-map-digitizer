# New Portland, Maine (`me_newportland`)

Digitizes the 24 scanned 1-bit tax-map sheets (`Maps 1–24`, plus `Index` sheet; prepared by Aerial Survey and Photo, Inc., Norridgewock, Maine, April 1, 2025; `Updated-maps_06022025095453-1.pdf`) for the **Town of New Portland** (Somerset County, FIPS `23025`, cousub `2302549205`, TIGER area `28,308.78 ac`), reconciles them against the **2026 Real Estate Tax Commitment Book** (`08/03/2026`, mil rate `12.600`, exact penny match across all 1,161 accounts), validates geometry and linkage, and loads `acquire.newportland_me`.

## Sources
- Assessing page: <https://newportlandmaine.org/town-services/assessing/>
- 2025 Tax Maps PDF (25 pages, 1-bit CCITT scans, 2200×3400 px rotated 90° CW): <https://newportlandmaine.org/wp-content/uploads/2025/07/Updated-maps_06022025095453-1.pdf>
  - Page 1: Property Map Index (`1" = 1600'` nominal)
  - Pages 2–4: Village insets — Map 1 (North New Portland), Map 2 (East New Portland), Map 3 (West New Portland) (`1" = 100'` nominal, `~0.325 m/px`)
  - Pages 5–25: Rural sheets — Maps 4–24 (`1" = 400'` nominal, `~1.300 m/px`)
- 2026 Real Estate Tax Commitment Book PDF (218 pages, born-digital ActiveReports 11): <https://newportlandmaine.org/wp-content/uploads/2026/08/2026-Real-Estate-Commitment-Book.pdf>
  - Exact totals verified: Land `$78,873,600`, Building `$76,337,100`, Exempt `$11,090,000`, Total `$144,120,700`, Tax `$1,815,920.82`
  - 1,161 / 1,161 accounts carry valid map-lot keys (including `0004-030-ON` and 26 multi-lot accounts)
- Reference GIS: `public.scratch_me_cousub` (`cosbidfp = '2302549205'`), TIGERweb roads & areal hydrography, USGS NHD linear flowlines (`309` features).
- Verified no public New Portland parcel layer in Maine GeoLibrary `Maine_Parcels_Organized_Towns` or KVCOG ArcGIS org (`8reqIUumvYktzomD`).

## Pipeline
1. `prepare_sheets.py` — extracts native 1-bit images from the 25-page PDF, rotates 90° CCW to upright `3400×2200`, detects neatline bounds, and measures scale-bar pixel widths (`374–376 px`).
2. `parse_tax_roll.py` — parses `2026-Real-Estate-Commitment-Book.pdf` via `pdftotext -layout` with multi-lot disambiguation (`MULTI_LOT_OVERRIDES`) and exact column-total verification.
3. `georeference.py` — coarse-to-fine Gaussian chamfer matching of long linework against TIGER boundary/roads/water + NHD streams in `EPSG:26919` (NAD83 / UTM zone 19N), seeded from the georeferenced index map and key road intersections.
4. `vectorize.py` — removes isolated digit/letter connected components (`max(bw, bh) <= 26`, preserving thin dashes `<= 3 px` or aspect `> 2.2` and long walls) prior to oriented morphological closing so lot numbers never bridge to nearby parcel walls and slice narrow subdivision lots in half. Extracts clean polygons (`RETR_CCOMP`), classifies road ribbons & water channels against TIGER/NHD.
5. `ocr_labels.py` + `ocr_pass2.py` — reads lot numbers from untouched `map_XX_full.png` via local `glm-ocr` (`<= 4` workers). Pass 2 uses ink-cluster crops (`2.5×` nearest-neighbor) on large parcels (`> 25,000 px`) and un-eroded `3×` nearest-neighbor crops on smaller lots, plus LaTeX-safe regex recovery.
6. `clip_merge.py` — merges sheets with village insets (`1–3`) superseding rural sheets (`4–24`), applies verified overrides in `sheet_overrides.json` (`M21 id=0 -> 6`, `M24 id=0 -> 17`), drops out-of-town neighbor margins (`in_town_frac < 0.05`, or unlabeled `< 0.45`), clips remaining edges to `cousub + 25 m`, strips interior hole slivers (`< 120 m²`), enforces zero pairwise overlaps across both UTM and post-rounding WGS84 passes, and joins to the 2026 commitment book.
7. `validate.py` — validates geometry, pairwise overlaps, hole slivers, TIGER containment, area ratios, and deduplicated tax-roll linkage; emits `qa/newportland/validation_report.json` and `qa/newportland/final_parcels_vs_tiger.png`.
8. `load_db.py` — recreates and loads `acquire.newportland_me` (`id integer primary key`, GiST + attribute indexes, `analyze`).

## Validation Summary (`qa/newportland/validation_report.json`)
- Parcels: `1,612` (`0` duplicate `parcelid`, `0` invalid, `0` empty)
- Pairwise overlaps `> 1.0 m²`: `0` (max `0.076 m²`)
- Interior hole slivers `< 50 m²`: `0` (`73` union interior holes — mostly rivers/roads/ponds and a handful of unclosed open-edge parcels)
- Area: `26,260.34 / 28,308.78 ac` (`92.76%` of TIGER town area), containment `99.83%`
- Lot labels: `920` labeled parcels; `876` linked parcels
- Tax-roll linkage (2026 commitment, deduplicated by account): `865 / 1,161` (`74.50%`), assessed value `$110,630,700 / $144,120,700` (`76.76%`), tax `$1,393,946.82 / $1,815,920.82` (`76.76%`)
- Area ratio (`calcacres / taxacres`, `n=876`): median `0.911`, p10 `0.476`, p90 `1.417`, `60.4%` within ±25%

## Caveats / Follow-up
- `296` tax-roll accounts remain unlinked (mostly tiny subdivision lots with leader-line labels pointing outside the polygon, road-edge sliver lots, or `ON`/leased-building sub-accounts without their own polygon; see `output/newportland/reconciliation_2026.json`).
- A few open-edge rural basins on `M6` (`6-12/13/15` merged into `M6 id=0`) and `M20` north-center (`20-2` touching open `M19` edge) leave small gaps or merged container areas that could be split manually in `sheet_overrides.json` in a future QA pass.
- `M21` southeast corner sits slightly north of the TIGER Anson line (~200 m residual offset on the rural sheet's dashed southern edge).
- `acquire.newportland_me` is standalone; do not touch `combine.*` or `publish.*` without a separate promotion pass.
