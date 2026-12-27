# Mercer, Maine (`acquire.mercer_me`)

Digital tax parcel fabric and 2026 Real Estate Tax Commitment Book linkage for the **Town of Mercer, Somerset County, Maine** (`county_geoid=23025`, `cosbidfp=2302545110`, TIGER town area `17,508.04 ac`).

## Sources

- **Official website:** https://www.mercermaine.com/
- **Assessing & Tax Maps page:** https://www.mercermaine.com/assessing/
- **Index Map PDF (AutoCAD Map 3D 2015, April 1, 2025, 1"=2000'):**
  `https://storage.googleapis.com/juniper-media-library/456/2025/10/TOWN-OF-MERCER-INDEX.pdf`
- **Individual Tax Map Sheet PDFs (`SHEET-1.pdf`–`SHEET-15.pdf`, pure vector AutoCAD Map 3D 2015, April 1, 2025):**
  `https://storage.googleapis.com/juniper-media-library/456/2025/10/SHEET-{1..15}.pdf`
  - Maps 1–10: 1"=500' (north-up on 1–5; rotated 19.5°–30.0° on 6–10)
  - Maps 11–15: 1"=100' insets (village 11–12; North Pond shoreline 13–15 rotated −45.0° to −46.3°)
- **2026 Real Estate Tax Commitment Book (Map/Lot order, printed 07/16/2026, mil rate 10.100):**
  `https://storage.googleapis.com/juniper-media-library/456/2026/07/Real%20Estate%20Map%20Lot%20CommitmentBook.pdf`
- **TIGER town boundary:** `public.scratch_me_cousub` (`cosbidfp = '2302545110'`).

## Pipeline (`src/me_mercer/`)

1. `parse_tax_roll.py` — Parses the 2026 TRIO RE Commitment Book (683 accounts, exact dollar-for-dollar reconciliation against printed Final Totals: `$62,474,900` land, `$69,418,400` building, `$6,480,000` exempt, `$125,413,300` assessment, `$1,266,674.33` tax; 1 utility account `01-999-0` Central Maine Power = `$2,323,900`).
2. `extract_cad.py` — Extracts pure vector CAD linework from `TOWN-OF-MERCER-INDEX.pdf` and `SHEET-1..15.pdf` with `page.rotation_matrix` applied (`rot=180` on index, `rot=270` on sheets) into `parcel`, `road`, `town`, and `water` groups.
3. `georeference.py` —
   - Registers `TOWN-OF-MERCER-INDEX.pdf` to `EPSG:26919` (NAD83 / UTM 19N) via similarity ICP against the TIGER boundary (`scale=8.41538 m/pt`, `ratio_to_vp=0.99389`, `theta=-0.899°`, `median_err=14.09 m`, `p90=29.97 m`).
   - Registers all 15 sheets into the INDEX coordinate frame using exact `/VP` scale ratios, full-angle `cv2.matchTemplate` cross-correlation on blurred linework (capturing the 19.5°–30.0° viewport rotations on Sheets 6–10 and −45.0° to −46.3° on Sheets 13–15), and fixed-scale rigid ICP (`median_err=0.102–0.777 pt`).
4. `ocr_labels.py` — Natively rasterizes each sheet with PyMuPDF (`450 DPI` Maps 1–10, `300 DPI` Maps 11–15), isolates pure-red vector lot numbers (`(R>130) & (R-G>55) & (R-B>55)`), clusters glyphs tightly, and reads labels via local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, capped at 4 workers, cached in `ocr_cache.json`). Yields 796 valid lot tokens across 15 sheets (93.5% direct canonical-key hit rate before split-hyphen merging).
5. `polygonize_and_match.py` — Polygonizes each sheet **natively** (avoiding missing interior lines on the index map), walls edge lots with the closed dash-dot `INDEX` town boundary, closes `>1e-7 pt` CAD endpoint gaps with `0.12 pt` overshoot bridges for guaranteed GEOS T-junction noding, repairs split-hyphen OCR pairs (`1-`+`3`, `7-`+`-3`, etc.) and multi-line labels, matches to `tax_roll_2026.json` (preserving faces containing valid OCR labels even if road-bounded), dissolves split lots, clips to TIGER, enforces zero pairwise overlaps (`EPSG:26919` + final `EPSG:4326` pass) and interior-hole sliver guard (`<= 25 m²`), and writes `output/mercer/parcels.geojsonl`.
6. `validate.py` — Computes geometry/topology/tax-roll QA metrics, renders `qa/mercer/final_parcels_vs_tiger.png`, and writes `qa/mercer/validation_report.json`.
7. `load_db.py` — Loads `output/mercer/parcels.geojsonl` into `acquire.mercer_me` (`id integer primary key`, `MultiPolygon, 4326`).

## Validation Summary (`qa/mercer/validation_report.json`)

| Metric | Value |
| --- | --- |
| Output features | `857` (`624` tax-linked, `233` unmatched) |
| Duplicate `parcelid` / invalid / empty | `0` / `0` / `0` |
| Overlaps (`> 1 m²`) | `0` (max `0.00 m²`) |
| Interior holes `<= 25 m²` | `31` tiny `1e-7°` quantization pinholes (max `0.071 m²`; `0` between `0.08` and `25 m²`) |
| Total parcel area / TIGER town | `15,702.85 ac` / `17,508.04 ac` (`89.69%`, water/roads open) |
| TIGER containment | `100.0000%` |
| Tax-roll distinct lots linked | `624 / 678` (`92.04%`; Maps 3, 12, 14, 15 = `100%`) |
| Non-utility accounts linked | `628 / 682` (`92.08%`, incl. 4 secondary `ON`/dup accounts) |
| Parcel assessed value linked | `$116,836,900 / $123,089,400` (`94.92%`) |
| Total book value linked | `$116,836,900 / $125,413,300` (`93.16%`; `$2,323,900` is CMP `01-999-0`) |
| Area ratio (`calcacres / taxacres`) | median `0.976`, p10 `0.677`, p90 `1.171`; `55.9%` within ±10%, `80.3%` within ±25% |

## Known Caveats & Follow-Up

- **54 unlinked non-utility accounts** (`$6.25M`, `5.08%` of parcel value) remain — primarily a few pond-edge dashed-boundary merges (e.g., `1-16-1/2/4` merged into `1-16` around Ladd Pond, `132.9 ac` vs `55.5 ac` taxed), a few small sub-lots without closed vector lines or obscured/split OCR labels (`1-21-1`, `2-8-1-2`, `6-3-3-1`, `7-14-7`, `8-3-1-1-2`, etc.), and `9-28A` (no acreage in book).
- **233 unmatched faces** include exempt/town/cemetery/non-taxable parcels, blank neighbor-margin bleed faces, and road-split unlabeled halves not meeting the conservative `±25%` complement-merge guard.
- **31 sub-0.1 m² quantization pinholes** (`max 0.071 m²`) come from `1e-7°` WGS84 coordinate precision during `to_utm` reprojection in validation; no actual slivers `0.08–25 m²` exist.
- **Not yet integrated** into `combine.*` or `publish.*` (out of scope here).
