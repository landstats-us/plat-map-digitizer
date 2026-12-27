# Town of Jackman, Maine (`2302535345`) Tax-Map Digitizer

Digitized 2025 parcel tax maps (15 sheets, 1980 SLF, Inc. base at 300 DPI lossless 1-bit PNG rasters) joined to the 2026 Real Estate Tax Commitment Book (TRIO PDF, exact printed totals match).

## Sources
- **Official website / assessing page**: `https://jackmanme.net/assessing`
- **2025 Tax Maps index**: `https://jackmanme.net/index.asp?SEC=3E10EE33-F792-4687-B9C8-92215E8F2E41&DE=91A0D70F-BF94-46EC-AC1A-769AAF1BD9C9`
  - Individual PDFs: `Jackman_2025_Cover.pdf`, `Jackman_2025_Map_1.pdf` .. `Jackman_2025_Map_15.pdf`
  - Scales: Maps 1–2 (`1" = 1000'`), Maps 3–8 (`1" = 400'`), Maps 9–15 (`1" = 100'` village/shoreline insets)
- **2026 Real Estate Tax Commitment Book (Map-Lot PDF)**: `https://jackmanme.net/vertical/sites/%7B51EB72E9-3442-4EDF-AC20-00E0B0D413C3%7D/uploads/2026_Real_Estate_Commitment_Book_Map-Lot.pdf`
  - Mil rate: `12.570` (`08/14/2026`), **1,008** accounts (`1,007` parcel-mapped, `1` utility: Central Maine Power `$2,484,100`)
  - Exact verified totals: Land `$80,007,800`, Building `$134,768,900`, Exempt `$41,967,000`, Assessment `$172,809,700`, Tax `$2,172,218.34`
- **Reference data**: `public.scratch_me_cousub` (`cosbidfp = '2302535345'`, `27,150.43 ac`), TIGERweb roads/railroads/linear hydro/areal hydro.

## Pipeline (`src/me_jackman/`)
1. `parse_tax_roll.py` — parses `2026_Real_Estate_Commitment_Book_Map-Lot.pdf`, expands 24 multi-lot accounts (`&`, `+`) and 124 leased/mobile-home-park `ON` sub-accounts (incl. `003-041-*` and `005-009-ON-*`) to parent parcels, verifies exact totals.
2. `georeference.py` — coarse-to-fine Gaussian chamfer matching in `EPSG:26919` against TIGERweb roads, Central Maine & Quebec Railway, streams, pond shorelines, and town boundary (tightly constrained seeds for village/shoreline insets M5, M9, M10, M12, M13, M15).
3. `vectorize.py` — 150-DPI contour vectorization with elongated-dash-preserving `long_ink` filter (seals dashed matchlines/borders without swallowing lot numbers inside small parcels) and adaptive background-seed placement.
4. `ocr_labels.py` + `ocr_pass2.py` — two-pass local `glm-ocr` (strictly capped at `4` workers) on native 300-DPI polygon crops; Pass 2 uses distance-transform interior erosion to strip perimeter dimensions and smart parsing for glued digits / LaTeX / cross-sheet `P/O`.
5. `sheet_overrides.json` — verified manual overrides for Map 1 & Map 2 large lots, inset cutout drops (M3, M6, M10), `T4 R7` border-strip drops (M2), and OCR misreads of cross-sheet `P/O` labels.
6. `clip_merge.py` — inset-first zero-overlap merge (M9–M15 over M1–M8), interior-hole sliver removal (`< 120 m²`), seam sliver drop (`< 30 m²`), post-rounding zero-overlap pass, and multi-lot tax-roll join without double-counting.
7. `validate.py` — geometry, overlap, hole-sliver, containment, and roll-linkage checks + `qa/jackman/validation_report.json` + `qa/jackman/final_parcels_vs_tiger.png`.
8. `load_db.py` — loads `acquire.jackman_me` (`id integer primary key`, `geom geometry(MultiPolygon, 4326)`).

## Validation Summary (`acquire.jackman_me`)
| Metric | Value |
| --- | --- |
| Parcels loaded | `1,254` (`603` labeled, `552` linked to primary accounts, `543` distinct primary accounts) |
| Duplicate `parcelid` / Invalid / Empty | `0` / `0` / `0` |
| Pairwise overlaps `> 1 m²` | `0` (max `0.453 m²` in Python; `0` in PostGIS geography check) |
| Interior hole slivers `< 50 m²` | `0` (`48` real holes total) |
| Total calculated area | `24,046.91 ac` / `27,150.43 ac` TIGER (`88.57%`; remainder is Long Pond, Wood Pond, Moose River, roads/RR, and open east edge of M7) |
| Town boundary containment | `99.71%` |
| Tax-roll accounts linked | `600 / 1,007` (`59.58%` of parcel-mapped accounts; includes `secondary_accounts`) |
| Non-utility value linked | `$113,150,400 / $170,325,600` (`66.43%`) |
| Area ratio (`calc / tax`, n=552) | median `0.923` (`67.9%` within ±25%; `2-3`: `0.936`, `4-16`: `0.946`, `2-4`: `1.026`, `1-3`: `1.012`) |

## Known Caveats / Follow-up
- **Map 7 east edge (`Part of Map 8 Lot 2`, ~800 ac)**: unclosed white region on `M7` northeast of Moose River / east of Supply Pond Road (`8-2` shows `1,579.0 ac` vs `2,644.0 ac` tax).
- **408 unlinked roll accounts** (`1` utility CMP, `407` parcel-mapped): mostly dense `1"=400'` lots on Map 3 (`157`), Map 6 (`59`), Map 4 (`46`), and Map 5 (`33`) where boundary dimension text interfered with OCR, plus ~10–25 remaining lots per village inset (M11–M14). Follow-up targeted overrides on M3/M4/M5/M6/M11–M14 can push linkage above `85%`.
- **Minor border slivers**: ~12 sub-acre `T4 R7` / `Parlin Pond` label boxes along the south edge of Map 2 remain outside the TIGER boundary (`< 0.3%` of total area).
- **Small interior white pockets**: ~60 ac unclosed pocket south of Map 4 (`405200, 5051000`) and minor dashed sub-lot leaks on M12 (`34`, `34-1`), M13 (`40–44`), and M9 (`15`).
