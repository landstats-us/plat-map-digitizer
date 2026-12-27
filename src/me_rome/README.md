# Town of Rome, Maine — Parcel Digitization & Tax-Roll Linkage

- **Municipality:** Rome town, Kennebec County, Maine (`county_geoid=23011`, `cosbidfp=2301163835`)
- **Official website:** https://www.romemaine.com
- **Property Maps page:** https://www.romemaine.com/308/Property-Maps (scanned raster PDFs Maps 1–31, Index PDF, and Full Set PDF)
- **Digital Tax Map (ArcGIS WebMap):** https://www.arcgis.com/home/webmap/viewer.html?webmap=3fc4c62f6b2847d0ac62a36e94149f6f&extent=-70.1119%2C44.4809%2C-69.6529%2C44.6523
- **Authoritative Vector Source (KVCOG / Maine):** `https://services7.arcgis.com/8reqIUumvYktzomD/arcgis/rest/services/RomeTaxMapDigitization/FeatureServer/15` (`EPSG:26919`, 1,739 polygons, public, owner `tallen_KVCOG`, last modified 2024-08-14)
- **2026 Tax Commitment Book:** https://www.romemaine.com/DocumentCenter/View/1065/2026-Commitment-Book-Map-and-Lot (294 pages, mill rate $6.630)
- **Output DB table:** `acquire.rome_me` (`id integer primary key`, `EPSG:4326` MultiPolygon)

## Why KVCOG FeatureServer instead of PDF digitization

The PDF tax maps hosted on `romemaine.com` are scanned raster images (0 embedded text, 0 vector drawings), while the town's own Property Maps page links directly to the public KVCOG/Maine `RomeTaxMapDigitization` ArcGIS FeatureServer covering all 33 map sheets (`01`–`31`, `14A`, `15II`) in EPSG:26919 with `Block_Numb`, `Lot_Number`, `Owner_Name`, `Address`, and `Acres` attributes.

## Pipeline

1. Download raw sources to `data/rome/raw/` (`kvcog_rome_parcels.geojson`, `2026_commitment_book_map_lot.pdf`, `rome_map_index.pdf`) and town boundary from `public.scratch_me_cousub` (`cosbidfp='2301163835'`) to `data/rome/reference/rome_boundary.geojson`.
2. `python3 src/me_rome/parse_tax_roll.py` — parses all 1,698 accounts from the 2026 Commitment Book and reconciles exact totals (`land=$409,512,600`, `building=$250,012,800`, `exempt=$8,306,700`, `assessment=$651,218,700`, `tax=$4,317,580.53`).
3. `python3 src/me_rome/clip_merge.py` — repairs 4 invalid source geometries (`make_valid`), applies 8 verified KVCOG attribute typo corrections (preserving `label_raw` and recording each fix in `note`), disambiguates duplicate `(map, lot)` keys across Black Horse Acres sections by owner-name matching, enforces zero-overlap in both UTM and post-quantization WGS84 plus a `< 1 m²` interior-hole sliver guard, links the 2026 commitment book (exact, loose, multi-lot merged signatures, and `14-071-77` range match), writes `output/rome/parcels.geojsonl` + `output/rome/sheets/*.geojsonl`, and renders `qa/rome/final_parcels_vs_tiger.png`.
4. `python3 src/me_rome/validate.py` — independently checks geometry validity, overlaps, TIGER containment, area ratios, and tax-roll coverage; writes `qa/rome/validation_report.json`.
5. `python3 src/me_rome/load_db.py` — loads `output/rome/parcels.geojsonl` into `acquire.rome_me` with GIST and attribute indexes.

## Validation Summary

| Metric | Value |
| --- | --- |
| Parcels | 1,739 (0 duplicate `parcelid`) |
| Invalid / empty | 0 |
| Overlaps (`> 1 m²`) | 0 (max `0.00 m²`) |
| Tiny holes (`< 1 m²`) | 0 |
| Total polygon area | 15,741.73 ac / 20,300.97 ac TIGER town (77.54%; gap is Great Pond, Long Pond, North Pond, Watson Pond, Little Pond, and road corridors) |
| TIGER containment | 99.9652% |
| With lot label | 1,739 / 1,739 (100.0%) |
| Tax-roll linked parcels | 1,674 / 1,739 (exact=1,630, loose=44; 65 unlinked are mostly State of Maine / Town of Rome / conservation / open space) |
| Distinct lots linked | 1,670 / 1,677 (99.58%; 27 of 33 sheets at 100%) |
| Accounts linked | 1,690 / 1,697 non-utility (99.59%); 1,690 / 1,698 total (CMP utility `99-099` is `$3,639,800`) |
| Parcel value linked | `$646,849,000 / $647,578,900` (99.89%) |
| Area ratio (`calc / taxacres`) | `n=1,440`, median `1.006`, p10 `0.752`, p90 `1.250`, 83.5% within ±25% |

## Documented KVCOG Attribute Corrections

Verified by owner name, acreage, and situs address against the 2026 Commitment Book:

- `FID 841`: `14A-042` → `14A-142` (Tobias Halperin, 0.66 ac, acct 151)
- `FID 1268`: `22-010` → `22-110` (Jon A. & Teresa A. Wathen, 0.65 ac, acct 1584)
- `FID 1653`: `23-003B` → `24-003B` (Susan J. LaBelle, 1.25 ac, acct 789)
- `FID 1301`: `23-003C` → `24-003C` (Sara LaBelle, 1.24 ac, acct 1777)
- `FID 1300`: `23-003D` → `24-003D` (Sandra LaBelle, 1.61 ac, acct 788)
- `FID 1344`: `24-027B` → `24-027A` (Karen S. Norman, 0.38 ac, acct 734)
- `FID 1633`: `25-013-13` → `25-019-13` (Deborah Dean & Francis Tracy, acct 310)
- `FID 1736`: `30-P63` → `30-P36` (John Gore, 0.57 ac, acct 1976)

Also matched `14-071-77` (merged KVCOG polygon) → acct 621 (`14-071`, situs `LOTS 71 TO 77`, 3.10 ac).

## Caveats / Unlinked Post-2024 Splits

Seven non-utility accounts (`1987`, `1991`, `1993`, `1994`, `1995`, `1996`, `1997`, totaling `$729,900` = `0.11%` of non-utility value) have no polygon in the August 2024 KVCOG FeatureServer and appear to be recent splits/additions:

- `1996` `06-008-A` (51.3 ac, `$19,600`, 7 Lakes Alliance, Inc)
- `1994` `07-025-A` (1.74 ac, `$85,800`, Hutchins / Willey)
- `1987` `07-027-A` (77.15 ac, `$170,200`, Labbe, Richard L)
- `1991` `08-023-C` (4.03 ac, `$31,600`, Landry / Gerow)
- `1997` `12-008-A` (1.06 ac, `$360,800`, Sprague Family Trust)
- `1993` `26-003-D` (6.81 ac, `$61,000`, Ward, John S)
- `1995` `29-033` (`$900`, Taylor, Jeff A)

Additionally, utility account `99-099` (Central Maine Power, `$3,639,800`) has no parcel polygon.
