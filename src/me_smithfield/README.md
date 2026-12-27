# Town of Smithfield, Maine — Parcel Digitization & Tax-Roll Linkage

- **Municipality:** Smithfield town, Somerset County, Maine (`county_geoid=23025`, `cosbidfp=2302569155`)
- **Official website:** https://smithfieldmaine.us/
- **Assessing / Tax Maps page:** https://smithfieldmaine.us/assessing/ (scanned 200-DPI 1-bit raster PDFs `Town-Map-1.pdf`–`Town-Map-22.pdf` and `2023-Complete-Set-of-Town-Maps.pdf`, Sep 2023)
- **Digital Tax Map (ArcGIS WebMap):** https://www.arcgis.com/home/webmap/viewer.html?webmap=d655d632fec44d9681f4e80e416fc9d1
- **Authoritative Vector Source (KVCOG):** `https://services7.arcgis.com/8reqIUumvYktzomD/arcgis/rest/services/Smithfield__Maine_WFL1/FeatureServer/1` (`SmithfieldParcels`, 938 polygons, public, owner `tallen_KVCOG`, `FMUPDAT` mostly `1/22/2020`, service item modified `2026-07-07`)
- **FY 2026-27 Real Estate Tax Commitment Book (Map-Lot Order):** https://smithfieldmaine.us/wp-content/uploads/2026/09/2026-27-RE-Committment-Book-MapLot-Order.pdf (170 pages, TRIO format, dated `08/14/2026`, re-uploaded `09/16/2026`, mill rate `$15.750`)
- **Output DB table:** `acquire.smithfield_me` (`id integer primary key`, `EPSG:4326` MultiPolygon)

## Why KVCOG FeatureServer instead of PDF digitization

The town's downloadable PDF tax maps (`Town-Map-1.pdf`–`Town-Map-22.pdf`) are scanned 1-bit JBIG2 raster images (200 DPI, no embedded text or vectors), while the Kennebec Valley Council of Governments (KVCOG) hosts Smithfield's official vector parcel layer (`Smithfield__Maine_WFL1/FeatureServer/1`) covering all 22 tax map sheets (`01`–`22`) plus `SmithfieldBoundary` (`FeatureServer/0`, `15,845.53 ac` vs TIGER `15,845.51 ac`). The Maine GeoLibrary `Maine_Parcels_Organized_Towns/FeatureServer/10` service returned `0` features for Smithfield.

## Pipeline

1. Raw sources in `data/smithfield/raw/`: `kvcog_smithfield_parcels.geojson` (938 polygons), `kvcog_smithfield_boundary.geojson`, `2026_27_re_commitment_maplot.pdf`, and `2026_27_mill_rate.pdf`; TIGER boundary fetched from `public.scratch_me_cousub` (`cosbidfp='2302569155'`) to `data/smithfield/reference/smithfield_boundary.geojson`.
2. `python3 src/me_smithfield/parse_tax_roll.py` — parses all 998 accounts from the FY 2026-27 commitment book (incl. utility `001-CMP`, leased-land `003-ON13`, `008-ON 20`, `-ON`, `-L*`, and condo units `004-001-C1..C15` and `016-025-C1..C18`) and reconciles exact totals (`land=$76,705,400`, `building=$103,806,500`, `exempt=$7,802,250`, `assessment=$172,709,650`, `tax=$2,720,178.34`).
3. `python3 src/me_smithfield/clip_merge.py` — drops 2 degenerate sub-1 m² GIS slivers (`OID 909`, `OID 910`), applies 4 verified KVCOG attribute typo corrections (preserving `label_raw` and recording fixes in `note`), assigns clean labels to 3 unnumbered non-parcel polygons (`02-CEMETERY-1`, `08-WETLAND-1`, `08-WETLAND-2`), disambiguates multi-part GIS lots with `-P1`/`-P2` suffixes, enforces zero-overlap in both UTM and post-quantization WGS84 plus a `< 1 m²` geodesic interior-hole sliver guard, links parent condo/leased-land sub-accounts as `secondary_accounts`, writes `output/smithfield/parcels.geojsonl` + `output/smithfield/sheets/*.geojsonl`, and renders `qa/smithfield/final_parcels_vs_tiger.png`.
4. `python3 src/me_smithfield/validate.py` — independently checks validity, overlaps, tiny holes, TIGER containment, area ratios, and tax-roll coverage; writes `qa/smithfield/validation_report.json`.
5. `python3 src/me_smithfield/load_db.py` — loads `output/smithfield/parcels.geojsonl` into `acquire.smithfield_me` with GIST and attribute indexes.

## Validation Summary

| Metric | Value |
| --- | --- |
| Parcels | 936 (0 duplicate `parcelid`) |
| Invalid / empty | 0 |
| Overlaps (`> 1 m²`) | 0 (max `0.00 m²`) |
| Tiny holes (`< 1 m²`) | 0 |
| Total polygon area | 12,614.23 ac / 15,845.51 ac TIGER town (79.61%; gap is North Pond, East Pond, and road corridors) |
| TIGER containment | 98.7687% (slight northern/eastern town-line offset vs TIGER `2302569155`) |
| With lot label | 936 / 936 (100.0%) |
| With `taxacres` | 927 / 936 (99.0%) |
| Tax-roll linked parcels | 920 / 936 (exact=913, loose=7) |
| Distinct lots linked | 961 / 987 (97.37%; primary=914/987; 12 of 22 sheets at 100%) |
| Accounts linked | 970 / 997 non-utility (97.29%); 970 / 998 total |
| Parcel value linked | `$167,520,590 / $170,646,650` (98.17%; total book incl. CMP utility `001-CMP` `$2.063M`: 97.00%) |
| Parcel tax linked | `$2,638,450.61 / $2,687,686.09` (98.17%; total book `$2,720,178.34`) |
| Area ratio (`calc / taxacres`) | `n=927`, median `1.023`, p10 `0.803`, p90 `1.422`, 79.3% within ±25% |

## Documented KVCOG Cleaning & Attribute Corrections

Dropped degenerate GIS slivers (`< 1 m²`):
- `OID 909`: `022-` (`0.00 m²`)
- `OID 910`: `002-001-A` (`0.29 m²` sliver duplicate of `OID 101`, `43.82 ac`)

Verified `MAP_BK_LOT` attribute corrections:
- `OID 168`: `003-08-K` → `03-028K` (`STATE_ID=-003-028-K`, Cunliff Ln, 6.19 ac, acct 870)
- `OID 715`: `014-037` → `14-038` (`STATE_ID=-014-038`, 205 Lake View Dr, 0.06 ac, acct 810)
- `OID 723`: `014-045` → `14-045A` (0.03 ac Lake View Dr Peters lot, acct 630; `OID 721` is 0.07 ac `014-045`)
- `OID 849`: `019-008` → `19-009` (`STATE_ID=-019-009`, 6 Fitzgerald Ln, 0.15 ac, acct 163)

Note on `OID 15` (`016-025`): kept as `16-025` despite stale `STATE_ID=-001-025`, because `TYPE=SUBDIVIDED` and it represents the parent lot for condo/camp units `016-025-C1`–`C18` (20 accounts, ~$3.0M).

## Caveats / Unlinked Post-2020 Splits

- 27 non-utility FY 2026-27 accounts (`$3,126,060` = `1.83%` of parcel book value) have no matching polygon in KVCOG's January 2020 snapshot — 23 of the 27 are newer accounts `1091`–`1126` (post-2020 subdivisions/splits), plus `437` (`002-003-A`, split from `002-003`), `816` (`001-014A`, split from `001-014`), `1007` (`001-016-A-2`), and `1040` (`003-013A`, Town of Smithfield 0.26 ac). Full list is in `qa/smithfield/validation_report.json`.
- 16 GIS polygons have no direct FY 2026-27 tax-roll match: 3 unnumbered features (`02-CEMETERY-1`, `08-WETLAND-1` 254.62 ac, `08-WETLAND-2` 146.68 ac), 3 exempt/institutional (`05-005A` MSAD 54, `08-050` Gould Cemetery, `15-027` Cemetery), 3 tiny 0.02 ac East Pond island lots (`21-013..015`), and 7 pre-split/retired parent lots (`01-014`, `02-001B`, `03-014`, `03-014A`, `03-023C`, `09-025`, `09-037`).
- Utility account `156` (`001-CMP`, Central Maine Power Co., `$2,063,000`, `TOWN WIDE`) has no parcel polygon.
- Unquantified slight north/east town-line offset produces `98.77%` TIGER containment (`155.32 ac` outside `2302569155`, mostly along the northern and eastern lines).
