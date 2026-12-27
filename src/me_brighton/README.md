# Brighton Plantation, Maine (`me_brighton`)

Digitized 2026 parcel layer for **Brighton Plantation** (Somerset County, Maine; `county_geoid=23025`, `cosbidfp=2302507380`, TIGER area `25,557.1 ac`).

## Sources
- **Tax maps**: Hamlin Associates Inc. — http://hamlinassociatesinc.com/Brighton/ListFilesvb.aspx
  - 4 native 300 dpi 1-bit CCITT PDFs (`MAP 1.pdf`–`MAP 4.pdf`, ~10800×7220 px, uploaded 2026-07-30):
    - `MAP 1`: Town overview & index (`1" = 2540 ft`), plus Smith Pond inset (`13, 14, 15`), Route 151 inset (`1" = 600'`, lots `5-1`–`5-4-1`), and NE inset (`7, 7-1, 7-1-1, 8, 8-1`). Lot 1 (`01-01-00-00`, Weyerhaeuser / former Plum Creek) is the town-wide remainder.
    - `MAP 2`: SW quadrant (`1" = 660 ft`)
    - `MAP 3`: SE quadrant (`1" = 660 ft`)
    - `MAP 4`: Central-East (`1" = 660 ft`), plus Village inset (lots `1`–`10`)
- **2026 Valuation Book**: http://hamlinassociatesinc.com/Brighton/Docs/ValuationBook.PDF (36 pp., dated 2026-08-11; 227 total records, exact dollar match to PDF Grand Totals).
- **Public GIS check**: No Brighton Plantation parcels exist in Maine GeoLibrary `Maine_Parcels_Organized_Towns/FeatureServer/10` (count = 0). No municipal `.maine.gov` domain resolves.
- **Reference boundary/roads/water**: `public.scratch_me_cousub` (`cosbidfp = '2302507380'`), `tiger.edges`, `public.overture_water`.

## Pipeline
1. `parse_tax_roll.py` -> `data/brighton/work/tax_roll_2026.json`
2. `georeference.py` -> `data/brighton/work/transforms.json` + `qa/brighton/georef_map{1..4}.png`
3. `vectorize.py` -> `data/brighton/work/faces_*.geojsonl` + `qa/brighton/faces_*.png` (block-min downsample, speckle filter, minimal gap bridges, distance-transform Voronoi centerline expansion)
4. `clip_merge.py` -> `output/brighton/parcels.geojsonl` (strict zero-overlap priority stack, town boundary clip, major pond cutout from Lot 1 remainder, tiny interior hole cleanup)
5. `validate.py` -> `qa/brighton/validation_report.json` + `qa/brighton/final_parcels_vs_tiger.png`
6. `load_db.py` -> `acquire.brighton_me`

## Known Caveats
- **2026 Valuation Book**: `01-01-00-00` (Weyerhaeuser Company) prints `#######` for acreage in Microsoft Access (`taxacres = NULL`); Map 1 prints `17,006 AC` (historic, before later carve-offs), and Supplemental Totals imply ~`15,800 ac` net.
- **Combined multi-lot accounts (`is_multi_lot = true`)**:
  - `04-22-00-00` (Peter Richmond, `2,488.0 ac`) combines 16 subsidiary `$0` lots across Maps 1–4 (`secondary_records`). Combined polygon area = `2,280.4 ac` (`0.917` ratio).
  - `02-44-02-00` (William & Carol Mints, `149.3 ac`) combines `44-1`, `44-3`, `44-4`. Combined polygon area = `136.2 ac` (`0.913` ratio).
  - `03-25-00-00` (`8.0 ac`) encompasses `03-25-01-00` (`22.9 ac`) on Map 3.
- **Schematic/oversized Map 1 & village lots**: `01-03` (`7 ac` printed, `86 ac` drawn), `01-13`/`01-14` (`2.5 ac` each, drawn enlarged at Smith Pond inset), `01-07` (`42 ac` printed, `92 ac` in NE inset box), `01-08-1` (`6 ac` printed, `0.96 ac` box), `04-07-1` (Town Hall, small corner triangle), `04-24-7`/`04-33` (small icon boxes).
- **Unmapped land-bearing tax-roll IDs** (excluded from polygon layer because not individually delineated on Maps 1–4): `01-01-01-00` (2.37 ac town lot), `02-06-00-98` (1.0 ac), `02-16-00-00` (1.0 ac), `02-26-00-99` (2.0 ac), `02-44-05-00` (248.0 ac Mints parent tract), `03-04-00-00` (1.68 ac), `03-27-00-00` (0.25 ac), `04-17-01-00` (0.5 ac).
- **Non-polygon records** (8): `05-01-00-00`, `05-02-00-00` (personal property), `01-99-00-00` (CMP power lines), and 5 `-99` buildings-on-leased-land (`$0` land value).
