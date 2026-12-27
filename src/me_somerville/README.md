# Somerville, ME — Plat Map Digitizer & Tax Roll Loader

Digitizes the Town of Somerville, Maine **2024 Property Maps** (16 Esri ArcMap 10.4.1
**Geospatial PDFs** + Index, April 1, 2024, Northern Geomantics, Inc.) directly into
NAD83 / UTM zone 19N (`EPSG:26919`) using each PDF's embedded `/VP` `/BBox` `/Measure`
(`/LPTS`, `/GPTS`) transform and Optional Content Groups (OCGs), joins the **2026-2027
Real Estate Tax Commitment Book** (dated `09/30/2026`, mil rate `14.450`), validates
topology and geodesic areas, and loads `acquire.somerville_me` (`EPSG:4326`).

Sources:
- Town page: <https://www.somervillemaine.org/home/services/addressing-officer-tax-assessment>
- Tax maps: `Map01.pdf`–`Map16.pdf` + `Map_Index.pdf` (April 1, 2024, Northern Geomantics, Inc.; verified byte-identical to Google Drive links on the town page)
  - Maps 1–10: `1″ = 400′` (main town grid)
  - Maps 11–16: `1″ = 100′` (Long Pond lakefront insets)
- Tax roll: **2026-2027 Real Estate Tax Commitment Book** (`commitment_2026_2027_re.pdf`, 103 pages, created `09/30/2026`, mil rate `14.450`, Drive ID `1dWJivjEk37yZ4Zaasksg0YGLeiOhi6pC`)

---

## Key upgrades over the initial prototype

The initial version ignored the embedded GeoPDF projection metadata and treated the
16 sheets as axis-aligned north-up images placed from the Index label centers — leaving
**~143 m** town-line error, giant inter-sheet gaps (**69.7 %** coverage), **37 overlap
pairs (84.4 ac)**, only **407** parcels, and no tax-roll join.

Inspection revealed that every Somerville PDF is a rotated (`-12.0°`) Esri ArcMap
**Geospatial PDF** carrying:
1. Exact NAD83 / UTM zone 19N (`/VP` `/BBox` `/Measure` `/LPTS` `/GPTS`) georeferencing
   matching GDAL's PDF driver GeoTransform to **≤ 0.0003 m** (`Map01`–`Map16`).
2. Clean PDF **Optional Content Groups (OCGs)**:
   - `Parcels_a` — pure parcel, ROW-edge, and townline strokes (zero stipple/legend noise)
   - `ROW` — public road right-of-way polygons
   - `Lakes, ponds, rivers` — filled lake/pond/river polygons
   - `ME_HYD24_A` — single-line streams/brooks (kept separate so streams don't slice through parcels; applied only when surgically splitting a multi-rolled face such as `003-63` / `003-65`)
   - `Lots_48h` / `Lots_12h` — extractable vector lot-number labels (no OCR needed)
   - `Other ROWs` — easements/utility corridors (excluded from polygonization)

Because all 16 sheets are exported from one ArcMap town-wide parcel fabric in exact
UTM 19N coordinates, bridging per-sheet ArcMap dashed lines + straight perimeter townline
gaps and running **one global planar polygonization** produces a seamless, disjoint
fabric with **0 overlaps > 1 m²**, **0 invalid geometries**, and full interior-hole
preservation.

## Pipeline (`src/me_somerville/`)

```
download → parse_tax_roll → extract → build_fabric → validate → load_db
```

```bash
cd src/me_somerville
python3 download.py   # optional (PDFs already present in data/somerville/pdfs/)
python3 run_all.py    # runs parse_tax_roll .. load_db
```

| Module | Role |
|---|---|
| `config.py` | paths, sheet lists, Drive IDs, vintages, CRS, DB table |
| `geo_utils.py` | embedded GeoPDF `/VP` `/Measure` affine extraction, CRS transforms, GRS80 geodesic area, GeoJSONL IO |
| `parse_tax_roll.py` | parses the 103-page 2026-2027 RE Commitment Book PDF with exact page-by-page + grand-total reconciliation |
| `extract.py` | in-memory OCG content-stream isolation (`Parcels_a`, `ROW`, `Lakes, ponds, rivers`, `ME_HYD24_A`, `Hooks`, `Lots_*`) projected to exact UTM 19N |
| `build_fabric.py` | per-sheet dash/T-junction bridging, perimeter townline gap closure (`≤ 5 m` off TIGER), global planar `polygonize`, surgical `ME_HYD24_A` split for multi-rolled faces, Kinney Island (`015-14`) assignment, multi-part merge, 2026 tax-roll join |
| `validate.py` | topology/overlap/hole/duplicate checks, geodesic area & containment vs TIGER 2024 `cousub` (`2301569645`), `PathPatch` + `Path([exterior, *interiors])` QA plot, `validation_report.json` |
| `load_db.py` | loads `acquire.somerville_me` (`id integer PRIMARY KEY`, valid `geometry(MultiPolygon, 4326)`, indexes matching `acquire.etna_me` / `acquire.belmont_me`) |

## Results (`qa/somerville/validation_report.json`)

- **Parcels loaded (`acquire.somerville_me`)**: **541** unique `parcelid`s (`uniq_id=541`, `invalid=0`, `empty=0`, `bad_srid=0`, `overlaps_gt_1m2=0`)
- **Labels matched**: **565 / 565** (`0` unmatched)
- **Georeference**: townline vs TIGER 2024 median **0.68 m** (p75 `27.2 m`, p95 `65.7 m`, max `328.8 m` — real surveyed townline differences vs generalized TIGER along the eastern/SW borders; unclipped)
- **Geodesic area**: **13,752.2 ac** total (**98.0 %** of TIGER `ALAND` `14,040.0 ac`; `13,663.0 ac` inside TIGER cousub = **93.6 %** of total cousub area `14,598.8 ac`)
- **Containment**: **99.35 %** inside TIGER 2024 cousub (`1` parcel mostly outside: `015-14` Kinney Island, marked `(Windsor)` on `Map15` but taxed by Somerville)
- **Interior holes**: `13` polygons preserving `18` genuine interior holes (e.g., `001-39` around `001-40` and pond/cove)
- **Area vs `taxacres`**: median ratio **`1.000`** (`p10 = 0.781`, `p90 = 1.417`; `62.5 %` within 10 %, `75.8 %` within 25 %)
- **Tax-roll reconciliation (exact to the penny, `0` bad page totals)**:
  - `556` total accounts (`554` with map-lot / non-zero; `2` blank `$0` placeholders: `626`, `1789`)
  - Land `$51,182,100` + Building `$57,326,800` − Exemptions `$11,336,000` = Total **`$97,172,900`**; Tax **`$1,404,149.03`**
- **Tax-roll linkage**:
  - **535 / 554** accounts (**96.6 %**) across **534 / 541** polygons (**98.7 %** of loaded parcels have `taxyear=2026`, owner, and value)
  - **`$87,122,600` / `$97,172,900`** (**89.7 %** of total roll value; **`98.5 %`** excluding the 3 unmapped linear utility accounts `$8,724,900`)
  - Primary values sum in DB: `$87,076,200` (+ `$46,400` secondary account `600` stored in `secondary_accounts` JSONB on `001-30-1`)

## Notes & documented edge cases

- **3 unmapped linear utilities (`$8,724,900`)**: `001-51` (CMP, `$4,583,000`), `001-52` (Maine Electric Power Co., `$1,942,600`), `003-87` (Maritimes & Northeast Pipeline, `$2,199,300`).
- **16 other unlinked 2026 accounts (`$1,325,400`)**: mostly post-April-2024 lot splits recorded after the map vintage (e.g., `001-44-1`, `003-69-1`, `003-70-1`, `004-38-2`, `006-3`, `008-1-1`, `008-4-1A`, `008-21-2`, `010-22-1`) plus `001-52-MEP`, `002-43`, `006-26-1`, `008-13-1`, `008-52`, `009-5-1`, `009-11`. Full list in `output/somerville/unlinked_tax_accounts.json`.
- **7 map-only / unrolled lots**: `002-7-1`, `003-82`, `003-84`, `004-21-1`, `009-7-2`, `010-10`, `010-46` (drawn and labeled on the 2024 maps; absent from the 2026 commitment book — likely tax-exempt, merged, or retired).
- **Duplicate normalized map-lot in commitment book (`001-30-1`)**: Account `613` (`001-030-1`, `5.60 ac`, `11 South Colby Rd`, `$37,900`) matches the mapped `001-30-1` polygon (`6.58 ac`) on South Colby Rd; Account `600` (`001-030-001`, `8.00 ac`, `3365 Turner Ridge Rd`, `$46,400`, sold `02/10/2026`) is stored in `secondary_accounts` JSONB and flagged in `note`.
- **`015-14` (Kinney Island)**: `Map15` labels the island `Kinney Island / (Windsor)` with no numeric lot label; assigned to Account `229` (`015-14`, `KINNEY ISLAND`, `3.13 ac`, `$115,500`; mapped island face `1.81 ac`).
- **Multi-label face `001-39` / `001-41`**: `001-41` is absent from the 2026 roll and shares the `89.21 ac` face with `001-39` (`90.23 ac` taxed); kept as `001-39` (`89.68 ac` total including adjacent small strip) with `001-41` noted.

## QA artifacts

- `qa/somerville/final_parcels_vs_tiger.png` — full-town fabric + Long Pond insets + `001-39` interior-hole zoom rendered via `PathPatch` + `Path([exterior, *interiors])`
- `qa/somerville/validation_report.json` — full validation & reconciliation metrics
