# Pittston, ME — Official 2026 GIS + FY2027 Tax Roll Pipeline

Builds and loads the Town of Pittston, Maine (`cousubfp=59110`, `geoid=2301159110`,
Kennebec County) parcel layer into `acquire.pittston_me` using the Town's **official
April 1, 2026 GIS GeoPackage** joined to the **FY2027 Real Estate Tax Commitment Book**
(Tax Date April 1, 2026; Commitment Date August 5, 2026; Mill Rate 11.700).

> [!NOTE]
> The town's website moved from `pittstonmaine.org` to <https://www.pittstonmaine.gov/>.
> Its **Taxes & Assessing** page (<https://www.pittstonmaine.gov/pages/taxes-assessing>)
> links directly to Google Drive folders containing:
> - `GIS Data/GIS & Shape Files 2026.04.01/Parcel_Poly2026.gpkg` (source QGIS GeoPackage, `last_change = 2026-09-29T13:45:33Z`, EPSG:26848 NAD83 / Maine West ftUS)
> - `2026.04.01 Tax Map PDFs/` (40 PDFs exported from the same GeoPackage; e.g., `Tax Map R-2.pdf` printed `2026-09-30`, issued `4/1/2026`)
> - `Tax Commitment Books/FY2027 RE Tax Commitment Book (Map & Lot).pdf` (302 pp, native PDF text, 1,743 RE accounts)
>
> Using the town's authoritative source GeoPackage supersedes the legacy 2025 PDF
> vector-extraction scripts (`extract.py`, `ocr.py`, `assemble.py`, `georeference.py`,
> `run_all.py`), which remain in this folder for provenance.

---

## Pipeline (`src/me_pittston/`)

```
parse_roll.py  →  build_layer.py  →  render_qa.py  →  load_db.py
```

| Module | Role |
|---|---|
| `config.py` | Paths, Census FIPS (`2301159110`), `ALAND_M2`, CRS constants |
| `parse_roll.py` | Extracts all **1,743** FY2027 RE commitment accounts from `FY2027_RE_Commitment_MapLot.pdf` using PyMuPDF word bounding boxes; reconciles all 302 page totals and final grand totals to `$0.00` |
| `build_layer.py` | Cleans `Parcel_Poly2026.gpkg`, resolves duplicates/overlaps/invalid geoms, merges combined `&` accounts and multiparts, joins FY2027 accounts (incl. Roman numerals & secondary MHP/`-ON`/solar accounts), validates post-rounding in EPSG:4326 & EPSG:26919, writes `output/pittston/parcels.geojsonl`, `area_reconciliation.csv`, and `qa/pittston/validation_report.json` |
| `render_qa.py` | Renders `qa/pittston/final_parcels_vs_tiger.png` with matplotlib `PathPatch` + `Path([exterior, *interiors])` (full town + Kennebec riverfront village zoom) |
| `load_db.py` | Atomically loads `acquire.pittston_me` (`id integer PRIMARY KEY`, `taxyear integer`, `geom geometry(MultiPolygon,4326) NOT NULL`, GiST + attribute indexes) and runs PostGIS verification |

## Sources

- **Parcels (GIS):** `Parcel_Poly2026.gpkg` — Eastern Mapping Services, Newburgh, ME, updated thru April 1, 2026 (`2026-09-29`), <https://drive.google.com/file/d/1JlNJgDEUWemcs2maLQL1ojwOQEQ7sZPz/view?usp=drive_web>
- **Tax Map PDFs (cross-check):** `2026.04.01 Tax Map PDFs` folder, <https://drive.google.com/drive/folders/1x7FDxsbwhMIKFTh0pE6sMceGHBU1VbE5> (`Index.pdf` and `R-2.pdf` downloaded to `data/pittston/pdfs_2026/`)
- **Tax Roll:** `FY2027 RE Tax Commitment Book (Map & Lot).pdf` — Tax Date April 1, 2026, Commitment Date August 5, 2026, Mill Rate 11.700, 302 pages, <https://drive.google.com/file/d/1q_qf9VfUbuujD9fLNIwgMYBvZwtoQIg2/view?usp=drive_web>

## Key Cleaning & Reconciliation Steps

1. **Feature filtering:** Kept `PType = 'Parcel'` (1,675 of 1,703 raw features; dropped 2 `Road` ROWs = 430.3 ac, 15 `Water` polygons = 372.7 ac, 11 `Cemetery` polygons = 7.1 ac).
2. **Dropped 4 GIS editing artifacts:**
   - `fid=1672` (`R-6/18-II-1`, 9.33 ac): accidental pasted duplicate sitting ~1 km north over `R-6/9-2A` & `R-6/9-2` (`fid=173` matches `Parcel_Centroids_Acreage.gpkg`).
   - `fid=1694` (`R-4/8`, 0.000 m²) and `fid=1712` (`R-10/39`, 0.000 m²): zero-area split artifacts.
   - `fid=1619` (`NULL`, 0.88 m²): sliver artifact.
3. **Invalid geometry repair & rounding safety:** Repaired self-intersections on `R-12/59` (`fid=911`) and `U-13/17` (`fid=1310`) via `make_valid`, retained polygon parts only, stripped degenerate interior holes `< 1.0 m²` (`U-13/17` had a `0.0 m²` hole), and re-verified validity **after** 7-decimal-place coordinate rounding.
4. **Disambiguated 6 duplicate `MapLot` labels** (verified by acreage against FY2027 roll; original `MapLot` preserved in `label_raw`):
   - `R-7/64B` → `R-7/64C` (`fid=331`, 9.61 ac vs 10.01 ac)
   - `R-7/35` → `R-7/35A` (`fid=280`, 1.82 ac vs 2.00 ac)
   - `R-8/1A` → `R-8/1B` (`fid=459`, 91.39 ac vs 116.40 ac)
   - `R-10/19` → `R-10/19A` (`fid=651`, 3.70 ac vs 4.19 ac)
   - `U-21/10C` → `U-21/10D` (`fid=1456`, 2.71 ac vs 2.95 ac)
   - `R-13/14` → `R-13/14A` (`fid=1659`, 7.66 ac vs 7.94 ac)
5. **Unioned 13 multipart / combined groups:** 2 genuine multipart same-`MapLot` parcels (`U-25/4`, `R-13/36A`) + 11 combined `&` tax accounts (`R06-004 &-020`, `R06-011&011A`, `R07-028&-029`, `R09-040-1&2`, `R10-001&002`, `R10-004&009`, `R10-040&-042`, `R11-021B&C`, `R13-032&033`, `U08-008&009`, `U26-004&005`). `R12-014&014C` matched `R-12/14C` (`combined_partial`).
6. **Reconciled 2026 merge:** `R-2/2-3A` (38.36 ac = 2025 `R-2/2-3` 33.92 ac + `R-2/3` 4.44 ac) linked to FY2027 `R02-003` (40.0 ac, `reconciled_2026_merge`).
7. **Trimmed 3 tiny overlap slivers** (1.17–2.05 m²) on `R-12/53-1` vs `R-12/55-2` and `R-12/55` vs `R-12/55-4` / `R-12/55-10`.
8. **Secondary accounts:** 112 mobile-home-park sub-accounts (`R-8/6-*`, `U-2/5-*`, `U-2/12-*`, `U-11/10-*`, `U-12/4-*`, `R-7/25-1`, `U-21/16-1`), `-ON` structure accounts (`R-10/25-ON-*`, etc.), and `R06-020-SOLAR ON` are stored in `secondary_accounts` JSONB on their verified parent parcel (not double-counted into primary `total_value`).

## Results (measured — see `qa/pittston/validation_report.json`)

- **Parcels loaded (`acquire.pittston_me`):** **1,658** rows (`1,658` distinct `id`, `1,631` distinct non-null `parcelid`, `0` duplicate parcelids, `27` unlabeled GIS corridor/gap polygons incl. the 41.37 ac utility corridor)
- **Geometry & topology:** **0** invalid geometries (Shapely post-round & PostGIS `ST_IsValid`), **0** overlaps > 1 m² (`0.0 m²` in both Shapely & PostGIS), **0** interior-hole slivers < 5 m² (5 legitimate interior holes), **14** MultiPolygons
- **TIGER alignment (`2301159110`):** **20,069.5 ac** geodesic parcel union vs **20,590.8 ac** ALAND (**97.47%**); **99.99%** containment inside TIGER cousub (1.59 ac outside)
- **Commitment reconciliation (FY2027, 302 pp, 0 page mismatches):**
  - Grand totals parsed == printed exactly: Land `$133,245,500`, Building `$256,502,900`, Exempt `$34,291,600`, Total **`$355,456,800`**, Tax **`$4,158,844.97`**
  - **1,615** primary accounts linked (`$337,632,440`) + **112** secondary accounts linked (`$1,439,180`) = **1,727 / 1,743** accounts (**99.08%** total; **99.25%** of 1,740 non-utility accounts)
  - Linked value: **`$339,071,620 / $355,456,800`** (**95.39%** total; **99.57%** of non-utility `$340,534,200`)
  - 3 town-wide utility accounts (`001-001` CMP, `001-002` Maritimes & Northeast Pipeline, `001-003` Summit Natural Gas) total `$14,922,600` (4.20% of total valuation, no single parcel polygon)
  - 13 unmatched non-utility accounts (`$1,462,580`, 0.41% of total) are post-map splits/minor accounts absent from `Parcel_Poly2026.gpkg`
- **Area reconciliation (GIS geodesic vs FY2027 commitment acres, n=1,615):** **median ratio 1.000**, mean ratio **1.055**, median abs. error **6.1%**, **66.5%** within ±10%, **87.9%** within ±25%

## QA Visual

See `qa/pittston/final_parcels_vs_tiger.png` — full town and Kennebec Riverfront village zoom rendered with `PathPatch` + `Path([exterior, *interiors])`.
