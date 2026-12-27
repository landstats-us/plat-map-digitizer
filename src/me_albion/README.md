# Albion, Maine — Tax-Map Digitizer

Digitizes the 17 born-digital **Autodesk AutoCAD Map 3D 2015** vector tax-map PDFs (`MAP-01.pdf`–`MAP-17.pdf`, plus `MAP-INDEX.pdf`, prepared by Aerial Survey & Photo, Inc., Norridgewock, Maine, April 1, 2026) for the **Town of Albion** (Kennebec County, FIPS `23011`, cousub `2301100590`, TIGER area `25,253.61 ac`), reconciles them against the **2026 Real Estate Tax Commitment Book** (`07/21/2026`, exact vintage match), validates geometry and linkage independently, and loads `acquire.albion_me`.

## Sources

- **Official website:** <https://townofalbionmaine.com>
- **Tax maps & commitment books page:** <https://townofalbionmaine.com/departments/tax-collector-treasurer/real-estate-property-tax-commitment-books-maps>
- **Tax map PDFs (17 sheets + index):**
  - Index: `https://townofalbionmaine.com/images/2026/MAP-INDEX.pdf` (`1"=2000'` legend, `/Measure` `61.44654 ft/pt`)
  - Rural: `https://townofalbionmaine.com/images/2026/MAP-01.pdf` … `MAP-15.pdf` (`1"=400'` legend; `/Measure` `12.30638 ft/pt` on `MAP-01`, `12.39857 ft/pt` on `MAP-02`–`MAP-15`)
  - Lovejoy Pond inset: `https://townofalbionmaine.com/images/2026/MAP-16.pdf` (`1"=200'` legend, `/Measure` `6.19928 ft/pt`)
  - Village inset: `https://townofalbionmaine.com/images/2026/MAP-17.pdf` (`1"=200'` legend, `/Measure` `9.00608 ft/pt`)
- **2026 Tax Commitment Book (ActiveReports 11 / TRIO, 239 pp, mil rate `14.700`, created 07/21/2026):**
  - <https://townofalbionmaine.com/images/2026/2026_Commitment_Book.pdf>
  - **1,376 unique accounts** (`1,372` with map/lot; `4` non-map/lot utility accounts: CMP `$11,963,200`, Spectrum `$389,100`, Dish Network `$1,900`, DirecTV `$1,100`)
  - Exact penny reconciliation against printed Page Totals and Final Totals (**0 page mismatches**):
    - Land: `$70,664,700`
    - Building: `$175,497,300`
    - Exempt: `$19,348,506`
    - Total assessment: `$226,813,494` (`$214,458,194` non-utility parcel book)
    - Tax: `$3,334,160.50`
- **Georeferencing reference:** `public.scratch_me_cousub` (`cosbidfp = '2301100590'`), `tiger_data.me_edges` (338 roads, 89 hydro), and `tiger_data.me_faces` (4 permanent water bodies incl. Lovejoy Pond).

## Methodology

1. **Vector layer extraction (`extract_sheet.py`):** All 18 PDFs are monochrome rotated (`/Rotate 90`) vector CAD plots with consistent linewidth semantics:
   - `lw=0.24 pt`: owner names, dimensions, deed hooks, wetland tufts
   - `lw=0.48 pt`: parcel boundaries, streams, and stroked parcel-number glyphs
   - `lw=0.72 pt`: road ROW casings (paired parallel edges + cubic Bezier curves)
   - `lw=0.96 pt`: dashed town boundary lines (long-dash-short-dash gaps bridged up to `26 pt`) and adjacent-map labels
   - `lw=1.56 pt`: sheet number (`MAP-01`–`MAP-17`) / sheet outlines (`MAP-INDEX`)
   Applied `page.rotation_matrix` and extracted `/VP /Measure /X /C` scale directly.
2. **Automated georeferencing (`georeference.py`):**
   - Aligned `MAP-INDEX.pdf` (`theta=-11.021°`, `bdy_med=0.0 m`, `rd+hy_med=28.0 m`) into `EPSG:26919` using FFT cross-correlation + Nelder-Mead chamfer refinement.
   - Aligned all 17 sheets independently against TIGER roads, town boundary (excluding short `M` adjacent-map letters), and hydro/water shorelines (dedicated Lovejoy Pond mask for `MAP-16`), keeping scale fixed at embedded `/Measure`.
   - Median road errors: `5.0–15.98 m` across most sheets (`MAP-04`, `MAP-09`, `MAP-16`: `5.0 m`; `MAP-05`, `MAP-07`: `7.0 m`; `MAP-10`, `MAP-11`, `MAP-12`, `MAP-17`: `10.0 m`; `MAP-16` pond shoreline `7.0 m`).
3. **Polygonization & glyph isolation (`polygonize_sheet.py`):**
   - Excluded tiny closed single-stroke digit loops (`<= 8.5 pt`, e.g., `'0'`) before `polygonize()` so `'0'` never becomes a fake `~160 m²` parcel polygon and remains intact for OCR.
   - Bridged AutoCAD plot-rounding gaps (`0.8 pt` unconditional snap) and short trim/dash breaks (`5.0 pt` forward ray).
   - Removed road corridors (`road_perim_frac >= 0.55` and mean half-width `<= 16 m`), permanent water (`>= 70%` TIGER water), tiny polygons (`< 200 m²`), and non-parcel interior-hole slivers (`area < 200 m²` or `compact < 0.25`).
   - Isolated floating `lw=0.48` parcel-number strokes by subtracting polygon/road/town boundary lines.
4. **Two-pass OCR labeling (`label_sheet.py`):**
   - Pass 1 renders crisp 8× oversampled black-on-white crops of isolated `lw=0.48` glyph clusters inside each parcel to local `glm-ocr` (`<= 4` workers, SHA1 cached, zero example lot numbers in prompt).
   - Pass 2 falls back to high-DPI source PDF crops for unmatched polygons `>= 0.08 ac`.
   - Rejects footage dimensions (`'`, `"`, `NNN.NN`) and folds hyphenated letter suffixes (`29A`/`29-A`, `21-A-1`/`21-A-01`, `60-O01` typo → `60-1`).
5. **Merge, clip & zero-overlap guard (`clip_merge.py`):**
   - Inset sheets `MAP-16` and `MAP-17` take priority over `MAP-01`–`MAP-15`.
   - Subtracts TIGER permanent water bodies from mixed shoreline blobs and clips to `albion_boundary.geojson`.
   - Enforces non-parcel interior-hole sliver guard (`area < 200 m²` or `compact < 0.25`).
   - Enforces exact 7-decimal-place WGS84 coordinate rounding (`round(x, 7)`) + iterative geodesic overlap shaving (`buffer(2e-6)` on residual overlaps `> 0.3 m²`) until **0 overlaps > 1 m²** remain.
   - Joins 2026 commitment-book records (multi-lot and `"ON"` leased-land accounts recorded cleanly via `multi_lot_part` / `secondary_accounts` without double-counting assessment value).

## Per-Sheet Summary

| Sheet | Merged polys | Calc acres | Drawn lots matched |
|---|---:|---:|---:|
| `MAP-01` | 134 | 1,872.2 | 73 / 87 |
| `MAP-02` | 53 | 1,672.9 | 40 / 57 |
| `MAP-03` | 199 | 2,112.3 | 139 / 154 |
| `MAP-04` | 104 | 1,730.2 | 71 / 79 |
| `MAP-05` | 94 | 1,522.6 | 71 / 74 |
| `MAP-06` | 97 | 1,369.7 | 80 / 91 |
| `MAP-07` | 104 | 1,715.5 | 75 / 79 |
| `MAP-08` | 92 | 1,390.6 | 74 / 82 |
| `MAP-09` | 100 | 1,618.7 | 72 / 81 |
| `MAP-10` | 146 | 1,300.8 | 112 / 124 |
| `MAP-11` | 55 | 966.2 | 49 / 58 |
| `MAP-12` | 85 | 1,440.2 | 75 / 82 |
| `MAP-13` | 56 | 883.5 | 42 / 43 |
| `MAP-14` | 58 | 903.2 | 53 / 62 |
| `MAP-15` | 60 | 1,445.2 | 33 / 39 |
| `MAP-16` | 76 | 201.5 | 71 / 81 |
| `MAP-17` | 146 | 363.7 | 118 / 123 |
| **Total** | **1,659** | **22,509.1** | **1,248 / 1,396 (89.40%)** |

## Final Validation (`validate.py` + PostGIS)

- **Parcels loaded (`acquire.albion_me`):** `1,659` (`id integer primary key`, `0` duplicate `parcelid`s)
- **Invalid / empty:** `0` (Shapely & PostGIS `ST_IsValid`)
- **Overlaps (`> 1 m²`):** `0` (`max = 0.00 m²` in Shapely & PostGIS `ST_Area(ST_Intersection::geography) > 1.0`)
- **Total digitized area:** `22,509.05 ac` / `25,253.61 ac` TIGER town (`89.13%` incl. Lovejoy Pond & roads)
- **TIGER containment:** `100.0000%`
- **With lot label:** `1,398 / 1,659` (`84.3%`)
- **Tax-roll linked polygons:** `1,201` primary exact matches + `47` `multi_lot_part`
- **Distinct lots linked:** `1,248 / 1,396` drawn (`89.40%`), `1,258 / 1,396` incl. multi-lot secondary accounts
- **Accounts linked:** `1,236 / 1,372` non-utility (`90.09%`) | `1,236 / 1,376` total
- **Parcel value linked:** `$195,673,144 / $214,458,194` (`91.24%`) | total book `$226,813,494` (`86.27%`, `$12.36M` is 4 utility accounts)
- **Area ratio (`calcacres / taxacres`, `n = 1,199`):** median **`0.969`**, p10 `0.561`, p90 `1.136`, **77.5% within ±25%**

## Remaining Caveats / Follow-Up

- ~6 open-match-line / dashed-border white gaps remain along sheet seams (`MAP-13`/`MAP-15`, `MAP-08`/`MAP-11`, `MAP-02`/`MAP-05`, `MAP-06`/`MAP-07`, `MAP-03` SE corner, `MAP-10` SE corner), plus ~8 tiny dashed-shoreline lots on `MAP-16` (`18`, `24`–`29`, `61`) — recoverable with targeted per-sheet closure fixes.
- Multi-segment parcels split by brooks/roads (e.g., `MAP-15` lot `17`, `MAP-01` lot `40`) remain as separate polygons with `~P2` suffixes and primary roll record assigned to the closest-area piece (accounting for the lower p10 area ratio `0.561`).
- Unlabeled stream-border/wetland slivers (`~260` polygons, mostly `< 0.5 ac`) are candidates for further cleanup if desired.

## Repro

```bash
cd src/me_albion
python3 parse_tax_roll.py
python3 extract_sheet.py --all
python3 georeference.py
python3 polygonize_sheet.py --all
python3 label_sheet.py --all
python3 clip_merge.py
python3 validate.py
python3 load_db.py
```
