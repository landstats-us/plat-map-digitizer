# Stockton Springs, Maine — Tax-Map Digitizer

Digitizes the 15 **ArcGIS GeoPDF** tax-map PDFs (`Map_R-1.pdf`–`Map_R-7.pdf`,
`Map_U-1.pdf`, `Map_U-2.pdf`, `Map_U-3-4.pdf`, `Map_U-5.pdf`–`Map_U-9.pdf`) for
the **Town of Stockton Springs** (Waldo County, FIPS `23027`, cousub
`2302774475`), reconciles them against the **2026 Real Estate Tax Commitment
Book** (committed September 1, 2026), loads `acquire.stocktonsprings_me`, and
runs through the `acquire` pipeline via `ME_STOCKTONSPRINGS_23027`.

## Sources

- **Tax maps (15 ArcGIS GeoPDFs + Index):**
  <https://www.stocktonsprings.org/index.asp?SEC=E2069417-8762-47F6-80F2-3B10DE635E3E&DE=DBE4E34F-A89F-4374-994F-A5B45AFF97E7&Type=B_BASIC>
  - Rural sheets: `Map_R-1.pdf` … `Map_R-7.pdf` (note `Map_R-4(1).pdf`)
  - Urban/village insets: `Map_U-1.pdf`, `Map_U-2.pdf`, `Map_U-3-4.pdf` (combined U-3/U-4), `Map_U-5.pdf` … `Map_U-9.pdf`
  - Index map: `01-Property_Map_Index_-_2025.pdf`
  - Issued `4/1/2025`, printed `11/25/2025` (36″×24″ / 2,592×1,728 pt)
- **Commitment book (2026 ActiveReports 11 / TRIO Real Estate Tax Commitment Book):**
  <https://www.stocktonsprings.org/index.asp?SEC=E2069417-8762-47F6-80F2-3B10DE635E3E&DE=D7A1ADE4-43B9-4A09-A0E5-6E05988FA55C&Type=B_BASIC>
  - `2026_RE_Tax_Commitment_Book_-_MapLot.pdf` (`09/01/2026`, 325 pp, mil rate `17.7`)
  - **1,642 accounts** (`1,642` unique, **1,642/1,642** with map/lot references)
  - Reconciled totals (`0` page mismatches): land `$116,384,470`, building
    `$201,429,660`, exempt `$29,651,930`, total **`$288,162,200`**, tax
    **`$5,100,471.94`**
- **Reference boundary:** TIGER `tiger_data.me_cousub` (`2302774475`,
  `ALAND` 50,860,917 m² = 12,568.0 ac; `AWATER` 26,385,601 m²; total incl.
  water 19,088.24 ac), `tiger_data.me_edges` (503 roads), and
  `tiger_data.me_faces` (21 water bodies).

## PDF structure & GeoPDF calibration

Every map sheet is a born-digital ArcGIS GeoPDF with:
- Embedded `/VP` viewport array referencing an indirect `/Measure X 0 R`
  `/Subtype /GEO` dict in `NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet`
  (including inverted y-ordering in `/BBox` and rotated `/LPTS` frames on rural
  sheets)
- Optional-content layers `Parcel_Poly` (in-map parcel boundaries, `'l'` and
  `'qu'` vector items), `Parcel_Poly_Gray` (adjacent-sheet parcels),
  `Parcel_Lot_Anno`, `Parcel_Acre_Anno`, `Parcel_Line_*`
- Searchable embedded vector text (`Arial-BoldMT` 4–12 pt for lot IDs,
  `Arial-ItalicMT` 3–12 pt for printed acreages)

`geo_utils.py` dereferences each sheet's indirect `/Measure` object and fits a
2D affine transform into `EPSG:26919` (NAD83 / UTM zone 19N) with
**0.0267–0.2797 m** max residual across all 15 sheets.

## Per-sheet digitization summary

Each sheet has a reproducible verification script in
`src/me_stocktonsprings/sheet_fixes/<S>.py` visually verified against zoomed
PDF crops and an annotated overlay PNG (`qa/stocktonsprings/<S>_verified.png`).
Merged counts below reflect `clip_merge.py` output (urban sheets prioritized
before rural sheets; partials dissolved into MultiPolygons; 0 overlaps):

| Sheet | Residual (m) | Merged parcels | Area (ac) | Labeled | Primary roll linked | Notes |
|---|---:|---:|---:|---:|---:|---|
| `R1` | 0.1377 | 173 | 2,681.5 | 172 | 172 | **173/173** incl. `30-ON`; recovered `p/o 120` (62.0 ac), `120-1`, `120A`, `117`, `25` |
| `R2` | 0.0329 | 251 | 3,332.9 | 251 | 251 | **259/263** incl. 7 `-ON` + `16-1` (`$4.4M` CMP); recovered `108` (`0.00005 pt` gap), swapped `103`/`105`, recovered 8 leader-arrow lots |
| `R3` | 0.0717 | 169 | 1,953.5 | 169 | 168 | **171/171** incl. 3 `-ON`; recovered 5 hooked parts across CMP `143` + 3 leader lots |
| `R4` | 0.2797 | 272 | 1,855.1 | 270 | 268 | **275/278** incl. 7 `-ON`; dissolved `33/34/35`, recovered `168/169`, `102OS`, 13 leader lots |
| `R5` | 0.2760 | 179 | 1,035.1 | 179 | 178 | **193/193** incl. 16 condo units on `76`; canonicalized `126-A..J`, `76B-LT4..7` |
| `R6` | 0.0420 | 59 | 268.8 | 59 | 57 | **120/120** incl. 64 Harbor View Dr condo units on `5I`; hooked `p/o 163` |
| `R7` | 0.0921 | 55 | 301.8 | 55 | 54 | **66/66** incl. 12 Spinnaker Ln condo units on `5` + `151-ON`; split `159B`/`159C` |
| `U1` | 0.2776 | 46 | 71.6 | 46 | 46 | **46/46** |
| `U2` | 0.0267 | 38 | 47.0 | 38 | 38 | **38/38**; split `29`/`30` (Mossy Rock Rd) and `31`/`32` (Seabar) along dashed `Parcel_Line_OP` |
| `U34` | 0.2468 | 72 | 89.4 | 72 | 72 | **72/72** |
| `U5` | 0.1621 | 48 | 54.0 | 48 | 48 | **50/50** incl. `34-ON` + combined `41 & 41B`; leader lot `26` |
| `U6` | 0.2783 | 64 | 82.0 | 64 | 64 | **64/64**; leader strip `44` |
| `U7` | 0.2775 | 40 | 60.3 | 39 | 39 | **39/39** (+1 unlabeled `0.0166 ac` stub) |
| `U8` | 0.2779 | 42 | 90.8 | 42 | 42 | **42/42**; closed `1.3e-6 pt` gap + unioned north cap from `Map_U-6.pdf` gray layer for lot `13` |
| `U9` | 0.0303 | 27 | 61.8 | 27 | 27 | **27/27** |
| **Total** | **0.03–0.28** | **1,535** | **11,985.5** | **1,531 (99.7%)** | **1,524** | **1,635 / 1,642 accounts (99.57%)** |

*(The 4 unlabeled polygons are: `R1` `0.4269 ac` strip between `8C`/`9`/`7`,
`R4` unnumbered `2.00 AC` access strip between `185–190` and RR, `R4` `?`
polygon along brook between `180`/`184`, and `U7` `0.0166 ac` stub along West
Eagle Way.)*

## Final validation (`validate.py`)

- **Parcels:** 1,535 (`Invalid/empty: 0`)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`)
- **Containment (TIGER Stockton Springs):** **99.8570%**
- **Total digitized area:** **11,985.50 ac** (**95.4%** of `ALAND` 12,568.0 ac;
  62.79% incl. Penobscot Bay water)
- **With lot label:** 1,531 / 1,535 (99.7%)
- **With taxacres:** 1,532 / 1,535 (99.8%)
- **2026 commitment linkage:** 1,524 / 1,535 parcels, **1,635 / 1,642**
  map/lot accounts (**99.57%**), **`$288,083,670 / $288,162,200` (99.97%)**
- **Geodesic `calcacres / taxacres` (`n = 1,531`):** median **`0.998`**, p10
  `0.851`, p90 `1.180`, **92.9% within ±25%**

## Key decisions & remaining gaps

- **Unclipped survey-grade GeoPDF polygons:** Keeps polygons unclipped against
  TIGER's generalized coastline and town line (`99.8570%` containment).
- **Combined/parent roll linkage (`clip_merge.py` + `parse_tax_roll.py`):**
  Condo units (`R5-76-A1..D16`, `R6-5I-A1..P64`, `R7-5-A1..C12`), `-ON`
  improvement-on-leased-land accounts, slash-combined accounts
  (`R4-033/034/035`, `R4-168/169`), combined polygon `U5-41 & 41B`, and CMP
  utility infrastructure account `R2-16-1` (`$4,405,370`) all link to their
  verified parent polygons (extra accounts preserved in `secondary_accounts`).
- **7 unlinked accounts (`$78,530`, 0.03% of roll value; `output/stocktonsprings/reconciliation_2026.json`):**
  1. `R2-007A` (acct `1712`, `30.98 ac`, `$9,690`) & `R2-007B` (acct `1844`, `5.17 ac`, `$21,260`) — post-split from mapped parent `R2-7` (`6.65 + 30.98 + 5.17 = 42.80 AC`)
  2. `R2-044` (acct `1131`, `0.6 ac`, `$0`) & `R4-047` (acct `1133`, `33.75 ac`, `$0`) — Searsport Water District pipeline easements (no fee polygon)
  3. `R2-079-1` (acct `463`, `1.22 ac`, `$10,730`) — undrawn split from `R2-79`
  4. `R4-195-2` (acct `1711`, `0.22 ac`, `$14,720`) — conveyed `05/22/2025`, after `4/1/2025` map issue date
  5. `R4-214` (acct `162`, `19.5 ac`, `$22,130`) — undrawn Central Maine Power account

## Repro

```bash
cd src/me_stocktonsprings
python3 parse_tax_roll.py       # parse & reconcile 2026 Commitment Book
python3 extract_sheet.py --all  # extract ArcGIS GeoPDF Parcel_Poly + vector text
for f in sheet_fixes/*.py; do python3 "$f"; done
python3 clip_merge.py           # stitch U* then R*, roll rollup, GeoJSONL export
python3 validate.py             # independent geometry & roll validation
python3 load_db.py              # load acquire.stocktonsprings_me

# Run through the acquire Ray pipeline:
cd ../../../acquire
python runner.py --url 'stocktonsprings://23027/stocktonsprings_me' --handler_name ME_STOCKTONSPRINGS_23027 --geoid 23027 --tail
```
