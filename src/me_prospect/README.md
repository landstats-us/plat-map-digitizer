# Prospect, Maine — Tax-Map Digitizer

Digitizes the 12 **ArcGIS Pro 3.6.1 GeoPDF** tax-map PDFs (`Map1.pdf`–`Map12.pdf`)
for the **Town of Prospect** (Waldo County, FIPS `23027`, cousub `2302761210`),
reconciles them against the **2025 Real Estate Tax Commitment Book**
(committed October 21, 2025), loads `acquire.prospect_me`, and runs through the
`acquire` pipeline via `ME_PROSPECT_23027`.

## Sources

- **Tax maps (12 ArcGIS Pro GeoPDFs):** <https://prospectmaine.gov/assessor/>
  - Rural sheets: `Map1.pdf` … `Map11.pdf` (`1"=400'`, 36″×24″ / 2,592×1,728 pt)
  - Village inset: `Map12.pdf` (`1"=200'`, 36″×24″ / 2,592×1,728 pt)
  - Direct URLs: `https://prospectmaine.gov/wp-content/uploads/2026/03/Map{1..12}.pdf`
- **Commitment book (TRIO Real Estate Tax Commitment Book):**
  - 2025 (`10/21/2025`, 104 pp, mil rate `10.3`):
    <https://prospectmaine.gov/wp-content/uploads/2025/12/2025-Commitment-Book.pdf>
  - **621 accounts** (621 unique, 620 with map/lot, 1 without map/lot)
  - Reconciled totals (0 page mismatches): land `$63,597,430`, building
    `$104,123,161`, exempt `$46,731,365`, total **`$120,989,226`**, tax
    **`$1,246,189.24`**
- **Reference boundary:** TIGER `tiger_data.me_cousub` (`2302761210`,
  `ALAND` 46,853,424 m² = 11,577.7 ac; `AWATER` 5,474,165 m²; total incl. water
  12,930.48 ac), `tiger_data.me_edges` (220 roads), and `tiger_data.me_faces`
  (29 water bodies).

## PDF structure & GeoPDF calibration

Every PDF is a born-digital ArcGIS Pro 3.6.1 GeoPDF with:
- Embedded `/VP` `/Measure /Subtype /GEO` georeferencing in
  `NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet`
- An optional-content layer (`OCG`) named `'Parcels'` holding closed parcel
  polygons
- Searchable embedded vector text (no OCR needed)

`geo_utils.py` extracts each sheet's `/VP` viewport corners and fits an affine
transform into `EPSG:26919` (NAD83 / UTM zone 19N) (`data/prospect/work/transforms.json`):

| Sheet | Scale | Max affine residual (m) |
|---|---:|---:|
| `M01` | `1"=400'` | 0.0032 |
| `M02` | `1"=400'` | 0.2789 |
| `M03` | `1"=400'` | 0.2013 |
| `M04` | `1"=400'` | 0.2013 |
| `M05` | `1"=400'` | 0.0028 |
| `M06` | `1"=400'` | 0.2793 |
| `M07` | `1"=400'` | 0.1960 |
| `M08` | `1"=400'` | 0.0025 |
| `M09` | `1"=400'` | 0.2765 |
| `M10` | `1"=400'` | 0.0024 |
| `M11` | `1"=400'` | 0.2769 |
| `M12` | `1"=200'` | 0.2781 |

All 12 sheets intersect the Prospect town boundary with **0.0024–0.2793 m** max
affine residual.

## Per-sheet digitization summary

Each sheet has a reproducible verification script in `src/me_prospect/sheet_fixes/<S>.py`
produced and visually verified against its PDF render. Nine of twelve sheets hit
**100%** of their expected 2025 commitment-book map/lot accounts (with `-0-99` /
`-0-98` building/tower sub-accounts rolled up onto their parent land polygons in
`clip_merge.py`).

| Sheet | Merged parcels | Area (ac) | Labeled | Roll 2025 linked / expected |
|---|---:|---:|---:|---:|
| `M01` | 77 | 1,218.1 | 77 | 79 / 80 |
| `M02` | 41 | 944.6 | 41 | 42 / 42 |
| `M03` | 61 | 1,347.6 | 61 | 61 / 61 |
| `M04` | 35 | 574.9 | 35 | 36 / 36 |
| `M05` | 112 | 1,537.8 | 112 | 117 / 117 |
| `M06` | 32 | 920.4 | 32 | 32 / 32 |
| `M07` | 8 | 446.1 | 8 | 9 / 10 |
| `M08` | 34 | 1,113.3 | 34 | 35 / 35 |
| `M09` | 49 | 1,274.1 | 49 | 51 / 51 |
| `M10` | 81 | 852.8 | 81 | 81 / 81 |
| `M11` | 40 | 1,174.3 | 40 | 42 / 42 |
| `M12` | 33 | 124.3 | 32 | 32 / 33 |
| **Total** | **603** | **11,528.3** | **602 (99.8%)** | **617 / 620 (99.52%)** |

*(The single unlabeled polygon is Maple Grove Cemetery on `M12`, `12-UNK-001`, 4.20 ac,
drawn as a closed white `Parcels` polygon with no lot number or roll account. Home
sheets carry the cross-sheet dissolved totals for `3-1` on `M03`, `10-9-1` on `M10`,
and `8-9` on `M08`.)*

## Final validation (`validate.py`)

- **Parcels:** 603 (`Invalid/empty: 0`)
- **Overlaps (> 1 m²):** 3 tiny WGS84 rounding slivers (`max = 1.77 m²`)
- **Containment (TIGER Prospect):** **99.8928%**
- **Total digitized area:** **11,528.28 ac** (**99.6%** of `ALAND` 11,577.7 ac;
  89.16% incl. water)
- **With lot label:** 602 / 603 (99.8%)
- **With taxacres:** 596 / 603 (98.8%)
- **2025 commitment linkage:** 601 / 603 parcels, **617 / 620** map/lot accounts
  (**99.52%**), **`$107,515,566 / $120,989,226` (88.86%)** — **99.95%** of
  real-estate parcel value (`$107,515,566 / $107,572,216`) excluding the
  town-wide CMP utility account `01-99`
- **Geodesic `calcacres / taxacres` (`n = 596`):** median **`1.011`**, p10
  `0.821`, p90 `1.311`, **85.2% within ±25%**

## Key decisions & 10-subagent forensic audit fixes

- **Cross-sheet `P/O M-L` recovery (`recover_cross_sheet.py`):**
  - **`10-9-1`** (CMP transmission corridor, `192.0 ac` roll): recovered across
    `M02` (5 faces), `M03` (4 faces incl. hooked `face#299`), `M04` (1), `M06`
    (4), `M08` (1), and `M12` (3), unioned onto home sheet `M10` (`27.45 ac` →
    **`162.41 ac`**, `0.846x`).
  - **`3-1`** (State of Maine Marsh River / shoreline corridor, `266.0 ac` roll):
    recovered `M03` `face#35` (`29.70 ac` tied by 3 `Misc_Lines` hooks), `M09`
    (`POFACE #9`, `#31`, `#34`, water-clipped), and `M11` (`P/O 3-1`, `98.69 ac`
    west/south peninsula shore), unioned onto home sheet `M03` (`91.99 ac` →
    **`267.66 ac`**, `1.006x`).
  - **`8-9`** (Boynton, `301.0 ac` roll): recovered `M06` (`2.95 ac` uncovered)
    and `M12` (`1.29 ac` uncovered) wedges south of `M08`'s neatline (`253.51 ac`
    → **`257.73 ac`**, `0.856x`).
- **Primary vs sub-account selection (`clip_merge.py`):** `_pick_primary` now
  prefers `is_sub_acct=False` first so `-00-99` tower leases never overwrite
  parent landowners (`9-22` → `HYK, JOHN JR`, `104.5 ac`; `4-5` → `SMOLK, MARK`,
  `5.0 ac`).
- **Verified hook / roll merges:**
  - `9-22-1` (`2.94 ac` triangle carved from `9-22`) linked directly to Maine
    RSA #4 cell-tower account `363` (`09-22-00-99`, `3.0 ac`, `$995,480`;
    `0.980x`), leaving `9-22` at `101.82` vs `104.5 ac` (`0.974x`).
  - `5-27` (`71.15 ac`, `$0`, acct `167`, `(w/ 5-27-3)`, shared deed `B4913P240`)
    merged into `5-27-3` (`7.87` → **`79.02 ac`** vs `68.3 ac`, `1.157x`; acct
    `167` kept as secondary).
  - `10-16` (`1.38 ac`, black Z-hook `Misc_Lines[261]` to `10-16-1`) merged into
    `10-16-1` (`3.46` vs `2.20 ac`; deed review noted).
  - `M01` hooked `52'×881'` strip (`1.045 ac`, split Z-hook `Misc_Lines[1]/[2]`)
    recovered as `p/o 28` (`74.12` vs `71.0 ac`, `1.044x`).
- **Unclipped survey-grade GeoPDF boundary:** `clip_merge.py` keeps the ArcGIS
  Pro GeoPDF polygons unclipped against TIGER's generalized town line,
  preserving `M02` lots `4` (1.89 ac) and `4-1` (0.96 ac) while keeping TIGER
  containment at **99.8928%**.
- **Excluded non-Prospect / unlotted strips:** `38.06 ac` `(Stockton Springs)`
  box on `M04` (eastbound hook into Stockton Springs), unlotted Aroostook /
  CM&Q Railway ROW south of `M09` (`9-8` is already `82.65` vs `70.5 ac`), and
  road ROWs.
- **3 unlinked map/lot accounts (`output/prospect/reconciliation_2025.json`):**
  1. `01-99` (account `99`, Central Maine Power Co., **`$13,417,010`**) — town-wide
     utility poles/lines with no parcel polygon (trailing value leak stripped in
     `parse_tax_roll.py`)
  2. `12-08-04` (account `96`, Central Maine Power, **`$56,650`**, 4.0 ac) —
     confirmed absent across all 12 PDFs
  3. `07-02` (account `489`, Searsport Water & District, **`$0`**, 10.0 ac) —
     confirmed absent across all 12 PDFs
- **2 unlinked drawn polygons:** `12-UNK-001` (Maple Grove Cemetery, `4.20 ac`,
  absent from roll) and `5-13-1` (`15.77 ac`, labeled `0 AC (?)`, absent from roll).

## Repro

```bash
cd src/me_prospect
python3 parse_tax_roll.py       # parse & reconcile 2025 Commitment Book
python3 extract_sheet.py --all  # extract ArcGIS GeoPDF Parcels OCG + vector text
for f in sheet_fixes/*.py; do python3 "$f"; done
python3 clip_merge.py           # unclipped stitch, roll rollup, GeoJSONL export
python3 validate.py             # independent geometry & roll validation
python3 load_db.py              # load acquire.prospect_me

# Run through the acquire Ray pipeline:
cd ../../../acquire
python runner.py --url 'prospect://23027/prospect_me' --handler_name ME_PROSPECT_23027 --geoid 23027 --tail
```
