# Palmyra, Maine (`acquire.palmyra_me`)

- **Municipality:** Town of Palmyra, Somerset County, ME (`county_geoid=23025`, `cosbidfp=2302556520`, ZIP `04965`)
- **Official website:** https://palmyratown.org/tax_and_assessing.php (individual Tax Maps 1–15 from 2021, 2019–2026 commitment books, 2026 Zoning Map)
- **Assessing portal:** https://www.maineassessment.com/palmyra (Maine Assessment & Appraisal Services Inc.)
- **Primary geometry source:** `Palmyra2021.kml` (1,404 polygons: 1,366 attributed `Parcel` lots across 1,333 unique accounts, 16 unattributed `M*L*` lots, 22 `NO DATA` polygons)
  - URL: https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/85f57f_6df5ce8065ff4b20b2c5a70cde1c9126.kml?dn=Palmyra2021.kml
- **Tax roll enrichment source:** `2026 Real Estate Tax Commitment Book` by Map & Lot (250-page TRIO PDF dated `08/07/2026`, mill rate `11.700`, 1,447 accounts, 0 page mismatches, exact match to PDF final totals)
  - URL: https://palmyratown.org/files/tax_assessing/2026%20Real%20Estate%20by%20Map%20and%20Lot
  - By-Name PDF (downloaded as backup): https://palmyratown.org/files/tax_assessing/2026%20Real%20Estate%20by%20Name.pdf
- **Tree Growth breakdown:** `2025_Tree_Growth.pdf` (actually titled `Palmyra 2026 Commitment — Tree Growth Breakdown`, dated `10/10/2025`, 105 accounts, exact match to PDF totals: `1,008.22` softwood, `2,525.91` mixedwood, `1,293.60` hardwood, `1,989.52` other ac)
  - URL: https://www.maineassessment.com/_files/ugd/85f57f_356822882e1b4606a3c6237b86653759.pdf
- **Reference downloads:** `data/palmyra/reference/palmyra_boundary.geojson` (`public.scratch_me_cousub` `2302556520`, `26,520.08 ac` spheroidal / `26,499.41 ac` UTM 19N), `Palmyra2026_ZoningMap.pdf`, `Palmyra2021_Index.jpg`, `2025_RE_by_Map_Lot_ma.pdf`, `2025_RE_by_Map_Lot_town.pdf`.
- **Statewide MEGIS check:** `Maine_Parcels_Organized_Towns/FeatureServer/10` has **0** rows for Palmyra (Somerset County).

## Pipeline

Run from `src/me_palmyra/`:

```bash
python3 parse_tax_roll.py   # -> output/palmyra/tax_roll_2026.json (1,447 accounts, exact PDF + Tree Growth match)
python3 parse_kml.py        # -> output/palmyra/parcels_raw.geojsonl (1,404 polygons, 26 invalid rings repaired)
python3 clip_merge.py       # -> output/palmyra/parcels.geojsonl (1,369 parcels, zero overlaps, tiny-hole guard)
python3 validate.py         # -> qa/palmyra/validation_report.json + qa/palmyra/final_parcels_vs_tiger.png
python3 load_db.py          # -> acquire.palmyra_me (id integer primary key, GiST + attr indexes)
```

## Validation & Metrics

- **Final parcels:** `1,369` (from `1,404` raw polygons; `29` split groups dissolved on `(parcelid_raw, tax_account)` incl. CMP's 6-part corridor `002-050`; `2` duplicate `NO DATA` polygons contained inside `003-040` dropped; `1` carve-out in-holding `006-050-001` punched out of `006-050`).
- **Topology:** `0` invalid geometries, `0` empty geometries, `0` duplicate `parcelid`s, `0` pairwise overlaps `>0.01 m²` (`max_overlap_m2=0.01`), `0` interior sliver holes `<5 m²`, `parcel_sum_ac == parcel_union_ac == 24,818.75 ac`.
- **Coverage vs TIGER (`2302556520`):** `24,734.20 ac` inside (`93.34%`; remaining `1,765.21 ac` is roads, I-95 corridor, Whites Pond, Douglas Pond / Indian Lake / Sebasticook River, and minor edge gaps). `84.55 ac` outside TIGER along minor straight-edge datum/survey offsets.
- **2026 Commitment Book reconciliation:**
  - `1,291` parcels matched (`1,287` by `tax_account`, `4` unambiguous `map_lot_fallback` matches for unused roll accounts: `003-027-003` acct `1354->1345`, `008-008-1` `M8L8-1->1688`, `011-001-9-A` `M11L1-9-A->1326`, `014-006-003` `1471->400`).
  - `0` shared accounts across multiple output polygons (`account_shared_parcels = 1` for all matched rows).
  - Deduplicated matched `net_assess` (`$215,429,230`) + `156` roll-only accounts (`$20,464,310`) = **`$235,893,540`** (exact `$0` delta vs commitment book final total!).
  - Tax year enrichment: `1,334` owners, `1,335` mailing addresses, `1,334` situs addresses, `1,335` total values, `1,291` `tax_2026` amounts, `1,275` deed books, `1,033` sale dates, `105` Tree Growth breakdowns.

## Notes & Caveats

- **KML vintage lag (`2021` geometry vs `2026` commitment book):**
  - `43` owned KML-only polygons are primarily tax-exempt Town of Palmyra, State of Maine, Maine Audubon Society, and Skills Inc. parcels (absent from the taxable commitment book) plus a few lots merged/reassigned since 2021 (e.g., `001-065-001` acct `98` `7.5 ac` + `001-065-003` acct `1318` `38.0 ac` merged into `001-065-001` `45.5 ac`; `009-005` acct `900` merged into `009-005` acct `901`; `001-044-09-B` split into `001-044-09-B` acct `1431` and `001-044-09-C` acct `1618`).
  - `156` roll-only accounts include utilities (`001-100` CMP `$8.55M`), leased-land / `ON` / cell-tower / building-only accounts (`005-087-ON` BD Solar Palmyra LLC `$2.79M`, SBA Towers, American Tower), and `~51` post-2021 splits / land accounts not yet digitized in `Palmyra2021.kml` (including 2 roll accounts without parseable MBL: `1683 OXBOW DEVELOPMENT, LLC` and `1469 BUBAR, ANTHONY A`).
  - `20` `NO DATA` polygons (`361.74 ac`) and `14` unmatched unattributed `M*L*` lots (`25.70 ac`) are retained from the official KML because the QA plot confirms they occupy real lot footprints between roads and mapped parcels.
- **Carve-out & duplicate handling:** `006-050-001` (`acct=586`, `2.0 tax ac`, `55 COOK ROAD` dwelling) lies inside `006-050` (`acct=585`, `19.0 tax ac`, vacant); `clip_merge.py` punches `006-050-001` out of `006-050` so both parcels remain distinct with zero overlap. Two identical `NO DATA` polygons (`000-NODATA-02`, `000-NODATA-03`, `0.1908 ac` each) completely inside `003-040` were dropped.
- **No separate Water/Road KML layers:** Unlike Milo/Caratunk, `Palmyra2021.kml` contains only the `PALMYRA TAX MAP` (`LOTS`) folder, so ponds, rivers, roads, and I-95 appear as clean voids in the polygon mosaic.
