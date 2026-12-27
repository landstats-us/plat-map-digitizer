# Caratunk, Maine (`acquire.caratunk_me`)

- **Municipality:** Town of Caratunk, Somerset County, ME (`county_geoid=23025`, `cosbidfp=2302510495`, ZIP `04925`)
- **Official website:** https://caratunkmaine.gov/ *(behind SiteGround captcha challenge `sg-captcha: challenge`; not fetched directly)*
- **Assessing portal:** https://www.maineassessment.com/caratunk (Maine Assessment & Appraisal Services Inc.)
- **Primary geometry + CAMA source:** `CaratunkParcels.kmz` (`doc.kml` dated `2026-05-11`, 346 placemarks: 327 `Parcel`, 18 `Water`, 1 `Road`)
  - URL: https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/85f57f_a92f364d3b764b67b2c1d7b81b5b617a.kmz?dn=CaratunkParcels.kmz
- **Tax roll enrichment source:** `Caratunk 2025 Commitment Book` (`.xls`, 272 real-estate & personal-property rows, 0 formula mismatches > `$1`, implied mill rate `10.2`)
  - URL: https://www.maineassessment.com/_files/ugd/85f57f_d1264dc9200246f1bac8f39c0b60972b.xls?dn=Caratunk%202025%20Committment.xls
- **Reference PDFs downloaded:** `Map_Index.pdf`, `Map_1.pdf`, `Map_2.pdf`, `Map_3.pdf`, `Map_4.pdf`, `Map_6.pdf` (individual maps 1–10 incl. 3A and 8A are linked from the portal).

## Pipeline

Run from `src/me_caratunk/`:

```bash
python3 parse_tax_roll.py   # -> output/caratunk/tax_roll_2025.json (272 rows, $56,048,494.99 net assess, $571,694.65 tax)
python3 parse_kmz.py        # -> output/caratunk/parcels_raw.geojsonl + context_layers.geojsonl
python3 clip_merge.py       # -> output/caratunk/parcels.geojsonl (dissolve splits, join roll, zero-overlap + hole guard)
python3 validate.py         # -> qa/caratunk/validation_report.json + qa/caratunk/final_parcels_vs_tiger.png
python3 load_db.py          # -> acquire.caratunk_me (id integer primary key, GiST + attr indexes)
```

## Notes & Caveats

- **Coverage & topology:** 323 final parcels (from 327 raw `Parcel` placemarks; 4 split groups dissolved on `(MapBkLot, norm(MLS), norm(Owner))`), covering `33,301.98 ac` (plus `1,928.60 ac` water and `92.31 ac` road in `context_layers.geojsonl`, reaching **99.75%** of TIGER cousub `2302510495`). Zero overlaps (`>0.01 m²`), zero invalid/empty geometries, zero duplicate `parcelid`s, zero interior sliver holes (`<5 m²`), and only `3.18 ac` outside TIGER.
- **Shared commitment accounts:** 37 commitment `Text64` (`mls_key`) accounts span multiple parcel polygons (e.g., Brookfield White Pine Hydro `99/2` = 6 parcels, Weyerhaeuser `4/2/ML4/44/5` = 4 parcels, Bateman Assoc. `10/22/18/19/23` = 4 parcels). Assessed values and taxes from the commitment book are attached per parcel for lookup; see `account_shared_parcels` before summing across rows so accounts are not double-counted. Deduplicated matched `net_assess` (`$50,178,866`) + roll-only `net_assess` (`$5,869,630`) matches the commitment total (`$56,048,495`, `$1` rounding).
- **Duplicate `006-014-001` with distinct owners:** Grouping by `(MapBkLot, norm(MLS), norm(Owner))` keeps `Town of Caratunk` (`6/14/1`, Fire Station) as `006-014-001` and `Dennis Frigon`'s `0.0455 ac` piece (`6 / 14`) as `006-014-001-D2`.
- **Canonical MBL fills (2 parcels):** Unattributed KMZ polygons `003-040-000` (`Kenneth L McAllister`, `3/40`, Pleasant Pond Rd) and `004-001-01A` (`Christopher Bateman, Jr.`, `4/1/1A`, `2.59 ac` GIS vs `2.56 ac` XLS) were filled from the 2025 commitment book via exact unambiguous `MapBkLot == Text64` match.
- **Public lots & unattributed polygons (23 parcels):** Includes `(Public lot)` polygons `001-011-000` (`~352 ac`, Map 1) and `002-004-000` (`~528 ac`, Map 2), three `UNK` polygons (`000-UNK01`..`03`, Map 3), and several `0 AC (?)` / unattributed lots retained from the official KMZ.
- **3 KMZ-only owned parcels (newer deeds):** `003-002-005-002` (`Michael B Tisdale`, `B6143P228`), `003-019-001` (`JefferyPomeroy`, `B6245P303`, `$0` value in KMZ), and `009-037-001` (`Gregory J. Caruso`, `B6186P161`).
- **23 roll-only commitment accounts:** 15 `ON` leased-land/building-only/cell-tower accounts (e.g., Weyerhaeuser leased lots, Vertical Bridge REIT LLC), 6 `99/*` utility & personal-property accounts (`Central Maine Power`, `NECEC LLC`, `Direct TV LLC`, `Dish Network LLC`, `Grayhawk Leasing, LLC`, `Coca-Cola Company`), and 2 land accounts needing assessor review:
  - `3 / 2 / 4` (`Chris Nielson`, `5.48 ac`, `B6112P272`): KMZ appears to have misjoined parcel `003-002-004` (`5.81 ac`) to `3 / 4` (`Benjamen Towle`, also on `003-004-000`). Preserved as published in the KMZ.
  - `3 / 25 / 9-2` (`Tammy L Scott`, `20.01 ac`, `B5837P242`): likely corresponds to unattributed KMZ parcel `003-025-009-001` (`19.68 ac`), left unjoined because IDs differ (`9-1` vs `9-2`).
