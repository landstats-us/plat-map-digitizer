# Eagle Lake, Maine (`me_eaglelake`)

Official parcel geometry and assessment pipeline for the **Town of Eagle Lake** (`Aroostook County`, `county_geoid=23003`, `cosbidfp=2300319420`, `slug=eaglelake`, `town_ac=25269.4`).

## Sources

- **Official website:** https://www.townofeaglelake.org/
- **Assessor's Office:** https://www.townofeaglelake.org/assessors-office/
- **Primary geometry + 2024 assessment source:** `EagleLakeParcels2024.kmz` (`EagleLakeParcelMapJoined2024`, 924 polygons covering Maps 01–03 and 05–34; Map 4 from the 1978 index map is consolidated into `01-002`, `07-001`, `07-002`, and `10-001`)
  - URL: `https://e830e27b-e31b-4953-af10-b1800a879538.filesusr.com/ugd/987e43_747bc7779f504498808b44fcd1cdb6e0.kmz?dn=EagleLakeParcels2024.kmz`
- **Property Tax Cards (enrichment + multi-lot backfill):** 7 TRIO PDF bundles (`A-E.pdf` through `W-Z.pdf`, printed `11/29/2021` and `3/07/2022`, 902 unique accounts)
  - URL: https://www.townofeaglelake.org/property-tax-cards/
- **Tax Maps (PDF reference):** https://www.townofeaglelake.org/tax-maps/ (`Map Index.pdf` saved to `data/eaglelake/raw/Map_Index.pdf`; individual sheets 1–34 linked on the page except 1, 7, 14, and 31 — all covered in the KMZ)
- **TIGER boundary reference:** `public.scratch_me_cousub` (`cosbidfp = '2300319420'`, 25,248.92 ac in EPSG:26919)

No downloadable 2024–2026 Real Estate Tax Commitment Book PDF was found online; the official 2024 KMZ carries newer values than the 2021 tax cards, so the pipeline keeps KMZ values/ownership/deeds/acreage and enriches from the 2021–2022 tax cards (`co_owner`, `mailing_addr`, `zone`, `neighborhood`, `sale_date`, `sale_price`, `year_built`, `year_remodeled`, `sqft_footprint`).

## Pipeline

Run from `src/me_eaglelake/`:

```bash
python3 parse_kmz.py        # -> output/eaglelake/parcels_raw.geojsonl (924 polygons)
python3 parse_tax_cards.py  # -> output/eaglelake/tax_cards.json (902 accounts, 30 multi-lot)
python3 clip_merge.py       # -> output/eaglelake/parcels.geojsonl (920 MultiPolygons, zero overlap)
python3 validate.py         # -> qa/eaglelake/validation_report.json + final_parcels_vs_tiger.png
python3 load_db.py          # -> acquire.eaglelake_me (id integer primary key)
```

## Key Results

- **Final table:** `acquire.eaglelake_me` (`920` rows, `id integer primary key`, GiST + B-tree indexes)
- **Dissolved splits:** 4 duplicate `Map_Lot` groups merged into MultiPolygons (`17-015`/484, `22-006`/81, `32-010`/117, `06-008`/unowned)
- **Tax card join:** `822` matched by `tax_account`, plus `64` KMZ `Acct=0` parcels backfilled by normalized `Map_Lot` (including multi-lot `&`, `,`, and `/` cards and the verified adjacent-lot typo `34-0224` → `34-024`)
- **Multi-lot double-count guard:** For the `52` multi-lot parcels backfilled from tax cards, account-level dollar values and `taxacres` are left `NULL` (with `card_multi_lot = true` and `card_total_value` retained for reference)
- **Coverage:** `891/920` (`96.8%`) with `tax_account` & `owner`, `879` with `mailing_addr`, `776` with `situs_addr`, `839` with `total_value`, `873` with deed `book`, `711` with `sale_date`, `327` with `sale_price`, `540` with `year_built`, `833` with `taxacres`
- **Area vs TIGER:** `23,597.73 ac` parcel sum/union (`23,385.82 ac` = `92.62%` inside TIGER; `211.91 ac` outside; `1,863.10 ac` uncovered — primarily Eagle Lake waterbody and road rights-of-way)
- **Assessed totals (2024 KMZ + 12 single-lot card backfills):** Land `$36,344,600` | Building `$72,382,800` | Exempt `$31,218,100` | Total `$77,485,800`
- **Geometry QA (EPSG:26919):** `0` invalid, `0` empty, `0` duplicate `parcelid`, `0` interior holes `< 5 m²`, `0` pairwise overlaps `> 0.01 m²` (max `0.0001 m²`)

## Caveats

- `38` tax card accounts (mostly post-2021 splits, town/state lots, leased structures, or unmapped `Map 12` accounts) have no matching KMZ polygon; `5` KMZ parcels (`403`, `404`, `731`, `785`, `893`) are newer than or absent from the 2021–2022 cards.
- `29` KMZ polygons remain unowned/unattributed (`000-UNK01` blank `Map_Lot`, `03-037` with `Acct=404` and no name/card, and `27` small or road/ROW/split lots with `Acct=0`).
- **EPSGs / overlap note:** Overlaps are resolved and verified at `0.0000 m²` in EPSG:26919 (`UTM 19N`). Note that naively calling `ST_Intersection(a.geom, b.geom)` in EPSG:4326 on un-densified 1–2 km straight parcel edges reports tiny chord-curvature artifacts (up to `2.65 m²`); always measure overlaps in EPSG:26919.
- No official GIS water/road context layers are bundled in `EagleLakeParcels2024.kmz`.
