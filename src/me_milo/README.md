# Milo, Maine (`acquire.milo_me`)

- **Municipality:** Town of Milo, Piscataquis County, ME (`county_geoid=23021`, `cosbidfp=2302146020`)
- **Official website:** https://www.milomaine.org/town-clerk-tax-collector/pages/tax-information *(behind Cloudflare challenge; not fetched directly)*
- **Assessing portal:** https://www.maineassessment.com/milo (Maine Assessment & Appraisal Services Inc.)
- **Primary geometry + CAMA source:** `MiloParcels.kmz` (`doc.kml` dated `2026-03-25`, 1,845 placemarks across `Parcel`, `Island`, `Water`, `Railroad`, `Road`, `Proposed Road`, `Dam`)
  - URL: https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/85f57f_fb8e8813dca446a8ac48051235e8bc2b.kmz?dn=MiloParcels.kmz
- **Tax roll enrichment source:** `2025 Real Estate Commitment Book M&L` (307 pages, ActiveReports 11 PDF dated `2025-07-15`)
  - URL: https://www.maineassessment.com/_files/ugd/85f57f_e202455444ff474098f02adb4e2cf907.pdf
- **Also downloaded (reference):** `2025_RE_Commitment_AZ.pdf`, `2025_Tree_Growth.pdf`, `Index.pdf`

## Pipeline

Run from `src/me_milo/`:

```bash
python3 parse_tax_roll.py   # -> output/milo/tax_roll_2025.json (exact match to PDF Final Totals)
python3 parse_kmz.py        # -> output/milo/parcels_raw.geojsonl + context_layers.geojsonl
python3 clip_merge.py       # -> output/milo/parcels.geojsonl (dissolve splits, join roll, zero-overlap + hole guard)
python3 validate.py         # -> qa/milo/validation_report.json + qa/milo/final_parcels_vs_tiger.png
python3 load_db.py          # -> acquire.milo_me (id integer primary key, GiST + attr indexes)
```

## Notes & Caveats

- Includes all 1,800 `Parcel` placemarks plus 1 taxed parcel (`005-047`, account `371`, `LADD, KENT L`) stored on the `Island` layer. Unlabeled `Water`, `Road`, `Proposed Road`, `Railroad`, `Dam`, and remaining `Island` polygons are kept only in `output/milo/context_layers.geojsonl` for QA visualization.
- Split polygons sharing `(Map_Bk_Lot, Account)` are dissolved into single `MultiPolygon` rows.
- Full untruncated `Owner` names and newer deed/split updates (`Edit_Date=2026`, higher deed book numbers) are preserved from the March 2026 KMZ. The July 2025 Commitment Book fills two unattributed KMZ accounts (`1090` / `014-093`, `1451` / `018-028`) and adds `co_owner`, `mailing_addr`, `exempt_code`, and `tax_2025` for matched accounts.
- `ROW`, `Unknown`, `Cemetery`, and `Water District` polygons receive synthetic IDs (`000-ROWxx`, `000-UNKxx`, `000-CEM01`, `000-WTR01`) and NULL values when unowned.
- A small number of roll-only accounts (mobile home park leased pads, utilities like Versant & KEI Power, railroad, five town-owned `008-005-000-*` accounts, and a few tiny/split lots) do not have distinct polygons in `MiloParcels.kmz`; see `qa/milo/validation_report.json`.
