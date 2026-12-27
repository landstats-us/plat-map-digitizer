# Medway, Maine — Tax-Map Digitizer (`me_medway`)

Digitizes all **19 scanned James W. Sewall Company tax-map sheets** (Map `1`
town-wide overview + Maps `2`–`11` rural at `1"=400'` reduced + Maps `12`–`19`
village/corridor detail at `1"=200'` reduced; revised June 1992) for the
**Town of Medway** (Penobscot County, FIPS `23019`, cousub `2301945005`),
reconciles them against the **2023 Real Estate Tax Commitment Book** (TRIO
24.200, committed September 20, 2023), builds a strict zero-overlap parcel
layer, and loads **`acquire.medway_me`**.

## Sources

- **Official website:** <https://www.medwaymaine.org/>
- **Tax maps (19-page scanned PDF, 5104×3300 1-bit PNG, rotated 180°):**
  <https://www.medwaymaine.org/pdf/tax-maps.pdf>
  - Page `1`: Map `1` overview & large timber lots `1-1`–`1-8` (~`0.072 px/ft`)
  - Pages `2`–`11`: Maps `2`–`11` rural (`1"=400'` reduced to ~`0.333 px/ft`)
  - Pages `12`–`19`: Maps `12`–`19` village/corridor (`1"=200'` reduced to ~`0.667 px/ft`)
- **Tax commitment book (153-page digital TRIO 24.200 PDF, mil rate `24.200`):**
  <https://www.medwaymaine.org/pdf/real-estate-tax.pdf?dte=20231005>
  - **914 accounts** (`914` unique; `910` excluding 4 town-wide `100-*` utility
    accounts; `41` `KSC-*` Katahdin Shadows Campground units rolled up onto
    `9-1`; `1` unmapped account `THE SCOTTS COMPANY`, `70.45 ac`, `$2,351,000`,
    carved out of `10-1` industrial park)
  - Exact reconciliation (`0` page mismatches): land `$29,293,700`, building
    `$46,195,100`, exempt `$15,807,500`, total **`$59,681,300`**, tax
    **`$1,442,304.86`** (`$50,135,200` / `$1,211,289.24` non-utility)
- **Reference boundary & control (`tiger_data` on `graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp = '2301945005'`, **11-part
    `MultiPolygon`**, **`26,330.44 ac`**) — note `geo_utils.load_cousub_geo()`
    preserves all 11 parts (Penobscot River / East & West Branches split town
    into 3 mainlands + Nicatou Island + 7 river islands).
  - `tiger_data.me_edges` (`478` road + `71` hydro + `7` rail edges)

## Pipeline & key decisions

1. **`parse_tax_roll.py`:** Parses and penny-reconciles all 153 pages of the
   2023 TRIO book, handling 5-segment codes (`006-027-009-001-1`), `ON`/`ON1..20`
   leased-building/mobile-home sub-accounts, and `KSC-*` campground units.
2. **`calibrate.py`:** Detects outer frames and measures north-arrow angles
   (including Map `15`, rotated `+69.6°` CCW). Empirical lot dimensions (`15-56`:
   `1200'×799.4'`, `2-19-3`: `2100'×640'`) calibrate exact reduced scales to
   `0.3333 px/ft` (Maps `2`–`11`) and `0.6665 px/ft` (Maps `12`–`19`), with
   proportional per-sheet scan-zoom adjustment for `frame_wh`.
3. **`vectorize.py`:** Runs directly on crisp upright 1-bit PNGs with a `3×3`
   elliptical pre-close before connected-component filtering (prevents faint
   scan breaks from shattering thin parcel lines), collinear dash bridging,
   match-line bridging, and documented pixel-level `SEAM_CLOSURES` on Maps `6`,
   `9`, `13`, `15`, and `18`.
4. **`georeference.py`:** Rigid similarity + tight scale chamfer matching in
   `EPSG:26919` against the full 11-part TIGER Medway boundary, roads, and
   Penobscot River hydro (`med = 6.85–18.47 m`, `in_town = 0.81–1.00`,
   verified visually on `qa/medway/georef_full.png`). Map `15` is anchored on
   TIGER `Sunset Ct` / `Sunrise Ct` / `Wilderness Dr` / `Hathaway Rd` (`+69.6°`,
   `med = 14.32 m`).
5. **`ocr_labels.py` + `label_overrides.json`:** First-pass `glm-ocr`
   (`http://localhost:8000/v1/chat/completions`, capped at `4` workers) with
   zero-example `"Text Recognition:"` prompt, followed by visual audit across
   every sheet (`label_overrides.json`: non-parcel road/river/hatch drops plus
   visually verified fixes and Map `1` large timber-lot IDs `1-1`–`1-8`, `5-6`,
   `5-21`, `6-16`, `6-17`, `3-42`).
6. **`clip_merge.py`:** Enforces priority **Maps `12`–`19` > Maps `2`–`11` >
   Map `1`**, progressive difference subtraction, interior-hole sliver removal
   (`< 50 m²`), multi-part dissolve per `(map, lot)`, post-WGS84-snap strict
   zero-overlap enforcement, exemption of Hale Island (`7-23`, `145.0 ac` —
   omitted from TIGER land MultiPolygon), and `secondary_accounts` JSONB rollup
   (including all `41` `KSC-*` accounts onto `9-1`).

## Final validation (`qa/medway/validation_report.json`)

| Metric | Value |
|---|---|
| Final parcel features | **837** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.00 m²`) |
| Interior hole slivers (`< 50 m²`) | **0** |
| Total digitized area | **22,429.98 ac / 26,330.44 ac TIGER (85.19%)** |
| Containment (TIGER 2301945005) | **98.9877%** |
| With lot label | **700 / 837 (83.6%)** |
| Linked parcels (exact) | **645 / 837 (641 exact)** |
| Linked non-utility accounts | **809 / 910 (88.90%)** |
| Linked non-utility assessed value | **$43,960,100 / $50,135,200 (87.68%; 92.0% excl. unmapped Scotts Co.)** |
| Area ratio (`calcacres / taxacres`, `n=644`) | **median = 0.919**, p10 = `0.321`, p90 = `1.611`, `54.2%` within ±25% |
| Postgres table | **`acquire.medway_me`** (`837` rows, `EPSG:4326` `MultiPolygon`) |

### By sheet

| Map | Parcels | Area (ac) | Linked Parcels | Linked Accounts | Total Roll Accts |
|---:|---:|---:|---:|---:|---:|
| `1` | 7 | 14,344.4 | 7 | 11 | 12 |
| `2` | 30 | 723.3 | 22 | 25 | 32 |
| `3` | 57 | 1,208.4 | 41 | 45 | 53 |
| `4` | 26 | 680.0 | 19 | 21 | 28 |
| `5` | 40 | 1,132.0 | 21 | 27 | 37 |
| `6` | 73 | 1,078.9 | 49 | 75 | 75 |
| `7` | 70 | 628.7 | 39 | 46 | 63 |
| `8` | 17 | 331.0 | 16 | 17 | 17 |
| `9` | 20 | 435.0 | 9 | 53 | 55 (14 + 41 KSC) |
| `10` | 3 | 273.4 | 3 | 4 | 4 |
| `11` | 13 | 285.3 | 5 | 12 | 12 |
| `12` | 106 | 325.7 | 89 | 101 | 120 |
| `13` | 78 | 128.0 | 68 | 79 | 89 |
| `14` | 39 | 154.9 | 38 | 48 | 48 |
| `15` | 61 | 256.7 | 56 | 56 | 58 |
| `16` | 105 | 194.7 | 83 | 104 | 118 |
| `17` | 43 | 153.1 | 40 | 42 | 42 |
| `18` | 13 | 31.3 | 11 | 13 | 13 |
| `19` | 36 | 64.9 | 29 | 30 | 33 |

## Known caveats

- **31-year vintage gap (1992 maps vs 2023 commitment book):** `101` non-utility
  accounts remain unlinked (documented in `output/medway/reconciliation_2023.json`),
  mostly post-1992 subdivisions/splits or un-inked parcel lines (e.g., `THE SCOTTS
  COMPANY`, `70.45 ac`, `$2,351,000`, no map-lot code on roll; `2-12`/`2-15`
  merged on scan; `12-66` / `12-101` / `7-32..58` / `5-17` splits & tiny lots).
- **Coverage gap (14.8%):** Reflects the wide Penobscot River / East & West
  Branches, I-95 corridor, public roads, Map `1` label-circle holes, and
  unclosed back-lot edges (`5-6`, `5-21`, `6-16`, `6-17` NE).
- **4 excluded town-wide utility accounts (`100-100..103`):** `$9,546,100`
  (`Versant Power`, `Black Bear Hydro`, `Maine Public Service`, `U S Cellular`).
- **Second-pass follow-up:** If Medway publishes newer digital/GIS tax maps,
  re-running with updated PDFs will resolve the post-1992 splits.

## Repro

```bash
cd src/me_medway
python3 parse_tax_roll.py   # parse & reconcile 2023 Commitment Book
python3 calibrate.py        # deskew metrics & north-arrow QA
python3 vectorize.py --dbg  # vectorize crisp 1-bit scans
python3 georeference.py     # chamfer georef vs 11-part TIGER Medway
python3 ocr_labels.py       # glm-ocr first pass (<=4 workers)
python3 clip_merge.py       # zero-overlap merge + 2023 roll rollup
python3 validate.py         # validation report + QA plot
python3 load_db.py          # load acquire.medway_me
```
