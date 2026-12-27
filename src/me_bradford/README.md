# Bradford, Maine (`me_bradford`)

Digitizer for the **Town of Bradford, Maine** (Penobscot County, `county_geoid=23019`,
TIGER cousub `2301906575`) pure born-digital **Plisga & Day Land Surveyors** CAD vector
tax maps (`index.pdf` + `map_01.pdf`–`map_15.pdf`, dated May 7, 2026, drawing file
`15009_2026.dwg`), linked to the **2026 Real Estate Tax Commitment Book** (dated July 20, 2026).

## Sources

- Official Town Website: `https://www.bradfordme.gov` (note: legacy Wix site also exists at `https://www.bradfordme.org`)
- Tax Assessor / Maps & Commitment Books page: `https://www.bradfordme.gov/tax-assessor`
  - `index.pdf` (`1" = 2000'`)
  - `map_01.pdf`–`map_12.pdf` (`1" = 500'`)
  - `map_13.pdf`–`map_15.pdf` (`1" = 200'` village/intersection inset maps)
  - Note: the secondary "Map 1"–"Map 15" links on that page are 2026 property cards (not downloaded beyond initial inspection).
- 2026 Real Estate Tax Commitment Book (154 pages, native TRIO text, 19.220 mills):
  `https://www.bradfordme.gov/_files/ugd/900436_19297c86f39f4c37ba78fe1925c5d817.pdf`

## Pipeline (`src/me_bradford/`)

1. `config.py` / `geo_utils.py` — paths, URLs, CRS helpers (`EPSG:4326` ↔ `EPSG:26919`), geodesic area, GeoJSONL IO.
2. `parse_tax_roll.py` — parses `bradford_2026_commitment_re.pdf` via `pdftotext -layout` with **exact dollar-for-dollar reconciliation** across all 5 Final Totals columns:
   - Land `$31,418,900`, Building `$51,440,000`, Exempt `$6,924,540`, Assessment `$75,934,360`, Tax `$1,459,458.28`.
   - Parses `916` accounts (`914` mapped, `895` distinct map-lot keys, `19` combined multi-lot accounts such as `006-001-012 & 013`).
   - Unmapped accounts (`2`): `acct=283` (`CAHILL, SEAN O`, `$56,750`) and `acct=303` (`VERSANT POWER`, `$2,122,600` transmission/distribution utility).
3. `georef.py` — two-stage rigid similarity alignment (zero warping):
   - Stage 1 aligns `index.pdf` (exact `1" = 2000'`, `scale_ratio=1.000000`, `theta=+10.3414°` matching Maine State Plane East Grid North `+10°` + UTM 19N convergence) to `public.overture_road` centerlines + TIGER `2301906575` (`med |d - 10 m ROW| = 2.12 m`, `IoU_TIGER = 0.98934`).
   - Stage 2 decodes `Swiss721BT-BoldOutline` sheet numbers in `index.pdf` (which use an ASCII `-1` glyph shift in AcroPlot) for all 15/15 sheet seeds, then translates each sheet rigidly at exact `1" = 500'` / `1" = 200'` using extracted double-line road centerlines matched against Overture + `index.pdf` roads (`2.81–5.10 m` median on 13/15 sheets; `7.52 m` on `M3`, `10.14 m` on `M9`).
4. `extract_vector.py` — extracts pure `w=2.16` black CAD lines, AcroPlot-flattened black filled curved road ribbons (e.g., `Pond Road` on `M1`), `w=1.44` gray inset cutout hatches, `w=0.72` tie-hooks, and filled-triangle leader arrows with ray-walk target selection. Extracts native `ArialMT` (~14.2 pt) parcel lot labels (zero OCR required). Closes micro-gaps (`<= 1.0 pt`), strictly collinear road/RW dashes (`<= 32 pt`, `cos >= 0.94`), residual dangles (`<= 3.5 pt` or `<= 14 pt` forward tangent ray), and uses a multi-radius sealed-hole fallback (`6.0 / 10.5 / 16.5 pt`) for road-mouth-open parcels.
5. `clip_merge.py` — merges sheets with inset priority (`M13–M15` before `M1–M12`), recovers remaining town-boundary-adjacent unplaced lots (`8` parcels) using `TIGER` + neighbor boundaries + exact CAD linework, applies interior-hole sliver guard (`<= 25 m²`), enforces zero overlap (`2 cm` UTM trim on overlapping pairs > `0.1 m²`), links to `tax_roll_2026.json` (including `combined_exact`, `combined_part`, and 3 explicit commitment-book key fixes: `9-13-11 -> 9-13-1`, `14-2TW -> 14-2`, `5-72H -> 5-72`).
6. `validate.py` — independent QA metrics, `qa/bradford/validation_report.json`, and `qa/bradford/final_parcels_vs_tiger.png`.
7. `load_db.py` — loads `output/bradford/parcels.geojsonl` into `acquire.bradford_me` (`id integer primary key`, GiST + attribute indexes).

## Validation Summary (`qa/bradford/validation_report.json`)

| Metric | Value |
|---|---|
| Total features | **983** (`0` duplicate `parcelid`) |
| Invalid / empty | **0** |
| Overlaps (`> 1 m²`) | **0** (`max = 0.00 m²`) |
| Interior tiny holes (`<= 25 m²`) | **0** |
| Total digitized area | **25,934.80 ac / 26,357.81 ac** TIGER (`98.40%`, balance is road ROWs) |
| TIGER containment | **99.5764%** |
| With lot label | **888 / 983** (`90.3%`) |
| Tax-roll match breakdown | `exact=807`, `loose=1`, `combined_exact=4`, `combined_part=16`, `multi_label=31`, `unmatched=124` (incl. `95` unlabeled parts) |
| Mapped accounts linked | **906 / 914 (`99.12%`)** (`906 / 916` total incl. 2 unmapped) |
| Distinct map-lots linked | **887 / 895 (`99.11%`)** (primary `843/895 = 94.19%`) |
| Mapped parcel value linked | **`$73,306,360 / $73,755,010` (`99.39%`)** (`96.54%` of total book incl. `$2.12M` Versant Power) |
| Mapped parcel tax linked | **`$1,408,948.11 / $1,417,571.18` (`99.39%`)** |
| Area ratio (`calc / tax`) | `n = 812`, **median `0.994`**, p10 `0.850`, p90 `1.120`, **`91.4%`** within `±25%` |
| Database table | `acquire.bradford_me` (`983` rows, `843` primary linked, `0` invalid, `0` empty) |

Sheets at **100% distinct-lot linkage**: `M2 (77/77)`, `M3 (31/31)`, `M4 (67/67)`, `M7 (56/56)`,
`M8 (74/74)`, `M9 (49/49)`, `M10 (64/64)`, `M12 (21/21)`, `M15 (21/21)`.

## Caveats / Follow-up

- **31 `multi_label` compound polygons** remain where dashed brooks or unclosed interior division lines prevented automatic splitting (e.g., `M5`, `M8`, `M11`, `M6`); all tax accounts within them are preserved via `secondary_accounts` JSONB (which is why mapped account coverage is `99.12%`). Splitting those along their exact CAD interior divider lines would raise single-lot `primary_lots` from `94.2%` toward `~99%`.
- **8 unlinked mapped accounts** (`$448,650`, `0.61%` of mapped parcel value): `1-16A` (3.0 ac), `5-37A` (2.46 ac), `5-39-5` (4.1 ac), `6-32` (118.1 ac, merged with adjacent `3-12` — same owner `PRAY, VALERIE L`; `3-12` `calcacres = 200.9` vs `79.6 + 118.1 = 197.7 ac`), `11-3` (30.6 ac), `11-61-1A` (35.15 ac), `13-25A` (2.6 ac), `14-13-1` (28.0 ac).
- **Large unassessed / tax-exempt map parcels**: `9-32` (`463.6 ac`) + adjacent `P/O 9-32` on `M12` (`437.5 ac`, unlabeled) and `2-36` (`171.8 ac`) are absent from the taxable 2026 RE commitment book.
- **2 unmapped commitment-book accounts**: `acct=283` (`CAHILL, SEAN O`, `$56,750`) and `acct=303` (`VERSANT POWER`, `$2,122,600`).
