# Winterport, Maine — Tax-Map Digitizer

Digitizes the 19 **born-digital AutoCAD Map 3D 2015** vector tax-map PDFs
(`R-1`–`R-13`, `U-1`–`U-6`, Aerial Survey & Photo, Inc., April 1, 2023) for the
**Town of Winterport** (Waldo County, FIPS `23027`, cousub `2302786760`),
reconciles them against the **2023–2024 Real Estate Tax Commitment Book**
(exact vintage match to the maps) and enriches unchanged parcels from the
**2027 Real Estate Tax Commitment Book** (committed July 16, 2026), then loads
`acquire.winterport_me` and runs through the `acquire` pipeline via
`ME_WINTERPORT_23027`.

## Sources

- **Tax maps (19 vector PDFs):** <https://www.winterportmaine.gov/services/tax_maps.php#outer-158>
  - Rural: `Wint-01.pdf` … `Wint-13.pdf` (legend `1"=400'`, half-size 17″×11″ plot)
  - Urban: `Wint-u1.pdf` … `Wint-u6.pdf` (legend `1"=100'`, half-size 17″×11″ plot)
  - Verified 2026-12-27: all 19 remote PDFs match local `data/winterport/pdfs/` byte-for-byte (`Last-Modified: Wed, 18 Oct 2023`, April 1, 2023 edition). AxisGIS (`https://www.axisgis.com/winterportme/`) also reports `parcelCurrentToDate: "2023"`.
- **Commitment books (TRIO Real Estate Tax Commitment Book):**
  - 2023–2024 (primary reconciliation, 08/09/2023, 363 pp): `Tax Commitment Book by map and lot.pdf`
    — **2,195 accounts** (2,160 with map/lot), `$409,765,600` total, `$4,887,292.64` tax, **0 page mismatches**
  - 2025–2026 (09/09/2025, 374 pp): **2,228 accounts** (2,194 with map/lot), `$422,912,700` total, **0 page mismatches**
  - 2027 (current enrichment, 07/16/2026, 377 pp): **2,233 accounts** (2,197 with map/lot), `$427,839,820` total, **0 page mismatches**
  - Verified 2026-12-27: all 3 remote PDFs on `commitment_book_.php` / `cms1files.revize.com/winterport/` match local files byte-for-byte (`Last-Modified: Thu, 03 Sep 2026`). No newer roll or map published.
  - Note: account `756` (`R03-019`) has a blank owner field on page 1 of the 2027 PDF; `clip_merge.py` falls back to its 2023/2025 owner (`WHITE, CHARLOTTE`).
- **Georeferencing reference:** TIGER `tiger_data.me_cousub` (`2302786760`,
  `ALAND` 92,022,659 m² = 22,739.3 ac; total incl. water 23,720.46 ac),
  `tiger_data.me_edges` (662 roads + town boundary), and `tiger_data.me_faces` (22 water bodies).

## PDF structure & calibration

All 19 PDFs are color-coded AutoCAD vector exports with embedded `/Measure` dicts
(always trusted over legend text):

| Layer | Meaning |
|---|---|
| `black w=0.48` | Parcel boundaries (dashed lines exported as individual 2–4 pt segments) |
| `black w=0.72` | Road ROW / curved arcs (often Bezier-tessellated `<5 pt` chords) |
| `black w=1.32` | Town boundary lines (dashed + heavy adjacent-map letters) |
| `black w=0.24` | Dimensions, acreages, deed notes (excluded except audited match lines) |
| `blue w=0.48` | Streams, brooks, Penobscot River shoreline |
| `red w=0.48` | Parcel numbers (rendered cleanly to a red-only mask for local `glm-ocr`) |
| `gray w=0.48` | Urban-sheet inset ghost footprints inside `R10`, `R12`, `R13` |

Measured `/Measure /X /C` scales (US survey feet per PDF point):
- `R01`, `R03`–`R09`, `R11`–`R13`: `12.1914 ft/pt` (`R10`: `12.19131 ft/pt`)
- `R02`: **`12.58059 ft/pt`** (plotted ~3.2% smaller to fit 17″×11″)
- `U01`–`U04`: `3.04785 ft/pt`; `U05`–`U06`: `3.04783 ft/pt`

## Georeferencing accuracy

1. **Rural sheets (`R01`–`R13`):** Automated global FFT cross-correlation + capped
   chamfer refinement (scale fixed from `/Measure`) against TIGER roads, outer town
   boundary, and water shorelines.
   - Median road error: **6.0–12.0 m** (`R10`: 12.0 m; all others 6.0–8.4 m)
   - Median town-boundary error: **0.0–8.4 m** (`0.0 m` on 8 of 10 boundary sheets)
   - Inside Winterport boundary: **100.0%** on 11 of 13 sheets (`R09` 98.9%, `R01` 95.5%)
2. **Urban sheets (`U01`–`U06`):** Sequential masked FFT + chamfer alignment
   directly onto the **gray vector ghost footprints** inside `R13`, `R12`, and `R10`
   (matching `U01`, `U05`, `U03` first, then masking claimed hulls before `U02` and `U04`
   so every sheet lands in its own exact cutout):
   - `U01`: 2.0 m · `U02`: 7.2 m · `U03`: 2.0 m · `U04`: 2.0 m · `U05`: **0.0 m** · `U06`: 2.0 m

## Per-sheet digitization summary

Each sheet has a reproducible verification script in `src/me_winterport/sheet_fixes/<S>.py`
produced and visually verified against its PDF render (`qa/winterport/<S>_verified.png`).

| Sheet | Merged parcels | Area (ac) | Labeled | Roll 2023 | Roll 2027 |
|---|---:|---:|---:|---:|---:|
| `R01` | 142 | 1,242.0 | 128 | 124 | 124 |
| `R02` | 85 | 2,023.2 | 81 | 77 | 77 |
| `R03` | 95 | 2,065.0 | 95 | 89 | 89 |
| `R04` | 188 | 2,286.0 | 188 | 178 | 178 |
| `R05` | 134 | 1,827.3 | 124 | 118 | 117 |
| `R06` | 116 | 1,215.9 | 111 | 110 | 110 |
| `R07` | 118 | 1,265.4 | 105 | 101 | 102 |
| `R08` | 151 | 2,114.5 | 135 | 126 | 126 |
| `R09` | 163 | 2,070.2 | 163 | 159 | 158 |
| `R10` | 255 | 1,555.8 | 255 | 238 | 238 |
| `R11` | 163 | 1,965.4 | 163 | 148 | 148 |
| `R12` | 57 | 512.1 | 57 | 55 | 54 |
| `R13` | 26 | 508.3 | 26 | 26 | 26 |
| `U01` | 96 | 107.9 | 96 | 92 | 92 |
| `U02` | 63 | 91.7 | 63 | 58 | 57 |
| `U03` | 169 | 108.1 | 169 | 161 | 160 |
| `U04` | 49 | 50.5 | 49 | 48 | 48 |
| `U05` | 61 | 116.5 | 61 | 61 | 61 |
| `U06` | 63 | 120.5 | 63 | 60 | 60 |
| **Total** | **2,194** | **21,246.2** | **2,132 (97.2%)** | **2,029 parcels / 2,119 accts** | **2,025 parcels / 2,099 accts** |

*(Urban sheets have priority over rural sheets during `clip_merge.py` so cutout seams never double-count. Verified cross-map `P/O` and hook-arrow sub-polygons dissolve into their target parent parcels.)*

## Final validation (`validate.py` / `validation_report.json`)

- **Parcels:** 2,194 (`Invalid/empty: 0`)
- **Containment (TIGER Winterport):** **99.9999%**
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`, cleaned in EPSG:4326 after 7-decimal rounding)
- **Total digitized area:** **21,246.24 ac** (**93.43%** of `ALAND` 22,739.31 ac; 89.57% incl. water)
- **Owner / total_value populated:** **2,031 / 2,194 (92.57%)**
- **Geodesic `calcacres / taxacres` (`n = 1,975`):** median **`1.003`**, p10 `0.843`, p90 `1.121`, **89.5% within ±25%**
- **2023–2024 commitment linkage:** 2,029 parcels, **2,119 / 2,160** map/lot accounts (**98.10%**), **`$361,559,600 / $409,765,600` (88.24%)** — includes verified parent/sub-account attachments (`-T`, `-ON`, `-A..F`, `CON`) in `secondary_accounts_2023` without overwriting parent owner/value; 42 map/lot accounts remain unlinked (mostly post-map splits or unclosed small lots) and 35 non-map/lot utility accounts total ~$42.5M
- **2027 commitment enrichment:** 2,025 parcels, **2,099 / 2,197** map/lot accounts (**95.54%**), **`$375,004,660 / $427,839,820` (87.65%)** — includes 16 account-stable 2023→2027 renames (`TG`/`FM` suffixes, `R09-131`→`R09-1315`, `R04-144`, `R11-245`→`R11-245-A`)

## 2026-12-27 update summary

- Recovered missing major parcels directly from source AutoCAD vector PDFs:
  - `R08-46` (413.7 ac Winterport Airport / Transfer Station — margin filter had dropped SW Boston Rd/Airport Rd bend)
  - `R12-110` (29.2 ac, `$293,300` — `R12` now **55/55**)
  - `R13-1` (73.3 ac Winterport Landfill) and `R13-19` (7.8 ac, `$554,100` 2023 / `$506,900` 2027 — `R13` now **26/26**)
  - `R05-190-1` (33.4 ac, `$55,900`), `R07-55` (67.8 ac, `$354,400`; `R07-115` corrected `119.4 → 51.6 ac`), `R10-250-2` (1.20 ac, `$370,740`; `R10-250-1` corrected `6.51 → 5.31 ac`), `U03-49-1` (1.99 ac clipped at west sheet edge, `$1,265,300` 2023 / `$1,755,900` 2027 — **all** real land parcels on `U03` now captured)
  - `R08-94` (40.7 ac, `$28,600`), `R08-116`, `R08-134` (55.7 ac, `$65,500`), `R08-170`, `R08-189` (63.2 ac, `$60,700`; `R08-190` corrected `65.0 → 1.82 ac`), `R08-200` (`$350,300`), `R06-8` (2.15 ac, `$189,700`), `R06-36` (`$193,500`)
- Verified roll-join & geometry improvements in `clip_merge.py`:
  - 3 address/acreage-verified aliases (`R01-21→R01-17`, `U01-87→U01-89`, `R06-126-1→R06-126`)
  - 9 taxacres-verified cross-map `P/O` and hook-arrow dissolutions
  - Two-pass account-stable 2023→2027 rename fallback (`TG`/`FM` suffixes, etc.)
  - Blank-owner fallback (`R03-19` → `WHITE, CHARLOTTE`)
  - Parent/sub-account attachments into `secondary_accounts_2023` / `secondary_accounts_2027` (`-T`, `-ON`, `-A..F`, `CON`)
  - Interior-hole sliver guard (`< 5 m²`) and EPSG:4326 post-round overlap removal (`overlaps > 1 m²`: `5 → 0`)
- Added `output/winterport/validation_report.json` and hole-aware `PathPatch` QA overview (`qa/winterport/georef_overview.png`).

## Repro

```bash
cd src/me_winterport
python3 parse_tax_roll.py       # parse & reconcile 2023-2024, 2025-2026, 2027 books
python3 extract_sheet.py --all  # baseline vector extraction
python3 label_sheet.py --all    # baseline pure-red glm-ocr labeling
for f in sheet_fixes/*.py; do python3 "$f"; done
python3 georeference.py         # FFT + chamfer alignment (R01..R13 + masked U01..U06)
python3 clip_merge.py           # urban-priority stitch, clip, dual-book join
python3 validate.py             # independent geometry & roll validation
python3 load_db.py              # load acquire.winterport_me

# Run through the acquire Ray pipeline:
cd ../../../acquire
python runner.py --url 'winterport://23027/winterport_me' --handler_name ME_WINTERPORT_23027 --geoid 23027 --tail
```
