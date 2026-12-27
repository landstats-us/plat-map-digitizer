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
- **Commitment books (TRIO Real Estate Tax Commitment Book):**
  - 2023–2024 (primary reconciliation, 08/09/2023, 363 pp): `Tax Commitment Book by map and lot.pdf`
    — **2,195 accounts** (2,160 with map/lot), `$409,765,600` total, `$4,887,292.64` tax, **0 page mismatches**
  - 2025–2026 (09/09/2025, 374 pp): **2,228 accounts** (2,194 with map/lot), `$422,912,700` total, **0 page mismatches**
  - 2027 (current enrichment, 07/16/2026, 377 pp): **2,233 accounts** (2,197 with map/lot), `$427,839,820` total, **0 page mismatches**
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

| Sheet | Merged parcels | Area (ac) | Labeled | Roll 2023 matched |
|---|---:|---:|---:|---:|
| `R01` | 142 | 1,242.0 | 128 | 123 / 138 |
| `R02` | 85 | 2,020.1 | 81 | 77 / 79 |
| `R03` | 95 | 2,065.0 | 95 | 89 / 92 |
| `R04` | 188 | 2,250.5 | 188 | 178 / 186 |
| `R05` | 139 | 1,873.6 | 123 | 117 / 128 |
| `R06` | 119 | 1,182.6 | 110 | 108 / 118 |
| `R07` | 117 | 1,266.6 | 104 | 100 / 104 |
| `R08` | 145 | 1,700.7 | 129 | 120 / 142 |
| `R09` | 163 | 2,070.2 | 163 | 159 / 166 |
| `R10` | 254 | 1,555.8 | 254 | 237 / 248 |
| `R11` | 163 | 1,965.4 | 163 | 148 / 178 |
| `R12` | 56 | 483.0 | 56 | 54 / 55 |
| `R13` | 24 | 428.0 | 24 | 24 / 26 |
| `U01` | 96 | 107.9 | 96 | 91 / 94 |
| `U02` | 63 | 91.7 | 63 | 58 / 64 |
| `U03` | 168 | 106.1 | 168 | 159 / 163 |
| `U04` | 49 | 50.5 | 49 | 48 / 48 |
| `U05` | 61 | 116.5 | 61 | 61 / 62 |
| `U06` | 63 | 120.5 | 63 | 60 / 64 |
| **Total** | **2,190** | **20,696.7** | **2,118 (96.7%)** | **2,016 / 2,160 (93.3%)** |

*(Urban sheets have priority over rural sheets during `clip_merge.py` so cutout seams never double-count.)*

## Final validation (`validate.py`)

- **Parcels:** 2,190 (`Invalid/empty: 0`)
- **Containment (TIGER Winterport):** **99.9999%**
- **Overlaps (> 1 m²):** 5 tiny WGS84 rounding slivers (`max = 1.83 m²` across 83.8 km²)
- **Total digitized area:** **20,696.69 ac** (91.0% of `ALAND` 22,739.3 ac; 87.25% incl. water)
- **Geodesic `calcacres / taxacres` (`n = 1,956`):** median **`1.004`**, p10 `0.843`, p90 `1.123`, **89.2% within ±25%**
- **2023–2024 commitment linkage:** 2,011 parcels, **2,016 / 2,160** map/lot accounts, **`$352,651,700 / $409,765,600` (86.06%)** — remaining `$42.5M` is 35 non-map/lot utility accounts and `$14.6M` is 144 trailer/building-only or post-map split accounts
- **2027 commitment enrichment:** 1,992 / 2,197 map/lot accounts, **`$363,166,080 / $427,839,820` (84.88%)**

## Notable remaining gaps

- `R08-46` (457 ac Winterport Airport / Transfer Station): open along western Boston Rd / south sheet edge (visible white gap between `R05`/`R06`/`R07`/`R08`).
- `R12-110` (30 ac), `R13-1` (72 ac landfill), `R13-19` (9 ac): open along sheet match lines / urban-inset borders on source PDFs.
- Trailer/mobile-home/building-only roll sub-accounts (`-T`, `-ON`, `28B..F`, `30A`, `147-1..19`, etc.) share parent land polygons and have no separate drawn boundary on the tax maps.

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
