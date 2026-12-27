# Wellington, Maine (`acquire.wellington_me`)

Digitizer for the **Town of Wellington, Maine** (Piscataquis County, FIPS
`23021`, cousub `2302181405`, TIGER reference `25,555.19 ac`), reconciling all
**13 scanned SLF, Inc. tax-map sheets** (1979 base, Skowhegan, ME; Maps `1`–`12`
rural at `1"=500'`, Map `13` village inset at `1"=100'`, plus `Map_Index.pdf`)
against the **2026 Valuation Book** (`07-27-2026`, Hamlin Associates Inc. Maine
Tax Book, 59 pages) and **2026 Tree Growth Analysis** (`07-27-2026`, 5 pages),
and loading **`acquire.wellington_me`**.

## Sources

- **Official website:** <https://www.townofwellington.org/>
- **Assessing portal:** <https://www.maineassessment.com/wellington> (Maine Assessment & Appraisal Services, Inc.)
- **Tax maps (13 single-page PDFs + Index, embedded lossless 1-bit PNGs stored bottom-up, `6904–7200 × 4817–5000 px`, `202–203 dpi`):**
  - Maps `1`–`12` (`1"=500'`, `0.4040–0.4053 px/ft`, 3×4 grid S→N: `1–3`, `4–6`, `7–9`, `10–12`)
  - Map `13` (`1"=100'`, `2.0200 px/ft`, village junction of Route 154 / Parkman Rd / Huffs Corner Rd / Higgins Stream)
  - Hosted at `https://www.maineassessment.com/_files/ugd/85f57f_*.pdf` (exact URLs in `config.py`)
- **2026 Valuation Book (M&L, 59 pp, dated `07-27-2026`):**
  <https://www.maineassessment.com/_files/ugd/85f57f_92812ba091ee45b09250c99cad39968c.pdf>
  - **504 total accounts** (`504` distinct keys, `0` duplicates; `1` personal-property-only `14-02-00-00` Dish Network `$2,500`; `1` town-wide CMP power-line account `01-99-00-00` `$1,133,396`; `6` leased-building `-99` sub-accounts; `502` parcelable real-estate accounts)
  - Reconciliation vs Page 58 Grand Totals: Land `$13,792,716.00` vs `$13,792,716.20` (`-$0.20`), Building `$9,980,062.00` (`+$0.00`), Exempt `$2,261,040.00` (`+$0.00`), Personal Property `$11,500.00` (`+$0.00`), Personal Tax `$247.25` (`+$0.00`), Grand Total Tax `$462,750.74` vs `$462,749.14` (`+$1.60` rounding)
- **2026 Tree Growth Analysis (5 pp, `07-27-2026`):**
  <https://www.maineassessment.com/_files/ugd/85f57f_0b332858e250495798dc3297786d3205.pdf>
  - **58 / 58** entries matched to Valuation Book (`SW=1,170.40`, `HW=7,524.70`, `MX=5,668.10`, total `14,363.20 ac`)
- **Reference boundary & control (`graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302181405'`, `25,555.19 ac`)
  - `tiger_data.me_edges` (`185` roads, `169` hydro) and `tiger_data.me_faces` (`51` permanent water faces)

## Key Pipeline Notes

1. **`extract_rasters.py`:** Extracts raw embedded 1-bit PNGs with vertical flip (`cv2.flip(img, 0)`) to compensate for the PDF image matrices' negative y-scale, detects neatlines and title-block dividers (handles slight scan tilt and Map `4`'s shifted canvas), and measures every sheet's graphic scale bar (`303–304 px` for `1.5"` → `0.4040–0.4053 px/ft` rural, `2.0200 px/ft` village).
2. **`vectorize.py`:** Pre-closes `1–2 px` scan breaks, bridges collinear dashes and match lines, closes outer dashed match lines (`SEAM_CLOSURES`, verified on `grid_*.png`), and excludes small digit-loop holes (`< 4,500 px²` rural / `< 2,500 px²` village) so bold lot numerals are never punched out.
3. **`georeference.py`:** Uses Wellington's dominant survey-grid tilt (`+10.20°` CCW from UTM north/east) with reverse truncated chamfer matching (TIGER roads/hydro/boundary projected into each sheet's linework DT), exact inner Cambridge notch corner anchoring for Map `3` (`med_b = 7.07 m`, `in_town = 0.962`), and `Map 13` anchored on the Route 154 / Parkman Rd / Huff Corner Rd / Higgins Stream intersection (`med_r = 4.30 m`, `med_h = 1.77 m`, `in_town = 1.000`). Outer boundary sheets hit `med_b = 0.0–1.45 m` and `in_town = 0.962–1.000`.
4. **`ocr_labels.py` + `label_overrides.json`:** Runs local `glm-ocr` (`<= 4` workers, SHA1 cached, zero-example `"Text Recognition:"` prompt) scoring floating text clusters by interior distance-from-edge (`dt_edge`). Visually audited all 13 `qa/wellington/labeled/map_*.png` sheets and recorded cross-sheet continuations (`map_override`) in `label_overrides.json` (dissolving `10-17` across Maps `10+11+12`, `2-4` across `1+2+4`, `2-11` across `2+3+6`, `5-15` across `5+6`, `6-1` across `3+6`, `6-4` across `6+9`, `7-28` across `7+8`, `7-14` across `7+10`, `9-11` across `6+9`, `5-11` across `5+8`).
5. **`clip_merge.py`:** Priority `Map 13` (`village`) > `Maps 1–12` (`rural`), progressive zero-overlap subtraction, unlabeled bog/stream sliver drop (`< 2,000 m²`), interior-hole sliver guard (`< 50 m²` or `< 250 m²` with compactness `< 0.08`), strict TIGER boundary clip, `-99` leased-building and merged-lot rollup via `secondary_accounts` JSONB, and post-WGS84-rounding iterative zero-overlap enforcement.

## Final Validation (`qa/wellington/validation_report.json`)

| Metric | Value |
|---|---|
| Parcels (`acquire.wellington_me`) | **602** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** (Shapely & PostGIS) |
| Pairwise overlaps (`> 1 m²`) | **0** (`max = 0.00 m²` in Shapely & PostGIS) |
| Interior hole slivers | **0** (`37` valid interior holes) |
| Total digitized area | **23,034.52 ac / 25,555.19 ac TIGER (90.14%)** |
| Containment (TIGER `2302181405`) | **100.0000%** |
| With lot label | **407 / 602 (67.6%)** |
| Roll-linked parcels | **388 / 602** |
| RE accounts linked | **398 / 503 (79.13%; 79.28% excl. `1-99` CMP)** |
| Assessed value linked | **$19,643,590 / $23,772,778 (82.63%; 86.77% excl. `$1.13M` CMP)** |
| Tree-growth area ratio (`n = 43`) | **median = 0.944** |

### By Map

| Map | Parcels | Area (ac) | Linked |
|---:|---:|---:|---:|
| `1` | 76 | 1,818.34 | 49 |
| `2` | 44 | 3,186.13 | 28 |
| `3` | 34 | 696.86 | 28 |
| `4` | 136 | 2,120.55 | 89 |
| `5` | 33 | 2,047.29 | 25 |
| `6` | 38 | 954.71 | 12 |
| `7` | 72 | 2,382.36 | 52 |
| `8` | 14 | 1,414.73 | 8 |
| `9` | 29 | 2,792.61 | 15 |
| `10` | 46 | 4,093.04 | 25 |
| `11` | 9 | 321.67 | 7 |
| `12` | 47 | 1,186.86 | 26 |
| `13` | 24 | 19.37 | 24 |

## Caveats & Follow-Up

- **47-year vintage gap (1979 SLF maps vs 2026 Valuation Book):** `105` real-estate accounts (`104` excl. `1-99` CMP power-line corridor) remain unlinked, primarily post-1979 splits/subdivisions and small unlabeled sub-lots (e.g., `4-35-4..7`, `4-20-6..8`, `4-52..56`, `7-4-4-1..7`, `7-12-1..4`, `10-3-1*`, `10-14-1..3`, `12-15*`); see `output/wellington/reconciliation_2026.json`.
- **Inter-sheet gaps (~9.86%):** Two narrow horizontal drafting/georef gaps remain between `M5`/`M8` and `M6`/`M9`, plus minor road/stream ROW corridors and `M12` west edge margins.
- **Unlabeled stream/bog remnants:** `~195` remaining unlabeled polygons (`>= 2,000 m²`) are mostly isolated wetland/stream bends or unattributed 1979 slivers.
- **Additional follow-up:** Many of the remaining `104` small split accounts visible on `Map 4`, `Map 7`, `Map 10`, and `Map 12` can be mapped via targeted additions to `src/me_wellington/label_overrides.json` without re-running OCR.

## Repro

```bash
cd src/me_wellington
python3 parse_tax_roll.py
python3 extract_rasters.py
python3 vectorize.py --dbg
python3 georeference.py
python3 ocr_labels.py
python3 clip_merge.py
python3 validate.py
python3 load_db.py
```
