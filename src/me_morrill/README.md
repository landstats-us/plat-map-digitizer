# Morrill, Maine (`me_morrill`)

Digitizer for the **Town of Morrill, Maine** (Waldo County, TIGER cousub
`2302747245`) pure born-digital vector **CAI Technologies April 1, 2024**
Esri ArcMap 10.7.1 GeoPDF tax maps (`mo1.pdf`–`mo11.pdf` + `coindex.pdf`),
linked to the **2026 Real Estate Tax Commitment Book**.

## Sources

- Tax Maps page: `https://morrillme.org/maps.html` (`coindex.pdf`, `mo1.pdf`–`mo11.pdf`)
  - Esri ArcMap 10.7.1 GeoPDFs, 36"×24", `1" = 400'` (Maps 1–10) and `1" = 200'` (Map 11 village inset)
- 2026 Real Estate Tax Commitment Book (linked from `https://morrillme.org/resources.html`):
  `https://drive.google.com/file/d/1uHporJ6oeEkV5ghDYKnuD-oxDLG8Vbfy/view`

## Key findings & pipeline design

1. **Sub-decimeter embedded Esri GeoPDF georeferencing.** Every sheet embeds
   `/VP` `/Layers` `/Measure /Subtype /GEO` in
   `NAD_1983_StatePlane_Maine_East_FIPS_1801_Feet` with affine residuals of
   **0.033–0.276 m** into UTM 19N (`EPSG:26919`) and scales `1" = 399.86–399.94 ft`
   (`mo1`–`mo10`) / `1" = 199.97 ft` (`mo11`). Authoritative CAI `Town Boundary`
   is preserved rather than clipping to TIGER 2024 (which shifts ~33–100 m south
   along the Knox/Belmont/Searsmont borders).
2. **Pure born-digital vector extraction (zero rasterization, zero OCR).**
   `extract_vector.py` extracts `ParcelLines`, `Town Boundary`, and `WaterPolys`
   directly from PyMuPDF drawings, clips each sheet to the inner hole polygon of
   its `IndexMask` layer, precision-snaps at `0.25 m`, nodes & polygonizes, and
   attaches exact `Arial-BoldMT` vector lot labels (`13.2 pt`, plus `6.7 pt`
   Rawley Pt. Rd. lakefront labels recovered on `mo1`).
3. **5 concurrent subagents covering all 11 sheets** (`1–2`, `3–4`, `5–6`, `7–8`,
   `9–11`) inspected every missing, extra, multi-label, unlabeled, water, and
   neighbor-town face visually against the source PDFs, splitting leader-line
   lots, extracting tiny cemeteries (`3-12B` = 0.042 ac), resolving Z-hooks, and
   tagging all 54 cross-sheet `P/O` continuations.
4. **Cross-sheet dissolve, seam healing & exact WGS84 zero-overlap pass.**
   `clip_merge.py` unifies all `P/O` continuations into their owning parcel
   `MultiPolygon` (55 multi-part / cross-sheet lots dissolved), removes 12
   cross-sheet match-line seam-sliver interior holes first (preserving every
   real nested parcel and pond, and preventing fake `IndexMask` cutout holes
   such as `1-22B`), heals 22 hairline `IndexMask` match-line seam gaps
   (0.00–0.65 m, `+2,274.6 m²` / `+0.562 ac`, eliminating the `7-10` 511 m spike
   and reducing close `<3 m` same-lot part pairs from 15 to 1 point-kiss on
   `7-1`), applies verified aliases (`7-1-1` → `7-2-1`, `5-64` → `5-64CEM`,
   `11-7` → `11-7CEM`), and runs a final WGS84 7-dp precision difference guard
   yielding **0 overlaps** (`max = 0.00 m²`).
5. **Secondary / unsplit parent accounts (`secondary_accounts` JSONB).**
   Verified building-only accounts (`5-1A`, `7-59B`, `11-48-ON1` → `11-48B`),
   the cell tower lease plotted inside `5-33A` (`5-33TOW`), unsplit lines
   (`10-10B` → `10-10A`, `7-61A` → `7-61`), and post-April-1-2024 subdivisions
   absent from the 2024 maps (`2-1E/F/G/H` → `2-1D`, `2-23-1` → `2-23`,
   `4-16F` → `4-16`, `5-29C/D` → `5-29`, `5-75-2` → `5-75-1`,
   `7-46-1/2` → `7-46`, `7-51B` → `7-51`) are attached cleanly under
   `secondary_accounts` with `relation` metadata so primary lot values stay exact.

## 2026 Tax Commitment reconciliation (`parse_tax_roll.py`)

Exact dollar-for-dollar, penny-for-penny match against the PDF `Final Totals`:

| Field | PDF Final Totals | Parsed Sum | Match |
|---|---:|---:|---|
| Accounts | 610 (606 w/ map-lot, 4 utility/pipeline) | 610 (601 distinct lots) | Exact |
| Land | $39,910,400 | $39,910,400 | Exact |
| Building | $69,511,500 | $69,511,500 | Exact |
| Exempt | $11,038,080 | $11,038,080 | Exact |
| Assessment | $98,383,820 | $98,383,820 | Exact |
| Tax | $1,308,504.86 | $1,308,504.86 | Exact |

## Validation results (`validate.py`)

| Metric | Value |
|---|---|
| Final parcel features | **591** (`0` duplicate `parcelid`s) |
| Invalid / empty geometries | **0 / 0** |
| Pairwise overlaps (> 1 m²) | **0** (`max = 0.00 m²`) |
| Total area | **10,240.60 ac** (`93.81%` of 10,916.24 ac TIGER town) |
| TIGER 2024 containment | **99.2236%** (authoritative CAI GeoPDF `Town Boundary` used) |
| Tax-roll linked parcels | **578 / 591** (all exact matches; 0 loose) |
| Distinct lots linked | **578 / 601 (96.17%)** primary / **596 / 601 (99.17%)** incl. secondary |
| Non-utility accounts linked | **601 / 606 (99.17%)** (`601 / 610` total incl. 4 unmapped utility/pipeline accts) |
| Non-utility parcel value linked | **$90,524,720 / $90,551,620 (99.97%)** (`$88,318,120` primary) |
| Non-utility parcel tax linked | **$1,203,978.83 / $1,204,336.60 (99.97%)** |
| Area ratio (`calc_ac / book_ac`, n=576) | **med = 1.012**, p10 = 0.716, p90 = 1.637 (`71.2%` within ±25%) |

### Unlinked non-utility accounts (5 / 606, totaling $26,900)

- `011-058` (`$0`, `LAMSON, HANNAH H`), `011-058-00A` (`$4,600`, `Harrington, Jessica`), `011-059-00A` (`$600`, `Lewicki, Kelly`): building-only accounts on Hurd land (`taxacres=None`, no parcel lines on `mo11.pdf`).
- `010-016` (`30.0 ac`, `$18,000`, `Littlefield, Virgil`): absent/unmapped across `mo7`–`mo10`.
- `007-075-00A` (`6.2 ac`, `$3,700`, `PEELER, SANDRA E`): no dividing line or label on `mo7.pdf`.

## Outputs

- `output/morrill/parcels.geojsonl` — merged 591-feature newline-delimited GeoJSON
- `output/morrill/sheets/mo{1..11}.geojsonl` — per-sheet GeoJSONLs
- `qa/morrill/validation_report.json` — machine-readable validation metrics
- `qa/morrill/final_parcels_vs_tiger.png` — final 591 merged parcels vs TIGER 2024
- Postgres table: **`acquire.morrill_me`** (`591` rows, `EPSG:4326` `MultiPolygon`, GiST + attribute indexes)

## Running

```bash
python3 src/me_morrill/georef.py          # GeoPDF affine transforms
python3 src/me_morrill/parse_tax_roll.py  # Parse & reconcile 2026 commitment book
python3 src/me_morrill/extract_vector.py --dbg  # Pure-vector extraction
python3 src/me_morrill/clip_merge.py      # Dissolve P/O, zero-overlap guard, join tax roll
python3 src/me_morrill/validate.py        # Geometry, coverage & tax-roll linkage checks
python3 src/me_morrill/load_db.py         # Load acquire.morrill_me
```
