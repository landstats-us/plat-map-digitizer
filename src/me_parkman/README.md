# Parkman, Maine — Tax-Map Digitizer

Digitizes the 17-sheet **1979 SLF, Inc. Property Tax Maps** (Index + Maps
`1`–`16` at `1" = 400'`, 4×4 full-town grid, hosted by Hamlin Associates Inc.,
PDFs dated July 29, 2026) for the **Town of Parkman** (Piscataquis County,
FIPS `23021`, cousub `2302156765`), reconciles them against the **2026
Valuation Book** (`ValuationBook.PDF`, dated June 26, 2026), builds a
zero-overlap shared-arc planar topology, and loads `acquire.parkman_me`.

## Sources

- **Official town website:** <https://www.parkmanmaine.com/>
- **Tax maps portal (Hamlin Associates Inc.):**
  <http://hamlinassociatesinc.com/Parkman/ListFilesvb.aspx>
  - `INDEX.pdf` + `MAP 1.pdf`–`MAP 16.pdf` (1 page each, 36″×24.1″, 300 dpi
    1-bit CCITTFaxDecode, `10800×7230 px`, `1" = 400'`, `0.7500 px/ft`)
  - Pure 4×4 rural grid (row 0 south: Maps `1`–`4`; row 3 north: Maps
    `13`–`16`); no separate village blow-up sheets.
- **2026 Valuation Book (Hamlin Associates Inc., "Maine Tax Book" layout):**
  <http://hamlinassociatesinc.com/Parkman/Docs/ValuationBook.PDF>
  - Dated `06-26-2026`, 141 pages (`960` total accounts)
  - Exact `$0.00` reconciliation against page 140 Grand Totals on all 9 metrics:
    land `$68,143,951`, building `$76,828,060`, total `$144,972,011`, exempt
    `$12,034,530`, net `$132,937,481`, personal `$63,230`, real tax
    `$1,488,899.81`, personal tax `$708.15`, total tax `$1,489,607.96`
  - **945 real-estate parcel accounts** (`$120,621,941` total real value,
    `27,787.1` taxed acres), excluding 13 Map `17` personal-property accounts
    and 2 town-wide power-line utility accounts (`01-98-00-00` Blue Sky West
    `$2,600,800` + `01-99-00-00` Central Maine Power `$21,749,270` =
    `$24,350,070` exact match to page 140 `Power Lines, Etc.`).
- **Reference control (PostGIS `graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302156765'`, geodesic area
    **29,474.56 ac**)
  - `tiger_data.me_cousub` (`ALAND` `117,150,373 m²` = **28,948.49 ac**,
    `AWATER` `2,128,816 m²` = **526.04 ac**)
  - `tiger_data.me_edges` (`403` road edges + `326` hydro edges)

## Pipeline & key decisions

1. **Calibration (`calibrate.py`):** Detects the inner drawing frame
   (excluding the right title/legend sidebar) and measures the SLF north arrow
   in the right sidebar.
2. **Vectorization (`vectorize.py`):** Fixed self-hit bug in
   `_bridge_match_dashes` (excluding `lbl == cid` while probing `±5 px` up to
   `125 px` for adjacent walls across SLF long–short–long match lines), jumping
   raw coverage from `23,955` to `26,622 ac`. Added visually verified
   `SEAM_CLOSURES` on sheets `7`, `9`, `11`, and `14` (closing Snow Brook exit
   on `M7` lot `9`, neatline-clipped south edge of `M11` lot `11`, dashed road
   edges on `M9` `16-13`/`16-14`/`16-15`, and bottom match line on `M14`).
3. **Georeferencing (`georeference.py`):** Rigid fixed-scale Gaussian-inlier
   chamfer matching in `EPSG:26919` against TIGER boundary + roads + hydro.
   **Key QA catch:** Parkman's TIGER town-line orientation is **`+10.82°` CCW**,
   whereas SLF's printed right-sidebar north arrow is flipped/tilted **`-8.04°`**
   (all sheets align seamlessly when initialized from the TIGER town tilt;
   `in_town_frac = 0.998–1.000`, border `med_bdy = 0.0–4.1 m` except `M12`
   `17.2 m` near Harlow Pond, `med_rh = 11.9–22.2 m`).
4. **OCR + visual audit (`ocr_labels.py`, `label_overrides.json`):** Local
   `glm-ocr` (capped at `<= 4` workers) extracted labels across all 16 sheets.
   Updated `parse_ocr_response` to handle `Part of Map X Lot Y` cross-sheet
   references, `R#-L#` survey lot markers, dimension-mixed lines, and LaTeX
   math hallucinations emitted on swamp tufts (`85` hallucinations cleared,
   `20` `P/O` references repaired). Visually audited all `>= 8 ac` unlabeled
   and `>= 12 ac` bad-ratio/off-roll polygons (`71` verified label overrides +
   `20` pond/power-corridor/swamp drops in `label_overrides.json`).
5. **Shared-arc planar topology (`build_topology.py`):** Dissolves cross-sheet
   `P/O` parts onto their parent `(map, lot)`, runs `1.5 m/px` Euclidean
   Voronoi (`d_max = 4.0 m`, keeping roads, brooks, and ponds open), applies
   1-pass Chaikin smoothing and endpoint-pinned shared-arc Douglas-Peucker
   (`2.0 m` tol with `0.6`/`0.35 m` fallback), enforces the interior-hole
   sliver guard (dropped `214` spurious holes on seed polygons), and rolls
   sub/`-9x` accounts (including solar leases `15-70-00-97` / `15-70-00-98`)
   onto parent parcels.

## Final validation (`validate.py` + PostGIS)

- **Parcels (`acquire.parkman_me`):** **1,261** (`invalid = 0`, `empty = 0`,
  `14` parcels with `22` enclave holes, `33,736` vertices)
- **Overlaps (> 1 m²):** **0** (`max = 0.0000 m²` in both Shapely and PostGIS)
- **Total digitized area:** **27,519.14 ac** (`93.37%` of `29,474.56 ac`
  total; **`95.06%`** of `28,948.49 ac` `ALAND`; `99.0%` of `27,787.1 ac`
  taxed land)
- **Containment (TIGER Parkman):** **100.0000%**
- **With lot label:** `838 / 1,261` (`66.5%`)
- **2026 Valuation Book linkage:** `761 / 1,261` parcels (`760` distinct
  primary accounts), **`776 / 945` accounts (`82.12%`)**,
  **`$101,975,881 / $120,621,941` (`84.54%`)**
- **Geodesic `calcacres / taxacres` (`n = 755`):** median **`1.0051`**,
  p10 `0.6049`, p90 `1.3527`, **`72.19%` within ±25%**
- **QA renders:** `qa/parkman/final_parcels_vs_tiger.png`,
  `qa/parkman/georef_full.png`, `qa/parkman/north_arrows.png`,
  `qa/parkman/preview_index.png`, `qa/parkman/validation_report.json`

## Known caveats & follow-up

- **Unlabeled marsh/brook pockets:** ~`386` of the `423` unlabeled polygons are
  `< 5 ac` closed swamp/brook-hatch pockets inherited from SLF's dashed
  wetland symbology (`245` `< 1 ac`, `141` `1–5 ac`).
- **Remaining unlinked accounts (`169 / 945`):** `87` are `<= 2.5 ac`
  (mostly newer splits post-dating the 1979 base map where the small roadfront
  lot lacks a readable label or is combined with a parent lot). Notable larger
  unlinked/unclosed items: `08-31-00-00` (116 ac, top edge of `M8`),
  `09-16-14-00` / `09-16-15-00` (54 ac each, west edge of `M9`),
  `16-11-01-00` (47 ac, `$397.9k`, NW `M16`), `03-20-00-00` (36 ac, `$292.0k`,
  `M3`), and split/merged parcels like `14-25-1` (373 ac vs 75 ac roll).
- **Non-parcel corridors excluded:** CMP (`01-99-00-00`) & Blue Sky West
  (`01-98-00-00`) transmission corridor strips and ponds (Harlow, Gilbert,
  Pingree, Mud, Bennett).
- **No `combine.*` or `publish.*` changes made** (per task scope).

## Repro

```bash
cd src/me_parkman
python3 parse_tax_roll.py
python3 calibrate.py
python3 vectorize.py
python3 georeference.py
python3 ocr_labels.py        # <= 4 workers against local glm-ocr
python3 build_topology.py
python3 validate.py
python3 load_db.py           # loads acquire.parkman_me
```
