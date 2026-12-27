# Kenduskeag, Maine — Tax-Map Digitizer

Digitizes the 11-sheet **July 2026 Tax Maps** from the town's assessing agent,
Hamlin Associates (`INDEX.pdf` + `MAP 1.pdf`–`MAP 9.pdf` rural at `1" = 400'` +
`MAP 10.pdf` village inset at `1" = 100'`, prepared by James W. Sewall Company,
Old Town, Maine; created **July 28, 2026**, posted **July 29, 2026** as
300 dpi lossless 1-bit CCITT Group 4 scans), reconciles them against the **2026
Real Estate Tax Commitment Book** (`2026-commitment.pdf`, committed August 6,
2026), builds a zero-overlap shared-arc planar topology, and loads
`acquire.kenduskeag_me`.

## Sources

- **Tax maps (Hamlin Associates, 11 PDFs, 30"×25", 300 dpi lossless 1-bit CCITT,
  created 2026-07-28, Last-Modified 2026-07-29):**
  <http://hamlinassociatesinc.com/Kenduskeag/ListFilesvb.aspx>
  (`http://hamlinassociatesinc.com/Kenduskeag/Maps/MAP%20<1..10>.pdf`)
  - Supersedes the older **Sep 4, 2024** `Full-Set-2.pdf` hosted on
    `https://kenduskeag.org/tax-maps/` (uploaded Feb 2025 as "2025 Tax Maps";
    archived copy retained locally in `data/kenduskeag/raw/Full-Set-2.pdf`).
  - Reflects 2025–2026 splits & merges verified against the 2026 commitment
    roll, including `1-16` (merged `16-1`), `2-7-1-1`, `3-8-2`/`3-8-2-1`,
    `4-17-3`/`4-17-4`, `5-22`/`5-23`/`5-36-4`/`5-48`/`5-49-1`/`5-57-5`,
    `7-7-1`/`7-56-3`/`7-62-1`, `8-6-1`/`8-6-1-1`/`8-6-2`/`8-12-1`/`8-12-2`,
    `9-7`/`9-8` & `9-9`/`9-10` land hooks, and `P/O Map 8 Lot 54-2` on Map `10`.
- **Commitment book (`2026-commitment.pdf`, TRIO / ActiveReports 11.800):**
  <https://kenduskeag.org/wp-content/uploads/2026/09/2026-commitment.pdf>
  - `08/06/2026`, 149 pp, mil rate `11.8`, Last-Modified `2026-09-08`
    (verified byte-identical to town site; SHA-256 `44036eb2...caff3ee`).
  - **858 accounts** (858 unique; 855 real-estate parcel accounts excluding
    blank `$0` record `#953` and town-wide utility accounts `011-001` Versant
    Power `$2,067,250` & `011-002` Central Maine Power `$376,110`)
  - Reconciled totals (`0` page mismatches): land `$39,251,341`, building
    `$111,538,090`, exempt `$10,813,440`, total **`$139,975,991`**, tax
    **`$1,651,716.59`** (`$137,532,631` excl. Map `11` utilities)
- **Supplemental assessor reference:**
  `http://hamlinassociatesinc.com/Kenduskeag/Docs/ValuationBook.PDF`
  (dated `2026-08-05`, posted `2026-08-07`; confirmed `05-048-03-00` = commitment
  account `#569` `005-048-099`).
- **Reference control (TIGER `tiger_data` on `graybase`):**
  - `me_cousub` (`2301936325`, `ALAND` 43,391,686 m² = **10,722.32 ac**, `AWATER` 0)
  - `me_edges` (330 road edges + 66 hydro edges: Kenduskeag Stream, Baker Brook,
    Partridge Brook)

## Pipeline & key decisions

1. **Calibration (`calibrate.py`):** Detects outer neatlines across all 11
   30"×25" PNGs (requiring thick inner-neatline column clusters `max dark >= 0.985`
   and `>= 5 px` wide so Map `5`'s interior eastern parcel line at `x=8632` does
   not clip the neatline at `x=8772`), measures north-arrow tilt, and verifies
   exact `300.00 × 300.00 dpi` isotropic placement.
2. **Vectorization (`vectorize.py`):** Removes text/dimension/marsh-tuft
   components before morphological closing, bridges collinear dash pairs and
   Sewall match lines, and applies visually verified `SEAM_CLOSURES` translated
   to the Hamlin 2026 `9000 px` coordinate frame on Maps `1` (`16`), `2` (`20`),
   `3` (`6`), `5` (`44` / `P/O 2-20`), `7` (`17-1`, `74`), and `8` (`55`).
3. **Georeferencing (`georeference.py`):** Rigid fixed-scale Gaussian-inlier
   chamfer matching in `EPSG:26919` against TIGER town boundary + roads +
   hydro (Map `5`'s drafted north arrow is pasted `~34°` CW of true north;
   search prior overridden to `+10.5°`, locking to `+10.55°`, `med_rh = 11.94 m`).
4. **OCR + visual audit (`ocr_labels.py`, `label_overrides.json`):** Carried
   verified labels on unchanged 1-to-1 polygons from the prior 2024 pass, ran
   local `glm-ocr` (`workers=3`) on all 231 new/changed polygons, and visually
   audited all 60 non-trivial/new/duplicate tiles (`qa/kenduskeag/new_audit/`),
   saving `118` drops and `286` verified label overrides.
5. **Zero-leak shared-arc topology (`build_topology.py`):** Map `10` village
   parcels take strict priority over Map `5`'s cutout; cross-sheet `P/O` parts
   (including `P/O 8-54-2` on Map `10`) dissolve by `(map, lot)`. A `1.0 m/px`
   Euclidean Voronoi (`d_max = 3.5 m`) plus 1-pass Chaikin smoothing and
   endpoint-pinned shared-arc Douglas-Peucker builds 707 clean shared-arc
   polygons with zero overlaps. Verified map-to-roll aliases reconcile
   `3-1-13-2` (`003-013-001-2`), `3-8A-1` (`003-008-001-001`), swapped `4-14` /
   `4-14-1` (`004-014-001` / `004-014`), `4-23` (`004-023-001-000`), `5-48-3`
   (`005-048-099`), and `7-62` (`007-062-004-000`). Mobile-home / leased-building
   sub-accounts roll up onto verified parent polygons (`secondary_accounts`).

## Per-sheet summary

| Map | Rot (CCW) | Bdy med (m) | Rd/Hydro med (m) | Parcels | Area (ac) | Labeled | Linked parcels | Unique accounts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 10.38° | 0.00 | 11.62 | 61 | 671.4 | 61 | 61 | 64 |
| `2` | 10.21° | 4.78 | 14.32 | 50 | 1,149.4 | 50 | 50 | 50 |
| `3` | 10.79° | 2.39 | 15.04 | 24 | 842.6 | 24 | 23 | 89 |
| `4` | 10.26° | 2.39 | 9.55 | 66 | 912.9 | 66 | 65 | 69 |
| `5` | 10.55° | — | 11.94 | 132 | 1,826.6 | 131 | 130 | 181 |
| `6` | 10.63° | 0.00 | 9.23 | 19 | 944.6 | 19 | 18 | 19 |
| `7` | 10.96° | 2.39 | 9.55 | 168 | 1,524.0 | 167 | 165 | 174 |
| `8` | 10.66° | 0.00 | 12.97 | 107 | 1,449.0 | 107 | 106 | 110 |
| `9` | 10.60° | 2.39 | 12.66 | 19 | 914.0 | 19 | 17 | 17 |
| `10` | 10.72° | — | 9.55 | 61 | 58.1 | 61 | 60 | 61 |
| **Total** | **10.21–10.96°** | **0.00–4.78** | **9.23–15.04** | **707** | **10,292.8** | **705 (99.7%)** | **695 (98.3%)** | **834 / 855 (97.54%)** |

*(The 2 unlabeled polygons are the town cemeteries on Map `5` and Map `7`.)*

## Final validation (`validate.py`, `output/kenduskeag/validation_report.json`)

- **Parcels:** **707** (`invalid = 0`, `empty = 0`, `16,165` vertices)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`)
- **Total digitized area:** **10,292.83 ac / 10,722.32 ac `ALAND`** (**95.99%**;
  roads and Kenduskeag Stream remain open)
- **Containment (TIGER Kenduskeag):** **100.0000%**
- **With lot label:** 705 / 707 (**99.7%**)
- **With taxacres:** 690 / 707 (**97.6%**)
- **2026 commitment linkage:** 695 / 707 parcels (**98.3%**), **834 / 855**
  real-estate accounts (**97.54%** excl. blank `#953` & Map `11` utilities),
  **`$135,395,351 / $137,532,631` (98.45%)**
- **Geodesic `calcacres / taxacres` (`n = 690`):** median **`1.026`**, p10
  `0.816`, p90 `1.344`, **79.6% within ±25%**
- **Database:** loaded into `acquire.kenduskeag_me` (`707` rows, `id integer
  primary key`, `invalid = 0`, `empty = 0`, `0` overlaps > 1 m²)
- **QA renders:** `qa/kenduskeag/final_topology.png`,
  `qa/kenduskeag/final_village.png`, `qa/kenduskeag/georef_full.png`,
  `qa/kenduskeag/georef_map10.png`, `qa/kenduskeag/north_arrows.png`
- **Viewer:** `output/kenduskeag/viewer.html` (standalone Leaflet app)

## Repro

```bash
cd src/me_kenduskeag
python3 run_all.py    # parse roll -> calibrate -> vectorize -> georef -> OCR -> topology -> validate -> viewer
python3 load_db.py    # load acquire.kenduskeag_me
```
