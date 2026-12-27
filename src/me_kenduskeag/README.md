# Kenduskeag, Maine — Tax-Map Digitizer

Digitizes the 11-page **2025 Tax Maps** PDF (`Full-Set-2.pdf`: Index + Maps
`1`–`9` rural at `1" = 400'` + Map `10` village inset at `1" = 100'`, prepared
by James W. Sewall Company, Old Town, Maine) for the **Town of Kenduskeag**
(Penobscot County, FIPS `23019`, cousub `2301936325`), reconciles them against
the **2026 Real Estate Tax Commitment Book** (`2026-commitment.pdf`, committed
August 6, 2026), builds a zero-overlap shared-arc planar topology, and loads
`acquire.kenduskeag_me`.

## Sources

- **Tax maps (`Full-Set-2.pdf`, 11 pp, 33″×25″, 300.00 dpi isotropic grayscale):**
  <https://kenduskeag.org/tax-maps/>
  (`https://kenduskeag.org/wp-content/uploads/2025/02/Full-Set-2.pdf`)
  - p. 1: Property Map Index (1973 base, 3×3 grid + Map `10` village inset)
  - pp. 2–10: Maps `1`–`9` (`1" = 400'`, `0.7500 px/ft`, `9324×7512 px`)
  - p. 11: Map `10` (`1" = 100'`, `3.0000 px/ft`, `9324×7521 px`)
- **Commitment book (`2026-commitment.pdf`, TRIO / ActiveReports 11.800):**
  <https://kenduskeag.org/wp-content/uploads/2026/09/2026-commitment.pdf>
  - `08/06/2026`, 149 pp, mil rate `11.8`
  - **858 accounts** (858 unique; 855 real-estate parcel accounts excluding
    blank `$0` record `#953` and town-wide utility accounts `011-001` Versant
    Power `$2,067,250` & `011-002` Central Maine Power `$376,110`)
  - Reconciled totals (`0` page mismatches): land `$39,251,341`, building
    `$111,538,090`, exempt `$10,813,440`, total **`$139,975,991`**, tax
    **`$1,651,716.59`** (`$137,532,631` excl. Map `11` utilities)
- **Reference control (TIGER `tiger_data` on `graybase`):**
  - `me_cousub` (`2301936325`, `ALAND` 43,391,686 m² = **10,722.32 ac**, `AWATER` 0)
  - `me_edges` (330 road edges + 66 hydro edges: Kenduskeag Stream, Baker Brook,
    Partridge Brook)

## Pipeline & key decisions

1. **Calibration (`calibrate.py`):** Detects outer neatlines, measures the exact
   north-arrow shaft tilt on all 11 sheets (`+9.97°`–`+15.15°` on Maps `1`–`4`,
   `6`–`10`), and verifies exact `300.00 × 300.00 dpi` isotropic placement.
2. **Vectorization (`vectorize.py`):** Removes small text/dimension/marsh-tuft
   components before morphological closing (`7×7` ellipse / `9×1` + `1×9` rect
   rural; `5×5` / `9×1` + `1×9` village), bridges **collinear dash pairs** and
   Sewall **long-dash–short-dash–long-dash match lines** without letting digits
   split narrow lots (e.g. `1-14-1..6`), and applies three visually verified
   `SEAM_CLOSURES` (`map_2` lot `20`, `map_3` lot `6`, `map_5` lot `44` /
   `P/O 2-20`, `map_8` lot `55`). Roads, Kenduskeag Stream, Baker Brook, Bangor
   Hydro corridor, and lettering counters are excluded.
3. **Georeferencing (`georeference.py`):** Rigid fixed-scale Gaussian-inlier
   chamfer matching in `EPSG:26919` against TIGER town boundary + roads +
   hydro. **Visual QA caught that Map `5`'s drafted north arrow is pasted
   `~34°` CW of true north (`+44.75°`);** overriding its initial search angle
   to `+10.5°` (matching `Stetson Rd` and `Southard Ave` on Maps `4`, `7`, `8`,
   and `10`) locked Map `5` cleanly to `+10.35°` (`med_rh = 11.94 m`).
4. **OCR + visual audit (`ocr_labels.py`, `qa_labels.py`, `label_overrides.json`):**
   Local `glm-ocr` extracted initial labels across all 10 sheets (~38 s), with
   rotated-crop retry for elongated lots. Every non-on-roll polygon, duplicate
   label collision, and area outlier was visually audited against zoomed scan
   crops (`src/me_kenduskeag/label_overrides.json`: `128` dropped
   road/stream/letter/well slivers, `259` verified lot overrides).
5. **Zero-leak shared-arc topology (`build_topology.py`):** Map `10` village
   parcels take strict priority over Map `5`'s cutout; cross-sheet `P/O` parts
   dissolve by `(map, lot)`. A `1.0 m/px` Euclidean Voronoi (`d_max = 3.5 m`,
   keeping roads, streams, and village streets cleanly open) plus 1-pass Chaikin
   smoothing and endpoint-pinned shared-arc Douglas-Peucker (`1.8 m` rural /
   `0.85 m` village) builds 692 clean shared-arc polygons with zero overlaps.
   Mobile-home / leased-building sub-accounts (`3-4-*` Cram Properties MHP,
   `5-29-*` Wooded Grove Inc MHP, `5-37-1/2`, `-000-0XX`, `-9X`) roll up onto
   their verified parent polygons (`secondary_accounts`).

## Per-sheet summary

| Map | Rot (CCW) | Bdy med (m) | Rd/Hydro med (m) | Parcels | Area (ac) | Labeled | Linked parcels | Unique accounts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 10.42° | 0.00 | 11.94 | 60 | 672.2 | 60 | 60 | 64 |
| `2` | 9.95° | 5.81 | 13.69 | 50 | 1,147.7 | 50 | 50 | 50 |
| `3` | 10.85° | 2.39 | 14.32 | 22 | 842.5 | 22 | 20 | 88 |
| `4` | 10.24° | 0.00 | 9.55 | 64 | 912.2 | 64 | 62 | 66 |
| `5` | 10.35° | — | 11.94 | 129 | 1,824.5 | 128 | 127 | 179 |
| `6` | 10.62° | 2.39 | 9.23 | 19 | 944.9 | 19 | 18 | 19 |
| `7` | 11.12° | 0.00 | 9.55 | 162 | 1,529.6 | 161 | 157 | 168 |
| `8` | 10.77° | 0.00 | 10.27 | 105 | 1,449.5 | 105 | 104 | 110 |
| `9` | 10.62° | 2.39 | 11.94 | 19 | 909.6 | 19 | 17 | 17 |
| `10` | 11.08° | — | 9.55 | 62 | 58.8 | 62 | 60 | 61 |
| **Total** | **9.95–11.12°** | **0.00–5.81** | **9.23–14.32** | **692** | **10,291.3** | **690 (99.7%)** | **675 (97.5%)** | **820 / 855 (95.91%)** |

*(The 2 unlabeled polygons are the town cemeteries on Map `5` and Map `7`.)*

## Final validation (`validate.py`)

- **Parcels:** **692** (`invalid = 0`, `empty = 0`, `16,320` vertices)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`)
- **Total digitized area:** **10,291.34 ac / 10,722.32 ac `ALAND`** (**95.98%**;
  roads and Kenduskeag Stream remain open)
- **Containment (TIGER Kenduskeag):** **100.0000%**
- **With lot label:** 690 / 692 (**99.7%**)
- **With taxacres:** 670 / 692 (**96.8%**)
- **2026 commitment linkage:** 675 / 692 parcels (**97.5%**), **820 / 855**
  real-estate accounts (**95.91%** excl. blank `#953` & Map `11` utilities),
  **`$132,511,301 / $137,532,631` (96.35%)**
- **Geodesic `calcacres / taxacres` (`n = 670`):** median **`1.029`**, p10
  `0.785`, p90 `1.420`, **76.6% within ±25%**
- **Database:** loaded into `acquire.kenduskeag_me` (`692` rows, `invalid = 0`,
  `empty = 0`)
- **QA renders:** `qa/kenduskeag/final_topology.png`,
  `qa/kenduskeag/final_village.png`, `qa/kenduskeag/georef_full.png`,
  `qa/kenduskeag/north_arrows.png`
- **Viewer:** `output/kenduskeag/viewer.html` (standalone Leaflet app)

## Repro

```bash
cd src/me_kenduskeag
python3 run_all.py    # parse roll -> calibrate -> vectorize -> georef -> OCR -> topology -> validate -> viewer
python3 load_db.py    # load acquire.kenduskeag_me
```
