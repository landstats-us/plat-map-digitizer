# Abbot, Maine — Tax-Map Digitizer

Digitizes the 18 **2026 Tax Maps** PDFs (`INDEX.pdf` + `MAP_1.pdf`–`MAP_18.pdf`:
Maps `1`–`9` rural at `1" = 500'` + Maps `10`–`11` village at `1" = 100'` +
Maps `12`–`17` Piper Pond shoreline at `1" = 100'` + Map `18` Blanchard Rd NW
corner at `1" = 100'`, prepared by James W. Sewall Company, Old Town, Maine,
1973 base, uploaded 2026-07-29) for the **Town of Abbot** (Piscataquis County,
FIPS `23021`, cousub `2302100100`), reconciles them against the **2026 Valuation
Book** (`ValuationBook.PDF`, dated `07-27-2026`), builds a zero-overlap
shared-arc planar topology, and loads `acquire.abbot_me`.

## Sources

- **Tax maps portal (Hamlin Associates Inc., 19 PDFs, 300 dpi DeviceGray):**
  <http://hamlinassociatesinc.com/Abbot/ListFilesvb.aspx>
  (`http://hamlinassociatesinc.com/Abbot/Maps/{INDEX,MAP%201..MAP%2018}.pdf`)
  - `INDEX.pdf`: Property Map Index (`9000×7512 px`, 30.00″×25.04″)
  - `MAP_1.pdf`–`MAP_9.pdf`: 3×3 rural grid (`1" = 500'`, `0.6000 px/ft`, `9000×7505–7519 px`)
  - `MAP_10.pdf`–`MAP_11.pdf`: village crossroads (`1" = 100'`, `3.0000 px/ft`)
  - `MAP_12.pdf`–`MAP_17.pdf`: Piper Pond shoreline blow-ups (`1" = 100'`, `3.0000 px/ft`)
  - `MAP_18.pdf`: NW corner / Blanchard Rd (`1" = 100'`, `3.0000 px/ft`)
- **Valuation book (`ValuationBook.PDF`, Maine Tax Book layout, 141 pp):**
  <http://hamlinassociatesinc.com/Abbot/Docs/ValuationBook.PDF>
  - Dated `07-27-2026`, **962 accounts** (**948** real-estate parcel accounts
    excluding `01-99-00-00` Central Maine Power `$4,398,220`, `01-98-00-00`
    Blue Sky West LLC `$1,472,410`, and 12 Map `19` personal-property leasing
    accounts)
  - Reconciled totals vs. p. 140 Grand Totals (`$0` diff on all 6 valuation
    totals): land `$54,791,443`, building `$83,404,960`, total `$138,196,403`,
    exempt `$7,378,300`, net `$130,818,103`, personal property `$209,040`,
    real tax `$1,483,477.41` (p. 140 `$1,483,477.32`, `+$0.09` rounding),
    personal tax `$2,370.51` (`$2,370.50`), total tax `$1,485,847.94`
    (`$1,485,847.82`, `+$0.12` rounding); **940 / 962** accounts have parsed
    acreage (`21,331.06 ac` total, `0` missing real-estate acres)
- **Reference control (`graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302100100'`, `22,847.21 ac`)
  - `tiger_data.me_edges` (`1,065` edges: `535` roads, `530` hydro)

## Pipeline & key decisions

1. **Calibration (`calibrate.py`):** Detects neatlines and measures all 18
   north-arrow shafts at full 360° orientation, including rotated Piper Pond
   sheets (`M12 +27.9°`, `M13 +79.2°`, `M14 -49.1°`, `M15 -50.0°`, `M16 +10.6°`,
   `M17 -78.8°`, `M18 +12.5°`).
2. **Vectorization (`vectorize.py`):** Filters text/marsh noise before closing,
   bridges collinear dashes and Sewall match lines, and applies visually
   verified `SEAM_CLOSURES` on outer dashed edges of Maps `1`–`9` and `11`.
3. **Georeferencing (`georeference.py`):** Rigid fixed-scale Gaussian-inlier
   chamfer matching in `EPSG:26919` against TIGER town boundary + roads + hydro
   for Maps `1`–`11` and `18` (`in=1.000`, `med_bdy = 0.00–2.87 m`,
   `med_rh = 11.08–18.05 m`). Because TIGER hydro contains artificial lake
   centerlines across Piper Pond, Maps `12`–`17` were locked directly against
   the already-registered `M4`+`M7` (and `M14`) shoreline parcel edges
   (`med = 3.82–5.48 m` on `M12/14/15/16/17`, `15.28 m` on `M13`; visually
   verified in `qa/abbot/georef_piper_v3.png`).
4. **OCR + visual audit (`ocr_labels.py`, `label_overrides.json`):** Local
   `glm-ocr` (`<= 4` workers) extracted initial labels across all 18 sheets,
   followed by visual audit of zoomed scan crops (`qa/abbot/audit/audit_1..8.png`)
   recorded in `src/me_abbot/label_overrides.json` (`56` dropped road/river/pond/
   symbol slivers, `85` verified lot overrides).
5. **Zero-overlap shared-arc topology (`build_topology.py`):** Detail sheets
   `10`–`18` take strict priority over rural sheets `1`–`9`; cross-sheet `P/O`
   parts (including OCR `P/0`/`P10`/`D/0` variants) dissolve by `(map, lot)`.
   A `1.5 m/px` Euclidean Voronoi (`d_max = 4.0 m`) + Chaikin/shared-arc DP
   simplification + UTM-scaled interior-hole sliver guard + post-WGS84
   zero-overlap subtraction builds **988** valid shared-arc polygons.

## Validation (`validate.py`)

- **Parcels:** **988** (`invalid = 0`, `empty = 0`, `43,966` vertices)
- **Overlaps (`> 1 m²`):** **0** (`max = 0.0000 m²`)
- **Total digitized area:** **20,663.24 ac / 22,847.21 ac** (**90.44%** of
  town; **96.9%** of the `21,331.06 ac` taxed acreage; Piper Pond, Piscataquis
  River, Kingsbury Stream, and roads remain open)
- **Containment (TIGER Abbot):** **100.0000%**
- **With lot label:** 885 / 988 (**89.6%**)
- **With taxacres:** 859 / 988 (**86.9%**)
- **2026 valuation-book linkage:** 863 / 988 parcels (**87.3%**), **868 / 948**
  real-estate accounts (**91.56%**), **`$122,290,483 / $132,325,773` (92.42%)**
- **Geodesic `calcacres / taxacres` (`n = 859`):** median **`1.018`**, p10
  `0.705`, p90 `1.461`, **72.9% within ±25%**
- **Database:** loaded into `acquire.abbot_me` (`988` rows, `988` unique
  `parcelid`, `20,663.25 ac`, `invalid = 0`, `empty = 0`)
- **QA renders:** `qa/abbot/final_parcels_vs_tiger.png`,
  `qa/abbot/georef_full.png`, `qa/abbot/georef_village.png`,
  `qa/abbot/georef_piper_v3.png`, `qa/abbot/north_arrows.png`

## Caveats / follow-up

- **80 unlinked accounts (`$10.04M`, `8.44%`):** mainly the southern edge strip
  of `M5` (`5-3`, `5-6`, `5-6-2`, `5-6-3`, `5-6-3-1`, `5-15` where `M5` meets
  `M2`'s top `P/O 5-*` band) plus a few shorefront lots on `M12/13/14/16/18`
  and rural `M8` sub-lots not yet individually audited past `audit_8.png`.
- **41 tiny (`~0.001 ac`) WGS84 subtraction pinholes** remain on `10-16` (38)
  and `10-19` (3) from `difference(g, uh)` running after the hole guard
  (`16` genuine enclave holes + `41` pinholes = `57` total; zero overlap).
- **Re-running `georeference.py`:** overwrites `M12`–`M17` with TIGER-hydro
  matching (which hits artificial Piper Pond centerlines); the `M4`+`M7`
  shoreline-locked poses are saved in `data/abbot/work/georef.json`.

## Repro

```bash
cd src/me_abbot
python3 parse_tax_roll.py
python3 calibrate.py
python3 vectorize.py --dbg
python3 ocr_labels.py
python3 build_topology.py
python3 validate.py
python3 load_db.py
```
