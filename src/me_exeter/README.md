# Exeter, Maine — Tax-Map Digitizer

Digitizes the 13 **Plisga & Day CAD vector** tax-map PDFs (`Exeter Map 1 2026.pdf`–`Exeter Map 13 2026.pdf`)
for the **Town of Exeter** (Penobscot County, FIPS `23019`, cousub `2301924110`),
reconciles them against the **2026 Real Estate Tax Commitment Book**, loads
`acquire.exeter_me`, and runs through the `acquire` pipeline via
`ME_EXETER_23019`.

## Sources

- **Tax maps (13 CAD vector sheets + Index):**
  <https://www.townofexetermaine.com/services/documents/index.php#outer-89sub-90>
  (served from `https://webgen1files1.revize.com/exeterme/tax%20maps/`)
  - Sheets `M01`–`M12` (`1"=500'`, 36″×24″ / 2,592×1,728 pt)
  - Exeter Corners village inset `M13` (`1"=200'`)
  - Index map `Exeter_Map_Index_2026.pdf` (`1"=2000'`)
  - Born-digital `ODA PDF Export v23.12.1.0`, revised January 2026 (`STATE PLANE EAST ZONE`)
- **Commitment book (2026 Real Estate Tax Commitment Book):**
  <https://webgen1files1.revize.com/exeterme/2026%20Tax%20Commitment%20Book.pdf>
  - 152 pp, mil rate `16.8`, **850 accounts** (`850` unique, `846` with map/lot, `4` `no_ml`)
  - Reconciled to the cent (`0` page mismatches): land `$31,774,610`, building
    `$105,057,910`, exempt `$31,754,068`, total **`$105,078,452`**, tax
    **`$1,765,318.04`**
- **Reference boundary:** TIGER `tiger_data.me_cousub` (`2301924110`,
  `ALAND` 99,875,578 m² = 24,679.8 ac; `AWATER` 63,697 m²; total 24,695.35 ac),
  `tiger_data.me_edges` (281 roads), and `tiger_data.me_faces` (2 water bodies).

## PDF structure & calibration

The PDFs contain layered Plisga & Day CAD linework (`PARCEL`, `PARCELS`, `BOUND`,
`MATCH`, `ROW`, `TAXSTRM`, `DISCONT`, `EASEMENT`, `0`, and `UPDATE*` layers from
1990 through 2026) and embedded `ArialMT` lot numbers (850 at `12.6 pt`, 3 at
`10.6 pt`, plus occasional `10.1 pt` labels such as `31.1` and `23-3`).

1. **Index → TIGER (`calibrate.py`):** Fits `Exeter_Map_Index_2026.pdf`
   `BOUND` + `ROAD` layers to TIGER `2301924110` (`scale = 8.49438 m/pt`,
   `ratio = 1.0033` vs nominal `1"=2000'`, `theta = 11.045°`, median road error
   `14.3 m`).
2. **`M01`–`M12` → Index:** Locks each sheet's `MATCH` + `BOUND` lines onto its
   Index `TAXMAPSHEET` footprint (`ratio = 0.9995–1.0095`, median edge error
   `2.9–12.7 m`).
3. **`M13` → `M08` exact corner lock:** `M13` is pinned directly to `M08`'s
   Cider Hill Rd / Exeter Rd SW ROW corner at exact `200/500 = 0.4000×` scale
   (`SW err = 0.00 m`, `NW err = 0.17 m`, `E_start err = 0.97 m`).
4. **Raster-assisted CAD extraction (`extract_sheet.py`):** Pure vector
   `polygonize` fails on hairline CAD gaps/dashes/overshoots (0–32 faces/sheet).
   Rasterizing boundary layers at `2 px/pt` (`5,184 × 3,456 px`) with `3×3`
   morphological closing and `G.clean_polygonal` lifted first-pass extraction to
   **721 / 840** roll lots (`85.8%`).

## Per-sheet digitization summary

Each sheet has a standalone verification script in
`src/me_exeter/sheet_fixes/<S>.py` visually verified against `qa/exeter/<S>_verified.png`
and zoomed PDF crops (`0` invalid, `0` internal overlaps on every sheet). Merged
counts below reflect `clip_merge.py` output (`M13` prioritized before `M01`–`M12`;
cross-sheet `p/o` partials dissolved into MultiPolygons):

| Sheet | Scale (m/pt) | Ratio | Match err (m) | Merged parcels | Area (ac) | Labeled | Primary roll linked | Accounts linked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M01` | 2.1250 | 1.0007 | 2.9 | 70 | 1,891.8 | 70 | 69 | 74 |
| `M02` | 2.1224 | 0.9995 | 12.7 | 60 | 2,004.6 | 60 | 60 | 65 |
| `M03` | 2.1235 | 1.0000 | 8.6 | 91 | 2,514.4 | 91 | 91 | 93 |
| `M04` | 2.1241 | 1.0003 | 11.5 | 67 | 2,393.4 | 67 | 67 | 71 |
| `M05` | 2.1239 | 1.0002 | 2.9 | 99 | 2,563.0 | 99 | 98 | 99 |
| `M06` | 2.1237 | 1.0000 | 8.6 | 116 | 2,229.9 | 113 | 107 | 110 |
| `M07` | 2.1437 | 1.0095 | 2.9 | 64 | 2,265.3 | 64 | 64 | 65 |
| `M08` | 2.1242 | 1.0003 | 5.7 | 65 | 1,987.9 | 62 | 61 | 64 |
| `M09` | 2.1417 | 1.0085 | 2.9 | 69 | 2,397.4 | 69 | 67 | 68 |
| `M10` | 2.1235 | 1.0000 | 5.7 | 19 | 988.0 | 19 | 19 | 19 |
| `M11` | 2.1247 | 1.0005 | 8.6 | 44 | 998.9 | 44 | 43 | 43 |
| `M12` | 2.1290 | 1.0026 | 8.6 | 40 | 1,520.2 | 40 | 40 | 41 |
| `M13` | 0.8497 | 1.0000 | 0.5 | 32 | 68.8 | 32 | 32 | 33 |
| **Total** | — | — | **0.5–12.7** | **836** | **23,823.5** | **830 (99.3%)** | **818** | **845** |

## Final validation (`validate.py` → `output/exeter/validation_report.json`)

- **Parcels:** 836 (`Invalid/empty: 0`)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`, post-rounding WGS84 subtraction pass)
- **Interior holes:** **4** total, **0 unoccupied** (all 4 are real occupied parcel cutouts: `11-11-3` in `11-11-2`, `9-38-1` in `9-38`, `9-37` in `12-13`, `9-3-1` in `12-15-1`; see `qa/exeter/holes_qa.png`)
- **Containment (TIGER Exeter):** **99.7874%**
- **Total digitized area:** **23,823.52 ac / 24,679.79 ac ALAND** (**96.53%**; **96.47%** of 24,695.35 ac town; roads and streams excluded)
- **With lot label:** 830 / 836 (99.3%)
- **With taxacres:** 818 / 836 (97.8%)
- **2026 commitment linkage:** 818 / 836 parcels, **843 / 846** map/lot accounts
  (`+ 2` recovered `no_ml` = **845 accounts**), **`$100,947,792 / $105,078,452`
  (96.07% total; 99.92% excluding `$4,048,000` in town-wide CMP/Emera utility lines)**
- **Roll parsing completeness:** 850/850 accounts reconciled to the cent (`0` page mismatches, `0` missing city/state/ZIP)
- **Geodesic `calcacres / taxacres` (`n = 818`):** median **`0.968`**, p10
  `0.825`, p90 `1.140`, **91.1% within ±25%**

## 2026-12-27 update check & QA fixes

- **Remote freshness verified:** All 15 local PDFs (`Exeter_Map_Index_2026.pdf`, `Exeter_Map_1..13_2026.pdf`, `2026_Tax_Commitment_Book.pdf`) matched the official town website (`townofexetermaine.com/services/documents/index.php`) byte-for-byte in size and SHA-256; no 2027 maps or commitment book exist (`404`). Map PDFs were last modified `2026-04-08` (internal `creationDate` `2026-02-27`), and the 2026 Commitment Book was last modified `2026-09-25` (`creationDate` `2026-09-25`). Checked Maine portals (`maineassessment.com`, `hamlinassociatesinc.com`, `nmgis.com`, `jeodonnell.com`, `wemapit.com`, Maine GeoLibrary / ArcGIS Hub) with no newer Exeter parcel data.
- **ZIP+4 line-wrap fix (`parse_tax_roll.py`):** Merged 4-digit ZIP+4 suffixes following a trailing hyphen across lines (`PHIPPSBURG ME 04562-` + `4023`), fixing account `88` (`9-9-1`, `MABBETT, MARY ANN`, `15 SUNNY VIEW LN`, `PHIPPSBURG ME 04562-4023`, situs `EXETER ROAD`).
- **M09 interior-hole sliver guard (`sheet_fixes/M09.py`):** Stripped unoccupied pinch holes `< 500 m²` left by creek bridging along meandering `TAXSTRM` bends, removing all 16 spurious holes (`9-8`: 6, `9-21-1`: 5, `9-20`: 4, `9-12`: 1; `+0.34 ac`).
- **Validation & PathPatch QA (`validate.py`, `clip_merge.py`):** Upgraded `qa/exeter/georef_overview.png` to hole-aware `matplotlib.patches.PathPatch`, added `qa/exeter/holes_qa.png`, and added `output/exeter/validation_report.json` with interior-hole occupancy and `ALAND` coverage metrics. Reloaded `acquire.exeter_me` (`836` rows, `id integer primary key`).

## Key decisions & remaining gaps

- **Cross-sheet matchline dissolves:** `M01` `p/o 4-8`, `M02` `p/o 5-2-1` and
  `p/o 5-2` (geometrically continuing `M05` lot `2-A`, fixing `5-2` to `4.72/5.0 ac`
  and `5-2-A` to `40.70/47.0 ac`), `M03` `p/o 6-57`, `M05` `M04:42` (`519.4/518.0 ac`),
  `M06` `p/o 9-16`, `p/o 9-39`, `p/o 3-5-2`, `p/o 3-7`, `M08` `p/o 5-55`,
  `M09` `p/o 5-30`, and `M11` `p/o 8-3`, `p/o 8-25`, `p/o 12-14` (`497.1/523.0 ac`).
- **Roll-coding & `situs_addr` recoveries (`EXTRA_ACCT_LINKS` in `clip_merge.py`):**
  - `acct 732` (Ogden, `$329,550`, `situs '33 EATON ROAD 003-019-002+'`) → `3-19-2` (`7.59/8.0 ac`)
  - `acct 607` (Merritt, `$193,880`, `situs '27 AVENUE EXTENSION 06-001'`) → `6-1` (`49.07/51.2 ac`)
  - `acct 662` (Eastman, `$136,160`, mis-coded `003-032-001`) → `3-32` (`79.73/74.41 ac`)
- **Undivided same-deed / same-owner parent links (`EXTRA_PARENT_LINKS`):**
  `1-12-1 → 1-14`, `1-18-5 → 1-18-2`, `1-34 → 1-33`, `2-6-4 → 2-6`,
  `2-7-4 → 2-7-3`, `6-43-1 → 6-43`, `7-28-3 → 7-28`, and `8-17-4 → 8-17`, plus
  all 15 `-ON` improvement-on-land sub-accounts linked automatically by `by_parent`.
- **3 unlinked map/lot accounts (`$82,660`, 0.08% of roll value) + 2 utilities (`$4,048,000`):**
  1. `11-5-1` (acct `833`, `3.0 ac`, `$7,340`) — unplotted out-conveyance likely carved from `11-5`
  2. `6-30-4` (acct `1015`, `17.0 ac`, `$41,740`) — no `30-4` label on 2026 Map 6 (`#108` carries `P/O 30-1` red hook)
  3. `2-20-2` (acct `1101`, `12.3 ac`, `$33,580`) — conveyed `2026-03-27`, after the Jan 2026 map revision
  4. `CMP` (acct `123`, `$233,150`) & `Emera Maine` (acct `17`, `$3,814,850`) — town-wide transmission lines (`no_ml`)

## Repro

```bash
cd src/me_exeter
python3 parse_tax_roll.py       # parse & reconcile 2026 Commitment Book
python3 calibrate.py            # fit Index -> TIGER and M01..M12 -> Index
python3 extract_sheet.py --all  # 2 px/pt rasterized CAD extraction
for f in sheet_fixes/*.py; do python3 "$f"; done
python3 clip_merge.py           # stitch M13 then M01..M12, roll rollup, GeoJSONL
python3 validate.py             # independent geometry & roll validation
python3 load_db.py              # load acquire.exeter_me

# Run through the acquire Ray pipeline:
cd ../../../acquire
python runner.py --url 'exeter://23019/exeter_me' --handler_name ME_EXETER_23019 --geoid 23019 --tail
```
