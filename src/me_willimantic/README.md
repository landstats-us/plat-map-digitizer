# Willimantic, Maine — Tax-Map Digitizer

Digitizes all **27 tax map sheets** (1990 James W. Sewall Company base, 300 dpi
`10800×7200` 1-bit CCITT scans: Maps `1`–`18` rural `3×6` grid at `1" = 400'`,
Maps `19`–`27` Sebec Lake shoreline and crossroads detail insets at `1" = 200'`)
for the **Town of Willimantic** (Piscataquis County, FIPS `23021`, cousub
`2302185710`), reconciles them against the **2026 Valuation Book**
(`ValuationBook.PDF`, dated `10-05-2026`), builds a zero-overlap shared-arc
planar topology, and loads `acquire.willimantic_me`.

## Sources

- **Official town website:** <https://www.willimanticme.com/> (does not host tax maps)
- **Maine GeoLibrary Organized Towns FeatureServer:** 0 records for Willimantic
- **Tax maps (Hamlin Associates Inc., updated `10/1/2025`):**
  <http://hamlinassociatesinc.com/Willimantic/ListFilesvb.aspx>
  - `INDEX.pdf`, `INDEX 2.pdf` (`1" = 2000'`, plotted 90° CCW relative to sheets `1`–`27`)
  - Maps `1`–`18` (`1" = 400'`, `0.7500 px/ft`; `MAP 18 .pdf` is the 300 dpi sheet; duplicate 200 dpi `Map 18.pdf` was saved for comparison and excluded)
  - Maps `19`–`27` (`1" = 200'`, `1.5000 px/ft`; Sebec Lake shoreline `19`–`26` and Elliottsville Rd crossroads `27`; verified from title-block crops)
- **Valuation book (Hamlin Associates Inc., `10/5/2026`, 72 pp, Microsoft Access PDF):**
  <http://hamlinassociatesinc.com/Willimantic/Docs/ValuationBook.PDF>
  - **483 accounts** (`480` real-estate parcel accounts excl. utility `01-99` CMP `$1,227,500` and personal-property `28-01` DirecTV / `28-02` Dish)
  - Reconciled grand totals against page 71: land `$62,239,601`, building `$34,869,340`, total `$97,108,941`, exempt `$4,693,490`, net `$92,415,451`, personal `$83,970` (tax `$520.61`), total tax `$573,496.21` vs `$573,496.20` (`$0.01` rounding)
- **Reference control (`graybase`):**
  - `public.scratch_me_cousub` (`cosbidfp = '2302185710'`, **`30,663.39 ac`** total)
  - `tiger_data.me_cousub` (`ALAND` `111,842,490 m²` = **`27,636.88 ac`**, `AWATER` `12,247,722 m²` = **`3,026.48 ac`**)
  - `tiger_data.me_edges` (`168` roads, `295` hydro, `8` rail edges)
  - `tiger_data.me_faces` (`lwflag = 'P'`, `123` water polygons)

## Pipeline

1. **`parse_tax_roll.py`:** Parses `ValuationBook.PDF` into `data/willimantic/work/tax_roll_2026.json` and reconciles all 8 page-71 grand totals.
2. **`calibrate.py`:** Detects the active map face above the legend strip and measures bottom-legend Grid North arrows (`+9.73°`–`+12.56°` CW; `M23` has a `~+2°` scan tilt confirmed in `m23_title.png`).
3. **`vectorize.py`:** Orientation-invariant (`cv2.minAreaRect`) thin-stroke detection (`max_avg_w = 9.5`, `max_short = 18.0` on detail sheets to retain CAD `80×10 px` Sebec Lake shoreline dashes), mutual-facing collinear/curve dash bridging, `close_k = 21` on detail sheets, and auto-closing the unframed rural sheet-cut rectangle (`frame_ink` excluding corner L-crop marks).
4. **`georeference.py`:** Fixed-scale rigid chamfer matching against TIGER boundary + roads + hydro + rail in `EPSG:26919`, rigid `6×3` grid locking for sparse timber sheets (`2, 5, 17, 18`), and 2:1 Sewall cutout + TIGER locking for detail sheets `22`–`26` (`med_sew = 0.00–8.60 m`).
5. **`ocr_labels.py`:** Local `glm-ocr` (`<= 4` workers) with `P/O` / `P/0` normalization and 90° retry.
6. **`build_topology.py`:** Priority merge (`19`–`27` over `1`–`18`), explicit multi-lot expansions (`MULTI_LOT_EXPANSIONS` for combined keys like `19-35-36-37`, `22-15-23`, `20-30-31`), `src/me_willimantic/label_overrides.json` verified overrides/drops, `1.5 m/px` Voronoi (`d_max = 4.0 m`) shared-arc builder, interior-hole sliver guard **before** the strict post-WGS84 `difference()` zero-overlap guard.
7. **`validate.py`:** Validates geometry validity, pairwise overlaps, TIGER containment, roll linkage, and area ratios; writes `qa/willimantic/validation_report.json` and `qa/willimantic/final_parcels_vs_tiger.png`.
8. **`load_db.py`:** Loads `acquire.willimantic_me` (`id integer primary key`, GiST + attribute indexes).

## Known caveats / follow-up

- **Account linkage is partial** — a full sheet-by-sheet visual audit of the remaining unlinked `M1, M4, M7, M8, M19–M27` polygons (especially road-frontage slivers, mis-OCR'd small waterfront lots, and split back/front road halves) is needed to raise account linkage from `~64%` toward `95%`.
- **Un-framed timber corridor between `M11`/`M14` and `M12`/`M15`:** Part of `M1-4` (`20,188.8 ac`, Penobscot Forest LLC) sits outside the drawn internal lines of `M11`/`M12`/`M14`/`M15` (so `M1-4` calcacres is slightly under `taxacres`).
- **Rural merged blocks:** `M4:3` (`4-42-2`, `337 ac`) and `M4:65` (`4-18-16`, `225 ac`) still merge adjacent rural lots where dashed private road / brook dividers stayed open; `M15:2` (`15-1`, `1,313 ac` vs `506.7 ac`) merges `15-1` with neighboring `P/O 1-4` on `M15`.
- **Unclosed islands/peninsulas:** `M24-16` (`131.3 ac`, `$810k`), `M24-17` (Jordan Island), `M24-18` (Shack Island), `M26-15` (Birch Island), and `M26-17` (Narrows Island) remain open along faint `dash-dot-dot` shorelines and need manual `SEAM_CLOSURES`.

## Repro

```bash
cd src/me_willimantic
python3 parse_tax_roll.py
python3 calibrate.py
python3 vectorize.py --dbg
python3 georeference.py
python3 ocr_labels.py
python3 build_topology.py
python3 validate.py
python3 load_db.py
```
