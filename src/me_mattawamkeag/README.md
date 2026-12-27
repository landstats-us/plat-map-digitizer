# Mattawamkeag, Maine (`me_mattawamkeag`)

Digitizer for the **Town of Mattawamkeag, Maine** (Penobscot County, FIPS
`23019`, cousub `2301944270`, TIGER `ALAND` `97,722,792 m²` = `24,147.83 ac`,
`AWATER` `792,891 m²` = `195.93 ac`), reconciling all 27 **John E. O'Donnell &
Associates** tax-map sheets (`MAP 1.pdf`–`MAP 27.pdf`, 1981 base updated
`7/30/2026`, hosted by Hamlin Associates Inc.) against the **2026 Valuation
Book** (`ValuationBook.PDF`, dated `08-04-2026`), and loading
`acquire.mattawamkeag_me`.

## Sources

- **Website / Assessing Portal:** <http://hamlinassociatesinc.com/Mattawamkeag/>
- **Tax Maps (`ListFilesvb.aspx`, 30 PDFs, 300.00 dpi isotropic 1-bit CCITT, `9000 × ~7240 px`):**
  <http://hamlinassociatesinc.com/Mattawamkeag/ListFilesvb.aspx>
  - `COVER PAGE.pdf`, `COVER PAGE 2.pdf`, `INDEX.pdf`
  - `MAP 1.pdf`–`MAP 17.pdf`: Urban sheets `U-1`–`U-17` (`1" = 100'`, `3.00 px/ft`)
  - `MAP 18.pdf`–`MAP 27.pdf`: Rural sheets `R-1`–`R-10` (`1" = 500'`, `0.60 px/ft`)
- **Valuation Book (`Docs/ValuationBook.PDF`, 79 pp, `08-04-2026`):**
  <http://hamlinassociatesinc.com/Mattawamkeag/Docs/ValuationBook.PDF>
  - 690 total accounts (18 personal-property-only on map `27`, 7 utility/blank map-`27` accounts, **661–665** real-estate accounts on maps `1`–`26`)
  - **Exact `$0` reconciliation vs Page 79 Grand Totals:**
    - Land: `$46,318,857` (diff `+0`)
    - Building: `$33,047,430` (diff `+0`)
    - Total: `$79,366,287` (diff `+0`)
    - Exempt: `$12,480,280` (diff `+0`)
    - Net: `$66,886,007` (diff `+0`)
    - Personal Property: `$490,260` (diff `+0`)
    - Grand Total All Taxes: `$1,094,865.14` vs `$1,094,864.42` (diff `+$0.72` rounding)
- **Reference Control (`tiger_data` on `graybase`):**
  - `tiger_data.me_cousub` (`countyfp='019'`, `cousubfp='44270'`)
  - `tiger_data.me_edges` (`400` edges: `292` roads, `35` rail, `73` hydro)

## Key mapping quirks & pipeline notes

1. **Valuation Book map numbering vs physical PDF sheets:**
   - `MAP 1`–`MAP 24` match tax-roll maps `1`–`24` directly.
   - `MAP 26` (`R-9`) holds almost all of tax-roll **map `25`** (US Route 2 corridor; `25-1`..`25-20`), while `MAP 25` (`R-8`) holds the western portion of **`25-13`** (Prentiss & Carlisle, `2,573 ac`).
   - `MAP 27` (`R-10`) holds tax-roll **map `26`** (`26-2` Lakeville Shores `633.0 ac`, `26-3` Penobscot Forest `63.7 ac`) plus the NE portion of **`21-1`** (Penobscot Forest LLC, `8,503.2 ac`).
   - Tax-roll **map `27`** is reassigned to utility & personal-property accounts (Versant Power, Eastern Maine Electric, AmeriGas, etc.).
2. **Letter-to-numeric sub-lot normalization (`_alpha_to_num`):** O'Donnell sheets label sub-lots `13A`, `4E`, `4H-2`, `6D`, while Hamlin's Valuation Book keys them numerically (`A=1`..`J=10`: `13-1`, `4-5`, `4-8-2`, `6-4`). Adding this immediately boosted exact matches from 500 to 569.
3. **North-arrow orientation:** All 27 O'Donnell sheets have stamped north arrows (`~25,400 px`, `aspect ~8.5` after `9×9` closing), ranging from **`-18.99°` (`U-6`) and `-8.35°` (`U-4`)** to **`+21.34°` (`U-13`)**. Fixed-scale chamfer georeferencing in `EPSG:26919` + visual village/river alignment locked outer rural sheets (`R-3`, `R-4`, `R-10` `med_bdy = 2.39 m`; `R-7` `3.42 m`).
4. **OCR + rural seam closures:** Local `glm-ocr` (`<= 4` workers) extracted lot labels and printed acreages; `SEAM_CLOSURES` in `vectorize.py` closed dashed `M.L.` and town-border gaps on rural sheets `18`, `20`, `21`, `23`, `24`, `25`, `26`, `27`. `src/me_mattawamkeag/label_overrides.json` holds visually verified giant-block assignments, cross-sheet `map_override`s, and spurious strip drops.
5. **Zero-overlap + interior-hole sliver guard:** `clip_merge.py` enforces strict disjoint placement (urban `U-1`–`U-17` over rural `R-1`–`R-10`, labeled-first, smallest-first), dissolves multi-part/cross-sheet parcels, removes empty sliver holes both pre- and post-WGS84 (`775 + 2` holes dropped) without filling real enclaves, and clips strictly to TIGER 2024 Mattawamkeag.

## Final validation (`qa/mattawamkeag/validation_report.json`)

- **Parcels:** **750** (`dup_pids = 0`, `invalid = 0`, `empty = 0`, `holes = 63`, `verts = 17,006`)
- **Overlaps (> 1 m²):** **0** (`max = 0.00 m²`)
- **Total digitized area:** **19,340.70 ac / 24,147.83 ac `ALAND`** (**80.09%**)
- **Containment (TIGER Mattawamkeag):** **100.0000%**
- **With lot label:** 549 / 750 (**73.2%**)
- **With taxacres:** 501 / 750 (**66.8%**)
- **2026 Valuation Book linkage:**
  - **494 / 750** parcels linked (**65.9%**)
  - **494 / 661** real-estate accounts linked (**74.74%**, excl. personal-only & map-27 utilities)
  - **`$60,443,285 / $75,382,567`** (**80.18%**; ~**87%** excluding `0.0 ac` utility/transmission accounts `19-21-01-00` Terra Form Power `$3.81M` and `24-99-00-00` Maine Genlead `$1.13M`)
- **Geodesic `calcacres / taxacres` (`n = 500`):** median **`0.929`**, p10 `0.403`, p90 `1.554`, **56.4% within ±25%**
- **Database:** loaded into **`acquire.mattawamkeag_me`** (`id integer primary key`, `EPSG:4326` `MultiPolygon`, GiST + attribute indexes)

## Caveats / follow-up opportunities

- Inter-sheet margin gaps remain open in the rural interior (mainly belonging to `21-1` Penobscot Forest LLC, digitized `~6,613 ac` vs `8,503.2 ac` on roll, and the thin west edge of `25-13` Prentiss & Carlisle along Mattaseunk Stream).
- `20-3` (`234 ac`, Lakeville Shores LLC) is attached as a secondary account onto `20-1` (Mattawamkeag Wilderness Park, `1,100 ac`; combined `1,338.3 ac` vs `1,334.0 ac` on roll).
- Urban/rural small-lot OCR can be further audited in a follow-up pass (e.g. `19-1..19-26`, `22-27-*`, `17-6-*`, `4-3`, `1-2-2`, `10-11`, `12-14`, `13-1`) to push account linkage from ~75% toward 95%+.

## Repro

```bash
cd src/me_mattawamkeag
python3 parse_tax_roll.py
python3 calibrate.py
python3 vectorize.py --dbg
python3 georeference.py
python3 ocr_labels.py
python3 clip_merge.py
python3 validate.py
python3 load_db.py
```
