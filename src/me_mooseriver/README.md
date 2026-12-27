# Moose River, Maine (`me_mooseriver`)

**Status: `PARTIAL` — NOT loaded into `acquire.mooseriver_me`.**

Moose River (Somerset County, `county_geoid=23025`, `cosbidfp=2302547140`, TIGER area `25,937.72 ac`) has an intact **2026 Valuation Book** (`249` accounts, exact `$0` match on all 5 valuation totals) on Hamlin Associates Inc., but **both hosted tax map PDFs are corrupted/truncated mid-stream on Hamlin's IIS server**.

## Sources Checked
- **Tax maps portal**: <http://hamlinassociatesinc.com/MooseRiver/ListFilesvb.aspx> (directory `/MooseRiver/Maps/`, `Last-Modified: 2025-10-01T17:09:38Z`)
  - `Mooseriver Map 1.PDF` (`2,563,204` bytes — matches IIS directory listing & HTTP `Content-Length`)
  - `Mooseriver Map 2.PDF` (`1,073,720` bytes — matches IIS directory listing & HTTP `Content-Length`)
  - Both are `%PDF-1.3` single-object `CCITTFaxDecode` (`K=-1`) streams missing `endstream`, `2 0 obj` (Width), `3 0 obj` (Height), `4 0 obj` (Length), `xref`, `trailer`, `%%EOF`, and `EOFB`.
- **2026 Valuation Book (COMPLETE)**: <http://hamlinassociatesinc.com/MooseRiver/Docs/ValuationBook.PDF> (31 pp., dated `08-19-2026`, `356,116` bytes)
  - `249` accounts: `212` Map 1, `25` Map 2, `12` Map 3 (personal property)
  - `236 / 237` real-estate accounts have parsed acreage (`25,861.88 ac` total)
  - Exact `$0` diff vs. p. 30 Grand Totals on land (`$10,898,560`), buildings (`$28,046,750`), total (`$38,945,310`), exempt (`$4,736,840`), net (`$34,208,470`); tax `+$0.33` rounding (`$636,015.82` vs. `$636,015.49`).
- **Alternate sources checked (none yielded usable maps)**:
  - `www.mooserivermaine.org`, `mooseriverme.org`, `mooseriver.maine.gov` — none resolve.
  - `http://hamlinassociates.net/MooseRiver/ListFilesvb.html` — stale mirror pointing to 4,638-byte HTML error pages at `/Maps/Mooseriver Map *.PDF`.
  - Maine GeoLibrary `Maine_Parcels_Organized_Towns/FeatureServer/10` — `count=0` (not in Somerset County town list).
  - KVCOG `services7.arcgis.com/8reqIUumvYktzomD` — 0 Moose River services.
  - ArcGIS Online search — 0 Moose River parcel FeatureServers.
  - Internet Archive Wayback Machine — `"Internet Archive: Temporarily Offline"` at time of check.
  - Maine Forest Service `tree_growth/docs/moose_river.pdf` — HTTP 403 CloudFront.

## Partial CCITT Recovery (`decode_truncated_ccitt.py`)
Wrapping the raw PDF `CCITTFaxDecode` stream in a minimal classic TIFF header (`Compression=4`, `Photometric=0`) allowed `libtiff Fax4Decode` to recover the exact scan widths and every intact row prior to byte EOF:
- **Map 1** (`map1_partial_21600x13511.png`, preview `qa/mooseriver/map1_partial_preview.png`): `21,600 × 13,511 px` (`36" × 22.5"` @ `600 dpi`, `1" = 300 ft`). Shows northern `Main St` (700s), `Tamarack Ln`, `Sky Lodge Dr`, northern `Sandy Stream Rd`, and the northern edge of the Golf Course. Slices straight through lots at `y = 13,510` and misses `600s Main St` (28 accts), `Pleasant St` (48), `Old Mill Ln` (11), `Heald Stream Rd` (13), `Talpey Rd` (10), `Buckhorn Rd` (5), `Shingle St`, `Colby Ln`, `Giroux St`, and `Moose River Rd` (~85% of Map 1 accounts).
- **Map 2** (`map2_partial_14400x10171.png`, preview `qa/mooseriver/map2_partial_preview.png`): `14,400 × 10,171 px` (`24" × 17.0"` @ `600 dpi`, likely truncated from `24" × 36"`). Shows only the northern strip along `Heald Pond Rd` / `Dennistown` / `Old Canada Rd` (lots `5`, `10`, `12`, `13`, `15`, `19`, `20`, `27`, `939`, `940`). Slices straight through lots at `y = 10,170` and misses Weyerhaeuser (`02-110`, `$3.34M`), E.J. Carrier (`02-201`), Christian Camps (`02-200`), Daymond Rd (`02-100`), Supply Rd (`02-105`), and Town Public Lots (`02-500`).

Because the recovered scans miss the vast majority of the town's parcels and cut mid-parcel, `acquire.mooseriver_me` was intentionally **not** loaded.

## Follow-up Options
1. Contact Hamlin Associates Inc. (Parkman, ME) or the Town of Moose River office (`705 Main Street, Moose River, ME 04945`, `(207) 668-4019`) to request intact re-uploads of `Mooseriver Map 1.PDF` and `Mooseriver Map 2.PDF` (and confirm whether a separate full-town rural sheet exists).
2. Re-check Internet Archive Wayback Machine once back online for pre-2025 captures of `hamlinassociatesinc.com/MooseRiver/Maps/` or `hamlinassociates.net/Maps/`.

## Repro
```bash
cd src/me_mooseriver
python3 parse_tax_roll.py
python3 decode_truncated_ccitt.py
```
