# Town of Monson, Maine — Parcel Digitization & Tax-Roll Linkage

- **Municipality:** Monson town, Piscataquis County, Maine (`county_geoid=23021`, `cosbidfp=2302146580`)
- **Official website:** https://www.monsonmaine.org/
- **Assessing & tax maps page:** https://www.monsonmaine.org/assessing (PDF index + Maps 1–29, 2022–2025 RE & PP commitment books)
- **ArcGIS Parcel Viewer (Experience Builder):** https://experience.arcgis.com/experience/a097565bb82b4fe8b27b108c24dfc5f0 (WebMap `b2b698ed72524f81bdf4081ae45edb87`)
- **Authoritative Vector Source:** `https://services6.arcgis.com/hMnIyCeAplgVPOoe/arcgis/rest/services/Parcels2024/FeatureServer/1` (native `EPSG:26847`, 1,126 polygon features, public, owner `tomm_maps`, last modified Jan 2025)
- **2025 Real Estate Tax Commitment Book:** https://www.monsonmaine.org/s/2025-RE-Commitment-Alpha.pdf (180 pages, dated 08/15/2025, mil rate `25.120`)
- **TIGER town boundary:** `public.scratch_me_cousub` (`cosbidfp = '2302146580'`, `31,425.50 ac` geodesic / `31,401.55 ac` UTM)
- **Output DB table:** `acquire.monson_me` (`id integer primary key`, `EPSG:4326` MultiPolygon)

## Pipeline

Run from `src/me_monson/`:

```bash
python3 parse_tax_roll.py   # Parse 2025 RE commitment book; verify exact $ reconciliation
python3 clip_merge.py       # Clean official GIS parcels, enforce 0 overlaps + hole guard, join roll
python3 validate.py         # Validate geometry/overlaps/holes/linkage, render QA PNG & JSON report
python3 load_db.py          # Load acquire.monson_me (id integer primary key)
```

## Cleaning & Topology Rules

1. Dropped non-parcel `Water` (`20`), `ROW` (`4`), and unattributed `Road` (`4`) polygons; retained attributed `Road` `OID 2862` (`004-004`, acct `82`, Weyerhaeuser Co., Parrot Siding Rd), `Cemetery` (`3`), `Island` (`6`), and `Unknown` (`1`) polygons.
2. Repaired invalid nested-shell MultiPolygon `OID 2579` (`008-038`) via `shapely.make_valid` (rather than `buffer(0)`), turning the erroneous `9.09 ac` third shell into a proper interior hole matching parcel `012-001` (`OID 393`, `BENNETT, AARON J`).
3. Normalized 3/4-segment map-lot codes (stripping leading zeros and trailing `-000` sub-segments) and attached all 16 TRIO secondary building-on-leased-land accounts (`-099` / `-098` / `-097`, e.g., `015-006-000-099` -> `15-6`) to their parent parcels in `secondary_accounts` JSONB. Kept 2-segment `021-097` as its own lot and kept CMP utility account `001-099` (`$3,304,800`) unlinked.
4. Resolved `30` minor boundary sliver overlaps (`819.1 m²`) in EPSG:26919 and `14` post-quantization WGS84 rounding overlaps (`<= 1 m²`) by subtracting intersections from the larger-area polygon; wrote GeoJSONL at 8-decimal precision (`~1 mm`).
5. Absorbed `15` microscopic interior-hole slivers (`<= 25 m²`) into the adjacent parcel with the longest shared boundary; left all `18` real waterbody/pond interior gaps (`> 25 m²`) open.
6. Linked the 2025 Real Estate Commitment Book by `canonical_key` and retained 2024 GIS metadata (`owner`, `mailing_addr`, `situs_addr`, `taxacres`, `deed_ref`) for exempt/unmatched GIS-only parcels.

## Validation Summary

| Metric | Value |
| --- | --- |
| Parcels (`acquire.monson_me`) | `1,098` (`0` duplicate `parcelid`) |
| Invalid / empty | `0` |
| Overlaps (`> 1 m²`) | `0` (`max = 0.00 m²`) |
| Interior holes | `<= 25 m²` = `70` (max `0.225 m²`, `0` holes `> 1 m²`, WGS84 quantization artifacts); `> 25 m²` = `18` (ponds/waterbodies; largest `351.43 ac` Monson Pond) |
| Total polygon area | `29,596.79 ac` / `31,425.50 ac` TIGER town (`94.18%`; open interiors are Lake Hebron, Monson Pond, Spectacle Pond, smaller ponds, and road ROWs) |
| TIGER containment | `99.9885%` |
| With lot label | `1,098 / 1,098` (`100.0%`) |
| With taxacres | `1,084 / 1,098` (`98.7%`) |
| Match breakdown | `exact=1,041`, `gis_only_exempt=47`, `gis_only_unattributed=6`, `gis_only_unmatched=4` |
| 2025 commitment reconciliation | Exact penny match (`$43,482,720` land + `$40,751,723` building - `$3,927,680` exempt = `$80,306,763` assessment, `$2,017,305.94` tax at `25.120` mills) |
| Distinct lots linked | `1,041 / 1,047` (`99.43%`) |
| Accounts linked | `1,057 / 1,063` non-utility (`99.44%`); `1,057 / 1,064` total (`99.34%`) |
| Parcel value linked | `$76,840,083 / $77,001,963` non-utility (`99.79%`); `$76,840,083 / $80,306,763` total (`95.68%`; `$3.30M` is CMP utility `001-099`) |
| Area ratio (`calc / taxacres`) | `n=1,084`, median `1.004`, p10 `0.831`, p90 `1.250`, within ±10%: `60.5%`, within ±25%: `86.7%` |

## Caveats / Follow-up

- **7 unlinked 2025 commitment-book accounts (`$3.47M` total):**
  - 1 utility transmission/distribution account: `acct 194` `001-099` (`$3,304,800`, Central Maine Power Co., no polygon).
  - 6 post-2024 splits / new sub-lots not yet drawn in the Jan 2025 GIS snapshot (`$161,880` combined): `acct 1162` `025-003-001-001` (`0.07 ac`, `$380`), `acct 1192` `010-001-008-1` (`0.50 ac`, `$3,300`), `acct 1191` `010-001-008` (`0.48 ac`, `$3,300`), `acct 1152` `018-007-001-000` (`0.32 ac`, `$6,600`), `acct 1210` `011-009-001` (`4.00 ac`, `$19,800`), `acct 1211` `008-028-001` (`5.54 ac`, `$128,500`).
- **4 `gis_only_unmatched` polygons:** `4-4` (`35.49 ac`, Weyerhaeuser Co. haul-road tract, `acct 82`, `Acreage=0` in GIS), `13-2` (`162.34 ac`, `DELANO, L L`, `acct 436`, `$20,700` in 2024 GIS but absent from 2025 book), and two unattributed polygons (`8-54-1` `1.48 ac`, `11-21-1` `8.38 ac`).
- **GIS water naming typo noted:** Raw `Water` polygon `OID 2809` is erroneously named `Presumpscot River` in the town's FeatureServer (dropped along with the other 19 `Water` polygons).
- **QA artifacts:** `qa/monson/final_parcels_vs_tiger.png`, `qa/monson/validation_report.json`.
