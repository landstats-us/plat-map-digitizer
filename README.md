# Maine Plat-Map Digitizer

Turns municipal **tax-map PDFs** for towns in Maine into **georeferenced parcel
geometries** (newline-delimited GeoJSON), anchored to the U.S. Census county
subdivision ("cousub") town boundary, and validated against the information
printed on the plats.

Each town is a self-contained digitizer under `src/me_<town>/`. They share a
common goal, output format, and a library of reusable techniques, but differ in
the *kind* of PDF they start from (scanned raster vs. born-digital vector) and in
how sheets are positioned without ground control.

---

## The towns

All towns are in Maine. Boundary reference is the Census 2024 TIGER cousub
(`tl_2024_23_cousub`).

| Town | Dir | County (cousubfp) | Status | Source | Parcels | PostGIS ac | Coverage / Notes |
|---|---|---|---|---|---:|---:|---|
| **Abbot** | [`me_abbot`](src/me_abbot/README.md) | Piscataquis (00100) | `DONE` | Scanned raster PDF | 988 | 20,663.2 | 868/948 RE accts (91.56%) |
| **Albion** | [`me_albion`](src/me_albion/README.md) | Kennebec (00590) | `DONE` | Vector PDF / GeoPDF | 1,659 | 22,509.0 | 1258/1396 (90.1%); Follow-up can close ~6 dashed seam gaps and dissolve ~P2 brook/road splits |
| **Alton** | [`me_alton`](src/me_alton/README.md) | Penobscot (01115) | `DONE` | Scanned raster PDF | 684 | 26,266.6 | 380/608 RE accts (62.5%); Pass-2 OCR can lift ~228 small roadside lots toward >90% |
| **Andover** | [`me_andover`](src/me_andover/README.md) | Oxford (01325) | `DONE` | Vector PDF / GeoPDF | 1,084 | 36,393.2 | 930/951 (97.79%) |
| **Ashland** | [`me_ashland`](src/me_ashland/README.md) | Aroostook (01710) | `DONE` | Scanned raster PDF | 1,641 | 48,137.3 | 957/1238 (77.3%); 0 invalid, 0 overlaps (0.0 m2); 2021 tax cards (no newer roll online); 79.6% ... |
| **Athens** | [`me_athens`](src/me_athens/README.md) | Somerset (01885) | `PARTIAL` | Scanned raster PDF | 1,562 | 25,052.8 | 638/961 non-utility accts (66.39%); Pass-2 OCR/split audit needed on 324 small/post-map waterfront lots |
| **Belmont** | [`me_belmont`](src/me_belmont/README.md) | Waldo (04125) | `DONE` | Raster+GeoPDF (300 dpi color) — ArcMap GeoPDF 2026 | 639 | 8,411.2 | 95.5% land (98.9% TIGER); 692/696 accts (99.43%), 99.87% val; 2 sliver holes removed |
| **Bradford** | [`me_bradford`](src/me_bradford/README.md) | Penobscot (06575) | `DONE` | Vector PDF / GeoPDF | 983 | 25,934.8 | 887/895 (99.11%) |
| **Brighton** | [`me_brighton`](src/me_brighton/README.md) | Somerset (07380) | `DONE` | Scanned raster PDF | 209 | 25,160.2 | 210/219 land accts (95.9%) |
| **Brownville** | [`me_brownville`](src/me_brownville/README.md) | Piscataquis (08325) | `DONE` | Vector PDF / GeoPDF | 1,314 | 27,433.6 | 1290/1292 accts (99.85%) |
| **Burnham** | [`me_burnham`](src/me_burnham/README.md) | Waldo (09270) | `PARTIAL` | Scanned raster PDF | 1,413 | 20,366.9 | 776/1154 accts (67.24%); Pass-2 audit needed on Maps 3-9, 12, 14, 18 (~3k ac open, 378 small/split acc... |
| **Byron** | [`me_byron`](src/me_byron/README.md) | Oxford (09550) | `PARTIAL` | Vector PDF / GeoPDF | 489 | 33,163.6 | 41/489 labeled (no roll online); Full-town geometry 98.6% area; sheets 2-7, 9-17 & commitment book offline |
| **Cambridge** | [`me_cambridge`](src/me_cambridge/README.md) | Somerset (09655) | `DONE` | Scanned raster PDF | 402 | 11,268.0 | 400/461 (86.77%) (87.2% val); 0 invalid, 0 overlaps >1 m2; 402/402 labeled; 61 unlinked accts ($6.36M) |
| **Canaan** | [`me_canaan`](src/me_canaan/README.md) | Somerset (09935) | `DONE` | Vector PDF / GeoPDF | 1,926 | 24,330.5 | 1507/1665 non-utility accts (90.51%) |
| **Caratunk** | [`me_caratunk`](src/me_caratunk/README.md) | Somerset (10495) | `DONE` | KMZ | 323 | 33,324.5 | 249/272 XLS accts (300/323 polys) |
| **Charleston** | [`me_charleston`](src/me_charleston/README.md) | Penobscot (12105) | `DONE` | Raster (1-bit Sewall 2026) — direct Gemini vision, 14 sheets | 886 | 25,360.3 | 99.8% unclipped TIGER, 99.45% E911 ≤15m; 2026 roll 923/926 (99.68%), 99.77% val; live `w_cov` 63.98 |
| **Chebeague Island** | [`me_chebeagueisland`](src/me_chebeagueisland/README.md) | Cumberland (12300) | `DONE` | Vector PDF / GeoPDF | 840 | 2,117.9 | 700/701 (99.86%) |
| **Chester** | [`me_chester`](src/me_chester/README.md) | Penobscot (12525) | `DONE` | Scanned raster PDF | 487 | 27,763.5 | 489/511 RE accts (95.69%) |
| **Cornish** | [`me_cornish`](src/me_cornish/README.md) | York (14485) | `DONE` | Raster (mixed 1-bit/RGB) — O'Donnell 2024 (direct Gemini vision, 15 sheets) | 1,026 | 13,203.5 | 93.0% ALAND (99.6% unclipped TIGER, 98.6% E911 ≤15m); 2026 roll 1,025/1,043 (98.27%), 99.29% val; live `w_cov` 65.80 |
| **Cornville** | [`me_cornville`](src/me_cornville/README.md) | Somerset (14555) | `DONE` | Scanned raster PDF | 1,121 | 23,179.9 | 857/1022 RE accts (83.86%) |
| **Eagle Lake** | [`me_eaglelake`](src/me_eaglelake/README.md) | Aroostook (19420) | `DONE` | KMZ | 920 | 23,616.2 | 891/920 owned (96.8%); 0 invalid, 0 overlaps >0.01 m2 in EPSG:26919; $77.49M total (2024 KMZ + 2021-... |
| **Edinburg** | [`me_edinburg`](src/me_edinburg/README.md) | Penobscot (22710) | `DONE` | Scanned raster PDF (Sewall 1976) + LandCard/BuildingCard CAMA | 152 | 21,984.8 | 159/159 land accts (100.0%), 98.3% E911 inside (100% ≤15m), avg_pts 114.5→29.1 (14.0/poly ex-`1-5`); 0 invalid, 0 ov >1m²; live `w_cov` **69.95** (+11.19) |
| **Embden** | [`me_embden`](src/me_embden/README.md) | Somerset (23410) | `DONE` | Vector PDF / GeoPDF | 1,614 | 24,920.3 | 1530/1534 accts (99.74%) |
| **Enfield** | [`me_enfield`](src/me_enfield/README.md) | Penobscot (23620) | `DONE` | ArcGIS FeatureServer | 1,427 | 17,313.5 | 1379/1385 (99.57%) |
| **Etna** | [`me_etna`](src/me_etna/README.md) | Penobscot (23865) | `DONE` | Vector (CAD) — Perry Land Surveying 2022 (`1"=400'`) | 790 | 15,071.4 | 94.8% ALAND (99.73% inside); 786/790 linked, 779 at 2026 roll, 99.72% non-util val |
| **Exeter** | [`me_exeter`](src/me_exeter/README.md) | Penobscot (24110) | `DONE` | Vector (CAD) — Plisga & Day 2026 (`1"=500'/200'`) | 836 | 23,823.5 | 96.5% ALAND (99.79% inside); 845/850 accts, 99.92% non-util val; 16 M09 holes removed |
| **Farmingdale** | [`me_farmingdale`](src/me_farmingdale/README.md) | Kennebec (24670) | `DONE` | Vector — April 2026 (33 sheets + Index) | 1,293 | 6,787.1 | 94.4% ALAND (100% inside); FY27 roll 1,025/1,454 accts (70.5%), 70.3% non-CMP val |
| **Frenchville** | [`me_frenchville`](src/me_frenchville/README.md) | Aroostook (26735) | `DONE` | Vector PDF / GeoPDF | 1,012 | 17,697.6 | 1007/1029 IDs (97.86%); 0 invalid, 0 overlaps >1 m2; $101.89M exact $0 diff; 346 ac outside TIGER gen... |
| **Garland** | [`me_garland`](src/me_garland/README.md) | Penobscot (27190) | `DONE` | Raster (300 dpi RGB) — LatLong Logic / Sewall 2025 (direct Gemini vision, 13 sheets) | 1,049 | 23,709.5 | 99.8% unclipped TIGER, 99.55% E911 ≤15m; 2025 roll 965/969 (99.59%; 99.98% non-util val); live `w_cov` 63.75 |
| **Grand Isle** | [`me_grandisle`](src/me_grandisle/README.md) | Aroostook (28590) | `DONE` | Vector PDF / GeoPDF | 616 | 22,000.2 | 519/616 map/lot (84.3%), 523 owners (84.9%), 437 deeds (70.9%); 0 invalid in PostGIS, 0 overlaps (0.0 m2); no online commitment book; 28/1 ve... |
| **Guilford** | [`me_guilford`](src/me_guilford/README.md) | Piscataquis (30095) | `DONE` | Scanned raster PDF | 1,703 | 20,318.7 | 809/1113 (72.69%) (73.3% val); 0 invalid, 0 overlaps >0.05 m2; 304 accts unlinked (M1-4, M11, M15, M18, M20)... |
| **Harmony** | [`me_harmony`](src/me_harmony/README.md) | Somerset (31355) | `DONE` | Scanned raster PDF | 869 | 20,706.6 | 858/1011 non-utility (84.87%) (88.0% val); 0 invalid, 0 overlaps >1 m2; 97.9% labeled; 16-12/16-13 inverted vs book; 153... |
| **Hartland** | [`me_hartland`](src/me_hartland/README.md) | Somerset (31740) | `DONE` | AutoCAD OCG vector master (Index) + 29 sheets (18 vec, 10 raster) — Oct. 2023 | 1,552 | 22,729.6 | 95.7% ALAND (99.0% E911 ≤15m); 0 invalid, 0 overlaps; 2027 roll 1,529/1,652 pri (1,634/1,652=98.9% w/ sec), 94.7% val; live `w_cov` 66.85 |
| **Haynesville** | [`me_haynesville`](src/me_haynesville/README.md) | Aroostook (32195) | `DONE` | Vector PDF / GeoPDF | 257 | 26,263.1 | 210/210 non-utility (100.0%) (100.0% val); 0 invalid, 0 overlaps (0.000 m2); exact penny match ($18.78M); IoU 0.9796 vs ... |
| **Jackman** | [`me_jackman`](src/me_jackman/README.md) | Somerset (35345) | `DONE` | Scanned raster PDF | 1,254 | 24,046.9 | 600/1007 (59.58%) (66.4% val); 0 invalid, 0 overlaps >1 m2; 407 unlinked accts (mostly dense M3-M6) + ~800 a... |
| **Kenduskeag** | [`me_kenduskeag`](src/me_kenduskeag/README.md) | Penobscot (36325) | `DONE` | Raster (300 dpi 1-bit) — Hamlin July 2026 | 707 | 10,292.8 | 96.0% ALAND (100% inside); 2026 roll 834/855 accts (97.54%), 98.45% val (+15 splits) |
| **Lagrange** | [`me_lagrange`](src/me_lagrange/README.md) | Penobscot (37760) | `PARTIAL` | Scanned raster PDF | 766 | 30,751.3 | 370/661 accts (55.98%); Pass-2 needed for Woodman Tract & crowded village lots |
| **Lee** | [`me_lee`](src/me_lee/README.md) | Penobscot (38530) | `DONE` | Scanned raster PDF | 1,061 | 22,859.6 | 830/1223 accts (67.87%); 32-yr gap (1992-93 maps vs 2025 roll); post-1993 splits unmapped |
| **Leeds** | [`me_leeds`](src/me_leeds/README.md) | Androscoggin (38565) | `DONE` | Raster (1-bit CCITT) — Sewall Aug 2026 (direct Gemini vision) | 1,668 | 23,284.4 | 90.9% ALAND (99.7% unclipped TIGER, 98.1% E911 ≤15m); FY27 roll 1,691/1,700 (99.47%), 99.93% non-util val |
| **Livermore** | [`me_livermore`](src/me_livermore/README.md) | Androscoggin (40665) | `DONE` | Raster+Vector — O'Donnell 2026 (direct Gemini vision, 42 sheets) | 1,872 | 22,424.5 | 93.2% ALAND (99.98% unclipped TIGER, 98.4% E911 ≤15m); 2026 CAMA 1,857/1,860 (99.84%), 99.94% non-util val |
| **Lowell** | [`me_lowell`](src/me_lowell/README.md) | Penobscot (41435) | `PARTIAL` | Scanned raster PDF | 521 | 20,332.1 | 520/631 accts (82.41%); 111 tiny shoreline camp & post-2021 lots remaining for follow-up |
| **Mattawamkeag** | [`me_mattawamkeag`](src/me_mattawamkeag/README.md) | Penobscot (44270) | `DONE` | Scanned raster PDF | 750 | 19,340.7 | 494/661 RE accts (74.74%) |
| **Medway** | [`me_medway`](src/me_medway/README.md) | Penobscot (45005) | `DONE` | Scanned raster PDF | 837 | 22,430.0 | 809/910 accts (88.90%) |
| **Mercer** | [`me_mercer`](src/me_mercer/README.md) | Somerset (45110) | `DONE` | Vector PDF / GeoPDF | 857 | 15,702.9 | 628/682 non-utility (92.08%) (94.9% val); 0 invalid, 0 overlaps >1 m2; 94.92% parcel value ($116.84M/$123.09M); 54 unli... |
| **Mexico** | [`me_mexico`](src/me_mexico/README.md) | Oxford (45285) | `PARTIAL` | Scanned raster PDF | 2,094 | 10,948.8 | 1203/1556 non-utility accts (77.31%); Pass-2 needed for dashed rural woodland pockets & small roadside lots |
| **Millinocket** | [`me_millinocket`](src/me_millinocket/README.md) | Penobscot (45810) | `DONE` | Scanned raster PDF | 2,363 | 5,325.6 | 1748/2501 accts (69.9%); R02/R03 southern peninsula (~2,147 ac) open; 80 KTP-* MHP pads unmapped |
| **Milo** | [`me_milo`](src/me_milo/README.md) | Piscataquis (46020) | `DONE` | KMZ | 1,712 | 20,351.0 | 1681/1712 polys (1685 owned) |
| **Monson** | [`me_monson`](src/me_monson/README.md) | Piscataquis (46580) | `DONE` | ArcGIS FeatureServer | 1,098 | 29,596.8 | 1041/1047 (99.43%) |
| **Montville** | [`me_montville`](src/me_montville/README.md) | Waldo (46790) | `DONE` | Raster scan — Austin 2021 + MDIFW WMA | 1,148 | 26,256.9 | 96.2% ALAND (99.0% inside); 2026 roll 1,058/1,092 accts (96.9%), 98.3% non-util val |
| **Moose River** | [`me_mooseriver`](src/me_mooseriver/README.md) | Somerset (47140) | `PARTIAL` | Scanned raster PDF | — | — | 2026 roll complete (249 accts, $38.95M exact); maps truncated server-side — c... |
| **Morrill** | [`me_morrill`](src/me_morrill/README.md) | Waldo (47245) | `DONE` | Vector (GeoPDF) — CAI / ArcMap GeoPDF 2024 | 591 | 10,240.6 | 93.8% ALAND (99.2% inside); 2026 roll 601/606 non-util (99.2%), 99.97% val; 22 seams healed |
| **New Canada** | [`me_newcanada`](src/me_newcanada/README.md) | Aroostook (48575) | `DONE` | Vector PDF / GeoPDF | 302 | 22,698.3 | 301/302 owners (99.67%), 295/302 deeds; 0 invalid, 0 overlaps >0.01 m2; 0.997 IoU vs NMGIS sample; no online commitme... |
| **New Portland** | [`me_newportland`](src/me_newportland/README.md) | Somerset (49205) | `DONE` | Scanned raster PDF | 1,612 | 26,260.3 | 865/1161 (74.50%) (76.8% val); 0 invalid, 0 overlaps >1 m2; 296 unlinked accts (leader-line/sliver/ON/open M... |
| **Newfield** | [`me_newfield`](src/me_newfield/README.md) | York (48750) | `DONE` | Raster (RGB scan) — O'Donnell 1977 / M39 2025 (direct Gemini vision, 63 sheets) | 1,817 | 18,453.4 | 89.4% ALAND (99.86% unclipped TIGER, 99.07% E911 ≤15m); 2026 roll 1,760/1,767 (99.60%), 99.67% val; live `w_cov` 66.29 |
| **Newport** | [`me_newport`](src/me_newport/README.md) | Penobscot (49065) | `DONE` | Vector (outlined text) — QGIS Vector 2025 (`1"=500'/100'`) | 2,183 | 18,213.7 | 77.0% ALAND (99.6% inside); 2026-27 roll 2,306/2,308 accts (99.91%), 100.0% val; exact-only join |
| **Oakfield** | [`me_oakfield`](src/me_oakfield/README.md) | Aroostook (54385) | `PARTIAL` | Scanned raster PDF | 1,314 | 18,832.3 | 439/755 (58.15%; 61.14% avail) (63.4% val); 0 invalid, 0 overlaps >0.05 m2; missing Maps 09 (24 accts) & 22A (13 accts); ... |
| **Orient** | [`me_orient`](src/me_orient/README.md) | Aroostook (55435) | `DONE` | Scanned raster PDF | 312 | 22,648.7 | 299/446 lots (67.0%; 311/312 polys); 0 invalid, 0 overlaps (0.0 m2); 99.78% of land ex-lakes; 134 unclosed/small l... |
| **Otis** | [`me_otis`](src/me_otis/README.md) | Hancock (55890) | `DONE` | ArcGIS FeatureServer | 1,041 | 16,430.0 | 1040/1040 (100.00%) (100.0% val); 0 invalid, 0 overlaps >1 m2; 100% accounts/value/tax ($220.93M / $2.34M) reco... |
| **Otisfield** | [`me_otisfield`](src/me_otisfield/README.md) | Oxford (55960) | `DONE` | Raster (mixed 1-bit/RGB) — O'Donnell 2026 (direct Gemini vision, 35 sheets) | 2,004 | 23,992.8 | 93.9% ALAND (99.77% unclipped TIGER, 98.6% E911 ≤15m); FY27 roll 1,946/1,953 (99.64%), 100.0% val |
| **Palmyra** | [`me_palmyra`](src/me_palmyra/README.md) | Somerset (56520) | `DONE` | KML | 1,369 | 24,838.1 | 1291/1447 accts (89.2%) |
| **Parkman** | [`me_parkman`](src/me_parkman/README.md) | Piscataquis (56765) | `DONE` | Scanned raster PDF | 1,261 | 27,519.1 | 776/945 RE accts (82.12%) |
| **Parsonsfield** | [`me_parsonsfield`](src/me_parsonsfield/README.md) | York (56870) | `DONE` | Raster (scanned 1970) — 2025 Tax Maps (direct Gemini vision, 37 panels) | 1,824 | 35,040.0 | 93.2% ALAND (99.87% unclipped TIGER, 98.42% E911 ≤15m); 2026 roll 1,792/1,800 (99.56%), 99.92% val; live `w_cov` 65.44 |
| **Passadumkeag** | [`me_passadumkeag`](src/me_passadumkeag/README.md) | Penobscot (57045) | `DONE` | Scanned raster PDF | 352 | 13,963.0 | 358/358 RE accts (100.00%) |
| **Pittston** | [`me_pittston`](src/me_pittston/README.md) | Kennebec (59110) | `DONE` | Official GIS — Parcel_Poly2026.gpkg (Apr 2026) | 1,658 | 20,069.5 | 97.5% ALAND (99.99% inside); FY27 roll 1,727/1,743 accts (99.1%), 99.6% non-util val |
| **Portage Lake** | [`me_portagelake`](src/me_portagelake/README.md) | Aroostook (60300) | `DONE` | Scanned raster PDF | 970 | 17,323.9 | 465/704 (66.1%) (66.9% val); 0 invalid, 0 overlaps (0.00 m2); 239 unlinked incl. $4.52M 02-on 1-A & $960.5... |
| **Prospect** | [`me_prospect`](src/me_prospect/README.md) | Waldo (61210) | `DONE` | Vector (GeoPDF) — ArcGIS Pro 2026 GeoPDF | 603 | 11,528.3 | 99.6% land (99.89% inside); 2025 roll (latest online) 617/620 (99.5%), 99.95% non-util val |
| **Rome** | [`me_rome`](src/me_rome/README.md) | Kennebec (63835) | `DONE` | ArcGIS FeatureServer | 1,739 | 15,741.7 | 1670/1677 (99.58%) |
| **Roxbury** | [`me_roxbury`](src/me_roxbury/README.md) | Oxford (64185) | `DONE` | Scanned raster PDF | 1,028 | 26,000.3 | 399/1028 labeled (93.6% area; no roll online); No commitment book online; small inset lots need label pass if roll obtained |
| **Sangerville** | [`me_sangerville`](src/me_sangerville/README.md) | Piscataquis (65865) | `DONE` | Raster (300 dpi Sewall 1973/2026) — direct Gemini vision, 23 sheets | 1,247 | 23,635.1 | 99.9% unclipped TIGER, 99.21% E911 ≤15m; 2026 roll 1,251/1,263 (99.05%), 99.53% val; live `w_cov` 61.10 |
| **Sebec** | [`me_sebec`](src/me_sebec/README.md) | Piscataquis (66950) | `DONE` | Vector PDF / GeoPDF | 979 | 21,786.2 | 747/817 (91.43%) |
| **Shirley** | [`me_shirley`](src/me_shirley/README.md) | Piscataquis (68140) | `PARTIAL` | Scanned raster PDF | 259 | 34,651.6 | 189/398 accts (47.49%); 18-yr gap (2007 scans vs 2025 roll); faint-line rural tracts merged into 03-0... |
| **Smithfield** | [`me_smithfield`](src/me_smithfield/README.md) | Somerset (69155) | `DONE` | ArcGIS FeatureServer | 936 | 12,614.2 | 961/987 (97.37%) |
| **Somerville** | [`me_somerville`](src/me_somerville/README.md) | Lincoln (69645) | `DONE` | Vector (GeoPDF) — Northern Geomantics 2024 | 541 | 13,752.2 | 98.0% ALAND (99.35% inside); 2026-27 roll 535/554 accts (96.6%), 98.5% non-util val |
| **St. Albans** | [`me_stalbans`](src/me_stalbans/README.md) | Somerset (64850) | `DONE` | Vector PDF / GeoPDF | 2,125 | 28,300.0 | 1657/1916 (86.48%) (88.2% val); 0 invalid, 0 overlaps >1 m2; 4 unsplit world-gap polys (M08-42A, M17-9, M05-2... |
| **Stetson** | [`me_stetson`](src/me_stetson/README.md) | Penobscot (74055) | `DONE` | Raster (1-bit CCITT) — O'Donnell 1976 / upd. 2014 | 1,030 | 21,895.4 | 97.7% ALAND (100% inside); 2026-27 roll 992/1,041 accts (95.3%), 96.7% non-util val |
| **Stockton Springs** | [`me_stocktonsprings`](src/me_stocktonsprings/README.md) | Waldo (74475) | `DONE` | Vector (GeoPDF) — ArcGIS GeoPDF 2025 | 1,535 | 11,985.5 | 95.4% land (99.86% inside); 2026 roll 1,635/1,642 (99.6%), 99.97% val |
| **Temple** | [`me_temple`](src/me_temple/README.md) | Franklin (75980) | `DONE` | Raster (1-bit CCITT) — Acme/Mitchell 1976→2005 (13 sheets) | 879 | 22,702.8 | 99.9% ALAND (100% inside); 2026 CAMA 562/703 accts (79.9%), 76.7% val |
| **Van Buren** | [`me_vanburen`](src/me_vanburen/README.md) | Aroostook (78570) | `DONE` | Scanned raster PDF | 1,757 | 18,800.6 | 1070/1345 (79.55%) (81.8% val); 0 invalid, 0 overlaps (0.0 m2); 95.1% of roll acres; $65.47M exact penny matc... |
| **Vienna** | [`me_vienna`](src/me_vienna/README.md) | Kennebec (79025) | `DONE` | Scanned raster PDF | 690 | 13,930.6 | 382/625 accts (61.1%, 2018 roll); 8-yr gap (2018 book vs 2026 maps); request newer book from ClerkTax@Viennamai... |
| **Waldo** | [`me_waldo`](src/me_waldo/README.md) | Waldo (79480) | `DONE` | Raster (grayscale scan) — O'Donnell 1977 / upd. 2026 | 611 | 12,293.5 | 99.5% ALAND (100% inside); 2026 roll 588/593 accts (99.2%), 99.7% non-pipeline val |
| **Wellington** | [`me_wellington`](src/me_wellington/README.md) | Piscataquis (81405) | `DONE` | Scanned raster PDF | 602 | 23,034.5 | 398/503 RE accts (79.13%) |
| **Weston** | [`me_weston`](src/me_weston/README.md) | Aroostook (83785) | `DONE` | Scanned raster PDF | 690 | 16,310.5 | 549/661 RE (83.06%) (87.4% val); 0 invalid, 0 overlaps (0.0000 m2); 94.34% of taxed ac (lakes open); 112 unlin... |
| **Willimantic** | [`me_willimantic`](src/me_willimantic/README.md) | Piscataquis (85710) | `PARTIAL` | Scanned raster PDF | 573 | 25,398.8 | 309/480 (64.38%) (68.8% val); 0 invalid, 0 overlaps >1 m2; 171 unlinked (mostly M19-26 cottages), ~2k ac P/... |
| **Windsor** | [`me_windsor`](src/me_windsor/README.md) | Kennebec (86165) | `DONE` | Raster (1-bit CCITT) — 2025 Tax Maps (17 sheets) | 2,340 | 18,910.5 | 85.3% ALAND (100% inside); FY27 roll 1,146/1,687 accts (67.9%), 78.3% val |
| **Winterport** | [`me_winterport`](src/me_winterport/README.md) | Waldo (86760) | `DONE` | Vector — Aerial Survey & Photo 2023 | 2,194 | 21,246.2 | 93.4% ALAND (100% inside); 2027 roll 2,099/2,197 (95.5%), 2023 roll 98.1% |

---

## Two families of map

The single biggest factor in how a town's pipeline is shaped is whether the PDF
contains real vector geometry or just a picture.

### Raster maps (Windsor, Newfield, Parsonsfield, Cornish, Leeds)

The parcel linework is a **baked-in image** (a 1-bit CCITT or flattened RGB
raster) — `page.get_drawings()` returns nothing useful. These are recovered by
**image processing**:

- **Vectorize by watershed.** Binarize the ink → seal boundary gaps → seed
  parcel cores by distance transform → `cv2.watershed` → trace basins to
  polygons (`RETR_CCOMP` so nested parcels become holes, not overlaps). This
  recovers large rural lots that a naive "drop the largest background region =
  road" approach loses to leakage.
- **Cornish adds road-sealing + neck-cutting.** Every parcel fronts a road, and a
  single boundary gap leaks a parcel into the open road corridor (this was
  Windsor's ~67% coverage ceiling). Cornish seals road corridors so parcels
  disconnect, floods the exterior from the frame, then *recovers* swallowed
  interior parcels by cutting at distance-transform "necks" — lifting capture
  ~64% → ~82%.
- **Labels come from OCR** (the text is part of the image), sometimes fused with
  the few surviving vector glyphs.

### Vector maps (Pittston, Somerville, Farmingdale)

Geometry is read **directly** from `page.get_drawings()` — no image processing.
Two sub-styles:

- **Closed-stroke fills (Pittston):** each parcel is a tan-filled, dark-gray
  closed boundary stroke → extract the closed strokes, drop "container" strokes
  that enclose many parcels.
- **Shared-edge line network (Somerville, Farmingdale):** parcels are the *faces*
  of a line network, not individual closed shapes → collect boundary segments +
  fill rings, snap gaps with `shapely.set_precision`, `polygonize`, and keep the
  faces that contain a lot label.

---

## How sheets get positioned (the hard part)

With no GCPs, the **town boundary is the only control**. The global anchor is
always a fit of the *drawn town silhouette / town line* to the cousub by a
**trimmed rigid/similarity ICP with the foot→meter scale fixed** (search rotation
+ translation only — free-scale ICP collapses). How individual sheets are placed
within that anchor depends on the data:

- **Shared-parcel stitch (Pittston):** GIS-tiled sheets share identical parcels
  across seams → solve a pure-translation stitch by RANSAC over shared parcels.
  Best accuracy (~17 m).
- **Chamfer match (Cornish):** sheets share no parcels, but their road networks
  do → place each sheet by chamfer-matching its roads to the georeferenced
  Overall sheet, seeded by its index-label position.
- **Grid / index placement (Windsor, Newfield, Parsonsfield, Somerville,
  Farmingdale):** reconstruct the sheet layout from an index sheet or matchline
  labels and drop each sheet into its cell. Coarsest placement (~130 m); OCR of
  index cell numbers is unreliable on these scans, so the layout is a *reviewed
  lookup*, verified with each town's `index.py`/`sheet_layout.py overlay`.

**Scale is calibrated from the map, never assumed from the legend.** Windsor's legend
says `1"=400'` but the embedded `/Measure` dict proves `1"=500'`; Farmingdale's title
says `1"=200'` but the plotted scale **bar** measures `1"=440'`. Leeds has no
`/Measure` dict and no scale bar, so its scale is calibrated from the maps' own
printed **frontage dimensions** (drawn edge length vs printed feet) — which confirm
the title's `1"=500'`. Always trust the `/Measure` dict, the scale bar, or the printed
dimensions over the title text.

**Leeds also decouples two scales** (a first for this repo): a *parcel* scale (from the
dimensions, for correct areas) and a smaller *layout* scale (the inter-sheet spacing,
so the reconstructed 6×3 sheet grid fits the cousub). Adjacent Sewall sheets overlap in
the match-line strip, so the spacing is tighter than a full face; each sheet is clipped
to its match-line cell and the halves of a straddling lot abut exactly.

---

## The roads question

A standing user requirement across all towns: **do not detect roads, water, or
alphanumeric characters as parcels.** This is genuinely hard on these maps and
each town carries filters for it:

- **Roads/ROW:** drop long, narrow faces (high oriented-bbox aspect ratio + small
  short-side width) with no lot label.
- **Text/lettering:** big road and place-name labels are stroked at the same line
  width as parcels, so letter counters (the holes in O/A/D/B) polygonize into fake
  1–2 ac parcels → drop faces whose median boundary edge is too short (letter
  strokes are ~8–12 ft; real lot edges ≥ ~30 ft) or whose compactness is low at
  small area (keep large *irregular* lots — river-following woodlots are real).

- **Zoning + water (Leeds):** Leeds maps overprint **zoning-district boundary curves**
  (big rounded blobs around the LR/RR/PA letters) that close into giant fake parcels —
  dropped by a *container filter* (a basin enclosing ≥4 other basins is not a lot).
  **Water** (Androscoggin Lake / rivers, 7.7%) is excluded with the authoritative TIGER
  AREAWATER mask (`cousub − AREAWATER == ALAND`), so it is never parcelled.

This trades coverage for correctness. On the faint raster towns (Parsonsfield),
excluding roads also drops the many lots whose gapped boundaries leak into the
road network — which is why Parsonsfield reports both a "lots-to-centreline"
(~99%) and an "exclude-roads" (~35%) coverage.

---

## Repository layout

```
src/me_<town>/        self-contained digitizer per town (run_all.py orchestrates)
  download.py           fetch tax-map PDFs from the town site
  render.py             rasterize pages (raster towns) / extract (vector towns)
  calibrate.py          scale + neatline from /Measure dict or scale bar
  vectorize.py|extract  parcels from ink (raster) or drawings (vector)
  labels.py / ocr.py    lot id, acreage, owner — OCR and/or vector text
  georeference.py       cousub-ICP anchor + per-sheet placement
  clip.py               clip parcels to the cousub line (containment 100%)
  validate.py           overlaps, containment, area/boundary reconciliation
  build_app.py          per-town Leaflet viewer.html
  geo_utils.py          shared helpers (copied per town; see below)
  README.md             town-specific data facts, decisions, and results

data/<town>/          source PDFs + regenerable intermediates (gitignored)
  reference/            shared TIGER cousub shapefile
output/<town>/        parcels.geojsonl, per-sheet files, viewer.html, area CSV
                        (Windsor's outputs live at output/ root — it was first)
qa/<town>/            overlay/QA renders
requirements.txt      Python deps
```

Each town's modules import their siblings **flatly** (`import config as C`); run a
stage standalone from inside the package dir, or run the whole pipeline with
`python3 src/me_<town>/run_all.py`.

`geo_utils.py` is duplicated into each town package rather than shared from a
common module — the reusable core is the **technique**, not a single import. Key
shared helpers: `write_geojsonl`/`read_geojsonl` (the output format) and
`geodesic_area_m2`/`geodesic_acres`.

---

## Output format

Parcels are written as **newline-delimited GeoJSON** (`.geojsonl` — one `Feature`
per line, coordinates rounded to 7 dp), not a `FeatureCollection`. It is readable,
diffable, and GDAL reads it as `GeoJSONSeq`. The per-town `viewer.html` parses it
client-side. Town boundary files stay `FeatureCollection`.

> **Gotcha:** rounding coords to 7 dp on write can re-introduce self-intersections
> that `make_valid` fixed in projected space. Re-snap with
> `shapely.set_precision(geo, 1e-7)` and re-`make_valid` *after* converting to
> WGS84, so the written geometry is valid.

## Area is always geodesic

All real-world areas are measured **on the ellipsoid** with
`pyproj.Geod(ellps="GRS80")`, never in a projected CRS (UTM / State Plane) or as
planar lon/lat. Projected CRSs distort area; geodesic area matches authoritative
figures (Census ALAND, e.g. Windsor's reference 92,003,888.06 m² matches to
0.00007%). Geometry *operations* (intersection/union) may run in a projected CRS
for robustness, but the resulting **area** is measured geodesically.

---

## Setup

Python 3.11+ plus system tools: **GDAL CLI** (`ogr2ogr`), **poppler**
(`pdfinfo`/`pdftoppm`), **tesseract** (OCR).

```bash
pip install -r requirements.txt
playwright install chromium   # only for me_parsonsfield (Cloudflare challenge)
```

Then per town:

```bash
python3 src/me_<town>/download.py    # fetch the PDFs
python3 src/me_<town>/run_all.py      # full pipeline → output/<town>/
```

See each town's README for source URLs, data quirks, the decisions behind its
pipeline, and exact validation numbers.

---

## License

Creative Commons Attribution-**NonCommercial** 4.0 International ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) — see [LICENSE](LICENSE). For commercial licensing, contact [hello@landstats.com](mailto:hello@landstats.com).
