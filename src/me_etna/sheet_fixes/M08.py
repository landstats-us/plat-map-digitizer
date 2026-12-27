"""Reproducible verification & extraction script for Etna, ME Tax Map M08
(Map-8-2022.pdf, Perry Land Surveying, June 17, 2022).

Outputs:
  - data/etna/work/M08.verified.json
  - qa/etna/M08_verified.png

Key M08 structure & fixes:
  * Parcel boundaries on Map 8 are black w=1.02 paths (1,032 paths; only 27 blue
    paths along the south M06 overlap). Including diag >= 12 pt (excluding
    circled lot-number glyphs and the 100A/100B annotation box) plus 9 short
    connector segments whose endpoints both touch parcel lines, and snapping
    <= 1.5 pt micro-dangles, yields 202 closed non-mask faces covering every
    drawn lot on the sheet.
  * Saturated colored overlap masks (lime=M07, amber=M05, magenta=M06) are
    unioned and subtracted from every face so edge lots (1, 1-1, 3, 9-1, 80-1,
    100-2-1, 120, 121) clip cleanly to the sheet seam.
  * One exact CAD closing line separates 100-1 (200' x 250' = 1.15 ac) from
    100-5 (leaving the 60' ROW easement inside 100-5).
  * Excludes Etna Pond water faces, outer-town Stetson/Carmel background,
    and road ROW corridors (Stage Rd E, Abbott Ln, Station Rd, Dennett Rd).
  * Resolves the 2 map-vs-roll swaps present in both 2022 & 2026 rolls
      (55 <-> 59, 95 <-> 95A). Lots 77/77-1 and 80/80-1 keep their printed
      Map 8 labels (77=28.81 ac, 77-1=2.19 ac, 80=52.20 ac, 80-1=2.24 ac)
      because the 2026 roll fixed the 2022 roll reversal to match Map 8;
      clip_merge.py maps their 2022 account overrides accordingly.
  * Follows black w=1.02 Z-hooks / merges: 44+45 -> 44, 88+89 -> 89,
    82 (main + east + sliver) -> 82, 7+8 -> 8, 18+19 -> 18, 38-6 (+strip),
    121 (railroad W + E of Station Rd).
  * Documents Camp Etna (SEE MAP 9: 009-001 Etna Spiritualist & Association,
    30.0 ac, plus 48 leased-cottage accounts 009-003..009-070 with $0 land
    value) on both lot 8-92 and the separate adjacent SEE MAP 9 parcel
    (target_map_num="9", lot_canon="1").
  * Keeps lot 076.1 with canonical key "076.1" to match tax_roll_2022.json
    (parcelid="8-076.1").
"""
from __future__ import annotations
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pymupdf
from shapely import STRtree, union_all
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, polygonize, unary_union
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_ETNA_DIR = os.path.dirname(SCRIPT_DIR)
if ME_ETNA_DIR not in sys.path:
    sys.path.insert(0, ME_ETNA_DIR)

import config as C
import geo_utils as G

SHEET = "M08"
MAP_NUM = "8"
MAP_CODE = "08"

# Exact CAD face anchors: (anchor_x, anchor_y, lot_canon, lot_raw, target_map_num, note)
# lot_canon == "__DROP__" drops background / water / road ROW / sliver faces.
# Multiple entries sharing (target_map_num, lot_canon) are dissolved together.
FACE_SPECS: list[tuple[float, float, str | None, str | None, str | None, str]] = [
    # --- Row 0 (north, along Town of Stetson) ---
    (432.0, 130.2, None, None, None,
     "Unlabeled 16.07 ac parcel north of Maine Central RR between M07 and lot 36 "
     "(roll 8-32 is 73.0 ac matching south face 73.22 ac; roll 8-36 Town of Etna is 45.0 ac vs 21.43 ac labeled face)"),
    (661.6, 163.8, "36", "36", None, "Roll 8-36 Town of Etna 45.0 ac; map face north of RR is 21.43 ac"),
    (794.4, 199.1, "39", "39", None, ""),
    (1463.2, 138.6, "65", "65", None, ""),
    (1470.9, 187.9, "64", "64", None, ""),
    (1725.4, 134.3, "66-1", "66-1", None, ""),
    (1732.7, 186.9, "68-14", "68-14", None, ""),
    (1754.5, 157.3, "66-2", "66-2", None, ""),
    (1771.9, 130.6, "66-3", "66-3", None, ""),
    (1828.8, 147.9, "66", "66", None, ""),

    # --- Row 1 ---
    (865.8, 212.4, "39-1", "39-1", None, ""),
    (1029.3, 227.8, "42", "42", None, ""),
    (1450.3, 271.6, "63-2", "63-2", None, ""),
    (1682.0, 246.1, "63-2-1", "63-2-1", None, ""),
    (1685.8, 272.0, "63-4", "63-4", None, ""),
    (1742.2, 216.5, "68-13", "68-13", None, ""),
    (1751.2, 244.6, "68-12", "68-12", None, ""),
    (1760.1, 272.6, "68-11", "68-11", None, ""),
    (1827.6, 250.7, "68-9", "68-9", None, ""),

    # --- Row 2 ---
    (1202.2, 348.9, "44", "45", None,
     "Merged with map-labeled 44 south of RR (no 8-45 on 2022/2026 roll; 28.91 + 23.59 = 52.50 ac vs 52.7 ac tax)"),
    (1431.9, 351.8, "63-6-1", "63-6-1", None, ""),
    (1671.5, 298.8, "63-1", "63-1", None, ""),
    (1674.2, 339.8, "63-6", "63-6", None, ""),
    (1767.0, 296.2, "68-10", "68-10", None, ""),
    (1821.4, 359.2, "68-8", "68-8", None, ""),
    (1934.0, 353.8, "68-17", "68-17", None, ""),

    # --- Row 3 ---
    (395.3, 388.9, "32", "32", None, ""),
    (1489.7, 383.8, "63-3", "63-3", None, ""),
    (1767.3, 430.9, "68-5", "68-5", None, ""),
    (1769.2, 410.4, "68-6", "68-6", None, ""),
    (1771.4, 383.4, "68-7", "68-7", None, ""),
    (1981.8, 373.7, "68-16", "68-16", None, ""),
    (2011.9, 420.8, "69", "69", None, "Town Landing"),
    (2144.2, 373.7, "__DROP__", "ETNA POND", None, "Excluded Etna Pond water (NE)"),

    # --- Row 4 ---
    (1107.9, 482.4, "121", "121", None, "Maine Central Railroad corridor (west of Station Rd)"),
    (1353.2, 471.1, "63-5E", "63-5E", None, ""),
    (1588.7, 500.5, "63-5B", "63-5B", None, ""),
    (1591.3, 473.5, "63-5C", "63-5C", None, ""),
    (1628.1, 442.8, "63-5D", "63-5D", None, ""),
    (1758.9, 515.3, "68-3", "68-3", None, ""),
    (1762.6, 477.8, "68-4", "68-4", None,
     "Includes sub-account 008-068-04-ON (building-only, $0 land, 1112 Lakins Rd)"),
    (1993.6, 462.6, "68-15", "68-15", None, ""),

    # --- Row 5 ---
    (665.0, 530.0, "35", "35", None, ""),
    (803.3, 548.0, "38", "38", None, ""),
    (1586.2, 525.9, "63-5A", "63-5A", None, ""),
    (1755.1, 553.5, "68-2", "68-2", None, ""),

    # --- Row 6 ---
    (1000.9, 610.5, "41-2", "41-2 & 38-11", None,
     "Map 8 draws no dividing line between 8-38-11 (25.47 ac, Rush/Webber, west strip) and "
     "8-41-2 (65.01 ac, Curtin, east); combined face is 83.83 ac vs 90.48 ac sum"),
    (1456.4, 642.4, "63", "63", None, ""),
    (1664.4, 642.4, "61", "61 & 62", None,
     "Combined 008-061 & 062 (Z-hook across RR; 6.26 ac vs 4.8 ac tax)"),
    (1746.3, 645.6, "70-1", "70-1", None, ""),
    (1750.1, 605.5, "68-1", "68-1", None, ""),
    (1788.7, 679.9, "70", "70", None, "Includes rear east rectangle joined by Z-hook"),
    (2012.6, 645.6, "68", "68", None, "Continuous across dashed Telephone Line (Z-hook)"),

    # --- Row 7 ---
    (327.4, 745.7, "30", "30", None, ""),
    (374.6, 757.7, "31", "31", None, ""),
    (1207.4, 729.6, "44", "44", None, "South of RR portion of 8-44"),
    (1484.7, 739.4, "56", "56", None, "Combined 008-056 & 057 (9.5 ac tax; no separate 57 drawn)"),
    (1579.4, 724.8, "58", "58", None, ""),
    (1617.2, 735.1, "59", "55", None,
     "Map mislabeled '55'; actually 008-059 (4.8 ac, Marchelletta, 172 Station Rd). "
     "True 008-055 (0.09 ac Town of Etna) is tiny rectangle on Station Rd beside 77-1"),
    (1669.8, 747.1, "59-1", "59-1", None, ""),

    # --- Row 8 ---
    (484.6, 761.9, "33", "33", None, ""),
    (546.9, 836.1, "33-1", "33-1", None, ""),
    (792.0, 799.9, "38-3", "38-3", None, ""),
    (832.5, 799.0, "38-5", "38-5", None, "1.16 ac matches 2026 roll 008-038-005 (2022 roll listed 2.1 ac)"),
    (852.1, 799.5, "38-6", "38-6", None, "West strip inside 38-6 divided by legacy lot line"),
    (879.7, 804.8, "38-6", "38-6", None, "Main 38-6 lot (288.2' x 239' ~ 1.58 ac)"),
    (927.9, 813.9, "38-9", "38-9", None, ""),
    (1008.3, 813.0, "40", "40", None, ""),
    (1331.6, 767.1, "52", "52", None, ""),
    (1462.6, 803.2, "53", "53", None, ""),
    (1557.8, 824.4, "55", "55", None, "Town of Etna 0.09 ac (131 Station Rd)"),
    (1611.2, 789.2, "59-2", "59-2", None, ""),
    (1626.3, 832.7, "121", "121", None, "Maine Central Railroad corridor (east of Station Rd)"),
    (1677.8, 835.4, "60", "60", None, ""),
    (1742.1, 776.9, "72", "72", None, ""),
    (1742.8, 806.5, "73", "73", None, ""),
    (1898.8, 778.9, "71", "71", None, ""),
    (2229.4, 822.4, "__DROP__", "ETNA POND", None, "Excluded Etna Pond water (east shoreline)"),
    (2296.4, 821.2, "__DROP__", "BG", None, "Exterior background / roads / Stetson / Carmel"),

    # --- Row 9 ---
    (473.5, 867.5, "29-1", "29-1", None, ""),
    (594.8, 847.7, "34", "34", None, ""),
    (614.8, 904.3, "28", "28", None, ""),
    (708.4, 871.8, "37", "37", None, ""),
    (787.8, 850.8, "__DROP__", "ABBOTT LN", None, "Road ROW"),
    (806.7, 888.8, "38-2", "38-2", None, ""),
    (847.6, 856.8, "38-4", "38-4", None, ""),
    (879.5, 899.8, "38-10", "38-10", None, ""),
    (894.4, 858.5, "38-7", "38-7", None, ""),
    (939.9, 916.6, "38-1", "38-1", None, ""),
    (940.3, 865.8, "38-8", "38-8", None, ""),
    (1333.1, 887.2, "48", "48", None, ""),
    (1509.3, 855.8, "54", "54", None, ""),
    (1574.6, 848.4, "77-1", "77-1", None,
     "Printed map label '77-1' (2.19 ac); matches 2026 roll 008-077-01 = 2.23 ac (Leighton, acct 282); "
     "2022 roll had 77/77-1 reversed (008-077 = 4.06 ac)"),
    (1779.3, 862.2, "74", "74", None, ""),
    (1889.3, 901.1, "__DROP__", "STAGE RD E", None, "Stage Rd east ROW"),

    # --- Row 10 ---
    (739.2, 937.5, "26", "26", None, ""),
    (821.0, 950.3, "25", "25", None, ""),
    (895.9, 968.6, "22", "22", None, ""),
    (956.9, 983.2, "21", "21", None, ""),
    (1092.8, 928.6, "41-1", "41-1", None, ""),
    (1132.2, 942.9, "41", "41", None, ""),
    (1158.2, 960.1, "43", "43", None, ""),
    (1258.4, 990.8, "46A", "46A", None, ""),
    (1415.3, 985.5, "__DROP__", "STATION RD", None, "Road ROW"),
    (1455.8, 998.6, "50-1", "50-1", None, ""),
    (1489.6, 931.1, "51", "51", None, ""),
    (1759.9, 956.2, "076.1", "76-1", None, "Canonical 076.1 matches tax roll 008-076.1 (12.6 ac)"),
    (1843.0, 974.6, "76-2", "76-2", None, ""),

    # --- Row 11 ---
    (326.0, 1013.9, "29", "29", None,
     "Large mapped face (112.74 ac) vs 2022 taxacres 61.0 ac (area-ratio 1.85; drawn boundary faithful to PDF)"),
    (669.5, 1007.2, "27", "27", None, ""),
    (815.8, 1007.2, "24", "24", None, ""),
    (840.1, 1053.8, "23-1", "23-1", None, ""),
    (887.3, 1015.2, "23", "23", None, ""),
    (948.0, 1026.0, "20", "20", None, ""),
    (956.5, 1062.1, "18-1", "18-1", None, ""),
    (1003.1, 1013.9, "18", "18", None, "Merged with map lot 19 (0.41 ac; no 8-19 on 2022/2026 roll)"),
    (1026.6, 1039.2, "18", "19", None, "Map lot 19 merged into 8-18 (combined 2.08 ac vs 2.45 ac tax)"),
    (1036.2, 1009.3, "17", "17", None, ""),
    (1065.7, 1024.9, "16", "16", None, ""),
    (1067.4, 1052.9, "15", "15", None, ""),
    (1248.9, 1062.0, "__DROP__", "SLIVER", None, "Tiny road-edge sliver along 14-1/46A"),
    (1319.7, 1002.1, "46", "46", None, ""),
    (1348.5, 1026.6, "47", "47", None, ""),
    (1413.6, 1044.6, "49-1", "49-1", None, ""),
    (1447.0, 1047.4, "49", "49", None, ""),
    (1490.7, 1007.4, "50", "50", None, ""),
    (1596.0, 1005.2, "77", "77", None,
     "Printed map label '77' (28.81 ac); matches 2026 roll 008-077 = 28.94 ac (Bellefleur, acct 1073); "
     "2022 roll had 77/77-1 reversed (008-077-01 = 28.94 ac)"),
    (1607.7, 1062.9, "78", "78", None,
     "Mapped dimensions 230' x 355' (~1.9 ac) vs 2022 taxacres 0.59 ac (Leighton)"),
    (1740.4, 1048.8, "76", "76", None, ""),
    (2056.5, 1001.2, "92", "92", None,
     "Adjacent east parcel is Camp Etna (SEE MAP 9: 009-001 Etna Spiritualist & Association 30.0 ac "
     "+ 48 leased-cottage accounts 009-003..009-070, $0 land value)"),
    (2182.6, 1024.9, "1", "SEE MAP 9", "9",
     "Camp Etna (SEE MAP 9: 009-001 Etna Spiritualist & Association 30.0 ac "
     "+ 48 leased-cottage accounts 009-003..009-070, $0 land value)"),

    # --- Row 12 ---
    (876.7, 1099.6, "23-2", "23-2", None, ""),
    (1185.8, 1081.2, "15-1", "15-1", None, ""),
    (1241.9, 1127.5, "14-1", "14-1", None, "Town of Etna"),
    (1306.0, 1083.4, "14", "14", None, "Etna Town Hall"),
    (1394.4, 1144.5, "13", "13", None, ""),
    (1475.2, 1109.5, "80-1", "80-1", None,
     "Printed map label '80-1' (2.24 ac); matches 2026 roll 008-080-001 = 2.2 ac (342 Stage Rd, McDonough, acct 1058); "
     "2022 roll had 80/80-1 reversed (008-080 = 2.2 ac)"),
    (1527.3, 1123.3, "81-1", "81-1", None, ""),
    (1594.9, 1130.8, "81", "81", None, ""),
    (1641.8, 1140.9, "82", "82", None, "Small NE corner sliver merged into 8-82"),
    (1645.8, 1098.7, "79", "79", None, ""),
    (1661.9, 1140.8, "82", "82", None, "Z-hooked NE strip of 8-82"),
    (1712.6, 1115.9, "83", "83", None, ""),
    (1736.0, 1121.0, "84T", "84T", None, "219 Stage Rd (Ryan)"),
    (1761.7, 1122.2, "84", "84", None, ""),
    (1768.2, 1134.2, "85", "85", None, "Small inset lot inside 84 (0.14 ac)"),
    (1782.9, 1136.1, "86", "86", None, "Eastern Postal Realty (0.26 ac)"),
    (1823.8, 1141.9, "87", "87", None, ""),
    (1867.4, 1142.8, "89", "88", None, "Z-hooked to 8-89 (008-089 = 1.8 ac; 0.46 + 1.32 = 1.78 ac)"),
    (1896.7, 1156.7, "89", "89", None, "Includes Z-hooked map lot 88 (no 8-88 on roll)"),
    (1927.4, 1082.2, "91", "91", None, ""),

    # --- Row 13 ---
    (821.4, 1228.2, "1-2", "1-2", None,
     "On 2022 roll (34.0 ac, Northwoods Forestry) vs 19.49 ac mapped; absent on 2026 roll"),
    (988.6, 1190.7, "8", "7", None,
     "Combined 008-008&007 (Henderson, Brent; map lot 7 [16.60 ac] + map lot 8 [0.42 ac] = 17.02 ac vs 13.03 ac tax)"),
    (1149.8, 1167.0, "10", "10", None, ""),
    (1279.4, 1167.0, "11", "11", None, ""),
    (1351.0, 1170.5, "12", "12", None, ""),
    (1571.7, 1187.4, "82", "82", None, "Main body of 8-82 (Z-hooked to NE strip; total 6.53 ac vs 6.55 ac tax)"),
    (1706.5, 1226.8, "109", "109", None, ""),
    (1708.6, 1206.1, "104", "104", None, ""),
    (1752.0, 1227.9, "110", "110", None, ""),
    (1808.6, 1234.5, "100-4", "100-4", None,
     "Mapped 2.16 ac (570.9' x 207.9' minus lot 102) vs 2022 taxacres 4.0 ac (Wing)"),
    (1830.3, 1188.4, "102", "102", None, ""),
    (1863.0, 1196.2, "101", "101", None, ""),
    (1938.1, 1162.5, "90", "90", None, ""),
    (2193.7, 1229.0, "94", "94", None,
     "Includes unsplit 008-094A (0.87 ac, Dale & Virginia Hopkins, 5 Stage Rd; 2.00 ac vs 1.12 + 0.87 = 1.99 ac)"),

    # --- Row 14 ---
    (672.5, 1258.6, "2", "2", None,
     "Large mapped face (32.38 ac) vs 2022 taxacres 19.0 ac; unsplit 008-002A (1.0 ac) and building-only 008-002T (77 Reynolds Rd) not drawn separately"),
    (910.3, 1286.1, "4", "4", None, ""),
    (964.7, 1291.1, "5-1", "5-1", None,
     "New lot on 2026 roll (008-005-001, 0.38 ac, Henderson Heirs); not yet separate on 2022 roll"),
    (1000.7, 1271.6, "5", "5", None, ""),
    (1029.6, 1256.8, "8", "8", None, "Small frontage lot 8 merged with lot 7 (008-008&007)"),
    (1047.2, 1246.1, "6", "6", None, ""),
    (1534.9, 1263.4, "120-1", "120-1", None, ""),
    (1619.1, 1298.2, "108", "108", None, ""),
    (1692.6, 1281.1, "113", "113", None, ""),
    (1704.1, 1250.8, "111", "111", None, ""),
    (1742.1, 1288.3, "112", "112", None, ""),
    (1848.5, 1244.7, "101-1", "101-1", None, ""),
    (1901.0, 1249.7, "100-6", "100-6", None, ""),
    (2124.7, 1251.0, "98", "98", None, "Etna Spiritualists & Association (0.27 ac)"),
    (2139.2, 1294.9, "95", "95A", None,
     "Map/roll swap: map labels this 4.34 ac lot '95A' and the 17.14 ac lot '95'; "
     "2022 roll has 008-095 = 4.34 ac (Healing Light Church) and 008-095A = 17.5 ac (Hopkins)"),

    # --- Row 15 ---
    (271.2, 1399.0, "1", "1", None, ""),
    (1678.3, 1322.2, "114", "114", None, ""),
    (1684.1, 1399.5, "119", "119", None,
     "Mapped 7.85 ac vs 2022 taxacres 11.4 ac (Buck/Moore)"),
    (1741.8, 1355.7, "115", "115", None, ""),
    (1783.2, 1321.8, "__DROP__", "DENNETT RD N", None, "Road ROW"),
    (1850.2, 1338.0, "100", "100", None, ""),
    (1954.5, 1351.0, "100-5", "100-5", None,
     "Includes 60' ROW easement to 100-1 plus unplatted tower/land sub-accounts 008-100A (Richard Donaldson, $18.5k land) "
     "and 008-100B (American Tower Corp, $143.6k bldg) annotated in stacked box"),
    (1972.0, 1287.5, "100-1", "100-1", None,
     "Carved out of 100-5 along exact 200' x 250' CAD vector linework (ROW easement retained in 100-5)"),

    # --- Row 16 ---
    (614.4, 1438.8, "1-1", "1-1", None, ""),
    (834.1, 1405.1, "2-1", "2-1", None, ""),
    (986.6, 1380.0, "3", "3", None, "Clipped cleanly along north edge of M06 magenta overlap mask"),
    (1189.9, 1405.7, "9-1", "9", None,
     "Combined face matches 008-009-001 (74.51 ac, Steve & Hollie Mitchell) + unsplit 008-009 (2.05 ac, Steve Mitchell, 72 Shadow Ln); 76.01 vs 76.56 ac"),
    (1418.6, 1459.6, "80", "80", None,
     "Printed map label '80' (52.20 ac); matches 2026 roll 008-080 = 57.0 ac (Smith, acct 23); "
     "2022 roll had 80/80-1 reversed (008-080-1 = 57.0 ac)"),
    (1568.7, 1395.0, "120", "120", None,
     "Clipped along M06 magenta mask (26.65 ac on M08 vs 75.48 ac roll; parcel continues south onto M06)"),
    (1739.4, 1445.7, "117", "117", None, ""),
    (1740.6, 1400.7, "116", "116", None, ""),
    (1780.4, 1428.1, "__DROP__", "DENNETT RD S", None, "Road ROW"),
    (1820.7, 1433.0, "100-3", "100-3", None, ""),
    (2076.3, 1430.9, "99", "99", None, ""),

    # --- Row 17 (south) ---
    (1738.3, 1490.7, "118", "118", None, ""),
    (1818.2, 1531.0, "100-2", "100-2", None, ""),
    (1923.2, 1550.3, "100-2-1", "100-2-1", None, ""),
    (2186.5, 1505.6, "95A", "95", None,
     "Map/roll swap: map labels this 17.14 ac lot '95' and the 4.34 ac lot '95A'; "
     "2022 roll has 008-095A = 17.5 ac (Hopkins) and 008-095 = 4.34 ac (Healing Light Church)"),

    # --- Additional closed lots & road ROWs around Dixmont / Stage / Dennett ---
    (1720.8, 1164.5, "103", "103", None, ""),
    (1765.3, 1174.7, "103-1", "103-1", None, ""),
    (1785.6, 1230.5, "__DROP__", "DENNETT RD TOP", None, "Road ROW"),
    (1772.4, 1356.8, "__DROP__", "DIXMONT RD", None, "Road ROW"),
]


def _round_col(c):
    if not c or len(c) < 3:
        return None
    return tuple(round(float(x), 2) for x in c[:3])


def _segs_rot(items, rm: pymupdf.Matrix):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1] * rm, it[2] * rm
            if math.hypot(b.x - a.x, b.y - a.y) > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1] * rm, it[2] * rm, it[3] * rm, it[4] * rm]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif k == "re":
            r = it[1] * rm
            cs = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            cs = [(p.x, p.y) for p in (q.ul * rm, q.ur * rm, q.lr * rm, q.ll * rm)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
    return out


def _snap_dangles(ls_list: list[LineString], max_gap: float = 1.5) -> list[LineString]:
    deg = Counter()
    for l in ls_list:
        cs = list(l.coords)
        deg[(round(cs[0][0], 1), round(cs[0][1], 1))] += 1
        deg[(round(cs[-1][0], 1), round(cs[-1][1], 1))] += 1
    tree = STRtree(ls_list)
    bridges = []
    for i, l in enumerate(ls_list):
        cs = list(l.coords)
        for pt_xy in (cs[0], cs[-1]):
            if deg[(round(pt_xy[0], 1), round(pt_xy[1], 1))] != 1:
                continue
            p = Point(pt_xy)
            best_d, best_q = max_gap + 1.0, None
            for j in tree.query(p.buffer(max_gap)):
                j = int(j)
                if j == i:
                    continue
                d = ls_list[j].distance(p)
                if 0.001 < d < best_d:
                    best_d = d
                    best_q = nearest_points(p, ls_list[j])[1]
            if best_q is not None:
                bridges.append(LineString([p, best_q]))
    return ls_list + bridges


def _utm_acres(geom, tf: dict) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    tot = 0.0
    gs = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for p in gs:
        if isinstance(p, Polygon):
            ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in p.exterior.coords]
            holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in p.interiors]
            tot += Polygon(ext, holes).area / 4046.8564224
    return tot


def _largest_poly_or_keep(geom, min_part_ac: float, tf: dict):
    """Keep all polygon components >= min_part_ac (drops tiny mask-edge raster slivers)."""
    g = G.clean_polygonal(geom)
    if g is None:
        return []
    polys = [g] if isinstance(g, Polygon) else [p for p in g.geoms if isinstance(p, Polygon)]
    kept = [p for p in polys if _utm_acres(p, tf) >= min_part_ac]
    return kept


def _poly_to_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
    holes = [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + holes


def _natkey(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def main():
    C.ensure_dirs()
    tf = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))[SHEET]
    exp_lots = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))["lots"]
    tr22 = json.load(open(C.TAX_ROLL_2022_JSON))["records"]
    m9_recs = [r for r in tr22 if (r.get("map_lot") or {}).get("map_num") == "9"]
    m9_by_lot = {r["map_lot"]["lot"]: r for r in m9_recs}

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = C.FRAME_RECT_PT
    frame = box(fx0, fy0, fx1, fy1)

    mask_canvas = np.zeros((int(math.ceil(pg.rect.height)), int(math.ceil(pg.rect.width))), dtype=np.uint8)
    drawings_102 = []
    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
            continue
        col = _round_col(d.get("color"))
        fill = _round_col(d.get("fill"))
        w = round(d.get("width") or 0, 2)
        segs = _segs_rot(d.get("items") or [], rm)
        if not segs:
            continue
        # Adjacent-sheet saturated overlap masks (lime=M07, amber=M05, magenta=M06)
        if fill is not None and (max(fill) - min(fill)) >= 0.25:
            pts = np.array([[s[0][0], s[0][1]] for s in segs] + [[segs[-1][1][0], segs[-1][1][1]]], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask_canvas, [pts], 255)
            continue
        if fill is not None:
            continue
        if col == (0.0, 0.0, 0.0) and w == 1.02:
            drawings_102.append((r, segs, math.hypot(r.width, r.height)))

    # Build vector mask union (1 pt rasterized saturated fills)
    cnts, _ = cv2.findContours(mask_canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_polys = [make_valid(Polygon([(pt[0][0], pt[0][1]) for pt in cnt])) for cnt in cnts if len(cnt) >= 3]
    mask_union = unary_union([G.clean_polygonal(p) for p in mask_polys if G.clean_polygonal(p) is not None])

    # Collect black w=1.02 parcel lines (excluding circled lot-number glyphs & 100A/100B box)
    big_segs: list[LineString] = []
    small_102 = []
    for r, segs, diag in drawings_102:
        is_circle = (len(segs) >= 11 and diag < 14.5)
        is_100ab = (1920 < r.x0 < 1950 and 1405 < r.y0 < 1435 and diag < 30)
        if is_circle or is_100ab:
            continue
        if diag >= 12.0:
            for a, b in segs:
                big_segs.append(LineString([a, b]))
        else:
            small_102.append((segs, diag))

    # Recover short connector segments (<12 pt) whose BOTH endpoints connect to parcel lines
    tree_big = STRtree(big_segs)
    recovered = 0
    for segs, _ in small_102:
        p0, p1 = Point(segs[0][0]), Point(segs[-1][1])
        d0 = min((big_segs[int(j)].distance(p0) for j in tree_big.query(p0.buffer(2.0))), default=99.0)
        d1 = min((big_segs[int(j)].distance(p1) for j in tree_big.query(p1.buffer(2.0))), default=99.0)
        if d0 < 1.5 and d1 < 1.5:
            for a, b in segs:
                big_segs.append(LineString([a, b]))
            recovered += 1

    # Add exact CAD closing segment for 100-1 (parallel to 250' west line, retaining 60' ROW in 100-5)
    # 100-1 NW=(1955.46, 1264.50), SW=(1954.08, 1309.44), NE=(1991.46, 1265.58)
    # => SE on south line (1954.08, 1309.44)->(2000.88, 1310.88) at parallel offset (1990.08, 1310.55)
    big_segs.append(LineString([(1991.46, 1265.58), (1990.08, 1310.55)]))

    # Clip to neatline frame, snap micro-dangles <= 1.5 pt, node & polygonize
    clipped: list[LineString] = []
    for ls in big_segs:
        inter = ls.intersection(frame.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame.exterior)
    noded = union_all(_snap_dangles(clipped, 1.5), grid_size=0.05)
    raw_faces = list(polygonize(noded))

    # Filter faces >= 0.02 ac and not >= 55% inside adjacent-sheet colored overlap mask
    faces: list[Polygon] = []
    dropped_mask_faces = 0
    for poly in raw_faces:
        if _utm_acres(poly, tf) < 0.02:
            continue
        b0, b1, b2, b3 = [int(round(v)) for v in poly.bounds]
        b0, b1 = max(0, b0), max(0, b1)
        b2, b3 = min(mask_canvas.shape[1], b2 + 1), min(mask_canvas.shape[0], b3 + 1)
        frac = 0.0
        if b2 > b0 and b3 > b1:
            sub_m = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
            pts = np.array([[x - b0, y - b1] for x, y in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(sub_m, [pts], 255)
            tot = int(np.count_nonzero(sub_m))
            if tot > 0:
                frac = np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub_m) / tot
        if frac >= 0.55:
            dropped_mask_faces += 1
            continue
        faces.append(poly)

    print(
        f"M08 extraction: recovered_short={recovered}, raw_faces={len(raw_faces)}, "
        f"dropped_mask={dropped_mask_faces}, active_faces={len(faces)}"
    )

    # Assign every active face via FACE_SPECS anchors (assert 100% bijective coverage!)
    tree_f = STRtree(faces)
    assigned_by_fid: dict[int, tuple] = {}
    for spec in FACE_SPECS:
        ax, ay, lc, lraw, tmn, note = spec
        pt = Point(ax, ay)
        cands = [int(i) for i in tree_f.query(pt) if faces[int(i)].contains(pt)]
        if not cands:
            raise RuntimeError(f"Anchor {spec[:4]} at ({ax}, {ay}) fell in NO polygon!")
        fid = min(cands, key=lambda i: faces[i].area)
        if fid in assigned_by_fid:
            raise RuntimeError(f"Face {fid} hit twice: {assigned_by_fid[fid][:4]} and {spec[:4]}")
        assigned_by_fid[fid] = spec

    unassigned = [i for i in range(len(faces)) if i not in assigned_by_fid]
    if unassigned:
        info = [(i, round(_utm_acres(faces[i], tf), 3), [round(v, 1) for v in faces[i].representative_point().coords[0]]) for i in unassigned]
        raise RuntimeError(f"Unassigned active faces ({len(unassigned)}): {info}")

    # Subtract colored overlap mask cleanly from non-dropped faces and group by (target_map_num, lot_canon)
    grouped = defaultdict(list)
    unlabeled_items = []
    dropped_count = 0
    for fid, spec in assigned_by_fid.items():
        ax, ay, lc, lraw, tmn, note = spec
        if lc == "__DROP__":
            dropped_count += 1
            continue
        raw_p = faces[fid]
        # Subtract adjacent-sheet overlap mask; drop tiny <0.02 ac raster slivers
        # For F192 (120) and F189 (3) keep parts >= 0.15 ac to exclude detached seam slivers under M06
        min_part = 0.15 if lc in ("3", "120", "1", "1-1", "9-1", "80", "100-2-1", "121") else 0.02
        clipped_g = raw_p.difference(mask_union)
        parts = _largest_poly_or_keep(clipped_g, min_part, tf)
        if not parts:
            raise RuntimeError(f"Face {fid} ({lc}) disappeared after mask subtraction!")
        # Keep note & raw label
        item = {
            "lot_canon": lc,
            "lot_raw": lraw,
            "target_map_num": tmn,
            "note": note,
            "geom": unary_union(parts),
            "is_partial": (lc == "120"),
        }
        if lc is None:
            unlabeled_items.append(item)
        else:
            grouped[(tmn or MAP_NUM, lc)].append(item)

    # Assemble final parcels (dissolving multi-part merges cleanly)
    parcels_out = []
    parcels_geom = []
    for (mn, lc), items in sorted(grouped.items(), key=lambda kv: (int(kv[0][0]), _natkey(kv[0][1]))):
        merged_g = G.clean_polygonal(unary_union([it["geom"] for it in items]))
        polys = [merged_g] if isinstance(merged_g, Polygon) else [p for p in merged_g.geoms if isinstance(p, Polygon)]
        notes = []
        seen_n = set()
        for it in items:
            if it["note"] and it["note"] not in seen_n:
                seen_n.add(it["note"])
                notes.append(it["note"])
        # Preserve canonical raw label (prefer exact map label when single; combine when merged)
        raws = list(dict.fromkeys(it["lot_raw"] for it in items if it["lot_raw"]))
        lot_raw = raws[0] if len(raws) == 1 else " & ".join(raws)
        is_partial = any(it["is_partial"] for it in items)
        note_str = "; ".join(notes)
        for p_idx, poly in enumerate(polys):
            rec = {
                "lot_canon": lc,
                "lot_raw": lot_raw,
                "map_acres": None,
                "is_partial": is_partial or (len(polys) > 1),
                "note": note_str,
                "rings": _poly_to_rings(poly),
            }
            if mn != MAP_NUM:
                rec["target_map_num"] = mn
            parcels_out.append(rec)
            parcels_geom.append((poly, mn, lc, note_str))

    for it in unlabeled_items:
        g = G.clean_polygonal(it["geom"])
        polys = [g] if isinstance(g, Polygon) else [p for p in g.geoms if isinstance(p, Polygon)]
        for poly in polys:
            parcels_out.append({
                "lot_canon": None,
                "lot_raw": None,
                "map_acres": None,
                "is_partial": False,
                "note": it["note"],
                "rings": _poly_to_rings(poly),
            })
            parcels_geom.append((poly, MAP_NUM, None, it["note"]))

    out_json = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "parcels": parcels_out,
    }
    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_path, "w") as f:
        json.dump(out_json, f)

    # Reconcile against 2022 roll (Map 8 + Camp Etna Map 9)
    calc_by_key = defaultdict(float)
    for poly, mn, lc, _ in parcels_geom:
        if lc is not None:
            calc_by_key[(mn, lc)] += _utm_acres(poly, tf)

    matched_m8 = sorted(lc for (mn, lc) in calc_by_key if mn == MAP_NUM and lc in exp_lots)
    missing_m8 = sorted(set(exp_lots.keys()) - set(matched_m8), key=_natkey)
    extra_m8 = sorted({lc for (mn, lc) in calc_by_key if mn == MAP_NUM and lc not in exp_lots}, key=_natkey)
    outliers = []
    for lc in matched_m8:
        tac = exp_lots[lc][0]["taxacres"]
        cac = calc_by_key[(MAP_NUM, lc)]
        if tac and tac > 0:
            ratio = cac / tac
            if ratio < 0.65 or ratio > 1.40:
                outliers.append((lc, round(cac, 2), tac, round(ratio, 3), exp_lots[lc][0]["owner"][:32]))

    # Render QA overlay M08_verified.png
    qsc = 1.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for poly, mn, lc, _ in parcels_geom:
        pts = np.array([[x * qsc, y * qsc] for x, y in poly.exterior.coords], dtype=np.int32)
        if lc is None:
            col = (100, 100, 240)       # red = unlabeled
        elif mn == "9":
            col = (240, 200, 90)        # cyan = Map 9 (Camp Etna)
        elif lc not in exp_lots:
            col = (0, 165, 255)         # orange = not in 2022 roll (e.g. 5-1 on 2026 roll)
        else:
            tac = exp_lots[lc][0]["taxacres"]
            cac = calc_by_key[(mn, lc)]
            if tac and tac > 0 and (cac / tac < 0.65 or cac / tac > 1.40):
                col = (90, 225, 255)    # yellow = area-ratio outlier
            else:
                col = (110, 215, 110)   # green = exact 2022 roll match
        cv2.fillPoly(overlay, [pts], col)
        for h in poly.interiors:
            hpts = np.array([[x * qsc, y * qsc] for x, y in h.coords], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (160, 40, 0), 1)
    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)
    for poly, mn, lc, _ in parcels_geom:
        rp = poly.representative_point()
        cx, cy = int(rp.x * qsc), int(rp.y * qsc)
        lbl = f"M{mn}-{lc}" if mn != MAP_NUM else (lc if lc else "UNK")
        fsc = 0.32 if poly.area < 800 else 0.40
        cv2.putText(blended, lbl, (cx - 9, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, fsc, (0, 0, 140), 1, cv2.LINE_AA)

    banner = (
        f"M08 Verified: {len(parcels_out)} polys | {sum(1 for p in parcels_out if p['lot_canon'])} labeled | "
        f"M8 roll22={len(matched_m8)}/{len(exp_lots)} | M9(Camp Etna)={len(m9_recs)} accts (009-001=30.0ac, 48 leased) | "
        f"outliers={len(outliers)}"
    )
    cv2.rectangle(blended, (40, 2), (1700, 26), (255, 255, 255), -1)
    cv2.putText(blended, banner, (48, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (10, 10, 10), 1, cv2.LINE_AA)
    qa_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(qa_png, blended)

    # Print summary
    uniq_m8 = len({lc for (mn, lc) in calc_by_key if mn == MAP_NUM})
    print(f"Wrote {out_path}")
    print(f"Wrote {qa_png}")
    print(f"Dropped faces: {dropped_count}")
    print(f"Final parcel records: {len(parcels_out)} (labeled={sum(1 for p in parcels_out if p['lot_canon'])}, "
          f"unlabeled={sum(1 for p in parcels_out if not p['lot_canon'])}, M8_uniq={uniq_m8}, M9={int(('9','1') in calc_by_key)})")
    print(f"Matched 2022 roll (Map 8): {len(matched_m8)}/{len(exp_lots)}")
    print(f"Extra M8 labels not in 2022 roll ({len(extra_m8)}): {extra_m8}")
    print(f"Missing 2022 roll accounts ({len(missing_m8)}):")
    for lc in missing_m8:
        r = exp_lots[lc][0]
        print(f"  {lc:10s} raw={r['map_lot_raw']:14s} ac={str(r['taxacres']):6s} val={r['total_value']:7d} situs={str(r['situs_addr'] or ''):20s} owner={r['owner'][:34]}")
    print(f"Map 9 / Camp Etna check: 9-1 calc={calc_by_key[('9','1')]:.2f} ac vs 009-001 tax={m9_by_lot['1']['taxacres']} ac "
          f"(total M9 accts={len(m9_recs)}, $0 land={sum(1 for r in m9_recs if (r['land_value'] or 0)==0)})")
    print(f"Area-ratio outliers (<0.65 or >1.40, count={len(outliers)}):")
    for row in outliers:
        print(f"  {row[0]:10s} calc={row[1]:6.2f} ac  tax={row[2]:6.2f} ac  ratio={row[3]:.3f}  owner={row[4]}")


if __name__ == "__main__":
    main()
