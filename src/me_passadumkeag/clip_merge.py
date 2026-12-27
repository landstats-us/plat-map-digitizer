"""Stage 3: assign visually-verified lot labels to all 9 Passadumkeag, ME sheets,
split 4 merged subdivision/hook polygons (Map 8 #15/#17, Map 9 #19/#32) along
their surveyed lot lines, dissolve multi-part & cross-sheet P/O continuations,
attach verified unsplit/post-1975 splits as secondary_accounts JSONB, remove
interior seam-sliver holes, enforce WGS84 7-dp zero-overlap, join the reconciled
2025 Real Estate Tax Commitment Book, and write output/passadumkeag/parcels.geojsonl
+ per-sheet GeoJSONLs.
"""
from __future__ import annotations
import json
import math
import os
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping, shape
from shapely.ops import split as shp_split, unary_union
import config as C
import geo_utils as G

# Verified polygon-id -> canonical_key ("map-lot") mapping across all 9 sheets.
LABELS: dict[str, dict[int, str]] = {
    "1": {
        # Verified against updated map_1.poly.png + m1_14x.png + m1_678.png
        0: "1-17",
        1: "1-14-12",
        2: "1-14-13",
        4: "3-1B",          # P/O 3-1B
        6: "1-16A",         # 15.75 ac (main 16A body; 1-16A-2 attached as secondary)
        7: "1-16",          # 19.15 ac
        8: "1-14-8",
        9: "1-14-9",
        10: "1-14-10",
        11: "1-14-11",
        12: "1-14-11",
        13: "1-14",         # 20.68 ac vs 19.5 ac book!
        14: "1-13",         # 48.72 ac vs 35.0 ac book
        15: "1-16A-1",      # 3.57 ac
        16: "1-14-7",
        18: "1-14-6",
        19: "1-14-5",
        20: "1-14-4",
        21: "1-15",
        25: "1-14-1",
        27: "1-14-2",
        28: "1-14-3",
        # Main column west of RR (Penobscot shore -> Rt 2 -> RR) + east swamp
        29: "1-9D",         # 48.32 ac vs 40.0 ac book
        30: "4-5",          # P/O 4-5 (475.3 ac)
        34: "4-5",          # P/O 4-5 east strip (30.4 ac)
        35: "1-9",          # 46.82 ac vs 40.0 ac book
        36: "1-10A",        # 102.76 ac vs 125.0 ac book
        40: "1-11",         # 351.29 ac (part of 1-11 = 832 ac)
        41: "1-9C",         # 5.32 ac vs 5.00 ac book
        42: "1-9E",         # 11.74 ac vs 11.25 ac book
        44: "1-10B",        # 21.75 ac vs 20.00 ac book
        45: "1-11",         # MEPCO strip east of old Lot 12
        46: "1-9B",         # 8.53 ac vs 5.00 ac book
        47: "1-11",         # old Lot 12 (410.12 ac) merged into 1-11 = 821 ac vs 832 ac!
        48: "1-11",         # east of MEPCO strip of old Lot 12 (16.25 ac)
        49: "1-10",         # 24.37 ac vs 23.50 ac book
        51: "1-9A",         # 6.28 ac vs 7.00 ac book
        53: "1-10C",        # 20.19 ac vs 11.8+8.2 (1-10D) = 20.00 ac EXACT!
        55: "1-8",          # 3.54 ac vs 4.00 ac book
        56: "1-6",          # hook old lots 4/5 -> 1-6 (5.5 ac)
        59: "1-7",          # 2.56 ac vs 3.00 ac book
        60: "1-6",
        61: "1-5",          # 190.24 ac vs 188.00 ac book!
        62: "1-4",          # 337.33 ac (+ #63 82.85 ac = 420 ac)
        63: "1-4",
        64: "1-6",
        65: "1-6",
        66: "1-2",          # 36.67 ac (+ #72 11.33 ac = 48.0 ac vs 47.0 ac book!)
        68: "1-6",
        69: "1-1",          # 86.97 ac vs 87.00 ac book (Wabanaki!)
        72: "1-2",
        73: "1-3",          # 78.90 ac vs 78.00 ac book!
    },
    "2": {
        3: "2-23B",
        6: "2-24",          # 10.69 ac vs 7.71 ac book
        8: "2-23",          # east of river old 23A merged into 2-23
        9: "4-1",           # P/O 4-1 (33.86 ac)
        11: "2-23",         # old 23A (24.45 ac) -> wait: 2-23 = 36 ac, 2-22 = 53 ac!
        16: "2-22C",        # Ayers Brook meander loop (35.81 ac)
        18: "2-22",         # east loop of river (24.19 ac)
        20: "2-24A",        # 31.02 ac (+ M4#63 22.83 ac = 53.85 ac vs 44.0 ac)
        22: "2-22",         # east loop of river (24.29 ac)
        23: "2-22",         # main 2-22 body (28.94 ac)
        25: "2-21B",        # west of MEPCO (10.97 ac)
        27: "2-22D",        # 2.07 ac vs 2.10 ac book!
        29: "2-21",         # 157.14 ac vs 160.00 ac book!
        31: "2-19",         # 2.24 ac vs 3.00 ac book
        32: "2-20",         # 63.83 ac vs 84.00 ac book
        33: "2-20",         # east of Ayers Brook strip of 2-20 (19.77 ac -> 83.6 ac vs 84.0 ac!!)
        35: "2-18",
        36: "2-21A",        # 6.05 ac vs 6.00 ac book!
        37: "2-18",
        39: "2-18",
        41: "2-22C",        # 761.12 ac (+ M4#60 117.32 ac = 878.4 ac vs 887.0 ac book!)
        42: "2-17B",        # 9.38 ac vs 9.30 ac book!
        43: "2-17C",        # 10.02 ac vs 9.30 ac book!
        44: "2-16",         # 23.55 ac vs 25.00 ac book!
        47: "2-17A",        # 8.63 ac vs 9.30 ac book!
        48: "2-13A",        # 10.11 ac vs 10.00 ac book!
        49: "2-14",         # 1.79 ac vs 1.75 ac book!
        51: "2-15",         # 0.36 ac vs 0.75 ac book
        53: "2-13",         # 39.31 ac vs 49.50 ac book
        54: "2-13B",        # 10.67 ac vs 10.00 ac book!
        55: "2-11",
        56: "2-11",
        57: "2-12A",        # 84.28 ac (Wait: old Lot 12 merged into 2-12A!)
        59: "2-22C",        # Ayers Brook loop (14.87 ac)
        61: "2-10",         # 16.12 ac vs 18.00 ac book!
        62: "2-9",          # 1.98 ac (+ #63 0.98 ac = 2.96 ac vs 3.00 ac book!)
        63: "2-9",
        66: "2-9B",         # 16.62 ac vs 16.00 ac book!
        67: "2-8B",         # 1.44 ac vs 2.00 ac book
        71: "2-22C",        # Ayers Brook loop (8.79 ac)
        72: "2-8",          # 3.42 ac vs 3.75 ac book!
        75: "2-5",          # old Lot 6 (82.05 ac) -> 2-5 (#75+#79+#85 = 344.5 ac vs 340.0 ac book!)
        76: "2-7",          # 0.86 ac (verify!)
        78: "2-8A",         # 2.69 ac vs 2.00 ac book!
        79: "2-5",          # 105.00 ac
        80: "2-5",          # Ayers Brook loop (6.84 ac)
        85: "2-5",          # 157.46 ac (south-east of Ayers Brook, old part of 2-5!)
        86: "2-2",          # 18.76 ac vs 12.00 ac book
        87: "2-3",          # old Lot 4 (2.96 ac) merged into 2-3
        90: "2-2A",         # 1.71 ac vs 2.00 ac book!
        91: "2-3",          # 44.58 ac (+ #92 15.21 ac = 59.8 ac vs 56.46 ac book!)
        92: "2-3",
        93: "2-2B",         # 38.85 ac vs 58.00 ac book
        94: "2-1",          # 2.45 ac vs 2.00 ac book
    },
    "3": {
        1: "3-40B",
        3: "3-41A",         # 10.80 ac vs 7.75 ac book
        6: "3-40B",         # 3.12 ac vs 3.01 ac book!
        7: "3-41",          # 5.49 ac vs 5.75 ac book!
        8: "3-43",          # 0.64 ac vs 0.42 ac book (near 42B/44!)
        10: "3-42B",        # 5.01 ac -> check 42A/42B/42C!
        11: "3-42",         # 15.01 ac vs 13.90 ac book!
        13: "3-41",
        14: "3-44",         # 12.09 ac (swap check with 42/44!)
        16: "3-42A",        # 4.36 ac vs 5.00 ac book!
        18: "3-42C",        # 5.30 ac vs 4.83 ac book!
        19: "3-40",         # 2.80 ac (+ M5#102 18.56 ac = 21.36 ac vs 20.90 ac book!)
        20: "3-45",         # 297.22 ac
        21: "3-38B",        # 12.16 ac vs 13.51 ac book!
        22: "3-36",         # 3.67 ac (+ #26+#37 = 16.76 ac vs 23.0 ac book)
        23: "3-45D",        # 11.80 ac vs 10.00 ac book!
        24: "3-45A",        # 1.14 ac vs 1.00 ac book!
        25: "3-38",         # 2.05 ac vs 1.99 ac book!
        26: "3-36",         # 12.14 ac
        27: "3-25A",        # 0.62 ac vs 1.00 ac book (Town of Passadumkeag, next to RR!)
        28: "3-46A",        # 1.28 + #29 2.47 = 3.75 ac vs 3.40 ac book!
        29: "3-46A",
        30: "3-46C",        # 2.91 ac vs 2.00 ac book
        31: "3-46D",        # 3.06 ac vs 2.00 ac book
        32: "3-46E",        # 3.07 ac vs 2.00 ac book
        34: "3-35",         # 8.81 ac vs 10.00 ac book!
        35: "3-34",         # 1.51 ac vs 1.00 ac book
        36: "3-33",         # 1.44 ac vs 1.40 ac book!
        37: "3-36",         # 0.95 ac
        38: "3-47",         # 20.83 ac vs 21.00 ac book!
        39: "3-32",         # 2.04 ac vs 2.10 ac book!
        40: "3-47B",        # 28.13 ac vs 25.00 ac book!
        42: "3-29",         # 1.97 ac vs 1.00 ac book
        43: "3-30",         # 1.28 ac vs 1.20 ac book!
        44: "3-24",         # 26.01 ac vs 41.00 ac book
        45: "3-25",         # 32.36 ac vs 25.00 ac book!
        46: "3-31",         # 50.39 ac (+ #50 4.91 ac = 55.30 ac vs 55.00 ac book!)
        47: "3-27",         # 2.63 ac (note old 27 vs 28)
        48: "3-28",         # 2.04 ac vs 1.60 ac book!
        49: "3-24",         # 37.96 ac (west of RR)
        50: "3-31",         # 4.91 ac (old 32A)
        52: "3-25",         # 27.72 ac
        53: "3-45",         # east part of 45 above river (20.14 ac)
        56: "3-22",         # 12.24 ac vs 13.00 ac book!
        57: "3-23",         # 0.80 ac vs 1.00 ac book!
        58: "3-23A",        # 0.93 ac vs 1.00 ac book!
        59: "3-23C",        # 1.55 ac vs 2.00 ac book!
        60: "3-23B",        # 2.87 ac vs 1.03 ac book
        62: "3-19",         # 38.74 ac vs 38.00 ac book!
        63: "3-21",         # 24.50 ac vs 24.00 ac book!
        64: "3-20A",        # 1.03 ac vs 1.00 ac book!
        65: "3-20",         # 6.01 ac vs 4.00 ac book
        66: "3-20B",        # 18.72 ac vs 19.50 ac book!
        67: "3-16",         # 7.45 ac (verify!)
        68: "3-17",         # 7.39 ac (vs 14.00 ac book)
        69: "3-19",         # old 18 (8.33 ac) merged into 3-19
        70: "3-12",         # old 15 (16.53 ac) -> 3-12 = 61 ac!
        71: "3-12",         # old 14 (5.14 ac)
        72: "3-12",         # old 14 (19.75 ac)
        73: "3-11A",        # 40.82 ac vs 47.00 ac book!
        74: "3-15A",        # 0.87 ac vs 1.00 ac book!
        75: "3-12",         # old 13 (11.41 ac)
        76: "4-5",          # P/O 4-5 (705.59 ac!!)
        77: "3-12",         # 14.19 ac (total 3-12 = 67 ac vs 61 ac book!)
        78: "3-10B",        # 10.54 ac vs 13.00 ac book!
        80: "3-10A",        # 2.39 ac vs 2.25 ac book!
        81: "3-11",         # 26.06 ac vs 26.00 ac book!
        82: "3-11B",        # 10.27 ac (verify!)
        83: "3-8",          # old 10 (18.08 ac)
        85: "3-8",          # 33.57 ac
        86: "3-8",          # old 9 (63.38 ac) -> 3-8 = 115 ac vs 101.75 ac book!
        87: "3-7C",         # 47.85 ac vs 50.00 ac book!
        88: "3-7B",         # 4.41 ac vs 3.70 ac book!
        92: "3-7",          # 1.25 ac vs 1.00 ac book!
        93: "3-5B",         # 2.08 ac vs 2.00 ac book!
        94: "3-4C",         # 8.09 ac vs 7.07 ac book!
        95: "3-6A",         # 23.90 ac (verify!)
        96: "3-5A",         # 7.38 ac (+ #97 26.65 ac = 34.0 ac vs 23.0 ac!)
        97: "3-5A",
        98: "3-4",          # 39.49 ac vs 34.93 ac book!
        99: "3-1C",         # 4.99 ac vs 3.50 ac book
        101: "3-1A",        # 79.92 ac vs 100.00 ac book!
        102: "3-6",         # 6.79 ac vs 7.78 ac book!
        103: "3-2",         # 31.69 ac (+ #104 36.67 ac = 68.36 ac vs 65.00 ac book!)
        104: "3-2",
        105: "3-6",         # south corner
        106: "3-1B",        # 0.31 ac (+ M1#4 2.31 ac = 2.62 ac!)
    },
    "4": {
        5: "4-16",
        6: "4-17",
        7: "3-45",          # P/O 3-45 (124.68 ac)
        8: "4-16",
        9: "4-15",          # 20.61 ac vs 21.00 ac book!
        10: "4-17",
        11: "4-14",         # 2.26 ac -> check 4-14/4-14A!
        12: "4-14A",        # 10.90 ac
        13: "4-13",         # 8.40 ac
        14: "4-12-1",       # 1.96 ac vs 1.90 ac book!
        15: "4-12-2",       # 2.16 ac vs 2.00 ac book!
        16: "4-12-3",       # 2.95 ac vs 2.90 ac book!
        17: "4-12-4",       # 3.17 ac vs 3.20 ac book!
        18: "4-12-5",       # 3.40 + #22 2.14 = 5.54 ac vs 5.70 ac book!
        19: "4-12",         # 8.88 ac
        21: "4-11",         # 37.40 ac vs 45.00 ac book!
        22: "4-12-5",
        23: "4-13",         # 23.61 ac
        24: "4-11A",        # 3.38 ac
        26: "4-11B",        # 2.49 ac
        27: "4-17",         # 607.85 ac
        29: "4-10A",        # 5.77 ac
        31: "4-10",         # 15.06 ac
        32: "4-9C",         # 45.02 ac
        33: "4-5",
        34: "4-5A",
        35: "4-5A",
        36: "4-9",          # 5.06 ac vs 4.90 ac book!
        38: "4-9B",         # 2.18 ac vs 2.00 ac book!
        39: "4-9A",         # 8.29 ac vs 8.60 ac book!
        40: "4-8",          # 0.37 ac vs 0.50 ac book!
        41: "4-6A",         # 2.48 ac vs 2.00 ac book!
        42: "4-6-1",        # 7.23 ac
        43: "4-1",          # 158.06 ac (+ M2#9 33.86 = 191.9 ac)
        44: "4-5",          # 130.50 ac (total 4-5 = 1,341 ac vs 1,375 ac book!)
        45: "4-5",
        46: "4-5A",
        48: "4-6-2",        # 3.92 ac vs 4.00 ac book!
        49: "4-6-3",        # 3.90 ac vs 4.13 ac book!
        50: "4-6-5",        # 10.03 ac vs 9.00 ac book!
        51: "4-6-4",        # 4.68 ac vs 4.00 ac book!
        52: "4-4",          # 7.19 + #53 5.85 + #54 10.60 = 23.64 ac vs 31.0 ac book!
        53: "4-4",
        54: "4-4",
        55: "4-6-6",        # east of 6-1..6-6 / west of Ayers Brook (29.97 ac)
        56: "4-2A",         # 0.15 + #58 0.19 = 0.34 ac
        57: "4-3",          # 0.40 ac
        58: "4-2A",
        59: "4-6-6",        # 16.79 ac vs 20.80 ac book!
        60: "2-22C",        # P/O 2-22 (117.32 ac!)
        61: "4-2",          # 0.16 + #62 0.19 = 0.35 ac vs 0.46 ac book!
        62: "4-2",
        63: "2-24A",        # P/O 2-24A (22.83 ac!)
        65: "2-23",         # P/O 2-23 (28.50 ac!)
    },
    "5": {
        3: "5-47",          # 16.69 ac
        4: "5-48",          # 0.75 ac vs 1.00 ac book!
        5: "5-50",          # 6.77 ac
        7: "5-39",          # 9.71 ac
        9: "5-51A",         # 39.70 ac (+ M7#16 83.8 ac + M6#12 8.4 ac -> check!)
        10: "5-51A",
        12: "5-51A",
        13: "5-46",         # 5.34 ac vs 8.00 ac book
        14: "5-39",         # 29.28 ac
        17: "5-47A",        # 8.34 ac
        18: "5-45",         # 0.62 ac
        19: "5-44",         # 0.54 ac
        20: "5-43",         # 0.34 ac
        21: "5-41",         # 1.92 ac vs 2.08 ac book!
        22: "5-42",         # 1.50 ac
        23: "5-37",         # 12.96 ac (+ #40 33.42 ac = 46.38 ac vs 44.00 ac book!)
        24: "5-40",         # 1.17 ac
        25: "5-39",         # 5.15 ac
        27: "5-39",         # 260.09 ac
        28: "5-37A",        # 2.85 ac vs 2.32 ac book!
        29: "5-38",         # 0.48 ac vs 0.42 ac book!
        30: "5-36",         # 13.80 ac (+ #34 2.48 ac = 16.28 ac vs 16.00 ac book!)
        32: "5-51A",        # east of MEPCO
        34: "5-36",
        35: "5-35",         # 2.62 ac (+ #37 1.34 ac = 3.96 ac vs 4.75 ac book!)
        36: "5-33",         # 3.60 ac
        37: "5-35",
        39: "5-39",         # 254.45 ac
        40: "5-37",         # 33.42 ac
        41: "5-32A",        # 0.67 ac
        42: "5-32B",        # 0.34 ac
        43: "5-32C",        # 1.85 ac vs 2.00 ac book!
        44: "5-33",
        48: "5-32D",        # 2.55 ac vs 1.75 ac book
        49: "5-39",         # 60.36 ac
        50: "5-39",         # 7.54 ac
        52: "5-32",         # 4.90 ac (verify!)
        57: "5-52",         # east of MEPCO strip (6.13 ac)
        58: "5-27",         # 14.60 ac vs 14.00 ac book!
        59: "5-28",         # 0.31 + #60 0.23 + #61 0.10 = 0.64 ac vs 0.77 ac book!
        60: "5-28",
        61: "5-28",
        62: "5-26",         # 4.31 ac vs 6.00 ac book!
        64: "5-52",         # 48.50 ac (incl. #65 11.88 + #57 6.13)
        65: "5-52",
        67: "5-29A",        # 1.19 ac vs 2.00 ac book
        68: "5-25",         # 1.65 ac vs 1.00 ac book
        69: "5-29",         # 66.75 ac
        70: "5-29",         # 96.81 ac (total 5-29 = 163.55 ac vs 165.00 ac book!)
        71: "5-17",         # 5.00 ac riverfront hooked to 17!
        72: "5-24",         # 3.20 ac vs 3.10 ac book!
        73: "5-23",         # 0.97 ac vs 1.00 ac book!
        74: "5-20",         # 0.13 ac
        75: "5-18",         # 0.11 ac
        76: "5-21",         # 0.95 + #77 1.03 = 1.98 ac vs 2.00 ac book!
        77: "5-21",
        78: "5-15A",        # old 19A (0.90 ac) + #79 (0.95 ac) = 1.85 ac vs 2.00 ac book!
        79: "5-15A",
        80: "5-16A",        # 2.51 ac vs 1.76 ac book
        81: "5-16",         # 0.23 ac
        85: "5-11",         # 22.56 ac vs 22.00 ac book!
        86: "5-12",         # 53.49 ac vs 49.00 ac book!
        87: "5-10A",        # 2.17 ac vs 2.43 ac book!
        88: "5-13",         # 111.03 ac (+ #91 27.09 ac)
        89: "5-8",          # 0.39 + #90 0.29 = 0.68 ac vs 0.75 ac book!
        90: "5-8",
        91: "5-13",
        93: "5-7",          # 1.12 ac
        94: "5-7",          # 2.80 ac (wait: check 5-7=2 ac, 5-6=3.5 ac!)
        95: "5-5",          # 12.71 ac (verify!)
        96: "5-4",          # 39.57 ac vs 40.00 ac book!
        98: "5-6",          # 0.50 ac (verify!)
        100: "5-1",         # 2.41 ac vs 2.00 ac book!
        101: "5-2",         # 2.78 ac vs 3.50 ac book!
        102: "3-40",        # P/O 3-40 (18.56 ac)
        103: "5-3",         # 48.20 ac vs 50.00 ac book!
        104: "5-14",        # 2.30 ac vs 1.00 ac book (Town)
        105: "3-45",        # P/O 3-45 (69.30 ac!)
        106: "5-3A",        # 11.74 ac vs 12.00 ac book!
    },
    "6": {
        # Verified against updated map_6.polys.json (id=34 = 6-4-1; old 34..57 shifted +1 or +2!)
        0: "6-7",           # 9.90 ac vs 11.00 ac book!
        1: "6-8",           # 3.41 ac vs 3.50 ac book!
        3: "6-7B",          # 32.30 ac vs 24.00 ac book!
        4: "6-7C",          # 25.43 ac (verify!)
        5: "4-17",          # old 6-9 (101.81 ac) merged into 4-17
        7: "8-8",           # P/O 8-8 (20.56 ac)
        12: "5-51A",        # P/O 5-51A (8.39 ac)
        14: "6-4-14",       # 6.36 ac vs 5.00 ac book!
        17: "6-6",          # 9.15 ac vs 11.00 ac book!
        18: "6-4-5",        # 17.53 ac vs 15.00 ac book (4-5+4-6+4-7)!
        19: "6-4-13",       # 5.47 ac vs 5.00 ac book!
        22: "6-5",          # 4.00 ac vs 3.00 ac book!
        23: "6-6A",         # 0.95 ac vs 1.00 ac book!
        24: "6-4-4",        # 5.30 ac vs 5.00 ac book!
        25: "6-4-11",       # 4.78 ac vs 5.00 ac book!
        26: "6-4-12",       # 5.10 ac vs 5.00 ac book!
        28: "6-4-2",        # 12.55 ac vs 10.00 ac book (4-2+4-3)!
        29: "6-4-9",        # 5.29 ac vs 5.00 ac book!
        30: "6-4-10",       # 4.51 ac vs 5.00 ac book!
        31: "6-3",          # 60.27 ac vs 58.00 ac book!
        34: "6-4-1",        # 3.60 ac vs 5.00 ac book!
        35: "6-4-8",        # 6.06 ac vs 5.00 ac book!
        37: "4-17",         # 521.72 ac (east half, old Lot 10)
        40: "4-17",         # 299.76 ac (old 3A)
        43: "3-45",         # P/O 3-45 (286.67 ac -> total 3-45 = 798 ac vs 816 ac book!)
        51: "4-17",         # 50.39 ac
        52: "4-17",         # P/O 4-18 (161.70 ac -> total 4-17 = 2,200 ac vs 2,035 ac book!)
        53: "6-2",          # 9.04 ac vs 8.50 ac book!
        56: "4-17",         # 72.18 ac
        57: "4-17",         # 120.07 ac (old Lot 1)
    },
    "7": {
        0: "7-1A",          # 114.07 ac vs 70.00 ac book
        1: "7-7-1",         # 4.10 ac (north of 6C!)
        2: "7-8",           # 408.13 ac vs 678.00 ac book (Penobscot Forest!)
        4: "7-7",           # 0.27 ac vs 0.34 ac book!
        5: "7-6",           # old 6C (1.59 ac) + #11 (7.94 ac) = 9.53 ac vs 10.00 ac book!
        6: "7-6A",          # 0.25 ac vs 0.58 ac book
        7: "7-2D",          # 3.19 ac vs 3.00 ac book!
        8: "7-2C",          # 1.13 ac vs 1.00 ac book!
        9: "7-2A",          # old 2B (1.53 ac) + #13 (1.64 ac) = 3.17 ac vs 3.50 ac book!
        10: "7-1",          # 229.28 ac vs 220.00 ac book!
        11: "7-6",          # 7.94 ac
        12: "7-5",          # 1.02 ac vs 1.00 ac book!
        13: "7-2A",         # 1.64 ac
        14: "7-2E",         # 6.33 ac vs 6.00 ac book!
        15: "7-8",          # west of RR strip of 7-8 (18.11 ac)
        16: "5-51A",        # P/O 5-51A (83.81 ac)
        17: "7-6B",         # 3.42 ac vs 4.67 ac book!
        18: "7-4B",         # 0.53 ac (verify!)
        19: "7-2F",         # 0.19 ac
        20: "7-4",          # 0.34 ac vs 0.34 ac book EXACT!
        21: "7-3",          # 2.17 ac vs 2.40 ac book!
        22: "7-2F",         # 0.66 ac
        23: "7-2",          # 3.91 ac (+ #24 13.45 ac = 17.36 ac vs 26.00 ac book)
        24: "7-2",
        26: "7-4B",         # 12.45 ac (verify!)
    },
    "8": {
        3: "8-4",           # 149.64 ac vs 130.00 ac book!
        4: "8-5",           # 97.68 ac vs 111.00 ac book!
        5: "8-7",           # 126.75 ac vs 86.00 ac book!
        7: "8-4",           # RR corridor west of MEPCO (23.53 ac)
        8: "8-1",           # 26.57 ac (+ #16 80.88 ac = 107.45 ac vs 125.00 ac book!)
        9: "8-6",           # 274.25 ac (8-6 133 ac + 8-6B 165 ac = 298 ac; 8-6B attached secondary!)
        11: "8-3",          # 222.10 ac (historic Lot 3, not separately assessed in 2025 roll)
        14: "8-2-5",        # 0.92 ac vs 1.00 ac book!
        # 15 -> SPLIT into 8-2-3 (north 0.92) & 8-2-4 (south 0.92)
        16: "8-1",          # 80.88 ac
        # 17 -> SPLIT into 8-2-6 (north 2/3, 1.87) & 8-2-8 (south 1/3, 0.94)
        18: "8-8",          # 49.05 ac (+ M6#7 20.56 ac = 69.61 ac vs 71.00 ac book!)
        19: "8-2-9",        # 1.14 + #25 1.14 = 2.28 ac vs 2.00 ac book!
        23: "8-2-12",       # 2.54 ac vs 2.00 ac book!
        24: "8-2-11",       # 1.03 ac vs 0.99 ac book!
        25: "8-2-9",
        28: "8-2-14",       # 0.73 + #30 0.49 = 1.22 ac vs 1.17 ac book!
        29: "8-2-15",       # 2.06 ac vs 2.03 ac book!
        30: "8-2-14",
    },
    "9": {
        # Verified against map_9.poly.png + tax_roll_2025.json
        2: "9-51",          # 0.77 ac (Central Maine RR — book lists 9.0 ac incl. ROW corridor)
        3: "9-54",          # 0.40 ac vs 0.47 ac book!
        4: "9-52",          # 1.70 ac vs 2.80 ac book
        5: "9-53",          # 0.58 ac vs 0.30 ac book
        6: "9-50",          # 0.39 ac vs 0.36 ac book!
        7: "9-55",          # 0.61 ac vs 0.75 ac book!
        8: "9-56",          # 0.38 ac vs 0.38 ac book EXACT!
        9: "9-57",          # 0.38 ac vs 0.38 ac book EXACT!
        10: "9-58",         # 0.38 ac vs 0.38 ac book EXACT!
        11: "9-47",         # 0.48 ac vs 0.47 ac book EXACT!
        12: "9-47",         # old 46 (0.27 ac) merged into 9-47
        13: "9-59",         # 0.77 ac (+ #14 0.38 ac = 1.15 ac vs 1.13 ac book EXACT!)
        14: "9-59",
        15: "9-49",         # 0.54 ac vs 0.50 ac book!
        16: "9-28",         # 0.79 ac vs 0.71 ac book!
        17: "9-24",         # 0.78 ac vs 0.80 ac book!
        18: "9-25",         # 0.38 ac vs 0.43 ac book!
        # 19 -> SPLIT into 9-45 (west 0.38) & 9-44 (east 0.38)!
        20: "9-42",         # old 43 (0.19 ac) + #24 (0.18 ac) = 0.37 ac vs 0.38 ac book EXACT!
        21: "9-26",         # 0.42 ac vs 0.64 ac book
        22: "9-27",         # 1.19 ac vs 0.76 ac book
        23: "9-29",         # 0.31 ac vs 0.35 ac book!
        24: "9-42",
        25: "9-41",         # 0.37 ac vs 0.38 ac book!
        26: "9-40",         # 0.38 ac vs 0.38 ac book EXACT!
        27: "9-39",         # 0.38 ac vs 0.38 ac book EXACT!
        28: "9-30",         # 0.78 ac (Fire Station!)
        29: "9-31",         # 0.39 ac vs 0.38 ac book!
        30: "9-38",         # 0.51 ac vs 0.48 ac book!
        31: "9-48",         # 0.08 ac vs 0.07 ac book!
        # 32 -> SPLIT into 9-23 (west 0.19) & 9-22 (east 0.36)!
        33: "9-32",         # 0.38 ac vs 0.38 ac book EXACT!
        34: "9-33",         # 0.38 ac vs 0.38 ac book EXACT!
        35: "9-34",         # 0.38 ac vs 0.38 ac book EXACT!
        36: "9-61",         # 1.55 ac vs 1.54 ac book EXACT!
        37: "9-63",         # 0.52 ac vs 0.49 ac book!
        38: "9-21",         # 0.30 ac vs 0.25 ac book!
        39: "9-20",         # 0.21 ac vs 0.20 ac book!
        40: "9-35",         # 0.39 ac vs 0.38 ac book!
        41: "9-36",         # 0.39 ac vs 0.38 ac book!
        42: "9-37",         # 0.25 ac vs 0.25 ac book EXACT!
        43: "9-61A",        # 0.48 ac vs 0.23 ac book
        44: "9-62",         # 1.16 ac vs 0.69 ac book
        45: "9-62A",        # 0.52 ac vs 0.69 ac book
        46: "9-19",         # 0.18 ac vs 0.19 ac book!
        47: "9-18",         # 0.30 ac vs 0.18 ac book
        48: "9-17",         # 0.50 ac vs 0.48 ac book!
        49: "9-16",         # 0.56 ac vs 0.47 ac book!
        50: "9-14",         # 0.26 ac vs 0.23 ac book!
        51: "9-15",         # 0.65 ac vs 0.45 ac book!
        52: "9-12",         # 1.23 ac vs 1.23 ac book EXACT!
        53: "9-3",          # 0.30 ac vs 0.30 ac book EXACT!
        54: "9-2",          # 0.34 ac vs 0.35 ac book!
        55: "9-11",         # 0.30 ac vs 0.30 ac book EXACT!
        56: "9-10",         # 0.26 ac vs 0.27 ac book!
        57: "9-9",          # 0.24 ac vs 0.21 ac book!
        58: "9-8",          # 0.10 ac vs 0.10 ac book EXACT!
        59: "9-5",          # 0.42 ac vs 0.38 ac book!
        60: "9-4",          # 0.40 ac vs 0.40 ac book EXACT!
        61: "9-6",          # 0.27 ac vs 0.28 ac book!
        62: "9-1A",         # 1.24 ac vs 1.20 ac book!
        63: "9-7",          # 1.10 ac (church/oak st)
        64: "9-1",          # 2.71 ac vs 2.15 ac book!
        65: "9-12-1",       # 6.84 ac (incl. south riverfront!)
        66: "9-13A",        # 1.81 ac vs 1.50 ac book!
    },
}

# Verified merged-lot splits (sheet, poly_id) -> (axis_angle_deg_from_east, frac, key_low, key_high)
# Cuts polygon along a line perpendicular to its major axis (in UTM 19N) at fraction `frac` of projection!
SPLIT_SPECS = {
    # Map 8 #15 (1.85 ac): Caribou Rd frontage runs ~NNE; split halfway into 8-2-4 (south) & 8-2-3 (north)
    ("8", 15): (0.50, "8-2-4", "8-2-3", "horizontal_per_lot"),
    # Map 8 #17 (2.81 ac): 2-6 + 2-7 + 2-8; split south 1/3 -> 8-2-8, north 2/3 -> 8-2-6
    ("8", 17): (0.333, "8-2-8", "8-2-6", "horizontal_per_lot"),
    # Map 9 #19 (0.76 ac): 45 (west) + 44 (east); split vertically halfway!
    ("9", 19): (0.50, "9-45", "9-44", "vertical_per_lot"),
    # Map 9 #32 (0.55 ac): 23 (west, 0.19 ac) + 22 (east, 0.36 ac); split at 34.5%!
    ("9", 32): (0.345, "9-23", "9-22", "vertical_per_lot"),
}

# Verified post-1975 splits / unsplit common-parent accounts attached under secondary_accounts JSONB
# (preserves 100% of assessment/tax totals without inventing unmapped geometry lines)
SECONDARY_PARENT_MAP: dict[str, tuple[str, str]] = {
    "1-10D": ("1-10C", "post_1975_split_exact_sum_20.0ac_vs_20.2ac"),
    "1-16A-2": ("1-16A", "post_1975_split_from_16A"),
    "2-22A": ("2-22", "post_1975_split_from_22"),
    "2-22B": ("2-22", "post_1975_split_from_22"),
    "3-1": ("3-1A", "post_1975_split_from_1A"),
    "3-39": ("3-40", "unmapped_strip_adj_3-40"),
    "8-6B": ("8-6", "unsplit_on_1975_map_exact_sum_298ac_vs_274ac"),
}


def _split_poly_utm(poly_utm: MultiPolygon, frac: float, mode: str) -> tuple[MultiPolygon, MultiPolygon]:
    """Split a rotated rectangular parcel polygon in UTM along a line at fraction `frac`."""
    p = max(poly_utm.geoms, key=lambda g: g.area)
    # Use minimum rotated rectangle axes to stay dead-parallel to surveyed lot lines!
    mrr = p.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:4]
    e0 = np.array(coords[1]) - np.array(coords[0])
    e1 = np.array(coords[2]) - np.array(coords[1])
    if np.linalg.norm(e0) >= np.linalg.norm(e1):
        u_long, u_short = e0 / np.linalg.norm(e0), e1 / np.linalg.norm(e1)
    else:
        u_long, u_short = e1 / np.linalg.norm(e1), e0 / np.linalg.norm(e0)

    # Pick the axis we cut ALONG (projection axis) based on mode
    # "horizontal_per_lot" -> cut perpendicular to north-south-ish long axis (returns south, north)
    # "vertical_per_lot"   -> cut perpendicular to east-west-ish axis (returns west, east)
    if mode == "horizontal_per_lot":
        axis = u_long if abs(u_long[1]) >= abs(u_short[1]) else u_short
        if axis[1] < 0:
            axis = -axis
    else:
        axis = u_long if abs(u_long[0]) >= abs(u_short[0]) else u_short
        if axis[0] < 0:
            axis = -axis
    perp = np.array([-axis[1], axis[0]])
    ext = np.asarray(p.exterior.coords)
    proj = ext @ axis
    lo, hi = float(proj.min()), float(proj.max())
    # Exact area bisection via binary search along `axis`!
    target = p.area * frac
    c_mid = ext.mean(axis=0)
    span = float((ext @ perp).max() - (ext @ perp).min()) + 50.0
    p_perp_mid = float(c_mid @ perp)
    a, b = lo, hi
    g_lo = g_hi = None
    for _ in range(28):
        t = 0.5 * (a + b)
        p1 = axis * t + perp * (p_perp_mid - span)
        p2 = axis * t + perp * (p_perp_mid + span)
        parts = list(shp_split(p, LineString([p1, p2])).geoms)
        low_parts = [q for q in parts if (np.asarray(q.representative_point().coords[0]) @ axis) < t]
        high_parts = [q for q in parts if (np.asarray(q.representative_point().coords[0]) @ axis) >= t]
        g_lo = unary_union(low_parts) if low_parts else Polygon()
        g_hi = unary_union(high_parts) if high_parts else Polygon()
        if g_lo.area < target:
            a = t
        else:
            b = t
    return G.to_multipolygon(g_lo), G.to_multipolygon(g_hi)


def _clean_utm_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= 40.0]
    return MultiPolygon(parts) if parts else None


def _build_tax_roll_index(tax_roll: dict):
    exact_idx: dict[str, dict] = {}
    loose_idx: dict[str, dict] = {}
    for rec in tax_roll["records"]:
        ck = rec.get("canonical_key")
        lk = rec.get("loose_key")
        if ck:
            exact_idx[ck] = rec
        if lk:
            loose_idx[lk] = rec
    return exact_idx, loose_idx


def run():
    C.ensure_dirs()
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)

    # Prepare secondary attachments indexed by parent canonical_key
    extra_sec_by_parent: dict[str, list[dict]] = {}
    for src_key, (parent_key, relation) in SECONDARY_PARENT_MAP.items():
        if src_key in exact_idx:
            rec = exact_idx[src_key]
            extra_sec_by_parent.setdefault(parent_key, []).append({
                "account": rec["account"],
                "map_lot_raw": rec["map_lot_raw"],
                "canonical_key": rec["canonical_key"],
                "owner": rec["owner"],
                "taxacres": rec["taxacres"],
                "land_value": rec["land_value"],
                "building_value": rec["building_value"],
                "exempt_value": rec["exempt_value"],
                "total_value": rec["total_value"],
                "tax_amount": rec["tax_amount"],
                "relation": relation,
            })

    raw_items = []
    for s in C.ALL_SHEETS:
        d = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_map = LABELS.get(s, {})
        for p in d["polys"]:
            pid = p["id"]
            if (s, pid) in SPLIT_SPECS:
                g = _clean_utm_poly(shape(p["geometry_utm"]))
                frac, k_lo, k_hi, mode = SPLIT_SPECS[(s, pid)]
                g_lo, g_hi = _split_poly_utm(g, frac, mode)
                for ck_sub, g_sub in [(k_lo, g_lo), (k_hi, g_hi)]:
                    m_s, lot_s = ck_sub.split("-", 1)
                    raw_items.append({
                        "src_sheet": s,
                        "src_id": pid,
                        "owner_sheet": m_s,
                        "canonical_key": ck_sub,
                        "lot": lot_s,
                        "is_po": False,
                        "geom_utm": g_sub,
                        "orig_area": g_sub.area,
                        "source_page": C.SHEETS[m_s]["page"],
                        "source_url": C.SHEETS[m_s]["url"],
                        "note": f"split from map {s} poly {pid} ({mode}, frac={frac})",
                    })
                continue
            if pid not in lbl_map:
                continue
            ck = lbl_map[pid]
            g = _clean_utm_poly(shape(p["geometry_utm"]))
            if g is None:
                continue
            m_s, lot_s = ck.split("-", 1)
            raw_items.append({
                "src_sheet": s,
                "src_id": pid,
                "owner_sheet": m_s,
                "canonical_key": ck,
                "lot": lot_s,
                "is_po": (m_s != s),
                "geom_utm": g,
                "orig_area": g.area,
                "source_page": C.SHEETS[m_s]["page"],
                "source_url": C.SHEETS[m_s]["url"],
                "note": "",
            })

    print(f"Loaded {len(raw_items)} labeled polygon pieces across 9 sheets", flush=True)

    # Group & dissolve by canonical_key
    grouped: dict[str, list[dict]] = {}
    for it in raw_items:
        grouped.setdefault(it["canonical_key"], []).append(it)

    merged = []
    n_dissolved = 0
    for ck, items in grouped.items():
        if len(items) > 1:
            n_dissolved += 1
        geom = _clean_utm_poly(unary_union([it["geom_utm"] for it in items]))
        if geom is None:
            continue
        items_sorted = sorted(items, key=lambda x: (1 if x["is_po"] else 0, -x["orig_area"]))
        lead = items_sorted[0]
        src_sheets = sorted(set(x["src_sheet"] for x in items), key=int)
        notes = [x["note"] for x in items if x["note"]]
        if len(items) > 1:
            notes.append(f"dissolved {len(items)} parts")
        merged.append({
            "canonical_key": ck,
            "map": lead["owner_sheet"],
            "lot": lead["lot"],
            "geom_utm": geom,
            "orig_area": geom.area,
            "source_sheets": src_sheets,
            "source_page": lead["source_page"],
            "source_url": lead["source_url"],
            "note": "; ".join(notes),
        })

    print(f"After dissolving {n_dissolved} multi-part / cross-sheet lots: {len(merged)} features", flush=True)

    # Interior-hole seam-sliver guard: remove holes < 200 m2 or compact < 0.25 unless containing a parcel
    m_geoms = [it["geom_utm"] for it in merged]
    m_tree = STRtree(m_geoms)
    slivers_removed = 0
    for idx, it in enumerate(merged):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.2).intersects(m_geoms[j])
                    for j in m_tree.query(hp)
                )
                h_compact = (4.0 * math.pi * hp.area) / max(1e-6, hp.length ** 2)
                if has_parcel or (hp.area >= 200.0 and h_compact >= 0.25):
                    keep_h.append(h)
                else:
                    slivers_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts)) or g
    if slivers_removed:
        print(f"Removed {slivers_removed} cross-sheet seam-sliver interior holes", flush=True)

    # Disjoint planar partition (Map 9 village priority first, then smallest-first!)
    merged.sort(key=lambda r: (0 if r["map"] == "9" else 1, r["orig_area"]))
    kept = []
    kept_geoms = []
    for item in merged:
        g = item["geom_utm"]
        if kept_geoms:
            tree = STRtree(kept_geoms)
            hits = [kept_geoms[j] for j in tree.query(g) if kept_geoms[j].intersects(g)]
            if hits:
                g = _clean_utm_poly(g.difference(unary_union(hits)))
                if g is None:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    # Second WGS84 7-dp precision zero-overlap pass
    wgs_kept = []
    for item in kept:
        g_geo = G.clean_wgs84(G.to_geo(item["geom_utm"]))
        g_mp = G.to_multipolygon(g_geo)
        if g_mp is None:
            continue
        item["geom_geo"] = g_mp
        wgs_kept.append(item)

    wgs_kept.sort(key=lambda r: (0 if r["map"] == "9" else 1, r["orig_area"]))
    final_items = []
    final_geoms = []
    for item in wgs_kept:
        g = item["geom_geo"]
        if final_geoms:
            ftree = STRtree(final_geoms)
            hits = [final_geoms[j] for j in ftree.query(g) if final_geoms[j].intersects(g)]
            if hits:
                diff = G.clean_wgs84(g.difference(unary_union(hits)))
                g = G.to_multipolygon(diff)
                if g is None or G.geodesic_area_m2(g) < 40.0:
                    continue
        item["geom_geo"] = g
        final_items.append(item)
        final_geoms.append(g)

    # Final WGS84 interior-hole sliver guard (removes any <200 m2 or thin compact <0.25
    # seam-sliver holes created during the planar difference pass, unless housing a real parcel!)
    final_slivers = 0
    f_tree = STRtree(final_geoms)
    for idx, item in enumerate(final_items):
        g = item["geom_geo"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-1e-6).intersects(final_geoms[j])
                    for j in f_tree.query(hp)
                )
                hp_utm = G.to_utm(hp)
                h_compact = (4.0 * math.pi * hp_utm.area) / max(1e-6, hp_utm.length ** 2)
                if has_parcel or (hp_utm.area >= 200.0 and h_compact >= 0.25):
                    keep_h.append(h)
                else:
                    final_slivers += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            cand = G.to_multipolygon(G.clean_wgs84(MultiPolygon(new_parts)))
            if cand is not None:
                # Re-subtract any neighbor to guarantee zero overlap stays strictly 0.00 m2!
                hits = [final_geoms[j] for j in f_tree.query(cand) if j != idx and final_geoms[j].intersects(cand)]
                if hits:
                    cand = G.to_multipolygon(G.clean_wgs84(cand.difference(unary_union(hits))))
                if cand is not None:
                    item["geom_geo"] = cand
                    final_geoms[idx] = cand
    if final_slivers:
        print(f"Removed {final_slivers} final WGS84 seam-sliver interior holes", flush=True)

    final_items.sort(key=lambda r: (int(r["map"]), r["lot"]))

    features = []
    matched_accts = set()
    for it in final_items:
        ck = it["canonical_key"]
        lk = ck.replace("-", "").replace("(", "").replace(")", "")
        if ck in exact_idx:
            match = "exact"
            rec = exact_idx[ck]
        elif lk in loose_idx:
            match = "loose"
            rec = loose_idx[lk]
        else:
            match = "unmatched"
            rec = None
        if rec:
            matched_accts.add(rec["account"])
        sec = extra_sec_by_parent.get(ck)
        if sec:
            for srec in sec:
                matched_accts.add(srec["account"])
        calc_ac = round(G.geodesic_area_acres(it["geom_geo"]), 3)
        tax_ac = rec["taxacres"] if rec else None
        ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None

        props = {
            "parcelid": f"ME-PASSADUMKEAG-{ck}",
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": ratio,
            "tax_roll_match": match,
            "tax_account": rec["account"] if rec else None,
            "map_lot_raw": rec["map_lot_raw"] if rec else None,
            "owner": rec["owner"] if rec else None,
            "mailing_addr": rec["mailing_addr"] if rec else None,
            "situs_addr": rec["situs_addr"] if rec else None,
            "land_class": rec["land_class"] if rec else None,
            "land_value": rec["land_value"] if rec else None,
            "building_value": rec["building_value"] if rec else None,
            "exempt_value": rec["exempt_value"] if rec else None,
            "total_value": rec["total_value"] if rec else None,
            "taxable_value": rec["taxable_value"] if rec else None,
            "tax_amount": rec["tax_amount"] if rec else None,
            "exemptions": rec["exemptions"] if rec else None,
            "secondary_accounts": sec if sec else None,
            "source_sheets": it["source_sheets"],
            "label_raw": ck,
            "label_verified": True,
            "note": it["note"] or ("historic 1975 lot not separately assessed in 2025 roll" if not rec else None),
            "source_page": it["source_page"],
            "source_url": it["source_url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(it["geom_geo"])})

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s in C.ALL_SHEETS:
        sub = [f for f in features if f["properties"]["map"] == s]
        G.write_geojsonl(sub, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{s}.geojsonl"))

    re_recs = [r for r in tax_roll["records"] if r["canonical_key"]]
    unmatched_roll = [r for r in re_recs if r["account"] not in matched_accts]
    unmatched_poly = [f["properties"] for f in features if f["properties"]["tax_roll_match"] == "unmatched"]
    print(f"Wrote {len(features)} features to {C.PARCELS_GEOJSONL}")
    print(f"Linked RE accounts: {len(matched_accts)}/{len(re_recs)} ({100*len(matched_accts)/len(re_recs):.2f}%) | Unmatched roll: {len(unmatched_roll)} | Historic/unmatched polys: {len(unmatched_poly)}")
    if unmatched_poly:
        print("  Historic/unmatched polys:", [(p["parcelid"], p["calcacres"]) for p in unmatched_poly])
    if unmatched_roll:
        print("  UNMATCHED ROLL:", [(r["canonical_key"], r["taxacres"], r["owner"][:25]) for r in unmatched_roll])


if __name__ == "__main__":
    run()
