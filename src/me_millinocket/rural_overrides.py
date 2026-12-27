"""Visually verified polygon-to-lot mappings for large rural sheets (R01-R08) and R07_INSET.

Verified directly against qa/millinocket/R0*_rural_large.png and R07_INSET_raw_polys.png
cross-checked against FY27 (4-1-26) Real Estate Tax Commitment Book acreages.
"""
from __future__ import annotations

# (sheet, raw_large_id) -> lot label on that sheet (multiple parts with same sheet+lot dissolve!)
RURAL_LARGE_LOT_MAP: dict[str, dict[int, str]] = {
    "R01": {
        0: "21", 1: "21", 2: "21", 3: "21", 4: "21", 5: "21",
        7: "21", 8: "21", 9: "21", 12: "14", 13: "21", 18: "17-A",
        6: "10",
    },
    "R04": {
        0: "4", 6: "4",
        1: "9", 3: "9", 4: "9", 9: "9", 10: "9", 13: "9",
        2: "5-7", 7: "5-7", 11: "5-7", 14: "5-7",
        5: "8",
        12: "2", 15: "2", 16: "2",
        8: "93",
        17: "18",
    },
    "R05": {
        0: "4", 1: "4", 6: "4", 8: "4", 9: "4", 13: "4", 14: "4", 16: "4", 17: "4", 18: "4",
        2: "3",
        5: "11",
        7: "6",
        10: "5",
        3: "8", 4: "8",
    },
    "R06": {
        0: "1",
        1: "3",
        3: "1-2",
        4: "1-3",
        # id=2 is Ferguson Lake water (skipped)
    },
    "R07": {
        0: "5", 1: "5", 2: "5", 3: "5", 4: "5", 5: "5", 7: "5", 8: "5", 12: "5", 14: "5",
        9: "5",
        11: "5-1",
        18: "5-2",
        # Map R07 huge western timber blocks (0,2,4,5,7,12,14) to R04-9 (Cassidy Timberlands) via cross-sheet key below!
    },
    "R08": {
        0: "1-2", 1: "1-2", 4: "1-2",
        5: "3",
        6: "3-1",
        12: "6",
        19: "6-A",
        3: "10",
        7: "10-A",
    },
}

# Cross-sheet overrides where polygons on sheet A legally belong to an account on sheet B
RURAL_LARGE_CROSS_SHEET: dict[tuple[str, int], tuple[str, str]] = {
    # R07 western/northern timber blocks (0, 1, 2, 3, 4, 5, 7, 8, 12, 14) belong to R04-9 Cassidy Timberlands (2,322 ac)!
    **{("R07", i): ("R04", "9") for i in (0, 1, 2, 3, 4, 5, 7, 8, 12, 14)},
    # R05 west side of Millinocket Stream belongs to R06-1 Our Katahdin (1,225 ac)!
    ("R05", 3): ("R06", "1"),
    ("R05", 4): ("R06", "1"),
    # R02 east of West Branch Penobscot River -> R06-1 Our Katahdin
    ("R02", 0): ("R06", "1"),
    ("R02", 1): ("R01", "21"),
}

# Visually verified R07_INSET polygon id -> R07 lot (skipping road ribbons 7, 9 and Dolby Pond islands 22, 27, 28)
R07_INSET_LOT_MAP: dict[int, str] = {
    26: "3-1", 25: "3-2", 24: "3-3", 23: "3-4", 21: "3-5",
    17: "3-6", 18: "3-7", 19: "3-8", 16: "3-9", 15: "3-10",
    14: "3-11", 11: "3-12", 12: "3-12", 8: "3-13", 3: "3-14",
    5: "3-15", 0: "3-16", 1: "3-18", 4: "3-19", 10: "3-20",
    13: "3-21", 20: "3-22", 6: "3-23", 2: "3-24",
}
