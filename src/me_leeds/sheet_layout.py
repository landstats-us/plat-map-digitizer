"""Reconstructed 14-sheet base grid + 1 inset sheet for the Leeds Sewall maps.

Maps 1-14 are uniform 1" = 500 +/- ft photogrammetric sheets arranged in 6 rows.
Map 15 is an INSET detail sheet at 1" = 200 +/- ft (2.5x zoom) of the Map 12
Androscoggin Lake north shore (Lakeshore Drive); it is registered directly onto
Map 12 (not placed in the 500-ft grid).

Base grid (col 0 = WEST, col increases EAST; row 0 = SOUTH tip, row increases NORTH):

    row5 (N):            13   14
    row4:          11    12
    row3:           8     9   10
    row2:           5     6    7
    row1:           2     3    4
    row0 (S):             1
"""
from __future__ import annotations

# base 500-ft sheets -> (col, row). col in {0,1,2}; row 0 (south) .. 5 (north).
GRID = {
    "1": (1.5, 0),
    "2": (0, 1), "3": (1, 1), "4": (2, 1),
    "5": (0, 2), "6": (1, 2), "7": (2, 2),
    "8": (0, 3), "9": (1, 3), "10": (2, 3),
    "11": (0, 4), "12": (1, 4),
    "13": (0, 5), "14": (1, 5),
}

N_COLS = 3
N_ROWS = 6


def col_row(sheet: str):
    return GRID[sheet]
