"""Reconstructed 15-sheet layout for the Leeds Sewall property maps.

There is NO index sheet, so the grid was reconstructed from the per-sheet MATCH-LINE
adjacency labels + neighbour-town names (read off every edge of all 15 sheets and
cross-validated for symmetry). Maine north is UP on every sheet.

Grid (col 0 = WEST, col increases EAST; row 0 = SOUTH tip, row increases NORTH):

    row5 (N):            13   14
    row4:          11    12   15
    row3:           8     9   10
    row2:           5     6    7
    row1:           2     3    4
    row0 (S):             1

West column (2,5,8,11,13) rides the Androscoggin River = Leeds/TURNER & /GREENE line;
east column (4,7,10,12,15,14) borders MONMOUTH / WAYNE; sheet 1 is the narrow south
tip (GREENE on the SW diagonal, MONMOUTH on the east); 13/14 hit the LIVERMORE /
LIVERMORE FALLS line at the north. Sheet 1 sits under the 3|4 seam so it is placed at
the east-of-centre column. The grid is only a relative-placement PRIOR; the absolute
scale/rotation/offset come from the global cousub fit in georeference.py, and each
sheet is finally clipped to the Voronoi cell of its centre (seamless tiling).
"""
from __future__ import annotations

# sheet -> (col, row).  col in {0,1,2}; row 0 (south) .. 5 (north).
GRID = {
    "1": (1.5, 0),
    "2": (0, 1), "3": (1, 1), "4": (2, 1),
    "5": (0, 2), "6": (1, 2), "7": (2, 2),
    "8": (0, 3), "9": (1, 3), "10": (2, 3),
    "11": (0, 4), "12": (1, 4), "15": (2, 4),
    "13": (0, 5), "14": (1, 5),
}

N_COLS = 3
N_ROWS = 6


def col_row(sheet: str):
    return GRID[sheet]
