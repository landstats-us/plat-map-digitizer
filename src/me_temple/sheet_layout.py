"""Reconstructed 3x3 sheet layout for the Temple rural tax maps (R1..R9).

There is NO index sheet. The grid was reconstructed from the per-sheet MATCH-LINE
adjacency labels + neighbour-town names read off every edge of all 9 rural sheets and
cross-validated for symmetry (all 14 cardinal sheet-to-sheet adjacencies are mutually
symmetric, so a BFS from any anchor yields this unique arrangement). Maine north is UP
on every sheet.

Grid (col 0 = WEST, col increases EAST; row 0 = NORTH, row increases SOUTH):

    row0 (N):   R1   R2   R3      AVON / MT. BLUE STATE PARK along the top; STRONG at NE
    row1   :    R4   R5   R6      WELD/PERKINS PLT on the W; STRONG/FARMINGTON on the E
    row2 (S):   R7   R8   R9      WILTON along the bottom; FARMINGTON at SE

The matchlines are HARD CUTS: a property straddling a seam is split and renumbered on
each sheet (e.g. "Total of R1-2, R4-1, R5-51 & R7-2 = 3294 AC"), so adjacent sheets do
NOT duplicate parcels -- placing each cell correctly makes the split pieces abut.

The grid is only a relative-placement PRIOR (topology + ordering). Because the sheets
are drawn at DIFFERENT scales (R1=500', R5=800', etc.), each cell has its OWN
real-world size (from that sheet's scale + drawn extent); the absolute
scale/rotation/offset come from the global cousub fit in georeference.py, and each
sheet is finally clipped to its grid cell so the tiling is seamless.
"""
from __future__ import annotations

# sheet -> (col, row).  col in {0,1,2} (W->E); row in {0,1,2} (N->S).
GRID = {
    "R1": (0, 0), "R2": (1, 0), "R3": (2, 0),
    "R4": (0, 1), "R5": (1, 1), "R6": (2, 1),
    "R7": (0, 2), "R8": (1, 2), "R9": (2, 2),
}

N_COLS = 3
N_ROWS = 3

# Outer town borders per cell edge (for QA / README; not used by the geometry).
BORDER_TOWNS = {
    "R1": {"north": "MT. BLUE STATE PARK / AVON", "west": "WELD"},
    "R2": {"north": "AVON"},
    "R3": {"north": "AVON", "east": "STRONG"},
    "R4": {"west": "WELD / PERKINS PLANTATION"},
    "R6": {"east": "STRONG / FARMINGTON"},
    "R7": {"west": "WASHINGTON PLANTATION", "south": "WILTON"},
    "R8": {"south": "WILTON"},
    "R9": {"east": "FARMINGTON", "south": "WILTON"},
}


def col_row(sheet: str):
    return GRID[sheet]
