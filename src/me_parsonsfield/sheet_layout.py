"""Rural sheet grid layout for Parsonsfield (no index map / GCPs exist).

Parsonsfield's cousub is a near-rectangle, north-up, ~11.9 km E-W x 15.1 km N-S
(W/H 0.78), irregular only along the north (Ossipee River) edge. The 21 rural
sheets (landscape, ~1.65 aspect) tile it best as a 3-column x 7-row grid
(cell aspect ~1.8). Row 0 = north (the river row), row 6 = south (NEWFIELD line);
col 0 = west (PORTER/EFFINGHAM), col 2 = east (CORNISH).

Positions are reconstructed from matchline edge-labels (download/edge_ocr) + sheet
content (river = north, ponds, boundary curvature) + the geography of the
neighbouring towns. This is the project's biggest source of absolute-placement
uncertainty and is refined against the cousub overlay in georeference.py QA.
"""
from __future__ import annotations

N_COLS = 3
N_ROWS = 7

# sheet -> (col, row).  col: 0=W..2=E ; row: 0=N..6=S
RURAL_GRID = {
    # row 0 (north / Ossipee River, HIRAM)
    "R1": (0, 0), "R2": (1, 0), "R3": (2, 0),
    # row 1
    "R6": (0, 1), "R5": (1, 1), "R7": (2, 1),
    # row 2
    "R4": (0, 2), "R8": (1, 2), "R13": (2, 2),
    # row 3
    "R9": (0, 3), "R10": (1, 3), "R12": (2, 3),
    # row 4
    "R11": (0, 4), "R15": (1, 4), "R14": (2, 4),
    # row 5
    "R17": (0, 5), "R16": (1, 5), "R20": (2, 5),
    # row 6 (south / NEWFIELD)
    "R18": (0, 6), "R19": (1, 6), "R21": (2, 6),
}

# Urban (U*) sheets are higher-zoom insets of village centres already covered by
# the rural tiling; they are not part of the area-covering base fabric (including
# them would double-cover). They are placed for the detail layer in georeference.py
# by where they fall within the rural mosaic. (col,row) = approximate rural cell.
URBAN_NEAR = {
    # filled in once rural placement is verified; default centre if unknown
}
