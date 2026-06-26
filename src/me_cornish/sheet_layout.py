"""Rural sheet grid layout for Cornish, reconstructed from the Index sheet.

The Index shows the town divided into two N->S columns of rural sheets (the OCR'd
R-x label positions + matchlines confirm it):

    col 0 = West        col 1 = East
    row 0 (N):  R01          R02
    row 1:      R04          R03
    row 2:      R05          R06
    row 3 (S):  R08          R07

Like Parsonsfield, there are no GCPs/index coordinates, so absolute inter-sheet
placement is reconstructed: each sheet fills one cell of this 2-col x 4-row grid and
the mosaic is fit to the cousub bounding box (georeference.py). The 2x4 cell aspect
(~0.64) closely matches the town bbox (~0.61), so the directional distortion is small.
"""
from __future__ import annotations

N_COLS = 2
N_ROWS = 4

# sheet -> (col, row). col: 0=W, 1=E ; row: 0=N .. 3=S
RURAL_GRID = {
    "R01": (0, 0), "R02": (1, 0),
    "R04": (0, 1), "R03": (1, 1),
    "R05": (0, 2), "R06": (1, 2),
    "R08": (0, 3), "R07": (1, 3),
}
