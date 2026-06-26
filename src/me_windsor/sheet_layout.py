"""Windsor tax-map sheet layout, verified from the Index sheet + per-sheet
neighbor/matchline labels.

Rural sheets tile the town as a regular 3-column x 4-row grid (North at top):

    col:     West    Center   East
    row 0(N): R10     R11      R12
    row 1:    R09     R08      R07
    row 2:    R04     R05      R06
    row 3(S): R03     R02      R01

Cross-checks (from neighbor labels read off the sheets):
  R01 (row3,E): S=Whitefield, E=Jefferson, W=R02, N=R06   -> SE corner  OK
  R05 (row2,C): N=R08, W=R04, E=R06, S=R02 (U-1 inset)             OK
  R10 (row0,W): NW corner, N=Vassalboro/China, neighbor R11        OK

Urban enlargement sheets (1in=100ft) are blow-ups of village clusters:
  U01 main Four-Corners village (Rte 32 x Rte 105), within R05/R08 area (town center)
  U02 adjacent to U01
  U03/U04/U05 northern villages shown as insets on R10 (China Rd / Weeks Mills area)
"""
RURAL_GRID = {
    "R10": (0, 0), "R11": (1, 0), "R12": (2, 0),
    "R09": (0, 1), "R08": (1, 1), "R07": (2, 1),
    "R04": (0, 2), "R05": (1, 2), "R06": (2, 2),
    "R03": (0, 3), "R02": (1, 3), "R01": (2, 3),
}
N_COLS, N_ROWS = 3, 4

# which town edges each rural sheet touches (for boundary-based refinement)
EDGE_TOUCH = {
    "R10": ("N", "W"), "R11": ("N",), "R12": ("N", "E"),
    "R09": ("W",), "R08": (), "R07": ("E",),
    "R04": ("W",), "R05": (), "R06": ("E",),
    "R03": ("S", "W"), "R02": ("S",), "R01": ("S", "E"),
}

# Approximate urban-sheet village location as a fraction of the town bbox
# (x: 0=west,1=east ; y: 0=south,1=north). Refined later if matchable.
URBAN_FRAC = {
    "U01": (0.50, 0.42),   # central Four Corners
    "U02": (0.46, 0.46),
    "U03": (0.40, 0.86),   # northern insets (China Rd / Weeks Mills)
    "U04": (0.34, 0.84),
    "U05": (0.30, 0.88),
}
