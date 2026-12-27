"""Reconstructed sheet layout for Livermore, read off the UTM-registered 2026 Index map.

The Index (data/livermore/pdfs/Livermore 2026 Index.pdf) was registered to TIGER 2024
cousub + water (EPSG:26919) with 0.88 px (~9 m) mean boundary error. See
qa/livermore/ref_views/Index_utm_grid.png and the four zoomed cluster crops:
  * u_south_grid.png       -- U01..U06 along Route 4 south of Brettuns Pond (on R02)
  * u_brettuns_grid.png    -- U07..U12 around Brettuns Pond (on R07)
  * u_round_long_grid.png  -- U13..U24 around Round & Long Ponds (on R09/R10/R11/R13)
  * u_ne_grid.png          -- U25..U28 at the NE Livermore Falls border (on R12)

These UTM coordinates are PRIORS; place_tiger.py refines each sheet's (cx, cy, theta)
at true plot scale against TIGER roads + water + town boundary (and placed rural linework
for the urban sheets).
"""
from __future__ import annotations

# rural sheet -> approx (easting_m, northing_m) in EPSG:26919 from Index_utm_grid.png
RURAL_PRIOR_UTM = {
    "R01": (403800.0, 4912300.0),
    "R02": (401200.0, 4913900.0),
    "R03": (404000.0, 4914700.0),
    "R04": (407000.0, 4914700.0),
    "R05": (406700.0, 4917100.0),
    "R06": (404200.0, 4917200.0),
    "R07": (401200.0, 4916600.0),
    "R08": (400300.0, 4919100.0),
    "R09": (402500.0, 4920000.0),
    "R10": (405600.0, 4919900.0),
    "R11": (405300.0, 4922200.0),
    "R12": (403700.0, 4924300.0),
    "R13": (402000.0, 4922500.0),
    "R14": (400300.0, 4921200.0),
}

# urban sheet -> approx (easting_m, northing_m) in EPSG:26919 from the 4 zoomed cluster grids
URBAN_PRIOR_UTM = {
    # South / Route 4 corridor (R02)
    "U01": (400150.0, 4913200.0),
    "U02": (400200.0, 4913650.0),
    "U03": (400300.0, 4914050.0),
    "U04": (400350.0, 4914450.0),
    "U05": (400450.0, 4914800.0),
    "U06": (400500.0, 4915150.0),
    # Brettuns Pond village (R07)
    "U07": (400150.0, 4915300.0),
    "U08": (400400.0, 4915750.0),
    "U09": (399950.0, 4916050.0),
    "U10": (400150.0, 4916600.0),
    "U11": (400900.0, 4916050.0),
    "U12": (400850.0, 4916650.0),
    # Round & Long Ponds (R09 / R10 / R11 / R13)
    "U13": (402750.0, 4920150.0),
    "U14": (403300.0, 4920600.0),
    "U15": (403100.0, 4921150.0),
    "U16": (402950.0, 4921650.0),
    "U17": (402400.0, 4920800.0),
    "U18": (402900.0, 4922150.0),
    "U19": (403450.0, 4921750.0),
    "U20": (404050.0, 4921200.0),
    "U21": (404150.0, 4920750.0),
    "U22": (404250.0, 4920350.0),
    "U23": (404450.0, 4919850.0),
    "U24": (404200.0, 4919200.0),
    # NE village / Livermore Falls border (R12)
    "U25": (405250.0, 4923700.0),
    "U26": (405400.0, 4924150.0),
    "U27": (404950.0, 4924450.0),
    "U28": (404800.0, 4925000.0),
}

# Legacy compatibility for assemble.py (not used by place_tiger.py)
INDEX_LABEL_FRAC = {
    "R12": (0.556, 0.156), "R13": (0.407, 0.263), "R11": (0.704, 0.317),
    "R14": (0.222, 0.392), "R09": (0.432, 0.457), "R10": (0.704, 0.468),
    "R08": (0.235, 0.554), "R06": (0.593, 0.629), "R07": (0.259, 0.661),
    "R05": (0.864, 0.672), "R03": (0.593, 0.812), "R04": (0.889, 0.833),
    "R02": (0.346, 0.876), "R01": (0.556, 0.974),
}
URBAN_CLUSTER_FRAC = {
    "south": (0.21, 0.82),
    "brettuns": (0.24, 0.67),
    "round_long": (0.52, 0.38),
    "ne": (0.68, 0.13),
}
URBAN_MEMBERSHIP = {
    **{f"U{n:02d}": "south" for n in range(1, 7)},
    **{f"U{n:02d}": "brettuns" for n in range(7, 13)},
    **{f"U{n:02d}": "round_long" for n in range(13, 25)},
    **{f"U{n:02d}": "ne" for n in range(25, 29)},
}
