"""Reconstructed sheet layout for Livermore, read off the Index sheet.

The Index (data/livermore/pdfs/Livermore 2025 Index.pdf) draws the whole town N-up
and labels where each rural sheet R-1..R-14 sits, plus the two urban-blow-up clusters.
Neighbours: JAY (N), CANTON & HARTFORD (W), TURNER (S), LEEDS (SE), LIVERMORE FALLS
(E/NE) and the Androscoggin River down the east side.

INDEX_LABEL_FRAC[sheet] = (fx_east, fy_from_top): the sheet-label centre as a fraction
of the town's axis-aligned UTM bounding box (fx grows EAST, fy grows SOUTH). These are
hand-read from a 10x10 grid overlaid on the Index map area (a reviewed lookup -- OCR of
the tiny "R-x" labels on the compressed Index scan is unreliable). They are PRIORS:
georeference.py refines a single global rotation + translation by maximising the count
of settled lots that land inside the cousub, then clips each sheet to the Voronoi cell
of its (refined) centre so the tiling is seamless.
"""
from __future__ import annotations

# rural sheet -> (fx_east, fy_from_top) within the town UTM bbox
INDEX_LABEL_FRAC = {
    "R12": (0.556, 0.156),
    "R13": (0.407, 0.263),
    "R11": (0.704, 0.317),
    "R14": (0.222, 0.392),
    "R09": (0.432, 0.457),
    "R10": (0.704, 0.468),
    "R08": (0.235, 0.554),
    "R06": (0.593, 0.629),
    "R07": (0.259, 0.661),
    "R05": (0.864, 0.672),
    "R03": (0.593, 0.812),
    "R04": (0.889, 0.833),
    "R02": (0.346, 0.876),
    "R01": (0.556, 0.974),
}

# Urban blow-up sheets cluster over two villages (refined per-sheet by chamfer in
# assemble.py). West cluster = Brettuns Pond village (drawn on R07); Central/East
# cluster = Round/Long/Bog Pond village (drawn on R09). The exact per-sheet centres
# are solved by chamfer-matching each U sheet's road/shore network to the placed R
# fabric, seeded by its cluster centre.
URBAN_CLUSTER_FRAC = {
    "west":    (0.259, 0.661),   # ~ R07
    "central": (0.470, 0.470),   # ~ R09 (Round/Long Pond)
}
# initial cluster membership (refined/overridden by chamfer); filled after inspecting
# which R sheet references each U sheet.
URBAN_MEMBERSHIP = {
    **{f"U{n:02d}": "west" for n in range(1, 13)},      # U01..U12  (Brettuns village)
    **{f"U{n:02d}": "central" for n in range(13, 29)},   # U13..U28  (Round/Long Pond village)
}
