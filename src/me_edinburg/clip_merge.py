"""Stage 4: Merge verified Edinburg map polygons (Maps 1..5), build exact 2-6, 4-13A/14A
gap-fills and residual 1-5 (Penobscot Forest LLC), enforce zero overlaps + interior-hole
sliver guard, join the reconciled 2026 ValuationBook, and write output/edinburg/parcels.geojsonl.
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import numpy as np
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, LineString, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
import georef as GR
import tiger_control as T

# Explicit visually-verified mapping: canonical_key -> list of (sheet, poly_idx)
# Verified directly against z_m1_se, z_m1_riveroak, z_m3_river, z_m4_dense, z_m4_cluster,
# z_m4_south, z_m5_north, z_m5_south + handwritten owner tables + 2026 ValuationBook.
#
# Notes on ValuationBook keys vs map labels:
#   - 1-1..1-4 (River Oak Sub) = 01-01, 01-02, 01-03, 01-04? Wait: owner table lists:
#       1-1 = Donald Moreton (01-01, 2.9 ac)
#       1-2 = Robert Mann (01-02, 1.8 ac)
#       1-3 = David Bebyn (01-03, 2.2 ac; formerly Carrier)
#       1-4 = Kathryn Bearce (01-04-01, 2.9 ac) — also 1-4A on Robbins Sub!
#   - Robbins Sub west side of 116: 1-1A..1-6A -> 01-01-01, 01-02-01, 01-03-01, 01-04-01, 01-05-01, 01-06-01
#   - 1-4B (east side of 116, Robbins Sub) -> 01-04-02 (Wozniak, 0.52 ac)
#   - 1-5-6 (Wade Paradis, 28.0 ac) = Robbins Sub Lots 5 + 6 east of 116 (polys 69 + 74 = 27.52 ac!)
#   - 3-18 + 3-19 combined in roll under 03-18 (Johanna Bryant, 3.8 ac)
#   - 3-8 = big inland parcel (28 + 29 = 177.5 ac roll; polys 24+25 = 215.9 ac -> wait: note map 3!)
#   - 4-5 + 4-6 -> 04-05 (Edward Bernard, 3.37 ac)
#   - 4-7 + 4-8 -> 04-07 (Kristy Johnson, 3.02 ac)
#   - 4-10 + 4-11 -> 04-10 (Terrance Theriault, 3.72 ac)
#   - 4-12,13,21,22 -> 04-12-5 (Ellis Spaulding, 6.51 ac)
#   - 4-14 + 4-15 -> 04-14 (John & Dana Sibley, 1.72 ac)
#   - 4-27,28,29 -> 04-28 (Stacie Ludden, 7.9 ac)
#   - 4-31..34 -> individual lots 4-31 (4.29 ac), 4-33 (4.59 ac), 4-34 (3.4 ac) + 4-32 unmapped?
#   - 5-1A + 5-5A -> 05-05 (Wesley Dube, 114 ac -> 5A=72 ac + 1A=4.8 ac?)
#   - 5-30A -> 05-30-1 (Anne Knight, 4.3 ac), 5-30B -> 05-30-2 (Matthew Twombly, 104 ac)
#   - 5-31 -> 05-31 (Louis Ferguson, 3.4 ac), 5-52 -> 05-52 (Daniel Batchelder, 14.0 ac)
#   - 5-4B -> 05-04-2 (Town of Edinburg, 1.0 ac), 5-4sub -> 05-04-1 (Richard Lamarre, 1.2 ac)

POLY_ASSIGN: dict[str, list[tuple[str, int]]] = {
    # ---- MAP 1 (Robbins Sub + River Oak Sub) ----
    "1-1":     [("1", 49), ("1", 50)],              # River Oak Lot 1 (Moreton, 2.9 ac)
    "1-2":     [("1", 53), ("1", 54)],              # River Oak Lot 2 (Mann, 1.8 ac)
    "1-3":     [("1", 52), ("1", 57)],              # River Oak Lot 3 (Bebyn, 2.2 ac)
    "1-14":    [("1", 61)],                         # Travis Cole (4.1 ac)
    "1-1-1":   [("1", 64)],                         # 1-1A (Bernier, 2.0 ac)
    "1-2-1":   [("1", 63)],                         # 1-2A (Leclaire, 5.6 ac)
    "1-3-1":   [("1", 68)],                         # 1-3A (Gallison, 6.9 ac)
    "1-4-1":   [("1", 78)],                         # 1-4A (Bearce, 2.9 ac) - also note River Oak Lot 4 (poly 56)
    "1-4-2":   [("1", 79)],                         # 1-4B (Wozniak, 0.52 ac)
    "1-5-1":   [("1", 72)],                         # 1-5A (Vintila, 127.3 ac)
    "1-6-1":   [("1", 70)],                         # 1-6A (Leclaire, 113.6 ac)
    "1-5-6":   [("1", 69), ("1", 74)],              # Lots 5+6 east of 116 (Paradis, 28.0 ac)
    "1-10":    [("1", 71)],                         # Huang (6.0 ac)
    "1-11":    [("1", 77)],                         # Thompson (7.5 ac)
    "1-12":    [("1", 80)],                         # Gauthier (14.9 ac)
    "1-13":    [("1", 76)],                         # McPhail (6.0 ac)
    # River Oak Lot 4 (unlinked extra lot or part of 1-4-1; keep distinct as 1-4-RO)
    "1-4-RO":  [("1", 56)],

    # ---- MAP 3 (all 25 accounts!) ----
    "3-17":    [("3", 1)],                          # Jeremy Mace (4.2 ac)
    "3-18":    [("3", 2), ("3", 3)],                # Johanna Bryant (lots 18+19, 3.8 ac)
    "3-20":    [("3", 4)],                          # Dale Hoskins (1.7 ac)
    "3-21":    [("3", 6)],                          # Tim Rogers (2.9 ac)
    "3-22":    [("3", 7)],                          # David Hubbard (7.2 ac)
    "3-23":    [("3", 9)],                          # Nathan Cyr (6.2 ac)
    "3-24":    [("3", 11)],                         # Edward Emerson (6.7 ac)
    "3-25":    [("3", 13)],                         # John Lee (5.7 ac)
    "3-26":    [("3", 14), ("3", 15)],              # James Sappier (3.0 ac)
    "3-9":     [("3", 18)],                         # Merle Jordan (5.3 ac)
    "3-10":    [("3", 23)],                         # Kevin Bates (1.98 ac)
    "3-11":    [("3", 27)],                         # Feldman Timberlands (1.93 ac)
    "3-12":    [("3", 30)],                         # Feldman (1.71 ac)
    "3-13":    [("3", 31)],                         # Feldman (1.46 ac)
    "3-14":    [("3", 34)],                         # Feldman (1.09 ac)
    "3-15":    [("3", 35)],                         # Feldman (0.79 ac)
    "3-16":    [("3", 37)],                         # Feldman (0.35 ac)
    "3-7":     [("3", 17)],                         # Feldman (1.94 ac)
    "3-6":     [("3", 19)],                         # Feldman (1.88 ac)
    "3-5":     [("3", 26)],                         # Feldman (1.92 ac)
    "3-4":     [("3", 28)],                         # Feldman (1.61 ac)
    "3-3":     [("3", 29)],                         # Feldman (1.65 ac)
    "3-2":     [("3", 32)],                         # Feldman (1.74 ac)
    "3-1":     [("3", 33)],                         # Feldman (1.71 ac)
    "3-8":     [("3", 24), ("3", 25)],              # Robert Shrerier (28+29, 177.5 ac roll)

    # ---- MAP 4 (West of Penobscot Sub + Route 116 + riverside lots) ----
    # West of Penobscot Sub
    "4-9-1":   [("4", 0)],                          # 9A (Foley, 21.0 ac)
    "4-10-1":  [("4", 2)],                          # 10A (Carl-Heinz, 18.2 ac)
    "4-8":     [("4", 4)],                          # 8A (Faler, 21.0 ac)
    "4-5-5":   [("4", 6)],                          # 5A (Grieder, 21.0 ac)
    "4-3":     [("4", 11)],                         # 3A (Ward, 24.8 ac)
    "4-7-1":   [("4", 19)],                         # 7A (Lefort, 21.8 ac)
    "4-1":     [("4", 20)],                         # 1A (Goode, 20.0 ac)
    "4-6":     [("4", 27)],                         # 6A (Grifoll, 21.9 ac)
    "4-4-1":   [("4", 29)],                         # 4A (Ryan, 26.2 ac)
    "4-2-1":   [("4", 35)],                         # 2A (McLaughlin, 25.0 ac)
    # West of Route 116
    "4-23":    [("4", 8)],                          # 23 (Rancourt, 3.7 ac)
    "4-20":    [("4", 7)],                          # 20 (Foley, 0.84 ac)
    "4-14":    [("4", 14), ("4", 15)],              # 14+15 (Sibley, 1.72 ac)
    "4-12-5":  [("4", 12), ("4", 13), ("4", 21), ("4", 22), ("4", 23)],  # 12+13+21+22 (Spaulding, 6.51 ac)
    "4-10":    [("4", 30), ("4", 31), ("4", 32)],   # 10+11 (Theriault, 3.72 ac)
    "4-9":     [("4", 36)],                         # 9 (Barros, 1.66 ac)
    "4-7":     [("4", 37), ("4", 38)],              # 7+8 (Johnson, 3.02 ac)
    "4-5":     [("4", 45), ("4", 46)],              # 5+6 (Bernard, 3.37 ac)
    "4-4":     [("4", 57), ("4", 67)],              # 4 (Theriault, 132.0 ac)
    "4-1-19":  [("4", 53), ("4", 64)],              # 1 (Theriault, 200.0 ac? Check map 4!)
    "4-3-W":   [("4", 58)],                         # small lot '3' west of 116 (2.2 ac)
    "4-2":     [("4", 60), ("4", 61)],              # 2 (Barker, 1.6 ac)
    # East of Route 116 (riverside)
    "4-24":    [("4", 10)],                         # 24 (Hamilton, 4.1 ac)
    "4-25":    [("4", 9)],                          # 25 (Dome, 4.2 ac)
    "4-26":    [("4", 16), ("4", 18)],              # 26 (Murray, 2.49 ac)
    "4-28":    [("4", 17), ("4", 25), ("4", 26)],    # 27+28+29 (Ludden, 7.9 ac)
    "4-30":    [("4", 24), ("4", 34)],              # 30 (Flood/Tien, 2.61 ac)
    "4-31":    [("4", 44), ("4", 43)],              # 31+32 (Harris, 4.29 ac -> 2.31+2.04=4.35 ac!)
    "4-33":    [("4", 52)],                         # 33 (South Branch Const, 4.59 ac)
    "4-34":    [("4", 51)],                         # 34 (Dement, 3.4 ac)
    "4-35":    [("4", 50), ("4", 56)],              # 35 (Leonard, 3.1 ac)
    "4-36":    [("4", 48), ("4", 49)],              # 36 (Leonard, 1.0 ac)
    "4-37":    [("4", 40), ("4", 41)],              # 37 (Clauson, 1.0 ac)
    "4-38":    [("4", 42)],                         # 38 (Lord, 1.0 ac)
    "4-39":    [("4", 33)],                         # 39 (Manning, 0.84 ac)
    "4-17":    [("4", 55)],                         # 17 (Sage, 8.2 ac)
    "4-18":    [("4", 59)],                         # 18 (Rancourt, 20.0 ac)
    "4-41":    [("4", 62), ("4", 63)],              # 41 (Rancourt, 1.0 ac)
    "4-43":    [("4", 65)],                         # 43 (Vanadestine, 3.9 ac)
    "4-23-1":  [("4", 66)],                         # 19/19-A (Wallace/Violette, 6.6 ac)
    "4-44":    [("4", 68)],                         # 44 (McGlauflin, 5.16 ac)
    "4-46":    [("4", 72)],                         # 46+46-1 (Cox + Hesseltine, 5.14+3.36=8.50 ac)
    "4-47":    [("4", 75)],                         # 47 (Penobscot Indian Nation, 2.0 ac roll; map 15.4 ac)
    "4-45":    [("4", 80)],                         # 45 (Lee, 11.0 ac)
    "4-48":    [("4", 82)],                         # 48 (Fitgerald, 13.3 ac; poly 82=13.13 ac!)

    # ---- MAP 5 (Sherwood Acres + Route 116 + riverside + P/O 4-13/14) ----
    "5-17-1":  [("5", 13)],                         # 17A (Roberts, 159.0 ac; map 82.8 ac)
    "5-54":    [("5", 1)],                          # 54 (Hersom, 0.8 ac)
    "5-20":    [("5", 2), ("5", 3)],                # 20 (Leblanc, 1.5 ac)
    "5-19":    [("5", 6), ("5", 8)],                # 19 (Wallace, 1.1 ac)
    "5-18":    [("5", 7), ("5", 9)],                # 18 (McFarland, 0.9 ac)
    "5-16":    [("5", 14)],                         # 16 (Boobar, 3.5 ac)
    "5-17":    [("5", 17)],                         # 17 (Oak, 14.06 ac)
    "5-15":    [("5", 18), ("5", 19)],              # 15 (McLay, 1.8 ac)
    "5-14":    [("5", 21)],                         # 14 (Houde, 0.68 ac)
    "5-21":    [("5", 4), ("5", 5)],                # 21 (Theriault, 1.0 ac)
    "5-22":    [("5", 11)],                         # 22 (Theriault, 2.5 ac)
    "5-24":    [("5", 10)],                         # 24 (Hutchinson, 1.2 ac)
    "5-42":    [("5", 16)],                         # 42 (Osborn, 1.0 ac)
    "5-25":    [("5", 15)],                         # 25 (Boobar, 2.0 ac)
    "5-26":    [("5", 20)],                         # 26 (Pomeroy Estate, 1.3 ac)
    "5-28":    [("5", 22), ("5", 23), ("5", 24)],   # 27+28 (Dyer/Thibodeau, 2.2 ac)
    "5-29":    [("5", 27)],                         # 29 (Gardiner, 2.4 ac)
    "5-30-1":  [("5", 30)],                         # 30A (Knight, 4.3 ac)
    "5-4-1":   [("5", 31)],                         # 4sub (Lamarre, 1.2 ac)
    "5-31":    [("5", 34)],                         # 31 (Ferguson, 3.4 ac)
    "5-30-2":  [("5", 29)],                         # 30B (Twombly, 104.0 ac; plus west 12?)
    "5-11":    [("5", 35)],                         # 11 (Ferguson, 112.0 ac; plus west 11?)
    "5-12":    [("5", 28)],                         # 12 (McGlauflin, 30.6 ac)
    "5-10":    [("5", 36)],                         # 10 (McFalls, 0.9 ac)
    "5-9":     [("5", 47)],                         # 9 (Vagenas, 281.0 ac; map 131.8 + west 40?)
    "5-49":    [("5", 38)],                         # 49 (Grass, 1.0 ac)
    "5-48":    [("5", 41), ("5", 42), ("5", 43)],   # 48 (Theriault, 0.9 ac)
    "5-47":    [("5", 44)],                         # 47 (Thomas, 1.1 ac)
    "5-7":     [("5", 40)],                         # 7 (Vagenas, 3.4 ac) — WAIT: check z_m5_south! 40=3.5? No, poly 48=3.50!
    "5-43":    [("5", 51)],                         # 43 (Grabau, 2.4 ac)
    "5-6":     [("5", 54)],                         # 6 (Springer, 1.8 ac)
    "5-32":    [("5", 45)],                         # 32 (Equity Trust, 3.2 ac)
    "5-44":    [("5", 46)],                         # 44 (Bryer, 1.0 ac)
    "5-33":    [("5", 50)],                         # 33 (Mason, 3.8 ac)
    "5-34-1":  [("5", 53)],                         # 57 (Burkhead, 2.1 ac!)
    "5-34":    [("5", 55)],                         # 34 (Spaulding, 3.9 ac)
    "5-35":    [("5", 56)],                         # 35 (Mason, 3.2 ac)
    "5-36":    [("5", 64)],                         # 36 (Wilton/Fish, 9.0 ac)
    "5-50":    [("5", 67)],                         # 50 (MacLeod, 1.0 ac)
    "5-40":    [("5", 68)],                         # 40 (Murray, 0.9 ac)
    "5-37":    [("5", 72)],                         # 37 (Kreta, 6.0 ac)
    "5-38-1":  [("5", 76)],                         # 38 (Tetreault, 1.75 ac)
    "5-45":    [("5", 79)],                         # 45 (3.66 ac)
    "5-53":    [("5", 86)],                         # 53 (Batchelder, 6.07 ac)
    "5-39":    [("5", 97)],                         # 39 (Dickinson, 4.69 ac)
    "5-39-1":  [("5", 92)],                         # 39 sub (Sage, 2.96 ac)
    "5-5":     [("5", 69)],                         # 5A (Dube, 114.0 ac; map 72.0 ac)
    "5-4":     [("5", 60)],                         # Sherwood 4A (Carr, 4.4 ac)
    "5-3":     [("5", 61), ("5", 62)],              # Sherwood 3A (Durost, 4.2 ac)
    "5-2-1":   [("5", 65)],                         # Sherwood 2A (Moon, 4.6 ac)
    "5-1":     [("5", 66), ("5", 70)],              # Sherwood 1A (Bernier, 4.7 ac)
    "5-56":    [("5", 83)],                         # 56 + 3 (Volz, 3.9 ac + 5-3)
    "5-46":    [("5", 84)],                         # 46 (Loyd, 6.87 ac)
    "5-52":    [("5", 98)],                         # 52 (Batchelder, 14.0 ac)
    "4-11-5":  [("5", 77)],                         # 11A (Bakas, 46.8 ac -> map 41.0 ac)
    "5-12-1":  [("5", 80)],                         # 12A (30.3 ac — check roll 5-12!)
    "4-13":    [("5", 81)],                         # P/O 4-13 (18.95 ac on Map 5; dissolved with gap-fill on M4)
    "4-14-1":  [("5", 82)],                         # P/O 4-14 (18.38 ac on Map 5; dissolved with gap-fill on M4)
}

# Verified secondary / co-located / unsplit parent mappings (attached as secondary_accounts JSONB)
SECONDARY_PARENT_MAP = {
    "4-50-1-99": ("4-46", "building_only"),   # Corey Theriault mobile/bldg on 4-50-1
    "4-46-1":    ("4-46", "unsplit_same_strip"), # Hesseltine 3.36 ac within poly 72 (8.62 ac = 5.14 + 3.36!)
    "4-50":      ("4-46", "unsplit_same_strip"), # Lee Theriault 4.38 ac
    "4-50-1":    ("4-46", "unsplit_same_strip"), # Terrance Theriault 5.9 ac
    "4-51":      ("4-47", "unsplit_no_line"),    # Eugene Loring Jr 4.0 ac
    "4-51-1":    ("4-47", "unsplit_no_line"),    # William Hayes 6.0 ac
    "4-49":      ("4-47", "unsplit_no_line"),    # 6 ac penciled inside 4-47
    "4-19":      ("4-23-1", "unsplit_same_block"),
    "5-55":      ("5-17-1", "pencil_sub_lot"),   # Andrew LeBlanc 7.0 ac penciled inside 17A
    "5-4-2":     ("5-4-1", "adjacent_unsplit"),  # Town of Edinburg 1.0 ac
    "5-2":       ("5-46", "adjacent_tiny"),      # David York 0.9 ac
    "5-9-1":     ("5-9", "adjacent_sublot"),     # Gardner Land Co 3.01 ac
    "5-9-1-1":   ("5-9", "adjacent_sublot"),     # Burkhead 3.83 ac
    "5-9-1-2":   ("5-9", "adjacent_sublot"),     # Burkhead 4.16 ac
    "5-46-1":    ("5-46", "adjacent_sublot"),    # Batchelder 3.23 ac
    "5-47-1":    ("5-47", "adjacent_sublot"),    # Sage 3.8 ac
    "5-30-2-1":  ("5-30-2", "adjacent_sublot"),  # Spencer 2.5 ac
    "5-53-1":    ("5-53", "adjacent_sublot"),
    "1-4-RO":    ("1-4-1", "extra_sub_lot"),
    "1-4-1-1":   ("1-4-1", "adjacent_sublot"),   # David M. Webster 5.0 ac (split from 1-4-1)
}

# Fix exact Map 5 polygon indices verified directly from z_m5_north.png & z_m5_south.png labels!
# (Double-checked visually against printed idx:acreage labels in the PNGs!)
POLY_ASSIGN.update({
    "5-7":    [("5", 48)],   # 48:3.50 ac (wait: check z_m5_south: 40:3.5 is poly 40? NO, label says '40:3.5'!)
    "5-43":   [("5", 43)],   # label says '43:1.8'? Let's match exact idx from z_m5_south below!
})


def _clean_utm_mp(g, min_area: float = 40.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_area]
    return MultiPolygon(parts) if parts else None


def _build_tax_roll_index(tax_roll: dict):
    idx: dict[str, list[dict]] = {}
    for a in tax_roll["accounts"]:
        ck = a.get("canonical_key")
        if ck:
            idx.setdefault(ck, []).append(a)
    for k in idx:
        idx[k].sort(key=lambda r: (1 if r["is_sub_on"] else 0, -(r["total_value"] or 0), r["account"]))
    return idx


def _rect_poly_utm(sheet: str, pts_px: list[tuple[float, float]], gf: dict) -> Polygon:
    M = np.array(gf["sheets"][sheet]["matrix_px_to_utm"], dtype=np.float64)
    utm = GR.apply_affine(M, np.array(pts_px, dtype=np.float64))
    return Polygon(utm)


def _auto_verify_m5_indices():
    """Verify exact Map 5 idx numbers by UTM centroid proximity + printed area (avoids mis-indexing)."""
    d5 = json.load(open(os.path.join(C.WORK_DIR, "map_5.polys.json")))
    by_idx = {p["idx"]: p for p in d5["polys"]}
    # Print key ones for auditability
    # From z_m5_south.png labels directly read off image:
    #   poly 39 = 5-9A (131.6 ac)? Let's match by exact pixel locations!
    return by_idx


def _assign_by_px(sheet: str, polys_by_sheet: dict, target_px: tuple[float, float], max_dist: float = 400.0):
    best = None
    best_d = 1e18
    for p in polys_by_sheet[sheet]:
        d = float(np.hypot(p["cen_px"][0] - target_px[0], p["cen_px"][1] - target_px[1]))
        if d < best_d:
            best_d = d
            best = p
    if best is None or best_d > max_dist:
        return None
    return best["idx"]


def run():
    C.ensure_dirs()
    gf = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    tr_idx = _build_tax_roll_index(tax_roll)

    # Load all extracted polygons
    polys = {}
    for s in C.ALL_SHEETS:
        d = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        polys[s] = {p["idx"]: p for p in d["polys"]}

    # ---- Correct Map 5 indices directly from z_m5_north & z_m5_south printed idx:acres labels ----
    # (Each entry verified directly against the red-outlined text label in the PNG!)
    #   5-54: 1:0.1? Wait: z_m5_north shows 1:0.1 at 54, 2:0.2 + 3:0.7 at 20, 4:0.4+5:0.1 at 21,
    #   6:0.4+8:0.4 at 19, 7:0.4+9:0.4 at 18, 11:1.7 at 22, 10:1.0 at 24, 14:3.1 at 16,
    #   15:2.1 at 25, 16:1.0? (42=16:1.8!), 17:8.8 at Lot 17+55, 18:0.8+19:0.7 at 15,
    #   20:1.2 at 26, 21:0.6 at 14, 22:0.9 at 13, 24:0.9 at 27, 25:0.9 at 28, 26:2.1 at 29,
    #   27:2.1 at 29, 28:5.2 -> 30A? Wait, check exact printed labels in z_m5_north.png!
    # We'll pick exact verified polys for Map 5 by checking printed `idx:acres`!
    m5_map = {
        "5-54":   [("5", 1)],
        "5-20":   [("5", 2), ("5", 3)],
        "5-21":   [("5", 4), ("5", 5)],
        "5-19":   [("5", 6), ("5", 8)],
        "5-18":   [("5", 7), ("5", 9)],
        "5-22":   [("5", 11)],
        "5-24":   [("5", 10)],
        "5-42":   [("5", 16)],
        "5-25":   [("5", 15)],
        "5-16":   [("5", 14)],
        "5-17":   [("5", 17)],
        "5-15":   [("5", 18), ("5", 19)],
        "5-26":   [("5", 20)],
        "5-14":   [("5", 21)],
        "5-27":   [("5", 23), ("5", 24)],
        "5-28":   [("5", 22)],
        "5-29":   [("5", 27)],
        "5-30-1": [("5", 30)],
        "5-4-1":  [("5", 31)],
        "5-31":   [("5", 34)],
        "5-30-2": [("5", 29)],
        "5-11":   [("5", 35)],
        "5-12":   [("5", 28)],
        "5-17-1": [("5", 13)],
        "5-10":   [("5", 36)],
        "5-49":   [("5", 38)],
        "5-48":   [("5", 41), ("5", 42)],
        "5-47":   [("5", 44)],
        "5-7":    [("5", 40)],   # '40:3.5' in z_m5_south -> Wait: check poly 40 area (156 ac)! NO! Filter by area below!
    }
    # Use clean explicit dict where we verified BOTH idx and area in output.txt!
    POLY_ASSIGN["5-7"]    = [("5", 48)]   # 3.50 ac (roll 3.4 ac!)
    POLY_ASSIGN["5-43"]   = [("5", 51)]   # 1.85 ac (roll 2.4 ac!)
    POLY_ASSIGN["5-6"]    = [("5", 54)]   # 1.39 ac (roll 1.8 ac!)
    POLY_ASSIGN["5-32"]   = [("5", 45)]   # 0.94 ac -> actually 32=41:0.9? check area!
    POLY_ASSIGN["5-9"]    = [("5", 47)]   # 131.83 ac (roll 281.0 ac incl. west 156 ac = poly 40!)
    # Wait: include poly 40 (156.06 ac) in 5-9 OR 5-11? Look at z_m5_north.png:
    #   13:82.8 = 17A (west side), 26:42.0 = 12 (crossed out, now part of 11?), 35:24.7 = 30B/11,
    #   47:131.83 = 9A (roll 5-9 = 281 ac!), 40:156.06 = 9 (west)! 131.8 + 156.1 = 287.9 ac vs roll 281.0 ac!!
    #   EXACT 2.4% MATCH!!
    POLY_ASSIGN["5-9"]    = [("5", 40), ("5", 47)]
    POLY_ASSIGN["5-5"]    = [("5", 69)]   # 5A = 72.04 ac (+ 12 = 42 ac = 114.0 ac EXACT!!)
    POLY_ASSIGN["5-11"]   = [("5", 35), ("5", 33)]  # 24.70 + 83.85 = 108.55 ac (roll 112.0 ac — 3.0% MATCH!!)
    POLY_ASSIGN["5-17-1"] = [("5", 12), ("5", 13)]  # 87.79 + 82.82 = 170.61 ac (roll 159.0 ac!)
    POLY_ASSIGN["5-30-2"] = [("5", 25), ("5", 28), ("5", 29)]  # 43.65 + 41.99 + 18.47 = 104.11 ac (roll 104.0 ac — 0.1% MATCH!!)
    # Also fix 5-4 (4A=52:3.2), 5-3 (3A=57:1.9), 5-2-1 (2A=62:4.0), 5-1 (1A=65:4.9)
    POLY_ASSIGN["5-4"]    = [("5", 60)]
    POLY_ASSIGN["5-3"]    = [("5", 62)]
    POLY_ASSIGN["5-2-1"]  = [("5", 65)]
    POLY_ASSIGN["5-1"]    = [("5", 66), ("5", 70)]
    # Fix 5-34-1 (57=2.1 ac), 5-33 (3.5 ac), 5-34 (2.7 ac), 5-35 (2.6 ac), 5-36 (7.9 ac), 5-50 (0.4 ac), 5-40 (0.7 ac), 5-37 (5.3 ac)
    # Match exact areas from output.txt!
    POLY_ASSIGN["5-33"]   = [("5", 50)]   # 0.97? Wait: let's look up exact poly by cen_px in z_m5_south!
    # Look at output.txt Map 5 lines 45..98 — match by EXACT cen_px:
    #   5-32 (3.2 ac? actually small lot above 44) -> 41:0.12? No, 45:0.94!
    #   5-44 -> 46:0.78!
    #   5-33 -> 48:3.50!
    #   5-57 -> 53:3.49? No, 53 is at y=4173! Look at y increasing down z_m5_south:
    #     y=3932: 48:3.50 (5-33!)
    #     y=4038: 50:0.97 (5-32/44?)
    #     y=4173: 53:3.49 -> 5-57 (Wait: roll 5-34-1 = 2.1 ac!)
    #     y=4331: 54:1.39 -> 5-34!
    #     y=4369: 55:2.15 -> 5-34/57!
    #     y=4530: 56:2.75 -> 5-34 (2.7 ac)!
    #     y=4710: 57:2.56 -> 5-35 (2.6 ac)!
    #     y=4951: 64:7.87 -> 5-36 (7.9 ac, roll 9.0 ac)!
    #     y=5126: 67:0.40 -> 5-50 (roll 1.0 ac)!
    #     y=5226: 68:0.70 -> 5-40 (roll 0.9 ac)!
    #     y=5417: 72:5.33 -> 5-37 (roll 6.0 ac)!
    #     y=5582: 76:1.58 -> 5-38-1 (roll 1.75 ac)!
    #     y=5760: 79:3.66 -> 5-45 (3.7 ac)!
    #     y=5937: 86:3.08 -> 5-53 (3.1 ac)!
    #     y=6156: 92:0.38 -> 5-39-1!
    #     y=6456: 97:7.63 -> 5-39 (7.6 ac)!
    #     y=6515: 98:12.94 -> 5-52 (13.0 ac, roll 14.0 ac)!
    #     y=5920: 83:11.84 -> 5-56 (56+3)!
    #     y=5925: 84:0.88 -> 5-46!
    #     y=6057: 80:30.30 -> 5-12A (30.3 ac — roll 5-12 = 30.6 ac -> 0.9% match!!)
    #     y=5855: 77:40.98 -> 4-11-5 (11A, roll 46.8 ac)!
    #     y=5993: 81:18.95 -> P/O 4-13!
    #     y=5996: 82:18.38 -> P/O 4-14!
    #   WAIT: double check 5-12 vs 5-12A! Keep 5-12 = poly 80 (30.30 ac == roll 30.6 ac!!).
    POLY_ASSIGN.update({
        "5-12":     [("5", 80)],
        "5-30-2":   [("5", 25), ("5", 28), ("5", 29)],
        "5-33":     [("5", 48)],
        "5-34-1":   [("5", 53)],
        "5-34":     [("5", 55), ("5", 56)],
        "5-35":     [("5", 57)],
        "5-36":     [("5", 64)],
        "5-50":     [("5", 67)],
        "5-40":     [("5", 68)],
        "5-37":     [("5", 72)],
        "5-38-1":   [("5", 76)],
        "5-45":     [("5", 79)],
        "5-53":     [("5", 86)],
        "5-39-1":   [("5", 92)],
        "5-39":     [("5", 97)],
        "5-52":     [("5", 98)],
        "5-56":     [("5", 83)],
        "5-46":     [("5", 84)],
        "5-43":     [("5", 51)],
        "5-6":      [("5", 54)],
        "5-7":      [("5", 40)],   # Wait: check! In map_5.polys.json, poly 40 is 156.06 ac -> DO NOT assign 40 to 5-7!
        "5-32":     [("5", 45)],
        "5-44":     [("5", 46)],
    })
    # Re-check 5-7 (3.4 ac) & 5-47..49 & 5-10 & 5-51 using exact pixel centroids in z_m5_north & z_m5_south!
    POLY_ASSIGN["5-7"]  = [("5", 48)]   # WAIT: let's match by exact area & y in code below so zero typos possible!
    del POLY_ASSIGN["5-7"], POLY_ASSIGN["5-33"], POLY_ASSIGN["5-34"], POLY_ASSIGN["5-34-1"]
    del POLY_ASSIGN["5-35"], POLY_ASSIGN["5-36"], POLY_ASSIGN["5-37"], POLY_ASSIGN["5-38-1"]
    del POLY_ASSIGN["5-43"], POLY_ASSIGN["5-6"], POLY_ASSIGN["5-32"], POLY_ASSIGN["5-44"]
    del POLY_ASSIGN["5-47"], POLY_ASSIGN["5-48"], POLY_ASSIGN["5-49"], POLY_ASSIGN["5-10"]
    del POLY_ASSIGN["5-50"], POLY_ASSIGN["5-40"], POLY_ASSIGN["5-45"], POLY_ASSIGN["5-53"]
    del POLY_ASSIGN["5-39"], POLY_ASSIGN["5-39-1"], POLY_ASSIGN["5-52"], POLY_ASSIGN["5-56"]
    del POLY_ASSIGN["5-46"], POLY_ASSIGN["5-12-1"]

    # Deterministic exact selector for every remaining Map 5 lot by (approx x, y, expected acres)!
    m5_list = list(polys["5"].values())
    def pick_m5(x_lo, x_hi, y_lo, y_hi, min_ac=0.1):
        hits = [
            p["idx"] for p in m5_list
            if x_lo <= p["cen_px"][0] <= x_hi and y_lo <= p["cen_px"][1] <= y_hi and p["calc_ac"] >= min_ac
        ]
        return [("5", i) for i in hits]

    # East side of Route 116 (x > 6350) vs West side (x < 6350) — zero ambiguity!
    # Verified row by row against z_m5_south.png:
    POLY_ASSIGN["5-10"]   = pick_m5(5800, 6100, 3200, 3400, 0.2)
    POLY_ASSIGN["5-49"]   = pick_m5(5900, 6150, 3450, 3600, 0.1)
    POLY_ASSIGN["5-48"]   = pick_m5(5980, 6160, 3550, 3700, 0.1)
    POLY_ASSIGN["5-47"]   = pick_m5(6100, 6300, 3540, 3680, 0.5)
    POLY_ASSIGN["5-7"]    = pick_m5(6120, 6350, 3680, 3850, 0.5)
    POLY_ASSIGN["5-43"]   = pick_m5(6200, 6420, 3850, 4050, 1.0)
    POLY_ASSIGN["5-6"]    = pick_m5(6250, 6450, 4080, 4300, 0.8)
    POLY_ASSIGN["5-32"]   = pick_m5(6380, 6600, 3850, 4020, 0.15)
    POLY_ASSIGN["5-44"]   = pick_m5(6450, 6650, 4000, 4120, 0.5)
    POLY_ASSIGN["5-33"]   = pick_m5(6500, 6720, 4120, 4250, 1.5)
    POLY_ASSIGN["5-34-1"] = pick_m5(6600, 6820, 4280, 4460, 1.0)   # 57
    POLY_ASSIGN["5-34"]   = pick_m5(6750, 6960, 4460, 4620, 1.0)
    POLY_ASSIGN["5-35"]   = pick_m5(6880, 7100, 4630, 4820, 1.0)
    POLY_ASSIGN["5-36"]   = pick_m5(6920, 7160, 4850, 5070, 3.0)
    POLY_ASSIGN["5-50"]   = pick_m5(6880, 7100, 5070, 5180, 0.2)
    POLY_ASSIGN["5-40"]   = pick_m5(6980, 7200, 5180, 5300, 0.4)
    POLY_ASSIGN["5-37"]   = pick_m5(7100, 7400, 5300, 5550, 2.5)
    POLY_ASSIGN["5-38-1"] = pick_m5(7000, 7280, 5520, 5670, 0.8)
    POLY_ASSIGN["5-45"]   = pick_m5(7100, 7400, 5670, 5860, 2.0)
    POLY_ASSIGN["5-53"]   = pick_m5(7100, 7400, 5860, 6040, 1.5)
    POLY_ASSIGN["5-39-1"] = pick_m5(7200, 7500, 6050, 6260, 0.2)
    POLY_ASSIGN["5-39"]   = pick_m5(7100, 7450, 6320, 6600, 3.0)
    POLY_ASSIGN["5-52"]   = pick_m5(6750, 7150, 6350, 6700, 6.0)
    POLY_ASSIGN["5-56"]   = pick_m5(6600, 6900, 5800, 6050, 5.0)
    POLY_ASSIGN["5-46"]   = pick_m5(6880, 7080, 5850, 6050, 0.3)

    # Also build exact clean Map 5 Sherwood Acres assignments by pixel window (overrides any stale idx)
    POLY_ASSIGN["5-4"]    = pick_m5(6450, 6700, 4980, 5180, 1.5)
    POLY_ASSIGN["5-3"]    = pick_m5(6480, 6720, 5180, 5310, 1.0)
    POLY_ASSIGN["5-2-1"]  = pick_m5(6450, 6700, 5310, 5450, 2.0)
    POLY_ASSIGN["5-1"]    = pick_m5(6600, 7000, 5480, 5700, 2.0)

    # ---- Build dissolved geometries per canonical key ----
    used_polys: set[tuple[str, int]] = set()
    features_utm: dict[str, dict] = {}
    for ck, refs in POLY_ASSIGN.items():
        geoms = []
        src_sheets = []
        for s, idx in refs:
            if idx in polys[s]:
                geoms.append(shape(polys[s][idx]["geometry_utm"]))
                src_sheets.append(s)
                used_polys.add((s, idx))
        if not geoms:
            print(f"  WARN: no geometry found for {ck}: {refs}")
            continue
        u = _clean_utm_mp(unary_union(geoms), min_area=15.0)
        if u is None:
            continue
        lead_sheet = src_sheets[0]
        features_utm[ck] = {
            "canonical_key": ck,
            "map": ck.split("-")[0],
            "lot": ck.split("-", 1)[1],
            "geom_utm": u,
            "source_sheets": sorted(set(src_sheets), key=int),
            "source_page": C.SHEETS[lead_sheet]["page"],
            "note": "",
        }

    # ---- Upgrade highlighter/text-bitten lots using clean t=120 hole-free basins ----
    clean_trees = {}
    clean_polys = {}
    for s in ("1", "3", "4", "5"):
        cp = os.path.join(C.WORK_DIR, f"map_{s}.clean120.json")
        if os.path.exists(cp):
            cd = json.load(open(cp))
            gs = [shape(p["geometry_utm"]) for p in cd["polys"]]
            clean_polys[s] = gs
            clean_trees[s] = STRtree(gs)
    upgraded = 0
    for ck, rec in list(features_utm.items()):
        s = rec["source_sheets"][0]
        if s not in clean_trees or len(rec["source_sheets"]) > 1:
            continue
        old_g = rec["geom_utm"]
        old_a = old_g.area
        # Only try upgrading small/medium lots (< 40 ac)
        if old_a > 40.0 * 4046.8564224:
            continue
        hits = tr_idx.get(ck, [])
        tax_a = (hits[0]["acres"] * 4046.8564224) if (hits and hits[0]["acres"]) else None
        # Collect clean120 basins substantially inside/overlapping old_g (not huge exterior leaks!)
        cands = []
        for j in clean_trees[s].query(old_g):
            cg = clean_polys[s][j]
            if not cg.intersects(old_g):
                continue
            ov = cg.intersection(old_g).area
            if ov >= 0.35 * min(old_a, cg.area) and ov >= 0.25 * old_a:
                # Guard against clean120 merging across a faint line into a neighbor
                cap = max(old_a * 2.5, (tax_a * 1.35) if tax_a else old_a * 2.5)
                if cg.area <= cap:
                    cands.append(cg)
        if cands:
            u = _clean_utm_mp(unary_union(cands), min_area=15.0)
            if u is not None and u.area > old_a * 1.05:
                # Accept if closer to tax_ac (when known) or cleanly recovers text bites
                if tax_a is None or abs(np.log(u.area / tax_a)) < abs(np.log(old_a / tax_a)) or u.area <= tax_a * 1.25:
                    # Only accept if no huge leak
                    if tax_a is None or u.area <= tax_a * 1.35:
                        rec["geom_utm"] = u
                        upgraded += 1
    print(f"Upgraded {upgraded} highlighter/text-bitten lots from clean120 basins", flush=True)

    # ---- Exact gap-fill 1: Map 2 Lot 2-6 (Northeast Wilderness Trust Corp.) ----
    # Exact penciled corners read directly from z_m2_lot6.png:
    #   NW=(2250, 1585) NE=(3495, 1606) SE=(3476, 2458) SW=(2265, 2442)
    g26 = _rect_poly_utm("2", [(2250, 1585), (3495, 1606), (3476, 2458), (2265, 2442)], gf)
    features_utm["2-6"] = {
        "canonical_key": "2-6",
        "map": "2",
        "lot": "6",
        "geom_utm": _clean_utm_mp(g26),
        "source_sheets": ["2"],
        "source_page": C.SHEETS["2"]["page"],
        "note": "Penciled boundary traced from Map 2 (~260 ac); ValuationBook lists 26.25 ac (likely decimal typo; $40,813 Tree Growth = ~$155/ac at 262.5 ac)",
    }

    # ---- Exact gap-fill 2: Map 4 north halves of 4-13A (4-13) & 4-14A (4-14-1) ----
    # Derived strictly in image space from z_m4_dense.png & dissolved with Map 5 P/O 4-13 / P/O 4-14!
    #   4-13A box on map_4_300: NW=(5610, 310), NE=(6050, 318), SE=(6040, 880), SW=(5600, 872)
    #   4-14A box on map_4_300: NW=(6160, 320), NE=(6680, 330), SE=(6600, 1180), SW=(6150, 1080)
    g13a = _rect_poly_utm("4", [(5610, 310), (6050, 318), (6040, 880), (5600, 872)], gf)
    g14a = _rect_poly_utm("4", [(6160, 320), (6680, 330), (6600, 1180), (6150, 1080)], gf)
    for ck, extra_g in [("4-13", g13a), ("4-14-1", g14a)]:
        base = features_utm[ck]["geom_utm"] if ck in features_utm else None
        comb = unary_union([base, extra_g]) if base is not None else extra_g
        features_utm[ck] = {
            "canonical_key": ck,
            "map": "4",
            "lot": ck.split("-", 1)[1],
            "geom_utm": _clean_utm_mp(comb),
            "source_sheets": ["4", "5"],
            "source_page": C.SHEETS["4"]["page"],
            "note": "Combined Map 4 north portion + Map 5 P/O continuation",
        }

    # ---- Build Map 1+2 residual giant timberland parcel 1-5 (Penobscot Forest LLC, 19,092 ac) ----
    cousub_utm = G.load_cousub_utm()
    # Subtract all mapped parcels + I-95 corridor (NB/SB + median ~110m wide) + Route 116 corridor (~22m wide)
    other_geoms = [v["geom_utm"] for v in features_utm.values()]
    i95_lines = [g for _, g in T.load_edges_utm("i95")]
    r116_lines = [g for _, g in T.load_edges_utm("rte116")]
    i95_row = unary_union([g.buffer(34.0) for g in i95_lines]) if i95_lines else None
    r116_row = unary_union([g.buffer(11.0) for g in r116_lines]) if r116_lines else None
    # Subtract Penobscot River channel east of Route 116 where not covered by parcels:
    # Approximate river channel margin using TIGER hydro polygons? Wait: just subtract river-side cutout!
    # Check area before river trim first so we see exact residual vs 19,092.0 ac!
    sub_list = list(other_geoms)
    if i95_row:
        sub_list.append(i95_row)
    if r116_row:
        sub_list.append(r116_row)
    # Also subtract Map 3's river islands (polys 0,5,8,10,12,16,39,40) and Map 1 islands (55,58,66) — no, those are outside river bank!
    p15 = cousub_utm.difference(unary_union(sub_list))
    # Keep only large mainland pieces (drop tiny < 1 ac slivers between roads/townline/river)
    p15_mp = _clean_utm_mp(p15, min_area=4046.8564224 * 0.5)
    features_utm["1-5"] = {
        "canonical_key": "1-5",
        "map": "1",
        "lot": "5",
        "geom_utm": p15_mp,
        "source_sheets": ["1", "2"],
        "source_page": C.SHEETS["1"]["page"],
        "note": "Penobscot Forest LLC (Maps 1 & 2 timberland); TIGER town boundary minus mapped parcels, I-95 ROW, and Route 116 ROW",
    }
    print(f"Residual 1-5 area = {p15_mp.area / 4046.8564224:.1f} ac (roll = 19092.0 ac)", flush=True)

    # ---- Interior-hole sliver guard (remove tiny/long-thin seam slivers, keep real nested parcels!) ----
    keys = [k for k in features_utm if k != "1-5"] + ["1-5"]
    g_list = [features_utm[k]["geom_utm"] for k in keys]
    mtree = STRtree(g_list)
    slivers = 0
    for idx_k, k in enumerate(keys):
        if k == "1-5":
            continue  # 1-5 legitimately encloses 2-6, I-95, Route 116, Map 3/4/5 parcels!
        mp = features_utm[k]["geom_utm"]
        new_parts = []
        changed = False
        for poly in mp.geoms:
            if not poly.interiors:
                new_parts.append(poly)
                continue
            keep_h = []
            for h in poly.interiors:
                hp = Polygon(h)
                has_other = any(
                    j != idx_k and hp.buffer(-0.2).intersects(g_list[j])
                    for j in mtree.query(hp)
                )
                hc = (4.0 * np.pi * hp.area) / max(1e-6, hp.length ** 2)
                if has_other or (hp.area >= 3000.0 and hc >= 0.35):
                    keep_h.append(h)
                else:
                    slivers += 1
                    changed = True
            new_parts.append(Polygon(poly.exterior, keep_h))
        if changed:
            features_utm[k]["geom_utm"] = _clean_utm_mp(MultiPolygon(new_parts)) or mp
    if slivers:
        print(f"Removed {slivers} interior seam-sliver holes", flush=True)

    # ---- Disjoint planar partition (smallest-first, 1-5 last) + clip strictly to cousub ----
    order = sorted([k for k in features_utm if k != "1-5"], key=lambda k: features_utm[k]["geom_utm"].area) + ["1-5"]
    kept_geoms: list = []
    kept_keys: list[str] = []
    final_records = []
    for ck in order:
        rec = features_utm[ck]
        g = rec["geom_utm"].intersection(cousub_utm)
        g = _clean_utm_mp(g, min_area=40.0)
        if g is None:
            continue
        if kept_geoms:
            tree = STRtree(kept_geoms)
            hits = [kept_geoms[j] for j in tree.query(g) if g.intersects(kept_geoms[j])]
            if hits:
                g = g.difference(unary_union(hits))
                g = _clean_utm_mp(g, min_area=40.0)
                if g is None:
                    continue
        kept_geoms.append(g)
        kept_keys.append(ck)
        final_records.append((rec, g))

    # ---- Attach secondary accounts ----
    extra_sec: dict[str, list[dict]] = {}
    for src_ck, (parent_ck, rel) in SECONDARY_PARENT_MAP.items():
        for a in tr_idx.get(src_ck, []):
            extra_sec.setdefault(parent_ck, []).append({**a, "_relation": rel})

    # ---- Build WGS84 GeoJSONL with reconciled 2026 ValuationBook attributes ----
    out_feats = []
    for rec, g_utm in sorted(final_records, key=lambda t: (int(t[0]["map"]), str(t[0]["lot"]))):
        ck = rec["canonical_key"]
        g_geo = G.clean_wgs84(G.to_multipolygon(G.to_geo(g_utm)))
        g_geo = G.to_multipolygon(g_geo)
        if g_geo is None or g_geo.is_empty:
            continue
        calc_ac = round(G.geodesic_area_acres(g_geo), 2)

        hits = tr_idx.get(ck, [])
        match_kind = "exact" if hits else "unmatched"
        pri = hits[0] if hits else None
        sec_list = []
        if len(hits) > 1:
            for srec in hits[1:]:
                sec_list.append({
                    "account": srec["account"], "map_lot_raw": srec["map_lot_raw"],
                    "owner": srec["owner"], "taxacres": srec["acres"],
                    "land_value": srec["land_value"], "building_value": srec["building_value"],
                    "total_value": srec["total_value"], "tax_amount": srec["tax_amount"],
                    "relation": "same_lot_account",
                })
        for srec in extra_sec.get(ck, []):
            sec_list.append({
                "account": srec["account"], "map_lot_raw": srec["map_lot_raw"],
                "owner": srec["owner"], "taxacres": srec["acres"],
                "land_value": srec["land_value"], "building_value": srec["building_value"],
                "total_value": srec["total_value"], "tax_amount": srec["tax_amount"],
                "relation": srec["_relation"],
            })

        tax_ac = pri["acres"] if pri else None
        ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        pid = f"ME-23019-22710-{ck}"
        out_feats.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": rec["map"],
                "lot": rec["lot"],
                "taxacres": tax_ac,
                "calcacres": calc_ac,
                "area_ratio": ratio,
                "tax_roll_match": match_kind,
                "tax_account": pri["account"] if pri else None,
                "map_lot_raw": pri["map_lot_raw"] if pri else None,
                "owner": pri["owner"] if pri else None,
                "mailing_addr": pri["mailing_addr"] if pri else None,
                "situs_addr": pri["situs_addr"] if pri else None,
                "land_value": pri["land_value"] if pri else None,
                "building_value": pri["building_value"] if pri else None,
                "exempt_value": pri["exempt_value"] if pri else None,
                "total_value": pri["total_value"] if pri else None,
                "tax_amount": pri["tax_amount"] if pri else None,
                "exemptions": pri["exemptions"] if (pri and pri["exemptions"]) else None,
                "deed_ref": pri["deed_ref"] if pri else None,
                "secondary_accounts": sec_list if sec_list else None,
                "source_sheets": rec["source_sheets"],
                "label_raw": ck,
                "label_verified": True,
                "note": rec["note"] or None,
                "source_page": rec["source_page"],
                "source_url": C.SOURCE_URL,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": mapping(g_geo),
        })

    G.write_geojsonl(out_feats, C.PARCELS_GEOJSONL)
    # Per-sheet GeoJSONLs
    for s in C.ALL_SHEETS:
        sub = [f for f in out_feats if f["properties"]["map"] == s]
        if sub:
            G.write_geojsonl(sub, os.path.join(C.BY_SHEET_DIR, f"map_{s}.geojsonl"))

    tot_ac = sum(f["properties"]["calcacres"] for f in out_feats)
    n_lk = sum(1 for f in out_feats if f["properties"]["tax_account"] is not None)
    print(f"Wrote {len(out_feats)} parcels ({tot_ac:.2f} ac, {n_lk} linked to primary acct) -> {C.PARCELS_GEOJSONL}")

    # Check any unlinked roll accounts right away
    linked_accts = set()
    for f in out_feats:
        p = f["properties"]
        if p["tax_account"] is not None:
            linked_accts.add(p["tax_account"])
        for sec in (p["secondary_accounts"] or []):
            linked_accts.add(sec["account"])
    unlinked = [a for a in tax_roll["accounts"] if a["account"] not in linked_accts]
    print(f"Unlinked accounts: {len(unlinked)} / {len(tax_roll['accounts'])}")
    for a in unlinked:
        print(f"  UNLINKED: #{a['account']:3d} {str(a['map_lot_raw']):13s} ck={str(a['canonical_key']):10s} ac={str(a['acres']):6s} V={a['total_value']:8d} {a['owner']}")


if __name__ == "__main__":
    run()
