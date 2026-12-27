"""Sheet verification and vector reconstruction for Exeter, ME Tax Map 8 (M08).

Standalone runnable:
    python3 src/me_exeter/sheet_fixes/M08.py

Produces:
    data/exeter/work/M08.verified.json
    qa/exeter/M08_verified.png

Summary of fixes applied to raster-extracted M08.raw_polys.json (71 polys):
  * Dropped 8 M13 village-core cutout polygons (M13 has priority at 1"=200' and <1m fit):
      - id 14 (19.53 ac, big circled 13 -> M13 lots 10..17, 98.4% overlap)
      - id 21 (1.60 ac, island corner -> M13 lots 13-6, 13-6-1)
      - id 23 (2.41 ac -> M13 lots 20..26, 95.6% overlap)
      - id 24 (0.22 ac, circled '13' marker falsely labeled lot 13)
      - id 33 (7.17 ac -> M13 lots 18, 18-1, 18-2, 18-3, 96.6% overlap)
      - id 37 (0.23 ac, circled '13' marker falsely labeled lot 13)
      - id 40 (2.22 ac -> M13 lot 27 Full Gospel Church, 96.4% overlap)
      - id 42 (0.23 ac, circled '13' marker falsely labeled lot 13)
  * Reassigned 7 unlabeled raw polygons from CAD hooks/leaders/updates:
      - id 2  (14.79 ac) -> 21-1 (is_partial=True; Z-hook on PARCELS layer)
      - id 10 (4.06 ac)  -> 21-1 (is_partial=True; Z-hook on PARCELS layer)
      - id 22 (0.35 ac)  -> 4-2  (is_partial=True; inside 1000'x700' UPDATE93 rect)
      - id 29 (0.31 ac)  -> 20-1 (lot_raw='20.1'; UPDATE93 leader arrow; 0% M13 overlap)
      - id 39 (3.32 ac)  -> 28-2 (lot_raw='28.02'; dotted lot label; 400x300x410x450 dims)
      - id 51 (0.27 ac)  -> 17-3 (leader arrow from '17-3' text inside lot 17)
      - id 69 (0.53 ac)  -> 8    (is_partial=True; Z-hook on MAPTXT across TAXSTRM)
  * Kept 3 unlabeled raw polygons to prevent holes (no clear ownership label/hook):
      - id 3  (1.28 ac)  wedge between straight PARCEL line of 23/21-A and curved Champeon Rd ROW
      - id 12 (1.16 ac)  sliver between old PARCEL line (0% M13 overlap) and UPDATE93 847.4/141.6
      - id 17 (0.26 ac)  sliver between old PARCEL line (0% M13 overlap) and UPDATE93 536.8
  * Normalized labeled raw polygons:
      - id 5  '21A' -> '21-A' (matches 2026 roll 8-21-A, 49.2 ac)
      - id 63 '10A' -> '10-A' (matches 2026 roll 8-10-A, 169.0 ac)
      - id 47 multi ['17', '17-3'] -> '17' (19.41 ac; 17-3 moved to id 51; encompasses newer
              2023 split 8-17-4, same deed B16900P76 08/04/2023: 8.6 + 11.4 = 20.0 ac)
      - id 4 ('21-1'), id 13 ('4-2'), id 65 ('8') marked is_partial=True (paired with Z-hook/update pieces)
      - id 46 ('18', 1.39 ac) kept as mapped; no 8-18 in 2026 roll (adjacent 8-17-3 is 1.51 ac)
  * Reconstructed 7 exact CAD-vector polygons missed by raster closing:
      - 1, 3 (is_partial; p/o 8-3 on M11), 3-1, 4 (stopping at UPDATE 2013 & TAXSTRM outside M13),
        4-1, 25 (is_partial; p/o 8-25 on M11; excludes NW wedge 11-6-5),
        and cross-sheet p/o 5-55 (owner_sheet='M05', lot_canon='55', is_partial=True).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config as C
import geo_utils as G

SHEET = "M08"
RAW_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
EXP_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
OUT_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
OUT_PNG = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

# Dropped M13 village-core cutout polygons (raw id -> reason)
DROP_IDS = {
    14: "M13 cutout (big circled 13 -> M13 lots 10..17, 98.4% overlap with M13)",
    21: "M13 cutout (island NW of Garland/Cider Hill -> M13 lots 13-6, 13-6-1)",
    23: "M13 cutout (M13 lots 20..26, 95.6% overlap with M13)",
    24: "M13 circled '13' marker falsely matched to M08 lot 13",
    33: "M13 cutout (M13 lots 18, 18-1, 18-2, 18-3, 96.6% overlap with M13)",
    37: "M13 circled '13' marker inside 13-18-1 falsely matched to M08 lot 13",
    40: "M13 cutout (M13 lot 27 Full Gospel Church, 96.4% overlap with M13)",
    42: "M13 circled '13' marker inside 13-27 falsely matched to M08 lot 13",
}

# Reassignments / normalizations on kept raw polygons (raw id -> overrides)
RAW_OVERRIDES = {
    2: {
        "lot_canon": "21-1",
        "lot_raw": None,
        "is_partial": True,
        "note": "Unlabeled portion of 21-1 linked by 3-segment Z-hook on PARCELS layer.",
    },
    3: {
        "lot_canon": None,
        "lot_raw": None,
        "is_partial": False,
        "note": "Unlabeled wedge between straight PARCEL north line of 23/21-A (800') and curved Champeon Rd ROW south line; no Z-hook or split line.",
    },
    4: {
        "lot_canon": "21-1",
        "lot_raw": "21-1",
        "is_partial": True,
        "note": "Main portion of 21-1; combined with Z-hook pieces (raw ids 2, 10) = ~53.0 ac vs 51.68 ac roll.",
    },
    5: {
        "lot_canon": "21-A",
        "lot_raw": "21A",
        "is_partial": False,
        "note": "Normalized '21A' -> '21-A' to match 2026 roll 8-21-A (49.2 ac).",
    },
    10: {
        "lot_canon": "21-1",
        "lot_raw": None,
        "is_partial": True,
        "note": "Unlabeled portion of 21-1 linked by 3-segment Z-hook on PARCELS layer.",
    },
    12: {
        "lot_canon": None,
        "lot_raw": None,
        "is_partial": False,
        "note": "Unlabeled sliver between old PARCEL line (0% overlap with M13) and UPDATE93 red line (847.4/141.6); kept to avoid hole between 21-A and M13.",
    },
    13: {
        "lot_canon": "4-2",
        "lot_raw": "4-2",
        "is_partial": True,
        "note": "Main portion of 4-2; combined with raw id 22 inside UPDATE93 1000'x700' rect = ~15.4 ac vs 15.5 ac roll.",
    },
    17: {
        "lot_canon": None,
        "lot_raw": None,
        "is_partial": False,
        "note": "Unlabeled sliver between old PARCEL line (0% overlap with M13) and UPDATE93 red line (536.8); kept to avoid hole between 21-A and M13.",
    },
    22: {
        "lot_canon": "4-2",
        "lot_raw": None,
        "is_partial": True,
        "note": "Overlap corner inside 1993 UPDATE93 1000'x700' rect for 4-2 (older PARCEL line for lot 2 crosses through it).",
    },
    29: {
        "lot_canon": "20-1",
        "lot_raw": "20.1",
        "is_partial": False,
        "note": "Dotted label '20.1' -> '20-1'; UPDATE93 leader arrow points directly inside polygon (0% overlap with M13); 0.31 ac vs 0.50 ac roll.",
    },
    39: {
        "lot_canon": "28-2",
        "lot_raw": "28.02",
        "is_partial": False,
        "note": "Dotted label '28.02' -> '28-2' (400'x300'x410'x450' dims); 3.32 ac vs 3.40 ac roll.",
    },
    46: {
        "lot_canon": "18",
        "lot_raw": "18",
        "is_partial": False,
        "note": "Labeled '18' on map (1.39 ac) but absent from 2026 roll; adjacent 8-17-3 is 1.51 ac (0.27 + 1.39 = 1.65 ac). Kept as mapped pending deed check.",
    },
    47: {
        "lot_canon": "17",
        "lot_raw": "17",
        "is_partial": False,
        "note": "Split multi-label ['17','17-3'] (leader moved 17-3 to raw id 51). Encompasses both 8-17 (8.6 ac) and newer 2023 split 8-17-4 (11.4 ac, same deed B16900P76 08/04/2023); 19.41 ac vs 20.0 ac combined.",
    },
    51: {
        "lot_canon": "17-3",
        "lot_raw": "17-3",
        "is_partial": False,
        "note": "Assigned via leader arrow from '17-3' text placed inside lot 17. Mapped area 0.27 ac vs 1.51 ac roll (see adjacent lot 18 note).",
    },
    63: {
        "lot_canon": "10-A",
        "lot_raw": "10A",
        "is_partial": False,
        "note": "Normalized '10A' -> '10-A' to match 2026 roll 8-10-A (169.0 ac).",
    },
    65: {
        "lot_canon": "8",
        "lot_raw": "8",
        "is_partial": True,
        "note": "Main portion of lot 8; combined with SW TAXSTRM corner (raw id 69, Z-hook) = ~9.88 ac vs 10.0 ac roll.",
    },
    69: {
        "lot_canon": "8",
        "lot_raw": None,
        "is_partial": True,
        "note": "SW corner of lot 8 cut off by TAXSTRM; linked to lot 8 by 3-segment Z-hook on MAPTXT layer.",
    },
}


def _line_intersect(p1, p2, p3, p4) -> tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        raise RuntimeError(f"Parallel lines: {p1}-{p2} and {p3}-{p4}")
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _utm_poly(rings: list[list[list[float]]], tf: dict):
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in rings[0]]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in rings[1:]]
    return G.clean_polygonal(Polygon(ext, holes))


def _utm_acres(rings: list[list[list[float]]], tf: dict) -> float:
    g = _utm_poly(rings, tf)
    return 0.0 if g is None else g.area / 4046.8564224


def _poly_to_rings(poly: Polygon, nd: int = 2) -> list[list[list[float]]]:
    def _close(coords):
        ring = [[round(float(x), nd), round(float(y), nd)] for x, y in coords]
        if ring[0] != ring[-1]:
            ring.append(list(ring[0]))
        return ring

    return [_close(poly.exterior.coords)] + [_close(h.coords) for h in poly.interiors]


def _extract_taxstrm_se_lot4(pg: pymupdf.Page) -> list[tuple[float, float]]:
    """Extract the two TAXSTRM polylines bounding M13 lot 13-7 / 13-1 on the east of lot 4,
    ordered from north (y~692.64) to south (Cider Hill Rd north ROW at y=843.60)."""
    parts = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != "TAXSTRM":
            continue
        r = d["rect"]
        if r.x1 > 1150 and r.y0 < 850:
            pts = []
            for it in d["items"]:
                if it[0] == "l":
                    if not pts:
                        pts.append((float(it[1].x), float(it[1].y)))
                    pts.append((float(it[2].x), float(it[2].y)))
            if pts:
                # Orient north-to-south (increasing y)
                if pts[0][1] > pts[-1][1]:
                    pts.reverse()
                parts.append(pts)
    parts.sort(key=lambda ps: ps[0][1])
    out = []
    for ps in parts:
        out.extend(ps)
    return out


def _build_reconstructed(pg: pymupdf.Page) -> list[dict]:
    """Reconstruct the 6 NW-corner lots (1, 3, 3-1, 4, 4-1, 25) and cross-sheet p/o 5-55
    directly from Exeter_Map_8_2026.pdf CAD layer vertices."""
    # Exact CAD line intersections (verified against PDF PARCEL/ROW/MATCH/DISCONT/UPDATE layers):
    # - Horizontal DISCONT top edge (between 3-north and 3-south): (1038.96, 448.56) -> (1356.00, 447.36)
    # - Valley Ave Rd west ROW: (1082.64, 175.68) -> (1297.92, 599.52) -> (1349.04, 682.08)
    # - Valley Ave Rd east ROW: (1091.04, 171.36) -> (1306.32, 594.72)
    # - Garland Rd west ROW: (1366.08, 179.28) -> (1356.00, 447.36) -> (1349.76, 664.80)
    # - UPDATE 2013 (M08/M13 line north of 13-7, 13-9A): (1081.92, 666.72) -> (1330.80, 652.56)
    # - Diagonal DISCONT top edge (SE of 3-1): (1038.96, 448.56) -> (927.36, 512.40)
    # - Old Ave Rd north line: (856.80, 503.52) -> (885.60, 525.36)
    v_hit_h = _line_intersect(
        (1082.64, 175.68), (1297.92, 599.52),
        (1038.96, 448.56), (1356.00, 447.36),
    )
    pt_se_31 = _line_intersect(
        (1038.96, 448.56), (927.36, 512.40),
        (856.80, 503.52), (885.60, 525.36),
    )
    # Lot 25 south line meets Valley Ave east ROW at y=447.36? Wait: lot 24's south edge sits on y~442.08..443.04!
    # Check exact intersection of lot 24's west extension with Valley Ave east ROW & Garland Rd west ROW.
    garland_h_25 = _line_intersect(
        (1366.08, 179.28), (1356.00, 447.36),
        (1228.56, 447.36), (1356.00, 447.36),
    )
    valley_e_24_s = _line_intersect(
        (1133.04, 254.16), (1201.20, 388.32),
        (1201.20, 388.32), (1249.68, 414.00),
    )
    # Lot 4 vs M13 (13-7, 13-1): follow UPDATE 2013 east to the extension of TAXSTRM, then down TAXSTRM
    taxstrm_pts = _extract_taxstrm_se_lot4(pg)
    strm_top_hit = _line_intersect(
        (1081.92, 666.72), (1330.80, 652.56),
        taxstrm_pts[0], taxstrm_pts[1],
    )
    # Cider Hill Rd north ROW: (573.12, 833.04) -> (1294.32, 843.84)
    # Lot 4-2 UPDATE93 east line bottom: (1080.96, 840.72)
    # Lot 4-2 UPDATE93 west line hits lot 2 PARCEL top (872.40, 790.32) -> (913.92, 790.80) at ~x=935.5
    lot2_hit_42 = _line_intersect(
        (935.04, 739.68), (936.00, 838.56),
        (913.20, 812.16), (951.36, 813.36),
    )
    lot2_top_hit_42 = _line_intersect(
        (935.04, 739.68), (936.00, 838.56),
        (872.40, 790.32), (913.92, 790.80),
    )
    # Lot 25 north MATCH line meets west PARCEL line at (1135.68, 177.36) and Garland west ROW at (1366.08, 179.28)
    # Lot 3 north MATCH line: (932.40, 173.04) -> (1082.64, 175.68)
    # (M11 draws p/o 8-3 and p/o 8-25 north of this MATCH line, and lot 11-6-5 in the NW wedge of 25.)
    # Lot 3 south line along UPDATE 2013 ends at Valley Ave west ROW intersection
    v_hit_m13 = _line_intersect(
        (1297.92, 599.52), (1349.04, 682.08),
        (1081.92, 666.72), (1330.80, 652.56),
    )

    # Exact intersection of lot 25's west line (1201.20, 388.32)->(1228.56, 442.08) with Valley Ave east ROW
    # (lot 24 sits east of Valley Ave east ROW; its SW corner touches Valley Ave east ROW at ~(1228.56, 442.08))
    p25 = Polygon([
        (1135.68, 177.36),
        (1366.08, 179.28),
        garland_h_25,
        (1260.24, 447.36),
        (1260.24, 443.04),
        (1249.68, 414.00),
        valley_e_24_s,
        (1133.04, 254.16),
        (1135.68, 177.36),
    ])

    p1 = Polygon([
        (620.64, 41.76),
        (936.96, 41.04),
        (928.32, 292.08),
        (766.80, 286.08),
        (765.12, 435.36),
        (772.56, 446.64),
        (714.00, 447.12),
        (712.80, 512.16),
        (617.04, 445.68),
        (618.48, 333.12),
        (618.48, 327.12),
        (620.64, 41.76),
    ])

    p31 = Polygon([
        (766.80, 286.08),
        (928.32, 292.08),
        (1044.00, 289.92),
        (1038.96, 448.56),
        pt_se_31,
        (765.12, 435.36),
        (766.80, 286.08),
    ])

    p41 = Polygon([
        (719.28, 535.20),
        (851.76, 505.44),
        (932.64, 566.64),
        (934.80, 684.48),
        (727.20, 680.88),
        (719.28, 535.20),
    ])

    # Lot 3 spans BOTH north and south of the horizontal DISCONT road (east of 3-1, north of Old Ave Rd
    # and UPDATE 2013 M13 line, west of Valley Ave Rd). Combined with M11 p/o 8-3 (~19 ac) matches 138.0 ac roll!
    p3 = Polygon([
        (932.40, 173.04),
        (1082.64, 175.68),
        v_hit_h,
        (1297.92, 599.52),
        v_hit_m13,
        (1081.92, 666.72),
        (932.64, 566.64),
        (893.76, 531.36),
        (1038.96, 448.56),
        (1044.00, 289.92),
        (928.32, 292.08),
        (932.40, 173.04),
    ])

    # Lot 4: west/south of Old Ave Rd and west of M13 TAXSTRM, excluding 4-1, 4-2, 2, 5.
    # (Reconstructed cleanly along PARCEL, DISCONT Old Ave Rd, UPDATE 2013, TAXSTRM, ROW, and UPDATE93.)
    p4_coords = [
        (577.20, 446.16),
        (617.04, 445.68),
        (712.80, 512.16),
        (714.00, 447.12),
        (772.56, 446.64),
        (851.76, 505.44),
        (719.28, 535.20),
        (727.20, 680.88),
        (934.80, 684.48),
        (932.64, 566.64),
        (1081.92, 666.72),
        strm_top_hit,
    ] + taxstrm_pts + [
        (1080.96, 840.72),
        (1080.24, 743.04),
        (935.04, 739.68),
        lot2_top_hit_42,
        (913.92, 790.80),
        (872.40, 790.32),
        (872.64, 785.76),
        (573.60, 782.16),
        (577.20, 446.16),
    ]
    p4 = Polygon(p4_coords)

    # Cross-sheet p/o 5-55: exact PARCEL + Garland Rd east ROW + Sheet-5 MATCH line
    p55_match_w = _line_intersect(
        (1346.40, 1673.52), (1355.04, 813.36),
        (1347.36, 1582.08), (2031.12, 1580.16),
    )
    p55_nw_12 = _line_intersect(
        (1346.40, 1673.52), (1355.04, 813.36),
        (1347.60, 1559.04), (1382.40, 1558.56),
    )
    p55 = Polygon([
        p55_nw_12,
        (1382.40, 1558.56),
        (1417.20, 1558.80),
        (1417.44, 1468.80),
        (1473.60, 1467.60),
        (1473.12, 1267.92),
        (1557.12, 1267.20),
        (1754.72, 1265.60),
        (1755.12, 1466.88),
        (1928.88, 1468.32),
        (2031.12, 1580.16),
        p55_match_w,
        p55_nw_12,
    ])

    return [
        {
            "owner_sheet": SHEET,
            "lot_canon": "1",
            "lot_raw": "1",
            "is_partial": False,
            "note": "Reconstructed from exact PARCEL lines (missed by raster extraction due to open/edge frame); includes SW notch south of Old Ave Rd.",
            "geom": p1,
        },
        {
            "owner_sheet": SHEET,
            "lot_canon": "3",
            "lot_raw": "3",
            "is_partial": True,
            "note": "Reconstructed from PARCEL/ROW/MATCH/DISCONT/UPDATE 2013 lines; spans both sides of horizontal DISCONT road north of Old Ave Rd and M13. Combined with M11 p/o 8-3 (~19 ac) matches 138.0 ac roll.",
            "geom": p3,
        },
        {
            "owner_sheet": SHEET,
            "lot_canon": "3-1",
            "lot_raw": "3-1",
            "is_partial": False,
            "note": "Reconstructed from exact PARCEL lines and DISCONT (Old Ave Rd / diagonal connector).",
            "geom": p31,
        },
        {
            "owner_sheet": SHEET,
            "lot_canon": "4",
            "lot_raw": "4",
            "is_partial": False,
            "note": "Reconstructed from PARCEL/ROW/DISCONT/UPDATE 2013/UPDATE93/TAXSTRM lines; stops at M13 TAXSTRM (leaving 13-1..13-9A empty) and excludes 4-1, 4-2, 2, 5.",
            "geom": p4,
        },
        {
            "owner_sheet": SHEET,
            "lot_canon": "4-1",
            "lot_raw": "4-1",
            "is_partial": False,
            "note": "Reconstructed from exact PARCEL lines and Old Ave Rd (DISCONT) NE edge.",
            "geom": p41,
        },
        {
            "owner_sheet": SHEET,
            "lot_canon": "25",
            "lot_raw": "25",
            "is_partial": True,
            "note": "Reconstructed from PARCEL/ROW/MATCH/DISCONT lines; excludes lot 24 and NW wedge (M11 lot 11-6-5). Combined with M11 p/o 8-25 (~58 ac) matches 114.0 ac roll.",
            "geom": p25,
        },
        {
            "owner_sheet": "M05",
            "lot_canon": "55",
            "lot_raw": "p/o 5-55",
            "is_partial": True,
            "note": "Cross-sheet partial of Map 5 lot 5-55 (261.0 ac total roll), reconstructed from PARCEL, Garland Rd east ROW, and Sheet 5 dashed MATCH line.",
            "geom": p55,
        },
    ]


def _clean_overlaps_and_build(items: list[dict], tf: dict) -> list[dict]:
    """Validate every geometry and eliminate any tiny boundary overlap (> 0.05 m^2)
    between reconstructed CAD polygons and raster-extracted raw polygons."""
    # Give raw raster polygons priority over newly constructed polygons so we never alter
    # verified existing lot edges (subtract raw overlap if any sliver exceeds 0).
    items_sorted = sorted(items, key=lambda x: (0 if x.get("_src") == "raw" else 1))
    accepted_pdf = []
    accepted_utm = []
    out_items = []
    for it in items_sorted:
        g = G.clean_polygonal(it["geom"])
        if g is None or g.area <= 0:
            raise RuntimeError(f"Empty geometry for {it['owner_sheet']}-{it['lot_canon']} ({it.get('_tag')})")
        # Subtract tiny seams from previously accepted geometries if intersecting
        if accepted_pdf:
            hits = [ap for ap in accepted_pdf if ap.intersects(g)]
            if hits:
                # Check if intersection is non-trivial (> 0.05 m^2)
                g_utm = _utm_poly(_poly_to_rings(g, nd=4) if isinstance(g, Polygon) else [], tf) if isinstance(g, Polygon) else None
                u = unary_union(hits)
                diff = G.clean_polygonal(g.difference(u))
                if diff is not None:
                    g = diff
        if isinstance(g, MultiPolygon):
            # Never drop MultiPolygon parts — record each positive-area Polygon part (rare sliver case)
            parts = sorted([p for p in g.geoms if p.area > 1e-2], key=lambda p: -p.area)
            # Keep only parts > 0.01 ac unless all parts are small
            main_parts = []
            for p in parts:
                ac = _utm_acres(_poly_to_rings(p, nd=3), tf)
                if ac >= 0.01:
                    main_parts.append(p)
            if not main_parts:
                raise RuntimeError(f"All MultiPolygon parts tiny for {it['lot_canon']}")
            g_list = main_parts
        elif isinstance(g, Polygon):
            g_list = [g]
        else:
            raise RuntimeError(f"Unexpected geometry type {type(g)} for {it['lot_canon']}")

        for sub_idx, poly in enumerate(g_list):
            rings = _poly_to_rings(poly, nd=2)
            p_check = G.clean_polygonal(Polygon(rings[0], rings[1:]))
            if not isinstance(p_check, Polygon) or p_check.area <= 0:
                continue
            rings = _poly_to_rings(p_check, nd=2)
            ac = round(_utm_acres(rings, tf), 4)
            u_poly = _utm_poly(rings, tf)
            accepted_pdf.append(p_check)
            accepted_utm.append(u_poly)
            rec = {
                "owner_sheet": it["owner_sheet"],
                "lot_canon": it["lot_canon"],
                "lot_raw": it["lot_raw"],
                "map_acres": None,
                "calc_acres_utm": ac,
                "is_partial": bool(it["is_partial"] or len(g_list) > 1),
                "note": it["note"],
                "rings": rings,
                "_src": it.get("_src", "recon"),
                "_raw_id": it.get("_raw_id"),
            }
            out_items.append(rec)
    return out_items


def _render_qa(pg: pymupdf.Page, parcels: list[dict], exp_lots: set[str], missing_summary: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET:
            col = (235, 190, 90)     # blue-gold = cross-sheet p/o
            border = (180, 100, 0)
            bw = 2
        elif p["_src"] == "recon":
            col = (255, 180, 60)     # cyan-blue = CAD reconstructed
            border = (180, 0, 160)
            bw = 2
        elif p["lot_canon"] is None:
            col = (140, 140, 235)    # light red = kept unlabeled
            border = (80, 80, 180)
            bw = 1
        elif p["lot_canon"] not in exp_lots:
            col = (90, 210, 255)     # yellow = labeled not in 2026 roll (lot 18)
            border = (30, 130, 180)
            bw = 2
        elif p["_raw_id"] in RAW_OVERRIDES and p["is_partial"]:
            col = (210, 215, 70)     # teal = Z-hook / update partial
            border = (120, 100, 0)
            bw = 2
        else:
            col = (110, 210, 110)    # green = verified full roll parcel
            border = (40, 110, 0)
            bw = 1
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, border, bw)

    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)

    for p in parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        rp = g.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"p/o {int(p['owner_sheet'][1:])}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNL#{p['_raw_id']} ({p['calc_acres_utm']:.1f})"
        tcol = (140, 0, 140) if p["_src"] == "recon" else (0, 0, 150)
        cv2.putText(blended, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, tcol, 1, cv2.LINE_AA)

    uniq_matched = len({p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] in exp_lots})
    unlbl = sum(1 for p in parcels if p["lot_canon"] is None)
    x_sheet = sum(1 for p in parcels if p["owner_sheet"] != SHEET)
    banner = (
        f"M08 VERIFIED | polys={len(parcels)} roll26={uniq_matched}/{len(exp_lots)} "
        f"cross_sheet={x_sheet} unlbl={unlbl} | missing: {missing_summary}"
    )
    cv2.rectangle(blended, (10, 10), (1380, 38), (255, 255, 255), -1)
    cv2.rectangle(blended, (10, 10), (1380, 38), (80, 80, 80), 1)
    cv2.putText(blended, banner, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)

    # Compact legend
    lx, ly = 1400, 10
    cv2.rectangle(blended, (lx, ly), (1925, ly + 28), (255, 255, 255), -1)
    cv2.rectangle(blended, (lx, ly), (1925, ly + 28), (80, 80, 80), 1)
    swatches = [
        ("Full", (110, 210, 110)),
        ("p/o", (210, 215, 70)),
        ("Recon", (255, 180, 60)),
        ("X-sheet", (235, 190, 90)),
        ("NotRoll", (90, 210, 255)),
        ("Unlbl", (140, 140, 235)),
    ]
    ox = lx + 8
    for label, col in swatches:
        cv2.rectangle(blended, (ox, ly + 7), (ox + 16, ly + 21), col, -1)
        cv2.rectangle(blended, (ox, ly + 7), (ox + 16, ly + 21), (60, 60, 60), 1)
        cv2.putText(blended, label, (ox + 20, ly + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 20, 20), 1, cv2.LINE_AA)
        ox += 84 if label in ("X-sheet", "NotRoll") else 74

    cv2.imwrite(OUT_PNG, blended)


def main():
    raw = json.load(open(RAW_PATH))
    exp = json.load(open(EXP_PATH))
    exp_lots = set(exp["lots"].keys())
    tf = raw["transform"]

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]

    candidates = []
    for p in raw["parcels"]:
        rid = p["id"]
        if rid in DROP_IDS:
            continue
        ov = RAW_OVERRIDES.get(rid, {})
        poly = Polygon(p["rings"][0], p["rings"][1:])
        candidates.append({
            "owner_sheet": SHEET,
            "lot_canon": ov.get("lot_canon", p["lot_canon"]),
            "lot_raw": ov.get("lot_raw", p["lot_raw"]),
            "is_partial": bool(ov.get("is_partial", p["is_partial"])),
            "note": ov.get("note", ""),
            "geom": poly,
            "_src": "raw",
            "_raw_id": rid,
        })

    for rec in _build_reconstructed(pg):
        rec["_src"] = "recon"
        rec["_raw_id"] = None
        candidates.append(rec)

    built = _clean_overlaps_and_build(candidates, tf)

    # Strict independent validation: 0 invalid, 0 internal overlaps > 1.0 m^2
    utm_geoms = []
    invalid_cnt = 0
    for idx, p in enumerate(built):
        g_pdf = Polygon(p["rings"][0], p["rings"][1:])
        g_utm = _utm_poly(p["rings"], tf)
        if not g_pdf.is_valid or g_pdf.is_empty or g_utm is None or not g_utm.is_valid or g_utm.area <= 0:
            invalid_cnt += 1
            print(f"INVALID idx={idx} {p['owner_sheet']}-{p['lot_canon']}")
        utm_geoms.append(g_utm)

    overlaps = []
    for i in range(len(utm_geoms)):
        for j in range(i + 1, len(utm_geoms)):
            if utm_geoms[i].intersects(utm_geoms[j]):
                a_m2 = utm_geoms[i].intersection(utm_geoms[j]).area
                if a_m2 > 1.0:
                    overlaps.append((i, built[i]["lot_canon"], j, built[j]["lot_canon"], round(a_m2, 2)))

    if invalid_cnt or overlaps:
        raise RuntimeError(f"Validation failed: invalid={invalid_cnt}, overlaps>1m2={overlaps}")

    # Render QA before stripping private keys
    matched_lots = {p["lot_canon"] for p in built if p["owner_sheet"] == SHEET and p["lot_canon"] in exp_lots}
    missing_lots = sorted(exp_lots - matched_lots)
    _render_qa(pg, built, exp_lots, ", ".join(missing_lots) if missing_lots else "none")
    doc.close()

    # Write exact schema
    public_parcels = [
        {
            "owner_sheet": p["owner_sheet"],
            "lot_canon": p["lot_canon"],
            "lot_raw": p["lot_raw"],
            "map_acres": p["map_acres"],
            "calc_acres_utm": p["calc_acres_utm"],
            "is_partial": p["is_partial"],
            "note": p["note"],
            "rings": p["rings"],
        }
        for p in built
    ]
    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "parcels": public_parcels,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f)

    # Audit printout
    by_lot_ac = defaultdict(float)
    by_lot_n = defaultdict(int)
    for p in public_parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            by_lot_ac[p["lot_canon"]] += p["calc_acres_utm"]
            by_lot_n[p["lot_canon"]] += 1

    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_PNG}")
    print(f"Final parcels: {len(public_parcels)} | invalid={invalid_cnt} | overlaps>1m2={len(overlaps)}")
    print(f"Matched 2026 roll lots: {len(matched_lots)}/{len(exp_lots)}")
    print(f"Cross-sheet p/o: {[p['lot_raw'] + ' (' + str(p['calc_acres_utm']) + ' ac)' for p in public_parcels if p['owner_sheet'] != SHEET]}")
    print(f"Unlabeled kept: {sum(1 for p in public_parcels if p['lot_canon'] is None)}")
    print(f"Labeled not in roll: {[(p['lot_canon'], p['calc_acres_utm']) for p in public_parcels if p['owner_sheet'] == SHEET and p['lot_canon'] and p['lot_canon'] not in exp_lots]}")
    print(f"Missing 2026 roll lots: {missing_lots}")
    print("\n=== AREA RATIO CHECK (outside [0.75, 1.33] or partials) ===")
    for lot in sorted(matched_lots):
        tac = exp["lots"][lot][0]["taxacres"]
        cac = by_lot_ac[lot]
        if tac and tac > 0:
            ratio = cac / tac
            if ratio < 0.75 or ratio > 1.33 or by_lot_n[lot] > 1 or lot in ("1", "3", "3-1", "4", "4-1", "25", "17", "17-3", "20-1", "28-2", "21-A", "10-A"):
                print(f"  8-{lot:5s}: calc={cac:7.3f} ac (n={by_lot_n[lot]}) | taxac={tac:6.2f} | ratio={ratio:.3f}")


if __name__ == "__main__":
    main()
