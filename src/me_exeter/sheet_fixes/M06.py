"""Verification and CAD vector cleanup for Exeter, ME (23019) tax map sheet M06 (2026).

Standalone runnable:
    python3 src/me_exeter/sheet_fixes/M06.py

Outputs:
    data/exeter/work/M06.verified.json
    qa/exeter/M06_verified.png
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, snap, unary_union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ME_EXETER_DIR = os.path.dirname(SCRIPT_DIR)
if ME_EXETER_DIR not in sys.path:
    sys.path.insert(0, ME_EXETER_DIR)

import config as C
import geo_utils as G

SHEET = "M06"
MAP_NUM = "6"
MAP_CODE = "006"

# Raw polygon IDs from M06.raw_polys.json to drop (stream channel interiors between TAXSTRM banks).
DROP_STREAM_IDS = {6, 12, 39, 55, 63, 82, 85, 86, 96, 97}

# Interior ponds / wedge to absorb into their enclosing lot polygon.
# Wholly-interior ponds (#28 inside lot 4, #124 inside lot 20, #110 inside W_of_22) are filled via exterior ring.
# Edge-adjacent polygons (#103 inside lot 30, #38 wedge under 40/41 line) are bridged into their enclosing lot.
DROP_POND_IDS = {28, 110, 124}
BRIDGE_INTO_LOT = {
    103: "30",  # resolved to raw #95 (multi-label 16-2/30)
    38: "40",   # resolved to raw #31 (lot 40)
}

# Explicit overrides for raw polygons (keyed by raw id).
# Values: dict of owner_sheet, lot_canon, lot_raw, is_partial, note
RAW_OVERRIDES = {
    # Cross-sheet p/o already extracted
    1: {
        "owner_sheet": "M09",
        "lot_canon": "39",
        "lot_raw": "P/O 9-39",
        "is_partial": True,
        "note": "cross-sheet partial of Map 9 lot 39 (25.0 ac on roll)",
    },
    # Unlabeled strip between discontinued Butters Rd PARCEL line and 1-1's UPDATE 2013 west line
    2: {
        "owner_sheet": SHEET,
        "lot_canon": None,
        "lot_raw": None,
        "is_partial": False,
        "note": "unlabeled strip between discontinued Butters Rd and 2013 line of 1-1; no label or tie hook",
    },
    # Multi-label polygons (smaller leader-pointed lots are separate raw polygons below)
    13: {
        "owner_sheet": SHEET,
        "lot_canon": "44",
        "lot_raw": "44",
        "is_partial": False,
        "note": "label 45 fell inside 44; leader arrow for 45 points to raw #42",
    },
    75: {
        "owner_sheet": SHEET,
        "lot_canon": "53",
        "lot_raw": "53",
        "is_partial": False,
        "note": "label 55 fell inside 53; leader arrow for 55 points to raw #118",
    },
    79: {
        "owner_sheet": SHEET,
        "lot_canon": "12",
        "lot_raw": "12",
        "is_partial": False,
        "note": "label 16-1 fell inside 12; leader arrow for 16-1 points to raw #90",
    },
    95: {
        "owner_sheet": SHEET,
        "lot_canon": "30",
        "lot_raw": "30",
        "is_partial": False,
        "note": "label 16-2 fell inside 30; leader arrow for 16-2 points to raw #93; pond #103 unioned; map 4.91 ac vs roll 9.5 ac (check with 6-30-4 and P/O 30-1)",
    },
    # Leader-pointed lots & cemetery
    42: {
        "owner_sheet": SHEET,
        "lot_canon": "45",
        "lot_raw": "45",
        "is_partial": False,
        "note": "leader arrow from label 45 points to this box (roll 0.18 ac)",
    },
    69: {
        "owner_sheet": SHEET,
        "lot_canon": "35-6",
        "lot_raw": "35-6",
        "is_partial": False,
        "note": "cemetery symbol (†) on Eaton Rd; matches roll 6-35-6 TOWN OF EXETER (1.0 ac, exempt)",
    },
    90: {
        "owner_sheet": SHEET,
        "lot_canon": "16-1",
        "lot_raw": "16-1",
        "is_partial": False,
        "note": "leader arrow from label 16-1 points to this box south of stream (roll 0.2 ac)",
    },
    93: {
        "owner_sheet": SHEET,
        "lot_canon": "16-2",
        "lot_raw": "16-2",
        "is_partial": False,
        "note": "leader arrow from label 16-2 points to this box on Fogler Rd (roll 0.38 ac)",
    },
    118: {
        "owner_sheet": SHEET,
        "lot_canon": "55",
        "lot_raw": "55",
        "is_partial": False,
        "note": "leader arrow from label 55 points to this 75x300 lot on Lougee Rd (0.44 ac vs roll 2.54 ac)",
    },
    # Land-hooked partials (emitted separately for clip_merge dissolve into MultiPolygon)
    7: {
        "owner_sheet": SHEET,
        "lot_canon": "43",
        "lot_raw": "43",
        "is_partial": True,
        "note": "land-hooked across stream to 43",
    },
    35: {
        "owner_sheet": SHEET,
        "lot_canon": "3-2",
        "lot_raw": "3-2",
        "is_partial": True,
        "note": "land-hooked across parcel line to 3-2",
    },
    36: {
        "owner_sheet": SHEET,
        "lot_canon": "33",
        "lot_raw": "33",
        "is_partial": True,
        "note": "land-hooked across stream to 33",
    },
    92: {
        "owner_sheet": SHEET,
        "lot_canon": None,
        "lot_raw": None,
        "is_partial": False,
        "note": "unlabeled 5.42 ac strip north of stream, land-hooked south across stream to unlabeled 30.4 ac block west of 6-22 (no label on 2026 Map 6 and no matching 30-35 ac unmapped roll acct)",
    },
    108: {
        "owner_sheet": SHEET,
        "lot_canon": "30-1",
        "lot_raw": "P/O 30-1",
        "is_partial": True,
        "note": "labeled P/O 30-1 with UPDATE 2025 red hook to 30-1; check vs unmapped roll 6-30-4 (17.0 ac, Malcolm Peirce)",
    },
    112: {
        "owner_sheet": SHEET,
        "lot_canon": "30-2",
        "lot_raw": "30-2",
        "is_partial": True,
        "note": "land-hooked to 30-2",
    },
    122: {
        "owner_sheet": SHEET,
        "lot_canon": "27-1",
        "lot_raw": "27-1",
        "is_partial": True,
        "note": "land-hooked wedge at NE corner of 27-1",
    },
    # Lot-canon normalization to match 2026 tax roll (hyphenated letter suffixes)
    29: {
        "owner_sheet": SHEET,
        "lot_canon": "40-A",
        "lot_raw": "40A",
        "is_partial": False,
        "note": "normalized 40A -> 40-A to match 2026 roll",
    },
    50: {
        "owner_sheet": SHEET,
        "lot_canon": "40-B",
        "lot_raw": "40B",
        "is_partial": False,
        "note": "normalized 40B -> 40-B to match 2026 roll",
    },
    102: {
        "owner_sheet": SHEET,
        "lot_canon": "17-A",
        "lot_raw": "17A",
        "is_partial": False,
        "note": "normalized 17A -> 17-A to match 2026 roll",
    },
    # Informative notes on roll mismatches / sub-accounts / unmapped labels
    9: {
        "note": "in 2026 tax roll as unparsed acct 607 (MERRITT, GENA E, 51.2 ac, situs '27 AVENUE EXTENSION 06-001')",
    },
    16: {
        "note": "roll 6-4-1 is 12.0 ac (Crane Farms LLC); 4-1..4-6 sum to 11.35 ac (4-2..4-6 lack separate roll accts)",
    },
    17: {"note": "labeled separately on 2026 map; no separate 2026 roll acct (likely assessed with 6-4-1)"},
    18: {"note": "labeled separately on 2026 map; no separate 2026 roll acct (likely assessed with 6-4-1)"},
    19: {"note": "labeled separately on 2026 map; no separate 2026 roll acct (likely assessed with 6-4-1)"},
    21: {"note": "labeled separately on 2026 map; no separate 2026 roll acct (likely assessed with 6-4-1)"},
    23: {"note": "labeled separately on 2026 map; no separate 2026 roll acct (likely assessed with 6-4-1)"},
    117: {"note": "labeled 56 (150x300) on 2026 map; no 2026 roll acct"},
    4: {"note": "roll also has 6-43-1 (50.2 ac, same owners Emery); not split on 2026 map (43+43-1=120.2 ac vs map 118.66 ac)"},
    5: {"note": "part of 3-2 (other partial is #35 hooked across parcel line)"},
    25: {"note": "interior pond #28 unioned into lot 4"},
    31: {"note": "wedge #38 under 40/41 UPDATE 2013 line unioned into lot 40"},
    32: {"note": "main 6-7 parcel (93.20 ac vs roll 96.0 ac)"},
    56: {"note": "part of 33 (other partial is #36 hooked across stream)"},
    77: {"note": "roll also has sub-acct 6-11-ON (auto-joined by clip_merge)"},
    10: None,  # placeholder checked dynamically
}
RAW_OVERRIDES.pop(10, None)


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext_u, hs_u).area) / 4046.8564224


def _poly_utm(poly: Polygon, tf: dict) -> Polygon:
    ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return Polygon(ext_u, hs_u)


def _poly_to_rings(poly: Polygon) -> list:
    rings = [[[round(float(x), 2), round(float(y), 2)] for x, y in poly.exterior.coords]]
    for h in poly.interiors:
        rings.append([[round(float(x), 2), round(float(y), 2)] for x, y in h.coords])
    return rings


def _in_legend_or_title(x: float, y: float) -> bool:
    if x < 460 and y > 960:
        return True
    if x > 2200 and y > 1300:
        return True
    if x < 100 or x > 2500 or y < 30 or y > 1700:
        return True
    return False


def _extract_segs(items):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                    out.append((prev, (x, y)))
                prev = (x, y)
    return out


def _build_open_edge_vector_parcels(pg: pymupdf.Page, existing_union) -> list[dict]:
    """Close dashed MATCH-line boundaries from exact PDF vector linework for p/o 9-16, P/O 3-5-2, P/O 3-7, 57, and unlabeled block west of 6-22."""
    bdy_layers = {"PARCEL", "PARCELS", "BOUND", "ROW", "TAXSTRM"}
    segs = []
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in bdy_layers or ly.upper().startswith("UPD"):
            for a, b in _extract_segs(d.get("items") or []):
                mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                if _in_legend_or_title(mx, my):
                    continue
                segs.append(LineString([a, b]))

    # Bridge the dashed MATCH lines collinearly using exact CAD MATCH endpoints:
    # North match (Map 9): d[213] left=(967.20, 136.32) to d[219] right=(1464.24, 147.12)
    # West edge gap of p/o 9-16: d[213] left=(967.20, 136.32) to d[309] left=(966.00, 164.40)
    # South-west match (Map 3): d[69] left=(521.04, 1522.56) to d[75] right=(1028.16, 1532.88)
    # South-east match (Map 3): d[76] left=(1635.84, 1578.72) extended past d[78] (1888.80, 1582.32) to hit Eaton Rd d[17]
    # West match (Map 5): d[135..137] from (535.92, 970.32) to (531.36, 1130.40) (extended slightly to hit stream & Folger Rd)
    dx_se, dy_se = 1888.80 - 1635.84, 1582.32 - 1578.72
    se_end = (1888.80 + 0.04 * dx_se, 1582.32 + 0.04 * dy_se)
    bridge_lines = [
        LineString([(967.20, 136.32), (1464.24, 147.12)]),
        LineString([(967.20, 136.32), (966.00, 164.40)]),
        LineString([(521.04, 1522.56), (1028.16, 1532.88)]),
        LineString([(1635.84, 1578.72), se_end]),
        LineString([(536.16, 965.50), (531.36, 1131.50)]),
    ]
    u = unary_union(segs + bridge_lines)
    u_sn = snap(u, u, 1.0)
    faces = [f for f in polygonize(unary_union(u_sn)) if f.area > 50.0]

    def _find_faces(pts: list[tuple[float, float]]) -> list[Polygon]:
        found = []
        seen = set()
        for x, y in pts:
            p = Point(x, y)
            hits = [f for f in faces if f.contains(p)]
            if not hits:
                raise RuntimeError(f"No vector-polygonized face contains seed point ({x}, {y})")
            best = min(hits, key=lambda g: g.area)
            key = round(best.area, 2)
            if key not in seen:
                seen.add(key)
                found.append(best)
        return found

    specs = [
        {
            "seeds": [(1287.17, 178.69)],
            "owner_sheet": "M09",
            "lot_canon": "16",
            "lot_raw": "p/o 9-16",
            "is_partial": True,
            "fill_holes": False,
            "note": "cross-sheet partial of Map 9 lot 16 (238.0 ac on roll); closed along north MATCH line to Map 9",
        },
        {
            "seeds": [(609.47, 1428.94), (650.0, 1505.0), (824.42, 1484.29)],
            "owner_sheet": "M03",
            "lot_canon": "5-2",
            "lot_raw": "P/O 3-5-2",
            "is_partial": True,
            "fill_holes": False,
            "note": "cross-sheet partial of Map 3 lot 5-2 (75.12 ac on roll); closed along south MATCH line (dissolved across internal UPDATE 2013 line)",
        },
        {
            "seeds": [(984.74, 1460.14)],
            "owner_sheet": "M03",
            "lot_canon": "7",
            "lot_raw": "P/O 3-7",
            "is_partial": True,
            "fill_holes": False,
            "note": "cross-sheet partial of Map 3 lot 7 (26.8 ac on roll); closed along south MATCH line to Map 3",
        },
        {
            "seeds": [(1714.93, 1432.13)],
            "owner_sheet": SHEET,
            "lot_canon": "57",
            "lot_raw": "57",
            "is_partial": True,
            "fill_holes": False,
            "note": "closed along south MATCH line to Map 3; remainder shown on M03 as p/o 6-57 (roll 162.0 ac)",
        },
        {
            "seeds": [(620.0, 1060.0)],
            "owner_sheet": SHEET,
            "lot_canon": None,
            "lot_raw": None,
            "is_partial": False,
            "fill_holes": True,  # fills interior pond #110
            "note": "unlabeled ~30.4 ac tract east of Butters Rd / west of 6-22 (pond #110 filled); closed along west MATCH line to Map 5; land-hooked across stream to #92 (5.42 ac); no label on 2026 Map 6 and no matching 30-35 ac unmapped roll acct",
        },
    ]

    out = []
    for sp in specs:
        f_list = _find_faces(sp["seeds"])
        geom = G.clean_polygonal(unary_union(f_list))
        if sp.get("fill_holes"):
            polys_raw = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
            main_p = max(polys_raw, key=lambda g: g.area)
            geom = G.clean_polygonal(Polygon(main_p.exterior))
        # Subtract existing raster-extracted neighbors so 0.25 pt dilation never overlaps
        geom = G.clean_polygonal(geom.difference(existing_union))
        polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
        polys = [p for p in polys if p.area > 50.0]
        if not polys:
            raise RuntimeError(f"Empty geometry after difference for {sp['lot_raw']}")
        # Pick largest clean polygon (drop < 50 pt^2 slivers from 0.25 pt dilation)
        main_poly = max(polys, key=lambda g: g.area)
        out.append({
            "geom": G.clean_polygonal(Polygon(main_poly.exterior)) if sp.get("fill_holes") else main_poly,
            "owner_sheet": sp["owner_sheet"],
            "lot_canon": sp["lot_canon"],
            "lot_raw": sp["lot_raw"],
            "is_partial": sp["is_partial"],
            "note": sp["note"],
        })
    return out


def _render_qa(pg: pymupdf.Page, parcels: list[dict], exp_lots: dict, out_path: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        ext_pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        holes_pts = [np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32) for h in p["rings"][1:]]
        if p["owner_sheet"] != SHEET:
            col = (230, 200, 90)   # cyan-blue: cross-sheet p/o
        elif p["lot_canon"] is None:
            col = (140, 120, 240)  # pink-red: unlabeled kept
        elif p["lot_canon"] in exp_lots:
            col = (110, 210, 110)  # green: matched 2026 roll
        else:
            col = (90, 220, 255)   # yellow: labeled not in expected roll
        cv2.fillPoly(overlay, [ext_pts], col)
        for hp in holes_pts:
            cv2.fillPoly(overlay, [hp], (255, 255, 255))
        cv2.polylines(img, [ext_pts], True, (140, 50, 0), 1)
        for hp in holes_pts:
            cv2.polylines(img, [hp], True, (140, 50, 0), 1)

    blended = cv2.addWeighted(overlay, 0.32, img, 0.68, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"{p['owner_sheet']}:{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            sfx = "*" if p["is_partial"] else ""
            tag = f"{p['lot_canon']}{sfx} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNL ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 160), 1, cv2.LINE_AA)

    # Legend in blank lower space left of EXETER title block (image is 1944x1296)
    lx, ly = 1430, 1222
    entries = [
        ((110, 210, 110), "M06 matched 2026 roll (* = partial)"),
        ((90, 220, 255), "M06 labeled, not in expected roll"),
        ((230, 200, 90), "Cross-sheet p/o (M03/M09)"),
        ((140, 120, 240), "Unlabeled real strip kept"),
    ]
    for idx, (col, txt) in enumerate(entries):
        yy = ly + idx * 18
        cv2.rectangle(blended, (lx, yy - 10), (lx + 14, yy + 2), col, -1)
        cv2.rectangle(blended, (lx, yy - 10), (lx + 14, yy + 2), (80, 80, 80), 1)
        cv2.putText(blended, txt, (lx + 20, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, blended)


def build():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = exp["lots"]
    tf = raw["transform"]

    raw_by_id = {p["id"]: p for p in raw["parcels"]}
    raw_geoms = {p["id"]: G.clean_polygonal(Polygon(p["rings"][0], p["rings"][1:])) for p in raw["parcels"]}

    # Verify pond/wedge target raw IDs dynamically
    lot_to_id = {p["lot_canon"]: p["id"] for p in raw["parcels"] if p["lot_canon"]}
    fill_hole_targets = {lot_to_id["4"], lot_to_id["20"]}
    bridge_targets = {
        95: [raw_geoms[103]],                 # pond #103 -> lot 30 (raw #95)
        lot_to_id["40"]: [raw_geoms[38]],     # wedge #38 -> lot 40 (raw #31)
    }
    absorbed = DROP_POND_IDS | set(BRIDGE_INTO_LOT.keys())

    # Add informative notes for parcels found by lot_canon
    extra_notes_by_lot = {
        "20": "interior pond #124 filled into lot 20",
        "41": "roll also has sub-acct 6-41-ON Exeter Mills Road Solar LLC (auto-joined by clip_merge)",
        "27-1": "other partial is #122 land-hooked wedge at NE corner",
        "30-1": "other partial is #108 (P/O 30-1, UPDATE 2025 red hook)",
        "30-2": "other partial is #112 land-hooked strip",
    }

    # Precompute union of all OTHER kept raw polygons to clip bridged seams against overlaps
    other_union_by_target = {}
    for tgt_id in bridge_targets:
        others = [
            raw_geoms[p["id"]] for p in raw["parcels"]
            if p["id"] not in DROP_STREAM_IDS and p["id"] not in absorbed and p["id"] != tgt_id
        ]
        other_union_by_target[tgt_id] = unary_union(others)

    items = []
    for p in raw["parcels"]:
        pid = p["id"]
        if pid in DROP_STREAM_IDS or pid in absorbed:
            continue
        geom = raw_geoms[pid]
        if pid in fill_hole_targets:
            geom = G.clean_polygonal(Polygon(geom.exterior))
        if pid in bridge_targets:
            # Close the 1.0-1.4 pt stroke gap cleanly via morph close, then clip against neighbors
            merged = unary_union([geom] + bridge_targets[pid])
            closed = merged.buffer(1.0, join_style=2).buffer(-1.0, join_style=2)
            # Only add bridged seam area outside existing neighbors; preserve original tgt+src core
            seam = closed.difference(other_union_by_target[pid])
            geom = G.clean_polygonal(unary_union([merged, seam]))
            if isinstance(geom, Polygon):
                geom = G.clean_polygonal(Polygon(geom.exterior))
            else:
                # Pick largest polygon (drop any < 1 pt^2 detached artifact)
                geom = max(geom.geoms, key=lambda g: g.area)
        if not isinstance(geom, Polygon):
            raise RuntimeError(f"Expected single Polygon after cleanup for raw #{pid}, got {geom.geom_type}")

        ov = RAW_OVERRIDES.get(pid, {})
        osh = ov.get("owner_sheet", SHEET)
        lc = ov["lot_canon"] if "lot_canon" in ov else p["lot_canon"]
        lr = ov["lot_raw"] if "lot_raw" in ov else p["lot_raw"]
        is_po = ov.get("is_partial", bool(p["is_partial"]))
        note = ov.get("note", "")
        if not note and osh == SHEET and lc in extra_notes_by_lot:
            note = extra_notes_by_lot[lc]

        items.append({
            "raw_id": pid,
            "geom": geom,
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lr,
            "is_partial": is_po,
            "note": note,
        })

    # Close dashed MATCH lines for open-edge parcels: p/o 9-16, P/O 3-5-2, P/O 3-7, 57
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    existing_union = unary_union([it["geom"] for it in items])
    vec_items = _build_open_edge_vector_parcels(pg, existing_union)
    for vi in vec_items:
        vi["raw_id"] = None
        items.append(vi)

    # Build output parcel dicts
    parcels = []
    utm_polys = []
    for it in items:
        geom = G.clean_polygonal(it["geom"])
        if geom is None or not isinstance(geom, Polygon):
            raise RuntimeError(f"Non-single-Polygon item: {it['lot_canon']} ({it['raw_id']})")
        ac = _poly_utm_acres(geom, tf)
        parcels.append({
            "owner_sheet": it["owner_sheet"],
            "lot_canon": it["lot_canon"],
            "lot_raw": it["lot_raw"],
            "map_acres": None,
            "calc_acres_utm": round(ac, 3),
            "is_partial": bool(it["is_partial"]),
            "note": it["note"],
            "rings": _poly_to_rings(geom),
        })
        utm_polys.append(_poly_utm(geom, tf))

    # Validation: 0 invalid geometries, 0 internal overlaps > 1 m^2
    invalid = []
    for idx, up in enumerate(utm_polys):
        if not up.is_valid:
            invalid.append((idx, parcels[idx]["owner_sheet"], parcels[idx]["lot_canon"]))
    overlaps = []
    for i in range(len(utm_polys)):
        for j in range(i + 1, len(utm_polys)):
            if not utm_polys[i].intersects(utm_polys[j]):
                continue
            ov_a = utm_polys[i].intersection(utm_polys[j]).area
            if ov_a > 1.0:
                overlaps.append((
                    round(ov_a, 2),
                    f"{parcels[i]['owner_sheet']}:{parcels[i]['lot_canon']}",
                    f"{parcels[j]['owner_sheet']}:{parcels[j]['lot_canon']}",
                ))

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f)

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    _render_qa(pg, parcels, exp_lots, out_png)

    # Metrics summary
    m6_acres = defaultdict(float)
    for p in parcels:
        if p["owner_sheet"] == SHEET and p["lot_canon"]:
            m6_acres[p["lot_canon"]] += p["calc_acres_utm"]
    matched_roll = sorted(set(m6_acres.keys()) & set(exp_lots.keys()))
    missing_roll = sorted(set(exp_lots.keys()) - set(m6_acres.keys()))
    extra_m6 = sorted(set(m6_acres.keys()) - set(exp_lots.keys()))
    cross_sheet = [p for p in parcels if p["owner_sheet"] != SHEET]
    unlabeled = [p for p in parcels if p["lot_canon"] is None]

    outliers = []
    for lc in matched_roll:
        tac = sum((r.get("taxacres") or 0) for r in exp_lots[lc])
        if tac and tac > 0:
            ratio = m6_acres[lc] / tac
            if ratio > 1.5 or ratio < 0.67:
                outliers.append((lc, round(m6_acres[lc], 3), round(tac, 3), round(ratio, 2)))

    print(f"Wrote {out_json} ({len(parcels)} parcels) and {out_png}")
    print(f"  Matched 2026 roll: {len(matched_roll)}/{len(exp_lots)}")
    print(f"  Missing 2026 roll ({len(missing_roll)}): {missing_roll}")
    print(f"  M06 labeled not in expected roll ({len(extra_m6)}): {extra_m6}")
    print(f"  Cross-sheet p/o ({len(cross_sheet)}): {[(p['owner_sheet'], p['lot_canon'], p['lot_raw'], p['calc_acres_utm']) for p in cross_sheet]}")
    print(f"  Unlabeled kept ({len(unlabeled)}): {[(p['calc_acres_utm'], p['note']) for p in unlabeled]}")
    print(f"  Invalid geoms: {len(invalid)} {invalid}")
    print(f"  Overlaps > 1 m^2: {len(overlaps)} {overlaps}")
    print(f"  Area-ratio outliers (>1.5x or <0.67x) [{len(outliers)}]:")
    for row in outliers:
        print(f"    {row[0]:8s} calc={row[1]:7.3f} roll={row[2]:7.3f} ratio={row[3]:.2f}")
    if invalid or overlaps:
        raise SystemExit(1)


if __name__ == "__main__":
    build()
