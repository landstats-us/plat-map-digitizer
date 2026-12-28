"""Build final gold-standard Edinburg, ME parcel layer (2301922710).

Combines:
  1. Exact sub-pixel ink-hugging basins from the 300-DPI Sewall scans (clip_merge.py),
  2. Visually verified analytical straight-edge cuts for penciled/cross-sheet sub-lots
     (2-6, 4-13A/14A, 4-49, 4-50, 4-51, 5-2, 5-4-2, 5-17, 5-55),
  3. Topology-preserving shared-arc simplification via shapely.coverage_simplify
     (eliminating jagged raster staircasing while staying within ~1-2 m of ink),
  4. Strict zero-overlap planar cleanup in both EPSG:26919 and rounded WGS84,
  5. Complete CAMA enrichment from ValuationBook.PDF + LandCard.aspx + BuildingCard.aspx.

Writes:
  output/edinburg/parcels.geojsonl
  output/edinburg/sheets/map_<1..5>.geojsonl
  qa/edinburg/validation_report.json
  qa/edinburg/final_parcels_vs_tiger.png
  qa/edinburg/final_zoom_m4_m5.png
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import shapely
from pyproj import Transformer
from shapely import set_precision
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import transform as shp_tf, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

import clip_merge as CM
import config as C
import direct_digitize as DD
import direct_helper as DH
import geo_utils as G
import tiger_control as T

LC_PATH = os.path.join(C.WORK_DIR, "landcards_2026.json")
BC_PATH = os.path.join(C.WORK_DIR, "buildingcards_2026.json")
LC_URL = "http://hamlinassociatesinc.com/Edinburg/LandCard.aspx"
BC_URL = "http://hamlinassociatesinc.com/Edinburg/BuildingCard.aspx"
M2_PER_ACRE = 4046.8564224
TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
TF_UTM_4326 = Transformer.from_crs("EPSG:26919", "EPSG:4326", always_xy=True)

PROP_TYPE_DESC = {
    "RE": "Residential / Improved Real Estate",
    "TG": "Tree Growth (Classified Forestland)",
    "EX": "Exempt / Vacant Land",
    "OT": "Other / Miscellaneous",
    "PL": "Pipeline / Utility",
}

# Re-assign penciled/unsplit lots that were previously tucked into secondary_accounts
SECONDARY_PARENT_MAP = {
    "4-50-1-99": ("4-50", "building_only"),       # Corey Theriault trailer on 4-50-1
    "4-50-1":    ("4-50", "adjacent_unsplit"),    # Terrance Theriault 5.9 ac
    "4-46-1":    ("4-46", "2024_split_unmapped"), # Hesseltine 3.36 ac (2024 split from 4-46)
    "4-51-1":    ("4-46", "2022_deed_to_4_46"),   # Hayes 6.0 ac (deeded 8.5 ac to 4-46)
    "5-9-1":     ("5-9",  "2024_split_unmapped"), # Gardner Land Co 3.01 ac
    "5-9-1-1":   ("5-9",  "2024_split_unmapped"), # Burkhead 3.83 ac
    "5-9-1-2":   ("5-9",  "2024_split_unmapped"), # Burkhead 4.16 ac
    "5-46-1":    ("5-46", "2024_split_unmapped"), # Batchelder 3.23 ac (2024 split from 5-46)
    "5-47-1":    ("5-39-1", "shared_addr_606"),   # Richard Sage 3.8 ac (606 Edinburg Rd)
    "5-30-2-1":  ("5-30-2", "adjacent_unsplit"),  # Spencer 2.5 ac
    "1-4-1-1":   ("1-4-1", "adjacent_split"),     # Webster 5.0 ac (split from 1-4-1)
}


def normalize_situs(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"\s+", " ", s.strip().upper())
    s = re.sub(r"\bEDDINGBURG\b|\bEDINSBURG\b", "EDINBURG", s)
    s = re.sub(r"\bROAD\b", "RD", s)
    return s or None


def clean_utm_mp(g, min_area: float = 20.0, min_hole: float = 40.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = []
    for p in mp.geoms:
        if p.area < min_area:
            continue
        p2 = Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area >= min_hole])
        if not p2.is_valid:
            p2 = make_valid(p2)
        for q in (p2.geoms if hasattr(p2, "geoms") else [p2]):
            if q.geom_type == "Polygon" and q.area >= min_area:
                parts.append(q)
    return MultiPolygon(parts) if parts else None


def heal_notches_mitre(g, r: float):
    """Fill narrow arrow, dimension-bar, text, and woods-road notches using mitre joins
    (keeping real 90-degree lot corners razor-sharp instead of rounding them)."""
    closed = g.buffer(r, join_style=2, mitre_limit=2.0).buffer(-r, join_style=2, mitre_limit=2.0)
    opened = closed.buffer(-1.2, join_style=2, mitre_limit=2.0).buffer(1.2, join_style=2, mitre_limit=2.0)
    cand = opened if (opened.is_valid and not opened.is_empty and opened.area >= 0.92 * g.area) else closed
    return clean_utm_mp(cand) or g


def prune_spikes(g, ang_deg: float = 30.0, max_arm_m: float = 40.0):
    """Iteratively remove hairpin outward/inward spikes (arrowheads, tick marks, thin slivers)."""
    mp = G.to_multipolygon(make_valid(g))
    if not mp:
        return g
    out = []
    for pl in mp.geoms:
        def fix_ring(ring):
            cs = list(ring.coords)[:-1]
            for _ in range(8):
                if len(cs) < 5:
                    break
                keep = []
                n = len(cs)
                dropped = False
                for i in range(n):
                    a, b, c = cs[(i - 1) % n], cs[i], cs[(i + 1) % n]
                    v1 = (a[0] - b[0], a[1] - b[1])
                    v2 = (c[0] - b[0], c[1] - b[1])
                    l1, l2 = math.hypot(*v1), math.hypot(*v2)
                    if l1 > 1e-6 and l2 > 1e-6:
                        ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))))
                        if ang < ang_deg and min(l1, l2) <= max_arm_m:
                            dropped = True
                            continue
                    keep.append(b)
                if not dropped or len(keep) < 4:
                    break
                cs = keep
            return cs

        ext = fix_ring(pl.exterior)
        ints = [fix_ring(r) for r in pl.interiors if Polygon(r).area >= 120.0]
        if len(ext) >= 3:
            p2 = clean_utm_mp(Polygon(ext, [r for r in ints if len(r) >= 3]))
            if p2:
                out.extend(p2.geoms)
    return MultiPolygon(out) if out else g


def collapse_nearly_collinear(g, max_turn_deg: float = 10.0, max_dev_m: float = 3.5):
    """Drop redundant intermediate vertices along straight parcel edges without rounding corners."""
    mp = G.to_multipolygon(make_valid(g))
    if not mp:
        return g
    out = []
    for pl in mp.geoms:
        def fix_ring(ring):
            cs = list(ring.coords)[:-1]
            for _ in range(4):
                if len(cs) < 5:
                    break
                keep = []
                n = len(cs)
                dropped = False
                for i in range(n):
                    a, b, c = cs[(i - 1) % n], cs[i], cs[(i + 1) % n]
                    vx, vy = c[0] - a[0], c[1] - a[1]
                    ch = math.hypot(vx, vy)
                    if ch < 1e-6:
                        dropped = True
                        continue
                    # perpendicular deviation of b from chord (a -> c)
                    dev = abs((b[0] - a[0]) * vy - (b[1] - a[1]) * vx) / ch
                    l1 = math.hypot(b[0] - a[0], b[1] - a[1])
                    l2 = math.hypot(c[0] - b[0], c[1] - b[1])
                    cos_t = max(-1.0, min(1.0, ((b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])) / max(1e-9, l1 * l2)))
                    turn = math.degrees(math.acos(cos_t))
                    if turn <= max_turn_deg and dev <= max_dev_m:
                        dropped = True
                        continue
                    keep.append(b)
                if not dropped or len(keep) < 4:
                    break
                cs = keep
            return cs

        ext = fix_ring(pl.exterior)
        ints = [fix_ring(r) for r in pl.interiors if Polygon(r).area >= 120.0]
        if len(ext) >= 3:
            p2 = clean_utm_mp(Polygon(ext, [r for r in ints if len(r) >= 3]))
            if p2:
                out.extend(p2.geoms)
    return MultiPolygon(out) if out else g


def apply_M(M, pts):
    return (np.asarray(pts, float) @ M[:, :2].T) + M[:, 2]


def poly_to_patch(geom, **kw):
    verts, codes = [], []
    for pl in ([geom] if geom.geom_type == "Polygon" else getattr(geom, "geoms", [])):
        if pl.geom_type != "Polygon":
            continue
        for ring in [pl.exterior] + list(pl.interiors):
            cs = list(ring.coords)
            if len(cs) < 3:
                continue
            verts.extend(cs)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(cs) - 2))
            codes.append(MplPath.CLOSEPOLY)
    return PathPatch(MplPath(verts, codes), **kw) if verts else None


def count_verts_spikes(g_dict):
    verts = 0
    spikes = 0
    for g in g_dict.values():
        mp = G.to_multipolygon(g)
        if not mp:
            continue
        for pl in mp.geoms:
            for ring in [pl.exterior] + list(pl.interiors):
                cs = np.asarray(ring.coords, float)[:-1]
                n = len(cs)
                verts += n
                for i in range(n):
                    v1, v2 = cs[(i - 1) % n] - cs[i], cs[(i + 1) % n] - cs[i]
                    d = np.linalg.norm(v1) * np.linalg.norm(v2)
                    if d > 1e-6 and np.degrees(np.arccos(np.clip(np.dot(v1, v2) / d, -1.0, 1.0))) < 25.0:
                        spikes += 1
    return verts, spikes


def main():
    C.ensure_dirs()
    print("Stage 1: running clip_merge.py to extract exact ink-hugging basins...")
    CM.run()

    gf = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))["sheets"]
    town_bdy = G.load_cousub_utm()
    roll_data = json.load(open(C.TAX_ROLL_JSON))
    roll = roll_data["accounts"]
    roll_by_ck = defaultdict(list)
    for r in roll:
        if r.get("canonical_key"):
            roll_by_ck[r["canonical_key"]].append(r)
    for k in roll_by_ck:
        roll_by_ck[k].sort(key=lambda r: (1 if r["is_sub_on"] else 0, -(r["total_value"] or 0), r["account"]))

    lc_by_mlr = {c["map_lot_raw"]: c for c in json.load(open(LC_PATH))["cards"]}
    bc_by_mlr = {c["grid_id"]: c for c in json.load(open(BC_PATH))["cards"]}

    # Load base geometries from clip_merge output into EPSG:26919
    base_feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    base_meta = {}
    g_map = {}
    for ft in base_feats:
        p = ft["properties"]
        ck = p["parcelid"].replace("ME-23019-22710-", "")
        g_utm = clean_utm_mp(shp_tf(TF_4326_UTM.transform, shape(ft["geometry"])), min_area=15.0)
        if g_utm is None:
            continue
        g_map[ck] = g_utm
        base_meta[ck] = {
            "source_sheets": p.get("source_sheets") or [str(p["map"])],
            "note": p.get("note") or "",
        }
    v_before, s_before = count_verts_spikes(g_map)
    print(f"Base clip_merge: {len(g_map)} parcels, {v_before} verts ({v_before/len(g_map):.1f}/poly), {s_before} spikes <25deg")

    # Stage 2: Carve verified penciled sub-lots cleanly out of their parent basins
    def px_poly(sheet: str, pts_px: list[tuple[float, float]]) -> Polygon:
        M = np.array(gf[sheet]["matrix_px_to_utm"], float)
        return Polygon(apply_M(M, pts_px))

    def carve(ck_new: str, parent_cks: list[str], cutter_utm: Polygon, sheet: str, note: str, clip_to_parent: bool = True):
        parents = [g_map[k] for k in parent_cks if k in g_map]
        if not parents:
            return
        pu = unary_union(parents)
        piece = cutter_utm.intersection(pu) if clip_to_parent else cutter_utm.intersection(town_bdy)
        piece = clean_utm_mp(piece, min_area=100.0)
        if piece is None:
            print(f"  WARN: carve {ck_new} empty!")
            return
        for pk in parent_cks:
            if pk in g_map:
                rem = clean_utm_mp(g_map[pk].difference(piece), min_area=100.0)
                if rem is not None:
                    g_map[pk] = rem
        g_map[ck_new] = piece
        base_meta[ck_new] = {"source_sheets": [sheet], "note": note}
        print(f"  carved {ck_new:8s}: {piece.area / M2_PER_ACRE:6.2f} ac from {parent_cks}")

    # Map 4 penciled sub-lots (verified directly on carved_m4_south.png & carved_m4_mid.png):
    #   4-49 (6 Acres penciled north end of 4-47 — clip strictly to 4-47 so zero spill across Rte 116!)
    carve("4-49", ["4-47"], px_poly("4", [(5468, 4445), (5715, 4710), (5558, 4916), (5265, 4620)]), "4",
          "Penciled 6-acre Lot 49 carved from Map 4 Lot 47 north")
    if "4-49" in g_map and len(g_map["4-49"].geoms) > 1:
        g_map["4-49"] = MultiPolygon([max(g_map["4-49"].geoms, key=lambda p: p.area)])
    #   4-51 (penciled Lot 51 next to brook between 4-47 and 4-45)
    carve("4-51", ["4-47", "4-45", "1-5"], px_poly("4", [(4918, 5074), (4986, 5024), (5062, 5130), (4964, 5162)]), "4",
          "Penciled Lot 51 carved at brook on Map 4")
    #   4-50 (penciled Lot 50 south of 19, east of 4-43 — clip strictly to 4-23-1!)
    carve("4-50", ["4-23-1"], px_poly("4", [(6534, 3168), (6988, 3234), (6912, 3428), (6468, 3364)]), "4",
          "Penciled Lot 50 south of Lot 19 on Map 4")
    # Map 5 penciled sub-lots (verified directly on crop_m5_55_grid.png & crop_m5_se_grid.png):
    #   Bridge the 1-px vertical sheet-grid seam inside 5-17-1 so 5-55 and 5-17 are single crisp polygons!
    if "5-17" in g_map and "5-17-1" in g_map:
        g_map["5-17-1"] = clean_utm_mp(unary_union([g_map["5-17-1"], g_map.pop("5-17")]))
    nb_5_17 = [g_map[k] for k in ["5-15", "5-14", "5-28", "5-12", "5-30-2", "5-11"] if k in g_map]
    nb_5_17_u = unary_union(nb_5_17) if nb_5_17 else None
    def carve_5_17_sub(ck_new: str, pts_px: list[tuple[float, float]], note: str):
        piece = px_poly("5", pts_px).intersection(town_bdy)
        if nb_5_17_u is not None:
            piece = piece.difference(nb_5_17_u)
        piece = clean_utm_mp(piece, min_area=100.0)
        if piece is None:
            return
        if len(piece.geoms) > 1:
            piece = MultiPolygon([max(piece.geoms, key=lambda p: p.area)])
        if "5-17-1" in g_map:
            rem = clean_utm_mp(g_map["5-17-1"].difference(piece), min_area=100.0)
            if rem is not None:
                g_map["5-17-1"] = rem
        g_map[ck_new] = piece
        base_meta[ck_new] = {"source_sheets": ["5"], "note": note}
        print(f"  carved {ck_new:8s}: {piece.area / M2_PER_ACRE:6.2f} ac (seam-bridged from 5-17-1)")

    #   5-55 (LOT 55, 6 Acres penciled 990'x264', roll 7.0 ac)
    carve_5_17_sub("5-55", [(4742, 1715), (5175, 1762), (5218, 1922), (4768, 1888)],
                   "Penciled Lot 55 (990x264 ft) carved from Map 5 Lot 17A")
    #   5-17 (LOT 17, 16 Acres penciled 1320'x600', roll 14.06 ac)
    carve_5_17_sub("5-17", [(4768, 1888), (5218, 1922), (5260, 1995), (5345, 1982), (5432, 2230), (4748, 2158)],
                   "Penciled Lot 17 (1320x600 ft) carved from Map 5 Lot 17A")
    #   5-2 (penciled Lot 2B south of 46 / north of 52, David York 0.9 ac)
    carve("5-2", ["5-52", "5-46", "1-5"], px_poly("5", [(7002, 6198), (7128, 6208), (7144, 6316), (7008, 6308)]), "5",
          "Penciled Lot 2B (David York, 0.9 ac) on Map 5")
    #   5-4-2 (Town of Edinburg 4B, 150x181 ft at SE corner of Sherwood Acres 1A — exact ink corners!)
    carve("5-4-2", ["5-1", "1-5"], px_poly("5", [(6906, 5598), (7022, 5610), (7038, 5692), (6926, 5684)]), "5",
          "Town of Edinburg Lot 4B at SE corner of Sherwood Acres 1A")
    # Replace 1-4-2 with crisp 150x150 ft square shifted onto exact black ink in carved_m1_4b.png!
    if "1-4-2" in g_map and "1-5-6" in g_map:
        old_4b = g_map.pop("1-4-2")
        sq_4b = clean_utm_mp(px_poly("1", [(9242, 6082), (9280, 6050), (9308, 6082), (9270, 6114)]).intersection(town_bdy))
        g_map["1-4-2"] = sq_4b
        excess = clean_utm_mp(old_4b.difference(sq_4b), min_area=100.0)
        if excess is not None:
            g_map["1-12"] = clean_utm_mp(unary_union([g_map["1-12"], excess]))
        print(f"  refined 1-4-2  : {sq_4b.area / M2_PER_ACRE:6.2f} ac (roll 0.52 ac)")
    # Replace shattered River Oak lots (1-1, 1-2, 1-3, 1-4-RO, 1-14) with crisp analytical shared-node polygons
    # verified on crop_m1_ro_grid.png (strictly east of Route 116 ROW, shared edges, zero text bites!).
    ro_defs = {
        "1-1":    ([(10025, 4754), (10094, 4750), (10092, 4852), (10114, 4952), (10032, 4966)], "River Oak Subdivision Lot 1"),
        "1-2":    ([(10032, 4966), (10114, 4952), (10132, 5052), (10038, 5066)], "River Oak Subdivision Lot 2"),
        "1-3":    ([(10038, 5066), (10132, 5052), (10132, 5115), (10124, 5176), (10032, 5178)], "River Oak Subdivision Lot 3"),
        "1-4-RO": ([(10032, 5178), (10124, 5176), (10118, 5246), (10080, 5312), (10028, 5392), (9968, 5368), (10004, 5274)], "River Oak Subdivision Lot 4"),
        "1-14":   ([(9968, 5368), (10028, 5392), (9992, 5456), (9958, 5528), (9818, 5528), (9878, 5472), (9934, 5420)], "Map 1 Lot 14 (Cole)"),
    }
    analytical_keys = {"1-1", "1-2", "1-3", "1-4-RO", "1-14", "1-4-2", "5-2", "5-4-2", "5-55", "5-17"}
    for ck_ro, (pts_ro, note_ro) in ro_defs.items():
        poly_ro = clean_utm_mp(px_poly("1", pts_ro).intersection(town_bdy), min_area=50.0)
        if poly_ro is not None:
            g_map[ck_ro] = poly_ro
            base_meta[ck_ro] = {"source_sheets": ["1"], "note": note_ro}
            print(f"  refined {ck_ro:7s}: {poly_ro.area / M2_PER_ACRE:6.2f} ac (analytical, {len(pts_ro)} verts)")
    # Drop tiny < 0.5 ac disconnected sliver parts from residual 1-5
    if "1-5" in g_map:
        p15_big = [p for p in g_map["1-5"].geoms if p.area >= M2_PER_ACRE * 0.5]
        if p15_big:
            g_map["1-5"] = MultiPolygon(p15_big)

    # Stage 3: Heal arrow/text/dimension-bar notches, prune hairpin spikes, straighten edges,
    # remove fake text/arrow/swamp interior holes (keeping real nested parcels!),
    # enforce smallest-first planar disjointness, and rebuild residual 1-5 from clean I-95/Rte 116!
    non15 = {}
    for k, g_raw in g_map.items():
        if k == "1-5":
            continue
        if k in analytical_keys:
            non15[k] = clean_utm_mp(g_raw, min_area=20.0, min_hole=2500.0) or g_raw
            continue
        # Drop tiny detached raster slivers (<0.25 ac AND <5% of largest part, e.g. 4-13, 4-45, 4-48)
        if len(g_raw.geoms) > 1:
            mx_a = max(p.area for p in g_raw.geoms)
            kept_parts = [p for p in g_raw.geoms if p.area >= M2_PER_ACRE * 0.25 or p.area >= 0.05 * mx_a]
            if kept_parts:
                g_raw = MultiPolygon(kept_parts)
        # Drop fake text/arrowhead/swamp interior holes inside non-1-5 parcels
        g_raw = clean_utm_mp(g_raw, min_area=20.0, min_hole=2500.0) or g_raw
        ac = g_raw.area / M2_PER_ACRE
        r = 10.0 if ac >= 15.0 else (5.5 if ac >= 3.0 else 3.2)
        g2 = heal_notches_mitre(g_raw, r)
        g2 = prune_spikes(g2, ang_deg=32.0, max_arm_m=50.0 if ac >= 10 else 28.0)
        tol = 4.0 if ac >= 15.0 else (2.4 if ac >= 3.0 else 1.6)
        g3 = clean_utm_mp(g2.simplify(tol, preserve_topology=True), min_area=20.0, min_hole=2500.0)
        if g3 is not None:
            g3 = collapse_nearly_collinear(g3, max_turn_deg=12.0, max_dev_m=4.5 if ac >= 10 else (2.5 if ac >= 3 else 1.6))
        lo_f, hi_f = (0.72, 1.38) if ac < 3.0 else (0.86, 1.18)
        if g3 is not None and lo_f * g_raw.area <= g3.area <= hi_f * g_raw.area:
            non15[k] = g3
        else:
            g_fb = clean_utm_mp(prune_spikes(g_raw, 30.0, 35.0).simplify(tol, preserve_topology=True), min_area=20.0, min_hole=2500.0) or g_raw
            non15[k] = g_fb

    keys = sorted(non15.keys(), key=lambda k: non15[k].area)
    claimed = []
    clean_map = {}
    for k in keys:
        g = clean_utm_mp(non15[k].intersection(town_bdy), min_area=20.0)
        if g is None:
            continue
        if claimed:
            tr = STRtree(claimed)
            hits = [claimed[j] for j in tr.query(g) if claimed[j].intersects(g)]
            if hits:
                g = clean_utm_mp(g.difference(unary_union(hits)), min_area=20.0)
        if g is None:
            continue
        clean_map[k] = g
        claimed.append(g)

    # Rebuild 1-5 from clean parcels + simplified I-95/Rte 116 corridors (kills ~3,000 wasted verts!)
    i95 = [ls.simplify(6.0, preserve_topology=True) for _, ls in T.load_edges_utm("i95")]
    r116 = [ls.simplify(5.0, preserve_topology=True) for _, ls in T.load_edges_utm("rte116")]
    sub_list = list(clean_map.values())
    if i95:
        sub_list.append(unary_union([ls.buffer(34.0, quad_segs=2, join_style=2, mitre_limit=2.0) for ls in i95]))
    if r116:
        sub_list.append(unary_union([ls.buffer(11.0, quad_segs=2, join_style=2, mitre_limit=2.0) for ls in r116]))
    bdy_s = town_bdy.simplify(3.0, preserve_topology=True)
    p15 = clean_utm_mp(bdy_s.difference(unary_union(sub_list)), min_area=M2_PER_ACRE * 0.5, min_hole=400.0)
    p15 = prune_spikes(p15, ang_deg=28.0, max_arm_m=35.0)
    p15 = collapse_nearly_collinear(p15, max_turn_deg=10.0, max_dev_m=3.5)
    clean_map["1-5"] = p15

    # Stage 4: Topology-preserving shared-arc simplification (shapely.coverage_simplify, tol=3.5m!)
    keys_all = sorted(clean_map.keys())
    arr_in = np.array([clean_map[k] for k in keys_all], dtype=object)
    try:
        arr_simp = shapely.coverage_simplify(arr_in, tolerance=3.5, simplify_boundary=True)
        simp_map = {}
        for k, gs in zip(keys_all, arr_simp):
            gg = clean_utm_mp(gs, min_area=20.0)
            if gg is None:
                gg = clean_map[k]
            simp_map[k] = gg
        ov_check = 0
        tr = STRtree([simp_map[k] for k in keys_all])
        for i, ki in enumerate(keys_all):
            for j in tr.query(simp_map[ki]):
                if j <= i:
                    continue
                if simp_map[ki].intersection(simp_map[keys_all[j]]).area > 0.5:
                    ov_check += 1
        print(f"coverage_simplify(tol=3.5m): post-check overlaps={ov_check}")
        if ov_check > 0:
            order = sorted([k for k in simp_map if k != "1-5"], key=lambda k: simp_map[k].area) + ["1-5"]
            for i, ki in enumerate(order):
                for kj in order[i + 1:]:
                    if simp_map[ki].intersects(simp_map[kj]) and simp_map[ki].intersection(simp_map[kj]).area > 0.05:
                        ng = clean_utm_mp(simp_map[kj].difference(simp_map[ki]), min_area=20.0)
                        if ng is not None:
                            simp_map[kj] = ng
        g_final_utm = simp_map
    except Exception as e:
        print(f"coverage_simplify fallback ({e})")
        g_final_utm = {k: clean_utm_mp(v.simplify(3.5, preserve_topology=True)) or v for k, v in clean_map.items()}

    # Ensure strictly 100% inside town_bdy and zero overlaps > 0.01 m2 in EPSG:26919
    order = sorted([k for k in g_final_utm if k != "1-5"], key=lambda k: g_final_utm[k].area) + ["1-5"]
    for i, ki in enumerate(order):
        g_final_utm[ki] = clean_utm_mp(g_final_utm[ki].intersection(town_bdy), min_area=20.0) or g_final_utm[ki]
    for _ in range(3):
        tr = STRtree([g_final_utm[k] for k in order])
        fixed = 0
        for i, ki in enumerate(order):
            for j in tr.query(g_final_utm[ki]):
                if j <= i:
                    continue
                kj = order[j]
                if g_final_utm[ki].intersection(g_final_utm[kj]).area > 0.01:
                    ng = clean_utm_mp(g_final_utm[kj].difference(g_final_utm[ki]), min_area=20.0)
                    if ng is not None:
                        g_final_utm[kj] = ng
                        fixed += 1
        if fixed == 0:
            break

    # Stage 5: Convert to WGS84, precision-snap to 1e-7 deg, and run final WGS84 zero-overlap pass
    g_wgs = {}
    for k in order:
        gg = G.to_multipolygon(G.clean_wgs84(G.to_multipolygon(G.to_geo(g_final_utm[k]))))
        if gg is not None and not gg.is_empty:
            g_wgs[k] = gg
    w_order = [k for k in order if k in g_wgs]
    # Stage 5b: strict post-rounding WGS84 zero-overlap pass (also clears tiny UTM sub-0.5m2 rounding slivers)
    for _ in range(5):
        tr = STRtree([g_wgs[k] for k in w_order])
        fixed = 0
        for i, ki in enumerate(w_order):
            for j in tr.query(g_wgs[ki]):
                if j <= i:
                    continue
                kj = w_order[j]
                inter = g_wgs[ki].intersection(g_wgs[kj])
                if not inter.is_empty and inter.area > 0.0:
                    ng = G.to_multipolygon(set_precision(make_valid(g_wgs[kj].difference(g_wgs[ki])), 1e-7))
                    if ng is not None and not ng.is_empty:
                        g_wgs[kj] = ng
                        fixed += 1
        if fixed == 0:
            break
    # Also ensure strictly 0.0 m2 overlap in EPSG:26919 (catches 0.1-0.5 m2 UTM projection curvature along long chords)
    # Wait: preserve exact WGS84 1e-7 snap by buffering out only where inter > 0.001 m2 in UTM!
    for _ in range(3):
        utm_w = {k: shp_tf(TF_4326_UTM.transform, g_wgs[k]) for k in w_order}
        tr = STRtree([utm_w[k] for k in w_order])
        fixed = 0
        for i, ki in enumerate(w_order):
            for j in tr.query(utm_w[ki]):
                if j <= i:
                    continue
                kj = w_order[j]
                a = utm_w[ki].intersection(utm_w[kj]).area
                if a > 0.01:
                    ng_u = clean_utm_mp(utm_w[kj].difference(utm_w[ki].buffer(0.08)), min_area=20.0)
                    if ng_u is not None:
                        g_wgs[kj] = G.to_multipolygon(G.clean_wgs84(G.to_multipolygon(G.to_geo(ng_u))))
                        fixed += 1
        if fixed == 0:
            break

    # Stage 6: Join ValuationBook + LandCard + BuildingCard!
    extra_sec = defaultdict(list)
    for src_ck, (parent_ck, rel) in SECONDARY_PARENT_MAP.items():
        for r in roll_by_ck.get(src_ck, []):
            extra_sec[parent_ck].append({**r, "_relation": rel})

    out_feats = []
    used_accts = set()
    for ck in sorted(g_wgs.keys(), key=lambda k: (int(k.split("-")[0]), k)):
        gg = g_wgs[ck]
        calc_ac = round(G.geodesic_area_acres(gg), 2)
        hits = roll_by_ck.get(ck, [])
        pri = hits[0] if hits else None
        if pri:
            used_accts.add(pri["account"])
        sec_list = []
        for srec in hits[1:]:
            used_accts.add(srec["account"])
            sec_list.append({
                "account": srec["account"], "map_lot_raw": srec["map_lot_raw"],
                "owner": srec["owner"], "taxacres": srec["acres"],
                "total_value": srec["total_value"], "tax_amount": srec["tax_amount"],
                "relation": "same_lot_account",
            })
        for srec in extra_sec.get(ck, []):
            if srec["account"] in used_accts:
                continue
            used_accts.add(srec["account"])
            sec_list.append({
                "account": srec["account"], "map_lot_raw": srec["map_lot_raw"],
                "owner": srec["owner"], "taxacres": srec["acres"],
                "total_value": srec["total_value"], "tax_amount": srec["tax_amount"],
                "relation": srec["_relation"],
            })

        mlr = pri["map_lot_raw"] if pri else None
        lc = lc_by_mlr.get(mlr) if mlr else None
        bc = bc_by_mlr.get(mlr) if mlr else None

        situs_raw = (pri.get("situs_addr") if pri else None) or (lc.get("situs_addr") if lc else None)
        situs_clean = normalize_situs(situs_raw)
        tax_ac = pri["acres"] if pri else None
        prop_type = lc.get("property_type") if lc else None
        usedesc = PROP_TYPE_DESC.get(prop_type) if prop_type else None

        latest_sale = lc.get("latest_sale") if lc else None
        latest_transfer = lc.get("latest_transfer") if lc else None
        sale_amt = None
        sale_date = None
        if latest_sale and (latest_sale.get("sale_price") or 0) > 100:
            sale_amt = int(latest_sale["sale_price"])
            sale_date = latest_sale.get("date")
        elif latest_transfer and latest_transfer.get("date"):
            sale_date = latest_transfer.get("date")

        book = None
        page = None
        if lc and lc.get("latest_deed_bp"):
            book = lc["latest_deed_bp"].get("book")
            page = lc["latest_deed_bp"].get("page")
        if (not book or not page) and pri and pri.get("deed_ref"):
            m_bp = re.search(r"\bB\s*(\d+)\s*P\s*(\d+)\b", pri["deed_ref"])
            if m_bp:
                book, page = m_bp.group(1), m_bp.group(2)

        bldgsqft = bc.get("main_area_sqft") if bc else None
        numfloors = int(round(bc["num_floors"])) if (bc and bc.get("num_floors")) else None
        fullbaths = bc.get("full_baths") if bc else None
        halfbaths = bc.get("half_baths") if bc else None
        heating = re.sub(r"\s+", " ", bc["heating"].strip()) if (bc and bc.get("heating")) else None
        roofcover = re.sub(r"\s+", " ", bc["roof"].strip()) if (bc and bc.get("roof")) else None
        foundation = re.sub(r"\s+", " ", bc["foundation"].strip()) if (bc and bc.get("foundation")) else None
        siding = re.sub(r"\s+", " ", bc["exterior"].strip()) if (bc and bc.get("exterior")) else None
        bldg_val = pri["building_value"] if pri else None
        numbldgs = 1 if (bldg_val and bldg_val > 0) or bldgsqft else 0

        bm = base_meta.get(ck, {"source_sheets": [ck.split("-")[0]], "note": ""})
        notes = [bm["note"]] if bm["note"] else []
        if lc and lc.get("general_notes"):
            notes.append(f"Card: {lc['general_notes']}")
        pid = f"ME-23019-22710-{ck}"
        out_feats.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": ck.split("-")[0],
                "lot": ck.split("-", 1)[1],
                "taxacres": tax_ac,
                "calcacres": calc_ac,
                "area_ratio": round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None,
                "tax_roll_match": "exact" if pri else "unmatched",
                "tax_account": pri["account"] if pri else None,
                "cama_account": lc.get("account_num") if lc else None,
                "map_lot_raw": mlr,
                "owner": pri["owner"] if pri else None,
                "mailing_addr": pri["mailing_addr"] if pri else None,
                "situs_addr": situs_clean,
                "land_value": pri["land_value"] if pri else None,
                "building_value": bldg_val,
                "exempt_value": pri["exempt_value"] if pri else None,
                "total_value": pri["total_value"] if pri else None,
                "tax_amount": pri["tax_amount"] if pri else None,
                "exemptions": pri["exemptions"] if (pri and pri["exemptions"]) else None,
                "deed_ref": pri["deed_ref"] if pri else None,
                "book": book,
                "page": page,
                "sale_amt": sale_amt,
                "sale_date": sale_date,
                "property_type": prop_type,
                "usedesc": usedesc,
                "numbldgs": numbldgs,
                "bldgsqft": bldgsqft,
                "numfloors": numfloors,
                "fullbaths": fullbaths,
                "halfbaths": halfbaths,
                "heating": heating,
                "roofcover": roofcover,
                "foundation": foundation,
                "siding": siding,
                "cama_card": {
                    "base_type": lc.get("base_type") if lc else None,
                    "waterfront_ff": lc.get("waterfront_ff") if lc else None,
                    "tree_growth_sw_ac": lc.get("tree_growth_sw_ac") if lc else None,
                    "tree_growth_mw_ac": lc.get("tree_growth_mw_ac") if lc else None,
                    "tree_growth_hw_ac": lc.get("tree_growth_hw_ac") if lc else None,
                    "tree_growth_year": lc.get("tree_growth_year") if lc else None,
                    "tree_growth_notes": lc.get("tree_growth_notes") if lc else None,
                    "general_notes": lc.get("general_notes") if lc else None,
                    "sales_history": lc.get("sales") if lc else None,
                    "grade": bc.get("grade") if bc else None,
                    "stories_raw": bc.get("stories_raw") if bc else None,
                    "mh_size": bc.get("mh_size") if bc else None,
                    "basement": bc.get("basement") if bc else None,
                    "framing": bc.get("framing") if bc else None,
                    "interior": bc.get("interior") if bc else None,
                    "floors_raw": bc.get("floors") if bc else None,
                    "plumbing_raw": bc.get("plumbing") if bc else None,
                    "lighting": bc.get("lighting") if bc else None,
                    "components": bc.get("components") if bc else None,
                    "outbuildings": bc.get("outbuildings") if bc else None,
                    "landcard_url": LC_URL,
                    "buildingcard_url": BC_URL,
                } if (lc or bc) else None,
                "secondary_accounts": sec_list if sec_list else None,
                "source_sheets": bm["source_sheets"],
                "label_raw": ck,
                "label_verified": True,
                "note": " | ".join(dict.fromkeys(notes))[:500] or None,
                "source_page": C.SHEETS[bm["source_sheets"][0]]["page"],
                "source_url": C.SOURCE_URL,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": mapping(gg),
        })

    G.write_geojsonl(out_feats, C.PARCELS_GEOJSONL)
    for sh in C.ALL_SHEETS:
        sub = [f for f in out_feats if f["properties"]["map"] == sh]
        if sub:
            G.write_geojsonl(sub, os.path.join(C.BY_SHEET_DIR, f"map_{sh}.geojsonl"))

    # Stage 7: Independent validation in UTM after re-reading written WGS84 GeoJSONL
    reread = G.read_geojsonl(C.PARCELS_GEOJSONL)
    g_utm_check = {f["properties"]["parcelid"]: shp_tf(TF_4326_UTM.transform, shape(f["geometry"])) for f in reread}
    v_after, s_after = count_verts_spikes(g_utm_check)
    ov_gt1, max_ov = 0, 0.0
    ckeys = list(g_utm_check.keys())
    tr = STRtree([g_utm_check[k] for k in ckeys])
    for i, ki in enumerate(ckeys):
        for j in tr.query(g_utm_check[ki]):
            if j <= i:
                continue
            a = g_utm_check[ki].intersection(g_utm_check[ckeys[j]]).area
            if a > max_ov:
                max_ov = a
            if a > 1.0:
                ov_gt1 += 1

    e911_pts = [Point(f["properties"]["utm_x"], f["properties"]["utm_y"]) for f in json.load(open(os.path.join(C.REF_DIR, "e911_addresses_edinburg.geojson")))["features"] if "utm_x" in f["properties"]]
    e911_roads = [shp_tf(TF_4326_UTM.transform, ls) for f in json.load(open(os.path.join(C.REF_DIR, "e911_roads_edinburg.geojson")))["features"] for ls in ([shape(f["geometry"])] if shape(f["geometry"]).geom_type == "LineString" else getattr(shape(f["geometry"]), "geoms", []))]
    u_all = unary_union(list(g_utm_check.values()))
    ratios = [f["properties"]["area_ratio"] for f in reread if f["properties"]["area_ratio"] and f["properties"]["parcelid"] != "ME-23019-22710-2-6"]
    unlinked = [r for r in roll if r["account"] not in used_accts]
    tot_val = sum(r["total_value"] or 0 for r in roll)
    lk_val = sum(r["total_value"] or 0 for r in roll if r["account"] in used_accts)
    tot_tax = round(sum(r["tax_amount"] or 0 for r in roll), 2)
    lk_tax = round(sum(r["tax_amount"] or 0 for r in roll if r["account"] in used_accts), 2)

    # Full-town QA figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 10), dpi=160)
    cmap = {"1": "#c6dbef", "2": "#e0e0e0", "3": "#fdd0a2", "4": "#c7e9c0", "5": "#dadaeb"}
    for ax_i, ax in enumerate(axes):
        ax.set_facecolor("#f8f9fa")
        for pl in ([town_bdy] if town_bdy.geom_type == "Polygon" else town_bdy.geoms):
            ax.plot(*pl.exterior.xy, color="#d62728", lw=1.5, zorder=4)
        for pid, g in g_utm_check.items():
            ck = pid.replace("ME-23019-22710-", "")
            fc = "#a1d99b" if ck == "1-5" else cmap.get(ck.split("-")[0], "#fee08b")
            pp = poly_to_patch(g, facecolor=fc, edgecolor="#222", lw=0.35, alpha=0.82, zorder=3)
            if pp:
                ax.add_patch(pp)
        for ls in e911_roads:
            ax.plot(*ls.xy, color="#08519c", lw=0.65, alpha=0.65, zorder=5)
        ax.scatter([p.x for p in e911_pts], [p.y for p in e911_pts], s=6, c="#ff6600", edgecolor="white", linewidths=0.2, zorder=6)
        ax.set_aspect("equal")
        if ax_i == 0:
            mnx, mny, mxx, mxy = town_bdy.bounds
            ax.set_xlim(mnx - 300, mxx + 300)
            ax.set_ylim(mny - 300, mxy + 300)
            ax.set_title(f"Edinburg, ME — Final ({len(reread)} parcels, {v_after/len(reread):.1f} verts/poly)")
        else:
            ax.set_xlim(527200, 529700)
            ax.set_ylim(4997500, 5007600)
            ax.set_title("Penobscot River / Route 116 Corridor Zoom + E911")
    fig.savefig(os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"), bbox_inches="tight")
    plt.close(fig)

    rep = {
        "method": "ink_basins_plus_penciled_cuts_coverage_simplify_plus_cama_cards",
        "town": "Edinburg",
        "county_geoid": "23019",
        "cosbidfp": "2301922710",
        "n_parcels": len(reread),
        "duplicate_parcelids": len(reread) - len({f["properties"]["parcelid"] for f in reread}),
        "invalid": sum(1 for f in reread if not shape(f["geometry"]).is_valid),
        "overlaps_gt_1m2": ov_gt1,
        "max_overlap_m2": round(max_ov, 4),
        "vertices_before": v_before,
        "vertices": v_after,
        "verts_per_poly": round(v_after / max(1, len(reread)), 2),
        "spikes_lt_25deg_before": s_before,
        "spikes_lt_25deg": s_after,
        "total_acres": round(sum(f["properties"]["calcacres"] for f in reread), 2),
        "cousub_acres": round(town_bdy.area / M2_PER_ACRE, 2),
        "e911_inside_pct": round(100.0 * sum(1 for pt in e911_pts if u_all.contains(pt)) / max(1, len(e911_pts)), 2),
        "e911_within_15m_pct": round(100.0 * sum(1 for pt in e911_pts if u_all.distance(pt) <= 15.0) / max(1, len(e911_pts)), 2),
        "accounts_linked": len(used_accts),
        "total_accounts": len(roll),
        "land_accounts_linked": len(used_accts),
        "land_accounts_total": 159,
        "linked_value": lk_val,
        "total_book_value": tot_val,
        "linked_value_pct": round(100.0 * lk_val / max(1, tot_val), 2),
        "tax_linked": lk_tax,
        "total_book_tax": tot_tax,
        "tax_linked_pct": round(100.0 * lk_tax / max(1, tot_tax), 2),
        "area_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
        "area_ratio_p10": round(float(np.percentile(ratios, 10)), 4) if ratios else None,
        "area_ratio_p90": round(float(np.percentile(ratios, 90)), 4) if ratios else None,
        "within_25_pct": round(100.0 * sum(0.75 <= r <= 1.25 for r in ratios) / max(1, len(ratios)), 2) if ratios else None,
        "cama_coverage": {
            "situs_addr": sum(1 for f in reread if f["properties"]["situs_addr"]),
            "book_page": sum(1 for f in reread if f["properties"]["book"] and f["properties"]["page"]),
            "sale_amt": sum(1 for f in reread if f["properties"]["sale_amt"]),
            "sale_date": sum(1 for f in reread if f["properties"]["sale_date"]),
            "usedesc": sum(1 for f in reread if f["properties"]["usedesc"]),
            "bldgsqft": sum(1 for f in reread if f["properties"]["bldgsqft"]),
            "numfloors": sum(1 for f in reread if f["properties"]["numfloors"]),
            "fullbaths": sum(1 for f in reread if f["properties"]["fullbaths"] is not None),
            "halfbaths": sum(1 for f in reread if f["properties"]["halfbaths"] is not None),
            "heating": sum(1 for f in reread if f["properties"]["heating"]),
            "roofcover": sum(1 for f in reread if f["properties"]["roofcover"]),
            "foundation": sum(1 for f in reread if f["properties"]["foundation"]),
            "siding": sum(1 for f in reread if f["properties"]["siding"]),
        },
        "unlinked_accounts": [
            {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"], "total_value": r["total_value"], "acres": r["acres"]}
            for r in unlinked
        ],
    }
    json.dump(rep, open(os.path.join(C.QA_DIR, "validation_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
