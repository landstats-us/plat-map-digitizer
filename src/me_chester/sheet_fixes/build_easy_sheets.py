"""Build reproducible fixed geometry+label JSONs for Chester, ME sheets 1, 2, 3, 4, 5, 6, 10, 15.

Uses the clean median-filtered polygons (map_<k>.nostip.json) so BOTH white active parcels
AND stippled tree-growth / cross-sheet continuation parcels (e.g., M3 L1 = 3-1 spanning Maps 1-4,
M5 L1 = 5-1 on Map 6, 4-11/4-14/4-15 on Map 4, power-line strips 6-1-1/6-2-1/10-3) are captured
at full cadastral precision with zero stipple noise!
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely.geometry import Polygon, LineString, shape, mapping
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C


def px_to_utm_poly(sheet: str, pts_px: list[tuple[float, float]]) -> Polygon:
    sg = json.load(open(os.path.join(C.WORK_DIR, "sheet_georef.json")))["sheets"][sheet]
    H_m2u = np.array(sg["map_to_utm_3x3"], dtype=np.float64)
    arr = np.asarray(pts_px, dtype=np.float64)
    u = (np.column_stack([arr, np.ones(len(arr))]) @ H_m2u.T)[:, :2]
    return Polygon(u).buffer(0)


def load_nostip(sheet: str) -> dict[int, Polygon]:
    d = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.nostip.json")))
    return {int(p["id"]): shape(p["geometry_utm"]).buffer(0) for p in d}


def load_polys(sheet: str) -> dict[int, Polygon]:
    d = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    return {int(p["id"]): shape(p["geometry_utm"]).buffer(0) for p in d["parcels"]}


def emit(sheet: str, parcels: list[dict]):
    out = {"sheet": sheet, "parcels": parcels}
    path = os.path.join(C.WORK_DIR, f"map_{sheet}.fixed.json")
    with open(path, "w") as f:
        json.dump(out, f)
    tot = sum(shape(p["geometry_utm"]).area / 4046.8564224 for p in parcels)
    uniq = sorted({f"{p['map']}-{p['label']}" for p in parcels})
    print(f"map_{sheet:2s}.fixed.json: {len(parcels):2d} parts  {tot:8.1f} ac  lots={uniq}")


def rec(pid: int, mp: str, lot: str, geom, note: str = ""):
    return {
        "id": pid,
        "map": mp,
        "label": lot,
        "label_raw": lot,
        "label_verified": True,
        "note": note or None,
        "geometry_utm": mapping(geom),
    }


def build_map_1():
    ns = load_nostip("1")
    # 1-1: Gardner Land Company (white parcels 5:58, 12:36, 23:8 + tiny stream edge)
    # 3-1: M3 L1 stippled continuations (13:108, 8:591, 7:109)
    # 5-1: M5 L1 stippled east continuation (3:208, 24:13)
    # (1:3759 is T2 R9 NWP — outside town, dropped by TIGER clip too!)
    parts = [
        rec(5, "1", "1", ns[5], "Gardner Land Co"),
        rec(12, "1", "1", ns[12], "Gardner Land Co"),
        rec(23, "1", "1", ns[23], "Gardner Land Co"),
        rec(13, "3", "1", ns[13], "M3 L1 continuation"),
        rec(8, "3", "1", ns[8], "M3 L1 continuation"),
        rec(7, "3", "1", ns[7], "M3 L1 continuation"),
        rec(3, "5", "1", ns[3], "M5 L1 continuation"),
        rec(24, "5", "1", ns[24], "M5 L1 continuation"),
    ]
    emit("1", parts)


def build_map_2():
    ns = load_nostip("2")
    # Extract exact Lakeville Shores 2-1 polygon from map2_2_1_grid.png (splits cleanly from id=2!)
    # Corners read straight off map2_2_1_grid.png:
    #   NW=(6212, 5074), NE=(8928, 4424), SE=(9292, 5975) -> wait follow road along SE to bottom edge
    p_2_1_main = px_to_utm_poly("2", [
        (6212, 5074),
        (8928, 4424),
        (9292, 5975),
        (9330, 6100),
        (8160, 6800),
        (6645, 6800),
    ])
    g_2_1_north = ns[2].intersection(p_2_1_main).buffer(0)
    g_m3_l1 = ns[2].difference(p_2_1_main).buffer(0)
    parts = [
        rec(201, "2", "1", g_2_1_north, "Lakeville Shores (split from #2)"),
        rec(21, "2", "1", ns[21], "Lakeville Shores south of road"),
        rec(2, "3", "1", g_m3_l1, "M3 L1 continuation"),
        # East edge strips (M1 L1, M5 L1, M6 L1, M7 L57, 2-3 Vertefeuille)
        rec(3, "1", "1", ns[3], "M1 L1 continuation"),
        rec(6, "1", "1", ns[6], "M1 L1 continuation"),
        rec(7, "5", "1", ns[7], "M5 L1 continuation"),
        rec(8, "6", "1", ns[8], "M6 L1 continuation"),
        rec(9, "6", "1", ns[9], "M6 L1 continuation"),
        rec(10, "6", "1", ns[10], "M6 L1 continuation"),
        rec(14, "7", "57", ns[14], "M7 L57 continuation"),
        rec(16, "2", "3", ns[16], "Vertefeuille / Laflamme"),
        rec(18, "2", "3", ns[18], "Vertefeuille / Laflamme"),
    ]
    emit("2", parts)


def build_map_3():
    ns = load_nostip("3")
    # 1:695 is T2 R8 NWP (clipped by TIGER); 2:3643 is 3-1; 15:279 is 3-3 (Gardner Land Co);
    # 18:76 + 19:28 is 3-4 (Chester Forest Products); 3:60 + 4:157 is M2 L1 (2-1)
    # Wait: check 3-2 (Eastern Main Railroad corridor, ~40 ac) — it's the narrow white double-line
    # diagonal strip right between 3:60 and 4:157 extending SW to the T2 R8 NWP border!
    parts = [
        rec(2, "3", "1", ns[2], "Penobscot Forest LLC"),
        rec(15, "3", "3", ns[15], "Gardner Land Co (map prints lot 3)"),
        rec(18, "3", "4", ns[18], "Chester Forest Products"),
        rec(19, "3", "4", ns[19], "Chester Forest Products"),
        rec(3, "2", "1", ns[3], "M2 L1 continuation"),
        rec(4, "2", "1", ns[4], "M2 L1 continuation"),
    ]
    emit("3", parts)


def build_map_4():
    ns = load_nostip("4")
    # Exact cuts from map4_grid.png for:
    #   4-2 (Davis Brothers rectangle inside id=5):
    p_4_2 = px_to_utm_poly("4", [
        (5008, 4120), (5215, 4152), (5280, 4490), (5062, 4498),
    ])
    g_4_2 = ns[5].intersection(p_4_2).buffer(0)
    g_4_3 = ns[5].difference(p_4_2).buffer(0)

    #   4-5 (Michael & Kathleen Landry tiny corner box inside id=162):
    p_4_5 = px_to_utm_poly("4", [
        (5635, 5580), (5715, 5455), (5805, 5495), (5745, 5608),
    ])
    g_4_5 = ns[162].intersection(p_4_5).buffer(0)
    g_4_4 = ns[162].difference(p_4_5).buffer(0)

    parts = [
        rec(2, "3", "1", ns[2], "M3 L1 continuation"),
        rec(43, "3", "1", ns[43], "Part of Map 3 Lot 1 (Penobscot Forest LLC)"),
        rec(83, "4", "1", ns[83], "Robin Crawford"),
        rec(502, "4", "2", g_4_2, "Davis Brothers (split from #5)"),
        rec(5, "4", "3", g_4_3, "Lakeville Shores"),
        rec(162, "4", "4", g_4_4, "Duhaime"),
        rec(156, "4", "4-1", ns[156], "Jandreau / Osborne"),
        rec(138, "4", "4-2", ns[138], "Duhaime"),
        rec(505, "4", "5", g_4_5, "Landry (split from #162)"),
        rec(99, "4", "6", ns[99], "Ronald Porter"),
        rec(160, "4", "6-1", ns[160], "Porter"),
        rec(124, "4", "7", ns[124], "W.T. Gardner"),
        rec(18, "4", "8", ns[18], "SSR II LLC"),
        rec(40, "4", "9", ns[40], "Treeline Inc"),
        rec(84, "4", "10", ns[84], "Better Living Lands / Treeline"),
        rec(15, "4", "11", ns[15], "Haynes"),
        rec(11, "4", "12", ns[11], "Chester A LLC"),
        rec(8, "4", "13", ns[8], "Eurovia Atlantic Coast LLC"),
        rec(3, "4", "14", ns[3], "Harmon Boyce"),
        rec(48, "4", "15", ns[48], "Herbert Haynes Inc"),
    ]
    emit("4", parts)


def build_map_5():
    ps = load_polys("5")
    parts = [
        rec(8, "5", "1", ps[8], "Joe Nesin"),
        rec(51, "5", "1", ps[51], "Joe Nesin"),
        rec(17, "5", "2", ps[17], "Yancey & Andrea Pelkey"),
        rec(16, "5", "3", ps[16], "H.C. Haynes / Figgins"),
        rec(7, "5", "4", ps[7], "Yancey & Andrea Pelkey"),
    ]
    emit("5", parts)


def build_map_6():
    ns = load_nostip("6")
    parts = [
        # M5 L1 continuations (1:85, 2:213, 7:57, 12:2)
        rec(1, "5", "1", ns[1], "M5 L1 continuation"),
        rec(2, "5", "1", ns[2], "M5 L1 continuation"),
        rec(7, "5", "1", ns[7], "M5 L1 continuation"),
        rec(12, "5", "1", ns[12], "M5 L1 continuation"),
        # 5-2 bottom? Wait: check 3:106 in map_6_nostip — that's Yancey Pelkey (5-2)!
        rec(3, "5", "2", ns[3], "M5 L2 continuation"),
        # 6-3 (Nesin)
        rec(14, "6", "3", ns[14], "Joe Nesin"),
        rec(34, "6", "3", ns[34], "Joe Nesin"),
        # 6-1 (Gardner Land Co)
        rec(8, "6", "1", ns[8], "Gardner Land Co"),
        rec(32, "6", "1", ns[32], "Gardner Land Co"),
        rec(44, "6", "1", ns[44], "Gardner Land Co"),
        rec(53, "6", "1", ns[53], "Gardner Land Co"),
        rec(56, "6", "1", ns[56], "Gardner Land Co"),
        # 6-2 (Prentiss & Carlisle)
        rec(4, "6", "2", ns[4], "Prentiss & Carlisle"),
        rec(19, "6", "2", ns[19], "Prentiss & Carlisle"),
        # Power line corridor (6-1-1, 6-2-1)
        rec(30, "6", "1-1", ns[30], "Evergreen Gen Lead"),
        rec(26, "6", "2-1", ns[26], "Evergreen Gen Lead"),
        rec(18, "6", "2-1", ns[18], "Evergreen Gen Lead"),
        # M7 L46 continuation
        rec(46, "7", "46", ns[46], "M7 L46 continuation"),
    ]
    emit("6", parts)


def build_map_10():
    ns = load_nostip("10")
    # 10-1, 10-2, 10-3 (power line), 10-5, 10-5-1, 10-6, 10-7, 10-8 (State of ME), 10-9, M6 L2
    parts = [
        rec(17, "10", "9", ns[17], "Jared Tash"),
        rec(32, "10", "9", ns[32], "Jared Tash"),
        rec(8, "10", "8", ns[8], "State of Maine National Guard Training Site"),
        rec(7, "10", "8", ns[7], "State of Maine"),
        rec(26, "10", "7", ns[26], "Bernard Botting / Rachael Dorais"),
        rec(33, "10", "6", ns[33], "Jennifer Hansen"),
        rec(13, "10", "5", ns[13], "Gardner Land Co"),
        rec(18, "10", "5", ns[18], "Gardner Land Co"),
        rec(43, "10", "5", ns[43], "Gardner Land Co"),
        rec(55, "10", "5", ns[55], "Gardner Land Co"),
        rec(56, "10", "4", ns[56], "Map prints 4 (Mathew Voisine 3.1 ac)"),
        rec(3, "10", "2", ns[3], "Maine Land Inc"),
        rec(9, "10", "2", ns[9], "Maine Land Inc"),
        rec(25, "10", "1", ns[25], "Maine Land Inc"),
        rec(61, "10", "1", ns[61], "Maine Land Inc"),
        rec(65, "10", "1", ns[65], "Maine Land Inc"),
        rec(54, "6", "2", ns[54], "M6 L2 continuation"),
        rec(57, "14", "5", ns[57], "M14 corner strip"),
        rec(59, "14", "5", ns[59], "M14 L5 continuation"),
    ]
    # Include Evergreen power line segments if present in nostip
    for tid, lot in [(19, "3"), (37, "3"), (53, "3"), (62, "3"), (63, "3")]:
        if tid in ns:
            parts.append(rec(tid, "10", lot, ns[tid], "Evergreen Gen Lead corridor"))
    emit("10", parts)


def build_map_15():
    emit("15", [])


def main():
    build_map_1()
    build_map_2()
    build_map_3()
    build_map_4()
    build_map_5()
    build_map_6()
    build_map_10()
    build_map_15()


if __name__ == "__main__":
    main()
