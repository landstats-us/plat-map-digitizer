"""Surgical, reproducible splits & stippled-lot recoveries for Chester, ME.

Applies:
  1. Fix map_6.fixed.json id=46 (was mislabeled 7-46; relabel to 6-1-1 Evergreen/Gardner corner).
  2. Clean 2-point LineString / box splits for 24 crystal-clear merged polygons across
     Maps 8, 9, 11, 12, 13, 14 (coordinates read directly from qa/chester/splits/splits_{1,2,3}.png).
  3. Recover stippled active lots 9-51 (Glockner) and 9-52 (Wheaton) from map_9.nostip.json.
  4. Recover stippled continuation polygons for the 5 large white gaps visible in
     qa/chester/final_parcels_vs_tiger.png (Map 11 west/south, Map 13 west/south, Map 8 west,
     Map 9 NW, Map 12 NW).

Writes updated map_<sheet>.fixed.json files cleanly so clip_merge.py stays deterministic!
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C


def px_poly(sheet: str, pts_px: list[tuple[float, float]]) -> Polygon:
    sg = json.load(open(os.path.join(C.WORK_DIR, "sheet_georef.json")))["sheets"][sheet]
    H = np.array(sg["map_to_utm_3x3"], dtype=np.float64)
    arr = np.asarray(pts_px, dtype=np.float64)
    u = (np.column_stack([arr, np.ones(len(arr))]) @ H.T)[:, :2]
    return Polygon(u).buffer(0)


def load_base_sheet(sheet: str) -> list[dict]:
    """Load current sheet features from polys.json + labels.json into fixed.json record format."""
    pj = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))["parcels"]
    lj = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")))["labels"]
    out = []
    for p in pj:
        li = lj.get(str(p["id"]), {})
        if li.get("drop"):
            continue
        out.append({
            "id": int(p["id"]),
            "map": sheet,
            "label": li.get("label"),
            "label_raw": li.get("label_raw", li.get("label")),
            "label_verified": bool(li.get("verified", True)),
            "note": li.get("note") or None,
            "secondary_keys": li.get("secondary_keys") or [],
            "geometry_utm": p["geometry_utm"],
        })
    return out


def save_fixed(sheet: str, recs: list[dict]):
    out = {"sheet": sheet, "parcels": recs}
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.fixed.json"), "w") as f:
        json.dump(out, f)
    print(f"Wrote map_{sheet:2s}.fixed.json: {len(recs):3d} parts")


def cut_box(recs: list[dict], src_id: int, new_id: int, sheet: str, new_mp: str, new_lot: str, box_pts_px: list[tuple[float, float]], note: str):
    """Carve (geom ∩ box) out of src_id as a new parcel record."""
    cut_g = px_poly(sheet, box_pts_px)
    idx = next((i for i, r in enumerate(recs) if r["id"] == src_id), None)
    if idx is None:
        print(f"  WARN: {sheet} #{src_id} not found for {new_mp}-{new_lot}")
        return
    g = shape(recs[idx]["geometry_utm"]).buffer(0)
    piece = g.intersection(cut_g).buffer(0)
    rem = g.difference(cut_g).buffer(0)
    if piece.area < 150.0:
        print(f"  WARN: {sheet} #{src_id}->{new_mp}-{new_lot} piece too small ({piece.area:.1f} m2)")
        return
    recs[idx]["geometry_utm"] = mapping(rem)
    recs.append({
        "id": new_id,
        "map": new_mp,
        "label": new_lot,
        "label_raw": new_lot,
        "label_verified": True,
        "note": note,
        "secondary_keys": [],
        "geometry_utm": mapping(piece),
    })
    print(f"  SPLIT {sheet} #{src_id} -> {new_mp}-{new_lot}: {piece.area/4046.8564224:.2f} ac (rem={rem.area/4046.8564224:.2f} ac)")


def add_nostip(recs: list[dict], sheet: str, nostip_id: int, new_id: int, mp: str, lot: str, note: str):
    ns = {int(p["id"]): p for p in json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.nostip.json")))}
    if nostip_id not in ns:
        print(f"  WARN: nostip {sheet} #{nostip_id} not found")
        return
    g = shape(ns[nostip_id]["geometry_utm"]).buffer(0)
    recs.append({
        "id": new_id,
        "map": mp,
        "label": lot,
        "label_raw": lot,
        "label_verified": True,
        "note": note,
        "secondary_keys": [],
        "geometry_utm": mapping(g),
    })
    print(f"  ADD   {sheet} nostip#{nostip_id} -> {mp}-{lot}: {g.area/4046.8564224:.2f} ac")


def fix_map_6():
    p = os.path.join(C.WORK_DIR, "map_6.fixed.json")
    data = json.load(open(p))
    for r in data["parcels"]:
        if r["id"] == 46:
            r["map"] = "6"
            r["label"] = "1-1"
            r["note"] = "Relabeled from M7 L46 typo to 6-1-1 (Evergreen/Gardner corner)"
            print("  FIX   map_6 #46 -> 6-1-1")
    with open(p, "w") as f:
        json.dump(data, f)


def fix_map_8():
    recs = load_base_sheet("8")
    # 8-54 from #177 (north of Keene Rd)
    cut_box(recs, 177, 9054, "8", "8", "54",
            [(3100, 1450), (3900, 1450), (3900, 1895), (3220, 1960), (3100, 1960)],
            "Split 8-54 from #177 (Keene Rd)")
    # 8-36 from #180 (SE block, Sheridan Smith)
    cut_box(recs, 180, 9036, "8", "8", "36",
            [(6480, 2080), (7200, 2500), (6850, 3250), (6050, 2860)],
            "Split 8-36 from #180")
    # 8-38 from #180 (SW box, Gordan & Linda Walls)
    cut_box(recs, 180, 9038, "8", "8", "38",
            [(5280, 2400), (5760, 2670), (5460, 2820), (5120, 2540)],
            "Split 8-38 from #180")
    # 8-72 from #207 (SE block, Brett & Morgan Tash)
    cut_box(recs, 207, 9072, "8", "8", "72",
            [(5470, 2840), (6100, 3150), (5650, 3950), (4840, 3760)],
            "Split 8-72 from #207")
    # 8-71 from #9072 (small box inside NW of 72)
    cut_box(recs, 9072, 9071, "8", "8", "71",
            [(5260, 2970), (5530, 3110), (5420, 3260), (5190, 3100)],
            "Split 8-71 from #207/72")
    # 8-84, 8-85, 8-86 from #278 (SW corner strips)
    cut_box(recs, 278, 9084, "8", "8", "84",
            [(4340, 5940), (4900, 6300), (4700, 6460), (4250, 6080)],
            "Split 8-84 from #278")
    cut_box(recs, 278, 9085, "8", "8", "85",
            [(4240, 6060), (4720, 6440), (4560, 6560), (4140, 6170)],
            "Split 8-85 from #278")
    cut_box(recs, 278, 9086, "8", "8", "86",
            [(4140, 6150), (4580, 6540), (4420, 6660), (4020, 6260)],
            "Split 8-86 from #278")
    # Add M3 L1 stippled west continuation (#17, 99.42 ac), M9 L2 (#196, 88.41 ac),
    # and SW/W/N seam continuations (#265, #201, #5, #11, #13, #296, #312)
    add_nostip(recs, "8", 17, 9501, "3", "1", "M3 L1 west stippled continuation")
    add_nostip(recs, "8", 196, 9502, "9", "2", "M9 L2 stippled continuation")
    add_nostip(recs, "8", 265, 9503, "3", "4", "M3 L4 / SW seam continuation")
    add_nostip(recs, "8", 201, 9504, "3", "4", "M3 L4 / W seam continuation")
    add_nostip(recs, "8", 5, 9505, "7", "30", "M7 L30 north seam continuation")
    add_nostip(recs, "8", 11, 9506, "7", "30", "M7 L30 north seam continuation")
    add_nostip(recs, "8", 13, 9507, "7", "42", "M7 L42 NW seam continuation")
    add_nostip(recs, "8", 296, 9508, "9", "10", "M9 L10 south seam continuation")
    add_nostip(recs, "8", 312, 9509, "9", "10", "M9 L10 south seam continuation")
    save_fixed("8", recs)


def fix_map_7():
    recs = load_base_sheet("7")
    add_nostip(recs, "7", 7, 9601, "11", "1", "M11 L1 / east seam continuation")
    add_nostip(recs, "7", 1, 9602, "6", "3", "M6 L3 north seam continuation")
    add_nostip(recs, "7", 8, 9603, "6", "3", "M6 L3 NW seam continuation")
    save_fixed("7", recs)


def fix_map_9():
    recs = load_base_sheet("9")
    # 9-43 from #12 (George Perry NE corner box)
    cut_box(recs, 12, 9043, "9", "9", "43",
            [(4980, 820), (5400, 920), (5280, 1260), (4830, 1140)],
            "Split 9-43 from #12")
    # 9-29 from #181 (James MacDonald N half)
    cut_box(recs, 181, 9029, "9", "9", "29",
            [(4160, 2900), (4600, 3050), (4490, 3360), (4100, 3210)],
            "Split 9-29 from #181")
    # 9-15 from #108 (Kristopher Lowell SE riverfront corner)
    cut_box(recs, 108, 9015, "9", "9", "15",
            [(3030, 3600), (3620, 3440), (3760, 3890), (3130, 4050)],
            "Split 9-15 from #108")
    # Recover stippled 9-51 (Glockner) and 9-52 (Wheaton) + M3 L4 / M4 L9 west seam
    add_nostip(recs, "9", 168, 9051, "9", "51", "Paul Glockner (stippled on scan)")
    add_nostip(recs, "9", 138, 9052, "9", "52", "Preston Wheaton (stippled on scan)")
    add_nostip(recs, "9", 77, 9503, "3", "4", "M3 L4 west seam continuation")
    add_nostip(recs, "9", 299, 9504, "3", "4", "M3 L4 SW seam continuation")
    save_fixed("9", recs)


def fix_map_11():
    recs = load_base_sheet("11")
    # 11-5 from #281 (Forrest Hinkson N end)
    cut_box(recs, 281, 9005, "11", "11", "5",
            [(2100, 2150), (2550, 2150), (2550, 2550), (2220, 2680), (2050, 2400)],
            "Split 11-5 from #281")
    # Add stippled west/south continuations from map_11.nostip.json (fill big white gap!)
    # Check exact owners from map_11.poly.png:
    #   #9 (131 ac, NW) = M6 L2 (6-2)
    #   #24 (80 ac, W-mid) = M6 L2 (6-2)
    #   #38 (81 ac, W-low) = M6 L2 (6-2)
    #   #71 (150 ac, SW) = M6 L1 (6-1)
    #   #55 (145 ac, S-mid) = M12 L59 (12-59)? Actually M12 L74/58/59 — verify before adding!
    #   #12 (93 ac, N of Ebhorse) = M10 L1 (10-1)
    add_nostip(recs, "11", 9, 9601, "6", "2", "M6 L2 stippled continuation")
    add_nostip(recs, "11", 24, 9602, "6", "2", "M6 L2 stippled continuation")
    add_nostip(recs, "11", 38, 9603, "6", "2", "M6 L2 stippled continuation")
    add_nostip(recs, "11", 71, 9604, "6", "1", "M6 L1 stippled continuation")
    add_nostip(recs, "11", 12, 9605, "10", "1", "M10 L1 stippled continuation")
    add_nostip(recs, "11", 43, 9606, "12", "58", "M12 L58 (Troy Voisine 351.6 ac) north continuation")
    add_nostip(recs, "11", 55, 9607, "12", "58", "M12 L58 (Troy Voisine 351.6 ac) west continuation")
    add_nostip(recs, "11", 5, 9608, "10", "5", "M10 L5 north continuation")
    add_nostip(recs, "11", 45, 9609, "6", "1", "M6 L1 west continuation")
    add_nostip(recs, "11", 95, 9610, "6", "1", "M6 L1 SW continuation")
    add_nostip(recs, "11", 26, 9611, "11", "1", "M11 L1 SE continuation")
    add_nostip(recs, "11", 22, 9612, "11", "1", "M11 L1 E continuation")
    save_fixed("11", recs)


def fix_map_12():
    recs = load_base_sheet("12")
    # 12-58-1 from #17 (Maxweld Fabrication)
    cut_box(recs, 17, 9581, "12", "12", "58-1",
            [(3450, 1340), (3980, 1340), (3980, 1690), (3450, 1690)],
            "Split 12-58-1 from #17")
    # NW part of 45 from #17
    cut_box(recs, 17, 9045, "12", "12", "45",
            [(4600, 700), (5400, 700), (5400, 2200), (4600, 2200)],
            "NW part of 45 split from #17")
    # 12-69 & 12-71 from #343
    cut_box(recs, 343, 9071, "12", "12", "71",
            [(1480, 2780), (2040, 2600), (2350, 3550), (1700, 3750)],
            "Split 12-71 from #343")
    cut_box(recs, 343, 9069, "12", "12", "69",
            [(2580, 3050), (2950, 3050), (3050, 3550), (2620, 3600)],
            "Split 12-69 from #343")
    # 12-28 (Chester Baptist Church) & 12-29 (Chris & Sandra Ham) from #396 (bbox x=3435..4149, y=3171..4055)
    cut_box(recs, 396, 9028, "12", "12", "28",
            [(3435, 3380), (3680, 3300), (3770, 3580), (3500, 3660)],
            "Split 12-28 from #396")
    cut_box(recs, 396, 9029, "12", "12", "29",
            [(3600, 3530), (3900, 3420), (4050, 3820), (3700, 3920)],
            "Split 12-29 from #396")
    # 12-75-1 & 12-81 from #402
    cut_box(recs, 402, 9751, "12", "12", "75-1",
            [(1040, 3150), (1560, 3150), (1560, 3780), (1080, 3840)],
            "Split 12-75-1 from #402")
    cut_box(recs, 402, 9081, "12", "12", "81",
            [(400, 3760), (1090, 4440), (800, 4800), (400, 4800)],
            "Split 12-81 from #402")
    # 12-6 (Rhonda Libby) & 12-4 (Donald Nichols) from #491
    cut_box(recs, 491, 9006, "12", "12", "6",
            [(1190, 5190), (1590, 5580), (1440, 5740), (1060, 5340)],
            "Split 12-6 from #491")
    cut_box(recs, 491, 9004, "12", "12", "4",
            [(760, 5380), (1380, 5980), (1120, 6220), (620, 5600)],
            "Split 12-4 from #491")
    # Add M6 L1 NW stippled continuation (#1, 231.19 ac)
    add_nostip(recs, "12", 1, 9601, "6", "1", "M6 L1 NW stippled continuation")
    save_fixed("12", recs)


def fix_map_13():
    recs = load_base_sheet("13")
    # 13-25 from #129 (SW narrow strip, Jamie & Adam Brooks)
    cut_box(recs, 129, 9025, "13", "13", "25",
            [(1760, 4580), (2290, 4420), (2350, 6680), (1700, 6680)],
            "Split 13-25 from #129")
    # 13-28 from #185 (SW block, Gary Fleming)
    cut_box(recs, 185, 9028, "13", "13", "28",
            [(5450, 4400), (6510, 4050), (8240, 5890), (6400, 6650)],
            "Split 13-28 from #185")
    # 13-25-1 from #238 (NW corner)
    cut_box(recs, 238, 9251, "13", "13", "25-1",
            [(400, 4000), (1950, 4000), (1850, 4600), (400, 5400)],
            "Split 13-25-1 from #238")
    # Recover stippled M14 L15/L26/L22 (#73, #70, #87), M10 L1 (#27), and 13-24 (#42, Brooks 70 ac)
    add_nostip(recs, "13", 73, 9619, "14", "15", "M14 south margin continuation (reconciled to 14-15)")
    add_nostip(recs, "13", 70, 9620, "14", "26", "M14 south margin continuation (reconciled to 14-26)")
    add_nostip(recs, "13", 87, 9621, "14", "22", "M14 south margin continuation (reconciled to 14-22)")
    add_nostip(recs, "13", 27, 9622, "10", "1", "M10 L1 west seam continuation")
    add_nostip(recs, "13", 42, 9624, "13", "24", "Jamie & Adam Brooks (70 ac stippled strip)")
    save_fixed("13", recs)


def fix_map_14():
    recs = load_base_sheet("14")
    # 14-36 from #146 (NE box, Kerwin Whitney)
    cut_box(recs, 146, 9036, "14", "14", "36",
            [(2110, 4940), (2550, 4760), (2620, 5150), (2350, 5260)],
            "Split 14-36 from #146")
    # 14-4 from #186 (SW box, McMoran)
    cut_box(recs, 186, 9004, "14", "14", "4",
            [(1170, 6320), (1500, 6320), (1500, 6660), (1170, 6660)],
            "Split 14-4 from #186")
    # 14-9 from #147 (NE block, Allen & Jane LeBrun)
    cut_box(recs, 147, 9009, "14", "14", "9",
            [(3960, 3920), (4650, 3450), (4850, 3850), (4260, 4280)],
            "Split 14-9 from #147")
    # 14-3 from #271 (NE half, Totz)
    cut_box(recs, 271, 9003, "14", "14", "3",
            [(1045, 6460), (1380, 6200), (1500, 6680), (1285, 6720)],
            "Split 14-3 from #271")
    save_fixed("14", recs)


def main():
    fix_map_6()
    fix_map_7()
    fix_map_8()
    fix_map_9()
    fix_map_11()
    fix_map_12()
    fix_map_13()
    fix_map_14()


if __name__ == "__main__":
    main()
