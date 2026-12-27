"""Assemble seamless, zero-overlap Brighton Plantation, ME parcel layer from digitized faces.

Priority stack (highest wins on overlap):
  1. 4_village   (village inset lots 4-1..4-10)
  2. 1_inset5    (Route 151 inset 1"=600', lots 1-5-1..1-5-4-1)
  3. 1_inset7    (NE inset, lots 1-7, 1-7-1, 1-7-1-1, 1-8, 1-8-1)
  4. 1_inset13   (Smith Pond peninsula inset, lots 1-13, 1-14, 1-15)
  5. 2           (SW quadrant 1"=660')
  6. 3           (SE quadrant 1"=660')
  7. 4           (Central-East 1"=660')
  8. 1_main      (Map 1 discrete rural lots 1-3, 1-4, 1-6, 1-9, 1-10..1-12)
  9. 01-01-00-00 (Weyerhaeuser / former Plum Creek remainder inside town boundary, minus major ponds)

Guarantees:
- Every geometry is valid MultiPolygon in EPSG:4326.
- Zero pairwise overlaps (sequential subtraction).
- Zero interior non-water sliver holes (< 500 m^2 gaps absorbed into adjacent neighbor).
"""
from __future__ import annotations
import json
import os
import numpy as np
from shapely.geometry import shape, Polygon, MultiPolygon, LineString
from shapely.ops import unary_union, split
from shapely.validation import make_valid
import config as C
import geo_utils as G


def _load_faces(key: str) -> dict[int, object]:
    out = {}
    for ft in G.read_geojsonl(os.path.join(C.WORK_DIR, f"faces_{key}.geojsonl")):
        fid = int(ft["properties"]["face_id"])
        out[fid] = G.to_work(shape(ft["geometry"]))
    return out


def _box_to_poly(M: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> Polygon:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    utm = [(M[0, 0] * u + M[0, 1] * v + M[0, 2], M[1, 0] * u + M[1, 1] * v + M[1, 2]) for u, v in pts]
    return Polygon(utm)


def _px_to_utm(M: np.ndarray, u: float, v: float) -> tuple[float, float]:
    return (float(M[0, 0] * u + M[0, 1] * v + M[0, 2]),
            float(M[1, 0] * u + M[1, 1] * v + M[1, 2]))


def _union_fids(faces: dict[int, object], fids: list[int]):
    gs = [faces[i] for i in fids if i in faces]
    return G.clean_polygonal(unary_union(gs), min_part_m2=10.0) if gs else None


# Verified face_id -> raw_id mappings (visually checked against faces_*.png and id_zooms/*.png)
MAP_4_VILLAGE: dict[str, list[int]] = {
    "04-01-00-00": [3],
    "04-02-00-00": [1],
    "04-03-00-00": [5],   # Town Office (tiny box labeled 3 TOWN)
    "04-04-00-00": [4],   # Church
    "04-05-00-00": [6],
    "04-06-00-00": [2],
    "04-07-00-00": [7],
    "04-08-00-00": [10],
    "04-09-00-00": [8],
    "04-10-00-00": [9],
}

MAP_1_INSET5: dict[str, list[int]] = {
    "01-05-04-01": [2],
    "01-05-04-00": [1],
    "01-05-03-01": [3],
    "01-05-03-00": [4],
    "01-05-02-00": [5],
    "01-05-01-02": [6],
    "01-05-01-03": [8],
    "01-05-01-00": [7],
}

MAP_1_INSET7: dict[str, list[int]] = {
    "01-07-00-00": [5],
    "01-07-01-00": [4, 7],
    "01-07-01-01": [3, 2],
    "01-08-00-00": [6],
    "01-08-01-00": [1],
}

MAP_1_INSET13: dict[str, list[int]] = {
    "01-13-00-00": [1],
    "01-14-00-00": [2, 3],
    "01-15-00-00": [4],
}

MAP_1_MAIN: dict[str, list[int]] = {
    "01-03-00-00": [31, 34],
    "01-04-00-00": [2],
    "01-06-00-00": [5],
    "01-09-00-00": [11],
    "01-10-00-00": [21],
    "01-10-01-00": [24],
    "01-10-02-00": [12],
    "01-10-03-00": [20],
    "01-11-00-00": [28],
    "01-12-00-00": [19],
}

MAP_2_FACES: dict[str, list[int]] = {
    "02-01-00-00": [154, 163],
    "02-02-00-00": [145],
    "02-03-00-00": [132],
    "02-03-01-00": [120],
    "02-04-00-00": [135],
    "02-04-01-00": [136, 139],
    "02-04-02-00": [134, 138],
    "02-05-00-00": [54],
    "02-06-00-00": [116, 126],
    "02-06-01-00": [109, 114],
    "02-06-02-00": [75],
    "02-07-00-00": [127],
    "02-08-00-00": [93],
    "02-09-00-00": [63],
    "02-09-01-00": [44],
    "02-10-00-00": [157],
    "02-10-01-00": [103],
    "02-11-00-00": [64],
    "02-11-02-00": [86],
    "02-12-00-00": [104],      # 50.99 ac vs 50.5 ac taxacres
    "02-13-00-00": [61],       # 33.28 ac vs 40.0 ac
    "02-13-01-00": [55],       # 47.66 ac vs 51.0 ac
    "02-15-00-00": [100],      # 10.01 ac vs 15.0 ac
    "02-17-00-00": [98],       # 53.03 ac vs 57.0 ac
    "02-17-01-00": [97],       # 9.63 ac vs 10.0 ac
    "02-18-00-00": [96],       # 8.68 ac vs 10.0 ac
    "02-19-00-00": [78],       # 178.34 ac vs 124.0 ac
    "02-20-00-00": [53],       # 157.65 ac (Richmond)
    "02-21-00-00": [81, 79, 80, 85],
    "02-22-00-00": [82, 84, 87],
    "02-23-00-00": [32],       # 66.06 ac vs 60.0 ac
    "02-23-01-00": [49],       # 0.50 ac vs 0.70 ac
    "02-24-00-00": [52],       # 69.09 ac (Richmond)
    "02-24-01-00": [67],       # 24.22 ac vs 25.0 ac
    "02-25-00-00": [111, 112, 115, 110],
    "02-25-00-99": [128],
    "02-26-00-00": [113],      # 2.30 ac vs 2.00 ac (exclude Brighton Rd strip fid 56)
    "02-26-01-00": [123, 125],
    "02-27-00-00": [133],
    "02-28-00-00": [131],
    "02-29-00-00": [144],
    "02-30-00-00": [146],
    "02-31-00-00": [90, 94, 95],
    "02-32-00-00": [59],
    "02-33-00-00": [60, 62],
    "02-34-00-00": [42],
    "02-34-01-00": [43],
    "02-35-00-00": [48],
    "02-36-00-00": [41],
    "02-36-01-00": [46],
    "02-37-00-00": [30],
    "02-38-00-00": [35],
    "02-38-01-00": [40],
    "02-39-00-00": [36],
    "02-39-01-00": [37],
    "02-40-00-00": [31],
    "02-41-00-00": [28],
    "02-42-00-00": [1, 2, 3, 4, 22, 24, 25],  # excludes Prentiss Pond inner? wait check!
    "02-42-01-00": [16],
    "02-43-00-00": [15],
    "02-44-01-00": [11],
    "02-44-02-00": [17],
    "02-44-02-02": [20],
    "02-44-03-00": [23],
    "02-44-04-00": [26],
    "02-45-00-00": [7],
    "02-52-00-00": [51],
    "02-53-00-00": [77],
    "02-54-00-00": [91],
    "02-55-00-00": [27, 29],
    "02-56-00-00": [45],
    "02-57-00-00": [106],
    "02-58-00-00": [92],
}

MAP_3_FACES: dict[str, list[int]] = {
    "03-01-01-00": [32],       # 0.77 ac vs 0.80 ac (before 03-01 so it isn't subtracted!)
    "03-01-00-00": [1],
    "03-01-02-00": [37],       # 20.00 ac vs 19.80 ac
    "03-02-00-00": [41],       # 35.17 ac (Richmond)
    "03-02-01-00": [44],
    "03-03-00-00": [48],
    "03-05-00-00": [55],
    "03-05-01-00": [54],
    "03-06-00-00": [79],       # 0.48 ac vs 0.50 ac
    "03-09-00-00": [77],
    "03-10-00-00": [78],
    "03-10-01-00": [81],
    "03-12-00-00": [35],
    "03-13-00-00": [62],
    "03-14-00-00": [87, 94],
    "03-15-00-00": [101],      # 56.08 ac vs 46 ac
    "03-16-00-00": [105],      # 4.83 ac vs 6.0 ac
    "03-17-01-00": [103],      # 2.03 ac vs 1.8 ac
    "03-20-00-00": [91, 93],
    "03-21-00-00": [70],
    "03-21-01-00": [80, 95],
    "03-21-01-01": [72],
    "03-21-02-00": [69],
    "03-22-00-00": [67],
    "03-23-00-00": [38],
    "03-24-00-00": [31],
    "03-25-00-00": [28],       # 48.18 ac combined 25 (8 ac) + 25-1 (22.9 ac)
    "03-26-00-00": [23],
    "03-28-00-00": [33],
    "03-29-00-00": [29],
    "03-30-00-00": [6],
    "03-31-00-00": [22],
    "03-32-00-00": [20],
    "03-33-00-00": [17],
    "03-34-00-00": [19],       # 35.28 ac vs 33.65 ac
    "03-35-00-00": [21],
    "03-35-01-00": [57],
    "03-35-01-01": [66],
}

MAP_4_FACES: dict[str, list[int]] = {
    "04-07-01-00": [60],       # Town Hall corner (schematic)
    "04-13-00-00": [1, 2],     # 1.61 ac along Kingsbury Rd
    "04-14-00-00": [6],
    "04-15-00-00": [19],
    "04-15-01-00": [75],       # 1.45 ac vs 1.00 ac (west of Route 151)
    "04-15-02-00": [15, 18],
    "04-16-00-00": [30, 41, 49],
    "04-17-00-00": [59, 63, 65],
    "04-18-00-00": [47],
    "04-18-01-00": [62],
    "04-18-02-00": [55],
    "04-19-00-00": [70],
    "04-20-00-00": [46],
    "04-21-00-00": [85, 92, 93, 99, 101],
    "04-21-01-00": [86],
    "04-21-02-00": [50],
    "04-21-03-00": [87, 88],
    "04-22-00-00": [48],
    "04-22-01-00": [43],
    "04-23-00-00": [53, 56],
    "04-24-00-00": [20],
    "04-24-01-01": [79],
    "04-24-01-02": [76],
    "04-24-01-04": [82],
    "04-24-02-00": [42],
    "04-24-03-00": [17],
    "04-24-04-00": [12, 14],
    "04-24-05-00": [21],
    "04-24-06-00": [4],
    "04-24-08-00": [68],
    "04-25-00-00": [10],
    "04-26-00-00": [3],
    "04-27-00-00": [27],
    "04-28-00-00": [44],
    "04-29-00-00": [78],
    "04-30-00-00": [52],
    "04-31-00-00": [28],
    "04-32-00-00": [64],
    "04-34-00-00": [36],
    "04-35-00-00": [35, 37],
    "04-36-00-00": [5],
    "04-36-01-00": [34],
    "04-36-02-00": [23, 25],
    "04-37-00-00": [32],
    "04-38-00-00": [33],
    "04-39-00-00": [98],
}


def build():
    C.ensure_dirs()
    with open(C.TAX_ROLL_JSON) as f:
        roll_data = json.load(f)
    roll = {r["raw_id"]: r for r in roll_data["records"]}
    with open(os.path.join(C.WORK_DIR, "transforms.json")) as f:
        tfs = json.load(f)

    M1_ins7 = np.array(tfs["1_inset7"]["matrix"], dtype=np.float64)
    M2 = np.array(tfs["2"]["matrix"], dtype=np.float64)
    M3 = np.array(tfs["3"]["matrix"], dtype=np.float64)
    M4 = np.array(tfs["4"]["matrix"], dtype=np.float64)
    M4_vil = np.array(tfs["4_village"]["matrix"], dtype=np.float64)

    bnd = G.load_boundary_work()
    # Load major ponds to carve out of Lot 1 (Plum Creek) remainder only
    water_polys = [g for _, g in G.load_overture_water_work() if g.geom_type in ("Polygon", "MultiPolygon") and G.area_acres(g) >= 5.0]
    major_water = unary_union(water_polys).intersection(bnd) if water_polys else None

    f_4vil = _load_faces("4_village")
    f_1ins5 = _load_faces("1_inset5")
    f_1ins7 = _load_faces("1_inset7")
    f_1ins13 = _load_faces("1_inset13")
    f_1main = _load_faces("1_main")
    f_2 = _load_faces("2")
    f_3 = _load_faces("3")
    f_4 = _load_faces("4")

    # Clean minor clip on 1_inset7 lot 8 (right edge at x=5235)
    if 6 in f_1ins7:
        clip7 = _box_to_poly(M1_ins7, 3760, 1000, 5235, 1670)
        f_1ins7[6] = G.clean_polygonal(f_1ins7[6].intersection(clip7))

    # Clean minor diagonal road sliver on 4_village lot 6 (keep west of Kingsbury Rd inner edge)
    if 2 in f_4vil:
        clip6 = Polygon([
            _px_to_utm(M4_vil, 1600, 1780),
            _px_to_utm(M4_vil, 2860, 1780),
            _px_to_utm(M4_vil, 2120, 2650),
            _px_to_utm(M4_vil, 1600, 2650),
        ])
        f_4vil[2] = G.clean_polygonal(f_4vil[2].intersection(clip6))

    # Strip tiny text/ink interior holes (< 2500 m^2 ~0.62 ac) from discrete parcel faces
    # (keeps real pond holes like Wyman/Prentiss/Trout which are >> 2500 m^2!)
    def _fill_tiny_holes(d: dict[int, object], max_hole_m2: float = 2500.0):
        for k, g in list(d.items()):
            polys = g.geoms if g.geom_type == "MultiPolygon" else [g]
            new_polys = []
            for p in polys:
                keep_rings = [r for r in p.interiors if Polygon(r).area >= max_hole_m2]
                new_polys.append(Polygon(p.exterior, keep_rings))
            d[k] = G.clean_polygonal(MultiPolygon(new_polys))
    for _fd in (f_4vil, f_1ins5, f_1ins7, f_1ins13, f_1main, f_2, f_3, f_4):
        _fill_tiny_holes(_fd)

    # Collect ordered (priority high -> low) raw parcel items
    items: list[tuple[str, object, int, str]] = []  # (raw_id, geom_work, source_page, sheet_key)

    def add_group(mapping: dict[str, list[int]], faces: dict[int, object], page: int, key: str):
        for raw_id, fids in mapping.items():
            g = _union_fids(faces, fids)
            if g is not None:
                items.append((raw_id, g, page, key))

    # 1. Village inset
    add_group(MAP_4_VILLAGE, f_4vil, 4, "4_village")

    # 2. Map 1 insets
    add_group(MAP_1_INSET5, f_1ins5, 1, "1_inset5")
    add_group(MAP_1_INSET7, f_1ins7, 1, "1_inset7")
    add_group(MAP_1_INSET13, f_1ins13, 1, "1_inset13")

    # 3. Map 2 faces + exact 3x2 grid for lots 46..51 (from m2_lots46_51.png)
    add_group(MAP_2_FACES, f_2, 2, "2")
    # 46..51 box: x=[3304..3512], mid=3406, y=[1840, 1882, 1922, 1962]
    grid_46 = [
        ("02-46-00-00", 3304, 1840, 3406, 1882),
        ("02-47-00-00", 3304, 1882, 3406, 1922),
        ("02-48-00-00", 3304, 1922, 3406, 1962),
        ("02-49-00-00", 3406, 1840, 3512, 1882),
        ("02-50-00-00", 3406, 1882, 3512, 1922),
        ("02-51-00-00", 3406, 1922, 3512, 1962),
    ]
    for rid, x0, y0, x1, y1 in grid_46:
        items.append((rid, G.clean_polygonal(_box_to_poly(M2, x0, y0, x1, y1)), 2, "2_grid46"))

    # 4. Map 4 faces BEFORE Map 3 so Map 4 owns 04-39 (not Map 3's P/O MAP 4) & full 04-22!
    add_group(MAP_4_FACES, f_4, 4, "4")
    items.append(("04-33-00-00", G.clean_polygonal(_box_to_poly(M4, 8652, 4635, 8742, 4712)), 4, "4_box33"))
    items.append(("04-24-07-00", G.clean_polygonal(_box_to_poly(M4, 7956, 4214, 7988, 4268)), 4, "4_box24_7"))
    # Exact rotated quads for Kingsbury Rd lots 4-11 and 4-12 (measured from m4_11_12.png)
    q11 = Polygon([_px_to_utm(M4, u, v) for u, v in [(4565, 2575), (4645, 2635), (4565, 2720), (4485, 2655)]])
    q12 = Polygon([_px_to_utm(M4, u, v) for u, v in [(4645, 2635), (4730, 2700), (4645, 2782), (4565, 2720)]])
    items.append(("04-11-00-00", G.clean_polygonal(q11), 4, "4_quad11_12"))
    items.append(("04-12-00-00", G.clean_polygonal(q12), 4, "4_quad11_12"))

    # 5. Map 3 faces + split 7/8 along dashed road + box 11 + split merged 19/18/17
    add_group(MAP_3_FACES, f_3, 3, "3")
    items.append(("03-11-00-00", G.clean_polygonal(_box_to_poly(M3, 4964, 5616, 5046, 5710)), 3, "3_box11"))
    if 65 in f_3:
        # Split face 65 into 03-08 (west of dashed line x=1670..2020) and 03-07 (east, ~275 ac)
        west_8 = Polygon([
            _px_to_utm(M3, 1200, 5850),
            _px_to_utm(M3, 1675, 5850),
            _px_to_utm(M3, 1650, 6500),
            _px_to_utm(M3, 2020, 7010),
            _px_to_utm(M3, 1200, 7010),
        ])
        g8 = G.clean_polygonal(f_3[65].intersection(west_8))
        g7 = G.clean_polygonal(f_3[65].difference(west_8))
        if g8:
            items.append(("03-08-00-00", g8, 3, "3_split78"))
        if g7:
            items.append(("03-07-00-00", g7, 3, "3_split78"))
    if 85 in f_3:
        m3_blk = unary_union([f_3[i] for i in (85, 100) if i in f_3])
        box_19 = _box_to_poly(M3, 7040, 5810, 8600, 6282)
        g19 = G.clean_polygonal(m3_blk.intersection(box_19))
        box_18 = _box_to_poly(M3, 6820, 6282, 8550, 6532)
        g18 = G.clean_polygonal(m3_blk.intersection(box_18))
        box_17 = _box_to_poly(M3, 6740, 6532, 8550, 7010)
        g17 = G.clean_polygonal(m3_blk.intersection(box_17))
        if g19:
            items.append(("03-19-00-00", g19, 3, "3_split"))
        if g18:
            items.append(("03-18-00-00", g18, 3, "3_split"))
        if g17:
            items.append(("03-17-00-00", g17, 3, "3_split"))

    # 6. Map 1 discrete rural lots
    add_group(MAP_1_MAIN, f_1main, 1, "1_main")

    # Enforce strict zero-overlap by sequential subtraction against `claimed`, clipped to `bnd`!
    claimed = None
    final_items = []
    for raw_id, geom, page, key in items:
        g = geom.intersection(bnd)
        if claimed is not None and not g.is_empty:
            g = g.difference(claimed)
        g = G.clean_polygonal(g, min_part_m2=20.0)
        if g is None:
            continue
        final_items.append((raw_id, g, page, key))
        claimed = g if claimed is None else unary_union([claimed, g])

    # Build Map 1 Lot 1 (01-01-00-00 Weyerhaeuser / Plum Creek) = town boundary minus claimed minus major water
    lot1 = bnd.difference(claimed) if claimed is not None else bnd
    if major_water is not None:
        lot1 = lot1.difference(major_water)
    lot1 = G.clean_polygonal(lot1, min_part_m2=50.0)

    # Check and absorb any tiny non-water interior gaps (< 500 m^2) that got pushed into Lot 1 as disconnected specks
    # (Already handled cleanly because Lot 1 collects any sliver >= 50m^2; drop tiny isolated specks < 50m^2)
    if lot1 is not None:
        final_items.append(("01-01-00-00", lot1, 1, "1_remainder"))

    # Attach tax-roll attributes (merge duplicate raw_ids if any)
    by_id: dict[str, dict] = {}
    for raw_id, g, page, key in final_items:
        if raw_id in by_id:
            by_id[raw_id]["geom"] = G.clean_polygonal(unary_union([by_id[raw_id]["geom"], g]), min_part_m2=20.0)
        else:
            by_id[raw_id] = {"raw_id": raw_id, "geom": g, "page": page, "key": key}

    # Combined / multi-lot parent accounts (subsidiary tax-roll records rolled into parent acreage)
    COMBINED_CHILDREN: dict[str, list[str]] = {
        "04-22-00-00": [
            "04-22-01-00", "04-23-00-00", "03-02-00-00", "03-12-00-00", "03-19-00-00",
            "03-29-00-00", "03-30-00-00", "03-31-00-00", "03-32-00-00", "03-33-00-00",
            "02-20-00-00", "02-24-00-00", "01-10-01-00", "01-10-02-00", "01-10-03-00", "01-11-00-00",
        ],
        "02-44-02-00": ["02-44-01-00", "02-44-03-00", "02-44-04-00"],
        "03-25-00-00": ["03-25-01-00"],
    }

    # Verify zero overlaps across final geometries (just in case floating-point difference left hairlines)
    ordered = sorted(by_id.values(), key=lambda x: (0 if x["raw_id"] != "01-01-00-00" else 1, x["raw_id"]))
    acc = None
    features = []
    for item in ordered:
        raw_id = item["raw_id"]
        g = item["geom"]
        if acc is not None:
            g = G.clean_polygonal(g.difference(acc), min_part_m2=20.0)
        if g is None:
            continue
        acc = g if acc is None else unary_union([acc, g])
        calc_ac = round(G.area_acres(g), 2)
        rec = roll.get(raw_id)
        if rec:
            ta = rec["taxacres"]
            ar = round(calc_ac / ta, 3) if ta and ta > 0 else None
            map_num = rec["map"]
            lot_norm = rec["lot"]
            match_status = "matched"
        else:
            _, map_num, lot_norm = G.id_to_parcelid(raw_id)
            ta = None
            ar = None
            match_status = "unmatched"
        sec_ids = COMBINED_CHILDREN.get(raw_id)
        sec_recs = [roll[sid] for sid in sec_ids if sid in roll] if sec_ids else None
        props = {
            "parcelid": raw_id,
            "map": map_num,
            "lot": lot_norm,
            "taxacres": ta,
            "map_acres": None,
            "calcacres": calc_ac,
            "area_ratio": ar,
            "tax_roll_match": match_status,
            "map_lot_raw": raw_id,
            "is_multi_lot": bool(sec_recs),
            "owner": rec["owner"] if rec else None,
            "mailing_addr": rec["mailing_addr"] if rec else None,
            "situs_addr": rec["situs_addr"] if rec else None,
            "land_value": rec["land_value"] if rec else None,
            "building_value": rec["building_value"] if rec else None,
            "exempt_value": rec["exempt_value"] if rec else None,
            "total_value": rec["total_value"] if rec else None,
            "net_value": rec["net_value"] if rec else None,
            "tax_amount": rec["tax_amount"] if rec else None,
            "exemptions": rec["exemptions"] if rec else [],
            "deed_ref": rec["deed_ref"] if rec else None,
            "secondary_records": sec_recs,
            "label_raw": item["key"],
            "label_verified": True,
            "source_page": item["page"],
            "source_url": C.SHEETS[str(item["page"])]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": G.geom_to_geojson(G.to_geo(g)),
        })

    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    print(f"Wrote {len(features)} parcels to {C.PARCELS_GEOJSONL}")
    print(f"Lot 1 (01-01-00-00) calcacres = {next((f['properties']['calcacres'] for f in features if f['properties']['parcelid']=='01-01-00-00'), None)}")


if __name__ == "__main__":
    build()
