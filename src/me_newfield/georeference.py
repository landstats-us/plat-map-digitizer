"""Stage 6: place every sheet's watershed parcels into world coordinates, partition
the town into one non-overlapping mosaic, and emit WGS84 GeoJSONL.

Placement (all 63 sheets share scale + orientation = windows of one 1977 compilation):
a parcel pixel p on sheet S maps to UTM by
    utm = C_S + R * ( (p - nc_S) flipped-to-yup ) * (ft_per_px_S * 0.3048)
with C_S the sheet's ground centre (read from the Index), nc_S the neatline centre,
R the compilation->UTM rotation from the Index silhouette fit. Then UTM 19N -> WGS84.

Disjoint, gap-free fabric: every sheet's watershed tiles its FULL face, so adjacent
sheets overlap heavily at matchlines. Each sheet is therefore clipped to its own
VORONOI CELL (the ground nearer this sheet's Index centre than any other) intersected
with the cousub. Voronoi cells partition the plane, so the union is non-overlapping by
construction and covers the whole town; the cell cuts fall in the matchline-overlap
zones (where neighbouring sheets draw the same content). clip.py then trims the result
to the cousub so boundary parcels match the town line exactly.

Labels (lot id, acreage) attach by point-in-polygon from the same sheet's OCR tokens.
All real-world areas are GEODESIC (GRS80). Output: parcels.geojsonl (+ _raw, per-sheet).
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt, find_objects
import shapely
from shapely.geometry import Polygon, Point, MultiPoint, mapping, shape
from shapely.strtree import STRtree
import config as C
import geo_utils as G

M_PER_FT = C.M_PER_FT
MIN_PIECE_M2 = 200.0       # drop tiny Voronoi-cut slivers
FILL_RES_M = 3.0           # raster resolution (m/px) for the gap-fill grow step


def sheet_num(sheet):
    return int(sheet.split("_")[1])


def load_index():
    idx = json.load(open(os.path.join(C.GEOREF_DIR, "index.json")))
    R = np.array(idx["fit"]["R"])
    centers = {int(k): np.array(v) for k, v in idx["centers_utm"].items()}
    return idx, R, centers


def neatline_center(sheet):
    ren = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.render.json")))
    x0, y0, x1, y1 = ren["neatline_px"]
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])


def make_to_utm(sheet, R, centers):
    nc = neatline_center(sheet)
    Cs = centers[sheet_num(sheet)]
    cal = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.calib.json")))
    m_per_px = cal["ft_per_px"] * M_PER_FT

    def to_utm(pts_px):
        a = np.asarray(pts_px, float).reshape(-1, 2)
        q = np.column_stack([a[:, 0] - nc[0], nc[1] - a[:, 1]])     # centered, y-up
        return (R @ (q * m_per_px).T).T + Cs
    return to_utm


# ---------- Voronoi cells of the sheet centres ----------
def voronoi_cells(centers, cousub):
    nums = sorted(centers.keys())
    pts = [Point(centers[n]) for n in nums]
    env = cousub.buffer(3000).envelope
    cells = shapely.voronoi_polygons(MultiPoint([centers[n] for n in nums]), extend_to=env)
    cell_list = list(cells.geoms)
    ptree = STRtree(pts)
    cell_by_num = {}
    for cell in cell_list:
        # the one input centre this cell contains
        hit = [int(j) for j in ptree.query(cell) if cell.contains(pts[int(j)])]
        if len(hit) == 1:
            n = nums[hit[0]]
            cell_by_num[n] = cell.intersection(cousub)
    return cell_by_num


# ---------- assemble + clip to cells ----------
def _within_sheet_disjoint(items):
    """Make one sheet's parcels mutually disjoint. Watershed basins are a partition,
    but a large parcel that ENCLOSES small features only keeps a hole where the
    contour hole-test succeeded, so it can overlap the nested features. Process
    SMALLEST-area first and subtract already-kept (smaller) geometry from each later
    parcel: a nested feature is kept whole and the surrounding parcel gets a clean
    hole exactly its shape -> disjoint, with no jagged seams (holes = real parcels)."""
    items.sort(key=lambda it: it[0].area)            # ascending area
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept_flag = [False] * len(items)
    out = []
    for i, (g, props) in enumerate(items):
        nbr = [int(j) for j in tree.query(g) if kept_flag[int(j)] and int(j) != i]
        ov = [geoms[j] for j in nbr if geoms[j].intersects(g)]
        rem = g
        if ov:
            try:
                rem = g.difference(shapely.union_all(ov))
            except Exception:
                rem = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        if rem.is_empty or rem.area < MIN_PIECE_M2:
            continue
        if rem.geom_type == "MultiPolygon":
            rem = max(rem.geoms, key=lambda gg: gg.area)
        if rem.geom_type != "Polygon" or rem.area <= 0:
            continue
        geoms[i] = rem                                # later (larger) parcels subtract this
        kept_flag[i] = True
        out.append((rem, props))
    return out


def assemble(R, centers, cell_by_num):
    parcels = []
    for s in C.PARCEL_SHEETS:
        num = sheet_num(s)
        cell = cell_by_num.get(num)
        if cell is None or cell.is_empty:
            continue
        to_utm = make_to_utm(s, R, centers)
        pj = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
        items = []
        for p in pj["parcels"]:
            try:
                g = Polygon(to_utm(p["rings"][0]), [to_utm(r) for r in p["rings"][1:]])
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                continue
            if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or g.area <= 0:
                continue
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda gg: gg.area)
            items.append((g, {"sheet": s, "num": num,
                              "area_acres_scale": p["area_acres_scale"],
                              "edge_touch": p.get("edge_touch", False)}))
        # 1) make the sheet internally disjoint (punch nested holes cleanly)
        items = _within_sheet_disjoint(items)
        # 2) clip each parcel to this sheet's exclusive Voronoi cell
        for g, props in items:
            try:
                gc = g.intersection(cell)
            except Exception:
                continue
            if gc.is_empty or gc.area < MIN_PIECE_M2:
                continue
            if gc.geom_type == "MultiPolygon":
                gc = max(gc.geoms, key=lambda gg: gg.area)
            if gc.geom_type != "Polygon" or gc.area <= 0:
                continue
            parcels.append({**props, "poly": gc})
    return parcels


# ---------- gap-fill: grow parcels to cover the whole town ----------
def fill_gaps(parcels, cousub, res=FILL_RES_M):
    """Each sheet's true-scale content covers only ~80% of its Voronoi cell, leaving
    systematic white channels between sheets. Grow the disjoint parcels to fill the
    town by nearest-parcel assignment: rasterize the partition, assign every empty
    in-town pixel to its nearest parcel, then re-vectorize. Stays disjoint (each pixel
    -> one parcel) and reaches ~full coverage; boundary parcels are made exact by the
    later vector clip to the cousub. Tile-to-road-centreline behaviour, like the
    neighbouring Parsonsfield layer."""
    if not parcels:
        return parcels
    minx, miny, maxx, maxy = cousub.bounds
    W = int((maxx - minx) / res) + 2
    H = int((maxy - miny) / res) + 2

    def to_px(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)

    coumask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(coumask, [to_px(cousub.exterior.coords)], 1)
    for r in cousub.interiors:
        cv2.fillPoly(coumask, [to_px(r.coords)], 0)

    label = np.zeros((H, W), np.int32)
    # paint largest first so nested/smaller parcels overwrite -> correct partition
    order = sorted(range(len(parcels)), key=lambda i: -parcels[i]["poly"].area)
    for i in order:
        g = parcels[i]["poly"]
        cv2.fillPoly(label, [to_px(g.exterior.coords)], i + 1)
        for r in g.interiors:
            cv2.fillPoly(label, [to_px(r.coords)], 0)
    label[coumask == 0] = -1

    known = label > 0
    ind = distance_transform_edt(~known, return_distances=False, return_indices=True)
    grown = label[tuple(ind)]
    final = np.where((coumask == 1) & (label <= 0), grown, label)
    final[coumask == 0] = 0

    # carve a 1px wall between differently-labelled neighbours so re-vectorized
    # parcels never share boundary pixels (which would overlap by ~1px). This leaves
    # an invisible ~res-wide seam instead of an overlap -> a clean disjoint coverage.
    diff = np.zeros((H, W), bool)
    diff[:, :-1] |= final[:, :-1] != final[:, 1:]
    diff[:-1, :] |= final[:-1, :] != final[1:, :]
    final[diff & (final > 0)] = 0

    boxes = find_objects(np.where(final < 0, 0, final))
    out = []
    for i, p in enumerate(parcels):
        sl = boxes[i] if i < len(boxes) else None
        if sl is None:
            continue
        sub = (final[sl] == (i + 1)).astype(np.uint8)
        if int(sub.sum()) < MIN_PIECE_M2 / (res * res):
            continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]; oy, ox = sl[0].start, sl[1].start

        def topoly(c):
            cc = cv2.approxPolyDP(c, max(1.2, 0.6 * 1), True).reshape(-1, 2).astype(float)
            xs = minx + (cc[:, 0] + ox) * res
            ys = maxy - (cc[:, 1] + oy) * res
            return np.column_stack([xs, ys])
        outers = [k for k in range(len(cnts)) if hier[k][3] == -1]
        if not outers:
            continue
        oi = max(outers, key=lambda k: cv2.contourArea(cnts[k]))
        ext = topoly(cnts[oi])
        if len(ext) < 3:
            continue
        holes = []
        k = hier[oi][2]
        while k != -1:
            if cv2.contourArea(cnts[k]) > (MIN_PIECE_M2 / (res * res)):
                h = topoly(cnts[k])
                if len(h) >= 3:
                    holes.append(h)
            k = hier[k][0]
        try:
            g = Polygon(ext, holes)
            if not g.is_valid:
                g = g.buffer(0)
        except Exception:
            continue
        if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or g.area <= 0:
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda gg: gg.area)
        out.append({**{kk: vv for kk, vv in p.items() if kk != "poly"}, "poly": g})
    return out


# ---------- labels ----------
def assign_attributes(parcels, R, centers):
    for p in parcels:
        p["lot_id"] = None; p["acreage_label"] = None
    geoms = [p["poly"] for p in parcels]
    tree = STRtree(geoms)
    for s in C.PARCEL_SHEETS:
        path = os.path.join(C.WORK_DIR, f"{s}.ocr.json")
        if not os.path.exists(path):
            continue
        to_utm = make_to_utm(s, R, centers)
        for tk in json.load(open(path))["tokens"]:
            if tk["kind"] not in ("acreage", "lot"):
                continue
            pt = Point(to_utm([[tk["x"], tk["y"]]])[0])
            for j in tree.query(pt):
                j = int(j)
                if parcels[j]["sheet"] == s and geoms[j].contains(pt):
                    key = "acreage_label" if tk["kind"] == "acreage" else "lot_id"
                    if parcels[j][key] is None:
                        parcels[j][key] = float(tk["val"]) if tk["kind"] == "acreage" else tk["val"]
                    break
    return parcels


# ---------- output ----------
def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    return {"type": "Feature",
            "properties": {"id": pid, "lot_id": p.get("lot_id"),
                           "acreage_label": p.get("acreage_label"),
                           "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
                           "area_acres_scale": round(p["area_acres_scale"], 3),
                           "sheet": p["sheet"], "edge_touch": p["edge_touch"]},
            "geometry": mapping(poly_geo)}


def main():
    idx, R, centers = load_index()
    cousub = G.load_cousub_utm()
    print(f"Index fit: rms={idx['fit']['rms_m']}m rotation={idx['fit']['rotation_deg']}deg")
    print("Building Voronoi cells from sheet centres...")
    cell_by_num = voronoi_cells(centers, cousub)
    print(f"  {len(cell_by_num)} sheet cells (intersected with cousub)")
    print("Assembling watershed parcels + clipping each sheet to its cell...")
    parcels = assemble(R, centers, cell_by_num)
    print(f"  {len(parcels)} parcels in the disjoint mosaic")
    print("Filling inter-sheet gaps (grow parcels to fill the town)...")
    parcels = fill_gaps(parcels, cousub)
    print(f"  {len(parcels)} parcels after gap-fill")
    print("Assigning lot id / acreage from OCR...")
    parcels = assign_attributes(parcels, R, centers)
    nlot = sum(1 for p in parcels if p["lot_id"])
    nac = sum(1 for p in parcels if p["acreage_label"])
    print(f"  {nlot} with lot id, {nac} with labeled acreage")
    print("Transforming to WGS84 and writing GeoJSONL...")
    feats = [to_feature(p, i) for i, p in enumerate(parcels)]
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    json.dump({"n_parcels": len(parcels), "n_cells": len(cell_by_num),
               "n_with_acreage": nac, "n_with_lot": nlot},
              open(os.path.join(C.GEOREF_DIR, "placed.json"), "w"), indent=1)
    print(f"Wrote output/newfield/parcels.geojsonl ({len(feats)}) + {len(by_sheet)} per-sheet files")


if __name__ == "__main__":
    main()
