"""Stage 7: assemble the georeferenced mosaic into the final, clean, town-bounded
parcel fabric and write the GeoJSONL.

Pipeline (all geometry in UTM 19N meters; areas reported GEODESIC on GRS80):
  1. apply the global fit (georeference.fit.json) to every sheet's watershed polygons
     -> world coordinates;
  2. make each sheet INTERNALLY DISJOINT (smallest-area-first painter: nested lots are
     kept whole, the enclosing parcel gets a clean hole) -> no within-sheet overlaps;
  3. clip each sheet to the VORONOI cell of its centre, intersected with LAND
     (cousub - water). Voronoi cells partition the plane, and the sheet faces already
     tile edge-to-edge, so the union is non-overlapping AND adjacent sheets meet exactly
     along their shared match line (a lot drawn on two sheets is cut at the seam and the
     halves abut) -> requirement: maps touch perfectly, no gaps;
  4. GAP-FILL within LAND: grow the disjoint parcels (nearest-parcel over a raster) to
     close road corridors / removed zoning-bubble interiors / inter-sheet seams, but NOT
     across water -> high coverage, still disjoint (1 pixel -> 1 parcel), water stays
     unparcelled;
  5. attach lot id / acreage from OCR (labels.py) by point-in-polygon;
  6. clip to the cousub line (containment) and write WGS84 GeoJSONL.

WATER (Androscoggin Lake / rivers / ponds = TIGER AREAWATER, ~7.7%) is excluded
throughout, so coverage is measured against LAND (== TIGER ALAND).
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
import shapely
from shapely.geometry import Polygon, MultiPoint, Point, mapping
from shapely.strtree import STRtree
from scipy.ndimage import distance_transform_edt, find_objects
import config as C
import geo_utils as G
import sheet_layout as L

MIN_PIECE_M2 = 250.0        # drop tiny clip/voronoi slivers (~0.06 ac)
FILL_RES_M = 4.0            # raster resolution for gap-fill grow
M_PER_FT = C.M_PER_FT


def load_fit():
    return json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))


def make_to_utm(sheet, fit):
    m = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    col, row = L.col_row(sheet)
    ox, oy = m["face_origin_px"]; W, H = m["face_wh"]; ftpx = m["ft_per_px"]
    cw, ch = fit["cell_w_m"], fit["cell_h_m"]
    sl, sp = fit["scale_layout"], fit["scale_parcel"]
    R = np.array(fit["R"]); t = np.array(fit["t"])

    def to_utm(pts_px):
        a = np.asarray(pts_px, float).reshape(-1, 2)
        tfx = col * cw * sl + (a[:, 0] - ox) * ftpx * M_PER_FT * sp
        tfy = row * ch * sl + (H - (a[:, 1] - oy)) * ftpx * M_PER_FT * sp
        return (R @ np.column_stack([tfx, tfy]).T).T + t
    return to_utm, m


# ---------- exclusive cell per sheet = its match-line (spacing) rectangle ∩ land ----
def sheet_cells(fit, land):
    """Each sheet's exclusive footprint = its MATCH-LINE cell: a rectangle of the grid
    SPACING size (cw*s_layout x ch*s_layout) centred on the sheet, intersected with
    LAND. Because parcels are drawn at s_parcel > s_layout, neighbouring sheet faces
    overlap in the match-line strip (duplicated content); clipping each to its spacing
    cell cuts that strip at the midline -> the mosaic is disjoint AND adjacent sheets
    meet exactly along the match line (no gaps, no overlap)."""
    cw, ch = fit["cell_w_m"], fit["cell_h_m"]
    sl = fit["scale_layout"]
    R = np.array(fit["R"])
    hx, hy = cw * sl / 2.0, ch * sl / 2.0
    corners_local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    cell_by_num = {}
    for s in C.SHEETS:
        to_utm, m = make_to_utm(s, fit)
        ox, oy = m["face_origin_px"]; W, H = m["face_wh"]
        center = to_utm([[ox + W / 2.0, oy + H / 2.0]])[0]
        corners = (R @ corners_local.T).T + center
        rect = Polygon(corners)
        if not rect.is_valid:
            rect = rect.buffer(0)
        inter = rect.intersection(land)
        if not inter.is_empty and inter.area > 0:
            cell_by_num[s] = inter
    return cell_by_num


def _within_sheet_disjoint(items):
    """One sheet's parcels mutually disjoint via smallest-area-first painter."""
    items.sort(key=lambda it: it[0].area)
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
        geoms[i] = rem
        kept_flag[i] = True
        out.append((rem, props))
    return out


def assemble(fit, cell_by_num):
    parcels = []
    for s in C.SHEETS:
        cell = cell_by_num.get(s)
        if cell is None or cell.is_empty:
            continue
        to_utm, m = make_to_utm(s, fit)
        items = []
        for p in m["parcels"]:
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
            items.append((g, {"sheet": s, "area_acres_scale": p["area_acres_scale"],
                              "edge_touch": p.get("edge_touch", False)}))
        items = _within_sheet_disjoint(items)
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


def fill_gaps(parcels, land, res=FILL_RES_M):
    """Grow disjoint parcels to fill LAND (nearest-parcel over a raster). Stays disjoint
    (each pixel -> one parcel) and never crosses into water (domain = land mask)."""
    if not parcels:
        return parcels
    minx, miny, maxx, maxy = land.bounds
    W = int((maxx - minx) / res) + 2
    H = int((maxy - miny) / res) + 2

    def to_px(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)

    domain = np.zeros((H, W), np.uint8)
    polys = land.geoms if land.geom_type == "MultiPolygon" else [land]
    for pg in polys:
        cv2.fillPoly(domain, [to_px(pg.exterior.coords)], 1)
        for r in pg.interiors:
            cv2.fillPoly(domain, [to_px(r.coords)], 0)

    label = np.zeros((H, W), np.int32)
    order = sorted(range(len(parcels)), key=lambda i: -parcels[i]["poly"].area)
    for i in order:
        g = parcels[i]["poly"]
        cv2.fillPoly(label, [to_px(g.exterior.coords)], i + 1)
        for r in g.interiors:
            cv2.fillPoly(label, [to_px(r.coords)], 0)
    label[domain == 0] = -1

    known = label > 0
    ind = distance_transform_edt(~known, return_distances=False, return_indices=True)
    grown = label[tuple(ind)]
    final = np.where((domain == 1) & (label <= 0), grown, label)
    final[domain == 0] = 0

    # carve 1px walls between differently-labelled neighbours so re-vectorized parcels
    # never share boundary pixels (an invisible ~res seam instead of a 1px overlap)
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
            cc = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2).astype(float)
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


def assign_attributes(parcels, fit):
    for p in parcels:
        p["lot_id"] = None; p["acreage_label"] = None
    geoms = [p["poly"] for p in parcels]
    if not geoms:
        return parcels
    tree = STRtree(geoms)
    for s in C.SHEETS:
        path = os.path.join(C.WORK_DIR, f"{s}.labels.json")
        if not os.path.exists(path):
            continue
        to_utm, _ = make_to_utm(s, fit)
        for tk in json.load(open(path)).get("tokens", []):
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


def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    if not poly_geo.is_valid:
        poly_geo = shapely.set_precision(poly_geo, 1e-7).buffer(0)
    return {"type": "Feature",
            "properties": {"id": pid, "lot_id": p.get("lot_id"),
                           "acreage_label": p.get("acreage_label"),
                           "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
                           "area_acres_scale": round(p["area_acres_scale"], 3),
                           "sheet": p["sheet"], "edge_touch": p["edge_touch"]},
            "geometry": mapping(poly_geo)}


def main():
    fit = load_fit()
    cousub = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cousub.difference(water.buffer(0)) if not water.is_empty else cousub
    if not land.is_valid:
        land = land.buffer(0)
    print(f"theta={fit['theta_deg']:.2f}deg  cell={fit['cell_w_m']:.0f}x{fit['cell_h_m']:.0f}m")
    print("Building sheet cells (face rectangle ∩ land)...")
    cell_by_num = sheet_cells(fit, land)
    print(f"  {len(cell_by_num)} sheet cells")
    print("Assembling watershed parcels + per-sheet disjoint + cell clip...")
    parcels = assemble(fit, cell_by_num)
    print(f"  {len(parcels)} parcels in the disjoint mosaic")
    print("Gap-filling within land (grow to close roads/seams; water excluded)...")
    parcels = fill_gaps(parcels, land)
    print(f"  {len(parcels)} parcels after gap-fill")
    print("Assigning lot id / acreage from OCR...")
    parcels = assign_attributes(parcels, fit)
    nlot = sum(1 for p in parcels if p["lot_id"])
    nac = sum(1 for p in parcels if p["acreage_label"])
    print(f"  {nlot} with lot id, {nac} with labeled acreage")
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
    print(f"Wrote output/leeds/parcels.geojsonl ({len(feats)}) + {len(by_sheet)} per-sheet files")


if __name__ == "__main__":
    main()
