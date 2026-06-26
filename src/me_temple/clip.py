"""Stage 6: assemble the georeferenced rural mosaic into the final clean, town-bounded
parcel fabric and write the GeoJSONL.

Pipeline (all geometry in UTM 19N metres; areas reported GEODESIC on GRS80):
  1. apply the global fit (georeference.fit.json) to every rural sheet's watershed
     polygons -> world coordinates;
  2. make each sheet INTERNALLY DISJOINT (smallest-area-first painter: nested lots kept
     whole, the enclosing parcel gets a clean hole) -> no within-sheet overlaps;
  3. clip each sheet to its 3x3 GRID CELL (the tiled match-line rectangle), intersected
     with LAND (cousub - water). The cells partition the plane and abut along the
     straight match lines, so the union is non-overlapping AND adjacent sheets meet
     exactly along their shared match line (a property split across a seam has its pieces
     abut) -> requirement: maps touch perfectly, no gaps. This also drops the off-town
     margin basins (they fall outside the cell ∩ cousub);
  4. GAP-FILL within LAND: grow the disjoint parcels (nearest-parcel over a raster) to
     close road corridors / removed-text interiors / inter-sheet seams, but NOT across
     water -> high coverage, still disjoint;
  5. ABUT-SNAP: each label is traced independently, so neighbouring contours sit ~1px
     apart (a hairline gap). resolve_overlaps grows every parcel by a sub-pixel margin
     (mitre joins) to overshoot that hairline, then a smallest-first painter subtracts
     the already-kept neighbours so adjacent parcels TOUCH exactly with no gap and no
     overlap (requirement #8); clamped to LAND so the grow never enters water/off-town;
  6. attach lot id / acreage from OCR (labels.py) by point-in-polygon (per-lot acreage
     nearest the lot id, ignoring cross-sheet roll-up totals);
  7. write WGS84 GeoJSONL.

WATER (eight small ponds = TIGER AREAWATER, ~0.65%) is excluded throughout, so coverage
is measured against LAND (== TIGER ALAND).
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
import shapely
from shapely.geometry import Polygon, Point, mapping
from shapely.strtree import STRtree
from scipy.ndimage import distance_transform_edt, find_objects
import config as C
import geo_utils as G
import sheet_layout as L
import georeference as GR

MIN_PIECE_M2 = 200.0        # drop tiny clip/cell slivers (~0.05 ac)
FILL_RES_M = 5.0            # raster resolution for gap-fill grow


def load_fit():
    return json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))


def _within_sheet_disjoint(items):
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


def assemble(fit, land):
    parcels = []
    for s in C.GRID_SHEETS:
        to_utm, m = GR.sheet_to_utm_fn(fit, s)
        cell = GR.cell_polygon(fit, s, land)
        if cell.is_empty or cell.area <= 0:
            continue
        items = []
        for p in m["parcels"]:
            try:
                ext = to_utm(np.asarray(p["rings"][0])[:, 0], np.asarray(p["rings"][0])[:, 1])
                holes = [to_utm(np.asarray(r)[:, 0], np.asarray(r)[:, 1]) for r in p["rings"][1:]]
                g = Polygon(ext, holes)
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
    # NOTE: we deliberately do NOT carve a 1px wall between differently-labelled
    # neighbours here. The EDT grow makes the land a gap-free label partition, so
    # tracing each label gives parcels that ABUT along the shared pixel edge (no gaps
    # -> requirement #8). Any sub-pixel overlap from independent contour simplification
    # is removed by the smallest-first snap pass in main().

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


def resolve_overlaps(parcels, grow=0.0, bound=None):
    """Smallest-first painter over the WHOLE fabric so the set is strictly non-overlapping
    while ABUTTING. Each label is traced independently in fill_gaps, so neighbouring
    contours sit ~1px apart (a hairline gap). We first GROW every parcel by `grow` metres
    (mitre joins, so corners stay sharp) to overshoot that hairline, then subtract the
    already-kept (larger) neighbours: the smaller parcel's new edge coincides with the
    larger's -> neighbours TOUCH with no gap and no overlap (requirement #8). Results are
    clamped to `bound` (LAND) so the grow never spills into water or outside the town."""
    items = []
    for p in parcels:
        g = p["poly"].buffer(grow, join_style=2) if grow else p["poly"]
        if bound is not None:
            g = g.intersection(bound)
        if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or g.area <= 0:
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda gg: gg.area)
        items.append((g, p))
    items.sort(key=lambda it: it[0].area)
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept = [False] * len(items)
    out = []
    for i, (g, p) in enumerate(items):
        ov = [geoms[j] for j in (int(x) for x in tree.query(g))
              if kept[int(j)] and int(j) != i and geoms[int(j)].intersects(g)]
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
        if not rem.is_valid:
            rem = rem.buffer(0)
            if rem.geom_type == "MultiPolygon":
                rem = max(rem.geoms, key=lambda gg: gg.area)
            if rem.is_empty or rem.geom_type != "Polygon":
                continue
        geoms[i] = rem; kept[i] = True
        out.append({**{k: v for k, v in p.items() if k != "poly"}, "poly": rem})
    return out


def assign_attributes(parcels, fit):
    for p in parcels:
        p["lot_id"] = None; p["acreage_label"] = None
        p["_lots"] = []; p["_acs"] = []          # (utm_xy, value) candidates inside the parcel
    geoms = [p["poly"] for p in parcels]
    if not geoms:
        return parcels
    tree = STRtree(geoms)
    for s in C.GRID_SHEETS:
        path = os.path.join(C.WORK_DIR, f"{s}.labels.json")
        if not os.path.exists(path):
            continue
        to_utm, _ = GR.sheet_to_utm_fn(fit, s)
        for tk in json.load(open(path)).get("tokens", []):
            if tk["kind"] not in ("acreage", "lot"):
                continue
            xy = to_utm([tk["x"]], [tk["y"]])[0]
            pt = Point(xy)
            for j in tree.query(pt):
                j = int(j)
                if parcels[j]["sheet"] == s and geoms[j].contains(pt):
                    (parcels[j]["_lots"] if tk["kind"] == "lot" else parcels[j]["_acs"]).append(
                        (np.asarray(xy, float), tk["val"]))
                    break
    for p in parcels:
        ctr = np.asarray(p["poly"].representative_point().coords[0])
        if p["_lots"]:
            xy, val = min(p["_lots"], key=lambda c: np.hypot(*(c[0] - ctr)))
            p["lot_id"] = val; anchor = xy
        else:
            anchor = ctr
        if p["_acs"]:
            # the per-lot acreage is printed beside the lot id; the cross-sheet "Total of
            # ... = N AC" roll-up sits farther off -> take the acreage nearest the lot id.
            _, val = min(p["_acs"], key=lambda c: np.hypot(*(c[0] - anchor)))
            p["acreage_label"] = float(val)
        del p["_lots"]; del p["_acs"]
    return parcels


def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    if not poly_geo.is_valid:
        try:
            poly_geo = shapely.set_precision(poly_geo, 1e-7).buffer(0)
        except Exception:
            poly_geo = poly_geo.buffer(0)
        if poly_geo.geom_type == "MultiPolygon":
            poly_geo = max(poly_geo.geoms, key=lambda gg: gg.area)
    return {"type": "Feature",
            "properties": {"id": pid, "lot_id": p.get("lot_id"),
                           "acreage_label": p.get("acreage_label"),
                           "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
                           "area_acres_scale": round(p["area_acres_scale"], 3),
                           "map": p["sheet"], "edge_touch": p["edge_touch"]},
            "geometry": mapping(poly_geo)}


def main():
    fit = load_fit()
    cousub = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cousub.difference(water.buffer(0)) if not water.is_empty else cousub
    if not land.is_valid:
        land = land.buffer(0)
    print(f"phi={fit['phi_deg']:.1f}deg  inside labelled={fit['inside_labelled']}/{fit['total_labelled']}")
    print("Assembling watershed parcels + per-sheet disjoint + grid-cell clip...")
    parcels = assemble(fit, land)
    print(f"  {len(parcels)} parcels in the disjoint mosaic")
    print("Gap-filling within land (grow to close roads/seams; water excluded)...")
    parcels = fill_gaps(parcels, land)
    print(f"  {len(parcels)} parcels after gap-fill")
    print("Snapping neighbours to abut (grow over hairline + smallest-first; clip to land)...")
    parcels = resolve_overlaps(parcels, grow=0.6 * FILL_RES_M, bound=land)
    print(f"  {len(parcels)} parcels after overlap resolution")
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
        by_sheet.setdefault(f["properties"]["map"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    json.dump({"n_parcels": len(parcels), "n_with_acreage": nac, "n_with_lot": nlot},
              open(os.path.join(C.GEOREF_DIR, "placed.json"), "w"), indent=1)
    print(f"Wrote output/temple/parcels.geojsonl ({len(feats)}) + {len(by_sheet)} per-sheet files")


if __name__ == "__main__":
    main()
