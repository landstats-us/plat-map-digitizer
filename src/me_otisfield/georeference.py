"""Stage 6: place every sheet's watershed parcels into world coordinates, partition
the town into one non-overlapping, seamless, town-bounded mosaic, and emit WGS84
GeoJSONL.

Placement: a parcel pixel p on sheet S maps to UTM by
    utm = center_S + R * ((p - neatline_centre_S) flipped-to-yup) * (ft_per_px_S * 0.3048)
with center_S the sheet's ground centre (index.SHEET_CENTERS_FRAC -> cousub bbox),
R the compilation->UTM rotation (config.CONTENT_ROT_DEG; the index is north-up but
the detail sheets are drawn on the ~46deg-tilted 1969 compilation), and the per-sheet
ground scale from calibrate.py (rural 1in=500ft, urban 1in=100ft, U21 200ft).

Disjoint, seamless, urban-over-rural fabric:
  * each sheet is clipped to an EXCLUSIVE TERRITORY:
      - URBAN sheets own their neatline footprint (the village/lakeshore enlargement),
        split among overlapping urban sheets by the Voronoi of their centres;
      - RURAL sheets own the Voronoi cell of their centre MINUS all urban footprints.
    Territories tile the LAND, so urban detail wins where it exists and rural fills the
    rest, with adjacent sheets meeting exactly along shared edges (no gaps/overlaps).
  * GAP-FILL within LAND grows the disjoint parcels (nearest-parcel over a raster) to
    close road corridors and inter-sheet seams, but never crosses into WATER.
WATER (Thompson Lake + ponds = TIGER AREAWATER, ~9.75%) is excluded throughout, so
coverage is measured against LAND (== TIGER ALAND). Areas are GEODESIC (GRS80).
Output: output/otisfield/parcels.geojsonl (+ _raw, per-sheet).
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

MIN_PIECE_M2 = 250.0
FILL_RES_M = 4.0
M_PER_FT = C.M_PER_FT


def load_index():
    idx = json.load(open(os.path.join(C.GEOREF_DIR, "index.json")))
    centers = {s: np.array(v) for s, v in idx["centers_utm"].items()}
    theta = idx["content_rot_deg"]
    th = np.radians(theta)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return idx, R, centers, theta


def _polys(sheet):
    return json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))


def neatline_center(m):
    x0, y0, x1, y1 = m["neatline_px"]
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])


def make_to_utm(sheet, R, centers):
    m = _polys(sheet)
    nc = neatline_center(m)
    Cs = centers[sheet]
    mpp = m["ft_per_px"] * M_PER_FT

    def to_utm(pts_px):
        a = np.asarray(pts_px, float).reshape(-1, 2)
        q = np.column_stack([a[:, 0] - nc[0], nc[1] - a[:, 1]])      # centered, y-up
        return (R @ (q * mpp).T).T + Cs
    return to_utm, m


def footprint(sheet, R, centers):
    """Urban sheet's neatline footprint rectangle in UTM."""
    to_utm, m = make_to_utm(sheet, R, centers)
    x0, y0, x1, y1 = m["neatline_px"]
    rect = Polygon(to_utm([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    return rect if rect.is_valid else rect.buffer(0)


# ---------- exclusive territory per sheet ----------
def _voronoi(centers_subset, clip_geom):
    names = list(centers_subset.keys())
    pts = [Point(centers_subset[n]) for n in names]
    env = clip_geom.buffer(5000).envelope
    cells = shapely.voronoi_polygons(MultiPoint([centers_subset[n] for n in names]), extend_to=env)
    cl = list(cells.geoms)
    ptree = STRtree(pts)
    out = {}
    for cell in cl:
        hit = [int(j) for j in ptree.query(cell) if cell.contains(pts[int(j)])]
        if len(hit) == 1:
            out[names[hit[0]]] = cell
    return out


def build_territories(R, centers, land):
    """Each sheet's EXCLUSIVE territory:
      * URBAN sheets own their neatline FOOTPRINT (the village/lakeshore enlargement),
        split among overlapping urban sheets by the Voronoi of their centres;
      * RURAL sheets own the VORONOI cell of their centre, intersected with LAND and
        minus the urban footprints.
    Territories partition the land -> seamless, disjoint, urban-detail-wins."""
    rural = {s: centers[s] for s in centers if s.startswith("R")}
    urban = {s: centers[s] for s in centers if s.startswith("U")}
    ufoot = {s: footprint(s, R, centers) for s in urban}
    uvor = _voronoi(urban, land) if urban else {}
    urban_terr = {}
    for s in urban:
        cell = ufoot[s]
        if s in uvor:
            cell = cell.intersection(uvor[s])
        cell = cell.intersection(land)
        if not cell.is_empty and cell.area > MIN_PIECE_M2:
            urban_terr[s] = cell
    urban_union = shapely.union_all(list(urban_terr.values())) if urban_terr else None
    rural_domain = land if urban_union is None else land.difference(urban_union)
    if not rural_domain.is_valid:
        rural_domain = rural_domain.buffer(0)
    rvor = _voronoi(rural, land)
    terr = dict(urban_terr)
    for s in rural:
        if s not in rvor:
            continue
        cell = rvor[s].intersection(rural_domain)
        if not cell.is_empty and cell.area > MIN_PIECE_M2:
            terr[s] = cell
    return terr


def _within_sheet_disjoint(items):
    items.sort(key=lambda it: it[0].area)
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept = [False] * len(items)
    out = []
    for i, (g, props) in enumerate(items):
        nbr = [int(j) for j in tree.query(g) if kept[int(j)] and int(j) != i]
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
        kept[i] = True
        out.append((rem, props))
    return out


def _place_sheet(s, R, centers, clip_geom):
    """Place one sheet's parcels in UTM, make them within-sheet disjoint, clip to
    clip_geom. Returns list of (geom, props)."""
    to_utm, m = make_to_utm(s, R, centers)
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
        items.append((g, {"sheet": s, "kind": "urban" if s.startswith("U") else "rural",
                          "area_acres_scale": p["area_acres_scale"],
                          "lot_id": p.get("lot_id"), "acreage_label": p.get("acreage_label"),
                          "edge_touch": p.get("edge_touch", False)}))
    items = _within_sheet_disjoint(items)
    out = []
    for g, props in items:
        try:
            gc = g.intersection(clip_geom)
        except Exception:
            continue
        if gc.is_empty or gc.area < MIN_PIECE_M2:
            continue
        if gc.geom_type == "MultiPolygon":
            gc = max(gc.geoms, key=lambda gg: gg.area)
        if gc.geom_type != "Polygon" or gc.area <= 0:
            continue
        out.append((gc, props))
    return out


def assemble(R, centers, terr):
    """Place each sheet's parcels, make them within-sheet disjoint, clip to the sheet's
    exclusive territory. Territories partition the land, so the union is disjoint and the
    sheets meet exactly along shared territory edges."""
    parcels = []
    for s in C.PARCEL_SHEETS:
        cell = terr.get(s)
        if cell is None or cell.is_empty:
            continue
        for g, props in _place_sheet(s, R, centers, cell):
            parcels.append({**props, "poly": g})
    return parcels


def fill_gaps(parcels, land, res=FILL_RES_M):
    """Grow disjoint parcels to fill LAND (nearest-parcel over a raster); stays disjoint
    (1 pixel -> 1 parcel) and never crosses into water (domain = land mask)."""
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


def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    if not poly_geo.is_valid:
        poly_geo = shapely.set_precision(poly_geo, 1e-7).buffer(0)
    return {"type": "Feature",
            "properties": {"id": pid, "lot_id": p.get("lot_id"),
                           "acreage_label": p.get("acreage_label"),
                           "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
                           "area_acres_scale": round(p["area_acres_scale"], 3),
                           "sheet": p["sheet"], "kind": p["kind"],
                           "edge_touch": p["edge_touch"]},
            "geometry": mapping(poly_geo)}


def main():
    idx, R, centers, theta = load_index()
    cousub = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cousub.difference(water.buffer(0)) if not water.is_empty else cousub
    if not land.is_valid:
        land = land.buffer(0)
    print(f"content_rot={theta}deg  land={land.area/1e6:.1f}km2 (cousub {cousub.area/1e6:.1f})")
    print("Building exclusive territories (urban footprints over rural Voronoi)...")
    terr = build_territories(R, centers, land)
    nU = sum(1 for s in terr if s.startswith("U")); nR = len(terr) - nU
    print(f"  {len(terr)} territories ({nR} rural + {nU} urban)")
    print("Assembling watershed parcels + within-sheet disjoint + territory clip...")
    parcels = assemble(R, centers, terr)
    print(f"  {len(parcels)} parcels in the disjoint mosaic")
    print("Gap-filling within land (grow to close roads/seams; water excluded)...")
    parcels = fill_gaps(parcels, land)
    print(f"  {len(parcels)} parcels after gap-fill")
    nlot = sum(1 for p in parcels if p.get("lot_id"))
    nac = sum(1 for p in parcels if p.get("acreage_label"))
    print(f"  {nlot} with lot id, {nac} with labeled acreage")
    feats = [to_feature(p, i) for i, p in enumerate(parcels)]
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    json.dump({"n_parcels": len(parcels), "n_territories": len(terr),
               "n_with_acreage": nac, "n_with_lot": nlot, "content_rot_deg": theta},
              open(os.path.join(C.GEOREF_DIR, "placed.json"), "w"), indent=1)
    print(f"Wrote output/otisfield/parcels.geojsonl ({len(feats)}) + {len(by_sheet)} per-sheet files")


if __name__ == "__main__":
    main()
