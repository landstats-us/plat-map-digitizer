"""Stage 6: build the georeferenced parcel fabric from the per-sheet placement.

Rasterised seamless-tiling method (Newfield lineage) -- guarantees the user's hard
requirements by construction:
  * place every sheet's vector parcels into UTM (true plot scale + global pose);
  * SHEET-VORONOI clip: each pixel is claimed by the parcel from the NEAREST sheet
    centre, so the matchline strips that adjacent sheets both draw never double-count
    (-> no cross-sheet overlap);
  * GAP-FILL: every still-empty land pixel is grown to its nearest parcel label, so
    roads / boundary-gap leaks / interior slivers are reabsorbed into the flanking
    lots (-> >=90% land coverage, roads never their own parcel);
  * URBAN OVERLAY: inside each village footprint the high-detail U (1in=100ft) parcels
    replace the coarse rural ones (U has its own Voronoi + gap-fill within the footprint);
  * clip the label grid to the cousub and remove in-town water (-> containment, no
    open-water 'parcels', edge lots run to the town line);
  * re-vectorise each label and run a first-wins planar partition so adjacent parcels
    SHARE their boundary exactly (touch perfectly, zero overlap) -- across former map
    seams too, since the fabric is one continuous raster.

Per-sheet transform: a parcel point at cropped-face pixel (x,y) -> pm = [x, Hface-y]*
ft_per_px*0.3048 (m, y-up); world = Rot(theta) @ (pm - anchor_m) + center_utm. Areas
are GEODESIC (GRS80).

Output: output/livermore/parcels.geojsonl (+ per-sheet), georef/transforms.json
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
from scipy import ndimage
import shapely
from shapely.geometry import Polygon, mapping
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C
import geo_utils as G

RES = 3.5                 # m/px for the fabric raster
PAD = 60.0                # m pad around the cousub bbox
MIN_PARCEL_M2 = 180.0     # drop fabric fragments below this (~0.045 ac)
SIMPLIFY_M = 1.5          # polygon simplify tolerance (m)
MAX_SEED_ACRES = 1000.0   # basins bigger than any real Livermore lot are off-town blank
                          # / undrawn background; don't seed them, let gap-fill
                          # redistribute their land into the real flanking lots
URBAN_FILL_DILATE_M = 28.0  # village footprint = U parcels dilated by ~a road width


def rot(td):
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def sheet_world_fn(pl):
    R = rot(pl["theta_deg"]); anchor = np.array(pl["anchor_m"]); cu = np.array(pl["center_utm"])

    def fn(ring_px, H, ftpx):
        r = np.asarray(ring_px, float)
        pm = np.column_stack([r[:, 0] * ftpx * C.M_PER_FT, (H - r[:, 1]) * ftpx * C.M_PER_FT])
        return (R @ (pm - anchor).T).T + cu
    return fn


def load_placed(placement):
    """All placed parcels as dicts with shapely Polygon + props + sheet kind."""
    parcels = []
    sheets = list(placement["sheets"].keys())
    sidx = {s: i for i, s in enumerate(sheets)}
    for s in sheets:
        pl = placement["sheets"][s]
        m = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
        H = m["face_wh"][1]; ftpx = m["ft_per_px"]
        fn = sheet_world_fn(pl)
        kind = pl.get("kind", "rural")
        for p in m["parcels"]:
            try:
                ext = fn(p["rings"][0], H, ftpx)
                holes = [fn(h, H, ftpx) for h in p["rings"][1:]]
                g = Polygon(ext, holes)
                if not g.is_valid:
                    g = g.buffer(0)
                if g.is_empty or g.geom_type != "Polygon" or g.area <= 0:
                    continue
            except Exception:
                continue
            parcels.append({"si": sidx[s], "sheet": s, "kind": kind, "poly": g,
                            "area_acres_scale": p["area_acres_scale"],
                            "lot_id": p.get("lot_id"), "acreage_label": p.get("acreage_label"),
                            "edge_touch": p.get("edge_touch", False)})
    return parcels, sheets


def _topx_fn(grid):
    gx0, gy1 = grid["gx0"], grid["gy1"]

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - gx0) / RES, (gy1 - a[:, 1]) / RES]).round().astype(np.int32)
    return topx


def _rasterize(geom, topx, val, out):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        cv2.fillPoly(out, [topx(pg.exterior.coords)], val)
        for h in pg.interiors:
            cv2.fillPoly(out, [topx(h.coords)], 0)


def _voronoi(centres, GH, GW, grid):
    """nearest-centre label grid (1..n) for the given list of (idx, center_utm)."""
    seed = np.zeros((GH, GW), np.int32)
    gx0, gy1 = grid["gx0"], grid["gy1"]
    for lab, cu in centres:
        ix = int((cu[0] - gx0) / RES); iy = int((gy1 - cu[1]) / RES)
        if 0 <= ix < GW and 0 <= iy < GH:
            seed[iy, ix] = lab
    _, (yi, xi) = ndimage.distance_transform_edt(seed == 0, return_indices=True)
    return seed[yi, xi]


def build():
    placement = json.load(open(os.path.join(C.GEOREF_DIR, "placement.json")))
    cou = G.load_cousub_utm()
    if not cou.is_valid:
        cou = cou.buffer(0)
    water = G.load_water_utm()
    b = cou.bounds
    gx0, gy0, gx1, gy1 = b[0] - PAD, b[1] - PAD, b[2] + PAD, b[3] + PAD
    GW = int((gx1 - gx0) / RES) + 1
    GH = int((gy1 - gy0) / RES) + 1
    grid = {"gx0": gx0, "gy1": gy1, "GW": GW, "GH": GH}
    topx = _topx_fn(grid)
    print(f"  grid {GW}x{GH} @ {RES} m  ({GW*GH/1e6:.1f} Mpx)")

    cou_mask = np.zeros((GH, GW), np.uint8); _rasterize(cou, topx, 1, cou_mask)
    water_mask = np.zeros((GH, GW), np.uint8)
    if not water.is_empty:
        _rasterize(water, topx, 1, water_mask)
    land_mask = (cou_mask > 0) & (water_mask == 0)

    parcels, sheets = load_placed(placement)
    kinds = {s: placement["sheets"][s].get("kind", "rural") for s in sheets}
    R_parc = [gi for gi, p in enumerate(parcels) if p["kind"] == "rural"]
    U_parc = [gi for gi, p in enumerate(parcels) if p["kind"] == "urban"]
    print(f"  {len(parcels)} placed parcels  ({len(R_parc)} rural, {len(U_parc)} urban)")

    # ---- rural fabric ----
    R_centres = [(p_si + 1, placement["sheets"][s]["center_utm"])
                 for p_si, s in enumerate(sheets) if kinds[s] == "rural"]
    vor = _voronoi(R_centres, GH, GW, grid)
    label = np.zeros((GH, GW), np.int32)
    tmp = np.zeros((GH, GW), np.uint8)
    n_skip = 0
    for gi in R_parc:
        p = parcels[gi]
        if p["area_acres_scale"] > MAX_SEED_ACRES:
            n_skip += 1; continue
        tmp[:] = 0
        _rasterize(p["poly"], topx, 1, tmp)
        sel = (tmp > 0) & (vor == p["si"] + 1) & (cou_mask > 0)
        label[sel] = gi + 1
    print(f"  skipped {n_skip} oversized background basins (> {MAX_SEED_ACRES:.0f} ac)")
    label[water_mask > 0] = 0; label[cou_mask == 0] = 0
    empty = land_mask & (label == 0)
    if empty.any():
        _, (yi, xi) = ndimage.distance_transform_edt(label == 0, return_indices=True)
        grown = label[yi, xi]; label[empty] = grown[empty]
    label[water_mask > 0] = 0; label[cou_mask == 0] = 0

    # ---- urban overlay (village footprints) ----
    if U_parc:
        U_centres = [(p_si + 1, placement["sheets"][s]["center_utm"])
                     for p_si, s in enumerate(sheets) if kinds[s] == "urban"]
        uvor = _voronoi(U_centres, GH, GW, grid)
        ulabel = np.zeros((GH, GW), np.int32)
        for gi in U_parc:
            p = parcels[gi]
            tmp[:] = 0
            _rasterize(p["poly"], topx, 1, tmp)
            sel = (tmp > 0) & (uvor == p["si"] + 1) & (cou_mask > 0)
            ulabel[sel] = gi + 1
        # village footprint = U parcels dilated then hole-filled
        d = max(1, int(round(URBAN_FILL_DILATE_M / RES)))
        foot = cv2.dilate((ulabel > 0).astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8))
        foot = ndimage.binary_fill_holes(foot).astype(np.uint8)
        foot = foot & land_mask
        # gap-fill U within the footprint
        ufill = ulabel.copy()
        need = (foot > 0) & (ufill == 0)
        if need.any() and (ufill > 0).any():
            _, (yi, xi) = ndimage.distance_transform_edt(ufill == 0, return_indices=True)
            ug = ufill[yi, xi]; ufill[need] = ug[need]
        # composite: inside footprint, U replaces R
        label[foot > 0] = 0
        label[(foot > 0) & (ufill > 0)] = ufill[(foot > 0) & (ufill > 0)]
        label[water_mask > 0] = 0; label[cou_mask == 0] = 0
        print(f"  urban overlay: footprint {int((foot>0).sum())*RES*RES/4046.86:.0f} ac")

    feats = revectorize(label, parcels, grid)
    print(f"  re-vectorised -> {len(feats)} fabric polygons")
    kept = resolve_overlaps(feats)
    print(f"  partitioned -> {len(kept)} disjoint parcels")
    kept = dissolve_slivers(kept)
    print(f"  after sliver merge -> {len(kept)} parcels")

    out = []
    for p in sorted(kept, key=lambda z: -z["poly"].area):
        g = p["poly"].intersection(cou)
        for gg in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]):
            if gg.geom_type != "Polygon" or gg.area < MIN_PARCEL_M2:
                continue
            geo = G.to_geo(gg)
            # snap to the 7-dp grid write_geojsonl will round to, then re-validate, so
            # the WRITTEN coords stay valid (rounding can otherwise re-self-intersect)
            try:
                geo = make_valid(geo) if not geo.is_valid else geo
                geo = make_valid(shapely.set_precision(geo, 1e-7))
            except Exception:
                try:
                    geo = make_valid(geo.buffer(0))
                except Exception:
                    continue
            for gp in (geo.geoms if geo.geom_type in ("MultiPolygon", "GeometryCollection") else [geo]):
                if getattr(gp, "geom_type", "") != "Polygon" or gp.is_empty or gp.area <= 0:
                    continue
                if G.geodesic_area_m2(gp) < MIN_PARCEL_M2:
                    continue
                out.append({"type": "Feature", "properties": {
                    "id": len(out), "sheet": p["sheet"], "kind": p["kind"], "lot_id": p.get("lot_id"),
                    "acreage_label": p.get("acreage_label"),
                    "area_acres_geom": round(G.geodesic_area_acres(gp), 3),
                    "area_acres_scale": round(p["area_acres_scale"], 3),
                    "edge_touch": bool(p["edge_touch"])}, "geometry": mapping(gp)})

    G.write_geojsonl(out, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(out, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in out:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    json.dump({"theta_deg": placement["theta_deg"], "res_m": RES, "n_placed": len(parcels),
               "n_rural": len(R_parc), "n_urban": len(U_parc),
               "n_fabric": len(feats), "n_parcels": len(out)},
              open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w"), indent=1)
    print(f"Wrote output/livermore/parcels.geojsonl ({len(out)} parcels)")
    return out


SLIVER_SHORT_M = 14.0     # a real lot is wider than ~14 m (~46 ft); narrower = road
SLIVER_ASPECT_SHORT_M = 25.0   # ...or aspect>8 and short<25 m -> road corridor / sliver
SLIVER_ASPECT = 8.0


def _short_aspect(poly):
    """Short side (m) and aspect of the minimum rotated rectangle."""
    try:
        mrr = poly.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        import math
        e = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(4)]
        short = min(e[0], e[1]); long = max(e[0], e[1])
        return short, (long / short if short > 0 else 999.0)
    except Exception:
        return 999.0, 1.0


def dissolve_slivers(kept):
    """Merge road-casing / boundary slivers (very narrow, or long+narrow) into the
    adjacent parcel with the longest shared boundary, so no road/sliver survives as a
    standalone parcel and the land is reabsorbed into a real lot (coverage preserved)."""
    geoms = [k["poly"] for k in kept]
    is_sliver = []
    for g in geoms:
        short, asp = _short_aspect(g)
        is_sliver.append(short < SLIVER_SHORT_M or (asp > SLIVER_ASPECT and short < SLIVER_ASPECT_SHORT_M))
    if not any(is_sliver):
        return kept
    tree = STRtree(geoms)
    alive = [True] * len(kept)
    # process slivers smallest-first; merge into best non-sliver neighbour
    order = sorted([i for i, s in enumerate(is_sliver) if s], key=lambda i: geoms[i].area)
    for i in order:
        if not alive[i]:
            continue
        g = kept[i]["poly"]
        best, best_len = None, 0.0
        for j in tree.query(g):
            j = int(j)
            if j == i or not alive[j] or is_sliver[j]:
                continue
            inter = g.boundary.intersection(kept[j]["poly"].boundary)
            ln = inter.length if not inter.is_empty else 0.0
            if ln > best_len:
                best_len, best = ln, j
        if best is None:   # no non-sliver neighbour; merge into any neighbour
            for j in tree.query(g):
                j = int(j)
                if j == i or not alive[j]:
                    continue
                ln = g.boundary.intersection(kept[j]["poly"].boundary).length
                if ln > best_len:
                    best_len, best = ln, j
        if best is None:
            continue
        try:
            u = kept[best]["poly"].union(g)
            if u.geom_type == "MultiPolygon":
                u = max(u.geoms, key=lambda z: z.area)
            kept[best]["poly"] = u
        except Exception:
            continue
        alive[i] = False
    return [k for k, a in zip(kept, alive) if a]


def revectorize(label, parcels, grid):
    gx0, gy1, GW, GH = grid["gx0"], grid["gy1"], grid["GW"], grid["GH"]
    slices = ndimage.find_objects(label)
    feats = []
    for gi, sl in enumerate(slices):
        if sl is None:
            continue
        p = parcels[gi]
        ys, xs = sl
        oy = max(ys.start - 2, 0); ox = max(xs.start - 2, 0)
        oy1 = min(ys.stop + 2, GH); ox1 = min(xs.stop + 2, GW)
        sub = (label[oy:oy1, ox:ox1] == gi + 1).astype(np.uint8)
        # grow 1px so neighbouring parcels overlap; the first-wins partition then
        # differences the overlap away -> adjacent parcels SHARE their edge exactly
        # (touch perfectly, no ~1px findContours seam-gap between them)
        sub = cv2.dilate(sub, np.ones((3, 3), np.uint8))
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        for i in range(len(cnts)):
            if hier[i][3] != -1:
                continue
            if cv2.contourArea(cnts[i]) * RES * RES < MIN_PARCEL_M2:
                continue
            ext = cnts[i].reshape(-1, 2).astype(float)
            ext_utm = np.column_stack([gx0 + (ext[:, 0] + ox) * RES, gy1 - (ext[:, 1] + oy) * RES])
            holes = []
            ch = hier[i][2]
            while ch != -1:
                if cv2.contourArea(cnts[ch]) * RES * RES > MIN_PARCEL_M2 * 0.5:
                    h = cnts[ch].reshape(-1, 2).astype(float)
                    holes.append(np.column_stack([gx0 + (h[:, 0] + ox) * RES, gy1 - (h[:, 1] + oy) * RES]))
                ch = hier[ch][0]
            try:
                g = Polygon(ext_utm, holes)
                if not g.is_valid:
                    g = g.buffer(0)
                g = g.simplify(SIMPLIFY_M)
                if g.is_empty or g.area < MIN_PARCEL_M2:
                    continue
            except Exception:
                continue
            for gg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
                if gg.area >= MIN_PARCEL_M2:
                    feats.append({**{k: p[k] for k in ("sheet", "kind", "area_acres_scale",
                                                       "lot_id", "acreage_label", "edge_touch")},
                                  "poly": gg})
    return feats


def resolve_overlaps(feats, min_area_m2=MIN_PARCEL_M2):
    """First-wins planar partition (smallest-first): subtract already-kept geometry so
    adjacent parcels share their boundary exactly (touch, no overlap)."""
    geoms = [f["poly"] for f in feats]
    tree = STRtree(geoms)
    order = sorted(range(len(feats)), key=lambda i: geoms[i].area)
    final = [None] * len(feats)
    kept = []
    for i in order:
        g = feats[i]["poly"]
        for j in tree.query(g):
            j = int(j)
            if j == i or final[j] is None:
                continue
            if final[j].intersects(g):
                try:
                    g = g.difference(final[j])
                except Exception:
                    g = g.buffer(0).difference(final[j].buffer(0))
                if g.is_empty:
                    break
        if g.is_empty:
            continue
        ps = [x for x in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g])
              if getattr(x, "geom_type", "") == "Polygon" and x.area > 0]
        if not ps:
            continue
        g = max(ps, key=lambda z: z.area)
        if g.area < min_area_m2:
            continue
        final[i] = g
        kept.append({**feats[i], "poly": g})
    return kept


def main():
    build()


if __name__ == "__main__":
    main()
