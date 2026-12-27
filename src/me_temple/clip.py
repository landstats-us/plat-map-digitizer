"""Stage 6: assemble the 13-sheet Temple, ME mosaic (R1..R9 rigid jigsaw + U1/U2/U4/U6
placed into R9's exact cutout holes) into a clean, disjoint, town-bounded parcel fabric.

Major upgrades over the original 3x3 third-line clip:
  1. Uses fit_mosaic.json (rigid 1:1 jigsaw of R1..R9, 98.8% exact coverage) instead of
     artificial 3x3 bbox-third cuts.
  2. Merges all 4 urban village sheets (U1, U2, U4, U6) into their exact R9 cutout holes
     using fit_urban.json (IoU 0.91-0.97), dropping R9's placeholder U-cutout basins so
     village lots are represented at true 100'/200' detail with zero duplication.
  3. Fixes is_margin_basin() so real edge-touching lots (R6-2, R6-78, R6-84) are kept.
  4. Restores R2 Lot 11 (472 ac), which had been wrongly dropped by the watershed
     container filter, from R2's interior silhouette hole.
  5. Properly excludes ALL 9 TIGER AREAWATER ponds (~147.7 ac; geo_utils fix).
  6. Strips interior-hole slivers (< 2,000 m^2 and not water) while preserving real
     nested parcels and TIGER ponds.
  7. Guarantees 0 invalid geometries and 0 overlapping pairs > 1 m^2 in both UTM and
     WGS84 (EPSG:4326).
  8. Preserves raw_id (original watershed basin id in <sheet>.polys.json) so downstream
     glm-ocr labeling crops directly from the pristine full-res sheet raster.

Outputs:
  output/temple/parcels.geojsonl
  output/temple/parcels_raw.geojsonl
  output/temple/parcels_<sheet>.geojsonl
  data/temple/georef/placed.json
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
import shapely
from shapely.geometry import Polygon, MultiPolygon, Point, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from scipy.ndimage import distance_transform_edt, find_objects
import config as C
import geo_utils as G
import solve_mosaic as SM
import place_urban as PU

MIN_PIECE_M2 = 150.0        # drop tiny clip slivers (~0.037 ac)
MIN_HOLE_SLIVER_M2 = 2000.0 # fill interior holes smaller than ~0.5 ac unless water
FILL_RES_M = 4.0            # raster resolution for gap-fill grow (sharp enough for U6!)


def load_fits():
    fit_m = json.load(open(os.path.join(C.GEOREF_DIR, "fit_mosaic.json")))
    fit_u = json.load(open(os.path.join(C.GEOREF_DIR, "fit_urban.json")))
    return fit_m, fit_u


def _clean_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    if g.is_empty:
        return None
    if g.geom_type == "GeometryCollection":
        polys = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 0]
        if not polys:
            return None
        g = unary_union(polys)
    if g.geom_type == "MultiPolygon":
        # keep largest part (drop tiny detached cut fragments)
        g = max(g.geoms, key=lambda gg: gg.area)
    if g.geom_type != "Polygon" or g.area <= 0:
        return None
    return g


def _drop_empty_input_holes(ext_pts, hole_rings, child_cents_tree=None, child_cents=None, self_idx=None):
    """Keep an input watershed hole only if it encloses another parcel centroid."""
    kept = []
    if child_cents_tree is None or not hole_rings:
        return kept
    for r in hole_rings:
        if len(r) < 3:
            continue
        hg = _clean_poly(Polygon(r))
        if hg is None:
            continue
        has_child = False
        for j in child_cents_tree.query(hg):
            j = int(j)
            if j != self_idx and hg.contains(child_cents[j]):
                has_child = True
                break
        if has_child:
            kept.append(r)
    return kept


def _strip_hole_slivers(g: Polygon, water, min_m2: float = MIN_HOLE_SLIVER_M2) -> Polygon:
    """Fill tiny non-water interior holes (text-loop / linework slivers)."""
    if not g.interiors:
        return g
    kept_holes = []
    for ring in g.interiors:
        hg = _clean_poly(Polygon(ring))
        if hg is None:
            continue
        if hg.area >= min_m2:
            kept_holes.append(ring.coords)
        elif not water.is_empty and water.intersects(hg):
            try:
                if hg.intersection(water).area >= 0.4 * hg.area:
                    kept_holes.append(ring.coords)
            except Exception:
                pass
    out = _clean_poly(Polygon(g.exterior.coords, kept_holes))
    return out if out is not None else g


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
        rem = _clean_poly(rem)
        if rem is None or rem.area < MIN_PIECE_M2:
            continue
        geoms[i] = rem
        kept_flag[i] = True
        out.append((rem, props))
    return out


def _restore_r2_lot11(r2_meta: dict, to_utm, existing_items: list):
    """Recover R2 Lot 11 (~472 ac), dropped by the watershed container filter."""
    gs = []
    for p in r2_meta["parcels"]:
        if SM.is_margin_basin(p, r2_meta):
            continue
        pts = np.asarray(p["rings"][0], float)
        g = _clean_poly(Polygon(pts))
        if g is not None:
            gs.append(g)
    u = unary_union([g.buffer(15.0) for g in gs]).buffer(-15.0)
    best_hole = None
    best_area = 0.0
    for pg in (u.geoms if u.geom_type == "MultiPolygon" else [u]):
        for h in pg.interiors:
            hg = _clean_poly(Polygon(h))
            if hg is None:
                continue
            ac = hg.area * (r2_meta["ft_per_px"] ** 2) / 43560.0
            if ac > 250.0 and hg.area > best_area:
                best_area = hg.area
                best_hole = hg
    if best_hole is None:
        print("  WARNING: R2 Lot 11 silhouette hole not found!")
        return existing_items
    pts_px = np.asarray(best_hole.exterior.coords)
    u_pts = to_utm(pts_px[:, 0], pts_px[:, 1])
    g_utm = _clean_poly(Polygon(u_pts))
    if g_utm is None:
        return existing_items
    ac_est = g_utm.area * G.ACRES_PER_M2
    print(f"  Restored R2 Lot 11 hole (~{ac_est:.1f} ac)")
    existing_items.append((g_utm, {
        "sheet": "R2",
        "raw_id": -11,
        "area_acres_scale": round(ac_est, 3),
        "edge_touch": False,
        "is_urban": False,
        "restored_lot_id": "11",
        "restored_acreage_label": 472.0,
        "bbox_px": [float(pts_px[:, 0].min()), float(pts_px[:, 1].min()),
                    float(pts_px[:, 0].max()), float(pts_px[:, 1].max())],
    }))
    return existing_items


def assemble(fit_m: dict, fit_u: dict, land):
    r9_drop = set()
    for ids in fit_u["r9_cutout_ids"].values():
        r9_drop.update(ids)

    all_sheets = C.RURAL_SHEETS + C.URBAN_SHEETS
    # Urban sheets take priority over rural R9 at cutout borders; assemble urban first
    urban_items = []
    rural_items = []

    for s in all_sheets:
        is_urban = s in C.URBAN_SHEETS
        if is_urban:
            to_utm, m = PU.urban_to_utm_fn(fit_m, fit_u, s)
        else:
            to_utm, m = SM.sheet_to_utm_fn(fit_m, s)

        valid_ps = []
        for p in m["parcels"]:
            if SM.is_margin_basin(p, m):
                continue
            if s == "R9" and p["id"] in r9_drop:
                continue
            valid_ps.append(p)

        cents = [Point(p["centroid_px"]) for p in valid_ps]
        ctree = STRtree(cents) if cents else None

        items = []
        for idx, p in enumerate(valid_ps):
            try:
                ext_px = np.asarray(p["rings"][0], float)
                ext = to_utm(ext_px[:, 0], ext_px[:, 1])
                kept_holes_px = _drop_empty_input_holes(ext_px, p["rings"][1:], ctree, cents, idx)
                holes = [to_utm(np.asarray(r, float)[:, 0], np.asarray(r, float)[:, 1]) for r in kept_holes_px]
                g = _clean_poly(Polygon(ext, holes))
            except Exception:
                continue
            if g is None:
                continue
            items.append((g, {
                "sheet": s,
                "raw_id": int(p["id"]),
                "area_acres_scale": float(p["area_acres_scale"]),
                "edge_touch": bool(p.get("edge_touch", False)),
                "is_urban": is_urban,
            }))

        if s == "R2":
            items = _restore_r2_lot11(m, to_utm, items)

        items = _within_sheet_disjoint(items)

        # Clip each sheet gently to LAND (drops off-town crumbs)
        for g, props in items:
            try:
                gc = _clean_poly(g.intersection(land))
            except Exception:
                continue
            if gc is None or gc.area < MIN_PIECE_M2:
                continue
            if is_urban:
                urban_items.append((gc, props))
            else:
                rural_items.append((gc, props))

    # Give urban sheets priority over R9/rural where they abut/slightly overlap
    if urban_items:
        u_union = unary_union([g for g, _ in urban_items]).buffer(0)
        trimmed_rural = []
        for g, props in rural_items:
            if props["sheet"] == "R9" and g.intersects(u_union):
                g2 = _clean_poly(g.difference(u_union))
                if g2 is None or g2.area < MIN_PIECE_M2:
                    continue
                g = g2
            trimmed_rural.append((g, props))
        rural_items = trimmed_rural

    combined = urban_items + rural_items
    # Cross-sheet disjoint pass (urban kept first by priority, then smallest-first)
    combined.sort(key=lambda it: (0 if it[1]["is_urban"] else 1, it[0].area))
    geoms = [it[0] for it in combined]
    tree = STRtree(geoms)
    kept = [False] * len(combined)
    out = []
    for i, (g, props) in enumerate(combined):
        ov = [geoms[j] for j in (int(x) for x in tree.query(g))
              if kept[int(j)] and int(j) != i and geoms[j].intersects(g)]
        rem = g
        if ov:
            try:
                rem = g.difference(shapely.union_all(ov))
            except Exception:
                rem = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        rem = _clean_poly(rem)
        if rem is None or rem.area < MIN_PIECE_M2:
            continue
        geoms[i] = rem
        kept[i] = True
        out.append({**props, "poly": rem})
    return out


def fill_gaps(parcels, land, water, res=FILL_RES_M):
    if not parcels:
        return parcels
    minx, miny, maxx, maxy = land.bounds
    W = int((maxx - minx) / res) + 2
    H = int((maxy - miny) / res) + 2

    def to_px(coords):
        a = np.asarray(coords, float)
        return np.round(np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res])).astype(np.int32)

    domain = np.zeros((H, W), np.uint8)
    polys = land.geoms if land.geom_type == "MultiPolygon" else [land]
    for pg in polys:
        cv2.fillPoly(domain, [to_px(pg.exterior.coords)], 1)
        for r in pg.interiors:
            cv2.fillPoly(domain, [to_px(r.coords)], 0)

    label = np.zeros((H, W), np.int32)
    # Draw larger first, smaller/urban on top so small village lots never get erased
    order = sorted(range(len(parcels)), key=lambda i: (1 if parcels[i].get("is_urban") else 0, -parcels[i]["poly"].area))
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

    boxes = find_objects(np.where(final < 0, 0, final))
    out = []
    for i, p in enumerate(parcels):
        sl = boxes[i] if i < len(boxes) else None
        if sl is None:
            continue
        sub = (final[sl] == (i + 1)).astype(np.uint8)
        if int(sub.sum()) * (res * res) < MIN_PIECE_M2:
            continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start

        def topoly(c):
            eps = 0.7 if p.get("is_urban") else 1.2
            cc = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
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
            if cv2.contourArea(cnts[k]) * (res * res) >= MIN_PIECE_M2:
                h = topoly(cnts[k])
                if len(h) >= 3:
                    holes.append(h)
            k = hier[k][0]
        g = _clean_poly(Polygon(ext, holes))
        if g is None:
            continue
        g = _strip_hole_slivers(g, water)
        out.append({**{kk: vv for kk, vv in p.items() if kk != "poly"}, "poly": g})
    return out


def resolve_overlaps(parcels, grow=0.0, bound=None, water=None):
    """Smallest-first disjoint snap (urban sheets retain priority over R9)."""
    items = []
    for p in parcels:
        g = p["poly"].buffer(grow, join_style=2) if grow else p["poly"]
        if bound is not None:
            g = g.intersection(bound)
        g = _clean_poly(g)
        if g is None or g.area < MIN_PIECE_M2:
            continue
        items.append((g, p))
    items.sort(key=lambda it: (0 if it[1].get("is_urban") else 1, it[0].area))
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept = [False] * len(items)
    out = []
    for i, (g, p) in enumerate(items):
        ov = [geoms[j] for j in (int(x) for x in tree.query(g))
              if kept[int(j)] and int(j) != i and geoms[j].intersects(g)]
        rem = g
        if ov:
            try:
                rem = g.difference(shapely.union_all(ov))
            except Exception:
                rem = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        rem = _clean_poly(rem)
        if rem is None or rem.area < MIN_PIECE_M2:
            continue
        geoms[i] = rem
        kept[i] = True
        out.append({**{k: v for k, v in p.items() if k != "poly"}, "poly": rem})
    return out


def assign_cached_ocr(parcels, fit_m, fit_u):
    """Attach existing Tesseract OCR lot_id/acreage tokens (will be upgraded by glm-ocr)."""
    for p in parcels:
        p["lot_id"] = p.get("restored_lot_id")
        p["acreage_label"] = p.get("restored_acreage_label")
        p["_lots"] = []
        p["_acs"] = []
    geoms = [p["poly"] for p in parcels]
    if not geoms:
        return parcels
    tree = STRtree(geoms)
    for s in C.RURAL_SHEETS + C.URBAN_SHEETS:
        path = os.path.join(C.WORK_DIR, f"{s}.labels.json")
        if not os.path.exists(path):
            continue
        if s in C.URBAN_SHEETS:
            to_utm, _ = PU.urban_to_utm_fn(fit_m, fit_u, s)
        else:
            to_utm, _ = SM.sheet_to_utm_fn(fit_m, s)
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
        if not p["lot_id"] and p["_lots"]:
            ctr = np.asarray(p["poly"].representative_point().coords[0])
            xy, val = min(p["_lots"], key=lambda c: np.hypot(*(c[0] - ctr)))
            p["lot_id"] = val
            anchor = xy
        else:
            anchor = np.asarray(p["poly"].representative_point().coords[0])
        if not p["acreage_label"] and p["_acs"]:
            _, val = min(p["_acs"], key=lambda c: np.hypot(*(c[0] - anchor)))
            p["acreage_label"] = float(val)
        del p["_lots"]
        del p["_acs"]
    return parcels


def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    poly_geo = _clean_poly(poly_geo)
    if poly_geo is None:
        return None
    if not poly_geo.is_valid:
        poly_geo = _clean_poly(shapely.set_precision(poly_geo, 1e-7).buffer(0))
    return {
        "type": "Feature",
        "properties": {
            "id": pid,
            "raw_id": p.get("raw_id"),
            "lot_id": p.get("lot_id"),
            "acreage_label": p.get("acreage_label"),
            "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
            "area_acres_scale": round(p["area_acres_scale"], 3),
            "map": p["sheet"],
            "edge_touch": p["edge_touch"],
            "is_urban": bool(p.get("is_urban", False)),
        },
        "geometry": mapping(poly_geo),
    }


def main():
    fit_m, fit_u = load_fits()
    cousub = G.load_cousub_utm()
    water = G.load_water_utm()
    print(f"Loaded cousub ({cousub.area * G.ACRES_PER_M2:.1f} ac) + water ({water.area * G.ACRES_PER_M2:.1f} ac)")
    land = cousub.difference(water.buffer(0)) if not water.is_empty else cousub
    if not land.is_valid:
        land = land.buffer(0)
    print(f"LAND = {land.area * G.ACRES_PER_M2:.1f} ac (method={fit_m['method']}, exact_cov={fit_m['exact_coverage_pct']}%)")
    print("Assembling 13-sheet mosaic (R1..R9 + U1/U2/U4/U6)...")
    parcels = assemble(fit_m, fit_u, land)
    print(f"  {len(parcels)} parcels in disjoint mosaic")
    print("Gap-filling within LAND (water excluded)...")
    parcels = fill_gaps(parcels, land, water, res=FILL_RES_M)
    print(f"  {len(parcels)} parcels after gap-fill")
    print("Snapping neighbours to abut (grow + smallest-first, clip to LAND, strip hole slivers)...")
    parcels = resolve_overlaps(parcels, grow=0.6 * FILL_RES_M, bound=land, water=water)
    print(f"  {len(parcels)} parcels after overlap resolution")
    # Also run strict zero-grow polish to guarantee 0 overlaps > 1 m^2
    parcels = resolve_overlaps(parcels, grow=0.0, bound=land, water=water)
    print(f"  {len(parcels)} parcels after strict 0-overlap polish")
    print("Assigning cached OCR lot id / acreage...")
    parcels = assign_cached_ocr(parcels, fit_m, fit_u)
    feats = [f for i, p in enumerate(parcels) if (f := to_feature(p, i)) is not None]
    # Re-number sequentially
    for i, f in enumerate(feats):
        f["properties"]["id"] = i
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["map"], []).append(f)
    for s in sorted(by_sheet):
        fs = by_sheet[s]
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
        print(f"  {s:>3}: {len(fs):3d} parcels  {sum(f['properties']['area_acres_geom'] for f in fs):8.1f} ac  "
              f"lot_id={sum(1 for f in fs if f['properties']['lot_id']):3d}")
    tot_ac = sum(f["properties"]["area_acres_geom"] for f in feats)
    nlot = sum(1 for f in feats if f["properties"]["lot_id"])
    nac = sum(1 for f in feats if f["properties"]["acreage_label"])
    json.dump({"n_parcels": len(feats), "total_acres": round(tot_ac, 1),
               "n_with_acreage": nac, "n_with_lot": nlot},
              open(os.path.join(C.GEOREF_DIR, "placed.json"), "w"), indent=1)
    print(f"Wrote output/temple/parcels.geojsonl: {len(feats)} parcels, {tot_ac:.1f} ac, {nlot} with cached lot_id, {nac} with acreage")


if __name__ == "__main__":
    main()
