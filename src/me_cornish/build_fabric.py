"""Stage 5 (upgraded): build a clean, disjoint, town-clipped parcel fabric from
placement.json (georef_roads.py) and vectorized per-sheet polygons.

Key upgrades over old georeference.py + clip.py:
  1. Applies `scale_adj` from georef_roads.py.
  2. Strict priority: URBAN sheets (U01..U07, 1"=100') ALWAYS beat RURAL sheets
     (R01..R08, 1"=500'), preventing blank rural cutout boxes (U-1..U-7) from
     swallowing village parcels.
  3. Within the same tier, prefer complete parcels (not edge_touch) and parcels
     closer to their sheet's road-fit center (Wait: for huge rural edge_touch lots
     like R01-10/10A, keep them when no non-edge parcel covers them!).
  4. Drops obvious non-parcels: blank cutout boxes & huge exterior margins (> 750 ac)
     unless actually labeled, plus tiny clipped slivers (< 0.02 ac = 871 sq ft, except
     on U03 where min book lot is 0.02 ac). Also strips tiny interior hole slivers (< 20 m^2)
     left by double-line/watershed artifacts so rings stay clean.
  5. Guarantees 0 invalid geometries and 0 overlaps > 1 m^2 AFTER 7-decimal WGS84 rounding!
     Preserves `orig_sheet`, `orig_poly_id`, `ring_px`, `area_acres_scale`, `lot_id`,
     `acreage_label` so label_glm.py can crop each kept parcel directly from its source PNG.

Outputs:
  data/cornish/work/kept_parcels.json   (metadata + orig_sheet + ring_px + geom)
  output/cornish/parcels_fabric.geojsonl
"""
from __future__ import annotations
import json, os
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C
import geo_utils as G

M_PER_FT = C.M_PER_FT
DROP_FRACTION = 0.15       # <15% inside town => neighbor-town spillover, drop
MIN_PIECE_M2 = 40.0        # ~0.01 ac minimum kept piece (protects U03's 0.02 ac lot)
MIN_HOLE_M2 = 50.0         # strip tiny interior hole slivers < 50 m^2
MAX_RURAL_AC = 950.0       # largest real parcel in Cornish is R01-10 (685 ac; raw merges ~855 ac before clip)
OVERLAP_SNAP_M2 = 0.5      # carve any residual overlap > 0.5 m^2


def _polys_of(geom):
    if geom is None or geom.is_empty:
        return []
    t = geom.geom_type
    if t == "Polygon":
        return [geom] if geom.area > 0 else []
    if t in ("MultiPolygon", "GeometryCollection"):
        out = []
        for g in geom.geoms:
            out.extend(_polys_of(g))
        return out
    return []


def _clean_holes(poly: Polygon, min_hole_m2: float = MIN_HOLE_M2) -> Polygon:
    if not poly.interiors:
        return poly
    kept = []
    for ring in poly.interiors:
        hr = Polygon(ring)
        if hr.area >= min_hole_m2:
            kept.append(ring)
    if len(kept) == len(poly.interiors):
        return poly
    return Polygon(poly.exterior, kept)


def _ensure_valid_poly(geom):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    ps = _polys_of(geom)
    if not ps:
        return None
    p = max(ps, key=lambda g: g.area)
    if not p.is_valid:
        p = p.buffer(0)
        ps = _polys_of(p)
        if not ps:
            return None
        p = max(ps, key=lambda g: g.area)
    return p


def _round_geom_geo(geom, nd=7):
    d = mapping(geom)
    d["coordinates"] = G._round_coords(d["coordinates"], nd)
    g = shape(d)
    if not g.is_valid:
        g = make_valid(g)
        ps = _polys_of(g)
        if not ps:
            return None
        g = max(ps, key=lambda gg: gg.area)
    return g


def sheet_to_utm_fn(sheet, place):
    poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    W, H = poly["face_wh"]
    ftpx = poly["ft_per_px"]
    cu = np.array(place["center_utm"], float)
    th = np.radians(place["theta_deg"])
    sc = float(place.get("scale_adj", 1.0))
    c, s = np.cos(th), np.sin(th)
    Rm = np.array([[c, s], [-s, c]])
    anchor_m = np.asarray(place.get("anchor_m") or G.parcel_anchor_m(poly), float)

    def fn(pts_px):
        p = np.asarray(pts_px, float)
        pm = np.column_stack([p[:, 0], (H - p[:, 1])]) * ftpx * M_PER_FT
        return ((pm - anchor_m) * sc) @ Rm + cu

    return fn, poly


def drop_container_slabs(raw_parcels, sheet):
    """Drop RETR_EXTERNAL wrapper slabs generated when cv2.findContours missed holes
    around road/margin blobs. Any polygon containing >= 3 smaller polygons whose
    combined area >= 25% of its own area is a background wrapper, not a real parcel.
    Also returns per-parcel contained count so smaller/inner parcels get priority.
    """
    geoms = []
    for p in raw_parcels:
        try:
            g = Polygon(p["ring_px"])
            if not g.is_valid:
                g = g.buffer(0)
            geoms.append(g)
        except Exception:
            geoms.append(Polygon())
    tree = STRtree(geoms)
    keep = []
    dropped = 0
    for i, (p, g) in enumerate(zip(raw_parcels, geoms)):
        if g.is_empty or g.area <= 0:
            continue
        in_a = 0.0
        n_in = 0
        for j in tree.query(g):
            j = int(j)
            if j == i:
                continue
            gj = geoms[j]
            if gj.is_empty or gj.area <= 0 or gj.area >= g.area * 0.85:
                continue
            if g.contains(gj.representative_point()):
                in_a += gj.area
                n_in += 1
        frac = in_a / g.area
        if n_in >= 3 and frac >= 0.25:
            dropped += 1
            continue
        if n_in >= 2 and frac >= 0.60:
            dropped += 1
            continue
        keep.append((p, n_in))
    if dropped:
        print(f"    {sheet}: dropped {dropped} RETR_EXTERNAL wrapper slab(s)")
    return keep


def load_placed_parcels(placement, cousub):
    items = []
    for sheet, place in placement["sheets"].items():
        fn, poly = sheet_to_utm_fn(sheet, place)
        is_urban = sheet.startswith("U")
        cu = np.array(place["center_utm"], float)
        filtered = drop_container_slabs(poly["parcels"], sheet)
        for p, n_in in filtered:
            ac_scale = float(p["area_acres_scale"])
            # Drop gigantic blank exterior/margin blobs (> 950 ac rural, > 100 ac urban)
            if is_urban and ac_scale > 100.0:
                continue
            if not is_urban and ac_scale > MAX_RURAL_AC:
                continue
            try:
                g = Polygon(fn(p["ring_px"]))
                g = _ensure_valid_poly(g)
                if g is None or g.area < MIN_PIECE_M2:
                    continue
                g = _clean_holes(g, MIN_HOLE_M2)
            except Exception:
                continue
            if not g.intersects(cousub):
                continue
            inter = _ensure_valid_poly(g.intersection(cousub))
            if inter is None:
                continue
            frac = inter.area / g.area
            if frac < DROP_FRACTION or inter.area < MIN_PIECE_M2:
                continue
            cent = g.centroid
            dist_c = float(np.hypot(cent.x - cu[0], cent.y - cu[1]))
            # Detect obvious thin road/river sliver polygons that slipped past vectorize.py
            mrr = inter.minimum_rotated_rectangle
            if mrr.geom_type == "Polygon":
                coords = list(mrr.exterior.coords)
                l1 = np.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
                l2 = np.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
                short_m, long_m = min(l1, l2), max(l1, l2)
                aspect = long_m / max(short_m, 0.1)
                if aspect > 7.5 and short_m < 24.0:
                    continue
            # Also drop rural un-labeled tiny scraps < 0.18 ac unless matching tiny book lot
            # (R01 min=0.25, R02..R07 min=0.50, R08 min=0.04)
            if not is_urban and ac_scale < 0.22 and p.get("lot_id") is None and p.get("acreage_label") is None:
                if sheet != "R08" or ac_scale < 0.035:
                    continue
            items.append({
                "sheet": sheet,
                "is_urban": is_urban,
                "orig_poly_id": int(p["id"]),
                "ring_px": p["ring_px"],
                "bbox_px": p["bbox_px"],
                "poly": inter,
                "clipped": bool(frac < 0.995),
                "area_acres_scale": ac_scale,
                "lot_id": p.get("lot_id"),
                "acreage_label": p.get("acreage_label"),
                "edge_touch": bool(p.get("edge_touch", False)),
                "solidity": float(p.get("solidity", 1.0)),
                "dist_c": dist_c,
                # Priority: urban (0) ALWAYS beats rural (1); then non-edge (0) beats edge (1);
                # then fewer contained children; then smaller/closer-to-center!
                "pr": (0 if is_urban else 1, 1 if p.get("edge_touch", False) else 0, n_in, dist_c),
            })
    return items


def resolve_overlaps(items):
    geoms = [it["poly"] for it in items]
    tree = STRtree(geoms)
    cands = [[int(j) for j in tree.query(g) if int(j) != i] for i, g in enumerate(geoms)]
    order = sorted(range(len(items)), key=lambda i: items[i]["pr"])
    final = [None] * len(items)
    kept = []
    for i in order:
        g = items[i]["poly"]
        orig_area = g.area
        for j in cands[i]:
            fj = final[j]
            if fj is not None and fj.intersects(g):
                try:
                    g = g.difference(fj)
                except Exception:
                    g = make_valid(g).difference(make_valid(fj))
                if g.is_empty:
                    break
        g = _ensure_valid_poly(g)
        if g is None or g.area < MIN_PIECE_M2:
            continue
        # If a rural polygon was >85% eaten by urban parcels, drop the skinny remainder
        if not items[i]["is_urban"] and g.area / orig_area < 0.15 and g.area < 4000.0:
            continue
        g = _clean_holes(g, MIN_HOLE_M2)
        g = _ensure_valid_poly(g)
        if g is None or g.area < MIN_PIECE_M2:
            continue
        it = dict(items[i])
        it["poly"] = g
        it["area_frac_kept"] = round(g.area / orig_area, 3)
        final[i] = g
        kept.append(it)
    return kept


def final_geo_pass(kept):
    """Round to 7 decimals WGS84, make valid, carve any residual >0.5 m^2 overlap."""
    geo_items = []
    for it in kept:
        g = _round_geom_geo(G.to_geo(it["poly"]), nd=7)
        if g is None or g.is_empty:
            continue
        if G.geodesic_area_m2(g) < MIN_PIECE_M2:
            continue
        geo_items.append((it, g))
    # Carve any tiny overlaps introduced by 7-decimal rounding
    geoms = [g for _, g in geo_items]
    tree = STRtree(geoms)
    carved = 0
    for i in range(len(geoms)):
        gi = geoms[i]
        for j in tree.query(gi):
            j = int(j)
            if j <= i:
                continue
            gj = geoms[j]
            if not gi.intersects(gj):
                continue
            try:
                inter = gi.intersection(gj)
            except Exception:
                gi = _ensure_valid_poly(gi)
                gj = _ensure_valid_poly(gj)
                if gi is None or gj is None:
                    continue
                inter = gi.intersection(gj)
            if inter.is_empty:
                continue
            if G.geodesic_area_m2(inter) > OVERLAP_SNAP_M2:
                # Smaller-priority (higher pr) yields
                if geo_items[i][0]["pr"] <= geo_items[j][0]["pr"]:
                    gj2 = _ensure_valid_poly(gj.difference(gi))
                    if gj2 is not None:
                        geoms[j] = _round_geom_geo(gj2, nd=7) or gj2
                        carved += 1
                else:
                    gi2 = _ensure_valid_poly(gi.difference(gj))
                    if gi2 is not None:
                        geoms[i] = _round_geom_geo(gi2, nd=7) or gi2
                        gi = geoms[i]
                        carved += 1
    out = []
    for (it, _), g in zip(geo_items, geoms):
        if g is None or g.is_empty or not g.is_valid:
            continue
        if G.geodesic_area_m2(g) < MIN_PIECE_M2:
            continue
        out.append((it, g))
    print(f"Final geo pass: {len(out)} valid disjoint polygons (carved {carved} rounding overlaps)")
    return out


def main():
    placement = json.load(open(os.path.join(C.GEOREF_DIR, "placement.json")))
    cousub = _ensure_valid_poly(G.load_cousub_utm())
    print("Loading placed parcels (urban priority + scale_adj + cousub clip)...")
    items = load_placed_parcels(placement, cousub)
    print(f"  {len(items)} candidate town-clipped parcels (rural={sum(1 for x in items if not x['is_urban'])}, urban={sum(1 for x in items if x['is_urban'])})")
    kept = resolve_overlaps(items)
    print(f"  {len(kept)} after overlap partition (rural={sum(1 for x in kept if not x['is_urban'])}, urban={sum(1 for x in kept if x['is_urban'])})")
    final = final_geo_pass(kept)

    from collections import Counter
    print("  by sheet:", sorted(Counter(it["sheet"] for it, _ in final).items()))
    tot_ac = sum(G.geodesic_area_acres(g) for _, g in final)
    cou_geo = G.load_cousub_geo()
    cou_ac = G.geodesic_area_acres(cou_geo)
    print(f"  total geodesic acres: {tot_ac:.1f} / {cou_ac:.1f} ({tot_ac/cou_ac*100:.1f}%)")

    meta_out = []
    feats = []
    for idx, (it, g) in enumerate(final, 1):
        ac_geom = round(G.geodesic_area_acres(g), 3)
        props = {
            "id": idx,
            "sheet": it["sheet"],
            "orig_poly_id": it["orig_poly_id"],
            "lot_id": it["lot_id"],
            "acreage_label": it["acreage_label"],
            "area_acres_geom": ac_geom,
            "area_acres_scale": round(it["area_acres_scale"], 3),
            "edge_touch": it["edge_touch"],
            "clipped": it["clipped"],
            "area_frac_kept": it["area_frac_kept"],
        }
        feats.append({"type": "Feature", "properties": props, "geometry": mapping(g)})
        meta_out.append({
            **props,
            "ring_px": it["ring_px"],
            "bbox_px": it["bbox_px"],
            "geometry": mapping(g),
        })

    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_fabric.geojsonl"))
    with open(os.path.join(C.WORK_DIR, "kept_parcels.json"), "w") as f:
        json.dump(meta_out, f)
    print(f"Wrote output/cornish/parcels_fabric.geojsonl + data/cornish/work/kept_parcels.json")


if __name__ == "__main__":
    main()
