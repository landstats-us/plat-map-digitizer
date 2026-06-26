"""Stage 7: clip the digitized parcel fabric to the Cornish cousub boundary, and make
the parcels that border the town line coincide with it.

All geometry runs in UTM 19N against the cousub polygon; the SAME cousub is shipped as
cornish_boundary.geojson (WGS84), so a cut edge and the boundary use identical coords.

  1. CLIP - intersect EVERY parcel with the cousub -> no parcel area outside the town;
            a straddler's outer edge becomes the cousub line itself.
  2. SNAP - the fabric can fall a little short of the line; the THIN uncovered strip
            within SNAP_D of the boundary is merged into the adjacent bordering parcel
            (extending it to the line). Large interior gaps (uncaptured open-boundary
            lots) are LEFT as honest gaps -- they are not fabricated into parcels.

The unclipped fabric is kept as parcels_raw.geojsonl; the full pre-clip area as
`area_acres_full` so area reconciliation is unaffected.
"""
from __future__ import annotations
import os
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import json
import config as C
import geo_utils as G

DROP_FRACTION = 0.12     # <12% of a parcel inside town => neighbour-town content, drop
MIN_PIECE_AC = 0.005     # drop only true clipping slivers (~218 sq ft)
SNAP_D = 250.0           # m: fill boundary gaps up to this width (extend edge parcels)


def _polys(geom):
    t = geom.geom_type
    if t == "Polygon":
        return [geom] if geom.area > 0 else []
    if t in ("MultiPolygon", "GeometryCollection"):
        return [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0]
    return []


def main():
    in_path = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    features = G.read_geojsonl(in_path)
    G.write_geojsonl(features, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    cousub = G.load_cousub_utm()
    if not cousub.is_valid:
        cousub = cousub.buffer(0)

    kept = []; dropped = clipped_n = 0
    for feat in features:
        g = G.to_utm(shape(feat["geometry"]))
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or g.area <= 0:
            dropped += 1; continue
        ip = _polys(g.intersection(cousub))
        if not ip:
            dropped += 1; continue
        inter = max(ip, key=lambda p: p.area)
        frac = inter.area / g.area
        inter_acres = G.geodesic_area_acres(G.to_geo(inter))
        if frac < DROP_FRACTION or inter_acres < MIN_PIECE_AC:
            dropped += 1; continue
        p = dict(feat["properties"]); p["area_acres_full"] = p.get("area_acres_geom")
        p["clipped"] = bool(frac < 0.999); clipped_n += int(p["clipped"])
        kept.append({"geom": inter, "props": p})

    # boundary snap: give the thin uncovered edge strip to the adjacent bordering parcel
    geoms = [k["geom"] for k in kept]
    fabric = unary_union(geoms)
    gap = cousub.difference(fabric)
    near_boundary = cousub.boundary.buffer(SNAP_D)
    snapped = 0
    if not gap.is_empty:
        tree = STRtree(geoms)
        for piece in _polys(gap):
            if piece.area < 1.0 or not piece.intersects(near_boundary):
                continue
            for sub in _polys(piece.intersection(near_boundary)):
                if sub.area < 1.0:
                    continue
                cand = [int(j) for j in tree.query(sub.buffer(SNAP_D))]
                best, best_share = None, 0.0
                for j in cand:
                    share = geoms[j].buffer(1.0).intersection(sub.buffer(1.0)).area
                    if share > best_share:
                        best_share, best = share, j
                if best is None and cand:
                    best = min(cand, key=lambda j: geoms[j].distance(sub))
                if best is None:
                    continue
                mp = _polys(unary_union([geoms[best], sub]))
                if mp:
                    geoms[best] = max(mp, key=lambda p: p.area); snapped += 1

    out = []; by_sheet = {}
    for k, gu in zip(kept, geoms):
        gp = _polys(gu.intersection(cousub))
        if not gp:
            continue
        gu = max(gp, key=lambda p: p.area)
        if not gu.is_valid:
            gu = make_valid(gu)
            gp = _polys(gu)
            if not gp:
                continue
            gu = max(gp, key=lambda p: p.area)
        geo = G.to_geo(gu)
        p = dict(k["props"]); p["area_acres_geom"] = round(G.geodesic_area_acres(geo), 3)
        nf = {"type": "Feature", "geometry": mapping(geo), "properties": p}
        out.append(nf); by_sheet.setdefault(p["sheet"], []).append(nf)

    G.write_geojsonl(out, in_path)
    for sheet, feats in by_sheet.items():
        G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, f"parcels_{sheet}.geojsonl"))
    json.dump({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "Cornish", "cousubfp": C.COUSUBFP},
         "geometry": mapping(G.to_geo(cousub))}]},
        open(os.path.join(C.OUTPUT_DIR, "cornish_boundary.geojson"), "w"))
    print(f"clip to cousub: kept {len(out)}  clipped {clipped_n}  dropped {dropped} "
          f"(neighbour-town/spillover)  boundary-snapped {snapped}")
    return len(out)


if __name__ == "__main__":
    main()
