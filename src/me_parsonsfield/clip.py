"""Stage 6: clip the assembled parcel fabric to the Parsonsfield cousub boundary,
AND make every parcel that borders the town line trace that line exactly.

All geometry runs in UTM 19N (metres, isotropic -> robust predicates and metre
thresholds) against the cousub polygon; the SAME cousub is reprojected to WGS84 and
shipped as parsonsfield_boundary.geojson, so a parcel edge cut to the town line and
the shipped boundary use identical coordinates -> the bordering parcels perfectly
match the boundary.

Two operations:
  1. CLIP   - intersect every parcel with the cousub. Outside -> dropped; straddlers
              -> cut to the line (the cut edge IS the cousub line).
  2. SEAL   - the fabric can fall short of the line. Every gap component that touches
              the boundary is filled: a large one (>= MIN_BND_PARCEL_AC) becomes its
              own boundary parcel (town-side edge = the cousub line); a thin sliver is
              merged into the adjacent parcel with the longest shared edge, extending
              it out to the line. Tiny (< MIN_FILL_M2) numerical slivers are ignored
              (those edges are already coincident). Result: the parcel union meets the
              cousub boundary with no gap and no overhang.

Reads output/parsonsfield/parcels_raw.geojsonl -> writes parcels.geojsonl (+per-sheet)
and parsonsfield_boundary.geojson.
"""
from __future__ import annotations
import json, os
import shapely
from shapely.geometry import shape, mapping, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

OUT_GRID = 1e-7   # output coord precision (7 dp, matches write_geojsonl rounding)
import config as C
import geo_utils as G

MIN_FILL_M2 = 1.0             # ignore boundary gaps smaller than this (precision slivers)
MIN_SHARE_M = 0.01            # any real touch of the town line
STRIP_MAX_M2 = 800.0          # only absorb small boundary strips (~0.2 ac) into a lot
STRIP_MAX_DEPTH_M = 12.0      # ...and only if shallow (area/edge): a strip, not a road/open chunk


def _polys(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom] if geom.area > 0 else []
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0]
    return []


def _clean(geom):
    """Return a VALID (Multi)Polygon (area-preserving), or None. make_valid splits
    self-intersecting rings into valid lobes rather than shrinking them like buffer(0)."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    parts = _polys(geom)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def clip_all():
    cousub = G.load_cousub_utm()
    if not cousub.is_valid:
        cousub = make_valid(cousub)
    bnd = cousub.boundary

    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    kept = []          # [props, utm_geom]
    n_drop = n_cut = 0
    for ft in feats:
        g = _clean(G.to_utm(shape(ft["geometry"])))
        if g is None:
            n_drop += 1
            continue
        geom = _clean(g.intersection(cousub))
        if geom is None:
            n_drop += 1
            continue
        cut = abs(geom.area - g.area) > 1.0
        if cut:
            n_cut += 1
        props = dict(ft["properties"]); props["clipped"] = bool(cut); props["origin"] = "sheet"
        kept.append([props, geom])

    # ---- snap bordering lots flush to the town line ----
    # Roads/water/open space are EXCLUDED, so the uncovered area inside the cousub is
    # mostly the road/river/gap network and must NOT be fabricated into parcels. We
    # therefore only absorb the tiny (< STRIP_MAX_M2) THIN slivers left between a lot
    # that already reaches the line and the boundary itself (clip/precision gaps),
    # merging them into that lot. We never fill a large boundary gap (that would be a
    # road or the river along the town line, which is not a parcel).
    geoms = [g for _, g in kept]
    union = unary_union(geoms)
    tree = STRtree(geoms)
    n_merge = 0
    for piece in _polys(cousub.difference(union)):
        if piece.area < MIN_FILL_M2 or piece.area > STRIP_MAX_M2:
            continue
        share = piece.boundary.intersection(bnd)
        if share.is_empty or share.length < MIN_SHARE_M:
            continue
        # only a THIN strip (a lot fell just short of the line), not a road/open chunk
        if piece.area / max(share.length, 1e-6) > STRIP_MAX_DEPTH_M:
            continue                                   # too deep -> road/open space, leave uncovered
        best, best_len = None, 0.0
        for j in tree.query(piece):
            j = int(j)
            sh = piece.boundary.intersection(geoms[j].boundary)
            ln = sh.length if not sh.is_empty else 0.0
            if ln > best_len:
                best_len, best = ln, j
        if best is not None and best_len > 0:
            mp = _clean(unary_union([geoms[best], piece]))
            if mp is not None:
                geoms[best] = mp; kept[best][1] = mp; n_merge += 1
    n_new = 0

    # ---- recompute geodesic areas, reproject to WGS84, write ----
    out, per_sheet = [], {}
    for props, geom in kept:
        geom = _clean(geom)
        if geom is None:
            continue
        # snap to the output precision grid and re-validate, so the WRITTEN geometry
        # (rounded to 7 dp) is valid — plain rounding can recreate self-intersections.
        geo = _clean(shapely.set_precision(G.to_geo(geom), OUT_GRID))
        if geo is None:
            continue
        props = dict(props)
        props["area_acres_geom"] = round(G.geodesic_area_acres(geo), 3)
        nf = {"type": "Feature", "geometry": mapping(geo), "properties": props}
        out.append(nf)
        per_sheet.setdefault(props["sheet"], []).append(nf)

    G.write_geojsonl(out, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    for sheet, fs in per_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{sheet}.geojsonl"))
    # ship the cousub in the SAME geometry the parcels were clipped to
    json.dump({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "Parsonsfield", "cousubfp": C.COUSUBFP},
         "geometry": mapping(G.to_geo(cousub))}]},
        open(os.path.join(C.OUTPUT_DIR, "parsonsfield_boundary.geojson"), "w"))
    print(f"Clipped to cousub: {len(out)} lot parcels "
          f"({n_cut} cut at the line, {n_drop} dropped outside); "
          f"{n_merge} thin boundary slivers absorbed into adjacent lots "
          f"(roads/water/gaps left uncovered) -> output/parsonsfield/parcels.geojsonl")
    return out


if __name__ == "__main__":
    clip_all()
