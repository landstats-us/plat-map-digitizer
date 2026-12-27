"""Geo utilities: boundary/road/water IO, CRS transforms, geodesic area, GeoJSONL IO."""
from __future__ import annotations
import json
import os
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform as shp_transform, unary_union
import shapely
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

ACRES_PER_M2 = 1.0 / 4046.8564224
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


def to_utm(geom):
    return shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom)


def to_geo(geom):
    return shp_transform(lambda x, y, z=None: _to_geo.transform(x, y), geom)


def clean_wgs84(geom):
    """Snap to 7 dp and ensure valid MultiPolygon/Polygon in WGS84."""
    g = shapely.set_precision(geom, 1e-7)
    if not g.is_valid:
        g = shapely.make_valid(g)
    g = shapely.set_precision(g, 1e-7)
    if not g.is_valid:
        g = g.buffer(0)
    return g


def to_multipolygon(geom):
    """Extract only polygonal parts and wrap as MultiPolygon, or None."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return MultiPolygon([geom]) if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area > 0]
        return MultiPolygon(parts) if parts else None
    if hasattr(geom, "geoms"):
        parts = []
        for sub in geom.geoms:
            mp = to_multipolygon(sub)
            if mp is not None:
                parts.extend(mp.geoms)
        return MultiPolygon(parts) if parts else None
    return None


def load_cousub_geo() -> Polygon:
    fc = json.load(open(C.COUSUB_GEO))
    geom = shape(fc["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    return geom


def load_cousub_utm() -> Polygon:
    return to_utm(load_cousub_geo())


def load_water_features_utm():
    """Load Overture water polygons intersecting Stetson in UTM 19N."""
    if not os.path.exists(C.WATER_GEO):
        return []
    fc = json.load(open(C.WATER_GEO))
    out = []
    for ft in fc["features"]:
        g = to_utm(shape(ft["geometry"]))
        out.append((ft["properties"], g))
    return out


def load_water_utm():
    """Return unary_union of Stetson's lake/pond water polygons in UTM 19N."""
    feats = load_water_features_utm()
    if not feats:
        return None
    return unary_union([g for _, g in feats])


def load_edges_utm(kind="road"):
    """Load TIGER edges in UTM 19N. kind: 'road', 'rail', 'hydro', or 'all'."""
    fc = json.load(open(C.EDGES_GEO))
    lines = []
    for ft in fc["features"]:
        p = ft["properties"]
        if kind == "road" and p.get("roadflg") != "Y":
            continue
        if kind == "rail" and p.get("railflg") != "Y":
            continue
        if kind == "hydro" and p.get("hydroflg") != "Y":
            continue
        g = to_utm(shape(ft["geometry"]))
        lines.append((p, g))
    return lines


def load_addresses_utm():
    fc = json.load(open(C.ADDRESSES_GEO))
    out = []
    for ft in fc["features"]:
        out.append((ft["properties"], to_utm(shape(ft["geometry"]))))
    return out


def _round_coords(c, nd):
    if isinstance(c[0], (int, float)):
        return [round(c[0], nd), round(c[1], nd)]
    return [_round_coords(x, nd) for x in c]


def write_geojsonl(features, path, ndigits=7):
    with open(path, "w") as f:
        for ft in features:
            geom = ft.get("geometry")
            if geom and "coordinates" in geom:
                geom = dict(geom)
                geom["coordinates"] = _round_coords(geom["coordinates"], ndigits)
                ft = {**ft, "geometry": geom}
            f.write(json.dumps(ft, separators=(", ", ": "), ensure_ascii=False))
            f.write("\n")


def read_geojsonl(path):
    feats = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats
