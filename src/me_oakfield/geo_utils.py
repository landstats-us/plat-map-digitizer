"""Geo utilities: boundary/edge IO, CRS transforms, geodesic area, GeoJSONL IO."""
from __future__ import annotations
import json
import shapely
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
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
    """Snap to 7 dp and ensure valid MultiPolygon in WGS84."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    try:
        g = shapely.set_precision(geom, 1e-7)
    except Exception:
        g = shapely.set_precision(geom.buffer(0), 1e-7)
    if not g.is_valid:
        g = shapely.make_valid(g)
        try:
            g = shapely.set_precision(g, 1e-7)
        except Exception:
            g = shapely.make_valid(g.buffer(0))
    return to_multipolygon(g)


def to_multipolygon(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return MultiPolygon([geom]) if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if isinstance(p, Polygon) and p.area > 0]
        return MultiPolygon(polys) if polys else None
    if hasattr(geom, "geoms"):
        polys = []
        for g in geom.geoms:
            mp = to_multipolygon(g)
            if mp is not None:
                polys.extend(mp.geoms)
        return MultiPolygon(polys) if polys else None
    return None


def load_boundary_geo() -> MultiPolygon | Polygon:
    with open(C.COUSUB_GEO) as f:
        d = json.load(f)
    if d.get("type") == "FeatureCollection":
        g = shape(d["features"][0]["geometry"])
    elif d.get("type") == "Feature":
        g = shape(d["geometry"])
    else:
        g = shape(d)
    return g


def load_boundary_utm() -> Polygon | MultiPolygon:
    return to_utm(load_boundary_geo())


def load_edges_utm(kind: str | None = None):
    out = []
    with open(C.EDGES_GEO) as f:
        fc = json.load(f)
    for ft in fc.get("features", []):
        props = ft.get("properties") or {}
        if kind and props.get("kind") != kind:
            continue
        out.append((props, to_utm(shape(ft["geometry"]))))
    return out


def load_water_polys_utm():
    out = []
    with open(C.WATER_POLYS_GEO) as f:
        fc = json.load(f)
    for ft in fc.get("features", []):
        props = ft.get("properties") or {}
        out.append((props, to_utm(shape(ft["geometry"]))))
    return out


def write_geojsonl(path: str, features: list[dict]):
    with open(path, "w") as f:
        for ft in features:
            f.write(json.dumps(ft, separators=(",", ":")) + "\n")


def read_geojsonl(path: str) -> list[dict]:
    feats = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats
