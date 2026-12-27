"""Geo utilities: boundary IO, CRS transforms, geodesic area, GeoJSONL IO."""
from __future__ import annotations
import json
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon, LineString
from shapely.ops import transform as shp_transform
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
    """Snap to 7 dp and ensure valid geometry in WGS84."""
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


def load_neighbors_utm() -> dict[str, Polygon]:
    fc = json.load(open(C.NEIGHBORS_GEO))
    out = {}
    for ft in fc["features"]:
        name = ft["properties"]["name"]
        out[name] = to_utm(shape(ft["geometry"]))
    return out


def load_osm_roads_utm() -> list[tuple[str, str, LineString]]:
    data = json.load(open(C.OSM_JSON))
    out = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if "highway" not in tags or "geometry" not in el:
            continue
        coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
        if len(coords) < 2:
            continue
        ls = to_utm(LineString(coords))
        out.append((tags.get("name", ""), tags.get("highway", ""), ls))
    return out


def load_osm_waterways_utm() -> list[tuple[str, str, LineString]]:
    data = json.load(open(C.OSM_JSON))
    out = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if "waterway" not in tags or "geometry" not in el:
            continue
        coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
        if len(coords) < 2:
            continue
        ls = to_utm(LineString(coords))
        out.append((tags.get("name", ""), tags.get("waterway", ""), ls))
    return out


def load_tiger_water_utm() -> list[tuple[str, Polygon]]:
    fc = json.load(open(C.TIGER_WATER_GEO))
    out = []
    for ft in fc["features"]:
        name = ft["properties"].get("NAME") or ""
        g = to_utm(shape(ft["geometry"]))
        out.append((name, g))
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
