"""Geometry and PostGIS helpers for Wellington, ME."""
from __future__ import annotations

import json
import os

from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import transform, unary_union

import config as C

WGS_TO_UTM = Transformer.from_crs("EPSG:4326", C.UTM_EPSG, always_xy=True)
UTM_TO_WGS = Transformer.from_crs(C.UTM_EPSG, "EPSG:4326", always_xy=True)
GEOD = Geod(ellps="WGS84")


def load_cousub_geo(crs: str = "EPSG:4326"):
    with open(C.COUSUB_GEO) as f:
        gj = json.load(f)
    if gj.get("type") == "FeatureCollection":
        g = unary_union([shape(ft["geometry"]) for ft in gj["features"]])
    elif gj.get("type") == "Feature":
        g = shape(gj["geometry"])
    else:
        g = shape(gj)
    if not g.is_valid:
        g = g.buffer(0)
    if crs != "EPSG:4326":
        tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        g = transform(tf.transform, g)
    return g


def geodesic_acres(geom_wgs84) -> float:
    area, _ = GEOD.geometry_area_perimeter(geom_wgs84)
    return abs(area) / C.SQ_M_PER_ACRE


def to_multipolygon(g) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    if isinstance(g, Polygon):
        return MultiPolygon([g]) if g.area > 0 else None
    if isinstance(g, MultiPolygon):
        polys = [p for p in g.geoms if p.area > 0]
        return MultiPolygon(polys) if polys else None
    if hasattr(g, "geoms"):
        polys = []
        for sub in g.geoms:
            if isinstance(sub, Polygon) and sub.area > 0:
                polys.append(sub)
            elif isinstance(sub, MultiPolygon):
                polys.extend([p for p in sub.geoms if p.area > 0])
        return MultiPolygon(polys) if polys else None
    return None


def drop_sliver_holes(g, min_area_m2: float = 50.0, min_compact: float = 0.08):
    """Drop tiny or ultra-thin interior sliver holes from a UTM Polygon/MultiPolygon."""
    mp = to_multipolygon(g)
    if mp is None:
        return None
    kept_polys = []
    dropped = 0
    for p in mp.geoms:
        kept_holes = []
        for ring in p.interiors:
            hp = Polygon(ring)
            a = hp.area
            per = hp.length
            comp = (4.0 * 3.141592653589793 * a / (per * per)) if per > 0 else 0.0
            if a < min_area_m2 or (a < 250.0 and comp < min_compact):
                dropped += 1
            else:
                kept_holes.append(ring)
        kept_polys.append(Polygon(p.exterior, kept_holes))
    return to_multipolygon(MultiPolygon(kept_polys)), dropped


def round_coords_wgs84(geom, digits: int = 7):
    def _rnd(x, y, z=None):
        if z is None:
            return (round(x, digits), round(y, digits))
        return (round(x, digits), round(y, digits), round(z, digits))

    return transform(_rnd, geom)


def pg_connect():
    import psycopg2

    return psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
