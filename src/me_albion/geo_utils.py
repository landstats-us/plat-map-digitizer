"""Geodesic, CRS, and GeoJSONL utilities for Albion, ME."""
from __future__ import annotations
import json
import math
import os
from pyproj import Geod, Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_transform
from shapely import set_precision
import config as C

GEOD = Geod(ellps="WGS84")
_TO_WORK = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
_TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True).transform
SQM_PER_ACRE = 4046.8564224


def to_work(geom):
    return shp_transform(_TO_WORK, geom)


def to_geo(geom):
    return shp_transform(_TO_GEO, geom)


def geodesic_area_m2(geom) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    a, _ = GEOD.geometry_area_perimeter(geom)
    return abs(a)


def geodesic_area_acres(geom) -> float:
    return geodesic_area_m2(geom) / SQM_PER_ACRE


def compactness(geom) -> float:
    """Polsby-Popper compactness in work CRS (4*pi*A / P^2)."""
    if geom is None or geom.is_empty or geom.area <= 0:
        return 0.0
    p = geom.length
    if p <= 0:
        return 0.0
    return 4.0 * math.pi * geom.area / (p * p)


def _round_coords(obj):
    if isinstance(obj, (list, tuple)):
        if len(obj) >= 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
            return [round(float(obj[0]), 7), round(float(obj[1]), 7)]
        return [_round_coords(x) for x in obj]
    return obj


def round_geom_7dp(geom):
    from shapely.geometry import shape, mapping
    g = set_precision(geom, grid_size=1e-7)
    if g.is_empty:
        return g
    return shape({"type": g.geom_type, "coordinates": _round_coords(mapping(g)["coordinates"])})


def load_geojson_geom(path: str):
    with open(path) as f:
        d = json.load(f)
    if d.get("type") == "FeatureCollection":
        return shape(d["features"][0]["geometry"])
    if d.get("type") == "Feature":
        return shape(d["geometry"])
    return shape(d)


def load_cousub_geo():
    return load_geojson_geom(C.COUSUB_GEO)


def read_geojsonl(path: str) -> list[dict]:
    feats = []
    if not os.path.exists(path):
        return feats
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats


def write_geojsonl(path: str, feats: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ft in feats:
            f.write(json.dumps(ft) + "\n")


def feature(geom, props: dict) -> dict:
    return {"type": "Feature", "properties": props, "geometry": mapping(geom)}
