"""Shared geometry, mosaic transform, and IO helpers for the Montville, ME raster digitizer."""
from __future__ import annotations
import json
import os
from typing import Iterable
import numpy as np
from pyproj import Geod, Transformer
from shapely import set_precision
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform, unary_union
from shapely.validation import make_valid
import config as C

GEOD = Geod(ellps="GRS80")
TO_WORK = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True).transform


def to_work(geom):
    return transform(TO_WORK, geom)


def to_geo(geom):
    return transform(TO_GEO, geom)


def geodesic_area_m2(geom) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    area, _ = GEOD.geometry_area_perimeter(geom)
    return abs(float(area))


def geodesic_acres(geom) -> float:
    return geodesic_area_m2(geom) / 4046.8564224


def load_mosaic_transform() -> dict:
    return json.load(open(C.MOSAIC_TRANSFORM_JSON))


def rect_px_to_mosaic(sheet: str, x: float, y: float, tf: dict | None = None) -> tuple[float, float]:
    """Map rectified neatline pixel (x in [0,W], y in [0,H] top-down) -> local mosaic (East, North) units.

    Grid convention verified against Index Plan + Maps 1, 9, 54:
      - grid_col increases N -> S (down on individual sheet: +y_px)
      - grid_row increases E -> W (left on individual sheet: -x_px)
      - So mosaic_x (East)  = (-grid_row) * W_cell + x
      -    mosaic_y (North) = (-grid_col) * H_cell + (H_cell - y)
    """
    info = C.SHEETS[sheet]
    gc, gr = info["grid_col"], info["grid_row"]
    W = tf["rect_w"] if tf else C.RECT_W
    H = tf["rect_h"] if tf else C.RECT_H
    step_x = tf.get("step_x", W) if tf else W
    step_y = tf.get("step_y", H) if tf else H
    mx = (-gr) * step_x + x
    my = (-gc) * step_y + (H - y)
    return (mx, my)


def mosaic_to_utm(mx: float, my: float, tf: dict) -> tuple[float, float]:
    """Apply 2D similarity/affine transform from mosaic coords -> EPSG:26919 (UTM 19N meters)."""
    cx = tf["utm_coef_x"]
    cy = tf["utm_coef_y"]
    return (cx[0] * mx + cx[1] * my + cx[2], cy[0] * mx + cy[1] * my + cy[2])


def rect_px_to_utm(sheet: str, x: float, y: float, tf: dict) -> tuple[float, float]:
    mx, my = rect_px_to_mosaic(sheet, x, y, tf)
    # Optional per-sheet residual shift if fitted
    sx, sy = tf.get("sheet_shifts_m", {}).get(sheet, [0.0, 0.0])
    ux, uy = mosaic_to_utm(mx, my, tf)
    return (ux + sx, uy + sy)


def clean_polygonal(geom):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        polys = [g for g in geom.geoms if g.area > 0]
        if not polys:
            return None
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    if hasattr(geom, "geoms"):
        flat = []
        for g in geom.geoms:
            if isinstance(g, Polygon) and g.area > 0:
                flat.append(g)
            elif isinstance(g, MultiPolygon):
                flat.extend(p for p in g.geoms if p.area > 0)
        if not flat:
            return None
        return flat[0] if len(flat) == 1 else MultiPolygon(flat)
    return None


def round_geo_geom(geom, nd: int = 7):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    try:
        g = set_precision(geom, 10 ** (-nd))
    except Exception:
        g = set_precision(geom, 10 ** (-nd), mode="pointwise")
    return clean_polygonal(g)


def ensure_multipolygon(geom):
    g = clean_polygonal(geom)
    if g is None:
        return None
    if isinstance(g, Polygon):
        return MultiPolygon([g])
    return g


def write_geojsonl(path: str, features: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for ft in features:
            f.write(json.dumps(ft, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_geojsonl(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_geojson_geom(path: str):
    data = json.load(open(path))
    if data.get("type") == "FeatureCollection":
        return unary_union([shape(ft["geometry"]) for ft in data["features"] if ft.get("geometry")])
    if data.get("type") == "Feature":
        return shape(data["geometry"])
    return shape(data)
