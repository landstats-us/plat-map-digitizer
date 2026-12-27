"""Shared geometry helpers for the Eagle Lake, ME parcel pipeline."""
from __future__ import annotations

import pyproj
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import transform as shp_transform

import config as C

TO_UTM = pyproj.Transformer.from_crs("EPSG:4326", C.UTM_EPSG, always_xy=True).transform
TO_WGS84 = pyproj.Transformer.from_crs(C.UTM_EPSG, "EPSG:4326", always_xy=True).transform


def to_utm(geom):
    return shp_transform(TO_UTM, geom)


def to_wgs84(geom):
    return shp_transform(TO_WGS84, geom)


def area_acres(geom_utm) -> float:
    return geom_utm.area / C.SQ_M_PER_ACRE


def to_multipolygon(g, min_part_area: float = 0.0) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if isinstance(g, Polygon):
        return MultiPolygon([g]) if g.area > min_part_area else None
    if isinstance(g, MultiPolygon):
        parts = [p for p in g.geoms if p.area > min_part_area]
        return MultiPolygon(parts) if parts else None
    if hasattr(g, "geoms"):
        parts: list[Polygon] = []
        for sub in g.geoms:
            mp = to_multipolygon(sub, min_part_area=min_part_area)
            if mp is not None:
                parts.extend(mp.geoms)
        return MultiPolygon(parts) if parts else None
    return None


def clean_geom(g, precision: float | None = 1e-7) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = shapely.make_valid(g)
    if precision is not None:
        try:
            g = shapely.set_precision(g, precision)
        except shapely.errors.GEOSException:
            g = shapely.make_valid(g.buffer(0))
    if not g.is_valid:
        g = shapely.make_valid(g).buffer(0)
    return to_multipolygon(g)


def remove_tiny_holes(mp: MultiPolygon, max_hole_m2: float = 5.0) -> tuple[MultiPolygon, int]:
    """Remove interior holes smaller than max_hole_m2 (in UTM units)."""
    removed = 0
    new_polys: list[Polygon] = []
    for p in mp.geoms:
        kept_holes = []
        for ring in p.interiors:
            if Polygon(ring).area < max_hole_m2:
                removed += 1
            else:
                kept_holes.append(ring)
        new_polys.append(Polygon(p.exterior, kept_holes))
    return MultiPolygon(new_polys), removed
