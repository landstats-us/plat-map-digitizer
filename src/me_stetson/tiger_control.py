"""TIGER reference & ground-control utilities for the Town of Stetson, ME (2301974055)."""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
from shapely.geometry import LineString, box

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

import config as C
import geo_utils as G


def _iter_lines(geom):
    if geom.is_empty:
        return
    gt = geom.geom_type
    if gt in ("LineString", "LinearRing"):
        yield geom
    elif gt in ("MultiLineString", "GeometryCollection"):
        for sg in geom.geoms:
            yield from _iter_lines(sg)


def _utm_coords_to_px(coords: np.ndarray, origin_e: float, origin_n: float, res: float) -> np.ndarray:
    cols = np.rint((coords[:, 0] - origin_e) / res - 0.5).astype(np.int32)
    rows = np.rint((origin_n - coords[:, 1]) / res - 0.5).astype(np.int32)
    return np.column_stack([cols, rows])


def _rasterize_lines(mask: np.ndarray, geoms, origin_e: float, origin_n: float, res: float, clip_box) -> int:
    count = 0
    for g in geoms:
        clipped = g.intersection(clip_box)
        if clipped.is_empty:
            continue
        for ls in _iter_lines(clipped):
            coords = np.asarray(ls.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            pts = _utm_coords_to_px(coords[:, :2], origin_e, origin_n, res)
            cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=1)
            count += 1
    return count


def build_reference_grid(resolution_m: float = 2.0, pad_m: float = 1500.0, include_rails: bool = True):
    """Rasterize Stetson's TIGER boundary + roads + rails + water shorelines onto UTM 19N grid.

    Returns:
      (origin_e, origin_n, res, dt_boundary, dt_roads, dt_water_edge, boundary_mask)
    """
    res = float(resolution_m)
    bdy = G.load_cousub_utm()
    min_e, min_n, max_e, max_n = bdy.bounds

    origin_e = float(math.floor((min_e - pad_m) / res) * res)
    origin_n = float(math.ceil((max_n + pad_m) / res) * res)
    width = int(math.ceil((max_e + pad_m - origin_e) / res))
    height = int(math.ceil((origin_n - (min_n - pad_m)) / res))
    clip_box = box(origin_e, origin_n - height * res, origin_e + width * res, origin_n)

    bdy_edge_mask = np.zeros((height, width), dtype=np.uint8)
    bdy_fill_mask = np.zeros((height, width), dtype=np.uint8)
    ext_px = _utm_coords_to_px(np.asarray(bdy.exterior.coords, dtype=np.float64)[:, :2], origin_e, origin_n, res)
    cv2.fillPoly(bdy_fill_mask, [ext_px], color=1)
    cv2.polylines(bdy_edge_mask, [ext_px], isClosed=True, color=1, thickness=1)

    road_mask = np.zeros((height, width), dtype=np.uint8)
    road_geoms = []
    for props, geom in G.load_edges_utm(kind="all"):
        if props.get("roadflg") == "Y" or (include_rails and props.get("railflg") == "Y"):
            road_geoms.append(geom)
    _rasterize_lines(road_mask, road_geoms, origin_e, origin_n, res, clip_box)

    water_edge_mask = np.zeros((height, width), dtype=np.uint8)
    water_geom = G.load_water_utm()
    if water_geom is not None:
        wparts = list(water_geom.geoms) if hasattr(water_geom, "geoms") else [water_geom]
        wlines = [p.boundary for p in wparts]
        _rasterize_lines(water_edge_mask, wlines, origin_e, origin_n, res, clip_box)
    for _, geom in G.load_edges_utm(kind="hydro"):
        _rasterize_lines(water_edge_mask, [geom], origin_e, origin_n, res, clip_box)

    dt_boundary = cv2.distanceTransform(
        np.ascontiguousarray(1 - bdy_edge_mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    ) * np.float32(res)
    dt_roads = cv2.distanceTransform(
        np.ascontiguousarray(1 - road_mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    ) * np.float32(res)
    dt_water_edge = cv2.distanceTransform(
        np.ascontiguousarray(1 - water_edge_mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    ) * np.float32(res)

    return origin_e, origin_n, res, dt_boundary, dt_roads, dt_water_edge, bdy_fill_mask.astype(bool)


if __name__ == "__main__":
    bdy = G.load_cousub_utm()
    geo = G.load_cousub_geo()
    min_e, min_n, max_e, max_n = bdy.bounds
    print(f"Stetson ({C.COSUBFP}): {G.geodesic_area_acres(geo):.2f} ac | UTM extent {max_e-min_e:.1f} x {max_n-min_n:.1f} m")
    print(f"UTM bounds: E=[{min_e:.1f}, {max_e:.1f}] N=[{min_n:.1f}, {max_n:.1f}]")
    simp = bdy.simplify(50.0, preserve_topology=True)
    pts = list(simp.exterior.coords)[:-1]
    print(f"Simplified boundary corners ({len(pts)}):")
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        brg = math.degrees(math.atan2(dx, dy)) % 360.0
        print(f"  ({a[0]:9.1f},{a[1]:10.1f}) -> ({b[0]:9.1f},{b[1]:10.1f})  len={math.hypot(dx,dy):7.1f}m  brg={brg:6.2f}°")
    w = G.load_water_utm()
    print(f"Water polygons union area: {w.area * G.ACRES_PER_M2:.1f} ac" if w else "No water polygons")
