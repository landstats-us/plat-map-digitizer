"""Build EPSG:26919 distance-transform chamfer grids from TIGER boundary, roads, and hydro."""
from __future__ import annotations
import cv2
import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon
import geo_utils as G


def _draw_lines(mask: np.ndarray, lines, origin_e: float, origin_n: float, res: float, thickness: int = 1):
    for line in lines:
        parts = list(line.geoms) if isinstance(line, MultiLineString) else ([line] if isinstance(line, LineString) else [])
        for part in parts:
            coords = np.asarray(part.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            cols = np.round((coords[:, 0] - origin_e) / res).astype(np.int32)
            rows = np.round((origin_n - coords[:, 1]) / res).astype(np.int32)
            pts = np.column_stack([cols, rows])
            cv2.polylines(mask, [pts], False, 1, thickness=thickness)


def build_reference_grid(resolution_m: float = 5.0, pad_m: float = 1500.0):
    """Return distance transform dict for Shirley, ME in UTM 19N."""
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    origin_e = minx - pad_m
    origin_n = maxy + pad_m
    W = int(np.ceil((maxx - minx + 2 * pad_m) / resolution_m))
    H = int(np.ceil((maxy - miny + 2 * pad_m) / resolution_m))

    bdy_fill = np.zeros((H, W), dtype=np.uint8)
    bdy_line = np.zeros((H, W), dtype=np.uint8)
    parts = list(cousub.geoms) if isinstance(cousub, MultiPolygon) else [cousub]
    for p in parts:
        ext = np.asarray(p.exterior.coords, dtype=np.float64)
        bpts = np.column_stack([
            np.round((ext[:, 0] - origin_e) / resolution_m).astype(np.int32),
            np.round((origin_n - ext[:, 1]) / resolution_m).astype(np.int32),
        ])
        cv2.fillPoly(bdy_fill, [bpts], 1)
        cv2.polylines(bdy_line, [bpts], True, 1, thickness=1)
        for ring in p.interiors:
            rc = np.asarray(ring.coords, dtype=np.float64)
            rpts = np.column_stack([
                np.round((rc[:, 0] - origin_e) / resolution_m).astype(np.int32),
                np.round((origin_n - rc[:, 1]) / resolution_m).astype(np.int32),
            ])
            cv2.fillPoly(bdy_fill, [rpts], 0)
            cv2.polylines(bdy_line, [rpts], True, 1, thickness=1)
    dt_bdy = cv2.distanceTransform((bdy_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * resolution_m

    road_mask = np.zeros((H, W), dtype=np.uint8)
    road_lines = [g for _, g in G.load_edges_utm("road")]
    _draw_lines(road_mask, road_lines, origin_e, origin_n, resolution_m, thickness=1)
    dt_roads = cv2.distanceTransform((road_mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * resolution_m

    hydro_mask = np.zeros((H, W), dtype=np.uint8)
    hydro_lines = [g for _, g in G.load_edges_utm("hydro")]
    _draw_lines(hydro_mask, hydro_lines, origin_e, origin_n, resolution_m, thickness=1)
    dt_hydro = cv2.distanceTransform((hydro_mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * resolution_m

    all_mask = np.clip(bdy_line | road_mask | hydro_mask, 0, 1).astype(np.uint8)
    dt_all = cv2.distanceTransform((all_mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * resolution_m

    return {
        "origin_e": origin_e,
        "origin_n": origin_n,
        "res": resolution_m,
        "H": H,
        "W": W,
        "dt_bdy": dt_bdy,
        "dt_roads": dt_roads,
        "dt_hydro": dt_hydro,
        "dt_all": dt_all,
        "bdy_fill": bdy_fill.astype(bool),
    }
