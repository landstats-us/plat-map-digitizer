"""Build EPSG:26919 distance-transform chamfer grids from TIGER boundary, roads, and hydro."""
from __future__ import annotations
import json
import cv2
import numpy as np
from shapely.geometry import LineString, MultiLineString, shape
import config as C
import geo_utils as G


def load_edges_utm(kind: str = "road"):
    fc = json.load(open(C.EDGES_GEO))
    out = []
    for ft in fc["features"]:
        pr = ft["properties"]
        mt = pr.get("mtfcc") or ""
        if kind == "road" and pr.get("roadflg") == "Y" and mt in ("S1100", "S1200", "S1400"):
            out.append((pr, G.to_utm(shape(ft["geometry"]))))
        elif kind == "major_road" and mt in ("S1100", "S1200"):
            out.append((pr, G.to_utm(shape(ft["geometry"]))))
        elif kind == "hydro" and pr.get("hydroflg") == "Y":
            out.append((pr, G.to_utm(shape(ft["geometry"]))))
        elif kind == "penobscot" and pr.get("fullname") == "Penobscot Riv":
            out.append((pr, G.to_utm(shape(ft["geometry"]))))
        elif kind == "i95" and pr.get("fullname") == "I- 95":
            out.append((pr, G.to_utm(shape(ft["geometry"]))))
        elif kind == "rte116" and pr.get("fullname") in ("State Rte 116", "Edinburg Rd"):
            out.append((pr, G.to_utm(shape(ft["geometry"]))))
    return out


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
    """Return dict with origin_e, origin_n, res, dt_bdy, dt_major, dt_i95, dt_rte116, dt_hydro, dt_penobscot, bdy_mask."""
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    origin_e = minx - pad_m
    origin_n = maxy + pad_m
    W = int(np.ceil((maxx - minx + 2 * pad_m) / resolution_m))
    H = int(np.ceil((maxy - miny + 2 * pad_m) / resolution_m))

    bdy_fill = np.zeros((H, W), dtype=np.uint8)
    ext = np.asarray(cousub.exterior.coords, dtype=np.float64)
    bpts = np.column_stack([
        np.round((ext[:, 0] - origin_e) / resolution_m).astype(np.int32),
        np.round((origin_n - ext[:, 1]) / resolution_m).astype(np.int32),
    ])
    cv2.fillPoly(bdy_fill, [bpts], 1)
    bdy_line = np.zeros((H, W), dtype=np.uint8)
    cv2.polylines(bdy_line, [bpts], True, 1, thickness=1)
    dt_bdy = cv2.distanceTransform((bdy_line == 0).astype(np.uint8), cv2.DIST_L2, 3) * resolution_m

    out = {
        "origin_e": origin_e, "origin_n": origin_n, "res": resolution_m,
        "H": H, "W": W, "bdy_mask": bdy_fill.astype(bool), "dt_bdy": dt_bdy,
        "cousub_utm": cousub,
    }
    for k in ("road", "major_road", "i95", "rte116", "hydro", "penobscot"):
        m = np.zeros((H, W), dtype=np.uint8)
        _draw_lines(m, [g for _, g in load_edges_utm(k)], origin_e, origin_n, resolution_m, thickness=1)
        out[f"dt_{k}"] = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3) * resolution_m
        out[f"mask_{k}"] = m
    return out
