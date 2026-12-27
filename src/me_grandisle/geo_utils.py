"""Shared geometry, CRS, affine, and GeoJSONL utilities for Grand Isle, ME."""
from __future__ import annotations
import json
import math
import os
import numpy as np
import pyproj
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_transform

import config as C

_TO_UTM = pyproj.Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
_TO_GEO = pyproj.Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True).transform


def to_utm(geom):
    return shp_transform(_TO_UTM, geom)


def to_geo(geom):
    return shp_transform(_TO_GEO, geom)


def load_town_boundary_utm():
    with open(C.COUSUB_GEO) as f:
        gj = json.load(f)
    return to_utm(shape(gj["features"][0]["geometry"])).buffer(0)


def load_tiger_edges_utm():
    with open(C.TIGER_EDGES_UTM) as f:
        gj = json.load(f)
    return [(ft["properties"], shape(ft["geometry"])) for ft in gj["features"]]


def write_geojsonl(path: str, features: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")


def read_geojsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def similarity_matrix(scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    """Return 3x3 homogeneous matrix for scale + CCW rotation (deg) + translation."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([
        [scale * c, -scale * s, tx],
        [scale * s,  scale * c, ty],
        [0.0,        0.0,       1.0],
    ], dtype=float)


def apply_matrix_xy(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 3x3 matrix to (N,2) array."""
    pts = np.asarray(pts, dtype=float)
    return pts @ M[:2, :2].T + M[:2, 2]


def apply_matrix_geom(M: np.ndarray, geom):
    """Apply 3x3 matrix to shapely geometry."""
    from shapely.affinity import affine_transform
    # affine_transform expects [a, b, d, e, xoff, yoff]
    return affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], M[0, 2], M[1, 2]])


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Fit 2D similarity (scale, angle_deg, tx, ty) minimizing ||M*src - dst||^2."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    sc = src.mean(axis=0)
    dc = dst.mean(axis=0)
    S = src - sc
    D = dst - dc
    # Complex least squares: z_d = a * z_s
    zs = S[:, 0] + 1j * S[:, 1]
    zd = D[:, 0] + 1j * D[:, 1]
    a = np.vdot(zs, zd) / np.vdot(zs, zs)
    scale = float(abs(a))
    angle_deg = float(math.degrees(math.atan2(a.imag, a.real)))
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    R = np.array([[c, -s], [s, c]])
    t = dc - scale * (R @ sc)
    M = similarity_matrix(scale, angle_deg, float(t[0]), float(t[1]))
    return M, scale, angle_deg, float(np.sqrt(np.mean(np.sum((apply_matrix_xy(M, src) - dst) ** 2, axis=1))))


def decompose_similarity(M: np.ndarray) -> tuple[float, float, float, float]:
    scale = float(math.hypot(M[0, 0], M[1, 0]))
    angle_deg = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    return scale, angle_deg, float(M[0, 2]), float(M[1, 2])


def area_acres(geom_utm) -> float:
    return geom_utm.area / 4046.8564224


def feature_from_utm(geom_utm, props: dict) -> dict:
    return {
        "type": "Feature",
        "properties": props,
        "geometry": mapping(to_geo(geom_utm)),
    }
