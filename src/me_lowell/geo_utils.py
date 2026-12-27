"""Shared geometry and IO helpers for the Lowell, ME tax-map digitizer."""
from __future__ import annotations
import json
import os
from typing import Iterable
import numpy as np
from pyproj import Geod, Transformer
from shapely import set_precision
from shapely.geometry import Polygon, MultiPolygon, shape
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


def apply_affine_2d(pts: np.ndarray, coef_x: list[float], coef_y: list[float]) -> np.ndarray:
    """Apply 2D affine [a, b, tx], [c, d, ty] to Nx2 array."""
    x = pts[:, 0]
    y = pts[:, 1]
    ux = coef_x[0] * x + coef_x[1] * y + coef_x[2]
    uy = coef_y[0] * x + coef_y[1] * y + coef_y[2]
    return np.column_stack([ux, uy])


def fit_similarity_2d(src: np.ndarray, dst: np.ndarray) -> tuple[list[float], list[float], float]:
    """Fit exact 4-DOF similarity transform (scale, rotation, tx, ty) mapping src -> dst.

    Returns (coef_x, coef_y, rmse). Note: src is image coords (x right, y down),
    so allow reflection (det < 0) automatically via Procrustes when flipping y.
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    # Reflect y internally so transform is proper rotation in East-North frame
    s = src.copy()
    s[:, 1] = -s[:, 1]
    sm = s.mean(axis=0)
    dm = dst.mean(axis=0)
    sc = s - sm
    dc = dst - dm
    # Solve (a, b) such that [a -b; b a] @ sc = dc
    denom = float(np.sum(sc[:, 0] ** 2 + sc[:, 1] ** 2))
    a = float(np.sum(sc[:, 0] * dc[:, 0] + sc[:, 1] * dc[:, 1])) / denom
    b = float(np.sum(sc[:, 0] * dc[:, 1] - sc[:, 1] * dc[:, 0])) / denom
    # Back to raw src (x, y) where s_y = -y:
    # ux = a*x - b*(-y) + tx = a*x + b*y + tx
    # uy = b*x + a*(-y) + ty = b*x - a*y + ty
    tx = float(dm[0] - (a * sm[0] - b * sm[1]))
    ty = float(dm[1] - (b * sm[0] + a * sm[1]))
    cx = [a, b, tx]
    cy = [b, -a, ty]
    pred = apply_affine_2d(src, cx, cy)
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return cx, cy, rmse


def fit_affine_2d(src: np.ndarray, dst: np.ndarray) -> tuple[list[float], list[float], float]:
    """Fit full 6-DOF affine transform mapping src -> dst. Returns (coef_x, coef_y, rmse)."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    A = np.column_stack([src[:, 0], src[:, 1], np.ones(len(src))])
    cx, *_ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(A, dst[:, 1], rcond=None)
    pred = A @ np.column_stack([cx, cy])
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return cx.tolist(), cy.tolist(), rmse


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


def load_boundary_utm():
    return to_work(load_geojson_geom(C.BOUNDARY_GEOJSON))
