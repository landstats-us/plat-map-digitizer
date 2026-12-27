"""Coordinate, geometry, and GeoJSONL helpers for Van Buren, ME."""
from __future__ import annotations
import json
import math
import os
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform as shp_transform, unary_union
import config as C

SQM_PER_ACRE = 4046.8564224

_TO_UTM = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)


def to_utm(geom):
    return shp_transform(_TO_UTM.transform, geom)


def to_geo(geom):
    return shp_transform(_TO_GEO.transform, geom)


def load_boundary_utm():
    with open(C.COUSUB_GEO) as f:
        fc = json.load(f)
    geoms = [to_utm(shape(ft["geometry"])) for ft in fc["features"]]
    return unary_union(geoms).buffer(0)


def load_tiger_edges():
    """Return dict with road_lines, named_roads (dict lower name -> list[geom]), hydro_lines, rail_lines."""
    with open(C.TIGER_EDGES_UTM) as f:
        fc = json.load(f)
    roads, hydro, rail = [], [], []
    named: dict[str, list] = {}
    for ft in fc["features"]:
        p = ft["properties"]
        g = shape(ft["geometry"])
        if p.get("ROADFLG") == "Y":
            roads.append((p.get("FULLNAME") or "", p.get("MTFCC") or "", g))
            nm = (p.get("FULLNAME") or "").strip().lower()
            if nm:
                named.setdefault(nm, []).append(g)
        if p.get("HYDROFLG") == "Y":
            hydro.append((p.get("FULLNAME") or "", p.get("MTFCC") or "", g))
        if p.get("RAILFLG") == "Y":
            rail.append((p.get("FULLNAME") or "", p.get("MTFCC") or "", g))
    return {"roads": roads, "named_roads": named, "hydro": hydro, "rail": rail}


def px_pts_to_utm(pts: np.ndarray, tf: dict) -> np.ndarray:
    """Apply similarity transform: [E, N] = [tx, ty] + s * R(theta) * [x - cx, -(y - cy)]."""
    pts = np.asarray(pts, dtype=np.float64)
    cx, cy = tf["cx"], tf["cy"]
    tx, ty = tf["tx"], tf["ty"]
    s = tf["m_per_px"]
    th = math.radians(tf.get("rot_deg", 0.0))
    c, sn = math.cos(th), math.sin(th)
    dx = pts[:, 0] - cx
    dy = -(pts[:, 1] - cy)  # flip image y-down to north-up
    e = tx + s * (c * dx - sn * dy)
    n = ty + s * (sn * dx + c * dy)
    return np.column_stack([e, n])


def utm_pts_to_px(pts: np.ndarray, tf: dict) -> np.ndarray:
    """Inverse of px_pts_to_utm."""
    pts = np.asarray(pts, dtype=np.float64)
    cx, cy = tf["cx"], tf["cy"]
    tx, ty = tf["tx"], tf["ty"]
    s = tf["m_per_px"]
    th = math.radians(tf.get("rot_deg", 0.0))
    c, sn = math.cos(th), math.sin(th)
    de = (pts[:, 0] - tx) / s
    dn = (pts[:, 1] - ty) / s
    dx = c * de + sn * dn
    dy = -sn * de + c * dn
    x = cx + dx
    y = cy - dy
    return np.column_stack([x, y])


def load_transforms() -> dict:
    if not os.path.exists(C.TRANSFORMS_JSON):
        return {}
    with open(C.TRANSFORMS_JSON) as f:
        return json.load(f)


def save_transforms(tfs: dict):
    os.makedirs(os.path.dirname(C.TRANSFORMS_JSON), exist_ok=True)
    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(tfs, f, indent=2, sort_keys=True)


def write_geojsonl(path: str, features: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")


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


def geom_to_geojson_dict(geom) -> dict:
    return mapping(geom)
