"""Geometry and coordinate-transform helpers for Ashland, ME (UTM 19N <-> WGS84)."""
from __future__ import annotations
import json
import math
import os
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform as shp_transform
import config as C

_TO_UTM = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)
SQM_PER_ACRE = 4046.8564224


def to_utm(geom):
    return shp_transform(_TO_UTM.transform, geom)


def to_geo(geom):
    return shp_transform(_TO_GEO.transform, geom)


def round_coords(obj, ndigits: int = 7):
    if isinstance(obj, (list, tuple)):
        if len(obj) >= 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
            return [round(float(obj[0]), ndigits), round(float(obj[1]), ndigits)]
        return [round_coords(x, ndigits) for x in obj]
    return obj


def geom_to_geo_json(geom_utm, ndigits: int = 7) -> dict:
    g = to_geo(geom_utm)
    d = mapping(g)
    d["coordinates"] = round_coords(d["coordinates"], ndigits)
    return d


def load_boundary_utm():
    with open(C.COUSUB_GEO) as f:
        fc = json.load(f)
    return to_utm(shape(fc["features"][0]["geometry"])).buffer(0)


def read_geojsonl(path: str) -> list[dict]:
    feats = []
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


def px_to_utm_similarity(x: float, y: float, tf: dict) -> tuple[float, float]:
    th = math.radians(tf["theta_deg"])
    c, s = math.cos(th), math.sin(th)
    dx = (x - tf["cx"]) * tf["m_per_px"]
    dy = -(y - tf["cy"]) * tf["m_per_px"]
    return (tf["tx"] + dx * c - dy * s, tf["ty"] + dx * s + dy * c)


def utm_to_px_similarity(e: float, n: float, tf: dict) -> tuple[float, float]:
    th = math.radians(tf["theta_deg"])
    c, s = math.cos(th), math.sin(th)
    de = e - tf["tx"]
    dn = n - tf["ty"]
    dx = de * c + dn * s
    dy = -de * s + dn * c
    return (tf["cx"] + dx / tf["m_per_px"], tf["cy"] - dy / tf["m_per_px"])


def utm_pts_to_px(pts_utm: np.ndarray, tf: dict) -> np.ndarray:
    th = math.radians(tf["theta_deg"])
    c, s = math.cos(th), math.sin(th)
    de = pts_utm[:, 0] - tf["tx"]
    dn = pts_utm[:, 1] - tf["ty"]
    dx = de * c + dn * s
    dy = -de * s + dn * c
    inv = 1.0 / tf["m_per_px"]
    return np.column_stack([tf["cx"] + dx * inv, tf["cy"] - dy * inv])


def px_pts_to_utm(pts_px: np.ndarray, tf: dict) -> np.ndarray:
    th = math.radians(tf["theta_deg"])
    c, s = math.cos(th), math.sin(th)
    dx = (pts_px[:, 0] - tf["cx"]) * tf["m_per_px"]
    dy = -(pts_px[:, 1] - tf["cy"]) * tf["m_per_px"]
    return np.column_stack([tf["tx"] + dx * c - dy * s, tf["ty"] + dx * s + dy * c])


def nominal_m_per_px(sheet: str, dpi: float = C.NATIVE_DPI) -> float:
    ft_per_in = C.SHEET_SCALE_FT_PER_IN[sheet]
    return ft_per_in * C.M_PER_FT / float(dpi)


def load_transforms() -> dict:
    with open(C.TRANSFORMS_JSON) as f:
        return json.load(f)


def save_transforms(tfs: dict):
    os.makedirs(os.path.dirname(C.TRANSFORMS_JSON), exist_ok=True)
    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(tfs, f, indent=2)


def norm_lot(raw: str | None) -> str | None:
    """Normalize a lot token like '003-A' -> '3A', '001' -> '1', '23-B' -> '23B'."""
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s:
        return None
    s = s.replace(" ", "").replace("-", "")
    # Strip leading zeros from numeric prefix
    import re
    m = re.match(r"^0*(\d+)([A-Z0-9]*)$", s)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return s


def norm_map(raw: str | int | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lstrip("0")
    return s or "0"
