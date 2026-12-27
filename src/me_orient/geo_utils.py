"""Shared geometry, projection, and GeoJSONL utilities for Orient, ME."""
from __future__ import annotations
import json
import os
import re
from typing import Iterable, List, Optional, Sequence, Tuple
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape, mapping, Polygon, MultiPolygon, GeometryCollection, LineString
from shapely.ops import transform as shp_transform, unary_union
from shapely.validation import make_valid
import config as C

M2_PER_ACRE = 4046.8564224

_TO_WORK = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)


def to_work(geom):
    return shp_transform(_TO_WORK.transform, geom)


def to_geo(geom):
    return shp_transform(_TO_GEO.transform, geom)


def acres(geom_work) -> float:
    return float(geom_work.area) / M2_PER_ACRE


def load_geojson(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_union_work(path: str):
    fc = load_geojson(path)
    geoms = [to_work(shape(ft["geometry"])) for ft in fc.get("features", []) if ft.get("geometry")]
    if not geoms:
        return None
    return unary_union([make_valid(g) for g in geoms])


def load_lines_work(paths: Sequence[str], name_filter: Optional[str] = None) -> List[LineString]:
    lines = []
    pat = re.compile(name_filter, re.I) if name_filter else None
    for path in paths:
        if not os.path.exists(path):
            continue
        fc = load_geojson(path)
        for ft in fc.get("features", []):
            props = ft.get("properties") or {}
            nm = " ".join(str(props.get(k) or "") for k in ("NAME", "BASENAME", "GNIS_NAME", "FULLNAME"))
            if pat and not pat.search(nm):
                continue
            g = ft.get("geometry")
            if not g:
                continue
            sg = to_work(shape(g))
            if sg.geom_type == "LineString":
                lines.append(sg)
            elif sg.geom_type == "MultiLineString":
                lines.extend(list(sg.geoms))
    return lines


def load_boundary_work():
    return load_union_work(C.BOUNDARY_GEO)


def only_polys(geom) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    g = make_valid(geom)
    if g.geom_type == "Polygon":
        return [g] if g.area > 0 else []
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        out = []
        for sub in g.geoms:
            out.extend(only_polys(sub))
        return out
    return []


def as_multipolygon(geom) -> Optional[MultiPolygon]:
    polys = only_polys(geom)
    if not polys:
        return None
    return MultiPolygon(polys)


def write_geojsonl(path: str, features: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")
            n += 1
    return n


def read_geojsonl(path: str) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def normalize_map_lot(map_str: str | int, lot_str: str) -> Tuple[str, str, str]:
    """Canonicalize map, lot, and parcelid e.g. ('005', '014-A', '005-014-A')."""
    m = f"{int(str(map_str).strip()):03d}"
    s = re.sub(r"\s+", "", str(lot_str).upper())
    mt = re.match(r"^(\d+)(.*)$", s)
    if mt:
        num = int(mt.group(1))
        suf = mt.group(2).lstrip("-")
        lot = f"{num:03d}" + (f"-{suf}" if suf else "")
    else:
        lot = s
    return m, lot, f"{m}-{lot}"


def similarity_fit(src: np.ndarray, dst: np.ndarray, reflect_y: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 2D similarity transform dst = src @ A + t.
    If reflect_y=True (e.g. image pixel y-down -> UTM north-up), flips src[:,1] before fitting
    so A has form [[a, b], [b, -a]] (det < 0).
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    s_in = src.copy()
    if reflect_y:
        s_in[:, 1] = -s_in[:, 1]
    sc = s_in.mean(axis=0)
    dc = dst.mean(axis=0)
    s0 = s_in - sc
    d0 = dst - dc
    denom = float(np.sum(s0 ** 2))
    a = float(np.sum(s0[:, 0] * d0[:, 0] + s0[:, 1] * d0[:, 1])) / denom
    b = float(np.sum(s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0])) / denom
    # row-vector multiplication: [x, -y] @ [[a, b], [-b, a]] = [x, y] @ [[a, b], [b, -a]]
    A = np.array([[a, b], [b, -a]], dtype=float) if reflect_y else np.array([[a, b], [-b, a]], dtype=float)
    t = dc - src.mean(axis=0) @ A
    return A, t


def affine_fit(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 2D affine transform dst = src @ A + t via least squares."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    X = np.hstack([src, np.ones((len(src), 1))])
    coef, _, _, _ = np.linalg.lstsq(X, dst, rcond=None)
    return coef[:2, :], coef[2, :]


def apply_transform(pts: np.ndarray, A: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(pts, dtype=float) @ np.asarray(A, dtype=float) + np.asarray(t, dtype=float)
