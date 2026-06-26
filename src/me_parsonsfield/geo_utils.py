"""Geo utilities: cousub reference loading, CRS transforms, similarity/ICP fit,
newline-delimited GeoJSON I/O, and GEODESIC (ellipsoidal) area.

Real-world areas are ALWAYS measured geodesically on the GRS80 ellipsoid (= NAD83;
WGS84 identical to <1e-6), never on a flat projection (a projected CRS distorts
area). Geometry operations may run in UTM for robustness, but area is geodesic.
"""
from __future__ import annotations
import json, os
import numpy as np
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

ACRES_PER_M2 = 1.0 / 4046.8564224
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


# ---- newline-delimited GeoJSON (one RFC-7946 Feature per line) ----
def _round_coords(c, nd):
    if isinstance(c[0], (int, float)):
        return [round(c[0], nd), round(c[1], nd)]
    return [_round_coords(x, nd) for x in c]


def write_geojsonl(features, path, ndigits=7):
    with open(path, "w") as f:
        for ft in features:
            geom = ft.get("geometry")
            if geom and "coordinates" in geom:
                geom = dict(geom)
                geom["coordinates"] = _round_coords(geom["coordinates"], ndigits)
                ft = {**ft, "geometry": geom}
            f.write(json.dumps(ft, separators=(", ", ": "), ensure_ascii=False))
            f.write("\n")


def read_geojsonl(path):
    feats = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats


def to_utm(geom):
    return shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom)


def to_geo(geom):
    return shp_transform(lambda x, y, z=None: _to_geo.transform(x, y), geom)


def _load(path) -> Polygon:
    g = json.load(open(path))
    geom = shape(g["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda gg: gg.area)
    return geom


def load_cousub_utm() -> Polygon:
    return _load(C.COUSUB_UTM)


def load_cousub_geo() -> Polygon:
    return _load(C.COUSUB_GEO)


def resample_ring(coords, n=600):
    pts = np.asarray(coords, float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    s = np.linspace(0, total, n, endpoint=False)
    out = np.empty((n, 2)); j = 0
    for i, si in enumerate(s):
        while j < len(cum) - 2 and cum[j + 1] < si:
            j += 1
        t = (si - cum[j]) / (seg[j] if seg[j] > 0 else 1)
        out[i] = pts[j] + t * (pts[j + 1] - pts[j])
    return out


def similarity_fit(src, dst):
    """Least-squares similarity (uniform scale + rotation + translation) src->dst."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    H = s0.T @ d0
    U, S, Vt = np.linalg.svd(H)
    R = (Vt.T @ U.T)
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    var_s = (s0 ** 2).sum()
    scale = S.sum() / var_s
    t = mu_d - scale * (R @ mu_s)
    pred = (scale * (R @ src.T).T) + t
    rms = float(np.sqrt(((pred - dst) ** 2).sum(1).mean()))
    return scale, R, t, rms


def apply_sim(pts, scale, R, t):
    pts = np.asarray(pts, float)
    return (scale * (R @ pts.T).T) + t
