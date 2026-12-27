"""Geo utilities: load the cousub reference, CRS transforms, geodesic area,
newline-delimited GeoJSON I/O, and similarity/ICP alignment."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon, GeometryCollection
from shapely.ops import transform as shp_transform, unary_union
from shapely.validation import make_valid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

ACRES_PER_M2 = 1.0 / 4046.8564224
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    if geom_lonlat is None or geom_lonlat.is_empty:
        return 0.0
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


def only_polygons(geom):
    """Extract only Polygon/MultiPolygon parts from any geometry (after make_valid/diff)."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        parts = [g for g in geom.geoms if g.area > 0]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)
    if isinstance(geom, GeometryCollection):
        parts = []
        for g in geom.geoms:
            p = only_polygons(g)
            if p is None:
                continue
            if isinstance(p, Polygon):
                parts.append(p)
            elif isinstance(p, MultiPolygon):
                parts.extend(p.geoms)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return None


def clean_polygon(geom, min_hole_m2: float = 10.0):
    """Make valid, extract polygonal parts, drop tiny interior-hole slivers (< min_hole_m2 in UTM)."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    p = only_polygons(geom)
    if p is None or p.is_empty:
        return None
    polys = [p] if isinstance(p, Polygon) else list(p.geoms)
    cleaned = []
    for pg in polys:
        if pg.area <= 0:
            continue
        interiors = []
        for ring in pg.interiors:
            if Polygon(ring).area >= min_hole_m2:
                interiors.append(ring)
        cpg = Polygon(pg.exterior, interiors)
        if not cpg.is_valid:
            cpg = make_valid(cpg)
            cpg = only_polygons(cpg)
        if cpg is None:
            continue
        if isinstance(cpg, Polygon) and cpg.area > 0:
            cleaned.append(cpg)
        elif isinstance(cpg, MultiPolygon):
            cleaned.extend([x for x in cpg.geoms if x.area > 0])
    if not cleaned:
        return None
    return cleaned[0] if len(cleaned) == 1 else MultiPolygon(cleaned)


def to_multipolygon(geom) -> MultiPolygon | None:
    p = only_polygons(geom)
    if p is None:
        return None
    return MultiPolygon([p]) if isinstance(p, Polygon) else p


def _round_coords(c, nd):
    if isinstance(c[0], (int, float)):
        return [round(c[0], nd), round(c[1], nd)]
    return [_round_coords(x, nd) for x in c]


def write_geojsonl(features, path, ndigits=7):
    os.makedirs(os.path.dirname(path), exist_ok=True)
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


def load_cousub_utm() -> Polygon:
    g = json.load(open(C.COUSUB_UTM))
    geom = shape(g["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda gg: gg.area)
    return geom


def load_cousub_geo() -> Polygon:
    g = json.load(open(C.COUSUB_GEO))
    geom = shape(g["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda gg: gg.area)
    return geom


def resample_ring(coords, n=400):
    pts = np.asarray(coords, float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    s = np.linspace(0, total, n, endpoint=False)
    out = np.empty((n, 2))
    j = 0
    for i, si in enumerate(s):
        while j < len(cum) - 2 and cum[j + 1] < si:
            j += 1
        t = (si - cum[j]) / (seg[j] if seg[j] > 0 else 1)
        out[i] = pts[j] + t * (pts[j + 1] - pts[j])
    return out


def similarity_fit(src, dst):
    """Least-squares similarity (uniform scale + rotation + translation) src->dst."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    H = s0.T @ d0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    var_s = (s0 ** 2).sum()
    scale = S.sum() / var_s if var_s > 0 else 1.0
    t = mu_d - scale * (R @ mu_s)
    pred = (scale * (R @ src.T).T) + t
    rms = float(np.sqrt(((pred - dst) ** 2).sum(1).mean()))
    return float(scale), R, t, rms


def rigid_fit(src, dst):
    """Least-squares rigid transform (rotation + translation, scale=1) src->dst."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    H = s0.T @ d0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = mu_d - (R @ mu_s)
    pred = (R @ src.T).T + t
    rms = float(np.sqrt(((pred - dst) ** 2).sum(1).mean()))
    return R, t, rms
