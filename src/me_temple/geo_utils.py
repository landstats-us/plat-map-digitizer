"""Geo utilities: cousub IO, CRS transforms, geodesic area, 2D similarity/ICP fit,
and newline-delimited GeoJSON IO. Self-contained for the me_leeds package."""
from __future__ import annotations
import json, os
import numpy as np
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

# Geodesic (ellipsoidal) area on the GRS80 ellipsoid (= NAD83; WGS84 identical to
# <1e-6). ALWAYS measure real-world areas this way, never on a flat projection.
ACRES_PER_M2 = 1.0 / 4046.8564224
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    """Geodesic area (m^2) of a lon/lat Polygon/MultiPolygon (handles holes/parts)."""
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


def to_utm(geom):
    return shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom)


def to_geo(geom):
    return shp_transform(lambda x, y, z=None: _to_geo.transform(x, y), geom)


def parcel_anchor_m(poly_json):
    """Area-weighted centroid of a sheet's parcels, in sheet METERS (y-up). Used as
    the common placement anchor by assemble.py and georeference.py (so the prior, the
    chamfer centre, and the parcel transform all share one origin)."""
    H = poly_json["face_wh"][1]; ftpx = poly_json["ft_per_px"]
    pts, wts = [], []
    for p in poly_json["parcels"]:
        cx, cy = p["centroid_px"]
        pts.append([cx * ftpx * C.M_PER_FT, (H - cy) * ftpx * C.M_PER_FT])
        wts.append(p.get("px_area", 1.0))
    if not pts:
        return np.array([0.0, 0.0])
    pts = np.asarray(pts); wts = np.asarray(wts)
    return (pts * wts[:, None]).sum(0) / wts.sum()


# ---- newline-delimited GeoJSON (GeoJSONL / RFC-7946 Feature per line) ----
def _round_coords(c, nd):
    if isinstance(c[0], (int, float)):
        return [round(c[0], nd), round(c[1], nd)]
    return [_round_coords(x, nd) for x in c]


def write_geojsonl(features, path, ndigits=7):
    """One complete RFC-7946 Feature per line, coords rounded to `ndigits` (~1cm).
    Streamable + diff-friendly; read by GDAL GeoJSONSeq / QGIS / BigQuery."""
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


def _load_cousub(path):
    g = json.load(open(path))
    geom = shape(g["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda gg: gg.area)
    return geom


def load_cousub_geo() -> Polygon:
    return _load_cousub(C.COUSUB_GEO)


def load_cousub_utm() -> Polygon:
    return _load_cousub(C.COUSUB_UTM)


def load_water_utm():
    """In-town water (TIGER AREAWATER ∩ cousub), UTM 19N, as a (Multi)Polygon.
    Unions all polygon parts across all features (fixes earlier bug that only loaded
    features[0]). Returns an empty GeometryCollection if the water file is absent."""
    from shapely.geometry import GeometryCollection
    from shapely.ops import unary_union
    if not os.path.exists(C.WATER_UTM):
        return GeometryCollection()
    g = json.load(open(C.WATER_UTM))
    polys = []
    for feat in g.get("features", []):
        geom = shape(feat["geometry"])
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            polys.append(geom)
        elif geom.geom_type == "GeometryCollection":
            for part in geom.geoms:
                if part.geom_type in ("Polygon", "MultiPolygon"):
                    polys.append(part)
    if not polys:
        return GeometryCollection()
    u = unary_union(polys)
    if not u.is_valid:
        u = u.buffer(0)
    return u


def resample_ring(coords, n=600):
    """Evenly resample a closed ring (Nx2) to n points by arc length."""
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
    """Least-squares similarity (uniform scale + rotation + translation) src->dst
    for paired Nx2 arrays. Returns (scale, R(2x2), t(2,), rms)."""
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


def icp(src, dst_pts, scale, R, t, iters=40):
    """Refine a similarity transform by iterative closest point.
    src: Nx2 (local frame); dst_pts: Mx2 target boundary points."""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst_pts)
    cur_s, cur_R, cur_t = scale, R, t; rms = None
    for _ in range(iters):
        moved = apply_sim(src, cur_s, cur_R, cur_t)
        _, idx = tree.query(moved)
        cur_s, cur_R, cur_t, rms = similarity_fit(src, dst_pts[idx])
    return cur_s, cur_R, cur_t, rms


def rotation_angle_deg(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
