"""Geo utilities: load the cousub reference, CRS transforms, and 2D point-set
alignment (similarity / affine fit + ICP refinement) used for georeferencing."""
from __future__ import annotations
import json, os
import numpy as np
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
import src.me_windsor.config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

# Geodesic (ellipsoidal) area on the GRS80 ellipsoid (= NAD83; WGS84 is identical
# to <1e-6). ALWAYS measure real-world areas this way, never on a flat projection
# (UTM understates Windsor's area by ~69,000 m^2 / ~0.07%).
ACRES_PER_M2 = 1.0 / 4046.8564224
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    """Geodesic area in m^2 of a lon/lat (EPSG:4326/4269) Polygon or MultiPolygon.
    Handles holes and multipart geometry via the signed-area algorithm."""
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


# ---- newline-delimited GeoJSON (GeoJSONL / RFC-7946 features, one per line) ----
def _round_coords(c, nd):
    if isinstance(c[0], (int, float)):
        return [round(c[0], nd), round(c[1], nd)]
    return [_round_coords(x, nd) for x in c]


def write_geojsonl(features, path, ndigits=7):
    """Write features as newline-delimited GeoJSON: one complete Feature per line,
    with readable spacing and coordinates rounded to `ndigits` (~1 cm at 7).
    Streamable + diff-friendly; read by GDAL's GeoJSONSeq driver / QGIS / BigQuery."""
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
    """Read newline-delimited GeoJSON into a list of Feature dicts."""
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
    p = os.path.join(C.REF_DIR, "windsor_utm19n.geojson")
    g = json.load(open(p))
    geom = shape(g["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda gg: gg.area)
    return geom


def load_cousub_geo() -> Polygon:
    p = os.path.join(C.REF_DIR, "windsor_4326.geojson")
    g = json.load(open(p))
    geom = shape(g["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda gg: gg.area)
    return geom


def resample_ring(coords, n=400):
    """Evenly resample a closed ring (Nx2) to n points by arc length."""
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
    """Least-squares similarity (uniform scale + rotation + translation) mapping
    src->dst for paired Nx2 arrays. Returns (s, R(2x2), t(2,)) and RMS residual."""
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


def icp(src, dst_tree_pts, scale, R, t, iters=25):
    """Refine a similarity transform by iterative closest point.
    src: Nx2 source points (page space). dst_tree_pts: Mx2 target boundary points."""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst_tree_pts)
    cur_s, cur_R, cur_t = scale, R, t
    rms = None
    for _ in range(iters):
        moved = apply_sim(src, cur_s, cur_R, cur_t)
        _, idx = tree.query(moved)
        target = dst_tree_pts[idx]
        cur_s, cur_R, cur_t, rms = similarity_fit(src, target)
    return cur_s, cur_R, cur_t, rms


def best_rotation_alignment(src, dst, n_angles=72):
    """Try coarse rotations to avoid ICP local minima, return best (s,R,t,rms)
    using ordered correspondence after centroid+orientation normalization."""
    best = None
    src_pts = np.asarray(src, float)
    dst_pts = np.asarray(dst, float)
    mu_s = src_pts.mean(0); mu_d = dst_pts.mean(0)
    for k in range(n_angles):
        ang = 2 * np.pi * k / n_angles
        c, s = np.cos(ang), np.sin(ang)
        Rk = np.array([[c, -s], [s, c]])
        rotated = (Rk @ (src_pts - mu_s).T).T + mu_d
        sc, R, t, rms = similarity_fit(src_pts, _nn_targets(rotated, dst_pts))
        if best is None or rms < best[-1]:
            best = (sc, R, t, rms)
    return best


def _nn_targets(moved, dst_pts):
    from scipy.spatial import cKDTree
    tree = cKDTree(dst_pts)
    _, idx = tree.query(moved)
    return dst_pts[idx]
