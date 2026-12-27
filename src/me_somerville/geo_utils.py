"""Geo utilities: GeoPDF viewport affine extraction, cousub IO, CRS transforms,
geodesic area (GRS80), and newline-delimited GeoJSON IO."""
from __future__ import annotations
import json, re
import numpy as np
import pymupdf
from pyproj import Transformer, Geod
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_nad83_to_utm = Transformer.from_crs(C.CRS_NAD83, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

ACRES_PER_M2 = C.ACRES_PER_M2
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    """Geodesic area (m^2) of a lon/lat Polygon/MultiPolygon (handles holes/parts)."""
    if geom_lonlat is None or geom_lonlat.is_empty:
        return 0.0
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


def to_utm(geom):
    return shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom)


def to_geo(geom):
    return shp_transform(lambda x, y, z=None: _to_geo.transform(x, y), geom)


def extract_geopdf_affine(pdf_path: str) -> dict:
    """Extract the exact Esri ArcMap GeoPDF /VP /BBox /Measure (/LPTS, /GPTS)
    transform mapping PyMuPDF page coordinates (top-left origin, points) to
    NAD83 / UTM zone 19N (EPSG:26919, meters).

    Returns dict with coef (3x2 numpy list: [x, y, 1] @ coef -> [E, N]), bbox_pdf,
    page_pts, max_residual_m, scale_m_per_pt, rotation_deg.
    """
    doc = pymupdf.open(pdf_path)
    p = doc[0]
    W, H = float(p.rect.width), float(p.rect.height)
    raw = doc.xref_object(p.xref)
    bb_m = re.search(r"/BBox\s*\[([^\]]+)\]", raw)
    ms_m = re.search(r"/Measure\s+(\d+)\s+0\s+R", raw)
    if not bb_m or not ms_m:
        doc.close()
        raise ValueError(f"{pdf_path} lacks /VP /BBox or /Measure")
    bb = [float(x) for x in bb_m.group(1).split()]
    m_obj = doc.xref_object(int(ms_m.group(1)))
    lpts = [float(x) for x in re.search(r"/LPTS\s*\[([^\]]+)\]", m_obj).group(1).split()]
    gpts = [float(x) for x in re.search(r"/GPTS\s*\[([^\]]+)\]", m_obj).group(1).split()]
    doc.close()

    # In Esri ArcMap GeoPDF, /BBox = [x0, y0, x1, y1] where y0 > y1 (top -> bottom),
    # and /LPTS maps linearly along (bb[2]-bb[0], bb[3]-bb[1]).
    src, dst = [], []
    for i in range(0, len(lpts), 2):
        xp = bb[0] + lpts[i] * (bb[2] - bb[0])
        yp = bb[1] + lpts[i + 1] * (bb[3] - bb[1])
        lat, lon = gpts[i], gpts[i + 1]
        E, N = _nad83_to_utm.transform(lon, lat)
        src.append([xp, H - yp, 1.0])
        dst.append([E, N])
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    coef, *_ = np.linalg.lstsq(src, dst, rcond=None)
    res_m = float(np.linalg.norm(src @ coef - dst, axis=1).max())
    scale_m_pt = float(np.hypot(coef[0, 0], coef[0, 1]))
    # Note: y_fitz points south, so East-axis angle in UTM is atan2(coef[0,1], coef[0,0])
    rot_deg = float(np.degrees(np.arctan2(coef[0, 1], coef[0, 0])))
    return {
        "coef": coef.tolist(),
        "bbox_pdf": bb,
        "page_pts": [W, H],
        "max_residual_m": round(res_m, 4),
        "scale_m_per_pt": round(scale_m_pt, 6),
        "rotation_deg": round(rot_deg, 4),
    }


def apply_affine(coef, x, y):
    c = np.asarray(coef, float)
    return (
        x * c[0, 0] + y * c[1, 0] + c[2, 0],
        x * c[0, 1] + y * c[1, 1] + c[2, 1],
    )


def apply_affine_pts(coef, pts):
    c = np.asarray(coef, float)
    a = np.asarray(pts, float)
    return a @ c[:2, :] + c[2, :]


# ---- newline-delimited GeoJSON (RFC-7946 Feature per line) ----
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
