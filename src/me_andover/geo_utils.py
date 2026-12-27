"""Shared geometry, projection, GeoPDF parsing, and I/O helpers for Andover, ME."""
from __future__ import annotations
import json
import re
import numpy as np
import pymupdf
from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import transform as shp_transform
import config as C

_TO_UTM = Transformer.from_crs(C.EPSG_WGS84, C.EPSG_UTM, always_xy=True)
_TO_WGS = Transformer.from_crs(C.EPSG_UTM, C.EPSG_WGS84, always_xy=True)
_GEOD = Geod(ellps="GRS80")


def to_utm(geom):
    return shp_transform(_TO_UTM.transform, geom)


def to_wgs84(geom):
    return shp_transform(_TO_WGS.transform, geom)


def geodesic_area_m2(geom) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    area, _ = _GEOD.geometry_area_perimeter(geom)
    return abs(float(area))


def geodesic_acres(geom) -> float:
    return geodesic_area_m2(geom) * C.ACRES_PER_M2


def to_multipolygon(geom) -> MultiPolygon | None:
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return MultiPolygon([geom]) if geom.area > 0 else None
    if geom.geom_type == "MultiPolygon":
        parts = [p for p in geom.geoms if p.area > 0]
        return MultiPolygon(parts) if parts else None
    if geom.geom_type == "GeometryCollection":
        parts = []
        for g in geom.geoms:
            mp = to_multipolygon(g)
            if mp is not None:
                parts.extend(mp.geoms)
        return MultiPolygon(parts) if parts else None
    return None


def round_coords(obj, ndigits: int = 7):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [round_coords(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_coords(v, ndigits) if k == "coordinates" else v for k, v in obj.items()}
    return obj


def load_cousub_wgs84():
    fc = json.load(open(C.BOUNDARY_GEOJSON))
    return shape(fc["features"][0]["geometry"])


def load_cousub_utm():
    g = to_utm(load_cousub_wgs84())
    return g.buffer(0) if not g.is_valid else g


def read_geojsonl(path: str) -> list[dict]:
    feats = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats


def write_geojsonl(path: str, feats: list[dict]):
    with open(path, "w") as f:
        for ft in feats:
            f.write(json.dumps(ft, separators=(",", ":")) + "\n")


def parse_geopdf_transform(pdf_path: str) -> dict:
    """Parse ArcMap /VP /Layers /Measure /Subtype /GEO dict -> affine coeffs (PyMuPDF pt -> UTM 19N).

    ArcMap LPTS uses top-down y (ly=0 is top/north of BBox, ly=1 is bottom/south).
    """
    doc = pymupdf.open(pdf_path)
    p = doc[0]
    xo = doc.xref_object(p.xref)
    m_bb = re.search(r"/BBox\s*\[\s*([-\d.eE+\s]+)\]", xo)
    m_ms = re.search(r"/Measure\s+(\d+)\s+0\s+R", xo)
    if not m_bb or not m_ms:
        raise RuntimeError(f"Missing /BBox or /Measure in {pdf_path}")
    bbox = [float(x) for x in m_bb.group(1).split()]
    meas_obj = doc.xref_object(int(m_ms.group(1)))
    gpts = [float(x) for x in re.search(r"/GPTS\s*\[\s*([-\d.eE+\s]+)\]", meas_obj).group(1).split()]
    lpts = [float(x) for x in re.search(r"/LPTS\s*\[\s*([-\d.eE+\s]+)\]", meas_obj).group(1).split()]
    H = float(p.rect.height)
    x0, y0 = min(bbox[0], bbox[2]), min(bbox[1], bbox[3])
    x1, y1 = max(bbox[0], bbox[2]), max(bbox[1], bbox[3])

    src, dst = [], []
    for i in range(0, 8, 2):
        lx, ly = lpts[i], lpts[i + 1]
        lat, lon = gpts[i], gpts[i + 1]
        px = x0 + lx * (x1 - x0)
        py_mu = H - (y1 - ly * (y1 - y0))
        ux, uy = _TO_UTM.transform(lon, lat)
        src.append([px, py_mu, 1.0])
        dst.append([ux, uy])

    A = np.asarray(src, dtype=np.float64)
    U = np.asarray(dst, dtype=np.float64)
    coeff, *_ = np.linalg.lstsq(A, U, rcond=None)
    resid = np.hypot(*(A @ coeff - U).T)

    # Inverse: UTM -> PyMuPDF pt
    Uh = np.column_stack([U, np.ones(len(U))])
    inv_coeff, *_ = np.linalg.lstsq(Uh, A[:, :2], rcond=None)

    m_per_pt = float(np.hypot(coeff[0, 0], coeff[0, 1]))
    ft_per_in = m_per_pt * 72.0 / 0.3048006096012192
    W = float(p.rect.width)
    doc.close()
    return {
        "pdf": pdf_path,
        "page_w_pt": W,
        "page_h_pt": H,
        "bbox_pdf": bbox,
        "gpts": gpts,
        "lpts": lpts,
        "pt_to_utm": coeff.tolist(),
        "utm_to_pt": inv_coeff.tolist(),
        "max_resid_m": round(float(resid.max()), 4),
        "m_per_pt": round(m_per_pt, 6),
        "ft_per_in": round(ft_per_in, 2),
    }


def apply_affine(pts, coeff) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    hom = np.column_stack([arr[:, :2], np.ones(len(arr))])
    return hom @ np.asarray(coeff, dtype=np.float64)
