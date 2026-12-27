"""Shared geometry, GeoPDF transform, and IO helpers for the Prospect, ME digitizer."""
from __future__ import annotations
import json
import os
import re
from typing import Iterable
import numpy as np
import pymupdf
from pyproj import Geod, Transformer
from shapely import set_precision
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.ops import transform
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


def read_geopdf_transform(pdf_path: str) -> dict:
    """Extract the 'Tax Map' viewport /BBox, /LPTS, /GPTS from an ArcGIS Pro GeoPDF
    and fit an exact homography/affine transform from PyMuPDF y-down pt -> EPSG:4326 (lon, lat)."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    pw, ph = pg.rect.width, pg.rect.height
    obj = doc.xref_object(pg.xref)

    # Parse the FIRST viewport dict (Name = Tax Map)
    # Grab /BBox, /GPTS, /LPTS from the Tax Map viewport block
    m_vp = re.search(r"/VP\s*\[\s*<<(.*?)>>\s*(?:<<|/Name)", obj, re.S)
    # Safer: extract all /BBox and /GPTS arrays in order
    bboxes = re.findall(r"/BBox\s*\[\s*([^\]]+?)\s*\]", obj)
    gptss = re.findall(r"/GPTS\s*\[\s*([^\]]+?)\s*\]", obj, re.S)
    lptss = re.findall(r"/LPTS\s*\[\s*([^\]]+?)\s*\]", obj, re.S)
    if not bboxes or not gptss:
        raise RuntimeError(f"No GeoPDF /VP found in {pdf_path}")

    bbox = [float(x) for x in bboxes[0].split()]
    gpts = [float(x) for x in gptss[0].split()]
    lpts = [float(x) for x in lptss[0].split()] if lptss else [0, 0, 0, 1, 1, 1, 1, 0]

    bx0, by0, bx1, by1 = bbox
    # Build 4 GCP pairs: (pymupdf_x, pymupdf_y_down) -> (lon, lat)
    src = []
    dst = []
    for k in range(len(gpts) // 2):
        u, v = lpts[2 * k], lpts[2 * k + 1]
        px = bx0 + u * (bx1 - bx0)
        py_up = by0 + v * (by1 - by0)
        py_down = ph - py_up
        lat, lon = gpts[2 * k], gpts[2 * k + 1]
        src.append([px, py_down])
        dst.append([lon, lat])

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    # Fit exact 2D affine in EPSG:26919 (UTM 19N meters) so linear interpolation is sub-cm!
    dst_m = np.asarray([TO_WORK(lon, lat) for lon, lat in dst], dtype=np.float64)
    A = np.column_stack([src[:, 0], src[:, 1], np.ones(len(src))])
    coef_x, _, _, _ = np.linalg.lstsq(A, dst_m[:, 0], rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(A, dst_m[:, 1], rcond=None)
    res_x = np.max(np.abs(A @ coef_x - dst_m[:, 0]))
    res_y = np.max(np.abs(A @ coef_y - dst_m[:, 1]))

    return {
        "page_size_pt": [pw, ph],
        "bbox_yup": bbox,
        "gpts_latlon": gpts,
        "lpts": lpts,
        "utm_coef_x": [float(c) for c in coef_x],
        "utm_coef_y": [float(c) for c in coef_y],
        "fit_max_resid_m": round(float(max(res_x, res_y)), 4),
    }


def pdf_pt_to_utm(x: float, y: float, tf: dict) -> tuple[float, float]:
    cx = tf["utm_coef_x"]
    cy = tf["utm_coef_y"]
    return (cx[0] * x + cx[1] * y + cx[2], cy[0] * x + cy[1] * y + cy[2])


def pdf_pt_to_geo(x: float, y: float, tf: dict) -> tuple[float, float]:
    ux, uy = pdf_pt_to_utm(x, y, tf)
    return TO_GEO(ux, uy)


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
        from shapely.ops import unary_union
        return unary_union([shape(ft["geometry"]) for ft in data["features"] if ft.get("geometry")])
    if data.get("type") == "Feature":
        return shape(data["geometry"])
    return shape(data)
