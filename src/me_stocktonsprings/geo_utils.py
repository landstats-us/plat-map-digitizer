"""Shared geometry, GeoPDF transform (with indirect /Measure dereferencing), and IO helpers."""
from __future__ import annotations
import json
import os
import re
from typing import Iterable
import numpy as np
import pymupdf
from pyproj import Geod, Transformer
from shapely import set_precision
from shapely.geometry import shape, Polygon, MultiPolygon
from shapely.ops import transform, unary_union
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
    """Extract the 'Layers' (main map) viewport /BBox, /LPTS, /GPTS from an ArcGIS GeoPDF.

    Handles indirect `/Measure X 0 R` references and inverted `/BBox` y-ordering
    (`[x0 y_top x1 y_bot]`). Fits an exact 2D affine in EPSG:26919 (UTM 19N meters).
    """
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    pw, ph = pg.rect.width, pg.rect.height
    vp_kind, vp_val = doc.xref_get_key(pg.xref, "VP")
    if vp_kind != "array":
        raise RuntimeError(f"No GeoPDF /VP array found in {pdf_path}")

    # Pick the largest viewport (always the main 'Layers' map frame, not Index/Index2)
    best = None
    for m in re.finditer(r"<<(.*?)>>", vp_val, re.S):
        blk = m.group(1)
        m_bb = re.search(r"/BBox\s*\[\s*([^\]]+?)\s*\]", blk)
        if not m_bb:
            continue
        bbox = [float(x) for x in m_bb.group(1).split()]
        area = abs((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        if best is None or area > best[0]:
            best = (area, bbox, blk)
    if best is None:
        raise RuntimeError(f"No viewport /BBox found in {pdf_path}")
    _, bbox, blk = best

    m_ref = re.search(r"/Measure\s+(\d+)\s+0\s+R", blk)
    ms_text = doc.xref_object(int(m_ref.group(1))) if m_ref else blk

    m_gp = re.search(r"/GPTS\s*\[\s*([^\]]+?)\s*\]", ms_text, re.S)
    m_lp = re.search(r"/LPTS\s*\[\s*([^\]]+?)\s*\]", ms_text, re.S)
    if not m_gp:
        raise RuntimeError(f"No /GPTS found in Measure dict for {pdf_path}")

    gpts = [float(x) for x in m_gp.group(1).split()]
    lpts = [float(x) for x in m_lp.group(1).split()] if m_lp else [0, 1, 0, 0, 1, 0, 1, 1]

    bx0, by0, bx1, by1 = bbox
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
    dst_m = np.asarray([TO_WORK(lon, lat) for lon, lat in dst], dtype=np.float64)
    A = np.column_stack([src[:, 0], src[:, 1], np.ones(len(src))])
    coef_x, _, _, _ = np.linalg.lstsq(A, dst_m[:, 0], rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(A, dst_m[:, 1], rcond=None)
    res_x = np.max(np.abs(A @ coef_x - dst_m[:, 0]))
    res_y = np.max(np.abs(A @ coef_y - dst_m[:, 1]))

    # Compute neatline rect in PyMuPDF y-down coordinates
    vy_a, vy_b = ph - by0, ph - by1
    vp_ydown = [min(bx0, bx1), min(vy_a, vy_b), max(bx0, bx1), max(vy_a, vy_b)]

    return {
        "page_size_pt": [pw, ph],
        "bbox_yup": bbox,
        "vp_ydown": vp_ydown,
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
        return unary_union([shape(ft["geometry"]) for ft in data["features"] if ft.get("geometry")])
    if data.get("type") == "Feature":
        return shape(data["geometry"])
    return shape(data)
