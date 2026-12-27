"""Geometry and GeoPDF transformation utilities for New Canada, Maine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

import pyproj
import pymupdf
from osgeo import gdal
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping, shape
from shapely.ops import transform, unary_union
from shapely.validation import make_valid

from .config import M2_PER_ACRE, OUT_CRS, UTM_CRS

gdal.UseExceptions()


def get_page_geotransform(pdf_path: Path, page_1idx: int) -> tuple[float, ...]:
    """Return GDAL affine GeoTransform (a, b, c, d, e, f) for a 1-indexed GeoPDF page."""
    ds = gdal.Open(f"PDF:{page_1idx}:{pdf_path}")
    if ds is None:
        raise RuntimeError(f"GDAL failed to open PDF:{page_1idx}:{pdf_path}")
    gt = ds.GetGeoTransform()
    ds = None
    return gt


def make_pt_transform(gt: tuple[float, ...]) -> Callable[[float, float], tuple[float, float]]:
    """Map PyMuPDF page coordinates (x, y top-down pts) to EPSG:26919 meters."""
    a, b, c, d, e, f = gt
    return lambda x, y: (a + b * x + c * y, d + e * x + f * y)


def _sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 16,
) -> list[tuple[float, float]]:
    pts = []
    for k in range(steps + 1):
        t = k / steps
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def drawing_items_to_rings(
    items: list,
    tx: Callable[[float, float], tuple[float, float]],
    bez_steps: int = 16,
    join_tol: float = 1e-3,
) -> list[list[tuple[float, float]]]:
    """Convert PyMuPDF drawing items into coordinate polylines/rings in target CRS."""
    rings: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def flush():
        nonlocal cur
        if len(cur) >= 2:
            rings.append(cur)
        cur = []

    for it in items:
        op = it[0]
        if op == "l":
            p0 = tx(it[1].x, it[1].y)
            p1 = tx(it[2].x, it[2].y)
            if not cur or abs(cur[-1][0] - p0[0]) > join_tol or abs(cur[-1][1] - p0[1]) > join_tol:
                flush()
                cur = [p0, p1]
            else:
                cur.append(p1)
        elif op == "re":
            r = it[1]
            flush()
            pts = [tx(r.x0, r.y0), tx(r.x1, r.y0), tx(r.x1, r.y1), tx(r.x0, r.y1)]
            pts.append(pts[0])
            rings.append(pts)
        elif op == "qu":
            q = it[1]
            flush()
            pts = [tx(q.ul.x, q.ul.y), tx(q.ur.x, q.ur.y), tx(q.lr.x, q.lr.y), tx(q.ll.x, q.ll.y)]
            pts.append(pts[0])
            rings.append(pts)
        elif op == "c":
            p0 = tx(it[1].x, it[1].y)
            p1 = tx(it[2].x, it[2].y)
            p2 = tx(it[3].x, it[3].y)
            p3 = tx(it[4].x, it[4].y)
            bpts = _sample_cubic_bezier(p0, p1, p2, p3, steps=bez_steps)
            if not cur or abs(cur[-1][0] - p0[0]) > join_tol or abs(cur[-1][1] - p0[1]) > join_tol:
                flush()
                cur = bpts
            else:
                cur.extend(bpts[1:])
    flush()
    return rings


def drawing_to_polygon(
    drawing: dict,
    tx: Callable[[float, float], tuple[float, float]],
    bez_steps: int = 16,
    min_area: float = 0.01,
):
    """Convert a PyMuPDF closed vector drawing into a valid Polygon/MultiPolygon via even-odd rule."""
    rings = drawing_items_to_rings(drawing["items"], tx, bez_steps=bez_steps)
    polys = []
    for r in rings:
        if len(r) < 3:
            continue
        if r[0] != r[-1]:
            r = r + [r[0]]
        if len(r) < 4:
            continue
        pg = make_valid(Polygon(r))
        pg = extract_polygonal(pg)
        if pg is not None and pg.area >= min_area:
            polys.append(pg)
    if not polys:
        return None
    out = polys[0]
    for pg in polys[1:]:
        out = out.symmetric_difference(pg)
    return extract_polygonal(make_valid(out), min_area=min_area)


def drawing_to_lines(
    drawing: dict,
    tx: Callable[[float, float], tuple[float, float]],
    bez_steps: int = 12,
) -> list[LineString]:
    """Convert a PyMuPDF vector drawing into LineString segments."""
    rings = drawing_items_to_rings(drawing["items"], tx, bez_steps=bez_steps)
    lines = []
    for r in rings:
        if len(r) >= 2:
            ls = LineString(r)
            if ls.length > 0.01:
                lines.append(ls)
    return lines


def extract_polygonal(geom, min_area: float = 0.01):
    """Extract only Polygon/MultiPolygon parts above min_area, returning None if empty."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area >= min_area else None
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area >= min_area]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)
    if hasattr(geom, "geoms"):
        parts = []
        for sub in geom.geoms:
            p = extract_polygonal(sub, min_area=min_area)
            if p is None:
                continue
            if isinstance(p, Polygon):
                parts.append(p)
            else:
                parts.extend(p.geoms)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return None


def to_multipolygon(geom, min_area: float = 0.0) -> MultiPolygon:
    """Normalize Polygon or MultiPolygon geometry to MultiPolygon."""
    p = extract_polygonal(make_valid(geom), min_area=min_area)
    if p is None:
        raise ValueError("Geometry has no polygonal area")
    if isinstance(p, Polygon):
        return MultiPolygon([p])
    return p


def reproject_geom(geom, src_crs: str, dst_crs: str):
    transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True).transform
    return transform(transformer, geom)


def load_boundary_utm(boundary_path: Path):
    fc = json.loads(boundary_path.read_text())
    geom = unary_union([shape(f["geometry"]) for f in fc["features"]])
    return make_valid(reproject_geom(geom, OUT_CRS, UTM_CRS))


def area_acres(geom_utm) -> float:
    return geom_utm.area / M2_PER_ACRE


def write_geojson(path: Path, features: Iterable[dict], crs_name: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fc = {"type": "FeatureCollection", "features": list(features)}
    if crs_name and crs_name != "EPSG:4326":
        fc["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{crs_name.split(':')[1]}"}}
    path.write_text(json.dumps(fc, indent=2))
