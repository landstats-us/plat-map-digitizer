"""TIGER reference & ground-control utilities for the Town of Waldo, ME (2302779480).

Provides:
  * Town-boundary analysis in EPSG:26919 (geodesic area, UTM bbox, perimeter,
    and exact bearings/lengths of the major straight town-line sides).
  * Edge analysis across roads, rails, and hydrography inside Waldo (and
    notable neighboring roads in the padded TIGER tile).
  * Road/rail boundary-crossing ground-control points.
  * Fast rasterization of Waldo's TIGER boundary + roads + rails onto a
    north-up UTM 19N grid with Euclidean distance transforms (in meters)
    for instant chamfer matching.

Coordinate convention for ``build_reference_grid``:
  * ``origin_e``: west edge easting of column 0 (m, EPSG:26919).
  * ``origin_n``: north edge northing of row 0 (m, EPSG:26919).
  * Pixel center ``(row, col)`` maps to:
        easting  = origin_e + (col + 0.5) * res
        northing = origin_n - (row + 0.5) * res
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
import sys
import time
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.ops import transform as shp_transform

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

import config as C
import geo_utils as G

ACRES_PER_M2 = G.ACRES_PER_M2
SQMI_PER_M2 = 1.0 / 2_589_988.110336

# Macro straight-side definitions indexed on Waldo's CW EPSG:26919 ring starting
# at the westernmost vertex (v0 = -69.1600139, 44.4698345). Neighbor names are
# assigned by compass side and verified road crossings.
_KNOWN_ABUTTERS = [
    (80.3, "W/WNW stub (Morrill / Knox corner)"),
    (52.5, "NW side 1 (Knox)"),
    (49.7, "NW side 2 (Knox / Brooks)"),
    (43.1, "N/NW side (Brooks)"),
    (132.7, "NE side (Swanville)"),
    (191.1, "E side N (Swanville)"),
    (168.8, "E side S1 (Swanville)"),
    (163.9, "E side S2 (Swanville)"),
    (237.5, "S/SE side (Belfast)"),
    (323.3, "SW/W side (Morrill)"),
]


def bearing_deg_cw_north(p0: tuple[float, float] | np.ndarray,
                         p1: tuple[float, float] | np.ndarray) -> float:
    """Return azimuth from ``p0`` to ``p1`` in degrees clockwise from north [0, 360)."""
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    return math.degrees(math.atan2(dx, dy)) % 360.0


def _label_side(bearing_deg: float, start_xy: np.ndarray, end_xy: np.ndarray,
                bbox: tuple[float, float, float, float]) -> str:
    """Return a concise compass/neighbor label for a boundary side."""
    # Check close match to Waldo's documented TIGER sides first.
    best = None
    best_diff = 999.0
    for ref_brg, label in _KNOWN_ABUTTERS:
        d = abs(((bearing_deg - ref_brg + 180.0) % 360.0) - 180.0)
        if d < best_diff:
            best_diff = d
            best = label
    if best is not None and best_diff <= 4.0:
        return best

    cx = 0.5 * (start_xy[0] + end_xy[0]) - 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (start_xy[1] + end_xy[1]) - 0.5 * (bbox[1] + bbox[3])
    ang = math.degrees(math.atan2(cx, cy)) % 360.0
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return f"{dirs[int((ang + 22.5) // 45.0) % 8]} side"


def _orient_ring_cw(coords: np.ndarray) -> np.ndarray:
    """Return unique ring vertices ordered clockwise starting at westernmost point."""
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area > 0:
        pts = pts[::-1].copy()
    west_idx = int(np.argmin(pts[:, 0]))
    if west_idx != 0:
        pts = np.roll(pts, -west_idx, axis=0)
    return pts


def _fit_side_metrics(pts: np.ndarray) -> dict[str, Any]:
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    chord_len = float(np.hypot(v[0], v[1]))
    diffs = np.diff(pts, axis=0)
    path_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if len(diffs) else 0.0
    brg = bearing_deg_cw_north(p0, p1)
    rev_brg = (brg + 180.0) % 360.0

    if chord_len > 0 and len(pts) > 2:
        u = v / chord_len
        rel = pts - p0
        perp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        max_dev = float(perp.max())
        rms_dev = float(np.sqrt(np.mean(perp ** 2)))
    else:
        max_dev = 0.0
        rms_dev = 0.0

    if len(pts) >= 2:
        centered = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        d = vt[0]
        if d[0] * v[0] + d[1] * v[1] < 0:
            d = -d
        tls_brg = math.degrees(math.atan2(float(d[0]), float(d[1]))) % 360.0
    else:
        tls_brg = brg

    return {
        "start_utm": (float(p0[0]), float(p0[1])),
        "end_utm": (float(p1[0]), float(p1[1])),
        "n_vertices": int(len(pts)),
        "chord_length_m": chord_len,
        "path_length_m": path_len,
        "bearing_deg": brg,
        "reverse_bearing_deg": rev_brg,
        "tls_bearing_deg": tls_brg,
        "max_deviation_m": max_dev,
        "rms_deviation_m": rms_dev,
    }


def _match_vertex_indices(ring: np.ndarray, simplified: np.ndarray) -> list[int]:
    idxs: list[int] = []
    start = 0
    n = len(ring)
    for pt in simplified:
        # Search forward with wrap-around for exact vertex match (simplify keeps originals).
        best_i = start % n
        best_d = float("inf")
        for offset in range(n):
            i = (start + offset) % n
            d = float(np.hypot(ring[i, 0] - pt[0], ring[i, 1] - pt[1]))
            if d < best_d:
                best_d = d
                best_i = i
            if d < 1e-6:
                break
        idxs.append(best_i)
        start = best_i
    return idxs


def _span_points(ring: np.ndarray, i0: int, i1: int) -> np.ndarray:
    n = len(ring)
    pts = []
    i = i0 % n
    end = i1 % n
    while True:
        pts.append(ring[i])
        if i == end:
            break
        i = (i + 1) % n
    return np.asarray(pts, dtype=np.float64)


def analyze_boundary(simplify_tol_m: float = 30.0) -> dict[str, Any]:
    """Analyze ``waldo_boundary.geojson`` in WGS84 and EPSG:26919.

    Returns a dictionary containing source properties, exact geodesic area and
    perimeter, UTM 19N planar area and bbox, and detailed straight-side metrics
    (bearings in degrees CW from north, chord/path lengths, TLS fit, deviations).
    """
    with open(C.COUSUB_GEO) as f:
        fc = json.load(f)
    props = dict(fc["features"][0].get("properties") or {})
    geom_geo = G.load_cousub_geo()
    geom_utm = G.load_cousub_utm()

    geod_area_m2, geod_perim_m = G._geod.geometry_area_perimeter(geom_geo)
    geod_area_m2 = abs(geod_area_m2)
    geod_perim_m = abs(geod_perim_m)
    min_e, min_n, max_e, max_n = geom_utm.bounds
    bbox = (float(min_e), float(min_n), float(max_e), float(max_n))

    ring = _orient_ring_cw(np.asarray(geom_utm.exterior.coords, dtype=np.float64))
    simp_geom = geom_utm.simplify(simplify_tol_m, preserve_topology=True)
    simp_ring = _orient_ring_cw(np.asarray(simp_geom.exterior.coords, dtype=np.float64))
    corner_idxs = _match_vertex_indices(ring, simp_ring)

    sides: list[dict[str, Any]] = []
    k = len(corner_idxs)
    for j in range(k):
        i0 = corner_idxs[j]
        i1 = corner_idxs[(j + 1) % k]
        pts = _span_points(ring, i0, i1)
        m = _fit_side_metrics(pts)
        m["vertex_start"] = int(i0)
        m["vertex_end"] = int(i1)
        m["label"] = _label_side(m["bearing_deg"], pts[0], pts[-1], bbox)
        sides.append(m)

    # Also compute coarse macro sides (150 m tolerance) for quick rotation seeding.
    macro_geom = geom_utm.simplify(150.0, preserve_topology=True)
    macro_ring = _orient_ring_cw(np.asarray(macro_geom.exterior.coords, dtype=np.float64))
    macro_idxs = _match_vertex_indices(ring, macro_ring)
    macro_sides: list[dict[str, Any]] = []
    mk = len(macro_idxs)
    for j in range(mk):
        i0 = macro_idxs[j]
        i1 = macro_idxs[(j + 1) % mk]
        pts = _span_points(ring, i0, i1)
        m = _fit_side_metrics(pts)
        m["vertex_start"] = int(i0)
        m["vertex_end"] = int(i1)
        m["label"] = _label_side(m["bearing_deg"], pts[0], pts[-1], bbox)
        macro_sides.append(m)

    return {
        "properties": props,
        "crs": C.CRS_WORK,
        "geodesic_area_m2": float(geod_area_m2),
        "geodesic_area_acres": float(geod_area_m2 * ACRES_PER_M2),
        "geodesic_area_sqmi": float(geod_area_m2 * SQMI_PER_M2),
        "geodesic_perimeter_m": float(geod_perim_m),
        "utm_area_m2": float(geom_utm.area),
        "utm_perimeter_m": float(geom_utm.exterior.length),
        "utm_bbox": bbox,
        "extent_e_m": float(max_e - min_e),
        "extent_n_m": float(max_n - min_n),
        "vertex_count": int(len(ring)),
        "simplify_tol_m": float(simplify_tol_m),
        "sides": sides,
        "macro_sides": macro_sides,
    }


def _classify_edge(props: dict[str, Any]) -> str:
    if props.get("railflg") == "Y":
        return "rail"
    if props.get("roadflg") == "Y":
        return "road"
    if props.get("hydroflg") == "Y":
        return "hydro"
    return "other"


def analyze_edges(include_outside: bool = True) -> dict[str, Any]:
    """Summarize all distinct TIGER ``fullname``s inside Waldo by feature class."""
    bdy = G.load_cousub_utm()
    edges = G.load_edges_utm(kind="all")

    buckets: dict[str, dict[str, dict[str, Any]]] = {
        "road": defaultdict(lambda: {"length_inside_m": 0.0, "length_total_m": 0.0,
                                     "feature_count": 0, "mtfccs": set()}),
        "rail": defaultdict(lambda: {"length_inside_m": 0.0, "length_total_m": 0.0,
                                     "feature_count": 0, "mtfccs": set()}),
        "hydro": defaultdict(lambda: {"length_inside_m": 0.0, "length_total_m": 0.0,
                                      "feature_count": 0, "mtfccs": set()}),
        "other": defaultdict(lambda: {"length_inside_m": 0.0, "length_total_m": 0.0,
                                      "feature_count": 0, "mtfccs": set()}),
    }

    for props, geom in edges:
        cls = _classify_edge(props)
        name = props.get("fullname") or "(unnamed)"
        mtfcc = props.get("mtfcc") or ""
        rec = buckets[cls][name]
        rec["length_total_m"] += float(geom.length)
        inter = geom.intersection(bdy)
        if not inter.is_empty:
            rec["length_inside_m"] += float(inter.length)
        rec["feature_count"] += 1
        if mtfcc:
            rec["mtfccs"].add(mtfcc)

    inside: dict[str, list[dict[str, Any]]] = {}
    outside_only: dict[str, list[dict[str, Any]]] = {}
    totals_inside_m: dict[str, float] = {}

    for cls, table in buckets.items():
        in_rows = []
        out_rows = []
        for name, rec in table.items():
            entry = {
                "fullname": name,
                "length_inside_m": round(rec["length_inside_m"], 2),
                "length_total_m": round(rec["length_total_m"], 2),
                "feature_count": rec["feature_count"],
                "mtfcc": sorted(rec["mtfccs"]),
            }
            if rec["length_inside_m"] > 0:
                in_rows.append(entry)
            elif include_outside:
                out_rows.append(entry)
        in_rows.sort(key=lambda r: (-r["length_inside_m"], r["fullname"]))
        out_rows.sort(key=lambda r: (-r["length_total_m"], r["fullname"]))
        inside[cls] = in_rows
        outside_only[cls] = out_rows
        totals_inside_m[cls] = round(sum(r["length_inside_m"] for r in in_rows), 2)

    return {
        "feature_count_total": len(edges),
        "totals_inside_m": totals_inside_m,
        "inside": inside,
        "outside_only": outside_only if include_outside else {},
    }


def summarize_addresses() -> dict[str, Any]:
    """Summarize road-name counts from ``waldo_addresses.geojson``."""
    addrs = G.load_addresses_utm()
    counts = Counter((p.get("road") or "(none)").strip() for p, _ in addrs)
    return {
        "total": len(addrs),
        "roads": [{"road": r, "count": n} for r, n in counts.most_common()],
    }


def find_boundary_crossings() -> list[dict[str, Any]]:
    """Return named road/rail crossings of Waldo's EPSG:26919 boundary."""
    bdy = G.load_cousub_utm()
    ring_coords = _orient_ring_cw(np.asarray(bdy.exterior.coords, dtype=np.float64))
    ring_line = LineString(np.vstack([ring_coords, ring_coords[0]]))
    seen: set[tuple[str, int, int]] = set()
    crossings: list[dict[str, Any]] = []

    for props, geom in G.load_edges_utm(kind="all"):
        cls = _classify_edge(props)
        if cls not in ("road", "rail"):
            continue
        name = props.get("fullname")
        if not name:
            continue
        inter = geom.intersection(ring_line)
        if inter.is_empty:
            continue
        pts = []
        if inter.geom_type == "Point":
            pts = [inter]
        elif hasattr(inter, "geoms"):
            pts = [sg for sg in inter.geoms if sg.geom_type == "Point"]
        for pt in pts:
            key = (name, round(pt.x), round(pt.y))
            if key in seen:
                continue
            seen.add(key)
            crossings.append({
                "fullname": name,
                "kind": cls,
                "mtfcc": props.get("mtfcc") or "",
                "cum_dist_m": round(float(ring_line.project(pt)), 1),
                "easting": round(float(pt.x), 2),
                "northing": round(float(pt.y), 2),
            })

    crossings.sort(key=lambda r: (r["cum_dist_m"], r["fullname"]))
    return crossings


def utm_to_rc(easting: float | np.ndarray, northing: float | np.ndarray,
              origin_e: float, origin_n: float, res: float):
    """Convert EPSG:26919 (easting, northing) to fractional raster (row, col)."""
    col = (easting - origin_e) / res - 0.5
    row = (origin_n - northing) / res - 0.5
    return row, col


def rc_to_utm(row: float | np.ndarray, col: float | np.ndarray,
              origin_e: float, origin_n: float, res: float):
    """Convert raster pixel center (row, col) to EPSG:26919 (easting, northing)."""
    easting = origin_e + (col + 0.5) * res
    northing = origin_n - (row + 0.5) * res
    return easting, northing


def _iter_lines(geom):
    if geom.is_empty:
        return
    gt = geom.geom_type
    if gt in ("LineString", "LinearRing"):
        yield geom
    elif gt in ("MultiLineString", "GeometryCollection"):
        for sg in geom.geoms:
            yield from _iter_lines(sg)


def _utm_coords_to_px(coords: np.ndarray, origin_e: float, origin_n: float,
                      res: float) -> np.ndarray:
    cols = np.rint((coords[:, 0] - origin_e) / res - 0.5).astype(np.int32)
    rows = np.rint((origin_n - coords[:, 1]) / res - 0.5).astype(np.int32)
    return np.column_stack([cols, rows])


def _rasterize_lines(mask: np.ndarray, geoms, origin_e: float, origin_n: float,
                     res: float, clip_box) -> int:
    count = 0
    for g in geoms:
        clipped = g.intersection(clip_box)
        if clipped.is_empty:
            continue
        for ls in _iter_lines(clipped):
            coords = np.asarray(ls.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            pts = _utm_coords_to_px(coords[:, :2], origin_e, origin_n, res)
            cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=1)
            count += 1
    return count


def build_reference_grid(resolution_m: float = 2.0, pad_m: float = 1500.0,
                         include_rails: bool = True):
    """Rasterize Waldo's TIGER boundary + roads + rails onto a UTM 19N grid.

    Parameters
    ----------
    resolution_m : float
        Pixel spacing in meters (default ``2.0`` m/px).
    pad_m : float
        Padding around Waldo's EPSG:26919 bounding box in meters (default ``1500.0`` m).
    include_rails : bool
        Include TIGER rail lines (``railflg == 'Y'``) in ``dt_roads`` and
        ``dt_combined`` (default ``True``).

    Returns
    -------
    tuple
        ``(origin_e, origin_n, res, dt_boundary, dt_roads, dt_combined, boundary_mask)``
        where:
          * ``origin_e`` (float): west edge easting (m, EPSG:26919)
          * ``origin_n`` (float): north edge northing (m, EPSG:26919)
          * ``res`` (float): grid resolution (m/px)
          * ``dt_boundary`` (float32, H×W): Euclidean distance (m) to town boundary
          * ``dt_roads`` (float32, H×W): Euclidean distance (m) to roads (+ rails)
          * ``dt_combined`` (float32, H×W): Euclidean distance (m) to union of
            boundary + roads (+ rails)
          * ``boundary_mask`` (bool, H×W): True inside Waldo town polygon
    """
    res = float(resolution_m)
    if res <= 0:
        raise ValueError("resolution_m must be > 0")
    if pad_m < 0:
        raise ValueError("pad_m must be >= 0")

    bdy = G.load_cousub_utm()
    min_e, min_n, max_e, max_n = bdy.bounds

    origin_e = float(math.floor((min_e - pad_m) / res) * res)
    origin_n = float(math.ceil((max_n + pad_m) / res) * res)
    width = int(math.ceil((max_e + pad_m - origin_e) / res))
    height = int(math.ceil((origin_n - (min_n - pad_m)) / res))

    clip_box = box(origin_e, origin_n - height * res, origin_e + width * res, origin_n)

    # Boundary outline mask + filled interior mask.
    bdy_edge_mask = np.zeros((height, width), dtype=np.uint8)
    bdy_fill_mask = np.zeros((height, width), dtype=np.uint8)
    ext_coords = np.asarray(bdy.exterior.coords, dtype=np.float64)
    ext_px = _utm_coords_to_px(ext_coords[:, :2], origin_e, origin_n, res)
    cv2.fillPoly(bdy_fill_mask, [ext_px], color=1)
    for interior in bdy.interiors:
        hole_px = _utm_coords_to_px(np.asarray(interior.coords, dtype=np.float64)[:, :2],
                                    origin_e, origin_n, res)
        cv2.fillPoly(bdy_fill_mask, [hole_px], color=0)
    cv2.polylines(bdy_edge_mask, [ext_px], isClosed=True, color=1, thickness=1)
    for interior in bdy.interiors:
        hole_px = _utm_coords_to_px(np.asarray(interior.coords, dtype=np.float64)[:, :2],
                                    origin_e, origin_n, res)
        cv2.polylines(bdy_edge_mask, [hole_px], isClosed=True, color=1, thickness=1)

    # Roads (+ optional rails) mask.
    road_mask = np.zeros((height, width), dtype=np.uint8)
    road_geoms = []
    for props, geom in G.load_edges_utm(kind="all"):
        if props.get("roadflg") == "Y" or (include_rails and props.get("railflg") == "Y"):
            road_geoms.append(geom)
    _rasterize_lines(road_mask, road_geoms, origin_e, origin_n, res, clip_box)

    # Exact Euclidean distance transforms in meters.
    dt_boundary = cv2.distanceTransform(
        np.ascontiguousarray(1 - bdy_edge_mask),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    ) * np.float32(res)
    dt_roads = cv2.distanceTransform(
        np.ascontiguousarray(1 - road_mask),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    ) * np.float32(res)
    dt_combined = np.minimum(dt_boundary, dt_roads)
    boundary_mask = bdy_fill_mask.astype(bool)

    return origin_e, origin_n, res, dt_boundary, dt_roads, dt_combined, boundary_mask


def _format_report(bdy: dict[str, Any], edges: dict[str, Any],
                   addrs: dict[str, Any], crossings: list[dict[str, Any]],
                   grid_info: dict[str, Any] | None) -> str:
    lines: list[str] = []
    props = bdy["properties"]
    min_e, min_n, max_e, max_n = bdy["utm_bbox"]
    lines.append(f"=== WALDO, ME TIGER CONTROL ({props.get('cosbidfp', C.COSUBFP)}) ===")
    lines.append(f"CRS: {bdy['crs']}")
    lines.append(
        f"Geodesic area: {bdy['geodesic_area_m2']:,.2f} m^2 "
        f"({bdy['geodesic_area_acres']:,.2f} ac, {bdy['geodesic_area_sqmi']:.4f} sq mi)"
    )
    lines.append(
        f"TIGER aland/awater: {props.get('aland', 0):,} / {props.get('awater', 0):,} m^2 "
        f"(sum={props.get('aland', 0) + props.get('awater', 0):,} m^2)"
    )
    lines.append(f"UTM 19N planar area: {bdy['utm_area_m2']:,.2f} m^2")
    lines.append(
        f"Perimeter: {bdy['geodesic_perimeter_m']:,.2f} m geodesic "
        f"({bdy['utm_perimeter_m']:,.2f} m UTM)  vertices={bdy['vertex_count']}"
    )
    lines.append(
        f"UTM bbox (E, N): ({min_e:,.2f}, {min_n:,.2f}) to ({max_e:,.2f}, {max_n:,.2f})  "
        f"extent={bdy['extent_e_m']:,.2f} x {bdy['extent_n_m']:,.2f} m"
    )

    lines.append(f"\n--- Major Straight Town-Boundary Sides (CW from W corner, tol={bdy['simplify_tol_m']:.0f} m) ---")
    for s in bdy["sides"]:
        lines.append(
            f"  v[{s['vertex_start']:3d}..{s['vertex_end']:3d}]  "
            f"brg={s['bearing_deg']:6.2f} deg (rev {s['reverse_bearing_deg']:6.2f}, tls {s['tls_bearing_deg']:6.2f})  "
            f"chord={s['chord_length_m']:7.1f} m  max_dev={s['max_deviation_m']:4.1f} m  "
            f"rms={s['rms_deviation_m']:4.1f} m  {s['label']}"
        )

    lines.append("\n--- Macro Town-Boundary Sides (tol=150 m) ---")
    for s in bdy["macro_sides"]:
        lines.append(
            f"  v[{s['vertex_start']:3d}..{s['vertex_end']:3d}]  "
            f"brg={s['bearing_deg']:6.2f} deg (rev {s['reverse_bearing_deg']:6.2f})  "
            f"chord={s['chord_length_m']:7.1f} m  max_dev={s['max_deviation_m']:5.1f} m  {s['label']}"
        )

    lines.append("\n--- Named Road/Rail Boundary Crossings ---")
    for c in crossings:
        lines.append(
            f"  cum={c['cum_dist_m']:8.1f} m  ({c['easting']:10.2f}, {c['northing']:11.2f})  "
            f"[{c['kind']}/{c['mtfcc']}]  {c['fullname']}"
        )

    lines.append(f"\n--- TIGER Edges Inside Waldo ({edges['feature_count_total']} total features in file) ---")
    for cls in ("road", "rail", "hydro", "other"):
        rows = edges["inside"][cls]
        if not rows:
            continue
        lines.append(
            f"\n[{cls.upper()}] {len(rows)} distinct names inside Waldo  "
            f"total_inside={edges['totals_inside_m'][cls]:,.1f} m"
        )
        for r in rows:
            lines.append(
                f"  {r['fullname']:32s} in={r['length_inside_m']:8.1f} m  "
                f"all={r['length_total_m']:8.1f} m  n={r['feature_count']:3d}  "
                f"mtfcc={','.join(r['mtfcc'])}"
            )

    notable_out = [
        r for r in edges["outside_only"].get("road", [])
        if r["fullname"] in {
            "State Rte 203", "Veterans Hwy", "S Main St", "N Main St",
            "Town House Rd", "Webster Rd", "Aka Webster Rd",
        }
    ]
    if notable_out:
        lines.append("\n[NEARBY ROADS OUTSIDE BOUNDARY]")
        for r in notable_out:
            lines.append(
                f"  {r['fullname']:32s} all={r['length_total_m']:8.1f} m  "
                f"n={r['feature_count']:3d}  mtfcc={','.join(r['mtfcc'])}"
            )

    lines.append(f"\n--- Address Road Names ({addrs['total']} points) ---")
    for r in addrs["roads"]:
        lines.append(f"  {r['road']:28s} {r['count']:4d}")

    if grid_info is not None:
        lines.append("\n--- Chamfer Reference Grid ---")
        lines.append(
            f"  shape={grid_info['height']} x {grid_info['width']} px  "
            f"res={grid_info['res']:.2f} m/px  pad={grid_info['pad_m']:.1f} m  "
            f"rails={'on' if grid_info['include_rails'] else 'off'}"
        )
        lines.append(
            f"  origin_e={grid_info['origin_e']:,.2f} m  origin_n={grid_info['origin_n']:,.2f} m"
        )
        lines.append(
            f"  dt_boundary: dtype={grid_info['dt_boundary_dtype']} "
            f"min={grid_info['dt_boundary_min']:.2f} m max={grid_info['dt_boundary_max']:.2f} m"
        )
        lines.append(
            f"  dt_roads:    dtype={grid_info['dt_roads_dtype']} "
            f"min={grid_info['dt_roads_min']:.2f} m max={grid_info['dt_roads_max']:.2f} m"
        )
        lines.append(
            f"  dt_combined: dtype={grid_info['dt_combined_dtype']} "
            f"min={grid_info['dt_combined_min']:.2f} m max={grid_info['dt_combined_max']:.2f} m"
        )
        lines.append(
            f"  boundary_mask: dtype={grid_info['mask_dtype']} "
            f"inside_px={grid_info['mask_inside_px']:,} "
            f"area={grid_info['mask_area_m2']:,.0f} m^2"
        )
        lines.append(
            f"  memory={grid_info['memory_mb']:.1f} MB  elapsed={grid_info['elapsed_s']:.2f} s"
        )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Waldo, ME TIGER reference control data.")
    ap.add_argument("--res", type=float, default=2.0, help="Reference grid resolution in m/px (default: 2.0)")
    ap.add_argument("--pad", type=float, default=1500.0, help="Padding around Waldo bbox in m (default: 1500.0)")
    ap.add_argument("--simplify-tol", type=float, default=30.0,
                    help="Douglas-Peucker tolerance in m for straight-side extraction (default: 30.0)")
    ap.add_argument("--no-rails", action="store_true", help="Exclude rails from dt_roads/dt_combined")
    ap.add_argument("--skip-grid", action="store_true", help="Skip building the reference raster grid")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary instead of text")
    args = ap.parse_args(argv)

    bdy = analyze_boundary(simplify_tol_m=args.simplify_tol)
    edges = analyze_edges(include_outside=True)
    addrs = summarize_addresses()
    crossings = find_boundary_crossings()

    grid_info = None
    if not args.skip_grid:
        t0 = time.perf_counter()
        origin_e, origin_n, res, dt_b, dt_r, dt_c, mask = build_reference_grid(
            resolution_m=args.res,
            pad_m=args.pad,
            include_rails=not args.no_rails,
        )
        elapsed = time.perf_counter() - t0
        inside_px = int(mask.sum())
        mem_bytes = dt_b.nbytes + dt_r.nbytes + dt_c.nbytes + mask.nbytes
        grid_info = {
            "origin_e": origin_e,
            "origin_n": origin_n,
            "res": res,
            "pad_m": args.pad,
            "include_rails": not args.no_rails,
            "height": int(dt_b.shape[0]),
            "width": int(dt_b.shape[1]),
            "dt_boundary_dtype": str(dt_b.dtype),
            "dt_boundary_min": float(dt_b.min()),
            "dt_boundary_max": float(dt_b.max()),
            "dt_roads_dtype": str(dt_r.dtype),
            "dt_roads_min": float(dt_r.min()),
            "dt_roads_max": float(dt_r.max()),
            "dt_combined_dtype": str(dt_c.dtype),
            "dt_combined_min": float(dt_c.min()),
            "dt_combined_max": float(dt_c.max()),
            "mask_dtype": str(mask.dtype),
            "mask_inside_px": inside_px,
            "mask_area_m2": float(inside_px * res * res),
            "memory_mb": mem_bytes / (1024.0 * 1024.0),
            "elapsed_s": elapsed,
        }

    if args.json:
        print(json.dumps({
            "boundary": bdy,
            "edges": edges,
            "addresses": addrs,
            "crossings": crossings,
            "grid": grid_info,
        }, indent=2))
    else:
        print(_format_report(bdy, edges, addrs, crossings, grid_info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
