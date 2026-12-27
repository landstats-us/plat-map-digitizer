"""Shared geometry, CRS, I/O, and lot-normalization utilities for Canaan, ME."""
from __future__ import annotations
import json
import math
import os
import re
from typing import Iterable, List, Optional, Tuple

import pyproj
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Polygon,
    mapping,
    shape,
)
from shapely.ops import transform as shp_transform
from shapely.validation import make_valid

import config as C

_T_GEO_TO_WORK = pyproj.Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
_T_WORK_TO_GEO = pyproj.Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True).transform


def to_work(geom):
    return shp_transform(_T_GEO_TO_WORK, geom)


def to_geo(geom):
    return shp_transform(_T_WORK_TO_GEO, geom)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_boundary_work() -> Polygon | MultiPolygon:
    with open(C.BOUNDARY_GEOJSON) as f:
        fc = json.load(f)
    geom = shape(fc["features"][0]["geometry"])
    return make_valid(to_work(geom))


def load_boundary_geo() -> Polygon | MultiPolygon:
    with open(C.BOUNDARY_GEOJSON) as f:
        fc = json.load(f)
    return make_valid(shape(fc["features"][0]["geometry"]))


def read_geojsonl(path: str) -> list[dict]:
    feats = []
    if not os.path.exists(path):
        return feats
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats


def write_geojsonl(path: str, feats: Iterable[dict]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        for ft in feats:
            f.write(json.dumps(ft, separators=(",", ":")) + "\n")


def extract_polygonal(geom) -> Optional[Polygon | MultiPolygon]:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if p.area > 0]
        if not polys:
            return None
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    if isinstance(geom, GeometryCollection):
        polys = []
        for g in geom.geoms:
            pg = extract_polygonal(g)
            if isinstance(pg, Polygon):
                polys.append(pg)
            elif isinstance(pg, MultiPolygon):
                polys.extend(pg.geoms)
        polys = [p for p in polys if p.area > 0]
        if not polys:
            return None
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    return None


def compactness(poly: Polygon) -> float:
    p = poly.length
    if p <= 0:
        return 0.0
    return (4.0 * math.pi * poly.area) / (p * p)


def remove_sliver_holes(
    geom,
    min_area_m2: float = C.HOLE_MIN_AREA_M2,
    min_compact: float = C.HOLE_MIN_COMPACT,
) -> Optional[Polygon | MultiPolygon]:
    """Drop non-parcel interior holes whose area < min_area_m2 OR compactness < min_compact."""
    pg = extract_polygonal(geom)
    if pg is None:
        return None
    polys = [pg] if isinstance(pg, Polygon) else list(pg.geoms)
    cleaned = []
    for p in polys:
        keep_holes = []
        for ring in p.interiors:
            hp = Polygon(ring)
            if hp.area >= min_area_m2 and compactness(hp) >= min_compact:
                keep_holes.append(ring.coords)
        cp = Polygon(p.exterior.coords, keep_holes)
        cp = extract_polygonal(cp)
        if cp is not None:
            if isinstance(cp, Polygon):
                cleaned.append(cp)
            else:
                cleaned.extend(cp.geoms)
    if not cleaned:
        return None
    return cleaned[0] if len(cleaned) == 1 else MultiPolygon(cleaned)


def round_coords_geo(geom, ndigits: int = 7):
    def _rnd(coords):
        return [(round(x, ndigits), round(y, ndigits)) for x, y in coords]

    pg = extract_polygonal(geom)
    if pg is None:
        return None
    polys = [pg] if isinstance(pg, Polygon) else list(pg.geoms)
    out = []
    for p in polys:
        ext = _rnd(p.exterior.coords)
        if len(ext) < 4:
            continue
        ints = []
        for r in p.interiors:
            rr = _rnd(r.coords)
            if len(rr) >= 4:
                ints.append(rr)
        out.append(Polygon(ext, ints))
    if not out:
        return None
    return extract_polygonal(out[0] if len(out) == 1 else MultiPolygon(out))


def norm_map_code(raw: str) -> str:
    """Normalize map code to canonical form: 'U01'->'U1', '001'->'1', '01A'->'1A', '08B'->'8B'."""
    s = re.sub(r"\s+", "", raw.strip().upper())
    m = re.fullmatch(r"U0*(\d+[A-Z]*)", s)
    if m:
        return f"U{m.group(1)}"
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return s


def norm_lot_code(raw: str) -> str:
    """Normalize lot code: strip leading zeros in numeric segments, uppercase, strip -ON suffix."""
    s = re.sub(r"\s+", "", raw.strip().upper())
    s = s.replace("–", "-").replace("—", "-")
    # Strip trailing leased/building-only marker '-ON'
    s = re.sub(r"-ON\d*$", "", s)
    # Normalize each hyphen-separated token
    parts = []
    for tok in s.split("-"):
        if not tok:
            continue
        m = re.fullmatch(r"0*(\d+)([A-Z]*\d*[A-Z]*)", tok)
        if m:
            parts.append(f"{int(m.group(1))}{m.group(2)}")
        else:
            parts.append(tok)
    return "-".join(parts)


def lot_match_variants(lot: str) -> list[str]:
    """Generate normalized matching keys (e.g. '24B1' <-> '24-B1' <-> '24-B-1', '1A' <-> '1-A')."""
    base = norm_lot_code(lot)
    if not base:
        return []
    out = [base]
    # Remove all hyphens
    no_h = base.replace("-", "")
    if no_h not in out:
        out.append(no_h)
    # Insert hyphen between digit->letter and letter->digit
    sp = re.sub(r"(\d)([A-Z])", r"\1-\2", no_h)
    sp = re.sub(r"([A-Z])(\d)", r"\1-\2", sp)
    if sp not in out:
        out.append(sp)
    # Insert hyphen only before first letter group: 24B1 -> 24-B1, 17A -> 17-A
    sp2 = re.sub(r"^(\d+)([A-Z].*)$", r"\1-\2", no_h)
    if sp2 not in out:
        out.append(sp2)
    # Handle leading zero / trailing zero-padded sublot
    return out


def canonical_map_lot(map_code: str, lot_code: str) -> str:
    return f"{norm_map_code(map_code)}-{norm_lot_code(lot_code)}"


def to_multipolygon_json(geom) -> dict:
    pg = extract_polygonal(geom)
    if isinstance(pg, Polygon):
        pg = MultiPolygon([pg])
    return mapping(pg)
