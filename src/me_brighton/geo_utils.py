"""Geometry, CRS, and GeoJSONL helpers for Brighton Plantation, ME."""
from __future__ import annotations
import json
import os
from typing import Iterable
from pyproj import Transformer
from shapely.geometry import shape, mapping, MultiPolygon, Polygon
from shapely.ops import transform, unary_union
from shapely.validation import make_valid
import config as C

M2_PER_ACRE = 4046.8564224
FT2_PER_ACRE = 43560.0

_TO_WORK = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)


def to_work(geom):
    return transform(_TO_WORK.transform, geom)


def to_geo(geom):
    return transform(_TO_GEO.transform, geom)


def area_acres(geom_work) -> float:
    return geom_work.area / M2_PER_ACRE


def clean_polygonal(geom, min_part_m2: float = 1.0):
    """Repair geometry and keep only Polygon/MultiPolygon parts >= min_part_m2."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    parts = []
    def _collect(g):
        if g.is_empty:
            return
        gt = g.geom_type
        if gt == "Polygon":
            if g.area >= min_part_m2:
                parts.append(g)
        elif gt in ("MultiPolygon", "GeometryCollection"):
            for sub in g.geoms:
                _collect(sub)
    _collect(geom)
    if not parts:
        return None
    if len(parts) == 1:
        return MultiPolygon([parts[0]])
    u = unary_union(parts)
    if u.geom_type == "Polygon":
        return MultiPolygon([u])
    polys = [p for p in u.geoms if p.geom_type == "Polygon" and p.area >= min_part_m2]
    return MultiPolygon(polys) if polys else None


def load_boundary_work():
    with open(C.COUSUB_GEO) as f:
        gj = json.load(f)
    geom = unary_union([shape(ft["geometry"]) for ft in gj["features"]])
    return to_work(geom)


def load_boundary_geo():
    with open(C.COUSUB_GEO) as f:
        gj = json.load(f)
    return unary_union([shape(ft["geometry"]) for ft in gj["features"]])


def load_tiger_edges_work():
    with open(C.TIGER_EDGES_GEO) as f:
        gj = json.load(f)
    out = []
    for ft in gj["features"]:
        g = to_work(shape(ft["geometry"]))
        out.append((ft["properties"], g))
    return out


def load_overture_water_work():
    if not os.path.exists(C.OVERTURE_WATER_GEO) or os.path.getsize(C.OVERTURE_WATER_GEO) < 20:
        return []
    with open(C.OVERTURE_WATER_GEO) as f:
        gj = json.load(f)
    out = []
    for ft in gj.get("features", []):
        if ft.get("geometry"):
            out.append((ft["properties"], to_work(shape(ft["geometry"]))))
    return out


def write_geojsonl(path: str, features: Iterable[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")


def read_geojsonl(path: str) -> list[dict]:
    feats = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    return feats


def geom_to_geojson(geom) -> dict:
    return mapping(geom)


def canonical_map_lot(map_num: str, lot_str: str) -> str:
    """Normalize a map/lot identifier into Brighton's MM-LL-SS-SS-like canonical key or concise parcelid."""
    m = str(int(map_num))
    l = lot_str.strip().upper().replace(" ", "")
    return f"{m}-{l}"


def id_to_parcelid(raw_id: str) -> tuple[str, str, str]:
    """Convert '01-05-04-01' -> ('01-05-04-01', '1', '5-4-1') (drops trailing -00 segments)."""
    parts = raw_id.strip().upper().split("-")
    m = str(int(parts[0]))
    rest = parts[1:]
    while len(rest) > 1 and rest[-1] == "00":
        rest.pop()
    lot_norm = "-".join(str(int(p)) if p.isdigit() else p for p in rest)
    return raw_id.strip().upper(), m, lot_norm
