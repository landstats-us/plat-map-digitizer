"""Geometry and ID normalization helpers for Moose River, ME."""
from __future__ import annotations
import json
import os
from typing import Iterable
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform, unary_union
import config as C

M2_PER_ACRE = 4046.8564224

_TO_WORK = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_TO_GEO = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)


def to_work(geom):
    return transform(_TO_WORK.transform, geom)


def to_geo(geom):
    return transform(_TO_GEO.transform, geom)


def area_acres(geom_work) -> float:
    return geom_work.area / M2_PER_ACRE


def load_boundary_work():
    with open(C.COUSUB_GEO) as f:
        gj = json.load(f)
    geom = unary_union([shape(ft["geometry"]) for ft in gj["features"]])
    return to_work(geom)


def load_tiger_edges_work():
    with open(C.TIGER_EDGES_GEO) as f:
        gj = json.load(f)
    return [(ft["properties"], to_work(shape(ft["geometry"]))) for ft in gj["features"]]


def id_to_parcelid(raw_id: str) -> tuple[str, str, str]:
    """Convert '01-701-05-00' -> ('01-701-05-00', '1', '701-5')."""
    parts = raw_id.strip().upper().split("-")
    m = str(int(parts[0]))
    rest = parts[1:]
    while len(rest) > 1 and rest[-1] == "00":
        rest.pop()
    lot_norm = "-".join(str(int(p)) if p.isdigit() else p for p in rest)
    return raw_id.strip().upper(), m, lot_norm


def write_geojsonl(path: str, features: Iterable[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")
