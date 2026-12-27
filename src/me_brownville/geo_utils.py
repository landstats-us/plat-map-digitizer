"""Geo and PDF utilities: boundary IO, CRS transforms, geodesic area, SHZoning stripping, GeoJSONL IO."""
from __future__ import annotations
import json
import re
from pyproj import Geod, Transformer
import shapely
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import transform as shp_transform
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)

ACRES_PER_M2 = 1.0 / 4046.8564224
_geod = Geod(ellps="GRS80")


def geodesic_area_m2(geom_lonlat) -> float:
    a, _ = _geod.geometry_area_perimeter(geom_lonlat)
    return abs(a)


def geodesic_area_acres(geom_lonlat) -> float:
    return geodesic_area_m2(geom_lonlat) * ACRES_PER_M2


def to_utm(geom):
    return shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom)


def to_geo(geom):
    return shp_transform(lambda x, y, z=None: _to_geo.transform(x, y), geom)


def clean_wgs84(geom):
    g = geom
    if not g.is_valid:
        g = shapely.make_valid(g)
    try:
        g2 = shapely.set_precision(g, 1e-7)
        if g2 is not None and not g2.is_empty:
            g = g2
    except Exception:
        g = shapely.make_valid(g).buffer(0)
    if not g.is_valid:
        g = shapely.make_valid(g)
    if not g.is_valid:
        g = g.buffer(0)
    return g


def to_multipolygon(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return MultiPolygon([geom]) if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area > 0]
        return MultiPolygon(parts) if parts else None
    if hasattr(geom, "geoms"):
        parts = []
        for sub in geom.geoms:
            mp = to_multipolygon(sub)
            if mp is not None:
                parts.extend(mp.geoms)
        return MultiPolygon(parts) if parts else None
    return None


def load_cousub_geo() -> Polygon:
    fc = json.load(open(C.COUSUB_GEO))
    geom = shape(fc["features"][0]["geometry"])
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    return geom


def load_cousub_utm() -> Polygon:
    return to_utm(load_cousub_geo())


def strip_shzoning_in_memory(doc) -> list[tuple[int, list[str]]]:
    """Clear heavy SHZoning / New Group Layer Form XObjects in-memory for 100x faster parsing.

    Never modifies PDFs on disk. Only clears Form XObjects whose /Resources /Properties
    map exclusively to SHZoning / New Group Layer OCGs.
    """
    ocgs = doc.get_ocgs()
    sh_xrefs = {xr for xr, info in ocgs.items() if info["name"] in ("SHZoning", "New Group Layer")}
    if not sh_xrefs:
        return []
    cleared = []
    for xref in range(1, doc.xref_length()):
        if doc.xref_get_key(xref, "Subtype")[1] != "/Form":
            continue
        rt, rv = doc.xref_get_key(xref, "Resources")
        if rt != "xref":
            continue
        pt, pv = doc.xref_get_key(int(rv.split()[0]), "Properties")
        if pt == "xref":
            prop_txt = doc.xref_object(int(pv.split()[0]), compressed=False)
        elif pt == "dict":
            prop_txt = pv
        else:
            continue
        pairs = re.findall(r"(/[^\s/<>\[\]]+)\s+(\d+)\s+0\s+R", prop_txt)
        sh_names = {nm for nm, xr in pairs if int(xr) in sh_xrefs}
        other_names = {nm for nm, xr in pairs if int(xr) not in sh_xrefs}
        if sh_names and not other_names:
            doc.update_stream(xref, b"")
            cleared.append((xref, sorted(sh_names)))
    return cleared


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
