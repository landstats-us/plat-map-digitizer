"""Shared geometry, projection, GeoPDF parsing, and I/O helpers for Haynesville, ME."""
from __future__ import annotations
import json
import re
import numpy as np
import pymupdf
from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import transform as shp_transform
import config as C

_TO_UTM = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)
_TO_WGS = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True)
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
    with open(C.BOUNDARY_GEOJSON) as f:
        fc = json.load(f)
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


def write_geojsonl(path: str, feats: list[dict]) -> None:
    with open(path, "w") as f:
        for ft in feats:
            f.write(json.dumps(ft, separators=(",", ":")) + "\n")


def parse_geopdf_transform(pdf_path: str, vp_name: str = "Production") -> dict:
    """Parse ArcGIS Pro 3.5 /VP /Measure /Subtype /GEO dict -> affine coeffs (PyMuPDF pt -> UTM 19N)."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    pw, ph = float(pg.rect.width), float(pg.rect.height)
    pobj = doc.xref_object(pg.xref, compressed=False)
    hex_name = "FEFF" + "".join(f"{ord(c):04X}" for c in vp_name)
    pat = r"/BBox\s*\[\s*([-\d.eE+\s]+?)\s*\]\s*/Name\s*<" + hex_name + r">\s*/Measure\s*<<(.*?)>>\s*>>"
    m = re.search(pat, pobj, re.S | re.I)
    if not m:
        raise RuntimeError(f"GeoPDF viewport '{vp_name}' not found in {pdf_path}")
    bx0, by0, bx1, by1 = [float(x) for x in m.group(1).split()]
    meas = m.group(2)
    gpts = [float(x) for x in re.search(r"/GPTS\s*\[\s*([-\d.eE+\s]+?)\s*\]", meas, re.S).group(1).split()]
    lpts = [float(x) for x in re.search(r"/LPTS\s*\[\s*([-\d.eE+\s]+?)\s*\]", meas, re.S).group(1).split()]

    src_pt, dst_utm = [], []
    for k in range(0, len(gpts), 2):
        lat, lon = gpts[k], gpts[k + 1]
        lx, ly = lpts[k], lpts[k + 1]
        x_pt = bx0 + lx * (bx1 - bx0)
        y_mupdf = ph - (by0 + ly * (by1 - by0))
        e, n = _TO_UTM.transform(lon, lat)
        src_pt.append([x_pt, y_mupdf, 1.0])
        dst_utm.append([e, n])

    A = np.asarray(src_pt, dtype=np.float64)
    B = np.asarray(dst_utm, dtype=np.float64)
    pt_to_utm, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    resid = np.hypot(*(A @ pt_to_utm - B).T)

    M = np.eye(3, dtype=np.float64)
    M[:, :2] = pt_to_utm
    utm_to_pt = np.linalg.inv(M)[:, :2]

    sx = float(np.hypot(pt_to_utm[0, 0], pt_to_utm[0, 1]))
    ft_per_in = float(sx * 72.0 / C.M_PER_FT)
    ang_deg = float(np.degrees(np.arctan2(pt_to_utm[0, 1], pt_to_utm[0, 0])))
    doc.close()

    return {
        "pdf": pdf_path,
        "page_wh_pt": [pw, ph],
        "vp_bbox_mupdf": [bx0, ph - by1, bx1, ph - by0],
        "pt_to_utm": pt_to_utm.tolist(),
        "utm_to_pt": utm_to_pt.tolist(),
        "ft_per_in": round(ft_per_in, 3),
        "angle_deg": round(ang_deg, 3),
        "max_resid_m": round(float(resid.max()), 4),
        "rms_resid_m": round(float(np.sqrt(np.mean(resid ** 2))), 4),
    }


def apply_affine(pts, coeff) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    hom = np.column_stack([arr[:, :2], np.ones(len(arr))])
    return hom @ np.asarray(coeff, dtype=np.float64)


def drawing_items_to_polylines(d: dict, coeff, close_if_flagged: bool = True) -> list[np.ndarray]:
    """Convert all PyMuPDF drawing items (l, c, re, qu) into UTM 19N polylines."""
    polylines: list[np.ndarray] = []
    cur: list[tuple[float, float]] = []

    def flush():
        nonlocal cur
        if len(cur) >= 2:
            if close_if_flagged and d.get("closePath"):
                if np.hypot(cur[0][0] - cur[-1][0], cur[0][1] - cur[-1][1]) > 1e-4:
                    cur.append(cur[0])
            polylines.append(apply_affine(cur, coeff))
        cur = []

    for it in d["items"]:
        op = it[0]
        if op == "l":
            p0, p1 = (it[1].x, it[1].y), (it[2].x, it[2].y)
            if not cur:
                cur = [p0, p1]
            elif np.hypot(cur[-1][0] - p0[0], cur[-1][1] - p0[1]) < 0.05:
                cur.append(p1)
            else:
                flush()
                cur = [p0, p1]
        elif op == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            pts = [
                (
                    (1 - t) ** 3 * p0.x + 3 * (1 - t) ** 2 * t * p1.x + 3 * (1 - t) * t ** 2 * p2.x + t ** 3 * p3.x,
                    (1 - t) ** 3 * p0.y + 3 * (1 - t) ** 2 * t * p1.y + 3 * (1 - t) * t ** 2 * p2.y + t ** 3 * p3.y,
                )
                for t in np.linspace(0.0, 1.0, 7)
            ]
            if not cur:
                cur = pts
            elif np.hypot(cur[-1][0] - pts[0][0], cur[-1][1] - pts[0][1]) < 0.05:
                cur.extend(pts[1:])
            else:
                flush()
                cur = pts
        elif op == "re":
            r = it[1]
            flush()
            pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
            polylines.append(apply_affine(pts, coeff))
        elif op == "qu":
            q = it[1]
            flush()
            pts = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
            polylines.append(apply_affine(pts, coeff))
    flush()
    return polylines


def normalize_lot(lot_str: str) -> str:
    """Normalize a Haynesville lot label like '004-001' -> '4-1', '014-003M' -> '14-3M', '001' -> '1'."""
    parts = []
    for seg in lot_str.strip().upper().split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        if m:
            parts.append(f"{int(m.group(1))}{m.group(2)}")
        else:
            parts.append(seg)
    return "-".join(parts)


def normalize_map_lot(raw_ml: str) -> tuple[str | None, str | None, str]:
    """Parse '004-010-001' -> ('4', '10-1', '4-10-1'), '003-014-003M' -> ('3', '14-3M', '3-14-3M')."""
    s = raw_ml.strip().upper()
    m = re.fullmatch(r"0*(\d+)-(.+)", s)
    if not m:
        return None, None, s
    mp = str(int(m.group(1)))
    lt = normalize_lot(m.group(2))
    return mp, lt, f"{mp}-{lt}"
