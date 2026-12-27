"""Stage 1: Parse exact Esri ArcGIS Pro 3.6.1 GeoPDF affine transforms for Brownville
index_map.pdf and all 22 tax map sheets (map_01..map_22), plus extract the 22 exact
Mapindex tile polygons from index_map.pdf in EPSG:26919 (UTM 19N).

Outputs:
  * data/brownville/work/georef.json
  * data/brownville/work/map_index_tiles.json
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
import pymupdf
from pyproj import Transformer
from shapely.geometry import Point, Polygon, mapping
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def parse_geopdf_transform(pdf_path: str, vp_name: str = "Tax Map") -> dict:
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

    # ArcGIS Pro 3.6.1 uses PDF user space for LPTS (ly=0 bottom=by0, ly=1 top=by1)
    src_pt, dst_utm = [], []
    for k in range(0, len(gpts), 2):
        lat, lon = gpts[k], gpts[k + 1]
        lx, ly = lpts[k], lpts[k + 1]
        x_pt = bx0 + lx * (bx1 - bx0)
        y_mupdf = ph - (by0 + ly * (by1 - by0))
        e, n = _to_utm.transform(lon, lat)
        src_pt.append([x_pt, y_mupdf, 1.0])
        dst_utm.append([e, n])

    A = np.array(src_pt, dtype=np.float64)
    B = np.array(dst_utm, dtype=np.float64)
    pt_to_utm, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    resid = np.linalg.norm(A @ pt_to_utm - B, axis=1)

    M = np.eye(3, dtype=np.float64)
    M[:, :2] = pt_to_utm
    utm_to_pt = np.linalg.inv(M)[:, :2]

    sx = float(np.hypot(pt_to_utm[0, 0], pt_to_utm[0, 1]))
    ft_per_in = float(sx * 72.0 / C.M_PER_FT)
    ang_deg = float(np.degrees(np.arctan2(pt_to_utm[0, 1], pt_to_utm[0, 0])))

    return {
        "page_wh_pt": [pw, ph],
        "vp_bbox_mupdf": [bx0, ph - by1, bx1, ph - by0],
        "pt_to_utm": pt_to_utm.tolist(),
        "utm_to_pt": utm_to_pt.tolist(),
        "ft_per_in": round(ft_per_in, 3),
        "angle_deg": round(ang_deg, 3),
        "max_resid_m": float(resid.max()),
        "rms_resid_m": float(np.sqrt(np.mean(resid ** 2))),
    }


def _drawing_to_polygon_utm(d: dict, coeff: np.ndarray) -> Polygon | None:
    pts: list[tuple[float, float]] = []
    for it in d["items"]:
        op = it[0]
        if op == "l":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
        elif op == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            if not pts:
                pts.append((p0.x, p0.y))
            for t in (0.25, 0.5, 0.75, 1.0):
                mt = 1.0 - t
                pts.append((
                    mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x,
                    mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y,
                ))
    if len(pts) < 3:
        return None
    arr = np.column_stack([np.array(pts, dtype=np.float64), np.ones(len(pts))]) @ coeff
    if np.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]) > 1e-2:
        arr = np.vstack([arr, arr[0]])
    if len(arr) < 4:
        return None
    p = Polygon(arr).buffer(0)
    if p.is_empty or p.area <= 0:
        return None
    return p


def extract_index_tiles(index_georef: dict) -> dict:
    coeff = np.array(index_georef["pt_to_utm"], dtype=np.float64)
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    ds = pg.get_drawings()

    # Filled beige Mapindex polygons (22 exact tiles)
    raw_tiles = []
    for d in ds:
        if d.get("layer") != "Mapindex":
            continue
        if d.get("fill") is None:
            continue
        p = _drawing_to_polygon_utm(d, coeff)
        if p is not None and p.area > 1000.0:
            raw_tiles.append(p)
    if len(raw_tiles) != 22:
        raise RuntimeError(f"Expected 22 Mapindex filled polygons, found {len(raw_tiles)}")

    # Extract sheet number labels (ArialMT 48pt)
    labels = []
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            for s in l["spans"]:
                t = s["text"].strip()
                if t.isascii() and t.isdigit() and 1 <= int(t) <= 22 and s["size"] >= 35.0:
                    bb = s["bbox"]
                    cx = 0.5 * (bb[0] + bb[2])
                    cy = 0.5 * (bb[1] + bb[3])
                    u = np.array([cx, cy, 1.0]) @ coeff
                    labels.append((t, Point(float(u[0]), float(u[1]))))
    if len(labels) != 22:
        raise RuntimeError(f"Expected 22 sheet number labels in index_map.pdf, found {len(labels)}: {[x[0] for x in labels]}")

    # Match each label to its smallest containing tile polygon (since inset maps 13..22 sit inside 1..12!)
    tiles = {}
    used = set()
    # Sort labels so smaller (inset) tiles claim their containing polygons first
    for lbl, pt in labels:
        cands = [(p.area, i, p) for i, p in enumerate(raw_tiles) if i not in used and p.contains(pt)]
        if not cands:
            cands = [(pt.distance(p), i, p) for i, p in enumerate(raw_tiles) if i not in used]
        cands.sort(key=lambda x: x[0])
        _, best_i, best_p = cands[0]
        used.add(best_i)
        tiles[lbl] = {
            "sheet": lbl,
            "area_acres": round(best_p.area / 4046.8564224, 2),
            "geometry_utm": mapping(best_p),
        }

    # Verify ordering: maps 13..22 are smaller inset village sheets inside 1..12
    # Check if any inset label grabbed a huge outer tile instead of its inner tile
    for lbl in [str(i) for i in range(13, 23)]:
        if tiles[lbl]["area_acres"] > 600:
            raise RuntimeError(f"Inset sheet {lbl} matched unexpectedly large tile ({tiles[lbl]['area_acres']} ac)")

    return dict(sorted(tiles.items(), key=lambda kv: int(kv[0])))


def main():
    C.ensure_dirs()
    georef = {"index": parse_geopdf_transform(C.INDEX_PDF, "Index Map")}
    print(
        f"index : max_resid={georef['index']['max_resid_m']:.3f}m  "
        f"1\"={georef['index']['ft_per_in']:.2f}ft  ang={georef['index']['angle_deg']:.2f}deg",
        flush=True,
    )
    for s in C.ALL_SHEETS:
        tr = parse_geopdf_transform(C.raw_pdf_path(s), "Tax Map")
        georef[s] = tr
        print(
            f"map_{int(s):02d}: max_resid={tr['max_resid_m']:.3f}m  "
            f"1\"={tr['ft_per_in']:6.2f}ft  ang={tr['angle_deg']:6.2f}deg",
            flush=True,
        )
    out = os.path.join(C.WORK_DIR, "georef.json")
    with open(out, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Wrote {out}")

    tiles = extract_index_tiles(georef["index"])
    tiles_out = os.path.join(C.WORK_DIR, "map_index_tiles.json")
    with open(tiles_out, "w") as f:
        json.dump(tiles, f, indent=2)
    for k, v in tiles.items():
        print(f"  tile {int(k):2d}: {v['area_acres']:8.2f} ac")
    print(f"Wrote {tiles_out}")


if __name__ == "__main__":
    main()
