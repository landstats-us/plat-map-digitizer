"""QA overlays for the Livermore fabric -> qa/livermore/.

  fabric_overview.png  whole-town parcels (random colours) + water + cousub line
  village_central.png  Round/Long Pond village zoom (urban edges green)
  village_west.png     Brettuns Pond village zoom
"""
from __future__ import annotations
import os
import numpy as np
import cv2
from shapely.geometry import shape, box
import config as C
import geo_utils as G


def _topx(co, gx0, gy1, res):
    a = np.asarray(co, float)
    return np.column_stack([(a[:, 0] - gx0) / res, (gy1 - a[:, 1]) / res]).astype(np.int32)


def overview(feats, water, cou, out, res=8.0):
    b = cou.bounds; pad = 300
    gx0, gy1 = b[0] - pad, b[3] + pad
    W = int((b[2] - b[0] + 2 * pad) / res); H = int((b[3] - b[1] + 2 * pad) / res)
    img = np.full((H, W, 3), 255, np.uint8)
    for pg in (water.geoms if water.geom_type == "MultiPolygon" else [water]):
        if pg.geom_type == "Polygon":
            cv2.fillPoly(img, [_topx(pg.exterior.coords, gx0, gy1, res)], (245, 210, 160))
    rng = np.random.RandomState(1)
    for f in feats:
        g = G.to_utm(shape(f["geometry"]))
        for pg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            if pg.geom_type != "Polygon":
                continue
            col = tuple(int(c) for c in rng.randint(70, 235, 3))
            cv2.fillPoly(img, [_topx(pg.exterior.coords, gx0, gy1, res)], col)
            for h in pg.interiors:
                cv2.fillPoly(img, [_topx(h.coords, gx0, gy1, res)], (255, 255, 255))
            cv2.polylines(img, [_topx(pg.exterior.coords, gx0, gy1, res)], True, (40, 40, 40), 1)
    cv2.polylines(img, [_topx(cou.exterior.coords, gx0, gy1, res)], True, (0, 0, 255), 2)
    cv2.imwrite(out, img); print("wrote", out)


def zoom(feats, water, cx, cy, half, out, res=1.2):
    gx0, gy1 = cx - half, cy + half; W = int(2 * half / res); H = int(2 * half / res)
    img = np.full((H, W, 3), 255, np.uint8); clip = box(cx - half, cy - half, cx + half, cy + half)
    for pg in (water.geoms if water.geom_type == "MultiPolygon" else [water]):
        if pg.geom_type == "Polygon":
            cv2.fillPoly(img, [_topx(pg.exterior.coords, gx0, gy1, res)], (245, 210, 160))
    rng = np.random.RandomState(3)
    for f in feats:
        g = G.to_utm(shape(f["geometry"]))
        if not g.intersects(clip):
            continue
        urban = f["properties"].get("kind") == "urban"
        for pg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            if pg.geom_type != "Polygon":
                continue
            col = tuple(int(c) for c in rng.randint(120, 235, 3))
            cv2.fillPoly(img, [_topx(pg.exterior.coords, gx0, gy1, res)], col)
            for h in pg.interiors:
                cv2.fillPoly(img, [_topx(h.coords, gx0, gy1, res)], (255, 255, 255))
            ec = (0, 130, 0) if urban else (60, 60, 60)
            cv2.polylines(img, [_topx(pg.exterior.coords, gx0, gy1, res)], True, ec, 2 if urban else 1)
    cv2.imwrite(out, img); print("wrote", out)


def main():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    water = G.load_water_utm(); cou = G.load_cousub_utm()
    overview(feats, water, cou, os.path.join(C.QA_DIR, "fabric_overview.png"))
    zoom(feats, water, 403200, 4919250, 1400, os.path.join(C.QA_DIR, "village_central.png"))
    zoom(feats, water, 401050, 4916100, 1100, os.path.join(C.QA_DIR, "village_west.png"))


if __name__ == "__main__":
    main()
