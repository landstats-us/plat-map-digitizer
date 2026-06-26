"""QA renders for the Otisfield digitizer (written to qa/otisfield/):
  placed_by_sheet.png  - final parcels filled, coloured by home sheet, over the cousub
  placed_by_kind.png   - rural (green) vs urban (orange) parcels
  coverage.png         - covered land (brown) vs uncovered land (red) vs water (cyan)
Run after georeference.py.
"""
from __future__ import annotations
import os, colorsys
import numpy as np
import cv2
from shapely.geometry import shape
import config as C
import geo_utils as G


def _grid(cou, pad=900.0, target=1100):
    minx, miny, maxx, maxy = cou.buffer(pad).bounds
    res = max(maxx - minx, maxy - miny) / target
    W = int((maxx - minx) / res) + 1
    H = int((maxy - miny) / res) + 1

    def topx(a):
        a = np.asarray(a, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)
    return topx, W, H


def _fill(canvas, geom, topx, color):
    hole = (255, 255, 255) if isinstance(color, tuple) else 0
    for pg in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
        if pg.geom_type != "Polygon":
            continue
        cv2.fillPoly(canvas, [topx(pg.exterior.coords)], color)
        for h in pg.interiors:
            cv2.fillPoly(canvas, [topx(h.coords)], hole)


def main():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cou = G.load_cousub_utm(); water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    topx, W, H = _grid(cou)

    def color(i):
        h = (i * 0.618) % 1.0; r, g, b = colorsys.hsv_to_rgb(h, .8, .95)
        return (int(b * 255), int(g * 255), int(r * 255))
    sheets = sorted({f["properties"]["sheet"] for f in feats})
    sidx = {s: i for i, s in enumerate(sheets)}
    coup = topx(np.array(cou.exterior.coords)).reshape(-1, 1, 2)

    # placed_by_sheet
    im = np.full((H, W, 3), 255, np.uint8)
    for f in feats:
        _fill(im, G.to_utm(shape(f["geometry"])), topx, color(sidx[f["properties"]["sheet"]]))
    cv2.polylines(im, [coup], True, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "placed_by_sheet.png"), im)

    # placed_by_kind
    imk = np.full((H, W, 3), 255, np.uint8)
    for f in feats:
        c = (43, 130, 63) if f["properties"]["kind"] == "rural" else (43, 130, 217)
        _fill(imk, G.to_utm(shape(f["geometry"])), topx, c)
    cv2.polylines(imk, [coup], True, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "placed_by_kind.png"), imk)

    # coverage
    landm = np.zeros((H, W), np.uint8); _fill(landm, land, topx, 1)
    parc = np.zeros((H, W), np.uint8)
    for f in feats:
        _fill(parc, G.to_utm(shape(f["geometry"])), topx, 1)
    cov = np.full((H, W, 3), 255, np.uint8)
    cov[landm > 0] = (235, 235, 235)
    cov[(landm > 0) & (parc > 0)] = (150, 90, 0)
    cov[(landm > 0) & (parc == 0)] = (0, 0, 230)
    wm = np.zeros((H, W), np.uint8); _fill(wm, water, topx, 1)
    cov[wm > 0] = (230, 200, 120)
    cv2.polylines(cov, [coup], True, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(C.QA_DIR, "coverage.png"), cov)
    print(f"Wrote qa/otisfield/placed_by_sheet.png + placed_by_kind.png + coverage.png "
          f"({len(feats)} parcels, {len(sheets)} sheets)")


if __name__ == "__main__":
    main()
