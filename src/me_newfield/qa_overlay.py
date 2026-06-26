"""QA overlays: (1) the full digitized fabric over the cousub boundary in WGS84,
and (2) per-sheet parcels drawn on the rendered raster, to eyeball placement and
vectorization. Outputs into qa/newfield/.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from shapely.geometry import shape
import config as C
import geo_utils as G


def fabric_overlay():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cou = np.array(G.load_cousub_geo().exterior.coords)
    mn, mx = cou.min(0), cou.max(0)
    W = 1500
    aspect = (mx[1] - mn[1]) / (mx[0] - mn[0]) / np.cos(np.radians(C.CENTROID_LATLON[0]))
    H = int(W * aspect) + 1
    def ti(P):
        q = (P - mn) / (mx - mn)
        return np.column_stack([(q[:, 0] * (W - 20) + 10).astype(int),
                                ((1 - q[:, 1]) * (H - 20) + 10).astype(int)])
    im = np.full((H + 1, W + 1, 3), 255, np.uint8)
    for f in feats:
        g = shape(f["geometry"])
        for gg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            pts = ti(np.array(gg.exterior.coords)).reshape(-1, 1, 2)
            cv2.fillPoly(im, [pts], (235, 215, 180)); cv2.polylines(im, [pts], True, (150, 90, 0), 1)
    cv2.polylines(im, [ti(cou).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
    out = os.path.join(C.QA_DIR, "fabric_overlay.png"); cv2.imwrite(out, im)
    return out, len(feats)


def main():
    out, n = fabric_overlay()
    print(f"fabric overlay ({n} parcels) -> {out}")


if __name__ == "__main__":
    main()
