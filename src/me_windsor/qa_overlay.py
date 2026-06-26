"""Render georeferenced parcels over the cousub boundary (UTM) for QA."""
import json, os, colorsys
import numpy as np, cv2
from shapely.geometry import shape
from pyproj import Transformer
import src.me_windsor.config as C, src.me_windsor.geo_utils as G

T = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def rings(g):
    if g.geom_type == "Polygon":
        return [g.exterior]
    if g.geom_type == "MultiPolygon":
        return [p.exterior for p in g.geoms]
    return []


def main(geojson="parcels.geojson", out="all_parcels_overlay.png", by="sheet"):
    cousub = G.load_cousub_utm()
    cb = np.asarray(cousub.exterior.coords)
    fc = json.load(open(os.path.join(C.OUTPUT_DIR, geojson)))
    polys, allx, ally = [], [], []
    for f in fc["features"]:
        key = f["properties"].get(by, "?")
        for r in rings(shape(f["geometry"])):
            xs, ys = r.xy
            ux, uy = T.transform(np.array(xs), np.array(ys))
            polys.append((key, np.column_stack([ux, uy])))
            allx += [ux.min(), ux.max()]; ally += [uy.min(), uy.max()]
    mn = np.array([min(cb[:, 0].min(), min(allx)), min(cb[:, 1].min(), min(ally))])
    mx = np.array([max(cb[:, 0].max(), max(allx)), max(cb[:, 1].max(), max(ally))])
    sc = 1600 / max(mx - mn)
    cw, ch = int((mx[0] - mn[0]) * sc) + 40, int((mx[1] - mn[1]) * sc) + 40
    img = np.full((ch, cw, 3), 255, np.uint8)

    def px(p):
        return (int((p[0] - mn[0]) * sc) + 20, ch - (int((p[1] - mn[1]) * sc) + 20))
    keys = sorted(set(k for k, _ in polys))
    cols = {k: tuple(int(c * 255) for c in colorsys.hsv_to_rgb(i / max(len(keys), 1), 0.65, 0.85))[::-1]
            for i, k in enumerate(keys)}
    for k, ring in polys:
        cv2.polylines(img, [np.array([px(p) for p in ring], np.int32)], True, cols[k], 1)
    cv2.polylines(img, [np.array([px(p) for p in cb], np.int32)], True, (0, 0, 0), 3)
    cv2.putText(img, f"black=cousub; colored by {by}; {len(polys)} rings",
                (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    os.makedirs(os.path.join(C.QA_DIR, "georef"), exist_ok=True)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef", out), img)
    print(f"saved qa/georef/{out}  ({len(polys)} rings)")


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:] or []))
