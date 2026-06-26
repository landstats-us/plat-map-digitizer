"""QA: render each sheet with its extracted parcels overlaid (extraction QA), and the
whole georeferenced fabric over the cousub (placement QA).

  python3 qa_overlay.py            # all sheets -> qa/farmingdale/overlay_<sheet>.png
  python3 qa_overlay.py Map08      # one sheet
  python3 qa_overlay.py fabric     # fabric vs cousub, coloured by sheet
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import fitz
import cv2
import config as C


def overlay(sheet, dpi=150):
    doc = fitz.open(C.pdf_path(sheet)); pg = doc[0]
    pix = pg.get_pixmap(dpi=dpi); doc.close()
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    sc = dpi / 72.0
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    ov = img.copy()
    for p in ex["parcels"]:
        ring = np.array([[int(x * sc), int(y * sc)] for x, y in p["rings"][0]], np.int32)
        cv2.fillPoly(ov, [ring], (0, 180, 0)); cv2.polylines(img, [ring], True, (0, 0, 255), 1)
    out = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
    path = os.path.join(C.QA_DIR, f"overlay_{sheet}.png")
    cv2.imwrite(path, out)
    return ex["n_parcels"], path


def fabric():
    import geo_utils as G
    from shapely.geometry import shape
    from collections import defaultdict
    import colorsys
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    cou = G.load_cousub_geo()
    minx, miny, maxx, maxy = cou.bounds; pad = 0.003
    minx -= pad; maxx += pad; miny -= pad; maxy += pad
    W = 1600; H = int(W * (maxy - miny) / (maxx - minx))
    img = np.full((H, W, 3), 255, np.uint8)
    px = lambda x, y: (int((x - minx) / (maxx - minx) * W), int((maxy - y) / (maxy - miny) * H))
    col = lambda s: tuple(int(c * 255) for c in colorsys.hsv_to_rgb((int(s[3:]) * 37 % 360) / 360, 0.7, 0.9)[::-1])
    cent = defaultdict(list)
    for f in feats:
        g = shape(f["geometry"]); s = f["properties"]["sheet"]
        for gg in (g.geoms if g.geom_type.startswith("Multi") else [g]):
            cv2.fillPoly(img, [np.array([px(x, y) for x, y in gg.exterior.coords], np.int32)], col(s))
        cent[s].append((g.centroid.x, g.centroid.y))
    cv2.polylines(img, [np.array([px(x, y) for x, y in cou.exterior.coords], np.int32)], True, (0, 0, 220), 2)
    for s, cs in cent.items():
        cv2.putText(img, s[3:], px(np.mean([c[0] for c in cs]), np.mean([c[1] for c in cs])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    path = os.path.join(C.QA_DIR, "fabric_by_sheet.png")
    cv2.imwrite(path, img); return len(feats), path


def main():
    args = sys.argv[1:]
    if args == ["fabric"]:
        n, p = fabric(); print(f"fabric: {n} parcels -> {p}"); return
    sheets = args or C.PARCEL_SHEETS
    for s in sheets:
        n, p = overlay(s); print(f"{s}: {n} parcels -> {p}")


if __name__ == "__main__":
    main()
