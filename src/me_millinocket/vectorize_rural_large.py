"""Close dashed lines & extract large rural parcels on R01-R08 (e.g. R01-21, R04-9, R06-1, R08-1/3/10).

Because Coolong 1"=500' rural sheets draw major lot boundaries with dashed/gapped lines,
a dedicated 7x7 directional/elliptical close seals dashed gaps cleanly so the huge rural
timberland, mill, airport, and river parcels form closed polygons.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G


def extract_sheet(sheet: str, close_k: int = 9, close_it: int = 2, thresh: int = 215):
    tfs = G.load_transforms()
    tf = tfs[sheet]
    im = cv2.imread(C.sheet_png_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    ink = (im < thresh).astype(np.uint8)
    # Remove outer border title block and logo strips so they don't seal bogus boxes
    ink[:12, :] = 1
    ink[-12:, :] = 1
    ink[:, :12] = 1
    ink[:, -12:] = 1
    if sheet == "R07":
        # Mask inset area black so main sheet doesn't merge with it
        ink[int(H * 0.52):, int(W * 0.65):] = 1

    # Also bridge dashed gaps gently (close with k=close_k)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=close_it)
    white = (1 - ink_c).astype(np.uint8) * 255
    contours, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is not None:
        hier = hier[0]
        for i, cnt in enumerate(contours):
            if hier[i][3] != -1:
                continue
            a = float(cv2.contourArea(cnt))
            if a < 8000:  # only large rural parcels (>= ~4 acres!)
                continue
            app = cv2.approxPolyDP(cnt, 2.0, True)
            if len(app) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in app]
            ring.append(ring[0])
            poly_px = Polygon(ring).buffer(0)
            if poly_px.is_empty or poly_px.geom_type != "Polygon":
                continue
            if poly_px.area > 0.30 * W * H:
                continue
            rp = poly_px.representative_point()
            if rp.y > 0.87 * H or rp.y < 0.05 * H or rp.x < 0.05 * W or rp.x > 0.94 * W:
                continue
            ext_utm = [G.px_to_utm_similarity(x, y, tf) for x, y in ring]
            poly_utm = Polygon(ext_utm).buffer(0)
            ac = poly_utm.area / G.SQM_PER_ACRE
            if ac < 4.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            polys.append({
                "id": len(polys),
                "area_px": round(a, 1),
                "calc_acres_utm": round(ac, 2),
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "rings": [ring],
            })
    polys.sort(key=lambda p: -p["calc_acres_utm"])
    for i, p in enumerate(polys):
        p["id"] = i
    out_path = os.path.join(C.WORK_DIR, f"{sheet}.rural_large.json")
    with open(out_path, "w") as f:
        json.dump({"sheet": sheet, "polys": polys}, f)

    vis = cv2.cvtColor(cv2.resize(im, (W // 2, H // 2)), cv2.COLOR_GRAY2BGR)
    pal = [(170,225,170),(225,200,165),(195,185,230),(165,220,230),(230,220,165),(220,180,220)]
    ov = vis.copy()
    for p in polys:
        pts = np.array([[x * 0.5, y * 0.5] for x, y in p["rings"][0]], dtype=np.int32)
        cv2.fillPoly(ov, [pts], pal[p["id"] % len(pal)])
        cv2.polylines(vis, [pts], True, (180, 40, 0), 2)
    bl = cv2.addWeighted(ov, 0.35, vis, 0.65, 0)
    for p in polys:
        cx, cy = int(p["rep_pt"][0] * 0.5), int(p["rep_pt"][1] * 0.5)
        cv2.putText(bl, f"#{p['id']} ({p['calc_acres_utm']:.0f}ac)", (max(4, cx - 35), max(14, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 0, 0), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_rural_large.png"), bl)
    print(f"{sheet}_rural_large: {len(polys)} large polygons -> {[round(p['calc_acres_utm'],1) for p in polys[:8]]}")


def main():
    for s in C.RURAL_SHEETS:
        extract_sheet(s, close_k=11, close_it=2, thresh=218)


if __name__ == "__main__":
    main()
