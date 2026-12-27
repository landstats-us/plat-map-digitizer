"""Extract and georeference the 26 subdivision lots (3-1..3-27) in R07's 1\"=300' inset."""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from shapely.geometry import Polygon, shape
import config as C
import geo_utils as G


def main():
    tfs = G.load_transforms()
    tf_r7 = tfs["R07"]
    im = cv2.imread(C.sheet_png_path("R07"), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    # Crop inset box cleanly (bottom-right above title block, right of Dolby Pond)
    # From R07_raw_polys.png: x=[2380..3320], y=[900..1760]
    x0, y0, x1, y1 = 2380, 900, 3320, 1760
    sub = im[y0:y1, x0:x1]
    ink = (sub < 210).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=2)
    white = (1 - ink_c).astype(np.uint8) * 255
    contours, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is not None:
        hier = hier[0]
        for i, cnt in enumerate(contours):
            if hier[i][3] != -1:
                continue
            a = cv2.contourArea(cnt)
            if a < 180 or a > 60000:
                continue
            app = cv2.approxPolyDP(cnt, 1.0, True)
            if len(app) < 3:
                continue
            ring = [[float(p[0][0] + x0), float(p[0][1] + y0)] for p in app]
            ring.append(ring[0])
            poly = Polygon(ring).buffer(0)
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            rp = poly.representative_point()
            bx0, by0, bx1, by1 = cv2.boundingRect(cnt)
            polys.append({
                "id": len(polys),
                "area_px": round(float(a), 1),
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(bx0 + x0), int(by0 + y0), int(bx1 + x0), int(by1 + y0)],
                "rings": [ring],
            })
    # Inset scale is 300/500 = 0.6 of main R07 scale; Old Medway Rd curves inside R07 Lot 3
    # (main R07 Lot 3 center from R07_raw_polys.png is roughly x=1515, y=1260; inset center ~ (2850, 1340))
    mpp_inset = tf_r7["m_per_px"] * (300.0 / 500.0)
    # Match inset anchor directly to R07 main Lot 3 corner (left edge of Lot 3: ~1450, 1260 -> inset ~2550, 1450)
    ref_e, ref_n = G.px_to_utm_similarity(1515.0, 1265.0, tf_r7)
    tf_in = {
        "cx": 2860.0,
        "cy": 1340.0,
        "tx": ref_e,
        "ty": ref_n,
        "theta_deg": tf_r7["theta_deg"],
        "m_per_px": mpp_inset,
        "scale_mul": tf_r7["scale_mul"],
        "ft_per_in_eff": 300.0 * tf_r7["scale_mul"],
    }
    tfs["R07_INSET"] = tf_in
    G.save_transforms(tfs)
    for p in polys:
        ext = [G.px_to_utm_similarity(x, y, tf_in) for x, y in p["rings"][0]]
        p["calc_acres_utm"] = round(Polygon(ext).area / G.SQM_PER_ACRE, 4)
    out = {"sheet": "R07_INSET", "width": W, "height": H, "polys": polys}
    with open(os.path.join(C.WORK_DIR, "R07_INSET.raw_polys.json"), "w") as f:
        json.dump(out, f)
    # Save QA crop
    vis = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR)
    for p in polys:
        pts = np.array([[x - x0, y - y0] for x, y in p["rings"][0]], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (180, 50, 0), 2)
        cx, cy = int(p["rep_pt"][0] - x0), int(p["rep_pt"][1] - y0)
        cv2.putText(vis, str(p["id"]), (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "R07_INSET_raw_polys.png"), vis)
    print(f"R07_INSET: extracted {len(polys)} lots (mpp={mpp_inset:.4f})")


if __name__ == "__main__":
    main()
