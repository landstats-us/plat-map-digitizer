"""Render current vectorized parcels over each sheet's raster face for visual QA
(reads the final data/work/<sheet>.polys.json; no re-vectorization)."""
import json, os, sys
import numpy as np, cv2
import src.me_windsor.config as C


def overlay(sheet):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    x0, y0, x1, y1 = meta["frame_px"]; pad = max(3, int(meta["dpi"] / 100))
    g = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    face = g[y0 + pad:y1 - pad, x0 + pad:x1 - pad]; H, W = face.shape
    prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
    for p in poly["parcels"]:
        pts = np.array(p["ring_px"], np.int32)
        col = (0, 0, 230) if p.get("edge_touch") else (0, 150, 0)
        cv2.polylines(prev, [pts], True, col, 3)
        if p.get("lot_id"):
            c = p["centroid_px"]
            cv2.putText(prev, str(p["lot_id"]), (int(c[0]), int(c[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 0, 0), 2)
    sc = 1700 / max(H, W)
    prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
    os.makedirs(os.path.join(C.QA_DIR, "vectorize"), exist_ok=True)
    out = os.path.join(C.QA_DIR, "vectorize", f"{sheet}.poly.png")
    cv2.imwrite(out, prev)
    return poly["n_parcels"]


if __name__ == "__main__":
    for s in (sys.argv[1:] or C.PARCEL_SHEETS):
        n = overlay(s)
        print(f"{s}: {n} parcels -> qa/vectorize/{s}.poly.png")
