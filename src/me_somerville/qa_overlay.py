"""QA: render a sheet and overlay the extracted parcels (red) + town line (blue)
in page-point space, so we can eyeball whether vector extraction caught every lot.
Output: qa/pittston/overlay/<sheet>.png
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import fitz
import config as C


def render(sheet, dpi):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    m = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=m, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR).copy()


def overlay(sheet, dpi=110):
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    img = render(sheet, dpi)
    sc = dpi / 72.0
    for p in ex["parcels"]:
        ring = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], np.int32)
        cv2.polylines(img, [ring], True, (0, 0, 255), 1, cv2.LINE_AA)
    for pl in ex["townline"]:
        pts = np.array([[x * sc, y * sc] for x, y in pl], np.int32)
        cv2.polylines(img, [pts], False, (255, 0, 0), 2, cv2.LINE_AA)
    outdir = os.path.join(C.QA_DIR, "overlay"); os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{sheet}.png")
    cv2.imwrite(out, img)
    return out, ex["n_parcels"]


if __name__ == "__main__":
    for s in sys.argv[1:] or C.PARCEL_SHEETS:
        out, n = overlay(s)
        print(f"{s}: {n} parcels -> {out}")
