"""OCR the rasterized label layer of each sheet (most labels are baked into the
1976 raster, not the vector text layer). Output classified tokens in
face-pixel coordinates so they can be matched to vectorized polygons.

Output: data/work/<sheet>.ocr.json
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import pytesseract
import src.me_windsor.config as C

AC_INLINE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?)$", re.I)
LOTID = re.compile(r"^\d{1,4}[A-Z]?(?:-\d{1,3}[A-Z]?)?$")
NUM = re.compile(r"^\d+(?:\.\d+)?$")


def load_meta(sheet):
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")) as f:
        return json.load(f)


def ocr_sheet(sheet):
    meta = load_meta(sheet)
    dpi = meta["dpi"]
    x0, y0, x1, y1 = meta["frame_px"]
    pad = max(3, int(dpi / 100))
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    # OCR works better on a moderately downscaled, sharp binary image
    cfg = "--psm 11 --oem 1"
    data = pytesseract.image_to_data(face, config=cfg,
                                     output_type=pytesseract.Output.DICT)
    toks = []
    n = len(data["text"])
    for i in range(n):
        t = (data["text"][i] or "").strip()
        conf = float(data["conf"][i])
        if not t or conf < 35:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        cx, cy = x + w / 2.0, y + h / 2.0
        kind = None
        up = t.upper().replace(",", "")
        if AC_INLINE.match(up):
            kind = "acreage"
        elif h >= dpi * 0.045 and LOTID.match(up):   # large digits => lot id
            kind = "lot"
        elif NUM.match(up):
            kind = "number"        # could be acreage value or dimension
        elif re.match(r"^[A-Z][A-Z .'&/-]{1,30}$", up) and len(up) >= 3:
            kind = "owner"
        else:
            kind = "other"
        toks.append({"text": t, "conf": round(conf, 1), "kind": kind,
                     "cx": round(cx, 1), "cy": round(cy, 1),
                     "h": int(h), "w": int(w)})
    out = {"sheet": sheet, "source": "ocr", "n": len(toks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.ocr.json"), "w") as f:
        json.dump(out, f)
    kinds = {}
    for t in toks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    return out, kinds


if __name__ == "__main__":
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    for s in sheets:
        o, kinds = ocr_sheet(s)
        print(f"{s}: {o['n']:5d} tokens  {kinds}")
