"""Stage 4: OCR the lot-number and boundary-dimension labels baked into each sheet's
raster (these PDFs carry no extractable text). Tokens are recorded in FULL-IMAGE
pixel coords so clip.py can assign them to parcels by point-in-polygon.

Leeds Sewall maps print a LOT ID per parcel (e.g. "18", "20A", "59-1", "22B") and
boundary frontage DIMENSIONS in feet ("314.60'", "1770'"). There are NO acreages, so
area reconciliation uses the dimensions (validate.py). OCR on these heavy-linework
scans first strips long line components, keeping only glyph-sized blobs, then runs
Tesseract in sparse-text mode. Output: data/leeds/work/<sheet>.labels.json
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import pytesseract
import config as C

# lot id: 1-3 digit base, optional .n / -n sub, optional single letter suffix
LOTID_RE = re.compile(r"^\d{1,3}(?:[.\-]\d{1,3})?[A-Za-z]?$")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
LOT_MAX_INT = 150          # a plain integer above this is a frontage dimension, not a lot id


def _text_layer(face):
    """Binary glyph layer: drop long line components (parcel boundaries), keep
    text-sized blobs so Tesseract sees labels, not linework."""
    ink = (face < C.INK_THRESH).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        w = st[i, cv2.CC_STAT_WIDTH]; h = st[i, cv2.CC_STAT_HEIGHT]; a = st[i, cv2.CC_STAT_AREA]
        if max(w, h) <= 110 and h >= 10 and 18 <= a <= 2500:
            keep[lbl == i] = 1
    return 255 - (keep * 255)


def ocr_sheet(sheet):
    m = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    x0, y0, x1, y1 = [int(v) for v in m["neatline_px"]]
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    face = gray[y0:y1, x0:x1]
    txt = _text_layer(face)
    txt = cv2.resize(txt, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    data = pytesseract.image_to_data(txt, config="--psm 11 --oem 1",
                                     output_type=pytesseract.Output.DICT)
    toks = []
    for i in range(len(data["text"])):
        t = (data["text"][i] or "").strip()
        conf = float(data["conf"][i])
        if not t or conf < 35:
            continue
        # coords: undo the 1.6x upscale, add neatline origin -> full-image px
        x = data["left"][i] / 1.6 + (data["width"][i] / 1.6) / 2 + x0
        y = data["top"][i] / 1.6 + (data["height"][i] / 1.6) / 2 + y0
        up = t.replace(",", "")
        kind = val = None
        has_suffix = bool(re.search(r"[A-Za-z]$", up)) or ("-" in up)
        if LOTID_RE.match(up):
            base = re.match(r"^\d+", up)
            if has_suffix:
                kind, val = "lot", up                          # 20A, 59-1, 22B
            elif "." in up:
                kind, val = "dimension", float(up)             # 314.60 -> frontage
            elif base and int(base.group()) <= LOT_MAX_INT:
                kind, val = "lot", up                          # small integer lot id
            else:
                kind, val = "dimension", float(up)             # big integer -> frontage
        elif NUM_RE.match(up):
            kind, val = "dimension", float(up)
        else:
            continue
        toks.append({"text": t, "conf": round(conf, 1),
                     "x": round(x, 1), "y": round(y, 1), "kind": kind, "val": val})
    out = {"sheet": sheet, "n": len(toks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.labels.json"), "w") as f:
        json.dump(out, f)
    nlot = sum(1 for t in toks if t["kind"] == "lot")
    ndim = sum(1 for t in toks if t["kind"] == "dimension")
    return out, nlot, ndim


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tl = td = 0
    for s in sheets:
        o, nlot, ndim = ocr_sheet(s)
        tl += nlot; td += ndim
        print(f"{s:>3} {o['n']:5d} tokens  lot={nlot:4d}  dimension={ndim:4d}")
    print(f"TOTAL lot labels={tl}  dimension labels={td}")


if __name__ == "__main__":
    main()
