"""Stage 5: harvest parcel labels (lot id + acreage) per sheet and attach them to the
vectorized parcels. Otisfield's O'Donnell maps print a LOT ID and an ACREAGE per lot
("51  92 AC", "15  575 AC", "34  5.62 AC"), so acreage is the area-reconciliation
signal and the lot id identifies the parcel.

Two token sources are fused (same as Cornish):
  * VECTOR TEXT - the 1-bit linework sheets carry a sparse extractable PDF text layer
    (read with exact coords);
  * OCR         - the flattened RGB sheets have NO text layer and the 1-bit ones keep
    only some labels as vectors, so Tesseract fills the rest.

Tokens are produced in FULL-IMAGE pixel coords (same frame as vectorize.py rings) and
attached to each parcel in work/<sheet>.polys.json by point-in-polygon. georeference.py
then carries p['lot_id'] / p['acreage_label'] through placement + gap-fill.
Output: data/otisfield/work/<sheet>.labels.json (+ labels written into polys.json).
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import fitz
import pytesseract
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
import config as C

OCR_DPI = 250
AC_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)$", re.I)
ACMARK_RE = re.compile(r"^[Aa][CcEeGgOo.]{0,2}$")
LOTID_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,4}[A-Z]{0,2})?$")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
LOT_MAX_INT = 900          # plain integer above this is unlikely a lot id
MAX_ACREAGE = 650.0        # Otisfield's largest lot is ~575 ac; reject larger as OCR noise


def _plausible_ac(v):
    return 0 < v <= MAX_ACREAGE


def _classify(raw):
    """raw: dicts with text,x,y,h (full-image px). Classify into lot / acreage tokens."""
    is_acmark = [bool(ACMARK_RE.match(r["text"])) for r in raw]
    for r in raw:
        r["kind"] = None; r["val"] = None
        up = r["text"].upper().replace(",", "")
        m = AC_RE.match(up)
        if m and _plausible_ac(float(m.group(1))):
            r["kind"], r["val"] = "acreage", float(m.group(1))
    # pair a bare number with a following 'AC' marker on the same text row
    for j, r in enumerate(raw):
        if not is_acmark[j]:
            continue
        cand = [k for k, rk in enumerate(raw)
                if NUM_RE.match(rk["text"]) and abs(rk["y"] - r["y"]) < r["h"] * 1.4
                and 0 < (r["x"] - rk["x"]) < r["h"] * 6
                and _plausible_ac(float(rk["text"].replace(",", "")))]
        if cand:
            k = min(cand, key=lambda k: r["x"] - raw[k]["x"])
            raw[k]["kind"], raw[k]["val"] = "acreage", float(raw[k]["text"].replace(",", ""))
    toks = []
    for r in raw:
        if r["kind"] is None:
            up = r["text"].upper().replace(",", "")
            if LOTID_RE.match(up) and re.search(r"[-A-Z]", up):
                r["kind"], r["val"] = "lot", r["text"]            # 20A, 59-1
            elif LOTID_RE.match(up) and up.isdigit() and int(up) <= LOT_MAX_INT:
                r["kind"], r["val"] = "lot", r["text"]            # plain integer lot
            else:
                continue
        toks.append({"kind": r["kind"], "val": r["val"],
                     "x": round(r["x"], 1), "y": round(r["y"], 1)})
    return toks


def vector_tokens(sheet, meta):
    """Extractable PDF text spans -> FULL-IMAGE px @RENDER_DPI."""
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    k = C.RENDER_DPI / 72.0
    raw = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            for sp in l["spans"]:
                t = sp["text"].strip()
                if not t:
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                raw.append({"text": t, "x": (x0 + x1) / 2 * k, "y": (y0 + y1) / 2 * k,
                            "h": (y1 - y0) * k})
    doc.close()
    return raw


def ocr_tokens(sheet, meta):
    """Tesseract over the cropped face -> FULL-IMAGE px @RENDER_DPI."""
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    fr = meta["frame_px"]; pad = max(3, int(meta["dpi"] / 100))
    ox, oy = fr[0] + pad, fr[1] + pad
    face = gray[oy:fr[3] - pad, ox:fr[2] - pad]
    s = OCR_DPI / meta["dpi"]
    small = cv2.resize(face, (int(face.shape[1] * s), int(face.shape[0] * s)))
    back = meta["dpi"] / OCR_DPI
    data = pytesseract.image_to_data(small, config="--psm 11 --oem 1",
                                     output_type=pytesseract.Output.DICT)
    raw = []
    for i in range(len(data["text"])):
        t = (data["text"][i] or "").strip()
        if not t or float(data["conf"][i]) < 35:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        raw.append({"text": t, "x": ox + (x + w / 2) * back, "y": oy + (y + h / 2) * back,
                    "h": h * back})
    return raw


def assign_to_polys(sheet, toks):
    pp = os.path.join(C.WORK_DIR, f"{sheet}.polys.json")
    if not os.path.exists(pp):
        return 0, 0
    poly = json.load(open(pp))
    geoms, idx = [], []
    for i, p in enumerate(poly["parcels"]):
        p["lot_id"] = None; p["acreage_label"] = None
        try:
            g = Polygon(p["rings"][0], [r for r in p["rings"][1:]])
            if g.is_valid and g.area > 0:
                geoms.append(g); idx.append(i)
        except Exception:
            pass
    nlot = nac = 0
    if geoms:
        tree = STRtree(geoms)
        for t in toks:
            pt = Point(t["x"], t["y"])
            for j in tree.query(pt):
                gi = idx[int(j)]
                if geoms[int(j)].contains(pt):
                    p = poly["parcels"][gi]
                    if t["kind"] == "acreage" and p["acreage_label"] is None:
                        p["acreage_label"] = t["val"]; nac += 1
                    elif t["kind"] == "lot" and p["lot_id"] is None:
                        p["lot_id"] = t["val"]; nlot += 1
                    break
    json.dump(poly, open(pp, "w"))
    return nlot, nac


def labels_sheet(sheet):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    vec = vector_tokens(sheet, meta) if not meta.get("flattened") else []
    ocr = ocr_tokens(sheet, meta)
    vtoks = _classify(vec)
    otoks = _classify(ocr)
    toks = list(vtoks)
    for o in otoks:                                  # add OCR tokens not near a vector one
        if not any(abs(o["x"] - v["x"]) < 60 and abs(o["y"] - v["y"]) < 60 and o["kind"] == v["kind"]
                   for v in vtoks):
            toks.append(o)
    out = {"sheet": sheet, "n": len(toks), "n_vector": len(vtoks), "n_ocr": len(otoks),
           "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.labels.json"), "w") as f:
        json.dump(out, f)
    nlot, nac = assign_to_polys(sheet, toks)
    out["assigned_lot"] = nlot; out["assigned_ac"] = nac
    return out


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tl = ta = 0
    for s in sheets:
        o = labels_sheet(s)
        tl += o["assigned_lot"]; ta += o["assigned_ac"]
        print(f"{s:5} tokens={o['n']:4d} (vec {o['n_vector']:3d}/ocr {o['n_ocr']:4d})  "
              f"assigned lot={o['assigned_lot']:3d} ac={o['assigned_ac']:3d}")
    print(f"TOTAL assigned lot_id={tl}  acreage={ta}")


if __name__ == "__main__":
    main()
