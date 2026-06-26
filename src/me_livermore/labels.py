"""Stage 5: harvest parcel labels (lot id + acreage) per sheet, in the SAME
cropped-face pixel frame as the vectorized parcels (RENDER_DPI), by fusing:

  * VECTOR TEXT  - the 1-bit linework sheets carry a sparse extractable text layer
    (lot numbers, "X AC" acreages); read it from the PDF with exact coordinates.
  * OCR          - the flattened RGB sheets have NO text layer, and the 1-bit ones
    only keep some labels as vectors, so Tesseract fills the rest.

Acreage is the key area-reconciliation signal; lot id identifies parcels.
Output: data/livermore/work/<sheet>.labels.json  (tokens in cropped-face px @RENDER_DPI)
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import fitz
import pytesseract
import config as C

OCR_DPI = 250
AC_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)$", re.I)
ACMARK_RE = re.compile(r"^[Aa][CcEeGgOo.]{0,2}$")
LOTID_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,4}[A-Z]{0,2})?$")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _classify(raw):
    """raw: list of dicts with text, x, y, h (cropped-face px). Return tokens."""
    is_acmark = [bool(ACMARK_RE.match(r["text"])) for r in raw]
    for r in raw:
        r["kind"] = None; r["val"] = None
        up = r["text"].upper().replace(",", "")
        m = AC_RE.match(up)
        if m:
            r["kind"], r["val"] = "acreage", float(m.group(1))
    # pair a bare number with a following 'AC' marker on the same row
    for j, r in enumerate(raw):
        if not is_acmark[j]:
            continue
        cand = [k for k, rk in enumerate(raw)
                if NUM_RE.match(rk["text"]) and abs(rk["y"] - r["y"]) < r["h"] * 1.4
                and 0 < (r["x"] - rk["x"]) < r["h"] * 6]
        if cand:
            k = min(cand, key=lambda k: r["x"] - raw[k]["x"])
            raw[k]["kind"], raw[k]["val"] = "acreage", float(raw[k]["text"].replace(",", ""))
    toks = []
    for r in raw:
        if r["kind"] is None:
            up = r["text"].upper().replace(",", "")
            if LOTID_RE.match(up) and re.search(r"[-A-Z]", up):
                r["kind"], r["val"] = "lot", r["text"]
            elif r["h"] >= 0 and LOTID_RE.match(up) and up.isdigit():
                r["kind"], r["val"] = "lot", r["text"]
            else:
                continue
        toks.append({"kind": r["kind"], "val": r["val"],
                     "x": round(r["x"], 1), "y": round(r["y"], 1)})
    return toks


def vector_tokens(sheet, meta):
    """Extractable PDF text spans -> cropped-face px @RENDER_DPI."""
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    k = C.RENDER_DPI / 72.0
    fr = meta["frame_px"]; pad = max(3, int(meta["dpi"] / 100))
    ox, oy = fr[0] + pad, fr[1] + pad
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
                cx = (x0 + x1) / 2 * k - ox
                cy = (y0 + y1) / 2 * k - oy
                h = (y1 - y0) * k
                raw.append({"text": t, "x": cx, "y": cy, "h": h})
    doc.close()
    return raw


def ocr_tokens(sheet, meta):
    """Tesseract over the cropped face (rendered at OCR_DPI) -> face px @RENDER_DPI."""
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    fr = meta["frame_px"]; pad = max(3, int(meta["dpi"] / 100))
    face = gray[fr[1] + pad:fr[3] - pad, fr[0] + pad:fr[2] - pad]
    s = OCR_DPI / meta["dpi"]
    small = cv2.resize(face, (int(face.shape[1] * s), int(face.shape[0] * s)))
    back = meta["dpi"] / OCR_DPI                      # OCR px -> RENDER_DPI face px
    data = pytesseract.image_to_data(small, config="--psm 11 --oem 1",
                                     output_type=pytesseract.Output.DICT)
    raw = []
    for i in range(len(data["text"])):
        t = (data["text"][i] or "").strip()
        if not t or float(data["conf"][i]) < 35:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        raw.append({"text": t, "x": (x + w / 2) * back, "y": (y + h / 2) * back, "h": h * back})
    return raw


def assign_to_polys(sheet, toks):
    """Attach lot id / acreage to each parcel in polys.json by point-in-polygon
    (token coords and ring_px share the cropped-face @RENDER_DPI frame). The grid
    georeference then reads p['lot_id'] / p['acreage_label'] directly."""
    pp = os.path.join(C.WORK_DIR, f"{sheet}.polys.json")
    if not os.path.exists(pp):
        return 0, 0
    poly = json.load(open(pp))
    from shapely.geometry import Polygon, Point
    from shapely.strtree import STRtree
    geoms, idx = [], []
    for i, p in enumerate(poly["parcels"]):
        p["lot_id"] = None; p["acreage_label"] = None
        try:
            g = Polygon(p["ring_px"])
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
    # prefer vector tokens; add OCR tokens that aren't near an existing vector token
    toks = list(vtoks)
    for o in otoks:
        if not any(abs(o["x"] - v["x"]) < 40 and abs(o["y"] - v["y"]) < 40 and o["kind"] == v["kind"]
                   for v in vtoks):
            toks.append(o)
    out = {"sheet": sheet, "n": len(toks),
           "n_vector": len(vtoks), "n_ocr": len(otoks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.labels.json"), "w") as f:
        json.dump(out, f)
    nlot, nac = assign_to_polys(sheet, toks)
    out["assigned_lot"] = nlot; out["assigned_ac"] = nac
    kinds = {}
    for t in toks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    return out, kinds


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    for s in sheets:
        o, kinds = labels_sheet(s)
        print(f"{s:5} tokens={o['n']:4d} (vec {o['n_vector']:3d} / ocr {o['n_ocr']:4d})  "
              f"assigned lot={o['assigned_lot']} ac={o['assigned_ac']}  {kinds}")


if __name__ == "__main__":
    main()
