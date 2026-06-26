"""Stage 4: OCR the lot-id, ACREAGE and boundary-DIMENSION labels baked into each
sheet's raster (these PDFs carry no extractable text). Tokens are recorded in
FULL-IMAGE pixel coords so clip.py can assign them to parcels by point-in-polygon and
georeference/validate can reconcile scale + area.

Temple maps print three kinds of label:
  * LOT ID per parcel: "1", "16A", "12B", "4A", "20" (small base, optional .n/-n sub,
    optional single-letter suffix).
  * ACREAGE per (larger) lot: "154 AC.", "1.2 AC.", "225.3 AC." -- a number immediately
    followed by an "AC"/"AC." token. Unlike Leeds, Temple prints these, so area
    reconciliation compares digitized geodesic acres to the printed acreage.
  * Boundary DIMENSION in feet on lot lines: "2,616.58'", "1,323'", "970'".

OCR on these heavy-linework scans first strips long line components (parcel
boundaries), keeping only glyph-sized blobs, then runs Tesseract in sparse-text mode.
Output: data/temple/work/<sheet>.labels.json
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import pytesseract
import config as C

LOTID_RE = re.compile(r"^\d{1,3}(?:[.\-]\d{1,3})?[A-Za-z]?$")
NUM_RE = re.compile(r"^\d{1,4}(?:\.\d+)?$")
ACRE_INLINE_RE = re.compile(r"^(\d{1,4}(?:\.\d+)?)\s*[Aa][Cc]\.?$")   # "154AC", "1.2 Ac."
AC_TOKEN_RE = re.compile(r"^[Aa][Cc]\.?$")                            # standalone "AC."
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


def _raw_tokens(sheet):
    m = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    x0, y0, x1, y1 = [int(v) for v in m["neatline_px"]]
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    face = gray[y0:y1, x0:x1]
    txt = _text_layer(face)
    txt = cv2.resize(txt, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    data = pytesseract.image_to_data(txt, config="--psm 11 --oem 1",
                                     output_type=pytesseract.Output.DICT)
    raw = []
    for i in range(len(data["text"])):
        t = (data["text"][i] or "").strip()
        conf = float(data["conf"][i])
        if not t or conf < 30:
            continue
        cx = data["left"][i] / 1.6 + (data["width"][i] / 1.6) / 2 + x0
        cy = data["top"][i] / 1.6 + (data["height"][i] / 1.6) / 2 + y0
        hh = data["height"][i] / 1.6
        raw.append({"text": t, "conf": round(conf, 1), "x": round(cx, 1),
                    "y": round(cy, 1), "h": round(hh, 1)})
    return raw


def ocr_sheet(sheet):
    raw = _raw_tokens(sheet)
    toks = []
    used = set()
    # pass 1: associate "<num> AC" pairs (number token immediately left of an AC token)
    ac_idx = [i for i, r in enumerate(raw) if AC_TOKEN_RE.match(r["text"])]
    for ai in ac_idx:
        a = raw[ai]
        best, bestd = None, 1e9
        for i, r in enumerate(raw):
            if i == ai or i in used:
                continue
            if not NUM_RE.match(r["text"].replace(",", "")):
                continue
            dy = abs(r["y"] - a["y"]); dx = a["x"] - r["x"]
            if dy < max(14, 0.8 * a["h"]) and 0 < dx < 6 * max(a["h"], 10):
                if dx < bestd:
                    best, bestd = i, dx
        if best is not None:
            v = float(raw[best]["text"].replace(",", ""))
            if 0.05 <= v <= 5000:
                toks.append({"text": f'{raw[best]["text"]} AC', "conf": raw[best]["conf"],
                             "x": raw[best]["x"], "y": raw[best]["y"], "kind": "acreage", "val": v})
                used.add(best); used.add(ai)
    # pass 2: classify the rest
    for i, r in enumerate(raw):
        if i in used:
            continue
        up = r["text"].replace(",", "")
        m_inline = ACRE_INLINE_RE.match(up)
        if m_inline:
            v = float(m_inline.group(1))
            if 0.05 <= v <= 5000:
                toks.append({**_xy(r), "text": r["text"], "kind": "acreage", "val": v})
            continue
        kind = val = None
        has_suffix = bool(re.search(r"[A-Za-z]$", up)) or ("-" in up)
        if LOTID_RE.match(up):
            base = re.match(r"^\d+", up)
            if has_suffix:
                kind, val = "lot", up
            elif "." in up:
                kind, val = "dimension", float(up)
            elif base and int(base.group()) <= LOT_MAX_INT:
                kind, val = "lot", up
            else:
                kind, val = "dimension", float(up)
        elif NUM_RE.match(up):
            kind, val = "dimension", float(up)
        else:
            continue
        toks.append({**_xy(r), "text": r["text"], "kind": kind, "val": val})

    out = {"sheet": sheet, "n": len(toks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.labels.json"), "w") as f:
        json.dump(out, f)
    counts = {k: sum(1 for t in toks if t["kind"] == k) for k in ("lot", "acreage", "dimension")}
    return out, counts


def _xy(r):
    return {"conf": r["conf"], "x": r["x"], "y": r["y"]}


def main():
    sheets = sys.argv[1:] or C.ALL_SHEETS
    tot = {"lot": 0, "acreage": 0, "dimension": 0}
    for s in sheets:
        o, counts = ocr_sheet(s)
        for k in tot:
            tot[k] += counts[k]
        print(f"{s:>3} {o['n']:5d} tokens  lot={counts['lot']:4d}  "
              f"acreage={counts['acreage']:4d}  dimension={counts['dimension']:4d}")
    print(f"TOTAL lot={tot['lot']}  acreage={tot['acreage']}  dimension={tot['dimension']}")


if __name__ == "__main__":
    main()
