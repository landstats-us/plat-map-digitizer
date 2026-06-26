"""Stage 2: OCR the outlined label text on each sheet (Pittston's PDFs carry NO
extractable font text — all labels are vector outlines), classify tokens, and
record them in PAGE-POINT coords so they align with the extracted parcel polygons.

Pittston parcel labels are: a bold map-lot id (e.g. 10A, 62-6, 57A), an acreage
("88 AC", "79.79 AC"), and boundary dimensions in feet ("444.91", "660"). There
are no owner names. Acreage is the key area-reconciliation signal.

Output: data/work/<sheet>.ocr.json   (tokens in page points)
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
ACMARK_RE = re.compile(r"^[Aa][CcEeGgOo.]{0,2}$")          # 'Ac' marker (OCR-noisy)
LOTID_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,4}[A-Z]{0,2})?$")
ADJREF_RE = re.compile(r"^[RU]-?\d{1,3}/\S+$", re.I)        # e.g. R-8/12B (adjacent map ref)
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")


def render_face(sheet, dpi):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    m = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=m, colorspace=fitz.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    doc.close()
    return img.copy()


def ocr_sheet(sheet):
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    x_div = ex["neatline_pt"][2]
    gray = render_face(sheet, OCR_DPI)
    sc = OCR_DPI / 72.0
    # mask the title-block column so its legend/notes don't pollute tokens
    xcut = int(x_div * sc)
    face = gray[:, :xcut]
    data = pytesseract.image_to_data(face, config="--psm 11 --oem 1",
                                     output_type=pytesseract.Output.DICT)
    raw = []
    for i in range(len(data["text"])):
        t = (data["text"][i] or "").strip()
        conf = float(data["conf"][i])
        if not t or conf < 30:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        raw.append({"text": t, "conf": round(conf, 1),
                    "x": round((x + w / 2.0) / sc, 1), "y": round((y + h / 2.0) / sc, 1),
                    "h_pt": round(h / sc, 1)})

    # pass 1: pair a numeric value with a following 'Ac' marker on the same row
    # ("88" + "Ac" => acreage 88). Mark the number token as acreage.
    is_acmark = [bool(ACMARK_RE.match(r["text"])) for r in raw]
    for j, r in enumerate(raw):
        r["kind"] = None; r["val"] = None
        up = r["text"].upper().replace(",", "")
        m = AC_RE.match(up)
        if m:                                  # rare: "88AC" in one token
            r["kind"], r["val"] = "acreage", float(m.group(1))
    for j, r in enumerate(raw):
        if not is_acmark[j]:
            continue
        cand = [k for k, rk in enumerate(raw)
                if NUM_RE.match(rk["text"]) and abs(rk["y"] - r["y"]) < 7
                and 0 < (r["x"] - rk["x"]) < 45]
        if cand:
            k = min(cand, key=lambda k: r["x"] - raw[k]["x"])
            raw[k]["kind"], raw[k]["val"] = "acreage", float(raw[k]["text"].replace(",", ""))

    # pass 2: classify the rest
    toks = []
    for r in raw:
        if r["kind"] is None:
            up = r["text"].upper().replace(",", "")
            if ADJREF_RE.match(r["text"]):
                r["kind"], r["val"] = "adjref", r["text"]
            elif LOTID_RE.match(up) and re.search(r"[-A-Z]", up):   # 12-1, 9A, 57A
                r["kind"], r["val"] = "lot", r["text"]
            elif r["h_pt"] >= 12.0 and LOTID_RE.match(up):          # big plain integer lot id
                r["kind"], r["val"] = "lot", r["text"]
            elif NUM_RE.match(up):
                r["kind"], r["val"] = "number", float(up)          # dimension / unpaired value
            else:
                r["kind"], r["val"] = "other", r["text"]
        toks.append(r)
    out = {"sheet": sheet, "ocr_dpi": OCR_DPI, "n": len(toks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.ocr.json"), "w") as f:
        json.dump(out, f)
    kinds = {}
    for t in toks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    return out, kinds


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    for s in sheets:
        o, kinds = ocr_sheet(s)
        print(f"{s:6} {o['n']:5d} tokens  {kinds}")


if __name__ == "__main__":
    main()
