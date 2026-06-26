"""Stage 5: OCR the lot-number and acreage labels baked into each sheet's raster
(these PDFs carry no extractable text). Tokens are recorded in FULL-IMAGE pixel
coords so georeference.py can assign them to parcels by point-in-polygon.

Newfield lot labels: a lot id (e.g. "10", "11.1", "8.1.3", "B-1.0") and an acreage
("5.04 AC", "11.08 AC"); boundary edge dimensions ("654.71'") are also present but
ignored. Acreage is the key area-reconciliation signal. Output: data/work/<sheet>.ocr.json
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import pytesseract
import config as C

AC_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)$", re.I)
ACMARK_RE = re.compile(r"^[Aa][CcEeGgOo.]{0,2}$")            # 'AC' marker (OCR-noisy)
LOTID_RE = re.compile(r"^[A-Z]?-?\d{1,3}(?:[.\-]\d{1,3}){0,3}[A-Z]?$")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")


def ocr_sheet(sheet):
    ren = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.render.json")))
    x0, y0, x1, y1 = [int(v) for v in ren["neatline_px"]]
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    face = gray[y0:y1, x0:x1]                                 # map face only (no title strip)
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
                    "x": round(x + w / 2.0 + x0, 1), "y": round(y + h / 2.0 + y0, 1),
                    "h_px": h})

    AC_MAX = 250.0          # plausible upper bound for a single parcel's acreage
    for r in raw:
        r["kind"] = None; r["val"] = None
        up = r["text"].upper().replace(",", "")
        m = AC_RE.match(up)
        if m and 0 < float(m.group(1)) <= AC_MAX:
            r["kind"], r["val"] = "acreage", float(m.group(1))      # e.g. "7.5AC"
    # pair a numeric value with a following 'AC' marker on the same row (tight gap;
    # edge dimensions like 305.18 / 664 sit far from any AC marker, so they're excluded)
    is_ac = [bool(ACMARK_RE.match(r["text"])) for r in raw]
    for j, r in enumerate(raw):
        if not is_ac[j]:
            continue
        cand = [k for k, rk in enumerate(raw)
                if rk["kind"] is None and NUM_RE.match(rk["text"].replace(",", ""))
                and abs(rk["y"] - r["y"]) < 14 and 0 < (r["x"] - rk["x"]) < 55
                and 0 < float(rk["text"].replace(",", "")) <= AC_MAX]
        if cand:
            k = min(cand, key=lambda k: r["x"] - raw[k]["x"])
            raw[k]["kind"], raw[k]["val"] = "acreage", float(raw[k]["text"].replace(",", ""))

    toks = []
    for r in raw:
        if r["kind"] is None:
            up = r["text"].upper().replace(",", "")
            if LOTID_RE.match(up) and re.search(r"[.\-]", up) and r["h_px"] >= 8:
                r["kind"], r["val"] = "lot", r["text"]              # 8.1.3, 11.1, B-1.0
            elif up.isdigit() and 1 <= len(up) <= 3 and r["h_px"] >= 12:
                r["kind"], r["val"] = "lot", r["text"]              # plain integer lot id
            elif NUM_RE.match(up):
                r["kind"], r["val"] = "number", float(up)          # edge dimension
            else:
                r["kind"], r["val"] = "other", r["text"]
        toks.append(r)
    out = {"sheet": sheet, "n": len(toks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.ocr.json"), "w") as f:
        json.dump(out, f)
    kinds = {}
    for t in toks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    return out, kinds


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tot_ac = tot_lot = 0
    for s in sheets:
        o, kinds = ocr_sheet(s)
        tot_ac += kinds.get("acreage", 0); tot_lot += kinds.get("lot", 0)
        print(f"{s:9} {o['n']:5d} tokens  acreage={kinds.get('acreage',0):3d} lot={kinds.get('lot',0):3d}")
    print(f"TOTAL acreage labels={tot_ac}  lot labels={tot_lot}")


if __name__ == "__main__":
    main()
