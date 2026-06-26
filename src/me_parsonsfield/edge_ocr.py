"""Probe matchline edge labels on every sheet to recover sheet adjacency.

O'Donnell sheets print, just inside each neatline edge, the id of the sheet that
continues in that direction ("R-6", "U-5") or the neighbouring town name
("PORTER", "HIRAM", "CORNISH", "NEWFIELD", "LIMERICK", "EFFINGHAM"). Reading these
gives us the geographic adjacency we need to lay the sheets out, since the maps
carry no embedded geo-registration.

Prints, per sheet, the {R-,U-,town} tokens found on each edge. Used to author the
sheet grid in sheet_layout.py.
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import pytesseract
import config as C

TOWNS = ["PORTER", "HIRAM", "CORNISH", "NEWFIELD", "LIMERICK", "EFFINGHAM",
         "FREEDOM", "PARSONSFIELD", "OSSIPEE", "KEZAR"]


def _toks(img):
    # upscale + binarize for cleaner OCR of small labels
    img = cv2.resize(img, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    img = cv2.threshold(img, 190, 255, cv2.THRESH_BINARY)[1]
    out = set()
    for psm in ("--psm 11", "--psm 6"):
        txt = pytesseract.image_to_string(img, config=psm).upper()
        for m in re.finditer(r"\b([RU])\s*[-–]?\s*(\d{1,2})\b", txt):
            out.add(f"{m.group(1)}{int(m.group(2))}")
        for t in TOWNS:
            if t in txt:
                out.add(t)
    return out


def sheet_edges(sheet):
    m = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    x0, y0, x1, y1 = m["frame_px"]
    g = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    face = g[y0:y1, x0:x1]
    H, W = face.shape
    b = int(0.10 * H)
    res = {
        "TOP": _toks(face[0:b, :]),
        "BOTTOM": _toks(face[H - b:H, :]),
        "LEFT": _toks(cv2.rotate(face[:, 0:b], cv2.ROTATE_90_CLOCKWISE))
                | _toks(cv2.rotate(face[:, 0:b], cv2.ROTATE_90_COUNTERCLOCKWISE)),
        "RIGHT": _toks(cv2.rotate(face[:, W - b:W], cv2.ROTATE_90_CLOCKWISE))
                 | _toks(cv2.rotate(face[:, W - b:W], cv2.ROTATE_90_COUNTERCLOCKWISE)),
    }
    # remove self-references
    for k in res:
        res[k].discard(sheet)
    return res


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    allres = {}
    for s in sheets:
        e = sheet_edges(s)
        allres[s] = {k: sorted(v) for k, v in e.items()}
        print(f"{s:4} TOP={sorted(e['TOP'])}  BOTTOM={sorted(e['BOTTOM'])}  "
              f"LEFT={sorted(e['LEFT'])}  RIGHT={sorted(e['RIGHT'])}")
    json.dump(allres, open(os.path.join(C.WORK_DIR, "edge_labels.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
