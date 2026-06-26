"""Stage 4: harvest parcel labels (lot id + acreage) by OCR and attach them to the
vectorized polygons, so we can (a) populate attributes and (b) reconcile digitized
area against the acreage printed on the plats.

The 1976 linework/text is faint and hand-lettered, so OCR is best-effort: we read
words with bounding boxes (pytesseract image_to_data), pull acreage tokens
("12.5 AC", "3 AC") and lot-number tokens, and assign each to the parcel polygon
that contains the token's centroid (point-in-polygon, in face-pixel coords).

Annotates each data/parsonsfield/work/<sheet>.polys.json parcel in place with
`acreage_label` (float acres) and `lot_id` (string) where found. Run AFTER
vectorize and BEFORE georeference.
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import cv2
import pytesseract
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
import config as C

AC_RE = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s*A\.?\s?C\.?\b", re.I)
NUM_RE = re.compile(r"^\d{1,3}(?:[-.]\d{1,3})?$")


def ocr_tokens(face):
    """Return (word_tokens, line_tokens) at ~1x face resolution.
    word_tokens: [(text, cx, cy)] single words (for lot numbers).
    line_tokens: [(text, cx, cy)] words joined per OCR text-line, so a split
    acreage label "12.5" + "AC" reassembles into "12.5 AC"."""
    H, W = face.shape
    scale = min(1.0, 2600.0 / W)
    img = cv2.resize(face, (int(W * scale), int(H * scale))) if scale < 1 else face
    img = cv2.threshold(img, C.INK_THRESH, 255, cv2.THRESH_BINARY)[1]
    data = pytesseract.image_to_data(img, config="--psm 11",
                                     output_type=pytesseract.Output.DICT)
    words, lines = [], {}
    for i, t in enumerate(data["text"]):
        t = t.strip()
        if not t:
            continue
        cx = (data["left"][i] + data["width"][i] / 2) / scale
        cy = (data["top"][i] + data["height"][i] / 2) / scale
        words.append((t, cx, cy))
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append((t, cx, cy))
    line_toks = []
    for parts in lines.values():
        parts.sort(key=lambda p: p[1])
        txt = " ".join(p[0] for p in parts)
        cx = sum(p[1] for p in parts) / len(parts)
        cy = sum(p[2] for p in parts) / len(parts)
        line_toks.append((txt, cx, cy))
    return words, line_toks


def label_sheet(sheet):
    path = os.path.join(C.WORK_DIR, f"{sheet}.polys.json")
    poly = json.load(open(path))
    if not poly["parcels"]:
        return 0, 0
    face = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = poly["frame_px"]; pad = max(4, int(poly["dpi"] / 90))
    face = face[y0 + pad:y1 - pad, x0 + pad:x1 - pad]

    geoms, idx = [], []
    for j, p in enumerate(poly["parcels"]):
        try:
            g = Polygon(p["rings"][0], p["rings"][1:])
            if g.is_valid and g.area > 0:
                geoms.append(g); idx.append(j)
        except Exception:
            pass
    if not geoms:
        return 0, 0
    tree = STRtree(geoms)

    def find(cx, cy):
        pt = Point(cx, cy)
        for k in tree.query(pt):
            if geoms[int(k)].contains(pt):
                return idx[int(k)]
        return None

    words, lines = ocr_tokens(face)
    n_ac = n_lot = 0
    # acreage from reassembled lines ("12.5 AC")
    for t, cx, cy in lines:
        m = AC_RE.search(t)
        if not m:
            continue
        hit = find(cx, cy)
        if hit is None:
            continue
        try:
            ac = float(m.group(1))
        except ValueError:
            continue
        if 0 < ac < 999 and "acreage_label" not in poly["parcels"][hit]:
            poly["parcels"][hit]["acreage_label"] = ac; n_ac += 1
    # lot ids from single words
    for t, cx, cy in words:
        if not NUM_RE.match(t):
            continue
        hit = find(cx, cy)
        if hit is not None and "lot_id" not in poly["parcels"][hit]:
            poly["parcels"][hit]["lot_id"] = t; n_lot += 1
    json.dump(poly, open(path, "w"))
    return n_ac, n_lot


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tot_ac = tot_lot = 0
    for s in sheets:
        a, l = label_sheet(s)
        tot_ac += a; tot_lot += l
        print(f"{s:4} acreage_labels={a:3d}  lot_ids={l:3d}")
    print(f"TOTAL acreage labels matched={tot_ac}, lot ids={tot_lot}")


if __name__ == "__main__":
    main()
