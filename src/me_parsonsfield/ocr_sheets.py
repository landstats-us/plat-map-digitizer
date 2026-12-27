"""Stage 4 (v2): Extract lot labels and acreage labels from every panel using
RapidOCR (CPU-only, no contention with shared glm-ocr server).

Runs 2x2 overlapping tiles at high resolution (~2500 px max side) + 1 full-sheet
pass so both tiny village lot labels and large spaced rural acreage labels are
captured accurately. Caches results to:
  data/parsonsfield/work/<panel>.ocr.json

Also matches recognized lot tokens against tax_roll_2026.json to normalize
fuzzy OCR errors (e.g. '168' -> '16B', '7.f' -> '7.1', '26.b' -> '26.6').
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

import config as C
from vectorize_v2 import get_panels, load_panel_face

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def _run_tile(img_bgr, scale: float, ox: float, oy: float, pass_name: str):
    ocr = _get_ocr()
    if scale < 1.0:
        inp = cv2.resize(img_bgr, (int(img_bgr.shape[1] * scale), int(img_bgr.shape[0] * scale)))
    else:
        inp = img_bgr
    res, _ = ocr(inp)
    out = []
    for box, txt, score in (res or []):
        t = txt.strip()
        if not t:
            continue
        pts = np.asarray(box, dtype=float)
        cx = float(pts[:, 0].mean()) / scale + ox
        cy = float(pts[:, 1].mean()) / scale + oy
        w = float(pts[:, 0].max() - pts[:, 0].min()) / scale
        h = float(pts[:, 1].max() - pts[:, 1].min()) / scale
        out.append({
            "text": t,
            "score": round(float(score), 3),
            "cx": round(cx, 1),
            "cy": round(cy, 1),
            "w": round(w, 1),
            "h": round(h, 1),
            "pass": pass_name,
        })
    return out


def ocr_one_panel(args):
    pid, sheet, box, force = args
    out_path = os.path.join(C.WORK_DIR, f"{pid}.ocr.json")
    if os.path.exists(out_path) and not force:
        d = json.load(open(out_path))
        return pid, len(d["tokens"]), 0.0, True

    t0 = time.time()
    gray = load_panel_face(sheet, box)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    H, W = gray.shape

    tokens = []
    # 1. Full sheet pass (catches large rural labels clearly)
    tokens.extend(_run_tile(bgr, min(1.0, 2200.0 / max(H, W)), 0.0, 0.0, "full"))

    # 2. 2x2 overlapping tiles at near-native resolution (catches tiny lot numbers)
    #    Skip 2x2 for very short inset sub-panels if H < 1800 (do 2x1 instead)
    nx = 2
    ny = 2 if H >= 1900 else 1
    ov = 220
    tw = W // nx
    th = H // ny
    for iy in range(ny):
        for ix in range(nx):
            x0 = max(0, ix * tw - (ov if ix > 0 else 0))
            x1 = min(W, (ix + 1) * tw + (ov if ix < nx - 1 else 0))
            y0 = max(0, iy * th - (ov if iy > 0 else 0))
            y1 = min(H, (iy + 1) * th + (ov if iy < ny - 1 else 0))
            tile = bgr[y0:y1, x0:x1]
            sc = min(1.0, 2000.0 / max(tile.shape[0], tile.shape[1]))
            tokens.extend(_run_tile(tile, sc, float(x0), float(y0), f"t{iy}{ix}"))

    # Deduplicate overlapping tokens (same normalized text within 30px; keep higher score)
    dedup = []
    tokens.sort(key=lambda r: -r["score"])
    for tok in tokens:
        nt = re.sub(r"\s+", "", tok["text"].upper())
        dup = False
        for k in dedup:
            if re.sub(r"\s+", "", k["text"].upper()) == nt:
                if abs(tok["cx"] - k["cx"]) < 35 and abs(tok["cy"] - k["cy"]) < 35:
                    dup = True
                    break
        if not dup:
            dedup.append(tok)

    data = {"panel": pid, "sheet": sheet, "face_wh": [W, H], "tokens": dedup}
    json.dump(data, open(out_path, "w"))
    return pid, len(dedup), time.time() - t0, False


def main():
    force = "--force" in sys.argv
    args_list = [a for a in sys.argv[1:] if not a.startswith("--")]
    panels = get_panels()
    if args_list:
        panels = [p for p in panels if p[0] in args_list or p[1] in args_list]

    workers = 4
    print(f"Running RapidOCR on {len(panels)} panels with {workers} CPU workers (force={force})")
    tasks = [(pid, sheet, box, force) for pid, sheet, box in panels]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(ocr_one_panel, t): t[0] for t in tasks}
        for f in as_completed(futs):
            pid, ntok, dt, cached = f.result()
            tag = "CACHED" if cached else f"{dt:.1f}s"
            print(f"  {pid:4s} {ntok:4d} tokens  ({tag})", flush=True)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
