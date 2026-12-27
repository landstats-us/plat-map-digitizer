"""Run local glm-ocr (<=4 workers) on cropped Brighton face images to assist labeling."""
from __future__ import annotations
import base64
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
import requests
import config as C
import geo_utils as G
from vectorize import ROIS

OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
MAX_WORKERS = 4  # hard cap per instructions

PROMPT = (
    "Read the lot number label (e.g. '42-1', '10-2', '35-1-1', '5', 'LOT 6', 'WYMAN POND', "
    "'PLUM CREEK', 'ABOVE', 'SEE INSERT', 'C') written inside this Maine tax map parcel. "
    "Also note printed acreage if present (e.g. '207.70 AC'). "
    "Reply ONLY with compact JSON: {\"lot\": \"...\", \"acres\": null, \"note\": \"...\"}"
)


def _crop_face_b64(gray: np.ndarray, bbox: list[int], pad: int = 24, max_dim: int = 768) -> str:
    H, W = gray.shape
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad)
    y1 = min(H, y1 + pad)
    crop = gray[y0:y1, x0:x1]
    ch, cw = crop.shape
    if max(ch, cw) > max_dim:
        scale = max_dim / float(max(ch, cw))
        crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _call_ocr(b64_png: str) -> str:
    payload = {
        "model": OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 128,
    }
    resp = requests.post(OCR_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def ocr_sheet(key: str):
    sheet, _ = ROIS[key]
    gray = cv2.imread(C.native_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    in_gj = os.path.join(C.WORK_DIR, f"faces_{key}.geojsonl")
    feats = G.read_geojsonl(in_gj)
    results = {}

    def work(ft):
        p = ft["properties"]
        fid = p["face_id"]
        b64 = _crop_face_b64(gray, p["bbox_native_px"])
        try:
            raw = _call_ocr(b64)
        except Exception as e:
            raw = f"ERROR: {e}"
        return fid, raw

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(work, ft) for ft in feats]
        for fut in as_completed(futs):
            fid, raw = fut.result()
            results[str(fid)] = raw

    out_path = os.path.join(C.WORK_DIR, f"ocr_{key}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print(f"OCR {key}: {len(results)} faces -> {out_path}")


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(ROIS.keys())
    for k in targets:
        ocr_sheet(k)


if __name__ == "__main__":
    main()
