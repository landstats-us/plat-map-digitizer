"""Stage 3a: Read handwritten/printed lot numbers & owner names inside each polygon
using local glm-ocr (<= 4 workers!), saving per-sheet OCR results to
data/chester/work/map_<sheet>.ocr.json.

Only crops the interior of each polygon (masked so neighboring lots' text cannot bleed
in, white background outside the polygon) and sends it to http://localhost:8000.
"""
from __future__ import annotations
import base64
import concurrent.futures
import json
import os
import re
import sys
import urllib.request
import cv2
import numpy as np
import config as C

PROMPT = (
    "This is a cropped parcel from a Maine town tax map with handwritten and/or printed text. "
    "Read ONLY the parcel lot number (e.g., 24-1, 69, 70, 17-1, 5-A) and the owner name if visible. "
    "Output strict JSON only: {\"lot\": \"...\", \"owner\": \"...\", \"raw\": \"...\"}."
)


def _call_ocr(img_bgr_or_gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr_or_gray)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 120,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"ERROR: {e}"


def _parse_ocr(text: str) -> tuple[str | None, str | None]:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            lot = str(obj.get("lot") or "").strip() or None
            owner = str(obj.get("owner") or "").strip() or None
            if lot and lot.lower() in ("none", "null", "n/a", "unknown", ""):
                lot = None
            return lot, owner
        except Exception:
            pass
    # Fallback regex for lot number
    m2 = re.search(r"\b(\d{1,3}(?:-[0-9A-Z]+)*)\b", text)
    return (m2.group(1) if m2 else None), None


def ocr_sheet(sheet: str, workers: int = C.OCR_MAX_WORKERS) -> dict:
    workers = min(int(workers), C.OCR_MAX_WORKERS)
    pjson = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    img = cv2.imread(C.image_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape

    tasks = []
    for p in pjson["parcels"]:
        bx, by, bw, bh = p["bbox_px"]
        pad = 24
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(W, bx + bw + pad)
        y1 = min(H, by + bh + pad)
        crop = img[y0:y1, x0:x1].copy()
        # Mask strictly outside polygon to pure white
        mask = np.zeros(crop.shape, dtype=np.uint8)
        pts = np.round(np.asarray(p["rings_px"][0], dtype=np.float64)).astype(np.int32) - np.array([x0, y0])
        cv2.fillPoly(mask, [pts], 1)
        for hr in p["rings_px"][1:]:
            hpts = np.round(np.asarray(hr, dtype=np.float64)).astype(np.int32) - np.array([x0, y0])
            cv2.fillPoly(mask, [hpts], 0)
        # Keep only pixels slightly inside so border lines don't confuse OCR
        crop[mask == 0] = 255
        # Resize very large crops down to max 1024 px, upscale tiny crops to >= 256 px
        mx = max(crop.shape)
        if mx > 1024:
            sc = 1024.0 / mx
            crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        elif mx < 256 and mx > 0:
            sc = 256.0 / mx
            crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
        tasks.append((p["id"], p["area_acres_utm"], crop))

    results = {}
    def work(item):
        pid, ac, crop = item
        txt = _call_ocr(crop)
        lot, owner = _parse_ocr(txt)
        return pid, {"id": pid, "area_acres_utm": ac, "lot_ocr": lot, "owner_ocr": owner, "raw": txt}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pid, rec in ex.map(work, tasks):
            results[str(pid)] = rec

    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.ocr.json")
    with open(out_path, "w") as f:
        json.dump({"sheet": sheet, "n": len(results), "results": results}, f, indent=2)
    n_lot = sum(1 for r in results.values() if r["lot_ocr"])
    print(f"OCR map_{sheet:2s}: {n_lot}/{len(results)} got lot guess", flush=True)
    return results


def main():
    sheets = sys.argv[1:] or C.ALL_SHEETS
    for s in sheets:
        ocr_sheet(s)


if __name__ == "__main__":
    main()
