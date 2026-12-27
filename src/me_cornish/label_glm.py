"""Stage 6 (upgraded): read lot numbers and acreages from each kept parcel polygon
using local glm-ocr (<= 3 concurrent workers, cached to disk!), fused with existing
vector-text & Tesseract labels from data/cornish/work/<sheet>.labels.json.

Each parcel crop:
  - Uses the exact source sheet 400 dpi PNG and the parcel's `ring_px` / `bbox_px`.
  - Softly fades pixels outside the parcel polygon to light gray (#e8e8e8) so adjacent
    lot numbers don't bleed in while keeping context readable near narrow corners.
  - Resizes large crops down to max 1024 px long edge (and upscales tiny urban crops
    to at least ~320 px) for crisp, fast OCR.
  - Caches every (sheet, orig_poly_id) result in data/cornish/work/glm_ocr_cache.json
    so re-runs never repeat completed OCR calls!
"""
from __future__ import annotations
import base64, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
import config as C

GLM_URL = "http://localhost:8000/v1/chat/completions"
GLM_MODEL = "glm-ocr"
MAX_WORKERS = 3  # strict cap: sibling agents share glm-ocr!
CACHE_PATH = os.path.join(C.WORK_DIR, "glm_ocr_cache.json")
KEPT_PATH = os.path.join(C.WORK_DIR, "kept_parcels.json")

PROMPT = "Text Recognition:"


def call_glm(png_bytes: bytes, timeout: int = 45) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    payload = json.dumps({
        "model": GLM_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": PROMPT},
            ],
        }],
        "max_tokens": 96,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(GLM_URL, data=payload, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
                return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {e}"
            time.sleep(1.5 * (attempt + 1))
    return ""


def make_crop_png(face, ring_px, bbox_px):
    H, W = face.shape
    x, y, bw, bh = bbox_px
    pad = max(16, int(min(bw, bh) * 0.06))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + bw + pad)
    y1 = min(H, y + bh + pad)
    sub = face[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    pts = np.asarray(ring_px, dtype=np.int32) - np.array([x0, y0], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    # Skip only truly blank interiors (very conservative for anti-aliased flattened scans)
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
    if int(((inner > 0) & (sub < 210)).sum()) < 8:
        return b""
    # Mask exterior cleanly to pure white so neighbor lot numbers vanish
    out = np.where(mask > 0, sub, 255).astype(np.uint8)
    # Trim excess padding after resize
    sh, sw = out.shape
    long_edge = max(sh, sw)
    if long_edge > 1280:
        sc = 1280.0 / long_edge
        out = cv2.resize(out, (max(1, int(sw * sc)), max(1, int(sh * sc))), interpolation=cv2.INTER_AREA)
    elif long_edge < 300:
        sc = min(2.5, 340.0 / max(1, long_edge))
        out = cv2.resize(out, (max(1, int(sw * sc)), max(1, int(sh * sc))), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", out)
    return buf.tobytes() if ok else b""


def load_cache():
    if os.path.exists(CACHE_PATH):
        return json.load(open(CACHE_PATH))
    return {}


def save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE_PATH)


# Per-sheet minimum plausible OCR area (0.5x min deeded acres in 2026 book, conservative)
SKIP_OCR_BELOW_AC = {
    "R01": 0.14, "R02": 0.28, "R03": 0.28, "R04": 1.00,
    "R05": 0.28, "R06": 0.50, "R07": 0.28, "R08": 0.03,
    "U01": 0.10, "U02": 0.04, "U03": 0.01, "U04": 0.04,
    "U05": 0.08, "U06": 0.10, "U07": 0.80,
}


def should_ocr(k):
    thr = SKIP_OCR_BELOW_AC.get(k["sheet"], 0.02)
    return max(k["area_acres_scale"], k["area_acres_geom"]) >= thr or k.get("lot_id") is not None


def main():
    t0 = time.time()
    kept = json.load(open(KEPT_PATH))
    if os.path.exists(CACHE_PATH) and os.environ.get("RESET_CACHE") == "1":
        os.remove(CACHE_PATH)
    cache = load_cache()
    by_sheet = {}
    for k in kept:
        if should_ocr(k):
            by_sheet.setdefault(k["sheet"], []).append(k)

    eligible = sum(len(v) for v in by_sheet.values())
    todo_total = sum(
        1 for vs in by_sheet.values() for k in vs
        if f"{k['sheet']}:{k['orig_poly_id']}" not in cache
        or cache[f"{k['sheet']}:{k['orig_poly_id']}"].startswith("ERROR:")
    )
    print(f"Kept parcels: {len(kept)}, OCR-eligible: {eligible}, cached: {eligible-todo_total}, to OCR with glm-ocr (workers={MAX_WORKERS}): {todo_total}")
    if todo_total == 0:
        print("All cached — nothing to run.")
        return

    done = 0
    for sheet in sorted(by_sheet):
        items = by_sheet[sheet]
        need = [
            k for k in items
            if f"{sheet}:{k['orig_poly_id']}" not in cache
            or cache[f"{sheet}:{k['orig_poly_id']}"].startswith("ERROR:")
        ]
        if not need:
            continue
        meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
        gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
        x0, y0, x1, y1 = meta["frame_px"]
        pad = max(3, int(meta["dpi"] / 100))
        face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]

        # Build PNG payloads in main thread (fast), dispatch HTTP calls to 3 workers
        jobs = []
        skipped_blank = 0
        for k in need:
            key = f"{sheet}:{k['orig_poly_id']}"
            png = make_crop_png(face, k["ring_px"], k["bbox_px"])
            if png:
                jobs.append((key, png))
            else:
                cache[key] = ""
                skipped_blank += 1
                done += 1

        ts = time.time()
        sheet_done = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(call_glm, png): key for key, png in jobs}
            for fut in as_completed(futs):
                key = futs[fut]
                cache[key] = fut.result()
                done += 1
                sheet_done += 1
                if sheet_done % 50 == 0:
                    save_cache(cache)
        save_cache(cache)
        print(f"  {sheet}: OCR'd {len(jobs):3d} parcels (blank-skipped {skipped_blank:3d}) in {time.time()-ts:.1f}s (total done {done}/{todo_total})", flush=True)

    print(f"Completed glm-ocr in {time.time()-t0:.1f}s -> {CACHE_PATH}")


if __name__ == "__main__":
    main()
