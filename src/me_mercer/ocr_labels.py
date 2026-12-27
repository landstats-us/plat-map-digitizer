"""Stage 3: Render pure-red text from SHEET-1..15.pdf directly via PyMuPDF color rasterization
and OCR isolated lot labels with local glm-ocr (<= 4 workers).

Why direct PDF rasterization + RGB red-channel masking instead of redrawing `get_drawings()`?
AutoCAD PDF SHX/TrueType outlines include multi-subpath glyphs that create stray closing chords
when redrawn naively via `new_shape()`. Native PyMuPDF rasterization at 400-500 DPI followed by
`(R - G > 60) & (R - B > 60)` yields laser-sharp black-on-white typography for every lot number.

Outputs:
  * data/mercer/intermediate/ocr_cache.json
  * data/mercer/intermediate/ocr_labels.json
"""
from __future__ import annotations
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
import re
import threading
import urllib.request
import cv2
import numpy as np
from PIL import Image
import pymupdf
import config as C

# Valid Mercer lot labels: '1', '9-1', '13-2-1', '48-1B-1', '3A', '29C', '42-5A', '3-1-1-2', etc.
_LOT_RE = re.compile(r"^\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?){0,4}$")


def _render_red_mask(sheet: str, dpi: int = 450) -> tuple[np.ndarray, float, float, float]:
    """Rasterize the PDF natively at `dpi` and keep pure-red text pixels inside the map area."""
    doc = pymupdf.open(C.sheet_pdf_path(sheet))
    page = doc[0]
    W, H = float(page.rect.width), float(page.rect.height)
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    scale_x = pix.width / W
    scale_y = pix.height / H
    scale = 0.5 * (scale_x + scale_y)
    doc.close()

    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    mask = ((r > 130) & ((r - g) > 55) & ((r - b) > 55)).astype(np.uint8) * 255

    # Zero out frame border, bottom legend/title strip, and top-left north arrow
    mh, mw = mask.shape
    mask[:, :int(55 * scale_x)] = 0
    mask[:, int((W - 55) * scale_x):] = 0
    mask[:int(30 * scale_y), :] = 0
    mask[int((H - 78) * scale_y):, :] = 0
    if int(sheet) <= 12:
        mask[:int(250 * scale_y), :int(140 * scale_x)] = 0
    else:
        mask[:int(300 * scale_y), :int(260 * scale_x)] = 0

    return mask, W, H, scale


def _cluster_labels(mask: np.ndarray, scale: float, H: float) -> list[dict]:
    """Group individual digits/hyphens/letters of each lot label horizontally without merging neighbors."""
    # Tight horizontal dilation (2.4 pt wide, 0.5 pt tall) keeps '18-2-1' joined while separating
    # stacked 'HANCOCK' / '18-2' and side-by-side '19-6' / '19-7'!
    k_w = max(5, int(round(scale * 2.4)))
    k_h = max(3, int(round(scale * 0.5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    closed = cv2.dilate(mask, kernel, iterations=1)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    clusters = []
    for i in range(1, n_cc):
        x, y, w, h, _ = stats[i]
        sub = mask[y:y + h, x:x + w]
        ys, xs = np.where(sub > 0)
        if len(xs) < 15:
            continue
        ix0, ix1 = x + int(xs.min()), x + int(xs.max())
        iy0, iy1 = y + int(ys.min()), y + int(ys.max())
        iw_pt = (ix1 - ix0) / scale
        ih_pt = (iy1 - iy0) / scale
        if ih_pt < 2.2 or iw_pt < 1.2:
            continue
        cx_pt = 0.5 * (ix0 + ix1) / scale
        cy_pt = H - 0.5 * (iy0 + iy1) / scale
        clusters.append({
            "px_box": [ix0, iy0, ix1, iy1],
            "cx": round(cx_pt, 2),
            "cy": round(cy_pt, 2),
            "w_pt": round(iw_pt, 2),
            "h_pt": round(ih_pt, 2),
        })
    return clusters


def _crop_png_bytes(mask: np.ndarray, px_box: list[int], scale: float, target_h: int = 96) -> bytes:
    mh, mw = mask.shape
    x0, y0, x1, y1 = px_box
    pad_x = max(4, int(round(scale * 1.4)))
    pad_y = max(4, int(round(scale * 1.2)))
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(mw, x1 + pad_x + 1), min(mh, y1 + pad_y + 1)
    # Invert so crisp black digits on white
    crop = 255 - mask[y0:y1, x0:x1]
    crop = cv2.copyMakeBorder(crop, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=255)
    ch, cw = crop.shape
    if ch != target_h:
        f = target_h / float(ch)
        interp = cv2.INTER_CUBIC if f > 1.0 else cv2.INTER_AREA
        crop = cv2.resize(crop, (max(1, int(round(cw * f))), target_h), interpolation=interp)
    im = Image.fromarray(crop, mode="L").convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _call_glm_ocr(png_bytes: bytes, timeout: int = 30) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {
                        "type": "text",
                        "text": "Read the exact tax map lot number or word in this image. Return only the characters (digits, hyphens, letters) with no spaces or explanation.",
                    },
                ],
            }
        ],
    }
    req = urllib.request.Request(
        C.OCR_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def _clean_lot_text(raw: str) -> str | None:
    s = raw.strip().upper()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return None
    # Prefer a line matching lot regex if road name + lot number ever share a crop
    for ln in lines:
        t = ln.replace("—", "-").replace("–", "-").replace("_", "-").replace(" ", "")
        t = re.sub(r"[^0-9A-Z-]", "", t)
        if _LOT_RE.fullmatch(t):
            if re.fullmatch(r"\d+", t) and (int(t) == 0 or int(t) > 120):
                continue
            return t
    return None


def main() -> None:
    C.ensure_dirs()
    cache = {}
    if os.path.exists(C.OCR_CACHE_JSON):
        cache = json.load(open(C.OCR_CACHE_JSON))
    cache_lock = threading.Lock()

    all_items = []
    for s in C.ALL_SHEETS:
        dpi = 450 if int(s) <= 10 else 300
        mask, W, H, scale = _render_red_mask(s, dpi=dpi)
        clusters = _cluster_labels(mask, scale, H)
        n_cand = 0
        for cl in clusters:
            # Skip very long road names (> 48 pt wide or > 26 pt tall)
            if cl["w_pt"] > 48.0 or cl["h_pt"] > 26.0:
                continue
            png = _crop_png_bytes(mask, cl["px_box"], scale)
            hkey = "v2_" + hashlib.sha1(png).hexdigest()[:16]
            all_items.append({
                "sheet": s,
                "cx": cl["cx"],
                "cy": cl["cy"],
                "w_pt": cl["w_pt"],
                "h_pt": cl["h_pt"],
                "hash": hkey,
                "png": png,
            })
            n_cand += 1
        print(f"SHEET-{s:>2s}: {len(clusters):4d} raw red clusters -> {n_cand:4d} OCR candidates")

    to_run = {}
    for it in all_items:
        if it["hash"] not in cache and it["hash"] not in to_run:
            to_run[it["hash"]] = it["png"]
    print(f"Total candidates: {len(all_items)}; unique uncached images for glm-ocr: {len(to_run)} (workers={C.OCR_WORKERS})")

    done = 0
    errors = 0

    def _worker(kv):
        hkey, png = kv
        for attempt in range(2):
            try:
                return hkey, _call_glm_ocr(png), None
            except Exception as e:
                if attempt == 1:
                    return hkey, "", str(e)

    if to_run:
        with ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            futs = [ex.submit(_worker, kv) for kv in to_run.items()]
            for fut in as_completed(futs):
                hkey, txt, err = fut.result()
                done += 1
                if err:
                    errors += 1
                else:
                    with cache_lock:
                        cache[hkey] = txt
                if done % 150 == 0 or done == len(to_run):
                    print(f"  OCR progress: {done}/{len(to_run)} (errors={errors})")
                    with cache_lock:
                        with open(C.OCR_CACHE_JSON, "w") as f:
                            json.dump(cache, f)

    by_sheet: dict[str, list[dict]] = {s: [] for s in C.ALL_SHEETS}
    n_valid = 0
    for it in all_items:
        raw_txt = cache.get(it["hash"], "")
        lot = _clean_lot_text(raw_txt)
        if lot:
            n_valid += 1
        by_sheet[it["sheet"]].append({
            "cx": it["cx"],
            "cy": it["cy"],
            "w_pt": it["w_pt"],
            "h_pt": it["h_pt"],
            "raw": raw_txt,
            "lot": lot,
        })

    with open(C.OCR_LABELS_JSON, "w") as f:
        json.dump(by_sheet, f, indent=1)
    print(f"Wrote {C.OCR_LABELS_JSON}: {n_valid}/{len(all_items)} matched valid lot pattern")
    for s in C.ALL_SHEETS:
        vv = [x for x in by_sheet[s] if x["lot"]]
        print(f"  SHEET-{s:>2s}: {len(vv):3d} lot tokens / {len(by_sheet[s]):3d} red clusters | sample={[x['lot'] for x in vv[:14]]}")


if __name__ == "__main__":
    main()
