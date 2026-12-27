"""Selective, cached glm-ocr runner for Windsor parcel polygon crops.

Strict concurrency cap: max_workers <= 3 (shared local glm-ocr server).
Caches every result to data/windsor/work/glm_ocr_cache.json keyed by '<sheet>:<uid>'
so reruns resume cleanly without re-querying unchanged polygons.
"""
from __future__ import annotations
import base64
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.request
import cv2
import numpy as np

cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

CACHE_PATH = os.path.join(C.WORK_DIR, "glm_ocr_cache.json")
_lock = threading.Lock()


def load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        try:
            return json.load(open(CACHE_PATH))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict) -> None:
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE_PATH)


def ocr_image_bytes(png_bytes: bytes, prompt: str = "Text Recognition:", timeout: int = 60) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    payload = json.dumps({
        "model": C.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 256,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        C.OCR_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:
            if attempt == 2:
                return f"__ERROR__: {e}"
            time.sleep(1.5 * (attempt + 1))
    return ""


# Title-block & boilerplate scrubbing (in case a crop overlaps collar/notes)
BOILERPLATE_PATTERNS = [
    r"FOR ASSESSMENT PURPOSES ONLY",
    r"NOT FOR PROPERTY CONVEYANCES",
    r"JOHN E\.?\s*O'?DONNELL",
    r"PREPARED BY PHOTOGRAMMETRIC",
    r"AUBURN,?\s*MAINE",
    r"PROPERTY MAP",
    r"TOWN OF WINDSOR",
    r"SCALE IN FEET",
    r"ADJACENT SHEET",
    r"COMMON OWNERSHIP",
    r"DEVELOPMENT LOT",
    r"SCALED DIMENSION",
    r"NO PARCEL",
    r"DISCLAIMER",
    r"MATCH ?LINE",
    r"^M\.?\s*L\.?$",
    r"^R-?\d{1,2}$",
    r"^U-?\d{1,2}$",
    r"^(WHITEFIELD|JEFFERSON|SOMERVILLE|CHINA|VASSALBORO|AUGUSTA|WINDSOR|MAINE)$",
    r"^```",
    r"MARKDOWN",
    r"^(HTML|TABLE|TR|TD|BODY|PRE|CODE)$",
    r"\\?(?:BEGIN|END)\{",
    r"LATEX",
    r"IMAGE|PHOTO|MAP$",
    r"REVISED TO",
    r"THE IMAGE IS",
    r"DOES NOT CONTAIN",
    r"DO NOT REPRESENT",
    r"BLANK MAP",
    r"LANDMARKS OR FEATURES",
    r"GEOGRAPHICAL DETAILS",
    r"SPECIFIC LANDMARKS",
    r"OUTLINE OF A REGION",
    r"HTML CODE",
    r"RECTANGLE",
    r"\bASSESSMENT\b",
    r"\bPURPOSES\b",
    r"\bCONVEYANCES?\b",
    r"\bPARCELS?\b",
    r"\bONLY\b",
    r"\bPROPERTY\b",
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.I)


def scrub_text(raw: str) -> str:
    # Strip markdown code fences and HTML tags before line filtering
    s_all = re.sub(r"```[a-zA-Z]*", "", raw or "")
    s_all = re.sub(r"<[^>]+>", " ", s_all)
    lines = []
    for ln in s_all.splitlines():
        s = ln.strip()
        if not s:
            continue
        if BOILERPLATE_RE.search(s):
            continue
        lines.append(s)
    return "\n".join(lines)


def parse_parcel_ocr(raw_text: str) -> dict:
    """Extract candidate lot_id(s), acreage(s), and owner lines from glm-ocr text.

    Handles inline combinations commonly returned by glm-ocr on Windsor maps, e.g.:
      '74 A' -> lot '74A'
      '45 JOSLYN' -> lot '45', owner 'JOSLYN'
      '27B AUSTIN' -> lot '27B', owner 'AUSTIN'
      'DESCHAINE 6 D 65 AC' -> lot '6D', owner 'DESCHAINE', acre 65.0
      'FRENCH 6 56 AC' -> lot '6', owner 'FRENCH', acre 56.0
      '72 AC HUSSEY' -> acre 72.0, owner 'HUSSEY'
    """
    text = scrub_text(raw_text)
    lots = []
    acres = []
    owners = []
    ac_re = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[±+\-]\s*)?(?:AC|A\.?C\.?|ACRES?)\b", re.I)
    lot_full_re = re.compile(r"^(\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?)$", re.I)
    lot_sp_re = re.compile(r"^(\d{1,3})\s+([A-Z])$", re.I)
    lead_lot_re = re.compile(r"^(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)?)\s+([A-Z][A-Z ,.'&/\-]{2,})$", re.I)
    trail_lot_sp_re = re.compile(r"^([A-Z][A-Z ,.'&/\-]{2,}?)\s+(\d{1,3})\s+([A-Z])$", re.I)
    trail_lot_re = re.compile(r"^([A-Z][A-Z ,.'&/\-]{2,}?)\s+(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)?)$", re.I)

    def _add_lot(cand: str):
        c = cand.upper().replace(" ", "")
        m_num = re.match(r"^(\d+)", c)
        if m_num and 1 <= int(m_num.group(1)) <= 250:
            if c not in lots:
                lots.append(c)

    for ln in text.splitlines():
        s = ln.strip().upper().replace("±", "")
        s = re.sub(r"\s+", " ", s).strip()
        if not s or len(s) > 60:
            continue
        # Extract acreage anywhere on the line (even '72 AC HUSSEY' or 'DESCHAINE 6 D 65 AC')
        for m_ac in ac_re.finditer(s):
            try:
                val = float(m_ac.group(1))
                if 0.01 <= val <= 5000:
                    acres.append(val)
            except ValueError:
                pass
        s = ac_re.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip(" ,.-:;")
        if not s:
            continue
        # Case 1: standalone lot id ('74A', '15-3', '27B', '5', '12') -- check BEFORE dimension filter!
        if lot_full_re.match(s):
            _add_lot(s)
            continue
        # Drop pure dimension / road / water lines (e.g. "240'", "134' 125'", "200±")
        if re.match(r"^[\d\s'\".,+\-/]+$", s):
            continue
        if re.search(r"\b(ROAD|RD|LANE|LN|DRIVE|DR|ROUTE|RTE|BROOK|POND|RIVER|STREAM|R/W|ROW|EASEMENT|M\.L\.|CEMETERY)\b", s):
            continue
        # Case 2: lot id with space before suffix letter ('74 A', '6 D')
        m = lot_sp_re.match(s)
        if m:
            _add_lot(f"{m.group(1)}{m.group(2)}")
            continue
        # Case 3: leading lot id + owner ('45 JOSLYN', '27B AUSTIN')
        m = lead_lot_re.match(s)
        if m:
            _add_lot(m.group(1))
            rest = m.group(2).strip(" ,.-")
            if len(re.sub(r"[^A-Z]", "", rest)) >= 4 and not BOILERPLATE_RE.search(rest):
                owners.append(rest)
            continue
        # Case 4: owner + trailing lot + space + suffix ('DESCHAINE 6 D')
        m = trail_lot_sp_re.match(s)
        if m:
            rest = m.group(1).strip(" ,.-")
            _add_lot(f"{m.group(2)}{m.group(3)}")
            if len(re.sub(r"[^A-Z]", "", rest)) >= 4 and not BOILERPLATE_RE.search(rest):
                owners.append(rest)
            continue
        # Case 5: owner + trailing lot ('FRENCH 6', 'SOUCY 15')
        m = trail_lot_re.match(s)
        if m:
            rest = m.group(1).strip(" ,.-")
            _add_lot(m.group(2))
            if len(re.sub(r"[^A-Z]", "", rest)) >= 4 and not BOILERPLATE_RE.search(rest):
                owners.append(rest)
            continue
        # Case 6: plain owner name
        if re.search(r"[A-Z]{2,}", s) and len(re.sub(r"[^A-Z]", "", s)) >= 4 and not BOILERPLATE_RE.search(s):
            owners.append(s)
    return {
        "raw": raw_text,
        "lots": lots,
        "acres": acres,
        "owners": owners,
    }


def make_parcel_crop(face_gray: np.ndarray, ring_px: list, bbox_px: list, pad_frac: float = 0.08, max_dim: int = 768) -> bytes | None:
    H, W = face_gray.shape
    rx, ry, rw, rh = [int(v) for v in bbox_px]
    px_pad = max(12, int(max(rw, rh) * pad_frac))
    x0 = max(0, rx - px_pad)
    y0 = max(0, ry - px_pad)
    x1 = min(W, rx + rw + px_pad)
    y1 = min(H, ry + rh + px_pad)
    if x1 <= x0 + 5 or y1 <= y0 + 5:
        return None
    sub = face_gray[y0:y1, x0:x1].copy()
    # Mask exterior to soft light-gray (245) so adjacent parcel labels don't confuse glm-ocr,
    # keeping a small dilation (12px) so labels sitting slightly on a border stay legible.
    mask = np.zeros(sub.shape, dtype=np.uint8)
    pts = np.round(np.array(ring_px, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    # Slightly dilate mask to preserve border-touching characters
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_d = cv2.dilate(mask, ker)
    sub[mask_d == 0] = 255
    # Resize to fit max_dim while preserving legibility (upscale tiny parcels slightly, downscale huge ones)
    sh, sw = sub.shape
    md = max(sh, sw)
    if md > max_dim:
        sc = max_dim / float(md)
        sub = cv2.resize(sub, (max(1, int(sw * sc)), max(1, int(sh * sc))), interpolation=cv2.INTER_AREA)
    elif md < 180:
        sc = min(2.5, 220.0 / float(md))
        sub = cv2.resize(sub, (max(1, int(sw * sc)), max(1, int(sh * sc))), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def ocr_targets(targets_by_sheet: dict[str, list[dict]], max_workers: int = 3) -> dict:
    """targets_by_sheet: {sheet: [{key, ring_px, bbox_px}, ...]}. Returns cache dict."""
    max_workers = max(1, min(3, max_workers))
    cache = load_cache()
    jobs = []
    for sheet, items in sorted(targets_by_sheet.items()):
        todo = [it for it in items if it["key"] not in cache or str(cache[it["key"]].get("raw", "")).startswith("__ERROR__")]
        if todo:
            jobs.append((sheet, todo))
    total_todo = sum(len(t) for _, t in jobs)
    print(f"glm-ocr: {len(cache)} cached, {total_todo} new crops to process (workers={max_workers})", flush=True)
    if total_todo == 0:
        return cache

    done = 0
    t0 = time.time()
    for sheet, todo in jobs:
        meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
        x0, y0, x1, y1 = meta["frame_px"]
        pad = max(3, int(meta["dpi"] / 100))
        gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
        face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
        crops = []
        for it in todo:
            b = make_parcel_crop(face, it["ring_px"], it["bbox_px"])
            if b is not None:
                crops.append((it["key"], b))

        def _work(item):
            key, png_bytes = item
            raw = ocr_image_bytes(png_bytes)
            return key, parse_parcel_ocr(raw)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for key, parsed in ex.map(_work, crops):
                with _lock:
                    cache[key] = parsed
                    done += 1
                    if done % 50 == 0 or done == total_todo:
                        save_cache(cache)
                        rate = done / max(0.1, time.time() - t0)
                        print(f"  glm-ocr progress: {done}/{total_todo} ({rate:.2f} crops/s)", flush=True)
        save_cache(cache)
    return cache
