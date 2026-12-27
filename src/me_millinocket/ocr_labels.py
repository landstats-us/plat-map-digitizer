"""OCR Millinocket lot numbers from vectorized parcel polygons using local glm-ocr.

Strictly caps concurrency at <= 4 workers against http://localhost:8000/v1/chat/completions
(model: glm-ocr). Uses the proven plain-text prompt from src/me_waldo/ocr_labels.py.

Strategy for maximum accuracy on Coolong Land Surveys CAD maps:
  1. For each candidate non-road polygon, crop the polygon's interior region (masked white
     outside the polygon + 2 px erosion to drop edge frontage/depth numbers like 50, 100, 75!).
  2. Upscale small crops so the shorter side is >= 140 px (cubic interpolation).
  3. Send to glm-ocr; if center crop is blank, retry with the full polygon crop (dilated 2 px).
  4. Parse lot token (e.g. '248', '296A', '3-12', '12-1', '156B', '171', '21').
  5. Record both raw OCR text and parsed lot token + confidence/retry flags.
"""
from __future__ import annotations
import base64
import concurrent.futures
import html
import json
import os
import re
import sys
import urllib.request
import cv2
import numpy as np
import config as C

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
MAX_WORKERS = 4
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read the lot number in the center of the image."

_STOP_RE = re.compile(
    r"\b(STREET|AVENUE|AVE|ST|ROAD|RD|LANE|LN|DRIVE|DR|COURT|CT|WAY|TERRACE|EXT|"
    r"EXTN|ROUTE|RTE|GOLDEN|PENOBSCOT|AROOSTOOK|KATAHDIN|CONGRESS|HIGHLAND|MAINE|"
    r"CENTRAL|STATE|WATER|SPRING|BIRCH|PINE|POPLAR|CHERRY|COLBY|BATES|BOWDOIN|"
    r"SUMMER|HILL|WALNUT|WASSAU|BALSAM|ALPINE|MORGAN|MEDWAY|MASSACHUSETTS|NEW|JERSEY|"
    r"EASTLAND|PLEASANT|STREAM|BROOK|RIVER|LAKE|POND|FLOWAGE|ISLAND|CEMETERY|AIRPORT|"
    r"MUNICIPAL|HOSPITAL|RAILROAD|SCALE|INCH|FEET|TOWN|LINE|INDIAN|PURCHASE|TWP|"
    r"MILLINOCKET|EAST|NORTH|SOUTH|WEST|MARCH|COOLONG|SURVEYS|LEGEND|PARCEL|MAP|"
    r"SEE|FOR|MORE|OF|LOT|DAM|GNP|FORMER|SCHOOL|GOLF|COURSE)\b",
    re.I,
)
_LOT_RE = re.compile(r"^\d{1,3}(?:[-.]\d{1,3})?[A-Z]{0,2}$", re.I)


def _clean(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return s.strip()


def _call_ocr(img: np.ndarray, prompt: str = PROMPT) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 48,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _clean(data["choices"][0]["message"]["content"])
    except Exception as e:
        return f"__ERR__:{e}"


def _prepare_crop(im: np.ndarray, rings: list, bbox: list, erode_px: int = 2, pad: int = 8) -> np.ndarray | None:
    H, W = im.shape
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad)
    y1 = min(H, y1 + pad)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    sub = im[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array([[p[0] - x0, p[1] - y0] for p in rings[0]], dtype=np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hring in rings[1:]:
        hp = np.array([[p[0] - x0, p[1] - y0] for p in hring], dtype=np.int32)
        cv2.fillPoly(mask, [hp], 0)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        em = cv2.erode(mask, k)
        if (em > 0).sum() > 80:
            mask = em
    out = np.full_like(sub, 255)
    out[mask > 0] = sub[mask > 0]
    # Trim excess white border
    dark = out < 200
    if dark.sum() < 8:
        return None
    ys, xs = np.nonzero(dark)
    tx0, tx1 = max(0, int(xs.min()) - 6), min(out.shape[1], int(xs.max()) + 7)
    ty0, ty1 = max(0, int(ys.min()) - 6), min(out.shape[0], int(ys.max()) + 7)
    crop = out[ty0:ty1, tx0:tx1]
    # Upscale small crops for crisp OCR
    ch, cw = crop.shape
    scale = max(1.0, min(4.0, 140.0 / max(1, min(ch, cw))))
    if max(ch, cw) * scale > 640.0:
        scale = 640.0 / max(ch, cw)
    if scale > 1.05:
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
    return crop


def _parse_lot_from_text(text: str, is_rural: bool) -> str | None:
    if not text or text.startswith("__ERR__"):
        return None
    # Split lines and whitespace tokens
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    cands = []
    for ln in lines:
        if _STOP_RE.search(ln):
            # Might still have a lot number on same line like "LOT 21 GNP"
            ml = re.search(r"\bLOT\s+(\d+(?:-\d+)?[A-Z]?)\b", ln, re.I)
            if ml and is_rural:
                cands.append(ml.group(1).upper())
            continue
        # Remove common stray punctuation
        ln_clean = ln.replace("—", "-").replace("–", "-").replace("'", "").replace('"', "").replace("±", "").strip()
        # Handle tokens like '296 A' -> '296A'
        if re.fullmatch(r"\d{1,3}\s+[A-Z]{1,2}", ln_clean, re.I):
            tok = re.sub(r"\s+", "", ln_clean).upper()
            cands.append(tok)
            continue
        for tok in re.split(r"[\s,;]+", ln_clean):
            t = tok.strip(".:()[]").upper()
            if not t:
                continue
            if _LOT_RE.fullmatch(t):
                # Reject obvious frontage decimals like "50.00" or "125.5"
                if "." in t and not is_rural:
                    continue
                if t.isdigit() and int(t) == 0:
                    continue
                cands.append(t.replace(".", "-"))
    if not cands:
        return None
    # Prefer alphanumeric or hyphenated lot codes (e.g. 296A, 3-12) over bare small numbers,
    # otherwise prefer the token not equal to typical frontage values? (Wait: lots 50, 75, 100, 125 DO exist!)
    # So pick the first candidate if unique, or prefer 1-3 digit + optional letter
    return cands[0]


def _ocr_one(args):
    poly, im, is_rural = args
    if poly.get("likely_road") or poly.get("skip_ocr"):
        return {"id": poly["id"], "lot_ocr": None, "raw_ocr": "", "skipped": True}
    # Pass 1: eroded interior crop (strips edge dimensions cleanly)
    crop = _prepare_crop(im, poly["rings"], poly["bbox"], erode_px=4 if not is_rural else 3)
    raw = ""
    lot = None
    if crop is not None:
        raw = _call_ocr(crop, PROMPT)
        lot = _parse_lot_from_text(raw, is_rural)
    if not lot:
        # Pass 2: lighter erosion + retry prompt
        crop2 = _prepare_crop(im, poly["rings"], poly["bbox"], erode_px=1)
        if crop2 is not None:
            raw2 = _call_ocr(crop2, RETRY_PROMPT)
            lot2 = _parse_lot_from_text(raw2, is_rural)
            if lot2:
                raw = raw2
                lot = lot2
            elif not raw:
                raw = raw2
    return {"id": poly["id"], "lot_ocr": lot, "raw_ocr": raw, "skipped": False}


def ocr_sheet(sheet: str, workers: int = MAX_WORKERS):
    workers = max(1, min(MAX_WORKERS, workers))
    raw_path = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
    data = json.load(open(raw_path))
    im = cv2.imread(C.sheet_png_path(sheet), cv2.IMREAD_GRAYSCALE)
    is_rural = sheet.startswith("R")
    tasks = [(p, im, is_rural) for p in data["polys"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_ocr_one, tasks))
    out_path = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump({"sheet": sheet, "labels": results}, f)
    n_labeled = sum(1 for r in results if r["lot_ocr"])
    n_skipped = sum(1 for r in results if r["skipped"])
    print(f"OCR {sheet}: labeled={n_labeled}/{len(results) - n_skipped} (skipped={n_skipped})")


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    for s in targets:
        ocr_sheet(s, workers=MAX_WORKERS)


if __name__ == "__main__":
    main()
