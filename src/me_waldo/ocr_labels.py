"""Stage 4: OCR lot numbers and printed acreages from each digitized parcel using
local glm-ocr (http://localhost:8000/v1/chat/completions).

Benchmark findings (2026-12-27, 13 real crops + 6 polygon-masked crops):
  * A JSON prompt with an example literal ("acres": 12.34) caused glm-ocr to echo
    12.34 on 100% of images (0/13 accuracy).
  * Plain-text "Text Recognition:\\nPreserve spaces and line breaks." achieves
    10-12/13 accuracy and is 4.7x faster (~0.057s/crop).
  * Rare fused outputs (e.g. "95.12.04AC") are disambiguated using the polygon's
    calibrated area_acres_scale when provided.

Output: data/waldo/work/map_<sheet>.labels.json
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
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read all text in the image line by line."

_ACRES_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|RIVER|BROOK|STREAM|"
    r"CEMETERY|RAILROAD|COMPANY|EASEMENT|BELFAST|BROOKS|MORRILL|SWANVILLE|"
    r"KNOX|WALDO|TRAIL|MOOSE|HEAD|WAY|DRIVE|DR|R/?W|NO\s+PARCEL|"
    r"IN\s+CONTENTION|IN-CONTENTION|M\.?L\.?)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^\d+(?:[.\-]\d+)*(?:[A-Z])?$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:[.\-]\d+)*\b")
_FUSED_LOT_AC_RE = re.compile(r"^(\d+(?:\.\d+)*?)(\d+\.\d+)\s*A\.?C\.?$", re.I)


def _clean_ocr_markup(text: str) -> str:
    """Normalize HTML tables / LaTeX wrappers that glm-ocr occasionally emits."""
    s = html.unescape(text or "")
    # Unwrap \frac{num}{den} -> num\nden
    s = re.sub(r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) is not None else "", s)
    # Remove \textcircled{...}
    s = re.sub(r"\$?\\textcircled\{([^}]*)\}\$?", r" \1 ", s)
    # Convert table cell boundaries to newlines, strip remaining tags
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return s.strip()


def _parse_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return None


def _split_fused(tok: str, hint_acres: float | None = None):
    """Split rare fused strings like '95.12.04AC' or '41.85AC' using area hint."""
    clean = tok.replace(" ", "")
    m = re.fullmatch(r"(\d+(?:[.\-]\d+)*?)(A\.?C\.?)", clean, re.I)
    if not m:
        return None, None
    body = m.group(1)
    cands = []
    # Try every split point into (lot, acres)
    for i in range(1, len(body)):
        lp, ap = body[:i], body[i:]
        if lp.endswith(".") or lp.endswith("-") or ap.startswith("."):
            continue
        if not re.fullmatch(r"\d+(?:[.\-]\d+)*", lp):
            continue
        av = _parse_float(ap)
        if av is None or av <= 0 or av > 10000:
            continue
        if hint_acres is not None and hint_acres > 0:
            ratio = av / hint_acres
            if 0.35 <= ratio <= 2.8:
                cands.append((abs(np.log(ratio)), lp, av))
        else:
            # Prefer a split with a decimal point in acres and sensible lot number
            if "." in ap and len(ap.split(".")[1]) == 2:
                cands.append((0.0, lp, av))
    if not cands:
        return None, None
    cands.sort(key=lambda x: x[0])
    return cands[0][1], cands[0][2]


def parse_ocr_response(text: str, hint_acres: float | None = None):
    """Extract (lot, taxacres, raw) defensively from glm-ocr output."""
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, ""

    # Defensive JSON support (in case a model ever answers in JSON)
    if raw_orig.startswith("{") and raw_orig.endswith("}"):
        try:
            obj = json.loads(raw_orig)
            if isinstance(obj, dict) and ("lot" in obj or "acres" in obj):
                lv = obj.get("lot")
                av = obj.get("acres")
                raw_field = str(obj.get("raw") or raw_orig).strip()
                lot = None
                acres = None
                if lv not in (None, "", "null", "None"):
                    lot = str(lv).strip()
                if av not in (None, "", "null", "None"):
                    if isinstance(av, (int, float)):
                        acres = float(av)
                    else:
                        m_a = _ACRES_NUM_RE.search(str(av))
                        acres = _parse_float(m_a.group(1)) if m_a else _parse_float(av)
                return lot, acres, raw_field
        except Exception:
            pass

    cleaned = _clean_ocr_markup(raw_orig)
    # Strip trailing Z AC. OCR glitch for 2 AC.
    cleaned = re.sub(r"\bZ\s*(A\.?C\.?)\b", r"2 \1", cleaned)

    # Check if any single line is a fused lot+acres token like "95.12.04AC" or "41.85AC"
    fused_lot, fused_acres = None, None
    for line in cleaned.splitlines():
        ls = line.strip()
        if re.fullmatch(r"\d+(?:[.\-]\d+)+\s*A\.?C\.?", ls, re.I):
            # Could be plain "8.49 AC" OR fused "95.12.04AC" (two dots or hint mismatch)
            dots = ls.count(".")
            if dots >= 2:
                fl, fa = _split_fused(ls, hint_acres)
                if fl and fa is not None:
                    fused_lot, fused_acres = fl, fa
                    break
            elif hint_acres is not None and hint_acres > 0:
                m_plain = _ACRES_NUM_RE.search(ls)
                plain_a = _parse_float(m_plain.group(1)) if m_plain else None
                if plain_a and (plain_a / hint_acres > 3.0 or plain_a / hint_acres < 0.3):
                    fl, fa = _split_fused(ls, hint_acres)
                    if fl and fa is not None:
                        fused_lot, fused_acres = fl, fa
                        break

    acres = fused_acres
    if acres is None:
        m_ac = _ACRES_NUM_RE.search(cleaned)
        if m_ac:
            acres = _parse_float(m_ac.group(1))

    # Filter lines: remove stopword/annotation lines and scaled dimension tokens
    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            continue
        # Remove dimension measurements like 275' or 436.6'±
        ls = _DIM_RE.sub(" ", ls)
        # Remove acreage token
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"['′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    lot = fused_lot
    if lot is None:
        # 1) Exact single-token line (cleanest: "53", "36.3", "22-11", "23.6 A")
        for ls in good_lines:
            compact = re.sub(r"\s+", "", ls)
            if _LOT_TOKEN_RE.fullmatch(compact):
                # Strip single trailing circled-letter suffix only if preceded by digit? Keep e.g. 23.6A -> 23.6
                m_suf = re.fullmatch(r"(\d+(?:[.\-]\d+)*)([A-Z])$", compact, re.I)
                if m_suf and m_suf.group(2).upper() in ("A", "B", "C", "D", "E", "F"):
                    lot = m_suf.group(1)
                else:
                    lot = compact
                break

    if lot is None:
        # 2) Fallback: search ONLY filtered lines (never raw text!)
        for ls in good_lines:
            for tok in _LOT_FIND_RE.findall(ls):
                if acres is not None:
                    try:
                        if abs(float(tok) - acres) < 1e-6:
                            continue
                    except ValueError:
                        pass
                lot = tok
                break
            if lot is not None:
                break

    return lot, acres, raw_orig


def call_ocr(png_bytes: bytes, prompt: str = PROMPT, timeout: int = 45) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    body = json.dumps({
        "model": OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 96,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        OCR_URL, data=body, headers={"Content-Type": "application/json"}
    )
    for attempt in range(3):
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"]
        except Exception:
            if attempt == 2:
                return ""
    return ""


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 12, dilate_px: int = 10, max_dim: int = 900) -> bytes | None:
    H, W = gray.shape
    bx, by, bw, bh = parcel["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        hpts = np.array(hr, np.int32) - np.array([x0, y0])
        cv2.fillPoly(mask, [hpts], 0)
    if dilate_px > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1)))
    sub[mask == 0] = 255
    sh, sw = sub.shape
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 160:
        scale = min(2.0, 200 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def ocr_sheet(sheet: str, workers: int = 8):
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    gray = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    parcels = data["parcels"]

    def work(p):
        hint = p.get("area_acres_scale")
        png = crop_parcel_png(gray, p)
        if png is None:
            return str(p["id"]), {"lot": None, "acres": None, "raw": ""}
        txt = call_ocr(png, PROMPT)
        lot, acres, raw = parse_ocr_response(txt, hint_acres=hint)
        if lot is None or acres is None:
            txt2 = call_ocr(png, RETRY_PROMPT)
            lot2, acres2, raw2 = parse_ocr_response(txt2, hint_acres=hint)
            if lot is None and lot2 is not None:
                lot = lot2
            if acres is None and acres2 is not None:
                acres = acres2
            if not raw and raw2:
                raw = raw2
        return str(p["id"]), {"lot": lot, "acres": acres, "raw": raw}

    labels = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (pid, rec) in enumerate(ex.map(work, parcels), 1):
            labels[pid] = rec
            if i % 50 == 0 or i == len(parcels):
                got_lot = sum(1 for v in labels.values() if v["lot"])
                got_ac = sum(1 for v in labels.values() if v["acres"] is not None)
                print(f"  map_{sheet}: {i}/{len(parcels)} (lot={got_lot}, acres={got_ac})", flush=True)

    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(labels, f, indent=2)
    got_lot = sum(1 for v in labels.values() if v["lot"])
    got_ac = sum(1 for v in labels.values() if v["acres"] is not None)
    print(f"map_{sheet} DONE: {len(labels)} parcels -> {got_lot} lots, {got_ac} acreages", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    for s in sheets:
        ocr_sheet(s, workers=8)


if __name__ == "__main__":
    main()
