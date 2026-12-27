"""Stage 4: OCR lot numbers and printed acreages from each digitized Willimantic parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions), capped at <= 4 workers.

Output: data/willimantic/work/map_<s>.labels.json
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

cv2.setNumThreads(1)

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
MAX_WORKERS = 4
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read all text in the image line by line."

_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CIR|CIRCLE|ROUTE|RT|"
    r"BROOK|STREAM|POND|RIVER|LAKE|SEBEC|BENSON|GREENWOOD|SHIP|WILSON|"
    r"WILLIMANTIC|MONSON|GUILFORD|BOWERBANK|ELLIOTSVILLE|ABBOT|"
    r"CEMETERY|CEM|COVE|HERRING|TRACT|MERRILL|TITCOMB|LEIGHTON|"
    r"TIMS|SOUTH|NORTH|SHORE|PACKARD|LANDING|RECYCLE|DUMP|POVERTY|"
    r"GRINDSTONE|HORSESHOE|BADGER|DAVIS|GARCOCK|JORDAN|ISLAND|BUCKS|BUCK|"
    r"CANADIAN|PACIFIC|RAILROAD|RR|ONAWA|JOHNSON|POWERS|POWER|ELECTRIC|CMP|"
    r"LINE|TOWN|MATCH|SWAMP|ROW|R/?W|EASEMENT|FALLS|TOBEY|EARLEY|NORTON)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^(?:P/?O\s*)?(\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*)$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*\b", re.I)


def _clean_ocr_markup(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) is not None else "", s)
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


def _norm_lot(tok: str) -> str:
    t = re.sub(r"\s+", "", tok.upper())
    t = re.sub(r"^P/?O", "", t)
    return t.strip(".-_,:;")


def parse_ocr_response(text: str, valid_lots: set[str] | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, ""

    cleaned = _clean_ocr_markup(raw_orig)
    is_po = bool(re.search(r"\bP\s*\.?\s*/?\s*[O0]\s*\.?\b", cleaned, re.I))
    acres = None
    m_ac = _ACRES_NUM_RE.search(cleaned)
    if m_ac:
        acres = _parse_float(m_ac.group(1))

    po_ref = None
    if is_po:
        m_po_map = re.search(r"\bP\s*\.?\s*/?\s*[O0]\s*\.?\s*(?:MAP\s*)?(\d+)\s*(?:-|LOT\s*)(\d+(?:-\d+)?)", cleaned, re.I)
        if m_po_map:
            po_ref = f"P/O {int(m_po_map.group(1))}-{m_po_map.group(2)}"
        elif re.search(r"\bP\s*\.?\s*/?\s*[O0]\s*\.?\s*MAP\s*\d+", cleaned, re.I):
            m_m = re.search(r"\bMAP\s*(\d+)", cleaned, re.I)
            po_ref = f"P/O MAP {int(m_m.group(1))}" if m_m else None

    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            continue
        if re.fullmatch(r"[\d.,\s'′±+\-]+\s*['′±]\s*", ls):
            continue
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"\bP\s*\.?\s*/?\s*O\s*\.?\b", " ", ls, flags=re.I)
        ls = re.sub(r"['′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    candidates = []
    for ls in good_lines:
        compact = re.sub(r"\s*-\s*", "-", ls)
        compact = re.sub(r"\s+", "", compact)
        if _LOT_TOKEN_RE.fullmatch(compact):
            norm = _norm_lot(compact)
            if norm and not (acres is not None and re.fullmatch(r"\d+", norm) and abs(float(norm) - acres) < 1e-6):
                candidates.append((0, norm))
        elif re.fullmatch(r"\d+\s+[A-Z]", ls.strip(), re.I):
            candidates.append((0, re.sub(r"\s+", "", ls.strip().upper())))

    for ls in good_lines:
        ls_d = re.sub(r"\s*-\s*", "-", ls)
        for tok in _LOT_FIND_RE.findall(ls_d):
            norm = _norm_lot(tok)
            if not norm:
                continue
            if acres is not None and re.fullmatch(r"\d+(?:\.\d+)?", norm) and abs(float(norm) - acres) < 1e-6:
                continue
            candidates.append((1, norm))

    lot = None
    if po_ref:
        lot = po_ref
    elif candidates:
        if valid_lots:
            def rank(item):
                pri, tok = item
                exact = tok in valid_lots
                base = tok.split("-")[0]
                has_base = base in valid_lots
                return (0 if exact else (1 if has_base else 2), pri, 0 if "-" in tok else 1, len(tok))
            candidates.sort(key=rank)
            lot = candidates[0][1]
        else:
            candidates.sort(key=lambda it: (it[0], 0 if "-" in it[1] else 1, len(it[1])))
            lot = candidates[0][1]

    return lot, acres, is_po, raw_orig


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
    req = urllib.request.Request(OCR_URL, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"]
        except Exception:
            if attempt == 2:
                return ""
    return ""


def _make_parcel_crop(gray: np.ndarray, p: dict, pad: int = 10, max_side: int = 1000) -> bytes | None:
    H, W = gray.shape
    bx, by, bw, bh = p["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros_like(sub)
    ext = np.asarray(p["rings"][0], dtype=np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in p["rings"][1:]:
        hpts = np.asarray(hr, dtype=np.int32) - np.array([x0, y0])
        cv2.fillPoly(mask, [hpts], 0)
    # Keep slight interior margin? Dilate mask slightly to preserve label near edge.
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    # Remove very thick polygon border outside mask by whitening exterior
    masked = np.where(mask > 0, sub, 255).astype(np.uint8)
    # Tight crop around ink inside mask
    ink_ys, ink_xs = np.where(masked < 160)
    if len(ink_xs) == 0:
        return None
    ix0, ix1 = max(0, int(ink_xs.min()) - 18), min(masked.shape[1], int(ink_xs.max()) + 19)
    iy0, iy1 = max(0, int(ink_ys.min()) - 18), min(masked.shape[0], int(ink_ys.max()) + 19)
    crop = masked[iy0:iy1, ix0:ix1]
    ch, cw = crop.shape
    if ch < 20 or cw < 20:
        return None
    # Scale up tiny crops or down huge crops
    if max(ch, cw) > max_side:
        sc = max_side / max(ch, cw)
        crop = cv2.resize(crop, (max(1, int(cw * sc)), max(1, int(ch * sc))), interpolation=cv2.INTER_AREA)
    elif max(ch, cw) < 160:
        sc = min(3.0, 220.0 / max(ch, cw))
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_CUBIC)
    # Add white quiet margin
    crop = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode(".png", crop)
    return buf.tobytes() if ok else None


def ocr_sheet(sheet: str, valid_lots: set[str]):
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    gray = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    parcels = poly_data["parcels"]

    def process_one(p):
        png = _make_parcel_crop(gray, p)
        if png is None:
            return str(p["id"]), {"lot": None, "acres": None, "is_po": False, "raw": "", "verified": False}
        raw = call_ocr(png, PROMPT)
        lot, acres, is_po, raw_orig = parse_ocr_response(raw, valid_lots)
        # Retry with alternate prompt if no lot found
        if not lot:
            raw2 = call_ocr(png, RETRY_PROMPT)
            lot2, ac2, po2, raw2_orig = parse_ocr_response(raw2, valid_lots)
            if lot2:
                lot, acres, is_po, raw_orig = lot2, (ac2 if ac2 is not None else acres), (po2 or is_po), raw2_orig
        # Retry rotated 90 deg for tall narrow lots
        if not lot:
            bx, by, bw, bh = p["bbox_px"]
            if bh > bw * 1.6:
                arr = np.frombuffer(png, np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    rot = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
                    ok, rbuf = cv2.imencode(".png", rot)
                    if ok:
                        raw3 = call_ocr(rbuf.tobytes(), PROMPT)
                        lot3, ac3, po3, _ = parse_ocr_response(raw3, valid_lots)
                        if lot3:
                            lot, acres, is_po, raw_orig = lot3, (ac3 if ac3 is not None else acres), (po3 or is_po), f"[rot90]{raw3}"
        return str(p["id"]), {
            "lot": lot,
            "acres": acres,
            "is_po": bool(is_po),
            "raw": raw_orig[:200],
            "verified": False,
        }

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for pid, rec in ex.map(process_one, parcels):
            results[pid] = rec

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    n_lot = sum(1 for v in results.values() if v["lot"])
    n_onroll = sum(1 for v in results.values() if v["lot"] and v["lot"] in valid_lots)
    print(f"map_{sheet:>2s}: {len(results):3d} parcels | lot={n_lot:3d} | exact_on_roll={n_onroll:3d}", flush=True)
    return results


def main():
    roll = json.load(open(C.TAX_ROLL_JSON))
    lots_by_map: dict[str, set[str]] = {}
    for a in roll["accounts"]:
        m = a.get("map")
        if not m or a.get("is_utility"):
            continue
        s = lots_by_map.setdefault(m, set())
        if a.get("lot_full"):
            s.add(a["lot_full"].upper())
        if a.get("lot"):
            s.add(a["lot"].upper())
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    for s in sheets:
        ocr_sheet(s, lots_by_map.get(s, set()))


if __name__ == "__main__":
    main()
