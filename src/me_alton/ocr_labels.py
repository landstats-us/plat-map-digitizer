"""Stage 4: OCR circled lot numbers and printed acreages from each digitized Alton parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions), strictly capped at <= 4 workers.

Output: data/alton/work/map_<s>.labels.json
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

_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*[-–]?\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:'|′|\^\s*\{\s*\\prime\s*\}|\^\s*\{\s*'\s*\})\s*[±+-]*")
_CIRCLED_RE = re.compile(r"\\textcircled\s*\{([^}]*)\}")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CIR|CIRCLE|ROUTE|RT|RTE|WAY|"
    r"BROOK|STREAM|POND|ALTON|ARGYLE|BRADFORD|HUDSON|LAGRANGE|OLD\s+TOWN|PENOBSCOT|INDIAN|NATION|"
    r"BIRCH|DEAD|DAIRY|PUG|PUSHAW|HOLLAND|MANSELL|PICKEREL|LOST|FOREVER|YOUNG|"
    r"BENNOCH|TANNERY|DOLLIFF|STAGECOACH|HARDROCK|MILLER|MOULTON|FOREST|BEAGLE|SPRUCE|MEADOW|DENNY|SUNRISE|QUARRY|BUCKTAIL|MCDONALD|"
    r"BANGOR|AROOSTOOK|RAILROAD|INTERSTATE|RADIO|TOWER|CEMETERY|CEM|ROW|R/?W|EASEMENT|MATCH|OLD\s+LOT|VOL|PG|SCALE|SURVEYOR|PREPARED|REVISED|TG|STREET'S|TRAILER|PARCEL|TOWN|LINE|INTEREST|LANDOWNERS)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^(?:P/?O\s*)?(\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*)$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*\b", re.I)


def _clean_ocr_markup(text: str) -> str:
    s = html.unescape(text or "")
    # Pull out \textcircled{X} cleanly as its own line (highest-confidence circled lot number!)
    s = _CIRCLED_RE.sub(lambda m: f"\n{m.group(1).strip()}\n", s)
    s = re.sub(r"\\mathrm\s*\{([^}]*)\}", lambda m: re.sub(r"\s+", "", m.group(1)), s)
    s = re.sub(r"\\pm", "±", s)
    s = re.sub(r"\^\s*\{\s*\\prime\s*\}|\^\s*\{\s*'\s*\}|\\prime", "'", s)
    s = re.sub(r"\$\$|\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) is not None else " ", s)
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    # Remove circled-digit Unicode characters -> plain digits
    for base, start in ((0x2460, 1), (0x2474, 1), (0x2488, 1)):
        for i in range(20):
            s = s.replace(chr(base + i), str(start + i))
    s = s.replace("\u24ea", "0")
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
    t = t.strip(".-_,:;()[]")
    # Strip leading zeros on numeric parts
    parts = []
    for seg in t.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    return "-".join(parts)


def parse_ocr_response(text: str, valid_lots: set[str] | None = None):
    """Extract (lot, acres, is_po, raw) from glm-ocr output."""
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, ""

    cleaned = _clean_ocr_markup(raw_orig)
    is_po = bool(re.search(r"\bP\s*/\s*O\b", cleaned, re.I))
    acres = None
    m_ac = _ACRES_NUM_RE.search(cleaned)
    if m_ac:
        acres = _parse_float(m_ac.group(1))

    # Explicit P/O cross-sheet lot reference (e.g., 'P/O 1-1', 'P/O 4-6', 'P/O 1-10', 'P/O 6-4')
    if is_po:
        m_po = re.search(r"\bP\s*/\s*O\s*(\d+\s*-\s*\d+(?:\s*-\s*\d+)?)", cleaned, re.I)
        if m_po:
            return f"P/O {_norm_lot(m_po.group(1))}", acres, True, raw_orig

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
        ls = re.sub(r"\bP\s*/\s*O\b", " ", ls, flags=re.I)
        ls = re.sub(r"['′±()\[\]]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    candidates = []
    for ls in good_lines:
        compact = re.sub(r"\s*-\s*", "-", ls)
        compact = re.sub(r"\s+", "", compact)
        if _LOT_TOKEN_RE.fullmatch(compact):
            norm = _norm_lot(compact)
            if norm and not (acres is not None and re.fullmatch(r"\d+(?:\.\d+)?", norm) and abs(float(norm) - acres) < 1e-6):
                candidates.append((0, norm))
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
    if candidates:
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


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 12, max_dim: int = 960,
                    rotate_deg: float = 0.0) -> bytes | None:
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
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    sub[mask == 0] = 255
    if abs(rotate_deg) > 1.0:
        sh, sw = sub.shape
        M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), rotate_deg, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(sh * sin + sw * cos), int(sh * cos + sw * sin)
        M[0, 2] += (nw / 2.0) - sw / 2.0
        M[1, 2] += (nh / 2.0) - sh / 2.0
        sub = cv2.warpAffine(sub, M, (max(1, nw), max(1, nh)), borderValue=255)
    sh, sw = sub.shape
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 200:
        scale = min(2.5, 260 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def crop_interior_text_png(gray: np.ndarray, parcel: dict, max_dim: int = 800) -> bytes | None:
    """Locate the densest small text cluster strictly inside the parcel (ideal for huge timberland lots!)."""
    H, W = gray.shape
    bx, by, bw, bh = parcel["bbox_px"]
    x0, y0, x1, y1 = max(0, bx), max(0, by), min(W, bx + bw), min(H, by + bh)
    sub = gray[y0:y1, x0:x1]
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    # Erode so parcel boundary ink is ignored
    mask_e = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ink = ((sub < 128) & (mask_e > 0)).astype(np.uint8)
    # Keep small/medium text-sized CCs (circles/digits/letters)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    txt = np.zeros_like(ink)
    for ci in range(1, n):
        a = st[ci, cv2.CC_STAT_AREA]
        mw = max(st[ci, cv2.CC_STAT_WIDTH], st[ci, cv2.CC_STAT_HEIGHT])
        if 15 <= a <= 6000 and 10 <= mw <= 220:
            txt[lbl == ci] = 1
    if txt.sum() < 20:
        return None
    # Dilate heavily to group lot circle + digits + 'P/O' lines into blobs
    dil = cv2.dilate(txt, cv2.getStructuringElement(cv2.MORPH_RECT, (65, 45)))
    nb, _, stb, _ = cv2.connectedComponentsWithStats(dil, 8)
    if nb <= 1:
        return None
    best_ci = max(range(1, nb), key=lambda ci: stb[ci, cv2.CC_STAT_AREA])
    cx0 = max(0, int(stb[best_ci, cv2.CC_STAT_LEFT]) - 30)
    cy0 = max(0, int(stb[best_ci, cv2.CC_STAT_TOP]) - 30)
    cx1 = min(sub.shape[1], int(stb[best_ci, cv2.CC_STAT_LEFT] + stb[best_ci, cv2.CC_STAT_WIDTH]) + 30)
    cy1 = min(sub.shape[0], int(stb[best_ci, cv2.CC_STAT_TOP] + stb[best_ci, cv2.CC_STAT_HEIGHT]) + 30)
    crop = sub[cy0:cy1, cx0:cx1].copy()
    cm = mask[cy0:cy1, cx0:cx1]
    crop[cm == 0] = 255
    if max(crop.shape) > max_dim:
        sc = max_dim / max(crop.shape)
        crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    elif max(crop.shape) < 200:
        sc = 260 / max(1, max(crop.shape))
        crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", crop)
    return buf.tobytes() if ok else None


def load_valid_lots_by_map():
    valid: dict[str, set[str]] = {}
    for p in (C.TAX_ROLL_JSON, C.TRIO_2021_JSON):
        if not os.path.exists(p):
            continue
        data = json.load(open(p))
        for r in data["accounts"]:
            m = r.get("map")
            if not m or m == "99":
                continue
            s = valid.setdefault(m, set())
            for k in ("lot_full", "lot", "lot_base"):
                if r.get(k):
                    s.add(str(r[k]).upper())
    return valid


def ocr_sheet(sheet: str, valid_lots: set[str], workers: int = 4):
    workers = min(4, max(1, int(workers)))
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    gray = cv2.imread(cal["sheets"][sheet]["rect_path"], cv2.IMREAD_GRAYSCALE)
    parcels = data["parcels"]

    def work(p):
        is_huge = max(p["bbox_px"][2], p["bbox_px"][3]) > 750
        # For large parcels, try the tight interior text cluster FIRST (much sharper than downscaled full lot!)
        lot = acres = None
        is_po = False
        raw = ""
        if is_huge:
            tpng = crop_interior_text_png(gray, p)
            if tpng is not None:
                txt = call_ocr(tpng, PROMPT)
                lot, acres, is_po, raw = parse_ocr_response(txt, valid_lots=valid_lots)
                if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
                    txt2 = call_ocr(tpng, RETRY_PROMPT)
                    l2, a2, po2, r2 = parse_ocr_response(txt2, valid_lots=valid_lots)
                    if l2 and (lot is None or (lot not in valid_lots and l2 in valid_lots) or l2.startswith("P/O")):
                        lot, is_po, raw = l2, po2, f"{raw} || T2:{r2}"
                    if acres is None and a2 is not None:
                        acres = a2
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            png = crop_parcel_png(gray, p)
            if png is not None:
                txt = call_ocr(png, PROMPT)
                l1, a1, po1, r1 = parse_ocr_response(txt, valid_lots=valid_lots)
                if l1 and (lot is None or (lot not in valid_lots and l1 in valid_lots) or l1.startswith("P/O")):
                    lot, is_po, raw = l1, po1, (f"{raw} || F:{r1}" if raw else r1)
                if acres is None and a1 is not None:
                    acres = a1
                if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
                    txt2 = call_ocr(png, RETRY_PROMPT)
                    l2, a2, po2, r2 = parse_ocr_response(txt2, valid_lots=valid_lots)
                    if l2 and (lot is None or (lot not in valid_lots and l2 in valid_lots) or l2.startswith("P/O")):
                        lot, is_po, raw = l2, po2, f"{raw} || R:{r2}"
                    if acres is None and a2 is not None:
                        acres = a2
        return str(p["id"]), {
            "lot": lot,
            "acres": acres,
            "is_po": is_po,
            "on_roll": bool(lot and (lot in valid_lots or lot.startswith("P/O"))),
            "raw": raw,
        }

    labels = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pid, rec in ex.map(work, parcels):
            labels[pid] = rec
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(labels, f, indent=2)
    got_lot = sum(1 for v in labels.values() if v["lot"])
    got_roll = sum(1 for v in labels.values() if v.get("on_roll"))
    got_ac = sum(1 for v in labels.values() if v["acres"] is not None)
    print(f"map_{sheet}: {len(labels):3d} parcels -> {got_lot:3d} lots ({got_roll:3d} on roll/PO), {got_ac:3d} printed acres", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    valid_by_map = load_valid_lots_by_map()
    for s in sheets:
        ocr_sheet(s, valid_by_map.get(s, set()), workers=4)


if __name__ == "__main__":
    main()
