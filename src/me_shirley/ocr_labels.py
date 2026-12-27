"""Stage 4: OCR lot numbers and printed acreages from digitized Shirley, ME parcels
using local glm-ocr (http://localhost:8000/v1/chat/completions, capped at <= 4 workers).

Output: data/shirley/work/map_<s>.labels.json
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

_ACRES_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b",
    re.I,
)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CT|COURT|BLVD|"
    r"ROUTE|RT|BROOK|STREAM|RIVER|POND|LAKE|SHIRLEY|PISCATAQUIS|BRANCH|"
    r"WEST|EAST|NORTH|SOUTH|BLANCHARD|MONSON|GREENVILLE|ELLIOTTSVILLE|"
    r"ORDWAY|LILY|MOUNTAIN|CORNER|UPPER|LOWER|RAILROAD|RR|CEMETERY|CEM|"
    r"ROW|R/?W|EASEMENT|MATCH|LEASED|LOT|MAP|SCALE|FEET|FT|INCH|ALLEN|CLOUSE|MUZZY)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^(?:P/?O\s*)?(\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*)$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*\b", re.I)


def _clean_ocr_markup(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(
        r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}",
        lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) is not None else "",
        s,
    )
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
    t = t.strip(".-_,:;")
    segs = []
    for seg in t.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        segs.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    return "-".join(s for s in segs if s)


def parse_ocr_response(text: str, valid_lots: set[str] | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, ""

    cleaned = _clean_ocr_markup(raw_orig)
    is_po = bool(re.search(r"\bP\s*/\s*O\b", cleaned, re.I))
    acres = None
    m_ac = _ACRES_NUM_RE.search(cleaned)
    if m_ac:
        acres = _parse_float(m_ac.group(1))

    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            # Keep P/O X-Y even if "LOT" isn't in it
            if not re.search(r"\bP\s*/\s*O\s*\d+-\d+", ls, re.I):
                continue
        if re.fullmatch(r"[\d.,\s'′±+\-]+\s*['′±]\s*", ls):
            continue
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"\bP\s*/\s*O\b", " ", ls, flags=re.I)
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
            candidates.append((0, _norm_lot(ls)))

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

    if is_po:
        m_po = re.search(r"\bP\s*/\s*O\s*(\d+-\d+(?:-\d+)?[A-Z]?)", cleaned, re.I)
        if m_po:
            lot = f"P/O {m_po.group(1)}"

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


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 6, max_dim: int = 720,
                    rotate_deg: float = 0.0) -> bytes | None:
    H, W = gray.shape
    bx, by, bw, bh = parcel["bbox_px"]
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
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
        scale = min(4.0, 240 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def crop_center_png(gray: np.ndarray, parcel: dict, radius_px: int = 120) -> bytes | None:
    H, W = gray.shape
    px, py = parcel["pos_px"]
    bx, by, bw, bh = parcel["bbox_px"]
    rx = min(radius_px, max(45, int(bw * 0.45)))
    ry = min(radius_px, max(45, int(bh * 0.45)))
    cx, cy = int(round(px)), int(round(py))
    x0, x1 = max(0, cx - rx), min(W, cx + rx)
    y0, y1 = max(0, cy - ry), min(H, cy + ry)
    if x1 <= x0 + 12 or y1 <= y0 + 12:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    sub[mask == 0] = 255
    if max(sub.shape) < 220:
        s = min(4.0, 240 / max(1, max(sub.shape)))
        sub = cv2.resize(sub, (max(1, int(sub.shape[1] * s)), max(1, int(sub.shape[0] * s))),
                         interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def _ocr_one(gray: np.ndarray, parcel: dict, valid_lots: set[str]):
    pid = parcel["id"]
    png = crop_parcel_png(gray, parcel)
    if not png:
        return pid, {"lot": None, "acres": None, "is_po": False, "raw": "", "on_roll": False}
    raw = call_ocr(png, PROMPT)
    lot, acres, is_po, raw_orig = parse_ocr_response(raw, valid_lots)
    on_roll = bool(lot and lot in valid_lots)

    if not on_roll:
        cpng = crop_center_png(gray, parcel)
        if cpng:
            raw2 = call_ocr(cpng, RETRY_PROMPT)
            lot2, ac2, po2, r2 = parse_ocr_response(raw2, valid_lots)
            if (lot2 and lot2 in valid_lots) or (not lot and lot2):
                lot, acres, is_po, raw_orig = lot2, ac2 or acres, po2 or is_po, f"{raw_orig} || {r2}"
                on_roll = bool(lot and lot in valid_lots)

    return pid, {
        "lot": lot,
        "acres": acres,
        "is_po": is_po,
        "raw": raw_orig,
        "on_roll": on_roll,
    }


def ocr_sheet(sheet: str, valid_lots: set[str], max_workers: int = 4):
    max_workers = min(4, max_workers)
    img_path = os.path.join(C.WORK_DIR, "deskewed", f"map_{int(sheet):02d}.png")
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    parcels = pdata["parcels"]

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_ocr_one, gray, p, valid_lots) for p in parcels]
        for fut in concurrent.futures.as_completed(futs):
            pid, rec = fut.result()
            results[str(pid)] = rec

    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    n_lbl = sum(1 for r in results.values() if r["lot"])
    n_roll = sum(1 for r in results.values() if r["on_roll"])
    print(f"map_{sheet:>2s}: {len(parcels):3d} parcels | {n_lbl:3d} labeled | {n_roll:3d} exact on roll", flush=True)


def main():
    C.ensure_dirs()
    roll = json.load(open(C.TAX_ROLL_JSON))
    lots_by_map: dict[str, set[str]] = {}
    for a in roll["accounts"]:
        m = a.get("map")
        if not m:
            continue
        lots_by_map.setdefault(m, set())
        if a.get("lot"):
            lots_by_map[m].add(a["lot"])
        for xl in a.get("extra_lots", []):
            lots_by_map[m].add(xl)
        if a.get("lot_base"):
            lots_by_map[m].add(a["lot_base"])

    sheets = [a for a in sys.argv[1:] if not a.startswith("--")] or C.ALL_SHEETS
    for s in sheets:
        ocr_sheet(s, lots_by_map.get(s, set()), max_workers=4)


if __name__ == "__main__":
    main()
