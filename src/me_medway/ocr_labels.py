"""Stage 4: OCR lot numbers and printed acreages from each digitized Medway parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions, capped at <= 4 workers).

Output: data/medway/work/map_<s>.labels.json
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
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CT|COURT|BLVD|BOULEVARD|"
    r"ROUTE|RT|BROOK|STREAM|RIVER|PENOBSCOT|BRANCH|WEST|EAST|SALMON|ROCKABEMA|"
    r"PATTAGUMPUS|MEDWAY|WOODVILLE|MOLUNKUS|MILLINOCKET|AROOSTOOK|CO|COUNTY|"
    r"TURNPIKE|POWERSVILLE|HATHAWAY|FARM|GRINDSTONE|HORSESHOE|DAY|LIBBY|BIRCH|"
    r"SUNSET|SUNRISE|WILDERNESS|TYLER|FISKE|CHURCH|SCHOOLHOUSE|MAIN|OLD|STANLEY|"
    r"CORNELL|MOORE|JONES|HALE|NICATOU|ISLAND|KATAHDIN|SHADOWS|BANGOR|HYDRO|"
    r"STATE|MAINE|CEMETERY|CEM|ROW|R/?W|EASEMENT|MATCH|SWAMP|INDUSTRIAL)\b",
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
    return t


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
        m_po = re.search(r"\bP\s*/\s*O\s*(\d+-\d+(?:-\d+)?)", cleaned, re.I)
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


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 8, max_dim: int = 800,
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
    elif max(sh, sw) < 180:
        scale = min(3.0, 220 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def crop_center_png(gray: np.ndarray, parcel: dict, radius_px: int = 120) -> bytes | None:
    H, W = gray.shape
    px, py = parcel["pos_px"]
    bx, by, bw, bh = parcel["bbox_px"]
    rx = min(radius_px, max(40, int(bw * 0.45)))
    ry = min(radius_px, max(40, int(bh * 0.45)))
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
    if max(sub.shape) < 200:
        s = min(3.0, 220 / max(1, max(sub.shape)))
        sub = cv2.resize(sub, (max(1, int(sub.shape[1] * s)), max(1, int(sub.shape[0] * s))),
                         interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def _lot_long_axis_deg(parcel: dict) -> float | None:
    pts = np.asarray(parcel["rings"][0], dtype=np.float32)
    if len(pts) < 3:
        return None
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    if max(rw, rh) < 1.35 * max(1.0, min(rw, rh)):
        return None
    if rw < rh:
        ang += 90.0
    while ang > 90:
        ang -= 180
    while ang < -90:
        ang += 180
    return float(ang) if abs(ang) > 15.0 else None


def _ocr_one(gray: np.ndarray, parcel: dict, valid_lots: set[str]):
    pid = parcel["id"]
    png = crop_parcel_png(gray, parcel)
    if not png:
        return pid, {"lot": None, "acres": None, "is_po": False, "raw": "", "on_roll": False}
    raw = call_ocr(png, PROMPT)
    lot, acres, is_po, raw_clean = parse_ocr_response(raw, valid_lots)
    on_roll = bool(lot and not is_po and lot in valid_lots)

    if not on_roll and not is_po:
        # Retry tight center crop
        cpng = crop_center_png(gray, parcel)
        if cpng:
            r2 = call_ocr(cpng, RETRY_PROMPT)
            l2, a2, p2, rc2 = parse_ocr_response(r2, valid_lots)
            if (l2 and l2 in valid_lots) or (not lot and l2):
                lot, acres, is_po, raw_clean = l2, a2 or acres, p2, f"{raw_clean} | C:{rc2}"
                on_roll = bool(lot and not is_po and lot in valid_lots)
    if not on_roll and not is_po:
        ang = _lot_long_axis_deg(parcel)
        if ang is not None:
            rpng = crop_parcel_png(gray, parcel, rotate_deg=ang)
            if rpng:
                r3 = call_ocr(rpng, RETRY_PROMPT)
                l3, a3, p3, rc3 = parse_ocr_response(r3, valid_lots)
                if (l3 and l3 in valid_lots) or (not lot and l3):
                    lot, acres, is_po, raw_clean = l3, a3 or acres, p3, f"{raw_clean} | R:{rc3}"
                    on_roll = bool(lot and not is_po and lot in valid_lots)
    return pid, {"lot": lot, "acres": acres, "is_po": is_po, "raw": raw_clean[:200], "on_roll": on_roll}


def ocr_sheet(sheet: str, valid_lots: set[str], max_workers: int = 4):
    pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    gray = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    parcels = pdata["parcels"]
    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max_workers)) as ex:
        futs = [ex.submit(_ocr_one, gray, p, valid_lots) for p in parcels]
        for fut in concurrent.futures.as_completed(futs):
            pid, rec = fut.result()
            out[str(pid)] = rec
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    n_lot = sum(1 for v in out.values() if v["lot"])
    n_roll = sum(1 for v in out.values() if v["on_roll"])
    print(f"map_{sheet:>2s}: OCR {len(out):3d} polys -> {n_lot:3d} labeled ({n_roll:3d} on 2023 roll)", flush=True)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    roll = json.load(open(C.TAX_ROLL_JSON))
    lots_by_map: dict[str, set[str]] = {}
    for a in roll["accounts"]:
        m = a.get("map")
        if m and m.isdigit():
            s = lots_by_map.setdefault(m, set())
            if a.get("lot"):
                s.add(a["lot"].upper())
            if a.get("lot_full"):
                s.add(a["lot_full"].upper())
            if a.get("lot_base"):
                s.add(a["lot_base"].upper())
    for s in sheets:
        ocr_sheet(s, lots_by_map.get(s, set()), max_workers=4)


if __name__ == "__main__":
    main()
