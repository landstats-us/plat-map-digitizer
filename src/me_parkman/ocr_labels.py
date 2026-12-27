"""Stage 4: OCR lot numbers from each digitized Parkman parcel using local glm-ocr
(http://localhost:8000/v1/chat/completions), capped at <= 4 workers.

Output: data/parkman/work/map_<s>.labels.json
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
RETRY_PROMPT = "Read all text in the image line by line."

_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
# SLF range/lot historic survey labels (e.g. R1-L20, R2-L5)
_RANGE_LOT_RE = re.compile(r"\bR\s*\d+\s*[-–]?\s*L\s*\d+\b", re.I)
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CIR|CIRCLE|ROUTE|RT|HWY|"
    r"BROOK|STREAM|POND|SWAMP|HARLOW|BENNETT|PINGREE|GILBERT|MUD|BALES|BREWSTER|"
    r"PACKARD|SUCKER|KULAS|DOFF|ABBOT|GUILFORD|SANGERVILLE|DEXTER|CAMBRIDGE|"
    r"WELLINGTON|KINGSBURY|SOMERSET|PENOBSCOT|PISCATAQUIS|COUNTY|PARKMAN|"
    r"CEMETERY|CEM|LANDER|BAILEY|SMART|CATES|SNOW|BRIDGE|PERRY|JACKMAN|DAIRY|"
    r"BAGLEY|DREW|GILLMAN|ARMSTRONG|TRAFTON|CROW|HILL|CARLTON|PEASE|WELTS|"
    r"MCPHETERS|HAYES|MERRILL|HARRINGTON|BRADSTREET|CORSON|NORTH|CENTER|MAIN|"
    r"TOWN|LINE|ROW|R/?W|EASEMENT|MATCH|POWER|ELECTRIC|TRANSMISSION|CMP)\b",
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
    t = t.strip(".-_,:;")
    return t


def parse_ocr_response(text: str, valid_lots: set[str] | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, ""

    # Strip markdown/LaTeX hallucinations emitted on swamp tufts, arrows, and blank crops
    cleaned = _clean_ocr_markup(raw_orig)
    if any(tok in raw_orig for tok in ("```", "\\sqrt", "\\boxed", "\\angle", "\\overline", "\\begin{array}", "\\sum", "\\infty", "^{\\circ}", "$^\\circ$", "\\circ", "<body>", "<table")):
        # Check if there is a genuine non-math line (like "57-2" or "Part of Map 15 Lot 67")
        plain_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip() and not any(m in ln for m in ("\\", "```", "$", "^{"))]
        if not plain_lines:
            return None, None, False, raw_orig
        cleaned = "\n".join(plain_lines)

    is_po = bool(re.search(r"\b(?:P\s*\.?\s*/?\s*O\s*\.?|PART\s+OF)\b", cleaned, re.I))
    acres = None
    m_ac = _ACRES_NUM_RE.search(cleaned)
    if m_ac:
        acres = _parse_float(m_ac.group(1))

    po_ref = None
    if is_po:
        # Handle "Part of Map 15 Lot 67", "P.O. M11 L8-2", "P/O MAP6 LOT26", "Part of Man 3 Lot 12", "P.O. M. 11 L. 6"
        m_po_ml = re.search(
            r"\b(?:P\s*\.?\s*/?\s*O\s*\.?|PART\s+OF)\s*(?:MAP|MA[PN]|M\.?)\s*([0-9Il]{1,2})\s*(?:LOT|L\.?)\s*([0-9IlA-Z]+(?:-[0-9A-Z]+)*)",
            cleaned, re.I,
        )
        m_po_map = re.search(r"\b(?:P\s*\.?\s*/?\s*O\s*\.?|PART\s+OF)\s*(?:MAP\s*)?(\d+)\s*-\s*(\d+(?:-\d+)?)", cleaned, re.I)
        if m_po_ml:
            mp_s = m_po_ml.group(1).replace("I", "1").replace("l", "1")
            lt_s = m_po_ml.group(2).upper()
            lt_s = re.sub(r"^(?:I|L)+$", "1", lt_s)
            if lt_s.endswith("C") and re.fullmatch(r"\d+C", lt_s):
                lt_s = lt_s[:-1] + "6"
            po_ref = f"P/O {int(mp_s)}-{lt_s}"
        elif m_po_map:
            po_ref = f"P/O {int(m_po_map.group(1))}-{m_po_map.group(2)}"
        elif re.search(r"\b(?:P\s*\.?\s*/?\s*O\s*\.?|PART\s+OF)\s*MAP\s*\d+", cleaned, re.I):
            m_m = re.search(r"\bMAP\s*(\d+)", cleaned, re.I)
            po_ref = f"P/O MAP {int(m_m.group(1))}" if m_m else None

    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            continue
        ls = _RANGE_LOT_RE.sub(" ", ls)
        if not ls.strip():
            continue
        if re.fullmatch(r"(?:\d+(?:\.\d+)?\s*['′±+\-]+\s*)+", ls):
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


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 10, max_dim: int = 900,
                    rotate_deg: float = 0.0) -> bytes | None:
    H, W = gray.shape
    bx, by, bw, bh = parcel["bbox_px"]
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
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
        scale = min(2.2, 220 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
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


def crop_center_png(gray: np.ndarray, parcel: dict, radius_px: int = 240) -> bytes | None:
    H, W = gray.shape
    px, py = parcel["pos_px"]
    bx, by, bw, bh = parcel["bbox_px"]
    rx = min(radius_px, max(50, int(bw * 0.42)))
    ry = min(radius_px, max(50, int(bh * 0.42)))
    cx, cy = int(round(px)), int(round(py))
    x0, x1 = max(0, cx - rx), min(W, cx + rx)
    y0, y1 = max(0, cy - ry), min(H, cy + ry)
    if x1 <= x0 + 16 or y1 <= y0 + 16:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    sub[mask == 0] = 255
    if max(sub.shape) < 180:
        sc = 220 / max(1, max(sub.shape))
        sub = cv2.resize(sub, (int(sub.shape[1] * sc), int(sub.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def load_valid_lots_by_map():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_map: dict[str, set[str]] = {}
    for r in roll["accounts"]:
        m = r.get("map")
        if not m or r.get("is_utility") or int(m) > 16:
            continue
        s = by_map.setdefault(m, set())
        for k in ("lot_full", "lot", "lot_base"):
            if r.get(k):
                s.add(r[k].upper())
    return by_map


def ocr_sheet(sheet: str, valid_lots: set[str], workers: int = MAX_WORKERS):
    workers = min(MAX_WORKERS, max(1, workers))
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    gray = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    parcels = data["parcels"]

    def work(p):
        png = crop_parcel_png(gray, p)
        if png is None:
            return str(p["id"]), {"lot": None, "acres": None, "is_po": False, "on_roll": False, "raw": ""}
        txt = call_ocr(png, PROMPT)
        lot, acres, is_po, raw = parse_ocr_response(txt, valid_lots=valid_lots)
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            txt2 = call_ocr(png, RETRY_PROMPT)
            lot2, acres2, is_po2, raw2 = parse_ocr_response(txt2, valid_lots=valid_lots)
            if lot2 and (lot is None or (lot not in valid_lots and lot2 in valid_lots)):
                lot, is_po, raw = lot2, is_po2, f"{raw} || {raw2}"
            if acres is None and acres2 is not None:
                acres = acres2
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            rot = _lot_long_axis_deg(p)
            if rot is not None:
                for r_try in (rot, rot + 180.0):
                    rpng = crop_parcel_png(gray, p, rotate_deg=r_try)
                    if rpng:
                        txtr = call_ocr(rpng, PROMPT)
                        lr, ar, por, rr = parse_ocr_response(txtr, valid_lots=valid_lots)
                        if lr and (lot is None or (lot not in valid_lots and lr in valid_lots)):
                            lot, is_po, raw = lr, por, f"{raw} || R{r_try:.0f}:{rr}"
                        if acres is None and ar is not None:
                            acres = ar
                        if lot and lot in valid_lots:
                            break
        if lot is None and max(p["bbox_px"][2], p["bbox_px"][3]) > 450:
            cpng = crop_center_png(gray, p)
            if cpng:
                txt3 = call_ocr(cpng, PROMPT)
                lot3, acres3, is_po3, raw3 = parse_ocr_response(txt3, valid_lots=valid_lots)
                if lot3:
                    lot, is_po, raw = lot3, is_po3, f"{raw} || CTR:{raw3}"
                if acres is None and acres3 is not None:
                    acres = acres3
        return str(p["id"]), {
            "lot": lot,
            "acres": acres,
            "is_po": is_po,
            "on_roll": bool(lot and lot in valid_lots),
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
    print(f"map_{sheet:>2s}: {len(labels):3d} parcels -> {got_lot:3d} lots ({got_roll:3d} on roll), {got_ac:3d} printed acres", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    valid_by_map = load_valid_lots_by_map()
    for s in sheets:
        ocr_sheet(s, valid_by_map.get(s, set()), workers=MAX_WORKERS)


if __name__ == "__main__":
    main()
