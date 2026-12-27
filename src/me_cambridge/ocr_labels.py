"""Stage 4: OCR lot numbers (and owner surname cross-check) from each digitized Cambridge parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions), strictly capped at <= 4 workers.

Cambridge NKRPC/Dowse maps show parcel numbers + owner surnames (no printed acreages).
Output: data/cambridge/work/map_<s>.labels.json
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
RETRY_PROMPT = "Read all text and numbers in the image line by line."

_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|ROUTE|RT|"
    r"BROOK|STREAM|POND|RIVER|CAMBRIDGE|PARKMAN|WELLINGTON|HARMONY|RIPLEY|"
    r"SEBASTICOOK|MAIN|TOWN|LINE|MATCH|CEMETERY|CEM|CMP|POWER)\b",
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


def _norm_lot(tok: str) -> str:
    t = re.sub(r"\s+", "", tok.upper())
    t = re.sub(r"^P/?O", "", t)
    parts = []
    for seg in t.strip(".-_,:;").split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    out = "-".join(parts)
    while out.endswith("-0") and "-" in out:
        out = out[:-2]
    return out


def parse_ocr_response(text: str, valid_lots: set[str] | None = None, owner_surnames: dict[str, str] | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, False, ""

    cleaned = _clean_ocr_markup(raw_orig)
    is_po = bool(re.search(r"\bP\s*\.?\s*/?\s*O\s*\.?\b", cleaned, re.I))

    po_ref = None
    if is_po:
        m_po_map = re.search(
            r"\bP\s*\.?\s*/?\s*O\s*\.?\s*(?:MAP\s*)?(\d+)\s*(?:LOT\s*|-\s*)(\d+(?:-\d+)?)",
            cleaned, re.I,
        )
        if m_po_map:
            po_ref = f"P/O {int(m_po_map.group(1))}-{_norm_lot(m_po_map.group(2))}"
        elif re.search(r"\bP\s*\.?\s*/?\s*O\s*\.?\s*MAP\s*\d+", cleaned, re.I):
            m_m = re.search(r"\bMAP\s*(\d+)", cleaned, re.I)
            po_ref = f"P/O MAP {int(m_m.group(1))}" if m_m else None

    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls or _STOP_LINE_RE.search(ls):
            continue
        ls = re.sub(r"\bP\s*\.?\s*/?\s*O\s*\.?\b", " ", ls, flags=re.I)
        ls = re.sub(r"['′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    cleaned_upper = re.sub(r"[^A-Z ]+", " ", cleaned.upper())
    candidates = []
    for ls in good_lines:
        compact = re.sub(r"\s*-\s*", "-", ls)
        compact = re.sub(r"\s*\.\s*", "-", compact)  # handwritten '18.2' -> '18-2'
        compact = re.sub(r"\s+", "", compact)
        if _LOT_TOKEN_RE.fullmatch(compact):
            norm = _norm_lot(compact)
            if norm:
                candidates.append((0, norm))

    for ls in good_lines:
        ls_d = re.sub(r"\s*-\s*", "-", ls)
        ls_d = re.sub(r"(\d)\s*\.\s*(\d)", r"\1-\2", ls_d)
        for tok in _LOT_FIND_RE.findall(ls_d):
            norm = _norm_lot(tok)
            if norm:
                candidates.append((1, norm))

    lot = None
    if po_ref:
        lot = po_ref
    elif candidates:
        seen = set()
        uniq = []
        for pri, tok in candidates:
            if tok not in seen:
                seen.add(tok)
                uniq.append((pri, tok))
        if valid_lots:
            def rank(item):
                pri, tok = item
                exact = tok in valid_lots
                base = tok.split("-")[0]
                has_base = base in valid_lots
                surname_hit = False
                if owner_surnames and tok in owner_surnames:
                    sn = owner_surnames[tok]
                    if sn and len(sn) >= 4 and sn[:4] in cleaned_upper:
                        surname_hit = True
                return (
                    0 if (exact and surname_hit) else (1 if exact else (2 if has_base else 3)),
                    pri,
                    0 if "-" in tok else 1,
                    len(tok),
                )
            uniq.sort(key=rank)
            lot = uniq[0][1]
        else:
            uniq.sort(key=lambda it: (it[0], 0 if "-" in it[1] else 1, len(it[1])))
            lot = uniq[0][1]

    return lot, is_po, raw_orig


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
        scale = min(2.5, 240 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def crop_center_png(gray: np.ndarray, parcel: dict, radius_px: int = 220) -> bytes | None:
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
        sc = 240 / max(1, max(sub.shape))
        sub = cv2.resize(sub, (int(sub.shape[1] * sc), int(sub.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def load_roll_by_map():
    roll = json.load(open(C.TAX_ROLL_JSON))
    valid_by_map: dict[str, set[str]] = {}
    surnames_by_map: dict[str, dict[str, str]] = {}
    for r in roll["accounts"]:
        m = r.get("map")
        if not m or int(m) > len(C.ALL_SHEETS) or r.get("is_utility"):
            continue
        s = valid_by_map.setdefault(m, set())
        sn_map = surnames_by_map.setdefault(m, {})
        owner = (r.get("owner") or "").upper()
        sn = re.split(r"[,/ ]+", owner.strip())[0] if owner else ""
        for k in ("lot_full", "lot", "lot_base"):
            if r.get(k):
                lk = r[k].upper()
                s.add(lk)
                if k in ("lot_full", "lot") and lk not in sn_map:
                    sn_map[lk] = sn
    return valid_by_map, surnames_by_map


def ocr_sheet(sheet: str, valid_lots: set[str], owner_surnames: dict[str, str], workers: int = MAX_WORKERS):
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
        lot, is_po, raw = parse_ocr_response(txt, valid_lots=valid_lots, owner_surnames=owner_surnames)
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            txt2 = call_ocr(png, RETRY_PROMPT)
            lot2, is_po2, raw2 = parse_ocr_response(txt2, valid_lots=valid_lots, owner_surnames=owner_surnames)
            if lot2 and (lot is None or (lot not in valid_lots and lot2 in valid_lots)):
                lot, is_po, raw = lot2, is_po2, f"{raw} || {raw2}"
        if lot is None and max(p["bbox_px"][2], p["bbox_px"][3]) > 420:
            cpng = crop_center_png(gray, p)
            if cpng:
                txt3 = call_ocr(cpng, PROMPT)
                lot3, is_po3, raw3 = parse_ocr_response(txt3, valid_lots=valid_lots, owner_surnames=owner_surnames)
                if lot3:
                    lot, is_po, raw = lot3, is_po3, f"{raw} || CTR:{raw3}"
        return str(p["id"]), {
            "lot": lot,
            "acres": None,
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

    # Render QA label image cropped to parcel block bbox
    if parcels:
        xs = [p["bbox_px"][0] for p in parcels] + [p["bbox_px"][0] + p["bbox_px"][2] for p in parcels]
        ys = [p["bbox_px"][1] for p in parcels] + [p["bbox_px"][1] + p["bbox_px"][3] for p in parcels]
        x0, y0 = max(0, min(xs) - 80), max(0, min(ys) - 80)
        x1, y1 = min(gray.shape[1], max(xs) + 80), min(gray.shape[0], max(ys) + 80)
        vis = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        for p in parcels:
            lb = labels[str(p["id"])]
            col = (0, 150, 0) if lb["on_roll"] else ((200, 120, 0) if lb["is_po"] else (0, 0, 220))
            pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.polylines(vis, [pts], True, col, 3)
            cx, cy = int(p["pos_px"][0] - x0), int(p["pos_px"][1] - y0)
            tag = f"{p['id']}:{lb['lot'] or '?'}"
            cv2.putText(vis, tag, (cx - 45, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 5)
            cv2.putText(vis, tag, (cx - 45, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2)
        sc = 2200 / max(vis.shape[:2])
        vis = cv2.resize(vis, (int(vis.shape[1] * sc), int(vis.shape[0] * sc)))
        ldir = os.path.join(C.QA_DIR, "labels")
        os.makedirs(ldir, exist_ok=True)
        cv2.imwrite(os.path.join(ldir, f"map_{sheet}.lbl.png"), vis)

    got_lot = sum(1 for v in labels.values() if v["lot"])
    got_roll = sum(1 for v in labels.values() if v.get("on_roll"))
    print(f"map_{sheet:>2s}: {len(labels):3d} parcels -> {got_lot:3d} lots ({got_roll:3d} on roll)", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or sorted(C.ALL_SHEETS, key=int)
    valid_by_map, surnames_by_map = load_roll_by_map()
    for s in sheets:
        ocr_sheet(s, valid_by_map.get(s, set()), surnames_by_map.get(s, {}), workers=MAX_WORKERS)


if __name__ == "__main__":
    main()
