"""OCR lot numbers from digitized Lee, ME parcel polygons via local glm-ocr (<= 4 workers)."""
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
from geo_utils import normalize_lot_id

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
MAX_WORKERS = 4  # hard cap per instructions
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = (
    "Text Recognition:\n"
    "Read the tax map lot number inside this parcel (examples: 1, 16A, 28-4A, 23-5, 17-C, 31-B). "
    "Ignore dimension numbers ending in feet ('), acres (AC), road names, and pond names. "
    "Return only the text lines seen."
)
RETRY_PROMPT = "Read all text in the image line by line."

_STOP_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|ROUTE|RT|BROOK|STREAM|POND|LAKE|MATTAKEUNK|"
    r"SILVER|MERRILL|COBB|ARAB|WINN|DAM|THOMAS|HILL|GRAY|KNOCHET|MAXWELL|SKUNK|"
    r"NORTH|SOUTH|RIDGE|AMES|HALE|FARM|OLD|STEAMBOAT|LINCOLN|SPRINGFIELD|NBPP|"
    r"TOWN|LINE|MATCH|MAP|SEE|P/O|RIGHT|WAY|ROW|CEM|CEMETERY|SCHOOL|CHURCH|"
    r"GREEN|BILL|EGG|WEIR|MILL|HOUSE|CROCKER|CORBETT|GOTT|MALLETS|RICHARDSON|"
    r"THURLEW|SALMON|BOWERS|DWENAL|DWENALL|DWINAL|SWAMP|BOG)\b",
    re.I,
)
_FOOTAGE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′\"±]")
_LOT_CAND_RE = re.compile(r"\b(\d{1,3}(?:[-.]\d{1,2})?(?:[-.]?[A-Z]\d?)?(?:[-.]\d{1,2})?)\b", re.I)


def call_ocr(png_bytes: bytes, prompt: str = PROMPT) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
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
        "temperature": 0.0,
        "max_tokens": 96,
    }
    req = urllib.request.Request(
        OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception as exc:
        return f""


def lot_match_key(lot: str | None) -> str:
    """Canonical match key equating '10-A' <-> '10A', '28-4-A' <-> '28-4A', '007' -> '7'."""
    if not lot:
        return ""
    s = normalize_lot_id(lot)
    # Remove hyphen directly between digit and single trailing letter segment (e.g. 28-A -> 28A, 28-4-A -> 28-4A)
    s = re.sub(r"-([A-Z])$", r"\1", s)
    s = re.sub(r"-([A-Z]\d+)$", r"\1", s)
    return s


def parse_lot_from_text(raw: str, valid_keys: dict[str, str] | None = None) -> tuple[str | None, str]:
    """Extract the most plausible lot number from OCR text, preferring exact matches to expected roll."""
    s = html.unescape(raw or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("—", "-")
    s = _FOOTAGE_RE.sub(" ", s)
    # Ignore acreage tokens like '12A' if followed by 'C' -> 'AC'
    s = re.sub(r"\b\d+(?:\.\d+)?\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", " ", s, flags=re.I)

    cands = []
    for line in s.splitlines():
        ln = line.strip()
        if not ln:
            continue
        if _STOP_RE.search(ln):
            continue
        # Look for exact standalone lot token first
        m_full = re.fullmatch(r"(\d{1,3}(?:-\d{1,2}[A-Z]?|[A-Z]\d?)?)", ln.replace(" ", ""), re.I)
        if m_full:
            cands.append((2, m_full.group(1).upper()))
            continue
        for m in _LOT_CAND_RE.finditer(ln):
            tok = m.group(1).upper()
            # Filter out obvious dimension-like 3-digit numbers > 120 when not in roll
            if tok.isdigit() and int(tok) > 150:
                continue
            cands.append((1, tok))

    if not cands:
        return None, raw.strip()

    if valid_keys:
        # Prefer candidates matching an expected tax-roll lot on this sheet!
        hits = []
        for prio, tok in cands:
            k = lot_match_key(tok)
            if k in valid_keys:
                hits.append((prio, len(tok), valid_keys[k]))
        if hits:
            hits.sort(reverse=True)
            return hits[0][2], raw.strip()

    cands.sort(key=lambda z: (z[0], len(z[1])), reverse=True)
    return normalize_lot_id(cands[0][1]), raw.strip()


def crop_parcel_png(gray: np.ndarray, poly: dict, pad: int = 8, dilate_px: int = 2, max_dim: int = 640) -> bytes | None:
    H, W = gray.shape
    x0, y0, x1, y1 = poly["bbox"]
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad)
    y1 = min(H, y1 + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(poly["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)
    sub[mask == 0] = 255
    # Crop tight to white-masked ink or full polygon, upscale tiny lots for OCR clarity
    sh, sw = sub.shape
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 160:
        scale = min(3.0, 220 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(
            sub,
            (max(1, int(sw * scale)), max(1, int(sh * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def ocr_sheet(sheet: str, workers: int = MAX_WORKERS):
    workers = min(max(1, workers), MAX_WORKERS)
    raw_path = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
    data = json.load(open(raw_path))
    gray = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    exp_path = os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")
    valid_keys = {}
    if os.path.exists(exp_path):
        exp = json.load(open(exp_path))
        for lot in exp["lots"]:
            valid_keys[lot_match_key(lot)] = lot
            for rec in exp["lots"][lot]:
                for sl in rec.get("sub_lots", []):
                    valid_keys[lot_match_key(sl)] = sl

    # Skip background/road polygons
    targets = [p for p in data["polys"] if not p.get("skip_ocr")]

    def _work(p):
        png = crop_parcel_png(gray, p, pad=6, dilate_px=2)
        if png is None:
            return str(p["id"]), {"lot": None, "raw": ""}
        txt = call_ocr(png, PROMPT)
        lot, raw = parse_lot_from_text(txt, valid_keys)
        if lot is None or (valid_keys and lot_match_key(lot) not in valid_keys):
            txt2 = call_ocr(png, RETRY_PROMPT)
            lot2, raw2 = parse_lot_from_text(txt2, valid_keys)
            if lot2 is not None and (not valid_keys or lot_match_key(lot2) in valid_keys):
                lot, raw = lot2, raw2
        return str(p["id"]), {"lot": lot, "raw": raw}

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (pid, rec) in enumerate(ex.map(_work, targets), 1):
            out[pid] = rec
            if i % 30 == 0 or i == len(targets):
                got = sum(1 for v in out.values() if v["lot"])
                matched = sum(1 for v in out.values() if v["lot"] and lot_match_key(v["lot"]) in valid_keys)
                print(f"  M{sheet}: {i}/{len(targets)} lot={got} roll_hit={matched}", flush=True)
    out_path = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    for s in sheets:
        ocr_sheet(s, workers=MAX_WORKERS)


if __name__ == "__main__":
    main()
