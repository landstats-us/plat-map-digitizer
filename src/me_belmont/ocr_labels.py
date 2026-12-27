"""Stage 4: OCR lot numbers and printed acreages from each digitized Belmont parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions).

Belmont parcel labels are typically:
  '58-10\\n217 AC'   or   '19\\n69.5 AC'   or   '3-10A\\n2.66 AC'   or   '23-1B\\n1.35 AC'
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
from parse_tax_roll import normalize_ocr_lot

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
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|RIVER|BROOK|STREAM|POND|"
    r"CEMETERY|RAILROAD|COMPANY|EASEMENT|BELFAST|MORRILL|SEARSMONT|LINCOLNVILLE|"
    r"NORTHPORT|BELMONT|TRAIL|WAY|DRIVE|DR|ALLEY|ROW|R/?W|TRANSMISSION|LINE|"
    r"LANDFILL|TOWN|FIRE|CHURCH|SCHOOL|DEED|COPY|TILDEN|FENWICK|RIDGE|DICKEY|"
    r"MILL|HOWARD|AUGUSTA|BACK|TUNK|WOODS|HALLS|CORNER|VANCYLE|ALLENWOOD|"
    r"COTTAGE|COOMBS|POINT|COVE|GARDENS|WHITE|PINE|BICKNELL|WENTWORTH|CALVARY|"
    r"HOMESTEAD|CEDAR|BIRCH|MAPLE|WILSON|JOY|CORNERSTONE|ALEXANDRIA|WINDSHIP|"
    r"MARTELL|JUBILEE|HIDDEN|THUNDER|BATTLE|BRIDGE|WARREN|ALDER)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^\d+(?:-\d+)?[A-Z]?$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:-\d+)?[A-Z]?\b", re.I)


def _clean_ocr_markup(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(
        r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}",
        lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) is not None else "",
        s,
    )
    s = re.sub(r"\$?\\textcircled\{([^}]*)\}\$?", r" \1 ", s)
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
    """Split fused strings like '23-105.01AC' or '2-102.58AC' using area hint."""
    clean = tok.replace(" ", "")
    m = re.fullmatch(r"(\d+(?:[.\-]\d+)*[A-Z]?)(A\.?C\.?)", clean, re.I)
    if not m:
        return None, None
    body = m.group(1)
    cands = []
    for i in range(1, len(body)):
        lp, ap = body[:i], body[i:]
        if lp.endswith(".") or lp.endswith("-") or ap.startswith("."):
            continue
        if not re.fullmatch(r"\d+(?:[.\-]\d+)*[A-Z]?", lp, re.I):
            continue
        av = _parse_float(ap)
        if av is None or av <= 0 or av > 2000:
            continue
        if hint_acres is not None and hint_acres > 0:
            ratio = av / hint_acres
            if 0.35 <= ratio <= 2.8:
                cands.append((abs(np.log(ratio)), lp, av))
        elif "." in ap:
            cands.append((0.0, lp, av))
    if not cands:
        return None, None
    cands.sort(key=lambda x: x[0])
    return cands[0][1], cands[0][2]


def parse_ocr_response(text: str, hint_acres: float | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, ""

    # Skip non-text geometric descriptions emitted by glm-ocr for unlabeled/leader-line lots
    if re.search(r"\b(square|pentagon|triangle|rectangle|trapezoid|polygon|blank|empty)\b", raw_orig, re.I) and not re.search(r"\d", raw_orig):
        return None, None, raw_orig

    cleaned = _clean_ocr_markup(raw_orig)
    cleaned = re.sub(r"\bZ\s*(A\.?C\.?)\b", r"2 \1", cleaned)
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    # Belmont's bold sans-serif '0' is occasionally misread as trailing 'U'
    cleaned = re.sub(r"(\d+-\d+)U\b", r"\g<1>0", cleaned)

    fused_lot, fused_acres = None, None
    for line in cleaned.splitlines():
        ls = line.strip()
        if re.fullmatch(r"\d+(?:[.\-]\d+)+[A-Z]?\s*A\.?C\.?", ls, re.I):
            if ls.count(".") + ls.count("-") >= 2 or (
                hint_acres and hint_acres > 0 and "-" in ls
            ):
                m_plain = _ACRES_NUM_RE.search(ls)
                plain_a = _parse_float(m_plain.group(1)) if m_plain else None
                if plain_a is None or (hint_acres and (plain_a / hint_acres > 3.0 or plain_a / hint_acres < 0.3)) or "-" in ls:
                    fl, fa = _split_fused(ls, hint_acres)
                    if fl and fa is not None:
                        fused_lot, fused_acres = fl, fa
                        break

    acres = fused_acres
    if acres is None:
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
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"['′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    lot = fused_lot
    if lot is None:
        for ls in good_lines:
            compact = re.sub(r"\s+", "", ls)
            if _LOT_TOKEN_RE.fullmatch(compact):
                lot = compact
                break

    if lot is None:
        for ls in good_lines:
            for tok in _LOT_FIND_RE.findall(ls):
                if re.fullmatch(r"[A-Za-z]+", tok):
                    continue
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

    lot = normalize_ocr_lot(lot)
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


def crop_parcel_png(
    bgr: np.ndarray,
    parcel: dict,
    pad: int = 10,
    dilate_px: int = 6,
    max_dim: int = 900,
    black_only: bool = True,
) -> bytes | None:
    H, W = bgr.shape[:2]
    bx, by, bw, bh = parcel["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return None
    sub = bgr[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape[:2], dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        hpts = np.array(hr, np.int32) - np.array([x0, y0])
        cv2.fillPoly(mask, [hpts], 0)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)

    if black_only:
        # Remove blue swamp/water hatching so OCR sees only clean black text on white!
        b, g, r = cv2.split(sub)
        sat = np.maximum(np.maximum(b, g), r).astype(np.int16) - np.minimum(np.minimum(b, g), r).astype(np.int16)
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        # Keep neutral dark pixels (text/lines), whiten blue/colored pixels
        is_blue = (b.astype(np.int16) - r.astype(np.int16) > 18) & (sat > 20)
        gray[is_blue] = 255
        gray[mask == 0] = 255
        out_img = gray
    else:
        sub[mask == 0] = 255
        out_img = sub

    sh, sw = out_img.shape[:2]
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 180:
        scale = min(3.0, 260 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        out_img = cv2.resize(
            out_img,
            (max(1, int(sw * scale)), max(1, int(sh * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", out_img)
    return buf.tobytes() if ok else None


def ocr_sheet(sheet: str, workers: int = 8):
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    bgr = cv2.imread(C.rendered_image_path(sheet), cv2.IMREAD_COLOR)
    parcels = data["parcels"]

    def work(p):
        hint = p.get("area_acres_scale")
        png = crop_parcel_png(bgr, p, pad=10, dilate_px=6, black_only=True)
        if png is None:
            return str(p["id"]), {"lot": None, "acres": None, "raw": ""}
        txt = call_ocr(png, PROMPT)
        lot, acres, raw = parse_ocr_response(txt, hint_acres=hint)
        if lot is None or acres is None:
            # Retry with slightly larger dilation (handles tight lots) and retry prompt
            png2 = crop_parcel_png(bgr, p, pad=16, dilate_px=10, black_only=True)
            txt2 = call_ocr(png2 or png, RETRY_PROMPT)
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
            if i % 40 == 0 or i == len(parcels):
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
