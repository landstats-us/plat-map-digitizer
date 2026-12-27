"""Stage 3: OCR lot numbers (and optional printed acreages) from each digitized
Vienna, ME parcel polygon using local glm-ocr (<= 4 concurrent workers).

Note: York Hill Surveying maps for Vienna typically show bold lot numbers like
'5-3', '14-1', '47', '2C-1', '9-1-4', '4-3' (and occasionally '4 AC' or '(1)'
sublot refs or 'P/O M 6 L 44' cross-sheet pointers). Because many panels are
rotated (4, 5A, 5B, 7, 8, 9, 9I), crops are rotated upright using each panel's
georef theta_deg (actually wait: labels are drawn upright OR aligned to page
horizontal! Most York Hill text is horizontal on the printed page — so we OCR
the unrotated page crop first, and retry rotated if empty!).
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
RETRY_PROMPT = "Transcribe only the printed text visible inside this image. If there is no text, reply BLANK."

_ACRES_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b",
    re.I,
)
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|RIVER|BROOK|STREAM|POND|"
    r"CEMETERY|EASEMENT|VIENNA|CHESTERVILLE|SHARON|ROME|VERNON|FAYETTE|HIGHLANDS|"
    r"KENNEBEC|FLYING|BLACK|WHITTIER|PARKER|EGYPT|CROWELL|DAVIS|KIMBALL|BOODY|"
    r"KIDDER|MILL|BENT|TOWER|CUMNER|BESSE|TRASK|BEAN|FARM|MOUNTAIN|RUGGED|HILL|"
    r"VARNEY|ANDERSON|MASON|CROSS|JESSE|LADD|ALLEN|ITHIEL|GORDON|HERRIN|WOODS|"
    r"SHORES|THERIAULT|KLIR|BECK|ISLAND|VIEW|TERRACE|LEDGE|GOUCHER|CORNER|CARR|"
    r"CHICKADEE|AVERY|MATCH|SHEET|PLYMOUTH|LINE|CONSERVATION|ACCESS|NO\s+SUCH|"
    r"UNNAMED|DEEDED|CONTIGUOUS|VERSION|NOTE|SCALE|FEET|HIGHEST|DELETED|"
    r"INSERT|BOUNDARY|MAP|TOWN|HOUSE|STATE|PRIVATE|DISCONTINUED|OVER)\b",
    re.I,
)
_PO_RE = re.compile(r"\bP/?O\s*(?:M|MAP)\s*\d+\s*L?\s*\d+", re.I)
_LOT_TOKEN_RE = re.compile(r"^\d+(?:[A-Z])?(?:-\d+[A-Z]?){0,3}$|^\d+-[A-Z]$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+[A-Z]?(?:-\d+[A-Z]?){0,3}\b", re.I)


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


def parse_ocr_response(text: str):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, ""

    if re.search(r"\b(square|pentagon|triangle|rectangle|trapezoid|polygon|blank|empty|no text)\b", raw_orig, re.I) and not re.search(r"\d", raw_orig):
        return None, None, False, raw_orig

    cleaned = _clean_ocr_markup(raw_orig)
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    # Check if this is purely a P/O cross-sheet reference like "P/O M 6 L 44"
    is_po = bool(_PO_RE.search(cleaned))

    acres = None
    m_ac = _ACRES_NUM_RE.search(cleaned)
    if m_ac:
        acres = _parse_float(m_ac.group(1))

    # Detect explicit cross-sheet P/O M<m> L<l> reference
    po_m = re.search(r"\bP\.?/?O\.?\s*(?:M|MAP)\s*(\d+)\s*[/,\s]*(?:L|LOT)\s*(\d+(?:-\d+)?[A-Z]?)", cleaned, re.I)
    if po_m:
        return f"PO:M{po_m.group(1)}-L{po_m.group(2).upper()}", acres, True, raw_orig

    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            continue
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"\(\s*\d+\s*\)", " ", ls)  # drop parenthetical sublot markers like (1) (2)
        ls = re.sub(r"[\"“”'′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    lot = None
    # Prefer standalone exact lot tokens (e.g. '14-1', '2C-1', '9-1-4', '47')
    for ls in good_lines:
        compact = re.sub(r"\s*-\s*", "-", ls.strip())
        compact = re.sub(r"\s+", "", compact)
        if _LOT_TOKEN_RE.fullmatch(compact):
            # Ignore stray single-letter or quote-only tokens or >300 (likely street numbers)
            num_head = int(re.match(r"(\d+)", compact).group(1))
            if 1 <= num_head <= 200:
                lot = compact
                break

    if lot is None:
        for ls in good_lines:
            # Normalize spaced dashes like '5 - 3' -> '5-3'
            ls2 = re.sub(r"\s*-\s*", "-", ls)
            for tok in _LOT_FIND_RE.findall(ls2):
                if re.fullmatch(r"[A-Za-z]+", tok):
                    continue
                if acres is not None:
                    try:
                        if abs(float(tok) - acres) < 1e-6:
                            continue
                    except ValueError:
                        pass
                num_head = int(re.match(r"(\d+)", tok).group(1))
                if 1 <= num_head <= 200:
                    lot = tok
                    break
            if lot is not None:
                break

    lot = normalize_ocr_lot(lot) if lot else None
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
    pad: int = 12,
    dilate_px: int = 5,
    max_dim: int = 1350,
    rotate_deg: float = 0.0,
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

    b, g, r = cv2.split(sub.astype(np.int16))
    sat = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    gray[sat > 35] = 255
    gray[mask == 0] = 255

    # Lightly crop white margins so tiny lot labels in large parcels are larger!
    # Wait: keep full polygon for context on normal lots, only shrink excessive blank margins?
    # Better: keep full masked crop, just ensure nice resolution.
    if abs(rotate_deg) > 1.0:
        sh, sw = gray.shape
        M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), rotate_deg, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(sh * sin + sw * cos), int(sh * cos + sw * sin)
        M[0, 2] += nw / 2.0 - sw / 2.0
        M[1, 2] += nh / 2.0 - sh / 2.0
        gray = cv2.warpAffine(gray, M, (nw, nh), borderValue=255)

    sh, sw = gray.shape
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 180:
        scale = min(3.5, 260 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        gray = cv2.resize(
            gray,
            (max(1, int(sw * scale)), max(1, int(sh * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", gray)
    return buf.tobytes() if ok else None


def ocr_panel(panel: str, workers: int = 4):
    workers = min(4, max(1, int(workers)))
    poly_path = os.path.join(C.WORK_DIR, f"panel_{panel}.polys.json")
    data = json.load(open(poly_path))
    bgr = cv2.imread(C.panel_image_path(panel), cv2.IMREAD_COLOR)
    parcels = data["parcels"]

    def work(p):
        png = crop_parcel_png(bgr, p, pad=10, dilate_px=4)
        if png is None:
            return str(p["id"]), {"lot": None, "acres": None, "is_po": False, "raw": ""}
        txt = call_ocr(png, PROMPT)
        lot, acres, is_po, raw = parse_ocr_response(txt)
        if lot is None and not is_po:
            # Retry with wider crop + tighter prompt (handles edge-hugging labels)
            png2 = crop_parcel_png(bgr, p, pad=18, dilate_px=8, max_dim=1024)
            txt2 = call_ocr(png2 or png, RETRY_PROMPT)
            lot2, acres2, is_po2, raw2 = parse_ocr_response(txt2)
            if lot2 is not None or is_po2:
                lot, is_po = lot2, is_po2
            if acres is None and acres2 is not None:
                acres = acres2
            raw = raw2 or raw
        return str(p["id"]), {"lot": lot, "acres": acres, "is_po": is_po, "raw": raw}

    labels = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (pid, rec) in enumerate(ex.map(work, parcels), 1):
            labels[pid] = rec
            if i % 30 == 0 or i == len(parcels):
                got_lot = sum(1 for v in labels.values() if v["lot"])
                print(f"  panel_{panel:3s}: {i}/{len(parcels)} (lot={got_lot})", flush=True)

    out_path = os.path.join(C.WORK_DIR, f"panel_{panel}.labels.json")
    with open(out_path, "w") as f:
        json.dump(labels, f, indent=2)
    got_lot = sum(1 for v in labels.values() if v["lot"])
    print(f"panel_{panel:3s} DONE: {len(labels)} polys -> {got_lot} lots", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    panels = args or C.ALL_PANELS
    for p in panels:
        ocr_panel(p, workers=4)


if __name__ == "__main__":
    main()
