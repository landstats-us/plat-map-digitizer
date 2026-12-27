"""Stage 4: OCR lot numbers and printed acreages from each digitized Kenduskeag parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions).

Output: data/kenduskeag/work/map_<s>.labels.json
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

_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CIR|CIRCLE|ROUTE|RT|"
    r"BROOK|STREAM|KENDUSKEAG|LEVANT|GLENBURN|CORINTH|HUDSON|CEMETERY|CEM|"
    r"BROADWAY|TOWNHOUSE|STETSON|CLARK|CRANE|MEADOW|TROTT|COUNTY|AMES|MUDGETT|"
    r"HIGGINSVILLE|GRANT|OAK|PONY|HORN|BISHOP|TIPTON|WOODED|KNOX|BERRY|BADERSHALL|"
    r"HENDERSON|SOUTHARD|SPERING|CENTER|GROVE|MILL|TAY|FITZ|BAKER|PARTRIDGE|"
    r"BANGOR|ELECTRIC|POWER|LINE|SWAMP|ROW|R/?W|EASEMENT|MATCH)\b",
    re.I,
)
# Sewall lot IDs: e.g. '6-1', '12-1', '14A', '3J-1', '21B', '57-3-2', 'P/O 4-1'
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
    # Remove accidental trailing lone punctuation
    t = t.strip(".-_,:;")
    return t


def parse_ocr_response(text: str, valid_lots: set[str] | None = None, hint_acres: float | None = None):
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

    # Build candidate lines stripping road words & dimension tokens
    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            continue
        # Skip pure dimension lines (end in ' or ′ or ±)
        if re.fullmatch(r"[\d.,\s'′±+\-]+\s*['′±]\s*", ls):
            continue
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"\bP\s*/\s*O\b", " ", ls, flags=re.I)
        ls = re.sub(r"['′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    candidates = []
    # Collect exact single-token lines first (highest priority)
    for ls in good_lines:
        compact = re.sub(r"\s*-\s*", "-", ls)
        compact = re.sub(r"\s+", "", compact)
        if _LOT_TOKEN_RE.fullmatch(compact):
            norm = _norm_lot(compact)
            if norm and not (acres is not None and re.fullmatch(r"\d+", norm) and abs(float(norm) - acres) < 1e-6):
                candidates.append((0, norm))
        # Also allow space-separated single-number + letter (e.g. "21 B" -> "21B", "3 J" -> "3J")
        elif re.fullmatch(r"\d+\s+[A-Z]", ls.strip(), re.I):
            candidates.append((0, re.sub(r"\s+", "", ls.strip().upper())))

    # Secondary: search tokens inside good_lines
    for ls in good_lines:
        ls_d = re.sub(r"\s*-\s*", "-", ls)
        for tok in _LOT_FIND_RE.findall(ls_d):
            norm = _norm_lot(tok)
            if not norm:
                continue
            # Filter out obvious frontage dims like "355", "588", "1050" if valid_lots disagrees!
            if acres is not None and re.fullmatch(r"\d+(?:\.\d+)?", norm) and abs(float(norm) - acres) < 1e-6:
                continue
            candidates.append((1, norm))

    # Prefer candidates that exist in this sheet's 2026 commitment book!
    lot = None
    if candidates:
        if valid_lots:
            def rank(item):
                pri, tok = item
                exact = tok in valid_lots
                base = tok.split("-")[0]
                has_base = base in valid_lots
                # Prefer exact match on tax roll, then exact-line token, then shorter/dashed lot id
                return (0 if exact else (1 if has_base else 2), pri, 0 if "-" in tok else 1, len(tok))
            candidates.sort(key=rank)
            lot = candidates[0][1]
        else:
            candidates.sort(key=lambda it: (it[0], 0 if "-" in it[1] else 1, len(it[1])))
            lot = candidates[0][1]

    # Also detect P/O cross-sheet reference like "P/O 4-1" or "P/O 2-20"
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


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 10, max_dim: int = 900,
                    rotate_deg: float = 0.0) -> bytes | None:
    """Mask strictly to the parcel interior (dilated slightly so edge lot IDs aren't clipped)."""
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
    # Rotate so long axis is horizontal
    if rw < rh:
        ang += 90.0
    while ang > 90:
        ang -= 180
    while ang < -90:
        ang += 180
    return float(ang) if abs(ang) > 15.0 else None


def crop_center_png(gray: np.ndarray, parcel: dict, radius_px: int = 160) -> bytes | None:
    """Tight crop around the parcel pole-of-inaccessibility (where Sewall draws the bold lot ID)."""
    H, W = gray.shape
    px, py = parcel["pos_px"]
    bx, by, bw, bh = parcel["bbox_px"]
    # Choose crop half-size bounded by parcel extent
    rx = min(radius_px, max(45, int(bw * 0.42)))
    ry = min(radius_px, max(45, int(bh * 0.42)))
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
        if not m:
            continue
        s = by_map.setdefault(m, set())
        for k in ("lot_full", "lot", "lot_base"):
            if r.get(k):
                s.add(r[k].upper())
    return by_map


def ocr_sheet(sheet: str, valid_lots: set[str], workers: int = 3):
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    gray = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    parcels = data["parcels"]

    def work(p):
        hint = p.get("area_acres_scale")
        png = crop_parcel_png(gray, p)
        if png is None:
            return str(p["id"]), {"lot": None, "acres": None, "is_po": False, "raw": ""}
        txt = call_ocr(png, PROMPT)
        lot, acres, is_po, raw = parse_ocr_response(txt, valid_lots=valid_lots, hint_acres=hint)
        # Retry with RETRY_PROMPT (and center crop for huge lots) if missing or not on roll!
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            txt2 = call_ocr(png, RETRY_PROMPT)
            lot2, acres2, is_po2, raw2 = parse_ocr_response(txt2, valid_lots=valid_lots, hint_acres=hint)
            if lot2 and (lot is None or (lot not in valid_lots and lot2 in valid_lots)):
                lot, is_po, raw = lot2, is_po2, f"{raw} || {raw2}"
            if acres is None and acres2 is not None:
                acres = acres2
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            # Try aligning elongated lots horizontally (fixes rotated hand-lettered lots like 14-1..6!)
            rot = _lot_long_axis_deg(p)
            if rot is not None:
                for r_try in (rot, rot + 180.0):
                    rpng = crop_parcel_png(gray, p, rotate_deg=r_try)
                    if rpng:
                        txtr = call_ocr(rpng, PROMPT)
                        lr, ar, por, rr = parse_ocr_response(txtr, valid_lots=valid_lots, hint_acres=hint)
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
                lot3, acres3, is_po3, raw3 = parse_ocr_response(txt3, valid_lots=valid_lots, hint_acres=hint)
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
        for i, (pid, rec) in enumerate(ex.map(work, parcels), 1):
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
        ocr_sheet(s, valid_by_map.get(s, set()), workers=3)


if __name__ == "__main__":
    main()
