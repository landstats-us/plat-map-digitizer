"""Stage 4: OCR printed lot numbers (and P/O refs) from each digitized Cornville parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions), strictly capped at <= 4 workers.

Cornville's 1999 sheets have crisp printed sans-serif lot labels (e.g. 44-1, 29-3, 53-2-3),
so generic text-recognition prompts (with ZERO numeric examples to prevent echoing!) work best.

Output: data/cornville/work/map_<s>.labels.json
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

_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CIR|CIRCLE|ROUTE|RT|"
    r"BROOK|STREAM|POND|RIVER|CORNVILLE|SKOWHEGAN|MADISON|SOLON|ATHENS|HARTLAND|CANAAN|"
    r"RIDGE|MILL|HILL|AMES|HUFF|KELLEY|WALTON|NICHOLS|MOODYTOWN|FLANDERS|THURSTON|"
    r"WAITE|BOWMAN|BABCOCK|MUNN|STEAM|BROWNS|ANGIER|OXBOW|BECKWITH|JAMES|KINCAID|"
    r"PAINE|SHADAGEE|NORTH|WEST|EAST|WOOD|REVERE|SCHOOL|HILTON|ACORN|OAK|MOLUNKUS|"
    r"WESSERUNSETT|BARKER|SMITH|PERKINS|DOW|HAYDEN|CMP|POWER|LINE|ROW|R/?W|CEMETERY|CEM)\b",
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
    return t.strip(".-_,:;")


def parse_ocr_response(text: str, valid_lots: set[str] | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, False, ""

    cleaned = _clean_ocr_markup(raw_orig)
    is_po = bool(re.search(r"\bP\s*\.?\s*/?\s*O\s*\.?\b", cleaned, re.I))
    po_ref = None
    if is_po:
        m_po_map = re.search(r"\bP\s*\.?\s*/?\s*O\s*\.?\s*(?:MAP\s*)?(\d+)\s*-\s*(\d+(?:-\d+)?)", cleaned, re.I)
        if m_po_map:
            po_ref = f"P/O {int(m_po_map.group(1))}-{m_po_map.group(2)}"

    # Drop obvious footage dimensions & stop lines
    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_LINE_RE.search(ls):
            continue
        if re.fullmatch(r"[\d.,\s'′±+\-]+\s*['′±]\s*", ls):
            continue
        # Drop numbers with decimal point (almost always footage like 1046.83 or 324.60, not Cornville lot numbers!)
        if re.fullmatch(r"\d+\.\d+", ls):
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
            if norm and "." not in norm:
                candidates.append((0, norm))

    for ls in good_lines:
        ls_d = re.sub(r"\s*-\s*", "-", ls)
        for tok in _LOT_FIND_RE.findall(ls_d):
            if re.search(rf"\b{re.escape(tok)}\.\d+", ls_d):
                continue
            norm = _norm_lot(tok)
            if norm and "." not in norm:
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


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 10, max_dim: int = 1600,
                    rotate_deg: float = 0.0, erode_px: int = 0) -> bytes | None:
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
    if erode_px > 0:
        em = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px)))
        if em.sum() > 200:
            mask = em
    else:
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
    elif max(sh, sw) < 220:
        scale = min(3.0, 280 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(1, int(sw * scale)), max(1, int(sh * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def crop_center_png(gray: np.ndarray, parcel: dict, radius_px: int = 240) -> bytes | None:
    H, W = gray.shape
    px, py = parcel["pos_px"]
    bx, by, bw, bh = parcel["bbox_px"]
    rx = min(radius_px, max(60, int(bw * 0.42)))
    ry = min(radius_px, max(60, int(bh * 0.42)))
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
    if max(sub.shape) < 220:
        sc = 260 / max(1, max(sub.shape))
        sub = cv2.resize(sub, (int(sub.shape[1] * sc), int(sub.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def load_valid_lots_by_map():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_map: dict[str, set[str]] = {}
    for r in roll["accounts"]:
        m = r.get("map")
        if not m or int(m) > 12 or r.get("is_utility"):
            continue
        s = by_map.setdefault(m, set())
        for k in ("lot_full", "lot", "lot_base"):
            if r.get(k):
                s.add(r[k].upper())
    return by_map


def crop_text_clusters_pngs(gray: np.ndarray, parcel: dict, max_clusters: int = 4) -> list[bytes]:
    """Find compact interior black-ink text blobs (lot numbers) at full native 300 DPI resolution,
    mask out outer edges/road lines, and return crisp tight PNG snippets!"""
    H, W = gray.shape
    bx, by, bw, bh = parcel["bbox_px"]
    x0, y0 = max(0, bx), max(0, by)
    x1, y1 = min(W, bx + bw), min(H, by + bh)
    if x1 <= x0 + 20 or y1 <= y0 + 20:
        return []
    sub = gray[y0:y1, x0:x1]
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    # Erode generously to exclude perimeter lines & border dimension text
    em = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    if em.sum() < 400:
        em = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ink = ((sub < 128) & (em > 0)).astype(np.uint8)
    # Group nearby digit strokes horizontally/vertically (lot labels like '44-1', '53-2-3', '26')
    grouped = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (55, 25)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(grouped, 8)
    blobs = []
    for cid in range(1, n):
        lx, ly, lw, lh, la = st[cid]
        if lw < 18 or lh < 18 or lw > 700 or lh > 400:
            continue
        ink_cnt = int(ink[ly:ly + lh, lx:lx + lw].sum())
        if ink_cnt < 40 or ink_cnt > 12000:
            continue
        # Score compactness & proximity to pole-of-inaccessibility (center of lot!)
        px, py = parcel["pos_px"]
        cx, cy = x0 + lx + lw * 0.5, y0 + ly + lh * 0.5
        dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        # Prefer medium-sized, near-center labels
        blobs.append((dist, ink_cnt, lx, ly, lw, lh))
    blobs.sort(key=lambda t: t[0])
    out = []
    for _, _, lx, ly, lw, lh in blobs[:max_clusters]:
        px0 = max(0, lx - 18)
        py0 = max(0, ly - 18)
        px1 = min(sub.shape[1], lx + lw + 18)
        py1 = min(sub.shape[0], ly + lh + 18)
        patch = sub[py0:py1, px0:px1].copy()
        pm = em[py0:py1, px0:px1]
        patch[pm == 0] = 255
        # Pad with clean white border so glm-ocr frames it comfortably
        patch = cv2.copyMakeBorder(patch, 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=255)
        if max(patch.shape) < 220:
            sc = 260.0 / max(1, max(patch.shape))
            patch = cv2.resize(patch, (int(patch.shape[1] * sc), int(patch.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
        ok, buf = cv2.imencode(".png", patch)
        if ok:
            out.append(buf.tobytes())
    return out


def ocr_sheet(sheet: str, valid_lots: set[str], workers: int = MAX_WORKERS):
    workers = min(MAX_WORKERS, max(1, workers))
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    gray = cv2.imread(C.image_path(sheet), cv2.IMREAD_GRAYSCALE)
    parcels = data["parcels"]

    def work(p):
        # Skip tiny road-corner slivers (< 0.12 ac with no interior ink)
        if p["area_acres_nom"] < 0.08:
            return str(p["id"]), {"lot": None, "is_po": False, "on_roll": False, "raw": "", "skip": "tiny"}
        lot = None
        is_po = False
        raw = ""
        # 1) For large parcels (> 15 ac), native-res text-cluster crops avoid shrinking tiny lot digits!
        raws = []
        if p["area_acres_nom"] >= 15.0:
            for ci, cpng in enumerate(crop_text_clusters_pngs(gray, p, max_clusters=4)):
                tx = call_ocr(cpng, PROMPT)
                l0, po0, r0 = parse_ocr_response(tx, valid_lots=valid_lots)
                raws.append(f"C{ci}:{r0}")
                if l0 and (l0 in valid_lots or l0.startswith("P/O")):
                    lot, is_po = l0, po0
                    break
                if lot is None and l0:
                    lot, is_po = l0, po0
        # 2) Full parcel crop (up to 1600px) if not yet matched on roll
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            png = crop_parcel_png(gray, p, erode_px=3, max_dim=1600)
            if png is not None:
                txt = call_ocr(png, PROMPT)
                l1, po1, r1 = parse_ocr_response(txt, valid_lots=valid_lots)
                raws.append(r1)
                if l1 and (lot is None or (lot not in valid_lots and (l1 in valid_lots or l1.startswith("P/O")))):
                    lot, is_po = l1, po1
        # 3) Retry with un-eroded crop & alternate prompt if still missing or not on roll
        if lot is None or (valid_lots and lot not in valid_lots and not lot.startswith("P/O")):
            png2 = crop_parcel_png(gray, p, pad=12, erode_px=0, max_dim=1600)
            if png2:
                txt2 = call_ocr(png2, RETRY_PROMPT)
                l2, po2, r2 = parse_ocr_response(txt2, valid_lots=valid_lots)
                raws.append(f"R:{r2}")
                if l2 and (lot is None or (lot not in valid_lots and (l2 in valid_lots or l2.startswith("P/O")))):
                    lot, is_po = l2, po2
        raw = " || ".join(raws)
        return str(p["id"]), {
            "lot": lot,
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
    print(f"map_{sheet:>2s}: {len(labels):3d} parcels -> {got_lot:3d} lots ({got_roll:3d} on roll)", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    valid_by_map = load_valid_lots_by_map()
    for s in sheets:
        ocr_sheet(s, valid_by_map.get(s, set()), workers=MAX_WORKERS)


if __name__ == "__main__":
    main()
