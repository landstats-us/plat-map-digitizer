"""Stage 3: OCR lot numbers (and any printed acreages) from each digitized
Roxbury, ME parcel using local glm-ocr (<= 4 workers).

Roxbury's Sackett & Brake sheets show crisp black lot identifiers (e.g. '23-1',
'36A', '3B-1', '56L', '27-1/2') centered inside each lot, with foot frontage
dimensions along edges. Crops mask out neighboring lots (tight dilation so
dimension ticks on borders stay mostly outside) and keep clean grayscale ink.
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
MAX_WORKERS = min(4, int(os.environ.get("OCR_WORKERS", "4")))
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read only the bold lot number in the center of this parcel image."

_ACRES_RE = re.compile(
    r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b",
    re.I,
)
_DIM_RE = re.compile(r"\d+(?:\.\d+)?\s*['′\"″]\s*[±+-]*")
_STOP_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|RIVER|BROOK|STREAM|POND|"
    r"ELLIS|ROXBURY|SWIFT|BUNKER|BIRCH|MUSKRAT|NOTCH|SHORE|WEST|SOUTH|EAST|"
    r"BYRON|SUNSET|COVE|TENT|CITY|OLD|COUNTY|COUNTRY|MERRILL|RAINBOW|MAIN|"
    r"MARCHAND|MEADOW|PINE|NORTH|CHAPEL|CROSSOVER|MOORE|TOWER|HORSESHOE|"
    r"VALLEY|SWAIN|FARM|GREEN|ACRES|MINE|CANWELL|HILL|RAILROAD|HILLSIDE|"
    r"WALKER|NOISY|MITCHELL|FLATHEAD|PARTRIDGE|PEAK|TWIN|MTN|TRANSMISSION|"
    r"CENTRAL|MAINE|POWER|COMPANY|RANGELEY|LINE|ANDOVER|RUMFORD|MEXICO|"
    r"CARTHAGE|WELD|FRYE|VILLAGE|OFFICE|CEMETERY|INLET|R/?W|PART|MAP|LOT|"
    r"NO|NUMBERS|FEET|FT|SQ|BLDG)\b",
    re.I,
)
# Valid Roxbury lot labels: '1', '12', '3A', '3B-1', '10-1', '29-2A', '31-2A', '27-1/2', 'M8'
_LOT_EXACT_RE = re.compile(r"^(?:M\d{1,2}|\d{1,3}[A-Z]?(?:-\d{1,2}(?:/\d)?[A-Z]?)?)$", re.I)
_LOT_FIND_RE = re.compile(r"\b(?:M\d{1,2}|\d{1,3}[A-Z]?(?:-\d{1,2}(?:/\d)?[A-Z]?)?)\b", re.I)


def _clean_text(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", lambda m: f"{m.group(1)}/{m.group(2)}" if m.group(1) else "", s)
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace(" ", " ")
    return s.strip()


def parse_ocr_lot(text: str, sheet: str) -> tuple[str | None, float | None, bool, str]:
    """Return (lot, taxacres, is_cutout_marker, raw)."""
    raw = (text or "").strip()
    if not raw:
        return None, None, False, ""
    if re.search(r"\b(square|triangle|rectangle|polygon|blank|empty|trapezoid|pentagon)\b", raw, re.I) and not re.search(r"\d", raw):
        return None, None, False, raw

    cleaned = _clean_text(raw)
    acres = None
    m_ac = _ACRES_RE.search(cleaned)
    if m_ac:
        try:
            acres = float(m_ac.group(1).replace(",", ""))
        except ValueError:
            acres = None

    # Check if this polygon is an inset cutout marker like 'M8', 'M12', 'M13'
    for tok in re.findall(r"\bM\s*(\d{1,2})\b", cleaned, re.I):
        if int(tok) in range(5, 14) and C.SHEETS[sheet]["kind"] == "base":
            # Only treat as cutout marker if no other standalone lot number dominates
            if re.fullmatch(r"\s*M\s*\d{1,2}\s*", cleaned, re.I):
                return f"M{int(tok)}", None, True, raw

    # Keep lines that aren't road/town/dimension noise
    cands = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if _STOP_RE.search(ls):
            # Still extract M5..M13 if base sheet
            continue
        ls_nodim = _DIM_RE.sub(" ", ls)
        ls_nodim = _ACRES_RE.sub(" ", ls_nodim)
        ls_nodim = re.sub(r"['′\"″±]", " ", ls_nodim).strip()
        if not ls_nodim:
            continue
        compact = re.sub(r"\s+", "", ls_nodim).upper()
        # Fix common OCR confusion: trailing 'O' after dash -> '0', '1/2' fraction
        compact = re.sub(r"(\d)-O$", r"\g<1>0", compact)
        if _LOT_EXACT_RE.fullmatch(compact):
            # Reject obvious bare frontage numbers >= 100 on small inset sheets
            if re.fullmatch(r"\d+", compact) and int(compact) >= 95 and C.SHEETS[sheet]["kind"] == "inset":
                continue
            cands.append((0, compact))
            continue
        for tok in _LOT_FIND_RE.findall(ls_nodim):
            tu = tok.upper()
            if tu.startswith("M") and C.SHEETS[sheet]["kind"] == "inset":
                continue
            if re.fullmatch(r"\d+", tu) and int(tu) >= 95 and C.SHEETS[sheet]["kind"] == "inset":
                continue
            if re.fullmatch(r"\d+", tu) and int(tu) == 0:
                continue
            cands.append((1, tu))

    if not cands:
        # Fallback for 'PART OF MAP X LOT Y'
        m_po = re.search(r"MAP\s*(\d{1,2})\s*LOT\s*(\d+[A-Z]?)", cleaned, re.I)
        if m_po:
            return f"PO:{m_po.group(1)}-{m_po.group(2).upper()}", acres, False, raw
        return None, acres, False, raw

    # Prefer exact-line match, then hyphenated/suffixed over bare number (avoids picking '1' inside '10-1')
    cands.sort(key=lambda x: (x[0], 0 if ("-" in x[1] or re.search(r"[A-Z]", x[1])) else 1, -len(x[1])))
    lot = cands[0][1]
    is_cutout = bool(C.SHEETS[sheet]["kind"] == "base" and re.fullmatch(r"M\d{1,2}", lot))
    return lot, acres, is_cutout, raw


def call_ocr(png_bytes: bytes, prompt: str = PROMPT, timeout: int = 45) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    body = json.dumps({
        "model": OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 64,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(OCR_URL, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                return json.loads(resp.read())["choices"][0]["message"]["content"]
        except Exception:
            if attempt == 2:
                return ""
    return ""


def crop_parcel_png(gray: np.ndarray, parcel: dict, pad: int = 6, erode_px: int = 0, max_dim: int = 640) -> bytes | None:
    H, W = gray.shape
    bx, by, bw, bh = parcel["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    if erode_px > 0:
        # Shrink slightly to clip border dimension ticks inside small inset lots
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        em = cv2.erode(mask, k)
        if em.sum() > 0.25 * mask.sum():
            mask = em
    sub[mask == 0] = 255
    sh, sw = sub.shape
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 160:
        scale = min(4.0, 220.0 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(sub, (max(8, int(round(sw * scale))), max(8, int(round(sh * scale)))),
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    # Add clean white border margin (helps glm-ocr read digits near edges)
    sub = cv2.copyMakeBorder(sub, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def ocr_sheet(sheet: str, force: bool = False) -> dict:
    in_json = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    out_json = os.path.join(C.WORK_DIR, f"map_{sheet}.ocr.json")
    if os.path.exists(out_json) and not force:
        d = json.load(open(out_json))
        print(f"map_{sheet:2s}: cached ({len(d['results'])} lots)")
        return d

    poly_data = json.load(open(in_json))
    polys = poly_data["polys"]
    gray = cv2.imread(C.sheet_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    is_inset = C.SHEETS[sheet]["kind"] == "inset"

    def process_one(idx_p):
        idx, p = idx_p
        # Skip huge Ellis Pond polygon (> 500 ac on Map 3)
        if sheet == "3" and p["area_acres_est"] > 400 and p["area_acres_est"] < 1500:
            return idx, {"id": p["id"], "lot": None, "taxacres": None, "is_cutout": False, "is_water": True, "raw": "SKIP_LAKE"}
        # For large inset lots with tight dimension ticks around edge, slight erode cuts border noise
        erode_px = 4 if (is_inset and p["inradius_ft"] >= 28) else (2 if is_inset else 0)
        png = crop_parcel_png(gray, p, pad=4, erode_px=erode_px, max_dim=640)
        if png is None:
            return idx, {"id": p["id"], "lot": None, "taxacres": None, "is_cutout": False, "raw": ""}
        raw = call_ocr(png, PROMPT)
        lot, ac, is_cut, raw_out = parse_ocr_lot(raw, sheet)
        if lot is None:
            # Retry with un-eroded crop & focused prompt
            png2 = crop_parcel_png(gray, p, pad=8, erode_px=0, max_dim=768)
            if png2 is not None:
                raw2 = call_ocr(png2, RETRY_PROMPT)
                lot2, ac2, is_cut2, _ = parse_ocr_lot(raw2, sheet)
                if lot2 is not None:
                    lot, ac, is_cut, raw_out = lot2, ac2 or ac, is_cut2, f"{raw} || {raw2}"
        return idx, {"id": p["id"], "lot": lot, "taxacres": ac, "is_cutout": is_cut, "raw": raw_out}

    results = [None] * len(polys)
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for idx, res in ex.map(process_one, enumerate(polys)):
            results[idx] = res

    n_lot = sum(1 for r in results if r["lot"])
    n_cut = sum(1 for r in results if r.get("is_cutout"))
    payload = {"sheet": sheet, "n_polys": len(polys), "n_labeled": n_lot, "n_cutout": n_cut, "results": results}
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    # Render OCR QA overlay
    ocr_dir = os.path.join(C.QA_DIR, "ocr")
    os.makedirs(ocr_dir, exist_ok=True)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for p, r in zip(polys, results):
        ext = np.array(p["rings"][0], np.int32)
        col = (0, 150, 0) if r["lot"] else (0, 0, 220)
        if r.get("is_cutout"):
            col = (200, 120, 0)
        cv2.polylines(vis, [ext], True, col, 2)
        px_c, py_c = int(round(p["label_pt_px"][0])), int(round(p["label_pt_px"][1]))
        txt = r["lot"] or "?"
        cv2.putText(vis, txt, (px_c - 12, py_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    small = cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(ocr_dir, f"map_{sheet}.ocr.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"map_{sheet:2s}: labeled {n_lot}/{len(polys)} (cutouts={n_cut})")
    return payload


def main():
    C.ensure_dirs()
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv[1:]
    sheets = args if args else C.ALL_SHEETS
    for s in sheets:
        ocr_sheet(s, force=force)


if __name__ == "__main__":
    main()
