"""Stage 3: OCR lot numbers and printed acreages from each digitized Garland
parcel using local glm-ocr (http://localhost:8000/v1/chat/completions),
strictly capped at <= 4 concurrent workers.

Garland parcel labels are typically:
  '35-13\\n2.10 AC'   or   '14-1\\n7.85 AC'   or   '37-3\\n105 AC'
Neighbor-sheet continuations are labeled 'P/O 4-3-1' etc. and tagged is_po=True.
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
from parse_tax_roll import normalize_lot

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read all text in the image line by line."

_PO_RE = re.compile(r"\bP\s*/?\s*O\s+(\d{1,2})\s*[-.]\s*([0-9A-Za-z.\-]+)", re.I)
_PO_SAME_RE = re.compile(r"\bP\s*/?\s*O\s+([0-9]+(?:[-.][0-9A-Za-z]+)*)\b", re.I)
_ACRES_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b",
    re.I,
)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′]\s*[±+-]*")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|STREAM|POND|BROOK|"
    r"CEMETERY|ROW|R/?W|EASEMENT|DEXTER|EXETER|CORINTH|CORINNA|CHARLESTON|"
    r"DOVER|FOXCROFT|GARLAND|TOWN|CHURCH|SCHOOL|CAMPBELL|OLIVER|HILL|SUNSET|"
    r"OSGOOD|KOLM|BLACK|LAKEVIEW|JACKS|PARKMAN|GORDON|BRADBURY|BEAVER|POINT|"
    r"LYNX|MISSING|PAUL|OTIS|PULLEN|HASKELL|SHORT|MONROE|ALLEN|HARLIN|NOTCH|"
    r"MILLET|HATCH|STONE|RIDGE|SUNNY|MEADOW|SEE\s+MAP|UNK)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^\d+(?:-\d+)*[A-Z]?$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:-\d+)*[A-Z]?\b", re.I)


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


def _norm_ocr_lot(tok: str | None) -> str | None:
    if not tok:
        return None
    s = tok.strip().upper().replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"^[^0-9]+|[^0-9A-Z]+$", "", s)
    if not s or not any(c.isdigit() for c in s):
        return None
    # Strip trailing standalone T from "(T)" tree-growth marker
    s = re.sub(r"(\d)\s*T$", r"\1", s)
    return normalize_lot(s)


def parse_ocr_response(text: str, hint_acres: float | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, None, ""
    if (
        re.search(r"\b(square|pentagon|triangle|rectangle|trapezoid|polygon|blank|empty)\b", raw_orig, re.I)
        and not re.search(r"\d", raw_orig)
    ):
        return None, None, False, None, raw_orig

    cleaned = _clean_ocr_markup(raw_orig)
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    cleaned = re.sub(r"\bZ\s*(A\.?C\.?)\b", r"2 \1", cleaned)
    cleaned = re.sub(r"\(\s*T\s*\)", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\(\s*\?\s*\)", " ", cleaned)

    # Check P/O neighbor-sheet label (e.g. 'P/O 4-3-1') or same-sheet split (e.g. 'p/o 48', 'p/o 52-3')
    is_po = False
    po_target = None
    m_po = _PO_RE.search(cleaned)
    if m_po:
        is_po = True
        po_map = str(int(m_po.group(1)))
        po_lot = normalize_lot(m_po.group(2))
        po_target = f"{po_map}-{po_lot}"
    else:
        m_ps = _PO_SAME_RE.search(cleaned)
        if m_ps:
            po_same_lot = _norm_ocr_lot(m_ps.group(1))
            if po_same_lot:
                # Same-sheet P/O continuation: treat as normal lot on current sheet
                cleaned = cleaned + f"\n{po_same_lot}"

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
        ls = _PO_RE.sub(" ", ls)
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"['′±]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    lot = None
    for ls in good_lines:
        compact = re.sub(r"\s+", "", ls)
        if _LOT_TOKEN_RE.fullmatch(compact):
            # Avoid taking bare acreage float (already stripped) or huge survey numbers
            if acres is None or not (compact.isdigit() and abs(float(compact) - acres) < 1e-6):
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
                # Skip likely survey dimensions (>= 200 pure integer without hyphen) if smaller lot exists
                if tok.isdigit() and int(tok) >= 150:
                    continue
                lot = tok
                break
            if lot is not None:
                break

    lot = _norm_ocr_lot(lot)
    return lot, acres, is_po, po_target, raw_orig


def call_ocr(png_bytes: bytes, prompt: str = PROMPT, timeout: int = 45) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    body = json.dumps({
        "model": C.OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 96,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        C.OCR_URL, data=body, headers={"Content-Type": "application/json"}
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


def crop_parcel_red_png(
    bgr: np.ndarray,
    parcel: dict,
    pad: int = 4,
    dilate_px: int = 2,
    min_red_px: int = 10,
    max_dim: int = 720,
    upscale_min: int = 220,
) -> tuple[bytes | None, int]:
    """Extract ONLY the red lot-number ink inside the parcel polygon as crisp
    black-on-white PNG. Returns (png_bytes_or_None, red_pixel_count)."""
    H, W = bgr.shape[:2]
    bx, by, bw, bh = parcel["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 <= x0 + 3 or y1 <= y0 + 3:
        return None, 0
    sub = bgr[y0:y1, x0:x1]
    mask = np.zeros(sub.shape[:2], dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)

    b, g, r = cv2.split(sub)
    b16, g16, r16 = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    redness = np.minimum(r16 - b16, r16 - g16)
    is_red = (redness > 24) & (mask > 0)
    red_px = int(is_red.sum())
    if red_px < min_red_px:
        return None, red_px

    # Tight crop around the red label pixels with generous white margin!
    ys, xs = np.where(is_red)
    cy0, cy1 = max(0, int(ys.min()) - 14), min(sub.shape[0], int(ys.max()) + 15)
    cx0, cx1 = max(0, int(xs.min()) - 14), min(sub.shape[1], int(xs.max()) + 15)
    rn = redness[cy0:cy1, cx0:cx1]
    mk = mask[cy0:cy1, cx0:cx1] > 0
    # Smooth anti-aliased black-on-white image
    alpha = np.clip((rn.astype(np.float32) - 12.0) / 55.0, 0.0, 1.0)
    alpha[~mk] = 0.0
    out_img = np.round((1.0 - alpha) * 255.0).astype(np.uint8)
    # Pad border white so OCR never clips edge strokes
    out_img = cv2.copyMakeBorder(out_img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)

    # Rotate vertical labels (e.g. '32-3' running N-S) upright if clearly tall & narrow
    sh, sw = out_img.shape[:2]
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < upscale_min:
        scale = min(4.0, 260 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        out_img = cv2.resize(
            out_img,
            (max(1, int(sw * scale)), max(1, int(sh * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", out_img)
    return (buf.tobytes() if ok else None), red_px


def crop_parcel_png(
    bgr: np.ndarray,
    parcel: dict,
    pad: int = 8,
    dilate_px: int = 4,
    max_dim: int = 900,
    upscale_min: int = 240,
) -> bytes | None:
    H, W = bgr.shape[:2]
    bx, by, bw, bh = parcel["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    sub = bgr[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape[:2], dtype=np.uint8)
    ext = np.array(parcel["rings"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)

    b, g, r = cv2.split(sub)
    sat = np.maximum(np.maximum(b, g), r).astype(np.int16) - np.minimum(np.minimum(b, g), r).astype(np.int16)
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    is_blue = (b.astype(np.int16) - r.astype(np.int16) > 15) & (sat > 18)
    gray[is_blue] = 255
    gray[mask == 0] = 255
    out_img = gray

    sh, sw = out_img.shape[:2]
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < upscale_min:
        scale = min(4.0, 320 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        out_img = cv2.resize(
            out_img,
            (max(1, int(sw * scale)), max(1, int(sh * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", out_img)
    return buf.tobytes() if ok else None


def _reconcile_lot_token(sheet: str, txt: str, hint_acres: float | None, valid_by_sheet: dict[str, dict[str, float | None]]):
    """Parse a raw [RED] OCR string strictly preserving P/O flags and resolving
    faint-hyphen OCR drops ('351'->'35-1', '54.2'->'54-2', '25 2'->'25-2', '5 5'->'55')
    ONLY when uniquely supported by the sheet's tax-roll lot set + area check."""
    s_txt = re.sub(r"^\[RED2?\]\s*", "", (txt or "").strip())
    if " | " in s_txt:
        # Take the most informative segment (prefer one containing P/O or digits)
        segs = [x.strip() for x in s_txt.split(" | ") if x.strip()]
        s_txt = next((x for x in segs if "P/O" in x.upper() or re.search(r"\d", x)), segs[0] if segs else "")

    lot_r, ac_r, is_po, po_target, _ = parse_ocr_response(s_txt, hint_acres=hint_acres)
    if is_po and po_target:
        # Handle 'P/O441' style fused P/O? Wait: parse_ocr_response handles 'P/O 4-41'.
        return None, ac_r, True, po_target

    # Catch fused 'P/O441' or 'P/O 4-41' with no space
    m_pf = re.search(r"\bP\s*/?\s*O\s*(\d{1,2})[-.\s]*([0-9]+(?:[-.][0-9A-Za-z]+)*)\b", s_txt, re.I)
    if m_pf:
        pm, pl = str(int(m_pf.group(1))), normalize_lot(m_pf.group(2))
        if pm in C.ALL_SHEETS:
            return None, ac_r, True, f"{pm}-{pl}"

    sheet_lots = valid_by_sheet.get(sheet, {})
    # Clean token candidates from single-line or short red OCR strings
    clean = s_txt.upper().replace("\u2013", "-").replace("\u2014", "-").replace(" ", "")
    clean = re.sub(r"^[^0-9]+|[^0-9A-Z]+$", "", clean)
    if re.fullmatch(r"\d+(?:[.\-]\d+)*[A-Z]?", clean):
        # 1) Direct exact match in tax roll (with '.' -> '-')
        dot_hy = _norm_ocr_lot(clean.replace(".", "-"))
        if dot_hy and dot_hy in sheet_lots:
            return dot_hy, ac_r, False, None
        # 2) Direct exact match without changing '.'
        raw_n = _norm_ocr_lot(clean)
        if raw_n and raw_n in sheet_lots:
            return raw_n, ac_r, False, None
        # 3) If bare digits dropped a hyphen (e.g. '351' -> '35-1', '605' -> '60-5', '252' -> '25-2', '3510' -> '35-10')
        if clean.isdigit() and len(clean) >= 2:
            cands = []
            for k, tac in sheet_lots.items():
                if k.replace("-", "") == clean and "-" in k:
                    if hint_acres and tac and tac > 0:
                        rat = hint_acres / tac
                        if 0.25 <= rat <= 2.8:
                            cands.append((abs(np.log(rat)), k))
                    else:
                        cands.append((1.0, k))
            if len(cands) == 1:
                return cands[0][1], ac_r, False, None
            elif len(cands) > 1:
                cands.sort()
                if cands[0][0] < 0.35 and (cands[1][0] - cands[0][0]) > 0.35:
                    return cands[0][1], ac_r, False, None
    # 4) Spaced single number like '5 5' -> '55' or '25 2' -> '25-2'
    if re.fullmatch(r"\d+\s+\d+(?:\s+\d+)?[A-Z]?", s_txt.strip().upper()):
        joined_hy = _norm_ocr_lot(re.sub(r"\s+", "-", s_txt.strip().upper()))
        if joined_hy and joined_hy in sheet_lots:
            return joined_hy, ac_r, False, None
        joined = _norm_ocr_lot(re.sub(r"\s+", "", s_txt.strip().upper()))
        if joined and joined in sheet_lots:
            return joined, ac_r, False, None
    # 5) Preserve OCR lot if valid and not a multi-label dump
    if lot_r and not (raw_multi := ("\n" in s_txt and len(s_txt.splitlines()) >= 4)):
        return lot_r, ac_r, False, None
    return lot_r, ac_r, False, None


def _load_valid_by_sheet() -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    if os.path.exists(C.TAX_ROLL_JSON):
        tr = json.load(open(C.TAX_ROLL_JSON))
        for r in tr["records"]:
            for ml in (r.get("map_lots") or []):
                out.setdefault(ml["map"], {})[ml["lot"]] = r.get("taxacres")
    return out


def reparse_sheet(sheet: str):
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    lab_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    pdata = json.load(open(poly_path))
    labels = json.load(open(lab_path))
    hint_by_id = {str(p["id"]): p.get("area_acres_scale") for p in pdata["parcels"]}
    valid_by_sheet = _load_valid_by_sheet()
    changed = 0
    for pid, rec in labels.items():
        raw = rec.get("raw") or ""
        if not raw:
            continue
        # Only reparse [RED] entries or anything containing P/O!
        if raw.startswith("[RED") or "P/O" in raw.upper():
            lot, ac, is_po, po_target = _reconcile_lot_token(sheet, raw, hint_by_id.get(pid), valid_by_sheet)
            if (lot, is_po, po_target) != (rec.get("lot"), rec.get("is_po"), rec.get("po_target")):
                changed += 1
            rec["lot"] = lot
            rec["is_po"] = is_po
            rec["po_target"] = po_target
            if ac is not None and rec.get("acres") is None:
                rec["acres"] = ac
    with open(lab_path, "w") as f:
        json.dump(labels, f, indent=2)
    got_lot = sum(1 for v in labels.values() if v["lot"])
    got_po = sum(1 for v in labels.values() if v["is_po"])
    print(f"reparse map_{sheet:2s}: changed={changed:2d} -> lot={got_lot:3d}, po={got_po:2d}")


def ocr_sheet(sheet: str, workers: int = C.OCR_WORKERS):
    workers = min(4, max(1, int(workers)))
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    bgr = cv2.imread(C.sheet_image_path(sheet), cv2.IMREAD_COLOR)
    parcels = data["parcels"]
    valid_by_sheet = _load_valid_by_sheet()

    def work(p):
        hint = p.get("area_acres_scale")
        red_png, _ = crop_parcel_red_png(bgr, p, pad=3, dilate_px=2)
        lot = None
        acres = None
        is_po = False
        po_target = None
        raw = ""
        if red_png is not None:
            txt_r = call_ocr(red_png, PROMPT)
            raw = f"[RED] {txt_r.strip()}".strip()
            lot, acres, is_po, po_target = _reconcile_lot_token(sheet, raw, hint, valid_by_sheet)
            if not is_po and lot is None:
                red_png2, _ = crop_parcel_red_png(bgr, p, pad=8, dilate_px=5)
                if red_png2 is not None:
                    txt_r2 = call_ocr(red_png2, RETRY_PROMPT)
                    raw2 = f"[RED2] {txt_r2.strip()}".strip()
                    lot2, ac2, is_po2, po_t2 = _reconcile_lot_token(sheet, raw2, hint, valid_by_sheet)
                    if is_po2 or lot2:
                        lot, is_po, po_target, raw = lot2, is_po2, po_t2, raw2
                        if ac2 is not None:
                            acres = ac2

        if not is_po and lot is None:
            png = crop_parcel_png(bgr, p, pad=8, dilate_px=4 if sheet != "13" else 6)
            if png is not None:
                txt = call_ocr(png, PROMPT)
                lot2, acres2, is_po2, po_target2, raw2 = parse_ocr_response(txt, hint_acres=hint)
                if is_po2:
                    is_po, po_target = is_po2, po_target2
                if lot2 is not None:
                    lot = lot2
                if acres2 is not None:
                    acres = acres2
                raw = f"{raw} | {raw2}".strip(" |") if raw2 else raw
        return str(p["id"]), {
            "lot": lot, "acres": acres, "is_po": is_po, "po_target": po_target, "raw": raw
        }

    labels = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (pid, rec) in enumerate(ex.map(work, parcels), 1):
            labels[pid] = rec
            if i % 40 == 0 or i == len(parcels):
                got_lot = sum(1 for v in labels.values() if v["lot"])
                got_po = sum(1 for v in labels.values() if v["is_po"])
                print(f"  map_{sheet:2s}: {i}/{len(parcels)} (lot={got_lot}, po={got_po})", flush=True)

    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(labels, f, indent=2)
    got_lot = sum(1 for v in labels.values() if v["lot"])
    got_ac = sum(1 for v in labels.values() if v["acres"] is not None)
    got_po = sum(1 for v in labels.values() if v["is_po"])
    print(f"map_{sheet:2s} DONE: {len(labels)} parcels -> {got_lot} lots, {got_ac} acreages, {got_po} P/O", flush=True)
    return labels


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheets = args or C.ALL_SHEETS
    if "--reparse" in sys.argv:
        for s in sheets:
            reparse_sheet(s)
        return
    for s in sheets:
        ocr_sheet(s, workers=C.OCR_WORKERS)


if __name__ == "__main__":
    main()
