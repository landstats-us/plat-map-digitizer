"""Stage 4: OCR lot numbers and printed acreages from each digitized Guilford parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions), strictly capped at <= 4 workers.

Output: data/guilford/work/map_<s>.labels.json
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

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read all text in the image line by line."

_ACRES_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*[-–]?\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:'|′|\^\s*\{\s*\\prime\s*\}|\^\s*\{\s*'\s*\})\s*[±+-]*")
_CIRCLED_RE = re.compile(r"\\textcircled\s*\{([^}]*)\}")
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|DR|DRIVE|CIR|CIRCLE|ROUTE|RT|RTE|WAY|"
    r"BROOK|STREAM|POND|RIVER|GUILFORD|ABBOT|PARKMAN|SANGERVILLE|DOVER|FOXCROFT|WILLIMANTIC|PISCATAQUIS|"
    r"DAVIS|BENNETT|SALMON|DUNHAM|MINNOW|MAXFIELD|ALDEN|APPLEBEE|WHARFF|GLASS|HILL|BLUFF|BACK|CARLTON|"
    r"WATER|ELM|OAK|BLAINE|HUDSON|MAIN|PLEASANT|WINTER|PROSPECT|SCHOOL|MAPLE|HIGH|SPRING|CAMPUS|"
    r"CENTRAL|MAINE|POWER|RAILROAD|FLOWAGE|FLOWARE|CEMETERY|CEM|ROW|R/?W|EASEMENT|MATCH|VOL|PG|SCALE|"
    r"SURVEYOR|PREPARED|REVISED|SEWALL|CAI|TECHNOLOGIES|LEGEND|PARCEL|TOWN|LINE|ADJACENT|CONVEYANCES|ASSESSMENT|"
    r"MARKDOWN|GRAPH|IMAGE|OUTLINE|BLANK|GEOGRAPHICAL|CONTAIN|FLUCTUATION|RECYCLED|COTTON|SHIRT|PRESERVE)\b",
    re.I,
)
_LOT_TOKEN_RE = re.compile(r"^(?:P/?O\s*)?(\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*)$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d+(?:[A-Z])?(?:-\d+(?:[A-Z])?)*\b", re.I)


def _clean_ocr_markup(text: str) -> str:
    s = html.unescape(text or "")
    s = _CIRCLED_RE.sub(lambda m: f"\n{m.group(1).strip()}\n", s)
    s = re.sub(r"\\mathrm\s*\{([^}]*)\}", lambda m: re.sub(r"\s+", "", m.group(1)), s)
    s = re.sub(r"\\pm", "±", s)
    s = re.sub(r"\^\s*\{\s*\\prime\s*\}|\^\s*\{\s*'\s*\}|\\prime", "'", s)
    s = re.sub(r"\$\$|\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) is not None else " ", s)
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    for base, start in ((0x2460, 1), (0x2474, 1), (0x2488, 1)):
        for i in range(20):
            s = s.replace(chr(base + i), str(start + i))
    s = s.replace("\u24ea", "0")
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
    t = t.strip(".-_,:;()[]")
    parts = []
    for seg in t.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    return "-".join(parts)


def parse_ocr_response(text: str, valid_lots: set[str] | None = None):
    raw_orig = (text or "").strip()
    if not raw_orig:
        return None, None, False, ""

    cleaned = _clean_ocr_markup(raw_orig)
    # Normalize common OCR confusions for P/O ('P/0', 'P10', 'P|O', 'P I O', 'P/O4-22')
    cleaned = re.sub(r"\bP\s*[/|1Il]\s*[0O]\s*(\d)", r"P/O \1", cleaned, flags=re.I)
    cleaned = re.sub(r"\bP10\s+(\d)", r"P/O \1", cleaned, flags=re.I)
    is_po = bool(re.search(r"\bP\s*/\s*O\b", cleaned, re.I))
    acres = None
    m_ac = _ACRES_NUM_RE.search(cleaned)
    if m_ac:
        acres = _parse_float(m_ac.group(1))

    if is_po:
        m_po = re.search(r"\bP\s*/\s*O\s*(\d+\s*-\s*\d+(?:\s*-\s*[0-9A-Z]+)?)", cleaned, re.I)
        if m_po:
            po_norm = _norm_lot(m_po.group(1))
            mp = po_norm.split("-")[0]
            if mp.isdigit() and 1 <= int(mp) <= 20:
                return f"P/O {po_norm}", acres, True, raw_orig

    good_lines = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls or _STOP_LINE_RE.search(ls):
            continue
        # Reject obvious footage/angle/percent dimension lines like 50', 50°, 50%, 50., 900°
        if re.fullmatch(r"[\d.,\s'′°%±+\-]+\s*['′°%±.]\s*", ls):
            continue
        ls = re.sub(r"\b\d+(?:\.\d+)?\s*(?:'|′|°|%|±)\s*", " ", ls)
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_NUM_RE.sub(" ", ls)
        ls = re.sub(r"\bP\s*/\s*O\b", " ", ls, flags=re.I)
        ls = re.sub(r"['′°%±()\[\]]", " ", ls).strip()
        if ls:
            good_lines.append(ls)

    candidates = []
    for ls in good_lines:
        compact = re.sub(r"\s*-\s*", "-", ls)
        compact = re.sub(r"\s+", "", compact)
        if _LOT_TOKEN_RE.fullmatch(compact):
            n = _norm_lot(compact)
            if re.fullmatch(r"\d+", n) and (int(n) == 0 or int(n) > 150):
                continue
            if not re.fullmatch(r"\d+\.\d+", n):
                candidates.append((3, n))
            continue
        for m in _LOT_FIND_RE.finditer(re.sub(r"\s*-\s*", "-", ls)):
            tok = m.group(0)
            if m.start() > 0 and ls[m.start() - 1] == ".":
                continue
            if m.end() < len(ls) and ls[m.end()] in (".", "'", "′", "°", "%"):
                continue
            n = _norm_lot(tok)
            if re.fullmatch(r"\d+", n) and (int(n) == 0 or int(n) > 150):
                continue
            candidates.append((2 if "-" in n else 1, n))

    if not candidates:
        return None, acres, is_po, raw_orig

    if valid_lots:
        in_roll = [c for c in candidates if c[1] in valid_lots]
        if in_roll:
            in_roll.sort(key=lambda c: (-c[0], -len(c[1])))
            return in_roll[0][1], acres, is_po, raw_orig

    candidates.sort(key=lambda c: (-c[0], -len(c[1])))
    return candidates[0][1], acres, is_po, raw_orig


def _call_glm_ocr(img_bgr_or_gray: np.ndarray, prompt: str = PROMPT, timeout: float = 25.0) -> str:
    ok, buf = cv2.imencode(".png", img_bgr_or_gray)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": 180,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
            return d["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""


def _crop_parcel(gray: np.ndarray, p: dict, pad_px: int = 16, max_side: int = 1024):
    H, W = gray.shape
    bx, by, bw, bh = p["bbox_px"]
    x0 = max(0, bx - pad_px)
    y0 = max(0, by - pad_px)
    x1 = min(W, bx + bw + pad_px)
    y1 = min(H, by + bh + pad_px)
    # Build polygon mask so neighbor lot labels are masked out to white!
    crop = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape, dtype=np.uint8)
    ext = np.array(p["rings"][0], dtype=np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in p["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, dtype=np.int32) - np.array([x0, y0])], 0)
    # Slight shrink? No, keep boundary edge clear; set strictly outside mask to white
    crop[mask == 0] = 255
    # Crop tighter to interior ink bounding box (or keep full if small)
    ink_ys, ink_xs = np.where((crop < 160) & (mask > 0))
    if len(ink_xs) >= 8:
        ix0, ix1 = max(0, int(ink_xs.min()) - 24), min(crop.shape[1], int(ink_xs.max()) + 24)
        iy0, iy1 = max(0, int(ink_ys.min()) - 24), min(crop.shape[0], int(ink_ys.max()) + 24)
        if ix1 - ix0 >= 40 and iy1 - iy0 >= 40:
            crop = crop[iy0:iy1, ix0:ix1]
    ch, cw = crop.shape
    if max(ch, cw) > max_side:
        sc = max_side / float(max(ch, cw))
        crop = cv2.resize(crop, (max(16, int(cw * sc)), max(16, int(ch * sc))), interpolation=cv2.INTER_AREA)
    elif max(ch, cw) < 180:
        sc = 220.0 / max(1, max(ch, cw))
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_CUBIC)
    return crop


def _valid_lots_for_sheet(sheet: str, roll: dict) -> set[str]:
    valid = set()
    for a in roll["accounts"]:
        if a.get("map") == sheet:
            for k in ("lot", "lot_full", "lot_base"):
                if a.get(k):
                    valid.add(str(a[k]).upper())
    return valid


def _native_label_crops(gray: np.ndarray, p: dict, pad_px: int = 10, win: int = 640):
    """For large polygons (>1024 px), extract up to 2 native 1:1 400-dpi crops around isolated
    interior text-sized ink clusters (where the small Sewall lot number actually lives!).
    """
    H, W = gray.shape
    bx, by, bw, bh = p["bbox_px"]
    x0, y0 = max(0, bx - pad_px), max(0, by - pad_px)
    x1, y1 = min(W, bx + bw + pad_px), min(H, by + bh + pad_px)
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(p["rings"][0], dtype=np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in p["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, dtype=np.int32) - np.array([x0, y0])], 0)
    # Erode mask slightly so boundary dimensions/ticks are excluded when finding interior label cluster!
    er = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    if er.sum() == 0:
        er = mask
    ink_in = ((sub < 160) & (er > 0)).astype(np.uint8)
    if ink_in.sum() < 20:
        return []
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(ink_in, 8)
    # Keep small character-sized blobs (exclude huge road/river/border fragments)
    pts = []
    for cid in range(1, n):
        a = stats[cid, cv2.CC_STAT_AREA]
        cw, ch = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
        if 15 <= a <= 2500 and 6 <= max(cw, ch) <= 130 and min(cw, ch) >= 2:
            pts.append((float(cents[cid][0]), float(cents[cid][1]), float(a)))
    if not pts:
        return []
    # Score clusters by nearby character count + proximity to distance-transform interior peak (pos_px)
    px0 = p["pos_px"][0] - x0
    py0 = p["pos_px"][1] - y0
    arr = np.array(pts)
    crops = []
    used = []
    for _ in range(2):
        best_sc = -1.0
        best_xy = None
        for cx_i, cy_i, _ in arr:
            if any(np.hypot(cx_i - ux, cy_i - uy) < win * 0.55 for ux, uy in used):
                continue
            d_other = np.hypot(arr[:, 0] - cx_i, arr[:, 1] - cy_i)
            nbrs = int((d_other < 130.0).sum())
            d_center = np.hypot(cx_i - px0, cy_i - py0)
            # Prefer compact 1-6 glyph clusters (lot number!) close to interior center
            if nbrs > 12:
                continue  # likely a long road name or dimension paragraph
            sc = nbrs * 1.0 - d_center / max(400.0, max(bw, bh)) * 1.5
            if nbrs >= 1 and sc > best_sc:
                best_sc = sc
                best_xy = (cx_i, cy_i)
        if best_xy is None:
            break
        used.append(best_xy)
        cx_i, cy_i = int(best_xy[0]), int(best_xy[1])
        hx = min(win // 2, max(180, min(bw, bh) // 2 + 40))
        cy0, cy1 = max(0, cy_i - hx), min(sub.shape[0], cy_i + hx)
        cx0, cx1 = max(0, cx_i - hx), min(sub.shape[1], cx_i + hx)
        c = sub[cy0:cy1, cx0:cx1].copy()
        cm = mask[cy0:cy1, cx0:cx1]
        c[cm == 0] = 255
        if (c < 160).sum() >= 15:
            crops.append(c)
    return crops


def ocr_sheet(sheet: str, roll: dict, cal: dict, max_workers: int = 4, retry_only: bool = False):
    polys_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    if not os.path.exists(polys_path):
        print(f"map_{sheet}: missing {polys_path}", flush=True)
        return
    pdata = json.load(open(polys_path))
    gray = cv2.imread(cal[sheet]["rect_path"], cv2.IMREAD_GRAYSCALE)
    valid = _valid_lots_for_sheet(sheet, roll)
    # Taxacres lookup per valid lot for sanity-checking retries
    tax_ac_map = {}
    for a in roll["accounts"]:
        if a.get("map") == sheet and a.get("acres"):
            for k in ("lot", "lot_full"):
                if a.get(k):
                    tax_ac_map.setdefault(str(a[k]).upper(), []).append(float(a["acres"]))
    parcels = pdata["parcels"]
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    existing = json.load(open(out_path)) if (retry_only and os.path.exists(out_path)) else {}

    def _needs_retry(p):
        rec = existing.get(str(p["id"]))
        if not rec:
            return True
        if rec.get("empty_ink"):
            return False
        lot = rec.get("lot")
        if not lot:
            return True
        if rec.get("is_po"):
            return False
        if lot not in valid:
            return True
        # Check wildly wrong area ratio (e.g. '50' dimension on a 0.06 ac camp lot!)
        tacs = tax_ac_map.get(lot)
        if tacs and p["area_acres_scale"] > 0:
            best_r = min(abs(np.log(max(1e-3, p["area_acres_scale"]) / max(1e-3, t))) for t in tacs if t > 0)
            if best_r > 1.2:  # > 3.3x off
                return True
        return False

    todo = [p for p in parcels if _needs_retry(p)] if retry_only else parcels
    if retry_only and not todo:
        print(f"map_{int(sheet):02d}: 0 retries needed", flush=True)
        return

    def worker(p):
        bw, bh = p["bbox_px"][2], p["bbox_px"][3]
        # For large polygons (>1000 px), try native 1:1 ink-cluster crops FIRST!
        native_crops = _native_label_crops(gray, p) if max(bw, bh) > 950 else []
        best = (None, None, False, "")
        raw_parts = []
        for nc in native_crops:
            r = _call_glm_ocr(nc, PROMPT)
            lot, ac, po, ro = parse_ocr_response(r, valid)
            if ro:
                raw_parts.append(ro)
            if lot and (po or lot in valid):
                best = (lot, ac, po, " | ".join(raw_parts))
                if not po:
                    # Check area plausibility if possible
                    tacs = tax_ac_map.get(lot)
                    if not tacs or min(abs(np.log(max(1e-3, p["area_acres_scale"]) / max(1e-3, t))) for t in tacs if t > 0) <= 1.2:
                        return str(p["id"]), {"lot": lot, "acres": ac, "is_po": po, "in_roll": True, "raw": best[3], "area_acres_scale": p["area_acres_scale"]}
                else:
                    return str(p["id"]), {"lot": lot, "acres": ac, "is_po": po, "in_roll": False, "raw": best[3], "area_acres_scale": p["area_acres_scale"]}
            if best[0] is None and lot is not None:
                best = (lot, ac, po, " | ".join(raw_parts))

        crop = _crop_parcel(gray, p)
        if (crop < 160).sum() < 15 and best[0] is None:
            return str(p["id"]), {"lot": None, "acres": None, "is_po": False, "raw": "", "empty_ink": True}
        raw = _call_glm_ocr(crop, PROMPT)
        lot, acres, is_po, raw_o = parse_ocr_response(raw, valid)
        if raw_o:
            raw_parts.append(raw_o)
        if lot and (is_po or lot in valid):
            best = (lot, acres if acres is not None else best[1], is_po, " || ".join(raw_parts))
        elif lot is None or (valid and not is_po and lot not in valid):
            raw2 = _call_glm_ocr(crop, RETRY_PROMPT)
            lot2, ac2, po2, raw_o2 = parse_ocr_response(raw2, valid)
            if raw_o2:
                raw_parts.append(raw_o2)
            if lot2 is not None and (po2 or lot2 in valid or best[0] is None):
                best = (lot2, ac2 if ac2 is not None else (acres if acres is not None else best[1]), po2, " || ".join(raw_parts))
            elif best[0] is None and lot is not None:
                best = (lot, acres, is_po, " || ".join(raw_parts))
        lot_f, ac_f, po_f, raw_f = best
        return str(p["id"]), {
            "lot": lot_f,
            "acres": ac_f,
            "is_po": po_f,
            "in_roll": bool(lot_f and not po_f and lot_f in valid),
            "raw": raw_f[:600],
            "area_acres_scale": p["area_acres_scale"],
        }

    out = dict(existing) if retry_only else {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max_workers)) as ex:
        for pid, rec in ex.map(worker, todo):
            # If retrying and old was already in_roll while new isn't, keep old unless old was invalid markup
            old = existing.get(pid)
            if retry_only and old and old.get("in_roll") and not rec.get("in_roll") and not rec.get("is_po"):
                # Still re-parse old raw with improved parser!
                l2, a2, p2, _ = parse_ocr_response(old.get("raw", ""), valid)
                old["lot"], old["acres"], old["is_po"] = l2, (a2 if a2 is not None else old.get("acres")), p2
                old["in_roll"] = bool(l2 and not p2 and l2 in valid)
                out[pid] = old
            else:
                out[pid] = rec

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    n_lot = sum(1 for r in out.values() if r.get("lot"))
    n_in = sum(1 for r in out.values() if r.get("in_roll"))
    n_po = sum(1 for r in out.values() if r.get("is_po"))
    print(
        f"map_{int(sheet):02d} (retried {len(todo):3d}/{len(parcels):3d}): {n_lot:3d} labeled, "
        f"{n_in:3d} in_roll (of {len(valid)} roll lots), {n_po:2d} P/O",
        flush=True,
    )


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    retry_only = "--retry" in sys.argv
    sheets = args or C.ALL_SHEETS
    roll = json.load(open(C.TAX_ROLL_JSON))
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    for s in sheets:
        ocr_sheet(s, roll, cal, max_workers=4, retry_only=retry_only)


if __name__ == "__main__":
    main()
