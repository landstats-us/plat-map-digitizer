"""Stage 3: OCR lot numbers and printed acreages from each digitized Lagrange parcel
using local glm-ocr (http://localhost:8000/v1/chat/completions, capped at <= 4 workers).

Crucial Lagrange optimizations:
  * Crops are extracted from the UPRIGHT ROTATED image using rings_rot/bbox_rot so
    M2, M4 (rot 90 CCW) and M6 (rot 90 CW) are read right-side-up.
  * Parses printed 'Map/Lot/Section' tags (including missing/misread leading map digit),
    handwritten lot IDs ('34-1', '49-13-9', '2-1-1'), 'P.O. MAP X LOT Y' tags,
    well-known tract names (Webber Tract, Gardner Land Co, Arcadian Holdings, State of Maine),
    and unique owner-name + acreage matches against the 2026 Commitment Book oracle.
  * Strongly weights polygon/printed acreage agreement so interior lot tables (e.g.
    '1/13 Acres: 0.5' inside 1,007 ac State of Maine) never steal a giant parcel's label.
  * Modes:
      default        -> OCR any missing sheets and save map_<sheet>.labels.json
      --reparse      -> fast re-parse of existing raw OCR strings (0 GPU calls)
      --retry-ink    -> re-OCR unmatched/garbage ('---', '___', empty) parcels >= 0.3 ac
                        using tight ink-cluster crops inside the polygon (<= 4 workers)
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
import vectorize as V
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, normalize_ocr_lot

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
MAX_WORKERS = 4  # Strictly capped <= 4
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read every number, lot code (like 34-1 or 3/49/014), owner name, and acreage shown. Output plain text only."

_SLASH_FULL_RE = re.compile(r"\b([1-7])\s*/\s*(\d{1,3}[A-Z]?)(?:\s*/\s*([0-9A-Z&\-]+))?", re.I)
_SLASH_NOMAP_RE = re.compile(r"(?:^|[\s\n])/\s*(\d{1,3}[A-Z]?)\s*/\s*([0-9A-Z&\-]+)", re.I)
_PO_RE = re.compile(r"\bP\.?\s*O\.?\s*(?:MAP\s*)?([1-7])[\s\-]+(?:LOT\s*)?(\d+(?:[\-/][0-9A-Z]+)*)", re.I)
_ACRES_BEFORE_RE = re.compile(r"ACRES?\s*[:.]?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\b", re.I)
_ACRES_AFTER_RE = re.compile(r"(?<![A-Za-z0-9./])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′\"±]+")
_LOT_TOKEN_RE = re.compile(r"^\d{1,3}(?:-\d{1,3})*[A-Z]?$", re.I)
_LOT_FIND_RE = re.compile(r"\b\d{1,3}(?:-\d{1,3})*[A-Z]?\b", re.I)
_STOP_LINE_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|RIVER|BROOK|STREAM|POND|"
    r"CEMETERY|RAILROAD|COMPANY|TIMBER|TIMBERLAND|HOLDINGS|TRACT|WEBBER|WOODMAN|"
    r"DIAMOND|BRADFORD|ORNEVILLE|MEDFORD|HOWLAND|EDINBURG|ARGYLE|ALTON|TOWN|STATE|"
    r"MAINE|BUREAU|PUBLIC|LANDS|DEED|BOOK|PAGE|CHURCH|SCHOOL|MILL|BENNOCH|LAKEVILLE|"
    r"SHORES|ELECTRIC|POWER|LAGRANGE|LAGRANCE|PENOBSCOT|ASSESSMENT|SCALE|DATE|LLC|INC|CORP)\b",
    re.I,
)
_GARBAGE_RE = re.compile(
    r"^[\s\-_=`*#:.]+$|markdown|line drawing|simple line|human figure|square|rectangle|pentagon|triangle|polygon|downarrow|arrow",
    re.I,
)


def _clean_markup(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(
        r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}",
        lambda m: f"{m.group(1)}/{m.group(2)}" if m.group(1) is not None else "",
        s,
    )
    s = re.sub(r"\$?\\textcircled\{([^}]*)\}\$?", r" \1 ", s)
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("—", "-").replace("–", "-")
    return s.strip()


def _parse_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return None


def _is_garbage_ocr(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    stripped = re.sub(r"```(?:markdown)?|```", "", s).strip()
    if not stripped:
        return True
    if _GARBAGE_RE.search(stripped) and not re.search(r"\d", stripped):
        return True
    return False


def _load_roll_meta():
    tax_roll = json.load(open(TAX_ROLL_JSON))
    valid_keys = set()
    roll_ac: dict[str, float] = {}
    roll_by_map: dict[str, list[dict]] = {m: [] for m in C.ALL_SHEETS}
    seen_key = set()
    for r in tax_roll["records"]:
        ck = r.get("canonical_key")
        if not ck:
            continue
        valid_keys.add(ck)
        if r.get("taxacres") and (ck not in roll_ac or r["taxacres"] > roll_ac[ck]):
            roll_ac[ck] = float(r["taxacres"])
        if ck not in seen_key and r.get("map") in roll_by_map:
            seen_key.add(ck)
            roll_by_map[r["map"]].append(r)
    return valid_keys, roll_ac, roll_by_map


def _owner_tokens(name: str) -> set[str]:
    clean = re.sub(r"[^a-z\s]", " ", (name or "").lower())
    drop = {
        "inc", "llc", "corp", "co", "the", "and", "of", "jr", "sr", "ii", "iii", "iv",
        "po", "box", "road", "rd", "me", "lagrange", "enfield", "milo", "bradford",
        "trust", "heirs", "estate", "living", "family", "property", "company", "dept",
        "holdings", "land", "timber", "timberland", "acres", "maine", "state", "town",
        "north", "south", "east", "west", "park", "street", "lane", "drive",
    }
    return {t for t in clean.split() if len(t) >= 4 and t not in drop}


def _extract_candidates(
    text: str,
    sheet: str,
    hint_acres: float | None,
    valid_keys: set[str],
    roll_ac: dict[str, float],
    roll_by_map: dict[str, list[dict]],
):
    raw = (text or "").strip()
    if not raw or _is_garbage_ocr(raw):
        return sheet, None, None

    cleaned = _clean_markup(raw)
    cl_lo = cleaned.lower()

    # Ignore pure title-block stamps accidentally caught inside huge U-shaped polygons
    # unless real parcel info is also present.
    if ("town of lagrance" in cl_lo or "town of lagrange" in cl_lo) and "penobscot" in cl_lo:
        if not _SLASH_FULL_RE.search(cleaned) and not re.search(r"\bacres?\b", cl_lo):
            return sheet, None, None

    # Special unambiguous tract keywords verified directly on tax maps & 2026 commitment book
    if hint_acres and hint_acres >= 200:
        if sheet == "2" and ("webber tract" in cl_lo or "mccrillis" in cl_lo or "mcgrille" in cl_lo) and "2-1-H&M" in valid_keys:
            return "2", "1-H&M", 3489.0
        if sheet in ("2", "4") and ("gandner" in cl_lo or "gardner" in cl_lo) and "2-1-B&J" in valid_keys:
            return "2", "1-B&J", 2266.0
        if sheet in ("2", "4") and ("arcadian" in cl_lo or "arcobian" in cl_lo or re.search(r"\b2-1-1\b", cleaned)) and "2-1-1" in valid_keys:
            return "2", "1-1", 1335.0
        if "state of maine" in cl_lo:
            if sheet == "1" and hint_acres >= 500 and "1-90" in valid_keys:
                return "1", "90", 965.0
            if sheet == "3" and 120 <= hint_acres <= 350 and "3-93" in valid_keys:
                return "3", "93", 214.0
        if "woodman tract" in cl_lo and sheet == "3" and "3-117" in valid_keys:
            return "3", "117", 1213.0

    # Extract printed acreages
    ac_cands = []
    for m in _ACRES_BEFORE_RE.finditer(cleaned):
        v = _parse_float(m.group(1))
        if v and 0 < v < 10000:
            ac_cands.append(v)
    for m in _ACRES_AFTER_RE.finditer(cleaned):
        v = _parse_float(m.group(1))
        if v and 0 < v < 10000:
            ac_cands.append(v)
    acres = None
    if ac_cands:
        if hint_acres and hint_acres > 0:
            acres = min(ac_cands, key=lambda a: abs(np.log(max(1e-6, a / hint_acres))))
        else:
            acres = ac_cands[0]

    # Collect (target_map, lot_str, base_prio, source)
    cands = []

    def add_cand(ms: str, lot_s: str, prio: int, src: str):
        norm = normalize_ocr_lot(lot_s)
        if not norm:
            return
        ck = canonical_map_lot(ms, norm)
        if not ck:
            return
        cands.append((ms, norm, prio, src, ck))

    # 1. Explicit "P.O. MAP X LOT Y" (high confidence cross-sheet tag!)
    for m in _PO_RE.finditer(cleaned):
        ms, ls = m.group(1), m.group(2)
        ck = canonical_map_lot(ms, ls)
        if ck in valid_keys:
            add_cand(ms, ls, 0, "po")

    # 2. Explicit "Map/Lot/Section" slash codes (plus retry replacing misread map digit with sheet)
    for m in _SLASH_FULL_RE.finditer(cleaned):
        ms, ls, sec = m.group(1), m.group(2), m.group(3)
        if sec and re.fullmatch(r"\d{4}", sec):
            continue
        lot_full = f"{ls}-{sec}" if sec else ls
        # Special Map 6/7 combined parcel format: "6/9/007-027" -> "6-9-7-27"
        ck = canonical_map_lot(ms, lot_full)
        if ck in valid_keys:
            add_cand(ms, lot_full, 0 if ms == sheet else 1, "slash")
        else:
            ck_alt = canonical_map_lot(sheet, lot_full)
            if ck_alt in valid_keys:
                add_cand(sheet, lot_full, 1, "slash_fixmap")
            elif ms == sheet:
                add_cand(ms, lot_full, 3, "slash_unroll")

    # 3. Missing leading map digit: "/115/010", "/ 8/013"
    for m in _SLASH_NOMAP_RE.finditer(cleaned):
        ls, sec = m.group(1), m.group(2)
        lot_full = f"{ls}-{sec}"
        ck = canonical_map_lot(sheet, lot_full)
        if ck in valid_keys:
            add_cand(sheet, lot_full, 1, "slash_nomap")

    # 4. Also catch dashed cross-sheet or misread prefix like "2-115-018" on Map 3
    for m in re.finditer(r"\b([1-7])-(\d{1,3})-(\d{1,3}[A-Z]?)\b", cleaned, re.I):
        ms, ls, sec = m.group(1), m.group(2), m.group(3)
        lot_full = f"{ls}-{sec}"
        if canonical_map_lot(ms, lot_full) in valid_keys:
            add_cand(ms, lot_full, 1, "dash_ml")
        elif canonical_map_lot(sheet, lot_full) in valid_keys:
            add_cand(sheet, lot_full, 1, "dash_fixmap")

    # 4b. Stacked multi-line lot codes ('49\n13-9' -> '49-13-9', '103\n2-2' -> '103-2-2',
    #     '49-\n33-1' -> '49-33-1', '103\n6' -> '103-6') AND dot-separated lot codes
    #     ('49.22' -> '49-22', '27.3' -> '27-3', '29.2' -> '29-2', '9.2' -> '9-2')!
    raw_lines = [
        re.sub(r"['′±\s]+", "", _DIM_RE.sub("", _ACRES_BEFORE_RE.sub("", _ACRES_AFTER_RE.sub("", ln)))).strip(".")
        for ln in cleaned.splitlines()
        if ln.strip() and not _STOP_LINE_RE.search(ln) and "/" not in ln
    ]
    raw_lines = [ln for ln in raw_lines if ln]
    for a, b in zip(raw_lines, raw_lines[1:]):
        if re.fullmatch(r"\d{1,3}-?", a) and re.fullmatch(r"-?\d{1,3}(?:-\d{1,3})*[A-Z]?", b, re.I):
            joined = f"{a.rstrip('-')}-{b.lstrip('-')}"
            ck = canonical_map_lot(sheet, joined)
            if ck in valid_keys:
                add_cand(sheet, joined, 0, "stacked")
    for m in re.finditer(r"\b(\d{1,3})\.(\d{1,2}[A-Z]?)\b", cleaned, re.I):
        # Skip decimal acreages (only accept if not next to 'ac'/'acres' and matches valid tax-roll lot!)
        end_ctx = cleaned[m.end():m.end() + 8]
        start_ctx = cleaned[max(0, m.start() - 8):m.start()]
        if re.search(r"ac|ft|'", end_ctx, re.I) or re.search(r"acres?", start_ctx, re.I):
            continue
        joined = f"{m.group(1)}-{m.group(2)}"
        ck = canonical_map_lot(sheet, joined)
        if ck in valid_keys:
            add_cand(sheet, joined, 1, "dot_lot")

    # 5. Handwritten / bold lot tokens (STRIP slash codes first so '6' in '6/2/'
    #    and '7' in '7/14/' NEVER get misread as bare lots 6-6 or 7-7!)
    has_slash = bool(_SLASH_FULL_RE.search(cleaned))
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls or _STOP_LINE_RE.search(ls):
            continue
        ls = _SLASH_FULL_RE.sub(" ", ls)
        ls = _SLASH_NOMAP_RE.sub(" ", ls)
        ls = _PO_RE.sub(" ", ls)
        ls = _DIM_RE.sub(" ", ls)
        ls = _ACRES_BEFORE_RE.sub(" ", ls)
        ls = _ACRES_AFTER_RE.sub(" ", ls)
        ls = re.sub(r"Acres?\s*[:.]?|Agree\s*[:.]?|Areas?\s*[:.]?", " ", ls, flags=re.I)
        ls = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", ls)
        ls = re.sub(r"['′±/]", " ", ls).strip()
        if not ls:
            continue
        compact = re.sub(r"\s+", "", ls)
        if _LOT_TOKEN_RE.fullmatch(compact):
            norm = normalize_ocr_lot(compact)
            if norm:
                if has_slash and norm == sheet:
                    continue
                if acres is not None and norm.isdigit() and abs(float(norm) - acres) < 0.01:
                    continue
                if norm.isdigit() and int(norm) > 200 and canonical_map_lot(sheet, norm) not in valid_keys:
                    continue
                ck = canonical_map_lot(sheet, norm)
                add_cand(sheet, norm, 1 if ck in valid_keys else 3, "line")
        else:
            for tok in _LOT_FIND_RE.findall(ls):
                norm = normalize_ocr_lot(tok)
                if not norm:
                    continue
                if has_slash and norm == sheet:
                    continue
                if acres is not None and norm.isdigit() and abs(float(norm) - acres) < 0.01:
                    continue
                # Skip trailing bare digits that are just fragments of larger hyphenated tags
                ck = canonical_map_lot(sheet, norm)
                if ck in valid_keys:
                    add_cand(sheet, norm, 2 if "-" in norm else 3, "tok")

    # 6. Unique owner-name + acreage match inside the same map (rescues owner-only crops!)
    ocr_toks = _owner_tokens(cleaned)
    if len(ocr_toks) >= 2 and hint_acres and hint_acres >= 0.5:
        best_ow = []
        for rec in roll_by_map.get(sheet, []):
            rtoks = _owner_tokens(rec["owner"])
            if not rtoks:
                continue
            ov = len(ocr_toks & rtoks)
            if ov >= 2:
                rac = rec.get("taxacres") or 0.0
                if rac > 0:
                    err = abs(np.log(hint_acres / rac))
                    if err <= 0.65:
                        best_ow.append((err, -ov, rec))
        if best_ow:
            best_ow.sort(key=lambda x: (x[0], x[1]))
            if len(best_ow) == 1 or best_ow[0][0] + 0.25 < best_ow[1][0]:
                rec = best_ow[0][2]
                add_cand(rec["map"], rec["lot"], 1, "owner")

    if not cands:
        return sheet, None, acres

    # Score strictly using polygon acreage vs roll acreage so tiny side-table tags
    # ('1/13 Acres: 0.5') NEVER steal giant tracts (1,007 ac State of Maine)!
    def score_cand(c):
        ms, lot_s, prio, src, ck = c
        in_roll = 0 if ck in valid_keys else 1
        same_sheet = 0 if ms == sheet else 1
        # Use polygon scale area as ground-truth sanity check!
        poly_err = 1.5
        if ck in roll_ac and roll_ac[ck] > 0 and hint_acres and hint_acres > 0:
            poly_err = min(6.0, abs(np.log(hint_acres / roll_ac[ck])))
        # Hard guard: if poly_err > 1.8 (>6x off) and polygon is big (>=10 ac), penalize severely!
        bad_size = 1 if (in_roll == 0 and hint_acres and hint_acres >= 10.0 and poly_err > 1.5) else 0
        # Prefer explicit slash/po/stacked matches strictly over owner/bare-tok fallbacks
        spec = -0.22 * lot_s.count("-")
        if src in ("po", "slash", "slash_nomap", "stacked"):
            src_tier = 0
        elif src in ("slash_fixmap", "dash_ml", "dash_fixmap", "dot_lot", "line"):
            src_tier = 1
        elif src == "owner":
            src_tier = 2
        else:
            src_tier = 3
        return (in_roll, bad_size, src_tier, round(poly_err, 2) + spec + 0.1 * prio, same_sheet)

    cands.sort(key=score_cand)
    best_m, best_l, _, _, best_ck = cands[0]
    # Refuse absurdly mismatched giant-parcel steals (e.g. 0.5 ac table tag on a 1000 ac lot)
    if best_ck in valid_keys and best_ck in roll_ac and roll_ac[best_ck] > 0 and hint_acres and hint_acres >= 15.0:
        if abs(np.log(hint_acres / roll_ac[best_ck])) > 2.0:
            return sheet, None, acres
    return best_m, best_l, acres


def call_ocr(png_bytes: bytes, prompt: str = PROMPT, timeout: int = 60) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    body = json.dumps({
        "model": OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 140,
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


def crop_parcel_rot_png(
    gray_rot: np.ndarray,
    parcel: dict,
    pad: int = 12,
    dilate_px: int = 8,
    max_dim: int = 1024,
    tight_ink: bool = False,
) -> bytes | None:
    H, W = gray_rot.shape[:2]
    bx, by, bw, bh = parcel["bbox_rot"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return None
    sub = gray_rot[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape[:2], dtype=np.uint8)
    ext = np.array(parcel["rings_rot"][0], np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in parcel["rings_rot"][1:]:
        cv2.fillPoly(mask, [np.array(hr, np.int32) - np.array([x0, y0])], 0)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)
    sub[mask == 0] = 255

    if tight_ink:
        # Erode mask inward to ignore polygon border ink, then crop tightly around interior label ink!
        inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        ink = (sub < 180) & (inner > 0)
        ys, xs = np.where(ink)
        if len(xs) >= 15:
            ix0, ix1 = max(0, int(xs.min()) - 40), min(sub.shape[1], int(xs.max()) + 40)
            iy0, iy1 = max(0, int(ys.min()) - 40), min(sub.shape[0], int(ys.max()) + 40)
            if (ix1 - ix0) >= 24 and (iy1 - iy0) >= 24:
                sub = sub[iy0:iy1, ix0:ix1]

    sh, sw = sub.shape[:2]
    scale = 1.0
    if max(sh, sw) > max_dim:
        scale = max_dim / max(sh, sw)
    elif max(sh, sw) < 260:
        scale = min(3.5, 360 / max(1, max(sh, sw)))
    if abs(scale - 1.0) > 0.05:
        sub = cv2.resize(
            sub,
            (max(1, int(sw * scale)), max(1, int(sh * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", sub)
    return buf.tobytes() if ok else None


def reparse_sheet(sheet: str, valid_keys, roll_ac, roll_by_map):
    polys = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))["parcels"]
    poly_by_id = {str(p["id"]): p for p in polys}
    lbl_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    labels = json.load(open(lbl_path))
    n_hit = 0
    for pid, rec in labels.items():
        hint = poly_by_id[pid]["area_acres_scale"] if pid in poly_by_id else None
        tm, lot, ac = _extract_candidates(rec.get("raw", ""), sheet, hint, valid_keys, roll_ac, roll_by_map)
        rec["map"] = tm
        rec["lot"] = lot
        if ac is not None:
            rec["acres"] = ac
        if lot and canonical_map_lot(tm, lot) in valid_keys:
            n_hit += 1
    with open(lbl_path, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"map_{sheet} REPARSE: {len(labels)} parcels -> {n_hit} exact roll hits", flush=True)


def retry_ink_sheet(sheet: str, valid_keys, roll_ac, roll_by_map, workers: int = MAX_WORKERS):
    workers = max(1, min(MAX_WORKERS, workers))
    polys = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))["parcels"]
    lbl_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    labels = json.load(open(lbl_path))
    targets = []
    for p in polys:
        pid = str(p["id"])
        rec = labels.get(pid, {})
        ck = canonical_map_lot(rec.get("map", sheet), rec.get("lot")) if rec.get("lot") else None
        in_roll = bool(ck and ck in valid_keys)
        if not in_roll and p["area_acres_scale"] >= 0.35 and (
            _is_garbage_ocr(rec.get("raw", "")) or not rec.get("lot")
        ):
            targets.append(p)
    if not targets:
        print(f"map_{sheet} RETRY-INK: 0 targets", flush=True)
        return
    gray_rot, *_ = V._load_rot_full(sheet)

    def work(p):
        hint = p["area_acres_scale"]
        png = crop_parcel_rot_png(gray_rot, p, pad=18, dilate_px=12, max_dim=1400, tight_ink=True)
        if png is None:
            return str(p["id"]), None
        txt = call_ocr(png, RETRY_PROMPT)
        tm, lot, ac = _extract_candidates(txt, sheet, hint, valid_keys, roll_ac, roll_by_map)
        return str(p["id"]), (tm, lot, ac, txt)

    gained = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pid, res in ex.map(work, targets):
            if res is None:
                continue
            tm, lot, ac, txt = res
            ck = canonical_map_lot(tm, lot) if lot else None
            if ck and ck in valid_keys:
                labels[pid] = {"map": tm, "lot": lot, "acres": ac, "raw": txt}
                gained += 1
            elif _is_garbage_ocr(labels.get(pid, {}).get("raw", "")) and not _is_garbage_ocr(txt):
                labels[pid] = {"map": tm, "lot": lot, "acres": ac, "raw": txt}
    with open(lbl_path, "w") as f:
        json.dump(labels, f, indent=2)
    tot_hit = sum(1 for v in labels.values() if v.get("lot") and canonical_map_lot(v.get("map", sheet), v.get("lot")) in valid_keys)
    print(f"map_{sheet} RETRY-INK: {len(targets)} tried -> +{gained} rescued (total exact={tot_hit})", flush=True)


def ocr_sheet(sheet: str, valid_keys, roll_ac, roll_by_map, workers: int = MAX_WORKERS):
    workers = max(1, min(MAX_WORKERS, workers))
    poly_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    data = json.load(open(poly_path))
    gray_rot, *_ = V._load_rot_full(sheet)
    parcels = data["parcels"]

    def work(p):
        hint = p.get("area_acres_scale")
        png = crop_parcel_rot_png(gray_rot, p, pad=12, dilate_px=8, max_dim=1024)
        if png is None:
            return str(p["id"]), {"map": sheet, "lot": None, "acres": None, "raw": ""}
        txt = call_ocr(png, PROMPT)
        tm, lot, acres = _extract_candidates(txt, sheet, hint, valid_keys, roll_ac, roll_by_map)
        ck = canonical_map_lot(tm, lot) if lot else None
        if not lot or ck not in valid_keys:
            png2 = crop_parcel_rot_png(gray_rot, p, pad=20, dilate_px=12, max_dim=1400, tight_ink=True)
            txt2 = call_ocr(png2 or png, RETRY_PROMPT)
            tm2, lot2, acres2 = _extract_candidates(txt2, sheet, hint, valid_keys, roll_ac, roll_by_map)
            ck2 = canonical_map_lot(tm2, lot2) if lot2 else None
            if (lot2 and ck2 in valid_keys) or (not lot and lot2):
                tm, lot = tm2, lot2
                txt = txt2
            if acres is None and acres2 is not None:
                acres = acres2
        return str(p["id"]), {"map": tm, "lot": lot, "acres": acres, "raw": txt}

    labels = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (pid, rec) in enumerate(ex.map(work, parcels), 1):
            labels[pid] = rec
            if i % 30 == 0 or i == len(parcels):
                got_lot = sum(1 for v in labels.values() if v["lot"])
                matched = sum(1 for v in labels.values() if v["lot"] and canonical_map_lot(v["map"], v["lot"]) in valid_keys)
                print(f"  map_{sheet}: {i}/{len(parcels)} (lot={got_lot}, in_roll={matched})", flush=True)

    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"map_{sheet} DONE: {len(labels)} parcels", flush=True)


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    sheets = [a for a in sys.argv[1:] if not a.startswith("--")] or C.ALL_SHEETS
    valid_keys, roll_ac, roll_by_map = _load_roll_meta()
    for s in sheets:
        if "--reparse" in flags:
            reparse_sheet(s, valid_keys, roll_ac, roll_by_map)
        elif "--retry-ink" in flags:
            retry_ink_sheet(s, valid_keys, roll_ac, roll_by_map, workers=MAX_WORKERS)
        else:
            ocr_sheet(s, valid_keys, roll_ac, roll_by_map, workers=MAX_WORKERS)


if __name__ == "__main__":
    main()
