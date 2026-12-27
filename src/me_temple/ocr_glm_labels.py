"""Run local glm-ocr (<= 3 concurrent workers) on masked per-parcel crops from the
pristine sheet rasters to extract lot IDs + printed acreages for ALL 13 Temple sheets
(R1..R9 + U1, U2, U4, U6), with persistent caching in data/temple/work/glm_ocr_cache.json.

Each crop masks everything outside the original watershed basin to pure white so
neighbouring lot numbers and street dimensions rarely leak in. Skips empty/near-blank
slivers and caches every 25 parcels.
"""
from __future__ import annotations
import base64
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.request
import cv2
import numpy as np
import config as C

OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
MAX_WORKERS = 3
CACHE_PATH = os.path.join(C.WORK_DIR, "glm_ocr_cache.json")

_AC_RE = re.compile(r"(\d{1,4}(?:\.\d+)?)\s*A\s*C\.?", re.I)
_DIM_RE = re.compile(r"\d[\d,]*\.?\d*\s*['’\"′]")
_COLON_NUM_RE = re.compile(r"\d+:\d+")
_HALLUCINATION_RE = re.compile(r"(the life of|too blurry|low-resolution|markdown|self-discovery|journey of|cannot (?:read|accurately)|i'm sorry)", re.I)
_LOT_TOKEN_RE = re.compile(r"^[0-9]{1,3}(?:[\-\.][0-9A-Za-z]{1,2})?[A-Za-z]{0,2}$")
_STOP_WORDS = {
    "AC", "AC.", "RD", "RD.", "ST", "ST.", "AVE", "NO", "TOTAL", "OF", "TG",
    "MAP", "LOT", "TAX", "SCALE", "TEMPLE", "MAINE", "WILTON", "AVON", "WELD",
    "STRONG", "FARMINGTON", "POND", "BROOK", "STREAM", "ROAD", "STREET",
    "MAGNETIC", "N", "U", "R", "U1", "U2", "U4", "U6", "R1", "R2", "R3", "R4",
    "R5", "R6", "R7", "R8", "R9", "ROW", "CEM", "CEMETERY",
}


def _load_cama_by_sheet() -> dict[str, dict[str, dict]]:
    by_sheet: dict[str, dict[str, dict]] = {}
    p = os.path.join(C.REF_DIR, "jeo_cama_cards.jsonl")
    if not os.path.exists(p):
        return by_sheet
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        key = r["key"]
        parts = key.split("-")
        if len(parts) < 3:
            continue
        sh = f"{parts[0]}{int(parts[1])}"
        by_sheet.setdefault(sh, {})[key] = r
    return by_sheet


def _canon_key(sheet: str, tok: str) -> list[str]:
    """Generate candidate CAMA keys for a raw OCR lot token on `sheet`."""
    kind = sheet[0]
    snum = int(sheet[1:])
    t = tok.strip().upper().replace(" ", "")
    t = t.rstrip(".,;:()[]")
    if not t or t in _STOP_WORDS:
        return []
    # Fix common OCR confusions inside lot numbers: leading O->0, l/I->1 when followed by digit
    t = re.sub(r"^([1-9][0-9]*)([0])([A-Z])$", r"\1\2\3", t)
    m = re.match(r"^(\d{1,3})([A-Z])(\d)?$", t)
    cands = []
    if m:
        num = int(m.group(1))
        let = m.group(2)
        sub = m.group(3)
        cands.append(f"{kind}-{snum:02d}-{num:03d}-{let}")
        if sub:
            cands.append(f"{kind}-{snum:02d}-{num:03d}-{let}-{sub}")
            cands.append(f"{kind}-{snum:02d}-{num:03d}-{let}{sub}")
        cands.append(f"{kind}-{snum:02d}-{num:03d}-{let}1" if sub == "I" else "")
    m2 = re.match(r"^(\d{1,3})[\-\.](\d{1,2}[A-Z]?)$", t)
    if m2:
        num = int(m2.group(1))
        sub = m2.group(2)
        cands.append(f"{kind}-{snum:02d}-{num:03d}-{sub}")
        if sub.isdigit():
            cands.append(f"{kind}-{snum:02d}-{num:03d}-{int(sub):02d}")
    m3 = re.match(r"^(\d{1,3})$", t)
    if m3:
        num = int(m3.group(1))
        if 1 <= num <= 120:
            cands.append(f"{kind}-{snum:02d}-{num:03d}")
    return [c for c in cands if c]


def parse_ocr_text(sheet: str, text: str, valid_keys: dict[str, dict]) -> tuple[str | None, float | None, list[str]]:
    """Extract (best_cama_key_or_raw_lot, printed_acreage, all_matched_cama_keys)."""
    if not text or _HALLUCINATION_RE.search(text):
        return None, None, []
    # Check for acreage (ignore "Total of ... = N AC" line for per-lot acreage!)
    ac_vals = []
    for line in text.splitlines():
        if "total" in line.lower() and "=" in line:
            continue
        for m in _AC_RE.finditer(line):
            v = float(m.group(1))
            if 0.05 <= v <= 3000:
                ac_vals.append(v)
    ac = ac_vals[0] if ac_vals else None

    # Gather lot token candidates
    matched = []
    raw_lots = []
    kind = sheet[0]
    snum = int(sheet[1:])
    self_ref_re = re.compile(rf"\b{kind}\s*0?{snum}\s*[-]\s*(\d{{1,3}}(?:[A-Z]\d?)?)\b", re.I)
    for line in text.splitlines():
        ln = line.strip()
        if not ln:
            continue
        if "total" in ln.lower() and "=" in ln:
            # Extract ONLY explicit self-sheet references (e.g. "U1-13" on U1, "R2-2" on R2)
            for sm in self_ref_re.finditer(ln):
                for ck in _canon_key(sheet, sm.group(1)):
                    if ck in valid_keys and ck not in matched:
                        matched.append(ck)
                        break
            continue
        # Remove inline AC mentions, colon ratios/dims (e.g. 12:8'), and quoted frontage dimensions
        cleaned = _AC_RE.sub(" ", ln)
        cleaned = _COLON_NUM_RE.sub(" ", cleaned)
        cleaned = _DIM_RE.sub(" ", cleaned)
        for tok in re.split(r"[\s,;:/]+", cleaned):
            tok_u = tok.strip().upper().rstrip(".")
            if not tok_u or tok_u in _STOP_WORDS:
                continue
            if not _LOT_TOKEN_RE.match(tok_u):
                continue
            cands = _canon_key(sheet, tok_u)
            hit = False
            for ck in cands:
                if ck in valid_keys and ck not in matched:
                    matched.append(ck)
                    hit = True
                    break
            if not hit and re.match(r"^(?:[1-9]|[1-9]\d|1[0-2]\d)(?:[A-Z]\d?)?$", tok_u):
                if tok_u not in raw_lots:
                    raw_lots.append(tok_u)
    if matched:
        return matched[0], ac, matched
    if raw_lots:
        return raw_lots[0], ac, []
    return None, ac, []


def _make_crop(gray: np.ndarray, p: dict, pad: int = 8) -> tuple[bytes | None, float]:
    H, W = gray.shape
    pts = np.asarray(p["rings"][0], np.int32)
    x0 = max(0, int(pts[:, 0].min()) - pad)
    y0 = max(0, int(pts[:, 1].min()) - pad)
    x1 = min(W, int(pts[:, 0].max()) + pad)
    y1 = min(H, int(pts[:, 1].max()) + pad)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None, 0.0
    crop = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape, np.uint8)
    ext = pts - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 1)
    for hr in p["rings"][1:]:
        hp = np.asarray(hr, np.int32) - np.array([x0, y0])
        cv2.fillPoly(mask, [hp], 0)
    # Keep slight interior margin so labels touching edges remain readable
    ink_frac = float(((crop < 150) & (mask == 1)).sum()) / max(1, int(mask.sum()))
    crop[mask == 0] = 255
    if ink_frac < 0.0004 and int(mask.sum()) < 2500:
        return None, ink_frac
    maxd = max(crop.shape)
    if maxd > 960:
        sc = 960.0 / maxd
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    elif maxd < 200:
        sc = min(3.0, 220.0 / max(1, maxd))
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return None, ink_frac
    return buf.tobytes(), ink_frac


def _call_glm(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = json.dumps({
        "model": OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Text Recognition:"},
            ],
        }],
        "max_tokens": 160,
        "temperature": 0.0,
    }).encode("utf-8")
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                OCR_URL, data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"glm-ocr failed after 3 attempts: {last_err}")


def main():
    feats = [json.loads(l) for l in open(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")) if l.strip()]
    targets = []
    seen = set()
    for f in feats:
        pr = f["properties"]
        s = pr["map"]
        rid = pr.get("raw_id")
        if rid is None or rid < 0:
            continue
        k = f"{s}:{rid}"
        if k in seen:
            continue
        seen.add(k)
        targets.append((s, int(rid), pr.get("area_acres_geom", 0.0)))

    cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}
    todo = [t for t in targets if f"{t[0]}:{t[1]}" not in cache]
    print(f"glm-ocr targets: {len(targets)} unique basins, {len(cache)} cached, {len(todo)} to OCR (workers={MAX_WORKERS})", flush=True)

    # Load rasters + polys.json only for sheets with remaining work
    todo_sheets = sorted({t[0] for t in todo})
    rasters = {}
    polys_by_key = {}
    for s in todo_sheets:
        rasters[s] = cv2.imread(C.raster_path(s), cv2.IMREAD_GRAYSCALE)
        m = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
        for p in m["parcels"]:
            polys_by_key[(s, int(p["id"]))] = p

    # Pre-encode crops (fast, keeps worker threads pure HTTP)
    jobs = []
    skipped_blank = 0
    for s, rid, ac in todo:
        p = polys_by_key.get((s, rid))
        if p is None:
            cache[f"{s}:{rid}"] = {"text": "", "skipped": "missing_poly"}
            continue
        png, ink_frac = _make_crop(rasters[s], p)
        if png is None:
            cache[f"{s}:{rid}"] = {"text": "", "skipped": "blank", "ink_frac": round(ink_frac, 5)}
            skipped_blank += 1
        else:
            jobs.append((s, rid, png, ink_frac))
    del rasters  # free RAM
    print(f"  prepared {len(jobs)} crops, skipped {skipped_blank} blank slivers", flush=True)

    if jobs:
        lock = threading.Lock()
        t0 = time.time()
        n_err = 0

        def _worker(job):
            s, rid, png, ink_frac = job
            txt = _call_glm(png)
            return s, rid, txt, ink_frac

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(_worker, j): j for j in jobs}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                j = futs[fut]
                k = f"{j[0]}:{j[1]}"
                try:
                    s, rid, txt, ink_frac = fut.result()
                    with lock:
                        cache[k] = {"text": txt, "ink_frac": round(ink_frac, 5)}
                except Exception as e:
                    with lock:
                        n_err += 1
                        print(f"  ERR {k}: {e}", flush=True)
                if i % 50 == 0 or i == len(jobs):
                    with lock:
                        json.dump(cache, open(CACHE_PATH, "w"))
                    dt = time.time() - t0
                    print(f"  progress {i}/{len(jobs)} ({i/max(0.1,dt):.1f}/s, err={n_err})", flush=True)

    json.dump(cache, open(CACHE_PATH, "w"))

    # Parse all cached texts against 2026 CAMA keys
    cama_by_sheet = _load_cama_by_sheet()
    n_nonempty = 0
    n_cama_hit = 0
    n_ac_hit = 0
    for s, rid, ac in targets:
        rec = cache.get(f"{s}:{rid}", {})
        txt = rec.get("text", "")
        if txt:
            n_nonempty += 1
        lot, pac, hits = parse_ocr_text(s, txt, cama_by_sheet.get(s, {}))
        if hits:
            n_cama_hit += 1
        if pac is not None:
            n_ac_hit += 1
    print(f"Summary: {len(targets)} basins, {n_nonempty} nonempty OCR, {n_cama_hit} matched valid CAMA key, {n_ac_hit} with printed acreage", flush=True)


if __name__ == "__main__":
    main()
