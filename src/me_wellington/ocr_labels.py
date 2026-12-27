"""Stage 4: OCR parcel lot labels on all 13 Wellington, ME tax-map sheets using local glm-ocr
(capped at <= 4 workers, SHA1 cached, zero-example 'Text Recognition:' prompt).

Outputs:
  * data/wellington/work/ocr_cache.json
  * data/wellington/work/map_<s>.labeled.json
  * qa/wellington/labeled/map_<s>.png
"""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import urllib.request

import cv2
import numpy as np

import config as C


CACHE_LOCK = threading.Lock()


def load_cache() -> dict:
    if os.path.exists(C.OCR_CACHE_JSON):
        try:
            with open(C.OCR_CACHE_JSON) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache: dict) -> None:
    tmp = C.OCR_CACHE_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, C.OCR_CACHE_JSON)


def call_glm_ocr(png_bytes: bytes, cache: dict) -> str:
    key = hashlib.sha1(png_bytes).hexdigest()
    with CACHE_LOCK:
        if key in cache:
            return cache[key]
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = json.dumps({
        "model": C.OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 64,
    }).encode("utf-8")
    req = urllib.request.Request(
        C.OCR_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    txt = ""
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            txt = (data["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        txt = f""
        print(f"  [ocr err] {e}", flush=True)
    with CACHE_LOCK:
        cache[key] = txt
    return txt


def parse_lot_label(raw: str, valid_lots_on_sheet: set[str]) -> tuple[str | None, str]:
    """Extract normalized lot label like '14-1', '3-2-1', '28-10' from OCR text."""
    if not raw:
        return None, "empty"
    t = raw.upper().replace("–", "-").replace("—", "-").replace("_", "-").replace(" ", "")
    # Reject obvious acreage or footage dimensions
    # Check candidate tokens from original split
    tokens = re.findall(r"\d+(?:-\d+)*[A-Z]?", raw.upper().replace("–", "-").replace("—", "-").replace(" - ", "-").replace("- ", "-").replace(" -", "-"))
    if not tokens:
        return None, "no_digits"
    # Filter out obvious dimension strings containing ' or " or ac immediately after
    good = []
    for m in re.finditer(r"(?<![.\d])(\d{1,3}(?:-\d{1,3}){0,3})(?![.\d])", raw.replace("–", "-").replace("—", "-").replace(" - ", "-")):
        cand = m.group(1)
        after = raw[m.end() : m.end() + 4].lower()
        if "'" in after[:2] or '"' in after[:2] or "ac" in after[:3]:
            continue
        # Normalize leading zeros per segment
        parts = [str(int(p)) for p in cand.split("-")]
        norm = "-".join(parts)
        good.append(norm)
    if not good:
        # Try loose match (allowing single token)
        return None, "filtered_dim"
    # Prefer exact match on this sheet's tax roll
    for g in good:
        if g in valid_lots_on_sheet:
            return g, "roll_match"
    # Otherwise pick the token with the most hyphens (e.g., '28-10' over '28') and fewest >99 digits
    best = sorted(good, key=lambda s: (-(s.count("-")), 0 if all(int(p) <= 70 for p in s.split("-")) else 1, len(s)))[0]
    if all(int(p) <= 99 for p in best.split("-")):
        return best, "unmatched"
    return None, "out_of_range"


def extract_label_crop(gray: np.ndarray, poly: dict, sheet: str) -> bytes | None:
    """Create a crisp padded PNG crop of the floating lot label inside poly."""
    H, W = gray.shape
    x, y, bw, bh = poly["bbox_px"]
    px0, py0 = max(0, x - 6), max(0, y - 6)
    px1, py1 = min(W, x + bw + 6), min(H, y + bh + 6)
    if px1 <= px0 or py1 <= py0:
        return None

    # Only mask out LARGE interior parcel cutouts (> 40,000 px^2), never small digit-loop holes!
    mask = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
    ext = np.array(poly["rings"][0], dtype=np.int32) - np.array([px0, py0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        ha = cv2.contourArea(np.array(hr, dtype=np.int32))
        if ha > 40000:
            cv2.fillPoly(mask, [np.array(hr, dtype=np.int32) - np.array([px0, py0])], 0)

    er = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if er.sum() > 200:
        mask = er
    # Distance from polygon boundary: lot numbers sit deep inside; edge dimensions sit on the edge!
    dt_edge = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)

    sub = gray[py0:py1, px0:px1]
    ink = ((sub < 128) & (mask > 0)).astype(np.uint8)
    if ink.sum() < 12:
        return None

    n, lbl, stats, cents = cv2.connectedComponentsWithStats(ink, 8)
    kind = C.SHEETS[sheet]["kind"]
    max_glyph = 160 if kind == "village" else 105
    min_area = 18
    keep_mask = np.zeros(n, dtype=bool)
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if a >= min_area and max(cw, ch) <= max_glyph and min(cw, ch) <= max_glyph:
            if max(cw, ch) > 55 and min(cw, ch) <= 4:
                continue
            keep_mask[i] = True
    if not keep_mask.any():
        return None
    clean_ink = keep_mask[lbl].astype(np.uint8)

    # Group digits/hyphens of a lot label (keep tighter vertically so stacked road words don't merge)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (34 if kind == "rural" else 48, 8 if kind == "rural" else 12))
    cl = cv2.morphologyEx(clean_ink, cv2.MORPH_CLOSE, k)
    nc, lc, sc, cc = cv2.connectedComponentsWithStats(cl, 8)

    pos_x = poly["pos_px"][0] - px0
    pos_y = poly["pos_px"][1] - py0
    diag = max(100.0, np.hypot(bw, bh))
    dt_max = max(1.0, float(dt_edge.max()))

    cands = []
    for i in range(1, nc):
        bx = int(sc[i, cv2.CC_STAT_LEFT])
        by = int(sc[i, cv2.CC_STAT_TOP])
        cw = int(sc[i, cv2.CC_STAT_WIDTH])
        ch = int(sc[i, cv2.CC_STAT_HEIGHT])
        sub_ink = int(clean_ink[by : by + ch, bx : bx + cw].sum())
        if sub_ink < 35 or cw > 380 or ch > 160 or ch < 16:
            continue
        cx_i, cy_i = int(round(cc[i][0])), int(round(cc[i][1]))
        cx_i = max(0, min(dt_edge.shape[1] - 1, cx_i))
        cy_i = max(0, min(dt_edge.shape[0] - 1, cy_i))
        # Normalized distance from edge (0=on edge like footage ticks, 1=deep interior like lot numbers!)
        edge_frac = float(dt_edge[cy_i, cx_i]) / dt_max
        d_pos = np.hypot(cx_i - pos_x, cy_i - pos_y) / diag
        # SLF rural lot numbers are ~28-40 px tall and thick; footage dims are ~15-22 px tall and hugging edge!
        score = ch * 1.3 + edge_frac * 55.0 + min(sub_ink, 1400) * 0.02 - d_pos * 25.0
        if cw > 240 and ch < 35:
            score -= 30.0
        if ch < 24 and kind == "rural":
            score -= 20.0
        cands.append((score, bx, by, cw, ch, sub_ink))

    if not cands:
        # Fallback: crop entire clean_ink bbox if small
        ys, xs = np.where(clean_ink > 0)
        if len(xs) == 0:
            return None
        bx, by = int(xs.min()), int(ys.min())
        cw, ch = int(xs.max() - bx + 1), int(ys.max() - by + 1)
    else:
        cands.sort(reverse=True)
        _, bx, by, cw, ch, _ = cands[0]

    pad = 16
    cx0, cy0 = max(0, bx - pad), max(0, by - pad)
    cx1, cy1 = min(clean_ink.shape[1], bx + cw + pad), min(clean_ink.shape[0], by + ch + pad)
    crop = np.where(clean_ink[cy0:cy1, cx0:cx1] > 0, 0, 255).astype(np.uint8)
    # Also draw raw gray inside that small bbox? Clean masked binary is super crisp for glm-ocr!
    # Scale up small crops for crisp OCR
    ch2, cw2 = crop.shape
    if max(ch2, cw2) < 220:
        f = 220.0 / max(ch2, cw2)
        crop = cv2.resize(crop, (max(1, int(cw2 * f)), max(1, int(ch2 * f))), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", crop)
    return buf.tobytes() if ok else None


def ocr_sheet(sheet: str, roll_lots_by_map: dict[str, set[str]], cache: dict) -> dict:
    pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    gray = cv2.imread(os.path.join(C.WORK_DIR, f"map_{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    valid_lots = roll_lots_by_map.get(sheet, set())
    polys = pdata["parcels"]

    crops = []
    for p in polys:
        b = extract_label_crop(gray, p, sheet)
        crops.append(b)

    def _run(item):
        idx, png = item
        if png is None:
            return idx, ""
        return idx, call_glm_ocr(png, cache)

    raw_texts = [""] * len(polys)
    with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
        for idx, txt in ex.map(_run, enumerate(crops)):
            raw_texts[idx] = txt

    labeled = []
    n_match = n_unm = n_none = 0
    for p, raw in zip(polys, raw_texts):
        lbl, status = parse_lot_label(raw, valid_lots)
        if status == "roll_match":
            n_match += 1
        elif lbl is not None:
            n_unm += 1
        else:
            n_none += 1
        labeled.append({
            **p,
            "ocr_raw": raw,
            "lot_label": lbl,
            "ocr_status": status,
        })

    out = {
        **{k: v for k, v in pdata.items() if k != "parcels"},
        "n_roll_match": n_match,
        "n_unmatched_label": n_unm,
        "n_no_label": n_none,
        "parcels": labeled,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.labeled.json"), "w") as f:
        json.dump(out, f)

    # Save QA labeled overlay
    x0, y0, x1, y1 = pdata["neatline_px"]
    face = gray[y0:y1, x0:x1]
    prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
    ov = prev.copy()
    for p in labeled:
        col = (100, 210, 100) if p["ocr_status"] == "roll_match" else (100, 190, 255) if p["lot_label"] else (200, 200, 200)
        pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
        cv2.fillPoly(ov, [pts], col)
        for hr in p["rings"][1:]:
            cv2.fillPoly(ov, [np.array(hr, np.int32) - np.array([x0, y0])], (255, 255, 255))
    prev = cv2.addWeighted(ov, 0.35, prev, 0.65, 0)
    for p in labeled:
        pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
        cv2.polylines(prev, [pts], True, (0, 90, 0), 2)
        px = int(p["pos_px"][0] - x0)
        py = int(p["pos_px"][1] - y0)
        txt = f"{p['id']}:{p['lot_label'] or '?'}"
        cv2.putText(prev, txt, (px - 30, py), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 0, 200), 3, cv2.LINE_AA)
    H, W = face.shape
    sc = 1800 / max(H, W)
    prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
    d = os.path.join(C.QA_DIR, "labeled")
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, f"map_{sheet}.png"), prev)

    print(
        f"OCR map_{sheet:>2s}: {len(polys):3d} polys | match={n_match:3d}  unm={n_unm:2d}  none={n_none:2d}",
        flush=True,
    )
    return out


def main() -> None:
    C.ensure_dirs()
    roll = json.load(open(C.TAX_ROLL_JSON))
    roll_lots_by_map: dict[str, set[str]] = {}
    for r in roll["records"]:
        roll_lots_by_map.setdefault(r["map"], set()).add(r["lot"])
        # Also allow parent lot (e.g. '1-1' when roll only has '1-1-99')
        if r.get("parent_key"):
            mp, lot = r["parent_key"].split("-", 1)
            roll_lots_by_map.setdefault(mp, set()).add(lot)

    cache = load_cache()
    sheets = sys.argv[1:] or sorted(C.SHEETS, key=lambda k: int(k))
    for s in sheets:
        ocr_sheet(s, roll_lots_by_map, cache)
        save_cache(cache)


if __name__ == "__main__":
    main()
