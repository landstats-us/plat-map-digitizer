"""OCR lot numbers (including cross-sheet P/O M-L) from every candidate parcel basin using local glm-ocr.

Improvements over naive full-bbox OCR:
  * Crops from the NATIVE 300-DPI raster (map_XX_full.png) by scaling 150-DPI coords 2x.
  * Clusters ink strictly inside each polygon with a horizontal text-grouping dilation kernel
    so a single label inside a giant rural lot is NEVER downscaled by stray ink across the lot!
  * Uses light erosion only on large polygons, falling back to 0-erosion on tiny lots so thin
    digits never disappear.
  * Prefers explicit 'P/O M-L' / 'PART OF MAP M LOT L' detections across multiple clusters.
  * Strictly capped at <= 4 concurrent workers (C.OCR_WORKERS = 4).

Saves data/athens/work/map_XX.ocr.json.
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

STOP_WORDS = {
    "RD", "ROAD", "ST", "STREET", "LN", "LANE", "AVE", "AVENUE", "RT", "ROUTE", "RIVER",
    "BROOK", "STREAM", "LAKE", "POND", "WESSERUNSETT", "BLACK", "HIGGINS", "CORSON",
    "TUTTLE", "JOAQUIN", "PAINE", "LANGLEY", "GREAT", "MOOSE", "WENTWORTH", "TUCKER",
    "ATHENS", "SOLON", "CORNVILLE", "HARTLAND", "HARMONY", "BRIGHTON", "PLT", "PLANTATION",
    "WELLINGTON", "SOMERSET", "COUNTY", "TOWN", "LOT", "CEMETERY", "SCHOOL", "CHURCH",
    "CENTRAL", "MAINE", "POWER", "COMPANY", "CMP", "CO", "ROW", "R/W", "OFF", "MAP",
    "MATCH", "LINE", "SCALE", "FEET", "INCH", "TAYLOR", "HALL", "FARM", "EATON", "CORNER",
    "CHAPMAN", "RIDGE", "FOX", "HILL", "ACADEMY", "MAIN", "SOUTH", "NORTH", "EAST", "WEST",
    "HOLE", "WALL", "VALLEY", "LORD", "GILMAN", "CAMPBELL", "LEAVITT", "BACK", "DORE",
    "VERNAL", "HUFF", "STICKNEY", "BARKER", "FRENCH", "APPLE", "FLOYD", "BEACH", "SHORE",
    "COMMON", "AREA", "EASEMENT", "BRANCH", "PART", "OF", "NO", "BY",
    "KLONDIKE", "BEECHWOOD", "JONES", "SMITH", "MUNN", "FLATS", "FLAT",
}


def _clean_text(s: str) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'").replace("\u2032", "'")
    return s.strip()


def _norm_segs(lot_raw: str) -> str:
    parts = []
    for p in re.split(r"[-.]", lot_raw.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def normalize_lot_label(raw: str, default_map: str, expected_lots: set[str] | None = None) -> tuple[str | None, str | None, bool]:
    """Parse OCR text -> (target_map, normalized_lot, is_po)."""
    txt = _clean_text(raw)
    if not txt:
        return None, None, False
    if re.search(r"\b(square|pentagon|triangle|rectangle|trapezoid|polygon|blank|empty|arrow|line)\b", txt, re.I) and not re.search(r"\d", txt):
        return None, None, False

    m_pm = re.search(r"PART\s+OF\s+MAP\s+(\d{1,2})\s+LOT\s+([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_pm:
        tgt_map = str(int(m_pm.group(1)))
        lot_raw = m_pm.group(2).upper().strip("-")
        if 1 <= int(tgt_map) <= 17 and lot_raw:
            return tgt_map, _norm_segs(lot_raw), True

    m_po = re.search(r"P\s*/?\s*[O0D]\.?\s*(\d{1,2})\s*[-–—\s]\s*([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_po:
        tgt_map = str(int(m_po.group(1)))
        lot_raw = m_po.group(2).upper().strip("-")
        if 1 <= int(tgt_map) <= 17 and lot_raw:
            return tgt_map, _norm_segs(lot_raw), True

    # Handle OCR reading "27 A" or "16 A" or "4 A" as two tokens
    txt = re.sub(r"\b(\d{1,3})\s+([A-Z])\b", r"\1\2", txt)

    candidates = []
    for line in txt.splitlines():
        ls = line.strip()
        if not ls:
            continue
        ls_nodim = re.sub(r"\d+(?:\.\d+)?\s*['`′\"]\s*[±+-]*", " ", ls)
        for tok in re.split(r"[\s,;]+", ls_nodim):
            t = tok.strip("()[].,:;'\"+-").upper()
            if not t or t in STOP_WORDS:
                continue
            if not any(ch.isdigit() for ch in t):
                continue
            if re.match(r"^\d+\.\d+$", t):
                continue
            if re.match(r"^\d+$", t) and int(t) > 150:
                continue
            if re.match(r"^\d{1,3}[A-Z]?(?:-[A-Z0-9]+)*$", t):
                candidates.append(_norm_segs(t))

    if not candidates:
        return None, None, False

    exp = expected_lots or set()

    def _score(t: str):
        in_exp = 1 if t in exp else 0
        has_dash = 1 if "-" in t else 0
        has_alpha = 1 if re.search(r"[A-Z]", t) else 0
        is_round_ft = 1 if (re.match(r"^\d+$", t) and int(t) >= 50 and int(t) % 25 == 0 and t not in exp) else 0
        return (in_exp, has_dash, has_alpha, -is_round_ft, -len(t))

    candidates.sort(key=_score, reverse=True)
    return default_map, candidates[0], False


def call_glm_ocr(crop_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", crop_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 48,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except Exception:
        return ""


def _prep_crop(crop: np.ndarray, max_dim: int = 512) -> np.ndarray:
    h, w = crop.shape
    if max(h, w) < 120:
        sc = min(4.0, 180.0 / max(h, w, 1))
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
    elif max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    crop = cv2.copyMakeBorder(crop, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def extract_label_crops(full_gray: np.ndarray, poly: dict, scale_up: float = 2.0) -> list[np.ndarray]:
    """Return up to 3 tight cropped images of text-like ink clusters inside the polygon."""
    H, W = full_gray.shape
    bx0, by0, bx1, by1 = [int(round(v * scale_up)) for v in poly["bbox"]]
    pad = 8
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(W, bx1 + pad), min(H, by1 + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return []

    sub = full_gray[y0:y1, x0:x1]
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array([[int(round(px * scale_up)) - x0, int(round(py * scale_up)) - y0] for px, py in poly["rings"][0]], dtype=np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        hp = np.array([[int(round(px * scale_up)) - x0, int(round(py * scale_up)) - y0] for px, py in hr], dtype=np.int32)
        cv2.fillPoly(mask, [hp], 0)

    area_full = poly["area_px"] * scale_up * scale_up
    if area_full > 100000:
        m_er = cv2.erode(mask, np.ones((7, 7), np.uint8), iterations=1)
    elif area_full > 15000:
        m_er = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    else:
        m_er = mask

    ink = ((sub < 200) & (m_er > 0)).astype(np.uint8)
    dark_px = int(ink.sum())
    if dark_px < 12 and m_er is not mask:
        # Fallback: try 1-px erosion for thin lots
        m_er = cv2.erode(mask, np.ones((2, 2), np.uint8), iterations=1) if area_full > 6000 else mask
        ink = ((sub < 200) & (m_er > 0)).astype(np.uint8)
        dark_px = int(ink.sum())
    if dark_px < 12:
        return []

    # Group characters/digits into text-label clusters with horizontal dilation (38x14 px @ 300 DPI)
    masked = np.full_like(sub, 255)
    masked[m_er > 0] = sub[m_er > 0]
    dil = cv2.dilate(ink, np.ones((14, 38), np.uint8), iterations=1)
    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(dil)
    rcx, rcy = poly["rep_pt"][0] * scale_up - x0, poly["rep_pt"][1] * scale_up - y0

    cands = []
    for i in range(1, n_cc):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx_i, cy_i = float(cents[i][0]), float(cents[i][1])
        # Actual ink pixels inside cluster bbox
        rx0 = max(0, int(stats[i, cv2.CC_STAT_LEFT]))
        ry0 = max(0, int(stats[i, cv2.CC_STAT_TOP]))
        rx1 = min(ink.shape[1], rx0 + cw)
        ry1 = min(ink.shape[0], ry0 + ch)
        sub_ink = int(ink[ry0:ry1, rx0:rx1].sum())
        if sub_ink < 18:
            continue
        # Reject huge stray lines / borders (> 450 px wide or > 200 px tall)
        if cw > 450 or ch > 220:
            # Wait: trim directly around tight ink if cluster is mostly empty
            if cw > 600 or ch > 320:
                continue
        dist_c = float(np.hypot(cx_i - rcx, cy_i - rcy))
        # Prefer text-sized boxes (height ~ 25..100 px, width ~ 30..350 px) close to center
        aspect_ok = 0 if (ch <= 110 and cw >= 20) else 1
        cands.append((aspect_ok, -min(sub_ink, 600), dist_c, rx0, ry0, rx1, ry1))

    if not cands:
        return []
    # Sort: text-sized first, reasonable ink density, closest to representative point
    cands.sort(key=lambda t: (t[0], t[2] + t[1] * 0.2))
    crops = []
    for _, _, _, rx0, ry0, rx1, ry1 in cands[:3]:
        # Re-trim tightly to ink inside this cluster box
        blk = masked[ry0:ry1, rx0:rx1]
        ys, xs = np.where(blk < 200)
        if len(xs) < 12:
            continue
        ix0, iy0 = max(0, int(xs.min()) - 14), max(0, int(ys.min()) - 14)
        ix1, iy1 = min(blk.shape[1], int(xs.max()) + 15), min(blk.shape[0], int(ys.max()) + 15)
        crops.append(_prep_crop(blk[iy0:iy1, ix0:ix1], max_dim=512))
    return crops


def ocr_sheet(map_id: str, workers: int = C.OCR_WORKERS) -> dict:
    raw_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.expected_roll.json")
    exp_lots = set(json.load(open(exp_path))["lots"].keys()) if os.path.exists(exp_path) else set()
    data = json.load(open(raw_path))
    full_gray = cv2.imread(C.sheet_full_path(map_id), cv2.IMREAD_GRAYSCALE)
    if full_gray is None:
        raise FileNotFoundError(C.sheet_full_path(map_id))
    scale_up = 1.0 / C.WORK_DOWNSCALE
    kept = [p for p in data["polys"] if not p["drop"]]

    jobs = []
    for p in kept:
        crops = extract_label_crops(full_gray, p, scale_up=scale_up)
        for ci, crop in enumerate(crops):
            jobs.append((p["id"], ci, crop))

    raw_by_pid: dict[int, list[tuple[int, str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
        futs = {ex.submit(call_glm_ocr, crop): (pid, ci) for pid, ci, crop in jobs}
        for fut in concurrent.futures.as_completed(futs):
            pid, ci = futs[fut]
            raw_by_pid.setdefault(pid, []).append((ci, fut.result()))

    results = {}
    for pid, items in raw_by_pid.items():
        items.sort(key=lambda t: t[0])
        best = None
        best_rank = (-1, -1, -1, -1)
        all_raw = []
        for ci, raw in items:
            all_raw.append(raw.strip())
            tgt_map, lot, is_po = normalize_lot_label(raw, map_id, expected_lots=exp_lots)
            if lot:
                in_roll = 1 if (tgt_map == map_id and lot in exp_lots) else 0
                rank = (1 if is_po else 0, in_roll, 1 if "-" in lot else 0, -ci)
                if rank > best_rank:
                    best_rank = rank
                    best = (raw.strip(), tgt_map, lot, is_po)
        if best:
            results[str(pid)] = {
                "raw": " | ".join(r for r in all_raw if r),
                "target_map": best[1],
                "lot": best[2],
                "is_po": best[3],
            }
        else:
            results[str(pid)] = {
                "raw": " | ".join(r for r in all_raw if r),
                "target_map": None,
                "lot": None,
                "is_po": False,
            }

    out_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.ocr.json")
    with open(out_path, "w") as f:
        json.dump({"map": map_id, "results": results}, f, indent=2)

    n_lbl = sum(1 for v in results.values() if v["lot"])
    n_hit = sum(1 for v in results.values() if v["lot"] and v["target_map"] == map_id and v["lot"] in exp_lots)
    n_po = sum(1 for v in results.values() if v["is_po"])
    print(f"OCR Map {int(map_id):2d}: kept={len(kept):3d} crops={len(jobs):3d} labeled={n_lbl:3d} in_roll={n_hit:3d}/{len(exp_lots):3d} po={n_po:2d}", flush=True)
    return {"map": map_id, "kept": len(kept), "labeled": n_lbl, "in_roll": n_hit, "po": n_po}


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    for m in targets:
        ocr_sheet(m, workers=min(C.OCR_WORKERS, 4))


if __name__ == "__main__":
    main()
