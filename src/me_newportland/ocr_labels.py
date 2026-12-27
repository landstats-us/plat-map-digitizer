"""OCR lot numbers (including cross-sheet P/O M-L) from every candidate parcel basin using local glm-ocr.

Crops each kept polygon from the native 1-bit 3400x2200 raster.
Strictly capped at <= 4 concurrent workers (C.OCR_WORKERS = 4).
Saves data/newportland/work/map_XX.ocr.json.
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
    "RD", "ROAD", "ST", "STREET", "LN", "LANE", "DR", "DRIVE", "AVE", "AVENUE", "RT", "ROUTE",
    "RIVER", "BROOK", "STREAM", "LAKE", "POND", "GILMAN", "CARRABASSETT", "LEMON", "COWAN",
    "MEADOW", "GOULD", "TAYLOR", "BLOODSUCKER", "PENNELL", "NEWELL", "CLARK", "GAMMON",
    "NEW", "PORTLAND", "KINGFIELD", "LEXINGTON", "EMBDEN", "ANSON", "VINEYARD", "FREEMAN",
    "SOMERSET", "COUNTY", "TOWN", "LOT", "CEMETERY", "CEM", "SCHOOL", "CHURCH", "CMP", "CO",
    "ROW", "R/W", "OFF", "MAP", "MATCH", "LINE", "SCALE", "FEET", "INCH", "LONG", "FALLS",
    "DAM", "COLE", "GEORGE", "BOG", "SHORE", "HANCOCK", "MILLAY", "HILL", "DEER", "FARM",
    "AIRPORT", "MIDDLE", "CHICK", "ATWOOD", "BENNETT", "SAFFORD", "KATIE", "CROTCH", "SOUTH",
    "NORTH", "EAST", "WEST", "CHURCH", "HUTCHINS", "WIRE", "BRIDGE", "SPRUCE", "COLLINS",
    "CEDAR", "SAMANTHA", "SAMANTHAS", "SANDS", "SANSON", "STONE", "WALL", "BOUNTY", "HUNTER",
    "MULLEN", "PART", "OF", "NO", "BY", "COMMON", "AREA", "EASEMENT", "POWER", "CENTRAL",
    "MAINE", "COMPANY", "WOODS", "GREAT", "FIELD", "MEADOWS", "LEDGE", "RIDGE", "AC", "ACRES",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "M14",
    "M15", "M16", "M17", "M18", "M19", "M20", "M21", "M22", "M23", "M24",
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
    if re.search(r"\b(square|pentagon|triangle|rectangle|trapezoid|polygon|blank|empty)\b", txt, re.I) and not re.search(r"\d", txt):
        return None, None, False

    m_pm = re.search(r"PART\s+OF\s+MAP\s+(\d{1,2})\s+LOT\s+([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_pm:
        tgt_map = str(int(m_pm.group(1)))
        lot_raw = m_pm.group(2).upper().strip("-")
        if 1 <= int(tgt_map) <= 24 and lot_raw:
            return tgt_map, _norm_segs(lot_raw), True

    m_po = re.search(r"P\s*/?\s*[O0]\.?\s*(\d{1,2})\s*[-–—]\s*([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_po:
        tgt_map = str(int(m_po.group(1)))
        lot_raw = m_po.group(2).upper().strip("-")
        if 1 <= int(tgt_map) <= 24 and lot_raw:
            return tgt_map, _norm_segs(lot_raw), True

    candidates = []
    for line in txt.splitlines():
        ls = line.strip()
        if not ls:
            continue
        # Remove deed/survey dimensions with apostrophe/quote marks (e.g. 412', 125.5', 1420'+/-)
        ls_nodim = re.sub(r"\d+(?:\.\d+)?\s*['`′\"`]+\s*[±+-]*", " ", ls)
        # Remove standalone acreage expressions
        ls_nodim = re.sub(r"\d+(?:\.\d+)?\s*(?:AC|ACRES)\.?\b", " ", ls_nodim, flags=re.I)
        # Remove explicit adjacent map markers like M12
        ls_nodim = re.sub(r"\bM\s*\d{1,2}\b", " ", ls_nodim, flags=re.I)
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


def crop_polygon_for_ocr(full_gray: np.ndarray, poly: dict, max_dim: int = 640) -> np.ndarray | None:
    H, W = full_gray.shape
    bx0, by0, bx1, by1 = [int(round(v)) for v in poly["bbox"]]
    pad = 8
    x0 = max(0, bx0 - pad)
    y0 = max(0, by0 - pad)
    x1 = min(W, bx1 + pad)
    y1 = min(H, by1 + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return None
    sub = full_gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array([[int(round(px)) - x0, int(round(py)) - y0] for px, py in poly["rings"][0]], dtype=np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        hp = np.array([[int(round(px)) - x0, int(round(py)) - y0] for px, py in hr], dtype=np.int32)
        cv2.fillPoly(mask, [hp], 0)

    area_full = poly["area_px"]
    if area_full > 40000:
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    elif area_full > 20000:
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)

    masked = np.full_like(sub, 255)
    masked[mask > 0] = sub[mask > 0]
    dark_px = int((masked < 128).sum())
    if dark_px < 5:
        return None

    ys, xs = np.where(masked < 128)
    ix0, iy0 = max(0, int(xs.min()) - 14), max(0, int(ys.min()) - 14)
    ix1, iy1 = min(masked.shape[1], int(xs.max()) + 15), min(masked.shape[0], int(ys.max()) + 15)
    crop = masked[iy0:iy1, ix0:ix1]
    h, w = crop.shape
    if max(h, w) < 120:
        sc = min(3.5, 180.0 / max(h, w, 1))
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
    elif max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    crop = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def ocr_sheet(map_id: str, workers: int = C.OCR_WORKERS) -> dict:
    raw_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.expected_roll.json")
    exp_lots = set(json.load(open(exp_path))["lots"].keys()) if os.path.exists(exp_path) else set()
    data = json.load(open(raw_path))
    full_gray = cv2.imread(C.sheet_full_path(map_id), cv2.IMREAD_GRAYSCALE)
    if full_gray is None:
        raise FileNotFoundError(C.sheet_full_path(map_id))
    kept = [p for p in data["polys"] if not p["drop"]]

    jobs = []
    for p in kept:
        crop = crop_polygon_for_ocr(full_gray, p, max_dim=640)
        if crop is not None:
            jobs.append((p["id"], crop))

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
        futs = {ex.submit(call_glm_ocr, crop): pid for pid, crop in jobs}
        for fut in concurrent.futures.as_completed(futs):
            pid = futs[fut]
            raw = fut.result()
            tgt_map, lot, is_po = normalize_lot_label(raw, map_id, expected_lots=exp_lots)
            results[str(pid)] = {
                "raw": raw.strip(),
                "target_map": tgt_map,
                "lot": lot,
                "is_po": is_po,
            }

    out_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.ocr.json")
    with open(out_path, "w") as f:
        json.dump({"map": map_id, "results": results}, f, indent=2)

    n_lbl = sum(1 for v in results.values() if v["lot"])
    n_hit = sum(1 for v in results.values() if v["lot"] and v["target_map"] == map_id and v["lot"] in exp_lots)
    n_po = sum(1 for v in results.values() if v["is_po"])
    print(f"OCR Map {int(map_id):2d}: kept={len(kept):3d} sent={len(jobs):3d} labeled={n_lbl:3d} in_roll={n_hit:3d}/{len(exp_lots):3d} po={n_po:2d}", flush=True)
    return {"map": map_id, "kept": len(kept), "labeled": n_lbl, "in_roll": n_hit, "po": n_po}


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    for m in targets:
        ocr_sheet(m, workers=min(C.OCR_WORKERS, 4))


if __name__ == "__main__":
    main()
