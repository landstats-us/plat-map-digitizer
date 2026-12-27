"""OCR lot numbers (including cross-sheet P/O M-L) from every candidate parcel basin using local glm-ocr.

Strictly capped at <= 4 concurrent workers (C.OCR_WORKERS = 4).
For each kept polygon in map_XX.raw_polys.json, crops a padded bounding box masked to the
polygon (so adjacent lot labels don't confuse OCR) and queries local glm-ocr.
Saves data/burnham/work/map_XX.ocr.json.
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
LOT_RE = re.compile(r"^(?:P/?[O0]\.?\s*)?(\d{1,2})\s*[-–—]\s*(\d+[A-Z0-9-]*)?$|^\d+[A-Z]?(?:[-–—][A-Z0-9]+)*$", re.I)

# Non-lot words that appear on Sewall maps
STOP_WORDS = {
    "RD", "ROAD", "ST", "STREET", "LN", "LANE", "AVE", "AVENUE", "RT", "ROUTE", "RIVER",
    "BROOK", "STREAM", "LAKE", "POND", "WINNECOOK", "SEBASTICOOK", "TWENTYFIVE", "MILE",
    "BURNHAM", "CLINTON", "PITTSFIELD", "DETROIT", "TROY", "UNITY", "TWP", "COUNTY",
    "WALDO", "KENNEBEC", "SOMERSET", "COMMON", "LOT", "CEMETERY", "SPRING", "SCHOOL",
    "CHURCH", "TOWN", "RAILROAD", "LINE", "MATCH", "SCALE", "FEET", "INCH", "MAP",
    "HORSEBACK", "SOUTH", "NORTH", "EAST", "WEST", "MOUNT", "WHITTEN", "GARCELON",
    "PERKINS", "MORGAN", "LASSELLE", "ROYAL", "PINES", "MAIN", "FLAT", "JOHNSON",
    "MILES", "SHERWOOD", "BRALEY", "DAVIS", "YOUNG", "STEIN", "TAYLOR", "CHARLES",
    "BRANDY", "DODGE", "TWITCHELL", "REYNOLDS", "CORNER", "OAKLAND", "MAINE", "CENTRAL",
    "LEONARD", "COUNTRY", "RYAN", "POWER", "CMP", "ROW", "R/W", "OFF",
}


def _clean_text(s: str) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'").replace("\u2032", "'")
    return s.strip()


def normalize_lot_label(raw: str, default_map: str, expected_lots: set[str] | None = None) -> tuple[str | None, str | None, bool]:
    """Parse OCR text -> (target_map, normalized_lot, is_po)."""
    txt = _clean_text(raw)
    if not txt:
        return None, None, False
    # Ignore pure geometric descriptions emitted by glm-ocr on blank crops
    if re.search(r"\b(square|pentagon|triangle|rectangle|trapezoid|polygon|blank|empty)\b", txt, re.I) and not re.search(r"\d", txt):
        return None, None, False

    # Check explicit P/O (including P/0) cross-sheet label first
    m_po = re.search(r"P\s*/?\s*[O0]\.?\s*(\d{1,2})\s*[-–—]\s*([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_po:
        tgt_map = str(int(m_po.group(1)))
        lot_raw = m_po.group(2).upper().strip("-")
        if 1 <= int(tgt_map) <= 21 and lot_raw:
            return tgt_map, _norm_segs(lot_raw), True

    # Filter out lines that are dimensions (e.g. 200', 1640.42'), stop words, or road names
    candidates = []
    for line in txt.splitlines():
        ls = line.strip()
        if not ls:
            continue
        # Remove dimension measurements with feet/prime mark or trailing period-number decimals
        ls_nodim = re.sub(r"\d+(?:\.\d+)?\s*['`′\"]\s*[±+-]*", " ", ls)
        for tok in re.split(r"[\s,;]+", ls_nodim):
            t = tok.strip("()[].,:;'\"+-").upper()
            if not t or t in STOP_WORDS:
                continue
            if not any(ch.isdigit() for ch in t):
                continue
            # Reject obvious decimal dimensions like 1640.42 or 200.5
            if re.match(r"^\d+\.\d+$", t):
                continue
            # Reject pure > 250 numbers (likely frontage footage missing prime mark)
            if re.match(r"^\d+$", t) and int(t) > 250:
                continue
            if re.match(r"^\d{1,3}[A-Z]?(?:-[A-Z0-9]+)*$", t):
                candidates.append(_norm_segs(t))

    if not candidates:
        return None, None, False

    # Prefer exact matches in this sheet's expected tax-roll lot set!
    exp = expected_lots or set()
    def _score(t: str):
        in_exp = 1 if t in exp else 0
        has_dash = 1 if "-" in t else 0
        has_alpha = 1 if re.search(r"[A-Z]", t) else 0
        is_round_ft = 1 if (re.match(r"^\d+$", t) and int(t) >= 50 and int(t) % 25 == 0 and t not in exp) else 0
        return (in_exp, has_dash, has_alpha, -is_round_ft, -len(t))

    candidates.sort(key=_score, reverse=True)
    return default_map, candidates[0], False


def _norm_segs(lot_raw: str) -> str:
    parts = []
    for p in re.split(r"[-.]", lot_raw.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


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
    except Exception as exc:
        return f""


def crop_polygon_for_ocr(gray: np.ndarray, poly: dict, max_dim: int = 512) -> np.ndarray | None:
    H, W = gray.shape
    x0, y0, x1, y1 = poly["bbox"]
    pad = 8
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad)
    y1 = min(H, y1 + pad)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array([[px - x0, py - y0] for px, py in poly["rings"][0]], dtype=np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        hp = np.array([[px - x0, py - y0] for px, py in hr], dtype=np.int32)
        cv2.fillPoly(mask, [hp], 0)
    # Erode mask slightly so outer black boundary lines don't pollute OCR
    # (Wait: keep minimal erosion on tiny polygons!)
    # Light erosion strictly on large polygons so thin boundary ink doesn't pollute OCR,
    # WITHOUT wiping out crisp 1-px digits inside small rural 1"=500' parcels!
    area_px = poly["area_px"]
    if area_px > 25000 and int(poly.get("map", 1)) >= 14:
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8), iterations=1)
    elif area_px > 5000:
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    # Keep white background outside polygon
    masked = np.full_like(sub, 255)
    masked[mask > 0] = sub[mask > 0]
    # Check dark/gray ink using threshold 225 (Sewall scanned thin digits sit in 170-220 gray!)
    ink_thr = 225
    dark_px = int((masked < ink_thr).sum())
    if dark_px < 4:
        return None
    # Trim tightly to the dark ink bbox inside the polygon (zooms tiny lot numbers WAY up!)
    ys, xs = np.where(masked < ink_thr)
    ix0, iy0 = max(0, int(xs.min()) - 10), max(0, int(ys.min()) - 10)
    ix1, iy1 = min(masked.shape[1], int(xs.max()) + 11), min(masked.shape[0], int(ys.max()) + 11)
    crop = masked[iy0:iy1, ix0:ix1]
    h, w = crop.shape
    # Slight contrast stretch so light gray digits pop razor-sharp black for glm-ocr
    crop = np.clip((crop.astype(np.float32) - 80.0) * (255.0 / 155.0), 0, 255).astype(np.uint8)
    # Upscale tiny labels strongly so glm-ocr reads crisp digits (10x12 px -> 140 px!)
    if max(h, w) < 120:
        sc = min(4.0, 160.0 / max(h, w, 1))
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
    elif max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    # Add white margin
    crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def ocr_sheet(map_id: str, workers: int = C.OCR_WORKERS) -> dict:
    raw_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.expected_roll.json")
    exp_lots = set(json.load(open(exp_path))["lots"].keys()) if os.path.exists(exp_path) else set()
    data = json.load(open(raw_path))
    gray = cv2.imread(C.sheet_rect_path(map_id), cv2.IMREAD_GRAYSCALE)
    kept = [p for p in data["polys"] if not p["drop"]]

    jobs = []
    for p in kept:
        crop = crop_polygon_for_ocr(gray, p, max_dim=640)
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
    print(f"OCR Map {int(map_id):2d}: kept={len(kept):3d} sent={len(jobs):3d} labeled={n_lbl:3d} in_roll={n_hit:3d}/{len(exp_lots):3d} po={n_po:2d}")
    return {"map": map_id, "kept": len(kept), "labeled": n_lbl, "in_roll": n_hit, "po": n_po}


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    for m in targets:
        ocr_sheet(m, workers=min(C.OCR_WORKERS, 4))


if __name__ == "__main__":
    main()
