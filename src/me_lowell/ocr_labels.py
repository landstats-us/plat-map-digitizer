"""OCR lot numbers and printed acreages on raw Lowell, ME parcel polygons using local glm-ocr.

Capped strictly at <= 4 workers per environment rule.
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
from parse_tax_roll import normalize_lot_id

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = "Read the lot number and acreage in this parcel image."

RECT_DIR = os.path.join(C.WORK_DIR, "rectified")
ACRES_RE = re.compile(r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*A\.?C\.?(?:R\.?E\.?S?\.?)?\b", re.I)
DIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*['′`±]+")
STOP_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|LN|LANE|AVE|AVENUE|ROUTE|RT|RIVER|BROOK|STREAM|POND|"
    r"ESTATES|SHORE|COVE|BIRCHES|SWAMP|BOG|MILL|HILL|LOWELL|ENFIELD|LINCOLN|"
    r"BURLINGTON|PASSADUMKEAG|SUMMIT|R/?W|ROW|RETAINED|AREA|RESOURCE|PROTECTION|"
    r"ZONE|CEMETERY|INSET|MAP|SCALE|FEET|PROPERTY|COUNTY|OLD|TOWN|MAIN|SEWALL|"
    r"WEST|EAST|NORTH|SOUTH|DRIVE|DR|GREEN|BUSH|BIRCH|CAMP|LOOP|HAZARD|DELAND|"
    r"SPRUCE|POINT|ROCK|MAPLE|SHORES|WEBB|COLD|FOGG|ROCKY|RIPS|TANNERY|WOODMAN|"
    r"VARNEY|VINEGAR|ESCUTARSIS|ESKUTASSIS|GRISTMILL|PICKEREL|TROUT)\b",
    re.I,
)
LOT_RE = re.compile(r"\b(\d+(?:-\d+)?[A-Z]?)\b", re.I)


def _clean_text(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"\$\$|\\frac\s*\{([^}]*)\}\s*\{([^}]*)\}", lambda m: f"{m.group(1)}\n{m.group(2)}" if m.group(1) else "", s)
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return s.replace("\u2013", "-").replace("\u2014", "-").strip()


def call_glm_ocr(img_bgr: np.ndarray, prompt: str = PROMPT, max_tokens: int = 128) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return ""


def parse_candidates(text: str, expected_lots: set[str]) -> tuple[str | None, float | None, list[str]]:
    cleaned = _clean_text(text)
    if not cleaned:
        return None, None, []
    map_ac = None
    m_ac = ACRES_RE.search(cleaned)
    if m_ac:
        try:
            map_ac = float(m_ac.group(1).replace(",", ""))
        except ValueError:
            pass
    cands = []
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls or STOP_RE.search(ls):
            continue
        # Remove dimension tokens (e.g. 500' or 1250.5')
        ls = DIM_RE.sub(" ", ls)
        ls = ACRES_RE.sub(" ", ls)
        for m in LOT_RE.finditer(ls):
            tok = m.group(1).upper()
            # Filter obvious pure years / large dimension numbers
            if re.fullmatch(r"\d{4,}", tok):
                continue
            norm = normalize_lot_id(tok)
            if norm:
                cands.append(norm)
    # Prefer exact match against expected_lots
    for c in cands:
        if c in expected_lots:
            return c, map_ac, cands
    return (cands[0] if cands else None), map_ac, cands


def crop_poly(gray: np.ndarray, poly: dict, pad: int = 8) -> np.ndarray:
    H, W = gray.shape
    x0, y0, x1, y1 = poly["bbox"]
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad)
    y1 = min(H, y1 + pad)
    crop = gray[y0:y1, x0:x1].copy()
    # Mask pixels outside polygon to white so neighbor labels never confuse OCR
    mask = np.zeros(crop.shape, dtype=np.uint8)
    pts = np.array([[int(round(px - x0)), int(round(py - y0))] for px, py in poly["rings"][0]], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    for hr in poly["rings"][1:]:
        hpts = np.array([[int(round(px - x0)), int(round(py - y0))] for px, py in hr], dtype=np.int32)
        cv2.fillPoly(mask, [hpts], 0)
    # Gently dilate mask by 2px so edge text isn't clipped
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    crop[mask == 0] = 255
    # Crop tightly to dark ink inside polygon if big polygon
    ch, cw = crop.shape
    if ch * cw > 500 * 500:
        # Scale down very large polygons to max 640px wide/tall
        sc = min(640.0 / max(ch, cw), 1.0)
        crop = cv2.resize(crop, (max(32, int(cw * sc)), max(32, int(ch * sc))), interpolation=cv2.INTER_AREA)
    elif max(ch, cw) < 160:
        # Upscale tiny camp-lot crops so OCR reads small digits cleanly
        sc = min(3.0, 220.0 / max(1, max(ch, cw)))
        crop = cv2.resize(crop, (max(32, int(cw * sc)), max(32, int(ch * sc))), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def ocr_sheet(sheet: str):
    raw_path = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")
    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    exp_lots = set(exp["lots"].keys())
    gray = cv2.imread(os.path.join(RECT_DIR, f"map{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape

    todo = [
        p for p in raw["polys"]
        if not p["likely_road"]
        and p["area_px"] <= 0.25 * H * W
        and p["touches_edges"] < 2
    ]

    def _work(p):
        img = crop_poly(gray, p)
        txt = call_glm_ocr(img, PROMPT)
        lot, mac, cands = parse_candidates(txt, exp_lots)
        if lot is None and p["area_px"] >= 800:
            txt2 = call_glm_ocr(img, RETRY_PROMPT)
            lot2, mac2, cands2 = parse_candidates(txt2, exp_lots)
            if lot2 is not None:
                lot, mac, cands, txt = lot2, (mac2 or mac), cands2, txt2
        return {
            "poly_id": p["id"],
            "calc_acres": p["calc_acres_utm"],
            "ocr_lot": lot,
            "ocr_in_roll": lot in exp_lots if lot else False,
            "map_acres": mac,
            "cands": cands[:8],
            "raw_text": txt[:200],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_MAX_WORKERS) as ex:
        results = list(ex.map(_work, todo))

    results.sort(key=lambda r: r["poly_id"])
    matched = sum(1 for r in results if r["ocr_in_roll"])
    found_lots = {r["ocr_lot"] for r in results if r["ocr_in_roll"]}
    missing = sorted(exp_lots - found_lots)
    out = {
        "sheet": sheet,
        "tested": len(results),
        "ocr_in_roll": matched,
        "unique_roll_lots_found": len(found_lots),
        "expected_roll_lots": len(exp_lots),
        "missing_roll_lots": missing,
        "results": results,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.ocr.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"sheet {sheet}: tested={len(results):3d} in_roll={matched:3d} uniq={len(found_lots):3d}/{len(exp_lots):3d} missing={len(missing):2d}")


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    for s in targets:
        ocr_sheet(s)


if __name__ == "__main__":
    main()
