"""OCR lot labels inside Harmony, ME vectorized polygons using local glm-ocr (<= 4 workers).

Each polygon is cropped from its full-res sheet image with the exterior softly masked white
so neighbor lot numbers never pollute small lots. Prompt deliberately avoids literal lot-number
examples to prevent hallucination/echoing.

Outputs:
  * data/harmony/ocr/map_<id>.json
"""
from __future__ import annotations
import base64
import concurrent.futures as cf
import json
import os
import re
import sys
import urllib.request
import cv2
import numpy as np
import config as C


PROMPT = (
    "Read the tax-map parcel lot number printed inside this single polygon. "
    "Reply with ONLY the lot label characters (digits, optional hyphen and sublot digits/letter, "
    "or P/O if marked part-of). If no lot number is visible, reply NONE."
)


def _call_ocr(img_bgr: np.ndarray) -> str:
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
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 24,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            d = json.loads(resp.read().decode("utf-8"))
            return d["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"ERR:{e}"


def _clean_label(raw: str) -> str | None:
    if not raw or raw.startswith("ERR:"):
        return None
    s = raw.strip().upper().replace("`", "").replace("'", "").replace("\"", "")
    lines = s.splitlines()
    if not lines:
        return None
    s = lines[0].strip()
    # Strip leading "LOT" / "PARCEL"
    s = re.sub(r"^(LOT|PARCEL|NO\.?)\s*", "", s)
    if s in ("NONE", "N/A", "NULL", "EMPTY", "-", ""):
        return None
    # Extract lot token like 12, 12-1, 12A, 48-6, 13-17-1
    m = re.search(r"\b(\d{1,3}(?:-\d{1,2})?(?:-[A-Z0-9]{1,2})?[A-Z]?)\b", s)
    if m:
        tok = m.group(1)
        # Reject obvious footage labels if OCR slipped
        if re.search(r"FT|FEET|\d{4}", tok):
            return None
        return tok
    return None


def _crop_polygon(gray: np.ndarray, poly_px: np.ndarray, pad: int = 10, max_side: int = 512) -> np.ndarray:
    h, w = gray.shape
    xs = poly_px[:, 0]
    ys = poly_px[:, 1]
    x0 = max(0, int(np.floor(xs.min())) - pad)
    y0 = max(0, int(np.floor(ys.min())) - pad)
    x1 = min(w, int(np.ceil(xs.max())) + pad)
    y1 = min(h, int(np.ceil(ys.max())) + pad)
    crop = gray[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape, dtype=np.uint8)
    pts = np.round(poly_px - np.array([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    # Slightly dilate mask so numbers touching a line remain intact
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    masked = np.where(mask > 0, crop, 255).astype(np.uint8)
    # For huge parcels (> 1000 px), crop tight around ink components inside polygon?
    # Better: find dark ink inside eroded polygon mask so border dimensions are excluded!
    ch, cw = masked.shape
    if max(ch, cw) > max_side:
        sc = max_side / max(ch, cw)
        masked = cv2.resize(masked, (max(16, int(cw * sc)), max(16, int(ch * sc))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)


def _crop_label_cluster(gray: np.ndarray, poly_px: np.ndarray, max_side: int = 384) -> np.ndarray | None:
    """Locate the compact interior ink cluster (the lot number!) masked cleanly to the polygon."""
    h, w = gray.shape
    xs, ys = poly_px[:, 0], poly_px[:, 1]
    x0 = max(0, int(np.floor(xs.min())))
    y0 = max(0, int(np.floor(ys.min())))
    x1 = min(w, int(np.ceil(xs.max())))
    y1 = min(h, int(np.ceil(ys.max())))
    sub = gray[y0:y1, x0:x1]
    mask = np.zeros(sub.shape, dtype=np.uint8)
    pts = np.round(poly_px - np.array([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_d = float(dt.max())
    if max_d < 8:
        return None
    # Mask exterior strictly white so neighboring numbers never leak in
    masked_sub = np.where(mask > 0, sub, 255).astype(np.uint8)
    inner = (dt > min(24.0, max_d * 0.22)).astype(np.uint8)
    ink = ((masked_sub < 180) & (inner > 0)).astype(np.uint8)
    if ink.sum() < 15:
        inner = (dt > min(8.0, max_d * 0.10)).astype(np.uint8)
        ink = ((masked_sub < 180) & (inner > 0)).astype(np.uint8)
    if ink.sum() < 10:
        return None
    # Drop tiny noise specks (< 20 px) before grouping digits
    n0, l0, s0, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean_ink = np.zeros_like(ink)
    for i in range(1, n0):
        if s0[i, cv2.CC_STAT_AREA] >= 18:
            clean_ink[l0 == i] = 1
    if clean_ink.sum() < 10:
        clean_ink = ink
    grouped = cv2.dilate(clean_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (34, 22)))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    if num <= 1:
        return None
    best_i = None
    best_sc = -1.0
    for i in range(1, num):
        cx, cy = int(centroids[i, 0]), int(centroids[i, 1])
        area = stats[i, cv2.CC_STAT_AREA]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if area < 500:
            continue
        # Reject super wide strings (likely road names or match text)
        if bw > 360 and bw / max(bh, 1) > 3.5:
            continue
        # Reject huge internal stream/road/arrow lines
        if max(bw, bh) > 450:
            continue
        d_val = dt[min(cy, dt.shape[0] - 1), min(cx, dt.shape[1] - 1)]
        sc = float(d_val) * (1.2 if area < 20000 else 0.4)
        if sc > best_sc:
            best_sc = sc
            best_i = i
    if best_i is None:
        return None
    bx, by, bw, bh, _ = stats[best_i]
    pad = 24
    cx0, cy0 = max(0, bx - pad), max(0, by - pad)
    cx1, cy1 = min(masked_sub.shape[1], bx + bw + pad), min(masked_sub.shape[0], by + bh + pad)
    crop = masked_sub[cy0:cy1, cx0:cx1]
    if max(crop.shape) < 90:
        sc = 140.0 / max(crop.shape)
        crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
    elif max(crop.shape) > max_side:
        sc = max_side / max(crop.shape)
        crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def _area_score(calc_ac: float, tax_ac: float | None) -> float:
    if not tax_ac or tax_ac <= 0 or calc_ac <= 0:
        return 0.5
    r = calc_ac / tax_ac
    return abs(float(np.log(r)))


def run_sheet(sheet_id: str, manifest: dict, roll_lots_by_map: dict, roll_ac_by_map: dict):
    vec_path = os.path.join(C.VEC_DIR, f"map_{sheet_id}.json")
    if not os.path.exists(vec_path):
        print(f"Skip {sheet_id}: no vector file")
        return
    vec = json.load(open(vec_path))
    gray = cv2.imread(manifest["sheets"][sheet_id]["raw_path"], cv2.IMREAD_GRAYSCALE)
    map_num = manifest["sheets"][sheet_id]["map"]
    valid_lots = roll_lots_by_map.get(map_num, set())
    ac_map = roll_ac_by_map.get(map_num, {})

    def do_one(item):
        pid = item["poly_id"]
        ca = float(item["area_ac"])
        px = np.asarray(item["px_ring"], dtype=np.float64)
        c_img = _crop_label_cluster(gray, px)
        raw1 = _call_ocr(c_img) if c_img is not None else ""
        lbl1 = _clean_label(raw1)
        ok1 = lbl1 in valid_lots
        sc1 = _area_score(ca, ac_map.get(lbl1)) if ok1 else 99.0

        # If cluster matched cleanly AND area agrees within 2x, accept immediately!
        if ok1 and sc1 < 0.70 and len(lbl1) >= 1 and not (len(lbl1) == 1 and ca > 35.0 and sc1 > 0.35):
            return pid, {"label": lbl1, "raw": raw1, "method": "cluster", "on_roll": True}

        # Otherwise also try full masked polygon crop (larger context for big lots!)
        f_img = _crop_polygon(gray, px, max_side=640)
        raw2 = _call_ocr(f_img)
        lbl2 = _clean_label(raw2)
        ok2 = lbl2 in valid_lots
        sc2 = _area_score(ca, ac_map.get(lbl2)) if ok2 else 99.0

        if ok1 and ok2:
            if sc2 < sc1:
                return pid, {"label": lbl2, "raw": raw2, "raw1": raw1, "method": "full_better", "on_roll": True}
            return pid, {"label": lbl1, "raw": raw1, "raw2": raw2, "method": "cluster_better", "on_roll": True}
        if ok2:
            return pid, {"label": lbl2, "raw": raw2, "raw1": raw1, "method": "full", "on_roll": True}
        if ok1:
            return pid, {"label": lbl1, "raw": raw1, "raw2": raw2, "method": "cluster", "on_roll": True}
        return pid, {
            "label": lbl1 or lbl2,
            "raw": raw1 or raw2,
            "raw2": raw2,
            "method": "cluster+full",
            "on_roll": False,
        }

    results = {}
    items = vec["polygons"]
    with cf.ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
        for pid, res in ex.map(do_one, items):
            results[str(pid)] = res

    n_on = sum(1 for v in results.values() if v["on_roll"])
    n_lbl = sum(1 for v in results.values() if v["label"])
    out_path = os.path.join(C.OCR_DIR, f"map_{sheet_id}.json")
    with open(out_path, "w") as f:
        json.dump({"sheet_id": sheet_id, "map": map_num, "results": results}, f, indent=2)
    print(f"OCR map_{sheet_id:8s}: {len(items):3d} polys, {n_lbl:3d} labeled, {n_on:3d} matched tax-roll ({100*n_on/max(len(items),1):.1f}%)")


def main():
    C.ensure_dirs()
    manifest = json.load(open(C.MANIFEST_JSON))
    roll = json.load(open(C.TAX_ROLL_JSON))
    roll_lots_by_map: dict[str, set[str]] = {}
    roll_ac_by_map: dict[str, dict[str, float]] = {}
    for r in roll["records"]:
        if not r["is_personal_only"]:
            roll_lots_by_map.setdefault(r["map"], set()).add(r["lot"])
            if r["taxacres"]:
                roll_ac_by_map.setdefault(r["map"], {})[r["lot"]] = r["taxacres"]
    target = sys.argv[1:] if len(sys.argv) > 1 else [s["id"] for s in C.SHEET_DEFS]
    for sid in target:
        run_sheet(sid, manifest, roll_lots_by_map, roll_ac_by_map)


if __name__ == "__main__":
    main()
