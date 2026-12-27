"""Pass-2 targeted glm-ocr retry on currently-unlabeled candidate polygons across all 24 sheets.

Two strategies:
  1. Large polygons (area_px > 25,000): split interior ink into isolated word/number clusters
     (dilate 20x8), skip wide street/river names, crop each compact cluster at 2.5x nearest-neighbor
     so tiny lot digits are never downscaled/blurred away by max_dim=640.
  2. Small/medium polygons (area_px <= 25,000): zero erosion, 3x nearest-neighbor upscale,
     focused digit-only prompt.

Also applies clean regex parsing for LaTeX-wrapped glm-ocr output (e.g. \\textcircled{7}10-1, 9^{..}).
Strictly capped at <= 4 workers (C.OCR_WORKERS = 4). Updates data/newportland/work/map_XX.ocr.json in place.
"""
from __future__ import annotations
import base64
import concurrent.futures
import json
import os
import re
import sys
import urllib.request
import cv2
import numpy as np
import config as C
import ocr_labels as O

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LOT_PROMPT = "Read ONLY the parcel lot number shown (digits with optional dashes/letters like 75-3, 18-1-1, 6-9, 17). Ignore dimensions with apostrophes and road/map names. Output ONLY the lot number or NONE."


def call_glm(crop_bgr: np.ndarray, prompt: str = LOT_PROMPT) -> str:
    ok, buf = cv2.imencode(".png", crop_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 32,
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
        return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return ""


def parse_relaxed(raw: str, default_map: str, unclaimed: set[str], all_exp: set[str]):
    if not raw:
        return None, None, False
    # First try standard parser
    tm, lot, is_po = O.normalize_lot_label(raw, default_map, expected_lots=unclaimed or all_exp)
    if lot and (is_po or lot in all_exp):
        return tm, lot, is_po
    # Unwrap LaTeX like \textcircled{7}10-1 or 9^{t_0} or quoted "36"
    s = re.sub(r"\\textcircled\{[^}]*\}", " ", raw)
    s = re.sub(r"\^\{[^}]*\}", " ", s)
    s = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$\$|\$", " ", s)
    s = re.sub(r"\bNONE\b", " ", s, flags=re.I)
    tm2, lot2, is_po2 = O.normalize_lot_label(s, default_map, expected_lots=unclaimed or all_exp)
    if lot2 and (is_po2 or lot2 in unclaimed):
        return tm2, lot2, is_po2
    # Check quoted or standalone exact match to unclaimed lot (avoid matching dimension strings with ')
    if "'" not in raw:
        for tok in re.findall(r"\b\d+[A-Z]?(?:-[A-Z0-9]+)*\b", s.upper()):
            nt = O._norm_segs(tok)
            if nt in unclaimed:
                return default_map, nt, False
    return None, None, False


def build_polygon_mask(full_gray: np.ndarray, poly: dict, erode_px: int = 0):
    H, W = full_gray.shape
    bx0, by0, bx1, by1 = [int(round(v)) for v in poly["bbox"]]
    pad = 4
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(W, bx1 + pad), min(H, by1 + pad)
    sub = full_gray[y0:y1, x0:x1]
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array([[int(round(px)) - x0, int(round(py)) - y0] for px, py in poly["rings"][0]], dtype=np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        hp = np.array([[int(round(px)) - x0, int(round(py)) - y0] for px, py in hr], dtype=np.int32)
        cv2.fillPoly(mask, [hp], 0)
    if erode_px > 0:
        mask = cv2.erode(mask, np.ones((erode_px, erode_px), np.uint8), iterations=1)
    masked = np.full_like(sub, 255)
    masked[mask > 0] = sub[mask > 0]
    return masked


def make_cluster_crops(masked: np.ndarray, max_clusters: int = 4) -> list[np.ndarray]:
    dark = (masked < 128).astype(np.uint8)
    if dark.sum() < 12:
        return []
    # Dilate horizontally to group digits of a lot number (e.g. "18-1-1" or "75-10") into one box
    dil = cv2.dilate(dark, np.ones((9, 22), np.uint8), iterations=1)
    n, _, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    cands = []
    H, W = masked.shape
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in st[i]]
        # Skip tiny specks and very wide/tall road/stream labels
        if bw < 16 or bh < 14 or bw > 190 or bh > 120:
            continue
        # Score clusters near center slightly higher, and moderate aspect ratio (typical lot label)
        d_px = int(dark[y:y + bh, x:x + bw].sum())
        if d_px < 15 or d_px > 1200:
            continue
        cx, cy = x + 0.5 * bw, y + 0.5 * bh
        dist_c = ((cx - W / 2) ** 2 + (cy - H / 2) ** 2) ** 0.5 / max(W, H, 1)
        cands.append((dist_c + 0.1 * (bw / max(bh, 1) > 4.0), x, y, bw, bh))
    cands.sort()
    crops = []
    for _, x, y, bw, bh in cands[:max_clusters]:
        p = 6
        x0, y0 = max(0, x - p), max(0, y - p)
        x1, y1 = min(W, x + bw + p), min(H, y + bh + p)
        c = masked[y0:y1, x0:x1]
        sc = 2.5 if max(c.shape) < 120 else 1.5
        c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))), interpolation=cv2.INTER_NEAREST)
        c = cv2.copyMakeBorder(c, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        crops.append(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR))
    return crops


def make_small_crop(masked: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(masked < 128)
    if len(xs) < 6:
        return None
    H, W = masked.shape
    ix0, iy0 = max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6)
    ix1, iy1 = min(W, int(xs.max()) + 7), min(H, int(ys.max()) + 7)
    c = masked[iy0:iy1, ix0:ix1]
    h, w = c.shape
    sc = min(3.0, 260.0 / max(h, w, 1)) if max(h, w) < 200 else (480.0 / max(h, w) if max(h, w) > 480 else 1.0)
    if sc != 1.0:
        c = cv2.resize(c, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_NEAREST if sc > 1 else cv2.INTER_AREA)
    c = cv2.copyMakeBorder(c, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)


def process_sheet(map_id: str, workers: int = C.OCR_WORKERS):
    raw_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.raw_polys.json")
    ocr_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.ocr.json")
    exp_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.expected_roll.json")
    raw_data = json.load(open(raw_path))
    ocr_data = json.load(open(ocr_path))
    results = ocr_data["results"]
    all_exp = set(json.load(open(exp_path))["lots"].keys())
    claimed = {v["lot"] for v in results.values() if v.get("lot") and v.get("target_map") == map_id and v["lot"] in all_exp}
    unclaimed = all_exp - claimed

    # First recover any existing raw OCR strings rejected by strict parser
    re_parsed = 0
    for pid, v in list(results.items()):
        if not v.get("lot") and v.get("raw"):
            tm, lot, is_po = parse_relaxed(v["raw"], map_id, unclaimed, all_exp)
            if lot:
                results[pid] = {"raw": v["raw"], "target_map": tm, "lot": lot, "is_po": is_po}
                if tm == map_id and lot in unclaimed:
                    unclaimed.discard(lot)
                re_parsed += 1

    if not unclaimed:
        with open(ocr_path, "w") as f:
            json.dump(ocr_data, f, indent=2)
        print(f"P2 Map {int(map_id):2d}: ALL expected lots already claimed! (re_parsed={re_parsed})")
        return

    full_gray = cv2.imread(C.sheet_full_path(map_id), cv2.IMREAD_GRAYSCALE)
    jobs = []  # (pid, cluster_idx, crop_bgr)
    for p in raw_data["polys"]:
        if p["drop"]:
            continue
        spid = str(p["id"])
        cur = results.get(spid)
        if cur and cur.get("lot") and (cur.get("is_po") or cur["lot"] in all_exp):
            continue
        if p["area_px"] > 25000:
            masked = build_polygon_mask(full_gray, p, erode_px=5)
            for ci, c in enumerate(make_cluster_crops(masked, max_clusters=4)):
                jobs.append((spid, ci, c))
        else:
            masked = build_polygon_mask(full_gray, p, erode_px=0 if p["area_px"] < 15000 else 3)
            c = make_small_crop(masked)
            if c is not None:
                jobs.append((spid, 0, c))

    by_pid_res: dict[str, list[tuple[int, str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
        futs = {ex.submit(call_glm, crop): (spid, ci) for spid, ci, crop in jobs}
        for fut in concurrent.futures.as_completed(futs):
            spid, ci = futs[fut]
            txt = fut.result()
            by_pid_res.setdefault(spid, []).append((ci, txt))

    recovered = 0
    for spid, items in by_pid_res.items():
        items.sort()
        for _, txt in items:
            tm, lot, is_po = parse_relaxed(txt, map_id, unclaimed, all_exp)
            if lot and (is_po or lot in unclaimed):
                results[spid] = {"raw": f"P2:{txt}", "target_map": tm, "lot": lot, "is_po": is_po}
                if tm == map_id and lot in unclaimed:
                    unclaimed.discard(lot)
                recovered += 1
                break

    with open(ocr_path, "w") as f:
        json.dump(ocr_data, f, indent=2)
    claimed_now = {v["lot"] for v in results.values() if v.get("lot") and v.get("target_map") == map_id and v["lot"] in all_exp}
    print(
        f"P2 Map {int(map_id):2d}: sent={len(jobs):3d} re_parsed={re_parsed:2d} recovered={recovered:2d} "
        f"now={len(claimed_now):3d}/{len(all_exp):3d} remaining={len(all_exp - claimed_now):2d}",
        flush=True,
    )


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    for m in targets:
        process_sheet(m, workers=min(C.OCR_WORKERS, 4))


if __name__ == "__main__":
    main()
