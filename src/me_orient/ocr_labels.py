"""OCR parcel lot numbers inside candidate polygons using local glm-ocr (<= 4 workers)."""
from __future__ import annotations
import base64
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
from shapely.geometry import shape
import config as C
import geo_utils as G


CACHE_PATH = os.path.join(C.INTER_DIR, "ocr_cache.json")


def normalize_lot_label(raw: str) -> str | None:
    if not raw:
        return None
    s = raw.strip().upper()
    s = re.sub(r"[`\"'*.,;:()\[\]{}]", " ", s)
    s = s.replace("LOT", "").replace("PARCEL", "").strip()
    if not s or "NONE" in s or "N/A" in s or "CEMETERY" in s and not re.search(r"\d", s):
        return None
    # Match patterns like "14 A", "14-A", "2B-1", "2B1", "11A", "7"
    m = re.search(r"\b(\d{1,3})\s*[-]?\s*([A-Z])?\s*[-]?\s*(\d)?\b", s)
    if not m:
        return None
    num = int(m.group(1))
    if num == 0 or num > 99:
        return None
    suf1 = m.group(2) or ""
    suf2 = m.group(3) or ""
    if suf1 and suf2:
        return f"{num:03d}-{suf1}-{suf2}"
    if suf1:
        return f"{num:03d}-{suf1}"
    return f"{num:03d}"


def call_glm_ocr(img_bgr: np.ndarray) -> str:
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
                    {
                        "type": "text",
                        "text": (
                            "Read ONLY the bold parcel/lot number located inside the green-outlined polygon. "
                            "Ignore frontage/dimension numbers (like 200', 145', 450), road names, and faded exterior text. "
                            "If multiple numbers appear, pick the standalone parcel label (e.g. 5, 14A, 2B, 21C). "
                            "Reply with ONLY the lot label, or NONE."
                        ),
                    },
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
        return (d["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        return f"ERR:{e}"


def rotate_image_keep_all(img: np.ndarray, angle_deg_cw: float, border_val=255) -> np.ndarray:
    """Rotate image CW by angle_deg_cw without cropping corners."""
    if abs(angle_deg_cw) < 1.0:
        return img
    h, w = img.shape[:2]
    # OpenCV getRotationMatrix2D uses CCW positive angle
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -angle_deg_cw, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nw = int(h * sin + w * cos)
    nh = int(h * cos + w * sin)
    M[0, 2] += nw * 0.5 - w * 0.5
    M[1, 2] += nh * 0.5 - h * 0.5
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=border_val)


def make_crop(gray_img: np.ndarray, ft: dict, tf: dict) -> np.ndarray:
    h, w = gray_img.shape
    A = np.asarray(tf["A"], dtype=float)
    t = np.asarray(tf["t"], dtype=float)
    A_inv = np.linalg.inv(A)
    rot_deg = float(tf["stats"]["rot_deg"])

    g = shape(ft["geometry"])
    x0, y0, x1, y1 = ft["properties"]["px_bbox"]
    pad = max(14, int(0.08 * max(x1 - x0, y1 - y0)))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)

    sub_gray = gray_img[cy0:cy1, cx0:cx1]
    sh, sw = sub_gray.shape

    # Build polygon mask inside crop
    mask = np.zeros((sh, sw), dtype=np.uint8)
    for poly in G.only_polys(g):
        pts_ext = (np.asarray(poly.exterior.coords) - t) @ A_inv - np.array([cx0, cy0])
        cv2.fillPoly(mask, [np.rint(pts_ext).astype(np.int32)], 255)
        for hole in poly.interiors:
            pts_h = (np.asarray(hole.coords) - t) @ A_inv - np.array([cx0, cy0])
            cv2.fillPoly(mask, [np.rint(pts_h).astype(np.int32)], 0)

    # Fade exterior strongly & draw crisp green polygon outline
    faded = np.clip(sub_gray.astype(np.float32) * 0.25 + 255.0 * 0.75, 0, 255).astype(np.uint8)
    comp = np.where(mask > 0, sub_gray, faded)
    rgb = cv2.cvtColor(comp, cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, cnts, -1, (0, 180, 0), 2)

    # Rotate so geographic north is UP (image north arrow rotated +rot_deg CW -> rotate crop -rot_deg CW = CCW +rot_deg)
    rot = rotate_image_keep_all(rgb, -rot_deg, border_val=(255, 255, 255))

    # Resize to comfortable OCR dimensions (min 180, max 768)
    rh, rw = rot.shape[:2]
    mx = max(rh, rw)
    if mx < 220:
        scale = 260.0 / max(1, mx)
        rot = cv2.resize(rot, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_CUBIC)
    elif mx > 768:
        scale = 768.0 / mx
        rot = cv2.resize(rot, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_AREA)
    # Add clean white padding
    rot = cv2.copyMakeBorder(rot, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return rot


def run_frame(key: str, tf: dict, cache: dict, force: bool = False) -> dict:
    jl = os.path.join(C.INTER_DIR, "candidates", f"cand_{key}.geojsonl")
    if not os.path.exists(jl):
        return {}
    feats = G.read_geojsonl(jl)
    s_name = tf.get("sheet", key)
    gray_img = cv2.imread(os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s_name}.png"), cv2.IMREAD_GRAYSCALE)
    if s_name == "02":
        gray_img = np.where(gray_img < 245, np.clip(gray_img.astype(int) * 2 - 260, 0, 255), 255).astype(np.uint8)

    todo = []
    for ft in feats:
        cid = ft["properties"]["cand_id"]
        ckey = f"{key}:{cid}"
        if not force and ckey in cache and not str(cache[ckey].get("raw", "")).startswith("ERR:"):
            continue
        todo.append((ckey, ft))

    if todo:
        def _worker(item):
            ckey, ft = item
            crop = make_crop(gray_img, ft, tf)
            raw = call_glm_ocr(crop)
            return ckey, raw, normalize_lot_label(raw)

        with ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            futs = [ex.submit(_worker, item) for item in todo]
            for fut in as_completed(futs):
                ckey, raw, norm = fut.result()
                cache[ckey] = {"raw": raw, "norm": norm}

        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)

    out = {}
    for ft in feats:
        cid = ft["properties"]["cand_id"]
        ckey = f"{key}:{cid}"
        out[cid] = cache.get(ckey, {"raw": "", "norm": None})
    return out


def main(targets=None):
    with open(C.GEOREF_JSON, "r", encoding="utf-8") as f:
        tfs = json.load(f)
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)
    keys = targets or [f"{i:02d}" for i in range(2, 20)] + ["06_inset"]
    for key in keys:
        res = run_frame(key, tfs[key], cache)
        labeled = sum(1 for v in res.values() if v.get("norm"))
        print(f"{key:8s}: {labeled:3d}/{len(res):3d} labeled -> {[(k, v['norm']) for k, v in sorted(res.items())[:12]]}")


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) > 1 else None)
