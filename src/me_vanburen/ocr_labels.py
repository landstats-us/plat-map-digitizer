"""Read bold tax-lot numbers inside candidate polygons using local glm-ocr (<= 4 workers).

Key design points verified empirically on Van Buren:
  1. Uses glm-ocr's native prompt "Text Recognition:" (zero hallucination on blank regions!).
  2. Applies morphological close (35x35 urban, 25x25 rural) to each polygon mask before sampling
     pixels from the source sheet so bold digits that touched the boundary-closing kernel are
     restored in full instead of bitten out as notches.
  3. Parses ALL tokens returned by glm-ocr, rejects foot dimensions (e.g. "149.5'", "33'") and
     cross-sheet/water/road labels, and prefers a token present in that sheet's tax_roll.json set.
Caches results in data/vanburen/intermediate/ocr_cache.json.
"""
from __future__ import annotations
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
import cv2
import numpy as np
from shapely.geometry import shape
import config as C
import geo_utils as G

TOKEN_RE = re.compile(r"\b(\d{1,3}[A-Z]{0,2})\b")
DIM_RE = re.compile(r"^\d+(?:\.\d+)?\s*['’′\"]$")
SKIP_PHRASES = (
    "PART OF TAX MAP", "TAX MAP", "SEE TAX", "ST. JOHN", "ST JOHN",
    "RIVER", "BROOK", "STREET", "AVENUE", "DRIVE", "RAILWAY", "RAILROAD",
    "MATCH LINE", "HAMLIN", "CYR PLANTATION", "GRAND ISLE", "TOWNSHIP",
    "ROUTE ONE", "CANADA", "EASEMENT", "CEMETERY", "SUBDIVISION",
)


def _extract_lot(raw: str, valid_set: set[str]) -> str | None:
    if not raw:
        return None
    txt = raw.replace("```markdown", "").replace("```", "").strip()
    if not txt or txt in ("---", "-", "?", ".", "..", "..."):
        return None
    up = txt.upper()
    # Explicit reference / road / hydro polygons
    for ph in SKIP_PHRASES:
        if ph in up:
            return None

    # Split into lines & tokens, skipping dimension lines like "149.5'", "66'", "920'"
    cands: list[str] = []
    for line in up.splitlines():
        ln = line.strip()
        if not ln:
            continue
        # Remove whole dimension tokens like 149.5' or 66'
        ln_clean = re.sub(r"\b\d+(?:\.\d+)?\s*['’′\"]", " ", ln)
        if not ln_clean.strip():
            continue
        for tok in ln_clean.split():
            tok = tok.strip(".,;:()[]{}`\"*#_")
            if not tok or DIM_RE.match(tok):
                continue
            if re.match(r"^\d{1,3}[A-Z]{0,2}$", tok):
                cands.append(tok)

    if not cands:
        return None
    # Prefer exact match in valid tax-roll set for this sheet
    in_roll = [c for c in cands if C.norm_lot(c) in valid_set]
    if in_roll:
        # If multiple valid lots returned (rare corner overlap), take first non-tiny? Or shortest/most prominent
        return C.norm_lot(in_roll[0])
    # Reject obviously bogus dimension numbers (> 250 with no letter)
    good = [c for c in cands if not (c.isdigit() and int(c) > 250)]
    return C.norm_lot(good[0]) if good else None


def _make_crop(im: np.ndarray, geom_utm, tf: dict, max_dim: int = 800, is_rural: bool = False) -> np.ndarray | None:
    H, W = im.shape
    polys = [geom_utm] if geom_utm.geom_type == "Polygon" else list(geom_utm.geoms)
    all_pts = []
    poly_px = []
    hole_px = []
    for p in polys:
        ext = G.utm_pts_to_px(np.asarray(p.exterior.coords, dtype=np.float64)[:, :2], tf)
        poly_px.append(ext.astype(np.int32))
        all_pts.append(ext)
        for h in p.interiors:
            hp = G.utm_pts_to_px(np.asarray(h.coords, dtype=np.float64)[:, :2], tf)
            hole_px.append(hp.astype(np.int32))
    if not all_pts:
        return None
    pts_cat = np.vstack(all_pts)
    pad_box = 14
    x0 = max(0, int(np.floor(pts_cat[:, 0].min())) - pad_box)
    y0 = max(0, int(np.floor(pts_cat[:, 1].min())) - pad_box)
    x1 = min(W, int(np.ceil(pts_cat[:, 0].max())) + pad_box)
    y1 = min(H, int(np.ceil(pts_cat[:, 1].max())) + pad_box)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None

    sub = im[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    for ext in poly_px:
        cv2.fillPoly(mask, [ext - np.array([x0, y0])], 255)
    for hp in hole_px:
        cv2.fillPoly(mask, [hp - np.array([x0, y0])], 0)

    # Restore bold digits that touched the parcel border during vectorization closing!
    # Apply MORPH_CLOSE only if it stays reasonable (< 2x area growth) on small/medium boxes.
    sh, sw = mask.shape
    if max(sh, sw) <= 1800:
        ck = 25 if is_rural else 39
        k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        closed_m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_cl)
        a_orig = max(1, int((mask > 0).sum()))
        if int((closed_m > 0).sum()) <= a_orig * 2.1:
            mask = closed_m
    # Slight shrink (2px) so outer lot line itself isn't included as noise
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1) if min(sh, sw) > 20 else mask

    masked = np.full(sub.shape, 255, dtype=np.uint8)
    masked[mask > 0] = sub[mask > 0]

    ink = (masked < 180).astype(np.uint8)
    if int(ink.sum()) < 35:
        return None

    # For very large rural/multi-acre polygons, zoom tightly into the boldest isolated text cluster
    if max(sh, sw) > 950:
        n, cc, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        text_ink = np.zeros_like(ink)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            if 15 <= a <= 9000 and w <= 180 and h <= 180:
                text_ink[cc == i] = 1
        if text_ink.sum() >= 35:
            dil = cv2.dilate(text_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (50, 38)))
            nd, ccd, std, _ = cv2.connectedComponentsWithStats(dil, 8)
            best_box = None
            best_score = 0
            for i in range(1, nd):
                sc = int(text_ink[ccd == i].sum())
                w = std[i, cv2.CC_STAT_WIDTH]
                h = std[i, cv2.CC_STAT_HEIGHT]
                if w > 550 and h < 120:
                    sc = int(sc * 0.65)
                if sc > best_score:
                    best_score = sc
                    best_box = (
                        int(std[i, cv2.CC_STAT_LEFT]),
                        int(std[i, cv2.CC_STAT_TOP]),
                        int(std[i, cv2.CC_STAT_WIDTH]),
                        int(std[i, cv2.CC_STAT_HEIGHT]),
                    )
            if best_box is not None:
                bx, by, bw, bh = best_box
                pad = 65
                cx0, cy0 = max(0, bx - pad), max(0, by - pad)
                cx1, cy1 = min(sw, bx + bw + pad), min(sh, by + bh + pad)
                masked = masked[cy0:cy1, cx0:cx1]

    mh, mw = masked.shape
    if max(mh, mw) > max_dim:
        sc = max_dim / float(max(mh, mw))
        masked = cv2.resize(masked, (max(8, int(mw * sc)), max(8, int(mh * sc))), interpolation=cv2.INTER_AREA)
    elif max(mh, mw) < 160:
        sc = 220.0 / float(max(mh, mw))
        masked = cv2.resize(masked, (max(8, int(mw * sc)), max(8, int(mh * sc))), interpolation=cv2.INTER_CUBIC)
    masked = cv2.copyMakeBorder(masked, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
    return masked


def _call_glm_ocr(crop: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return ""
    b64 = base64.b64encode(buf).decode()
    body = json.dumps({
        "model": C.OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Text Recognition:"},
        ]}],
        "temperature": 0.0,
        "max_tokens": 40,
    }).encode()
    req = urllib.request.Request(C.OCR_URL, data=body, headers={"Content-Type": "application/json"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                res = json.loads(r.read())
            return res["choices"][0]["message"]["content"]
        except Exception:
            time.sleep(0.4)
    return ""


def main():
    t0 = time.time()
    tfs = G.load_transforms()
    cache = {}
    if os.path.exists(C.OCR_CACHE_JSON):
        with open(C.OCR_CACHE_JSON) as f:
            cache = json.load(f)

    tr = json.load(open(C.TAX_ROLL_JSON))
    valid_by_map: dict[str, set[str]] = {}
    for r in tr["records"]:
        if r["map"] and r["lot"]:
            valid_by_map.setdefault(r["map"], set()).add(r["lot"])

    sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    jobs = []
    for s in sheets:
        raw_path = C.sheet_raw_polys_path(s)
        feats = G.read_geojsonl(raw_path)
        if not feats:
            continue
        im = cv2.imread(C.sheet_img_path(s), cv2.IMREAD_GRAYSCALE)
        tf = tfs[s]
        is_rural = s in C.RURAL_SHEETS
        for ft in feats:
            p = ft["properties"]
            key_sig = f"v2:{s}:{p['poly_idx']}:{p['bbox_px']}:{p['area_px']}"
            hkey = hashlib.md5(key_sig.encode()).hexdigest()[:12]
            ck = f"{s}:{p['poly_idx']}:{hkey}"
            if ck in cache:
                continue
            crop = _make_crop(im, shape(ft["geometry"]), tf, is_rural=is_rural)
            if crop is None:
                cache[ck] = {"raw": ""}
                continue
            jobs.append((ck, s, p["poly_idx"], crop))

    print(f"OCR jobs needed: {len(jobs)} (cached={len(cache)}, workers={C.OCR_WORKERS})")
    done = 0
    if jobs:
        def worker(item):
            ck, s, pidx, crop = item
            return ck, _call_glm_ocr(crop)

        with ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            futs = [ex.submit(worker, j) for j in jobs]
            for fut in as_completed(futs):
                ck, raw = fut.result()
                cache[ck] = {"raw": raw.strip()}
                done += 1
                if done % 250 == 0 or done == len(jobs):
                    print(f"  OCR {done}/{len(jobs)} ({time.time() - t0:.1f}s)")
                    with open(C.OCR_CACHE_JSON, "w") as f:
                        json.dump(cache, f)

    with open(C.OCR_CACHE_JSON, "w") as f:
        json.dump(cache, f)

    lab_dir = os.path.join(C.WORK_DIR, "labeled_polys")
    os.makedirs(lab_dir, exist_ok=True)
    tot_f = tot_lot = tot_match = 0
    for s in sheets:
        feats = G.read_geojsonl(C.sheet_raw_polys_path(s))
        vset = valid_by_map.get(s, set())
        out_f = []
        n_lot = n_match = 0
        seen_match = set()
        for ft in feats:
            p = ft["properties"]
            key_sig = f"v2:{s}:{p['poly_idx']}:{p['bbox_px']}:{p['area_px']}"
            hkey = hashlib.md5(key_sig.encode()).hexdigest()[:12]
            ck = f"{s}:{p['poly_idx']}:{hkey}"
            raw = cache.get(ck, {"raw": ""}).get("raw", "")
            lot = _extract_lot(raw, vset)
            p["ocr_raw"] = raw
            p["ocr_lot"] = lot
            p["lot_norm"] = lot
            if lot:
                n_lot += 1
                tot_lot += 1
                if lot in vset:
                    n_match += 1
                    tot_match += 1
                    seen_match.add(lot)
                    p["in_tax_roll"] = True
                else:
                    p["in_tax_roll"] = False
            else:
                p["in_tax_roll"] = False
            tot_f += 1
            out_f.append(ft)
        G.write_geojsonl(os.path.join(lab_dir, f"map_{s}.geojsonl"), out_f)
        print(f"M{s:>3s}: polys={len(out_f):3d}  ocr_lot={n_lot:3d}  in_roll={n_match:3d}  uniq_roll={len(seen_match):3d}/{len(vset):3d}")
    print(f"TOTAL: polys={tot_f}  ocr_lot={tot_lot}  in_roll={tot_match}  elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
