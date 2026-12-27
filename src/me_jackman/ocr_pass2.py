"""Pass-2 targeted glm-ocr on unlabeled or non-roll-matching basins using eroded center crops.

Boundary dimensions (e.g. 250', 475', 260') hug polygon edges and caused glm-ocr to burn
tokens on dimensions instead of reading the centered lot number. Pass 2:
  1. Keeps every Pass-1 result that already matches the 2026 tax roll (or P/O cross-sheet lot).
  2. For remaining basins, erodes inward to strip perimeter dimension text (adaptive to basin
     half-width) and sends crisp native 300-DPI crops up to 1024 px.
  3. Also sends an un-eroded tight 1024-px crop if the eroded crop is blank.
  4. Upgrades label parsing to recover glued digits (e.g. '9-71261' -> '9-7') and LaTeX-wrapped
     numbers (e.g. '^{9-9}').

Strictly capped at <= 4 workers (C.OCR_WORKERS = 4).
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
import ocr_labels as OL

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT = "Text Recognition:\nPreserve spaces and line breaks."


def _clean_latex(s: str) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'").replace("\u2032", "'")
    s = s.replace("^{", " ").replace("_{", " ").replace("{", " ").replace("}", " ")
    s = s.replace("\\mathrm", " ").replace("\\prime", "'").replace("$$", " ").replace("$", " ")
    return s.strip()


def smart_normalize(raw: str, default_map: str, expected_lots: set[str]) -> tuple[str | None, str | None, bool]:
    txt = _clean_latex(raw)
    if not txt:
        return None, None, False
    m_pm = re.search(r"PART\s+OF\s+MAP\s+(\d{1,2})\s+LOT\s+([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_pm:
        tm = str(int(m_pm.group(1)))
        lr = m_pm.group(2).upper().strip("-")
        if 1 <= int(tm) <= 15 and lr:
            return tm, OL._norm_segs(lr), True
    m_po = re.search(r"P\s*/?\s*[O0]\.?\s*(\d{1,2})\s*[-–—]\s*([0-9]+[A-Z0-9-]*)", txt, re.I)
    if m_po:
        tm = str(int(m_po.group(1)))
        lr = m_po.group(2).upper().strip("-")
        if 1 <= int(tm) <= 15 and lr:
            return tm, OL._norm_segs(lr), True

    cands = []
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for lidx, ls in enumerate(lines):
        ls_nodim = re.sub(r"\d+(?:\.\d+)?\s*['`′\"]\s*[±+-]*", " ", ls)
        for tok in re.split(r"[\s,;]+", ls_nodim):
            t = tok.strip("()[].,:;'\"+-\\").upper()
            if not t or t in OL.STOP_WORDS:
                continue
            if not any(ch.isdigit() for ch in t):
                continue
            if re.match(r"^\d+\.\d+$", t):
                continue
            # Direct match
            if re.match(r"^\d{1,3}[A-Z]?(?:-[A-Z0-9]+)*$", t):
                nt = OL._norm_segs(t)
                if nt in expected_lots:
                    cands.append((2, 1 if "-" in nt else 0, 1 if re.search(r"[A-Z]", nt) else 0, -lidx, len(nt), nt))
                elif not (re.match(r"^\d+$", nt) and int(nt) > 150):
                    cands.append((0, 1 if "-" in nt else 0, 1 if re.search(r"[A-Z]", nt) else 0, -lidx, -len(nt), nt))
            # Prefix recovery for glued dimension tokens like "9-71261" or "21-35363.8"
            if "-" in t:
                t_base = t.split(".")[0]
                for el in expected_lots:
                    if "-" in el and t_base.startswith(el) and len(t_base) > len(el):
                        # Next char must be digit (glued dim) not '-' (sub-lot)
                        if t_base[len(el)].isdigit():
                            cands.append((1, 1, 0, -lidx, len(el), el))

    if not cands:
        return None, None, False
    cands.sort(reverse=True)
    return default_map, cands[0][5], False


def call_glm(crop_bgr: np.ndarray) -> str:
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
        "max_tokens": 64,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except Exception:
        return ""


def crop_interior(full_gray: np.ndarray, poly: dict, erode_frac: float = 0.25, max_dim: int = 1024) -> np.ndarray | None:
    H, W = full_gray.shape
    scale_up = 1.0 / C.WORK_DOWNSCALE
    bx0, by0, bx1, by1 = [int(round(v * scale_up)) for v in poly["bbox"]]
    pad = 12
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(W, bx1 + pad), min(H, by1 + pad)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return None
    sub = full_gray[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array([[int(round(px * scale_up)) - x0, int(round(py * scale_up)) - y0] for px, py in poly["rings"][0]], dtype=np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        hp = np.array([[int(round(px * scale_up)) - x0, int(round(py * scale_up)) - y0] for px, py in hr], dtype=np.int32)
        if abs(cv2.contourArea(hp)) > 80000:
            cv2.fillPoly(mask, [hp], 0)

    if erode_frac > 0:
        dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        mx = float(dt.max())
        if mx > 30:
            thresh = min(max(12.0, mx * erode_frac), 95.0)
            em = (dt >= thresh).astype(np.uint8) * 255
            # Only use eroded mask if it still has ink inside
            if int(((sub < 200) & (em > 0)).sum()) >= 8:
                mask = em
            else:
                # Try gentler erosion to drop thin border ticks
                em2 = (dt >= max(6.0, mx * 0.12)).astype(np.uint8) * 255
                if int(((sub < 200) & (em2 > 0)).sum()) >= 8:
                    mask = em2

    masked = np.full_like(sub, 255)
    masked[mask > 0] = sub[mask > 0]
    if int((masked < 200).sum()) < 6:
        return None
    ys, xs = np.where(masked < 200)
    ix0, iy0 = max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20)
    ix1, iy1 = min(masked.shape[1], int(xs.max()) + 21), min(masked.shape[0], int(ys.max()) + 21)
    crop = masked[iy0:iy1, ix0:ix1]
    h, w = crop.shape
    if max(h, w) < 120:
        sc = min(4.0, 200.0 / max(h, w, 1))
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_CUBIC)
    elif max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    crop = cv2.copyMakeBorder(crop, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def run_sheet(map_id: str, workers: int = 4):
    raw_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.raw_polys.json")
    ocr_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.ocr.json")
    exp_path = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.expected_roll.json")
    exp_lots = set(json.load(open(exp_path))["lots"].keys()) if os.path.exists(exp_path) else set()
    polys = json.load(open(raw_path))["polys"]
    ocr_doc = json.load(open(ocr_path))
    results = ocr_doc["results"]

    # First re-parse ALL existing Pass-1 raw texts with smart_normalize (free & instant!)
    upgraded_parse = 0
    for pid, rec in results.items():
        if rec.get("lot") and rec.get("target_map") == map_id and rec["lot"] in exp_lots:
            continue
        if rec.get("is_po"):
            continue
        tm, lot, is_po = smart_normalize(rec.get("raw", ""), map_id, exp_lots)
        if lot and (is_po or lot in exp_lots):
            results[pid] = {"raw": rec["raw"], "target_map": tm, "lot": lot, "is_po": is_po}
            upgraded_parse += 1

    # Now queue Pass-2 eroded interior OCR for any kept basin still not matched to roll (skip inset cutout labels)
    full_gray = cv2.imread(C.sheet_full_path(map_id), cv2.IMREAD_GRAYSCALE)
    cutout_re = re.compile(r"^\s*M[0-9IO]{1,2}\s*$", re.I)
    jobs = []
    for p in polys:
        if p["drop"]:
            continue
        sid = str(p["id"])
        rec = results.get(sid, {})
        if rec.get("lot") and (rec.get("is_po") or (rec.get("target_map") == map_id and rec["lot"] in exp_lots)):
            continue
        if cutout_re.match(rec.get("raw", "")):
            continue
        # Only re-OCR plausible parcels (>= 0.03 ac rural, >= 0.01 ac village)
        if p["calc_acres_utm"] < (0.03 if C.MAP_KIND[map_id] == "rural" else 0.01):
            continue
        crop = crop_interior(full_gray, p, erode_frac=0.30, max_dim=1024)
        if crop is not None:
            jobs.append((sid, crop))

    upgraded_ocr = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
        futs = {ex.submit(call_glm, crop): sid for sid, crop in jobs}
        for fut in concurrent.futures.as_completed(futs):
            sid = futs[fut]
            raw = fut.result()
            tm, lot, is_po = smart_normalize(raw, map_id, exp_lots)
            old = results.get(sid, {})
            if lot and (is_po or lot in exp_lots):
                results[sid] = {"raw": raw.strip(), "target_map": tm, "lot": lot, "is_po": is_po}
                upgraded_ocr += 1
            elif not old.get("lot") and lot:
                results[sid] = {"raw": raw.strip(), "target_map": tm, "lot": lot, "is_po": is_po}

    with open(ocr_path, "w") as f:
        json.dump(ocr_doc, f, indent=2)
    hits = {v["lot"] for v in results.values() if v.get("lot") and v.get("target_map") == map_id and v["lot"] in exp_lots}
    print(f"Pass2 M{int(map_id):2d}: jobs={len(jobs):3d} +parse={upgraded_parse:2d} +ocr={upgraded_ocr:2d} unique_roll_hits={len(hits):3d}/{len(exp_lots):3d}", flush=True)


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    for m in targets:
        run_sheet(m, workers=min(C.OCR_WORKERS, 4))


if __name__ == "__main__":
    main()
