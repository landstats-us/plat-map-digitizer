"""OCR lot labels inside extracted Mexico, ME parcel polygons using local glm-ocr (<= 4 workers).

Masks each polygon's interior so neighboring lot numbers never leak in, strips
outer black border ink, crops tightly to the interior ink (or full polygon if
compact), calls local glm-ocr (`Text Recognition:`), and parses candidate lot IDs
plus `P/O <map>-<lot>` cross-sheet continuation tags against tax_roll_2023.json.
"""
from __future__ import annotations
import base64
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
import requests
import config as C

# Hard safety cap per instructions
MAX_WORKERS = min(4, C.OCR_WORKERS)

PO_RE = re.compile(r"\bP\s*/?\s*[O0]\s*(\d{1,2})\s*[-/]\s*([0-9]+[A-Z]*(?:[-/][0-9A-Z]+)*)\b", re.I)
DIM_RE = re.compile(r"^\d+(?:\.\d+)?\s*['’\"′±]+$|\b\d+(?:\.\d+)?\s*(?:FT|FEET|AC|ACRES?)\b", re.I)
LOT_TOK_RE = re.compile(r"\b(\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?)\b", re.I)
ROAD_STOP = {
    "RD", "ROAD", "ST", "STREET", "AVE", "AVENUE", "LN", "LANE", "DR", "DRIVE",
    "WAY", "RTE", "ROUTE", "BROOK", "RIVER", "POND", "HILL", "TERRACE", "HIGHLAND",
    "BACK", "KINGDOM", "SWIFT", "ANDROSCOGGIN", "WEBB", "ROXBURY", "MAIN", "CROSS",
    "BRIDGE", "GRANITE", "PINE", "MAPLE", "ORCHARD", "KIMBALL", "WHITMAN", "GLEASON",
    "POPLAR", "MITCHEL", "MITCHELL", "CHASE", "PARTRIDGE", "PERU", "RUMFORD", "DIXFIELD",
    "CARTHAGE", "MEXICO", "RIDLONVILLE", "TRANSMISSION", "LINE", "AIRFIELD", "CEMETERY",
    "RESERVOIR", "TOWN", "OF", "N", "S", "E", "W", "LOT", "NO", "P", "O", "PO",
}


def call_glm_ocr(img_gray: np.ndarray, timeout: int = 30) -> str:
    ok, buf = cv2.imencode(".png", img_gray)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Text Recognition:"},
            ],
        }],
        "max_tokens": 128,
        "temperature": 0.0,
    }
    for attempt in range(3):
        try:
            r = requests.post(C.OCR_URL, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return ""


def _build_crop(im: np.ndarray, rec: dict, max_dim: int = 640, min_dim: int = 192) -> tuple[np.ndarray | None, int]:
    """Return tightly masked grayscale crop of polygon interior text (pure white outside)."""
    x0, y0, x1, y1 = rec["bbox"]
    H, W = im.shape
    ix0, iy0 = max(0, int(math.floor(x0)) - 2), max(0, int(math.floor(y0)) - 2)
    ix1, iy1 = min(W, int(math.ceil(x1)) + 2), min(H, int(math.ceil(y1)) + 2)
    bw, bh = ix1 - ix0, iy1 - iy0
    if bw < 8 or bh < 8:
        return None, 0

    sub = im[iy0:iy1, ix0:ix1].copy()
    mask = np.zeros((bh, bw), dtype=np.uint8)
    ext = np.rint(np.array(rec["ext"]) - np.array([ix0, iy0])).astype(np.int32)
    cv2.fillPoly(mask, [ext], 255)
    for hring in rec.get("holes") or []:
        hp = np.rint(np.array(hring) - np.array([ix0, iy0])).astype(np.int32)
        cv2.fillPoly(mask, [hp], 0)

    # Erode mask slightly so outer parcel ink lines are erased!
    er_k = 3 if min(bw, bh) >= 24 else 1
    if er_k > 1:
        mask = cv2.erode(mask, np.ones((er_k, er_k), np.uint8))
    sub[mask == 0] = 255

    # Count dark interior ink pixels
    ink_px = int((sub < 170).sum())
    if ink_px < 12:
        return None, 0

    # Crop tightly around the ink bounding box (removes huge empty rural margins!)
    ys, xs = np.where(sub < 170)
    tx0, tx1 = max(0, int(xs.min()) - 12), min(bw, int(xs.max()) + 12)
    ty0, ty1 = max(0, int(ys.min()) - 12), min(bh, int(ys.max()) + 12)
    tight = sub[ty0:ty1, tx0:tx1]
    th, tw = tight.shape

    # If the tight crop is huge (a rural lot with distant dimension ticks on opposite edges),
    # find the central / thickest bold blob (lot numbers are thicker & darker than ticks!)
    if max(th, tw) > 1000:
        # Compute ink thickness via distance transform on binary ink
        ib = (tight < 170).astype(np.uint8)
        dil = cv2.dilate(ib, np.ones((19, 19), np.uint8))
        n, lbls, stats, cents = cv2.connectedComponentsWithStats(dil)
        best = None
        best_score = -1.0
        for i in range(1, n):
            sx, sy, sw, sh, sa = stats[i]
            if sa < 150:
                continue
            # Ignore huge skinny strips along edges (probably leftover border line)
            if max(sw, sh) > 600 and min(sw, sh) < 60:
                continue
            comp_ink = ib[sy:sy + sh, sx:sx + sw] & (lbls[sy:sy + sh, sx:sx + sw] == i)
            # Density of dark ink * proximity to polygon center
            dens = float(comp_ink.sum())
            dist_c = math.hypot((sx + sw * 0.5) - tw * 0.5, (sy + sh * 0.5) - th * 0.5)
            # Favor compact bold clusters near middle (lot numbers like 12, 18A, 16-24)
            aspect = max(sw, sh) / max(min(sw, sh), 1.0)
            if aspect > 6.0:
                continue
            score = dens / (1.0 + 0.002 * dist_c)
            if score > best_score:
                best_score = score
                best = (max(0, sx - 12), max(0, sy - 12), min(tw, sx + sw + 12), min(th, sy + sh + 12))
        if best is not None:
            tight = tight[best[1]:best[3], best[0]:best[2]]
            th, tw = tight.shape

    # Pad slightly with white border and resize nicely for glm-ocr
    pad = 12
    tight = np.pad(tight, pad, mode="constant", constant_values=255)
    th, tw = tight.shape
    if max(th, tw) > max_dim:
        sc = max_dim / max(th, tw)
        tight = cv2.resize(tight, (max(1, int(tw * sc)), max(1, int(th * sc))), interpolation=cv2.INTER_AREA)
    elif max(th, tw) < min_dim:
        sc = min(3.0, min_dim / max(th, tw))
        tight = cv2.resize(tight, (max(1, int(tw * sc)), max(1, int(th * sc))), interpolation=cv2.INTER_CUBIC)
    return tight, ink_px


def parse_ocr_label(text: str, sheet: str, roll_lots: set[str], all_roll_pids: set[str]) -> dict:
    """Extract best lot label (or P/O cross-sheet reference) from raw OCR text."""
    if not text:
        return {"label": None, "po_ref": None, "candidates": []}
    cleaned = text.replace("\n", " ").replace("$", "").strip()
    # Check P/O continuation first (e.g., "P/O 11-3", "P/O 16-12")
    m_po = PO_RE.search(cleaned)
    if m_po:
        pmap = str(int(m_po.group(1)))
        plot = m_po.group(2).upper().replace("/", "-")
        pid = f"{pmap}-{plot}"
        return {"label": pid, "po_ref": pid, "candidates": [pid], "in_roll": pid in all_roll_pids}

    # Remove dimension tokens (e.g., 367.19', 150', 246")
    toks = []
    for raw_tok in re.split(r"[\s,;:|]+", cleaned):
        t = raw_tok.strip().strip(".,;()[]")
        if not t:
            continue
        if "'" in t or "’" in t or '"' in t or "′" in t or "±" in t:
            continue
        if t.upper() in ROAD_STOP:
            continue
        if re.match(r"^\d+\.\d+$", t):
            continue  # decimal dimension missing apostrophe
        if re.match(r"^\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$", t, re.I):
            toks.append(t.upper())

    # Prefer exact matches in this sheet's roll_lots!
    hits = [t for t in toks if t in roll_lots]
    if hits:
        return {"label": hits[0], "po_ref": None, "candidates": toks, "in_roll": True}
    # Check hyphenless/leading-zero variants
    for t in toks:
        t2 = re.sub(r"^0+(\d)", r"\1", t)
        if t2 in roll_lots:
            return {"label": t2, "po_ref": None, "candidates": toks, "in_roll": True}
    return {"label": toks[0] if toks else None, "po_ref": None, "candidates": toks, "in_roll": False}


def ocr_sheet(sheet: str, roll_lots_by_map: dict[str, set[str]], all_roll_pids: set[str], force: bool = False):
    out_path = os.path.join(C.OCR_DIR, f"s{int(sheet):02d}_ocr.json")
    if os.path.exists(out_path) and not force:
        d = json.load(open(out_path))
        print(f"s{int(sheet):02d}: cached ({len(d)} items)")
        return d

    px_path = os.path.join(C.VECTORS_DIR, f"s{int(sheet):02d}_px.json")
    px_recs = json.load(open(px_path))
    im = cv2.imread(os.path.join(C.RENDERS_DIR, f"s{int(sheet):02d}.png"), cv2.IMREAD_GRAYSCALE)
    roll_lots = roll_lots_by_map.get(sheet, set())

    jobs = []
    skipped = {}
    for rec in px_recs:
        fid = rec["fid"]
        if rec.get("is_road_cand") or rec.get("is_water_cand"):
            skipped[fid] = {"fid": fid, "raw_text": "", "label": None, "po_ref": None,
                            "candidates": [], "in_roll": False, "skipped": "road_or_water"}
            continue
        crop, ink_px = _build_crop(im, rec)
        if crop is None:
            skipped[fid] = {"fid": fid, "raw_text": "", "label": None, "po_ref": None,
                            "candidates": [], "in_roll": False, "skipped": "no_ink"}
            continue
        jobs.append((fid, crop, ink_px))

    t0 = time.time()
    results = dict(skipped)

    def _run(job):
        fid, crop, ink_px = job
        txt = call_glm_ocr(crop)
        parsed = parse_ocr_label(txt, sheet, roll_lots, all_roll_pids)
        return fid, {"fid": fid, "ink_px": ink_px, "raw_text": txt, **parsed}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for fut in as_completed(futs):
            fid, res = fut.result()
            results[fid] = res

    ordered = [results[rec["fid"]] for rec in px_recs]
    with open(out_path, "w") as f:
        json.dump(ordered, f, indent=2)

    n_lbl = sum(1 for r in ordered if r.get("label"))
    n_roll = sum(1 for r in ordered if r.get("in_roll"))
    n_po = sum(1 for r in ordered if r.get("po_ref"))
    dt = time.time() - t0
    print(f"s{int(sheet):02d}: OCR {len(jobs):3d} faces in {dt:5.1f}s -> labeled={n_lbl}, in_roll={n_roll}/{len(roll_lots)}, po={n_po}")
    return ordered


def main():
    C.ensure_dirs()
    force = "--force" in sys.argv
    sheets = [a for a in sys.argv[1:] if not a.startswith("-")] or C.ALL_SHEETS
    roll = json.load(open(C.TAX_ROLL_JSON))
    roll_lots_by_map: dict[str, set[str]] = {}
    all_pids = set()
    for a in roll["accounts"]:
        if a.get("map") and a.get("lot"):
            roll_lots_by_map.setdefault(str(a["map"]), set()).add(a["lot"].upper())
            all_pids.add(a["parcelid"].upper())
    for s in sheets:
        ocr_sheet(s, roll_lots_by_map, all_pids, force=force)


if __name__ == "__main__":
    main()
