"""OCR Ashland, ME parcel labels from vectorized polygons using local glm-ocr.

Strictly caps concurrency at <= 4 workers against http://localhost:8000/v1/chat/completions
(model: glm-ocr). Uses resumable disk caching in data/ashland/intermediate/ocr_cache.json.

Strategy tuned for James W. Sewall Company 300 dpi 1-bit tax maps:
  * Masks each polygon interior white outside the polygon and erodes slightly so
    dimension ticks & frontage numbers hugging parcel edges disappear.
  * For large rural polygons, detects compact text-like connected-component clusters
    inside the interior (avoiding shrinking a tiny '1' or 'P/O 30-1' into oblivion!).
  * Upsacles small crops (cubic) so digits are sharp and legible.
  * Reconciles raw OCR tokens against the sheet's valid tax-card lot set in tax_roll.json,
    preserving 'P/O <map>-<lot>' continuation labels on timberland border sheets.
"""
from __future__ import annotations
import base64
import concurrent.futures
import html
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

RAW_POLYS_DIR = os.path.join(C.WORK_DIR, "raw_polys")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."
RETRY_PROMPT = (
    "Read the tax parcel lot number (or P/O map-lot like P/O 11-4). "
    "Ignore dimensions ending in ' and street names."
)

_STOP_WORDS = {
    "STREET", "ST", "ROAD", "RD", "AVENUE", "AVE", "LANE", "LN", "DRIVE", "DR",
    "CIRCLE", "CIR", "PLACE", "PL", "HIGHWAY", "ROUTE", "RTE", "EXT", "EXTN",
    "HORSE", "BROOK", "RIVER", "AROOSTOOK", "ALDER", "MUD", "POND", "LAKE",
    "SQUA", "PAN", "TROU", "TROUT", "BLAKE", "BROWN", "CLAYTON", "LITTLE",
    "MACHIAS", "GARFIELD", "MASARDIS", "NASHVILLE", "CASTLE", "HILL", "ASHLAND",
    "PORTAGE", "SHERIDAN", "FRENCHVILLE", "WRIGHTVILLE", "REALTY", "STATION",
    "WATT", "MAIN", "OAK", "BRIDGHAM", "EXCHANGE", "SCHOOL", "CROSS", "PLUM",
    "BUSHEY", "ALLEN", "FARM", "FLORENCE", "COTTAGE", "WALKER", "HAYWARD",
    "DEPOT", "LAGOON", "FOREST", "VIEW", "QUIMBY", "CHURCH", "DESPRES",
    "FENDERSON", "NOWLAND", "RAFFORD", "BELLVILLE", "YORK", "RIDGE", "PRESQUE",
    "ISLE", "BANGOR", "AND", "RAILROAD", "LINE", "TOWN", "MAP", "PARCEL",
    "LEGEND", "SWAMP", "PUBLIC", "SERVICE", "CO", "RW", "ROW", "MILL", "PETERSON",
    "TOTE", "BACK", "CLARK", "SIDING", "FIELD", "NEKOOSA", "HEIDI", "HEWS",
    "TURNER", "STARCH", "FACTORY", "TRAILER", "PARK", "SEWALL", "COMPANY",
}

_PO_RE = re.compile(r"P\s*/?\s*[O0]\s*[-:]?\s*(\d{1,2})\s*[-]\s*(\d{1,3}[A-Z]?)", re.I)
_LOT_RE = re.compile(r"^\d{1,3}(?:[-]\d{1,2})?[A-Z]{0,2}$", re.I)
_LOT_HYPHEN_RE = re.compile(r"^(\d{1,2})-([A-Z]{1,2})$", re.I)


def _clean_text(text: str) -> str:
    s = html.unescape(text or "")
    s = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return s.strip()


def _call_ocr(img: np.ndarray, prompt: str = PROMPT) -> str:
    ok, buf = cv2.imencode(".png", img)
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
        "max_tokens": 48,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(2):
        try:
            with _OPENER.open(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return _clean_text(data["choices"][0]["message"]["content"])
        except Exception as e:
            if attempt == 1:
                return f"__ERR__:{e}"
            time.sleep(0.5)
    return ""


def _scale_crop(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape[:2]
    # Add clean white quiet zone
    crop = cv2.copyMakeBorder(crop, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
    h, w = crop.shape[:2]
    min_side = min(h, w)
    max_side = max(h, w)
    if max_side < 90:
        f = min(4.0, 120.0 / max(min_side, 1))
        crop = cv2.resize(crop, (int(w * f), int(h * f)), interpolation=cv2.INTER_CUBIC)
    elif min_side < 64:
        f = min(3.0, 96.0 / max(min_side, 1))
        crop = cv2.resize(crop, (int(w * f), int(h * f)), interpolation=cv2.INTER_CUBIC)
    elif max_side > 720:
        f = 720.0 / max_side
        crop = cv2.resize(crop, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return crop


def _poly_crops(im: np.ndarray, geom_utm, tf: dict, is_rural: bool) -> list[np.ndarray]:
    """Extract 1-3 tight white-masked interior label crops from a polygon."""
    H, W = im.shape
    polys = list(geom_utm.geoms) if geom_utm.geom_type == "MultiPolygon" else [geom_utm]
    pg = max(polys, key=lambda p: p.area)
    ext_px = G.utm_pts_to_px(np.array(pg.exterior.coords), tf)
    x0 = max(0, int(np.floor(ext_px[:, 0].min())) - 2)
    y0 = max(0, int(np.floor(ext_px[:, 1].min())) - 2)
    x1 = min(W, int(np.ceil(ext_px[:, 0].max())) + 3)
    y1 = min(H, int(np.ceil(ext_px[:, 1].max())) + 3)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return []

    sub = im[y0:y1, x0:x1]
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext_loc = np.rint(ext_px - np.array([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [ext_loc], 255)
    for ir in pg.interiors:
        h_px = G.utm_pts_to_px(np.array(ir.coords), tf)
        h_loc = np.rint(h_px - np.array([x0, y0])).astype(np.int32)
        cv2.fillPoly(mask, [h_loc], 0)

    # Erode slightly to drop border frontage dimensions (e.g., 150', 427.83')
    erode_px = 6 if is_rural else 10
    if min(sub.shape) > erode_px * 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        em = cv2.erode(mask, k)
        if (em > 0).sum() > 200:
            mask = em

    out = np.full_like(sub, 255)
    out[mask > 0] = sub[mask > 0]
    ink = (out < 128).astype(np.uint8)
    if ink.sum() < 15:
        # Retry with weaker erosion if label is right near edge
        em2 = cv2.erode(mask, np.ones((3, 3), np.uint8)) if min(sub.shape) > 10 else mask
        out = np.full_like(sub, 255)
        out[em2 > 0] = sub[em2 > 0]
        ink = (out < 128).astype(np.uint8)
        if ink.sum() < 10:
            return []

    # Remove tiny isolated 1-4 px scanner specks before clustering
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ink)
    clean_ink = np.zeros_like(ink)
    for i in range(1, n_cc):
        a = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if a >= 8 and max(w, h) >= 6 and max(w, h) <= 350:
            clean_ink[cc == i] = 1
    if clean_ink.sum() < 10:
        return []

    # If the polygon itself is compact, check if all clean ink fits in one nice tight box
    ys, xs = np.nonzero(clean_ink)
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    if (bx1 - bx0) <= 650 and (by1 - by0) <= 650:
        pad = 12
        tx0, tx1 = max(0, bx0 - pad), min(out.shape[1], bx1 + pad)
        ty0, ty1 = max(0, by0 - pad), min(out.shape[0], by1 + pad)
        return [_scale_crop(out[ty0:ty1, tx0:tx1])]

    # Otherwise cluster text blobs (dilate horizontally to join multi-char labels like 'P/O 30-1', '52A', '3-H')
    dk = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 19))
    dil = cv2.dilate(clean_ink, dk)
    nd, ld, st, ct = cv2.connectedComponentsWithStats(dil)
    # Score clusters: prefer interior/central, text-like aspect ratio, moderate size (skip long swamp/road lines!)
    # Compute polygon centroid in local coords
    cy_poly, cx_poly = 0.5 * sub.shape[0], 0.5 * sub.shape[1]
    diag = max((sub.shape[0] ** 2 + sub.shape[1] ** 2) ** 0.5, 1.0)
    clusters = []
    for i in range(1, nd):
        cw = int(st[i, cv2.CC_STAT_WIDTH])
        ch = int(st[i, cv2.CC_STAT_HEIGHT])
        if cw < 30 or ch < 20:
            continue
        if cw > 700 or ch > 320:
            continue
        # Ink density inside dilated bbox
        rx0, ry0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
        rx1, ry1 = rx0 + cw, ry0 + ch
        sub_ink = clean_ink[ry0:ry1, rx0:rx1].sum()
        if sub_ink < 30:
            continue
        # Exclude single-line dashes/thin lines
        dist = ((ct[i, 0] - cx_poly) ** 2 + (ct[i, 1] - cy_poly) ** 2) ** 0.5 / diag
        # Height sweet spot for Sewall parcel numbers: ~24-120 px (after 35x19 dilate -> ch ~40-150 px)
        h_bonus = 1.0 if 35 <= ch <= 170 else 0.4
        # Shorter horizontal labels beat long road names
        w_bonus = 1.0 if cw <= 340 else 0.5
        # Prefer interior (distance from mask boundary via rough dist)
        score = h_bonus * w_bonus * (1.2 - dist) * min(1.0, sub_ink / 250.0)
        clusters.append((score, rx0, ry0, rx1, ry1))

    clusters.sort(reverse=True)
    crops = []
    for _, rx0, ry0, rx1, ry1 in clusters[:4]:
        # Re-tighten to clean_ink inside cluster
        csub = clean_ink[ry0:ry1, rx0:rx1]
        cys, cxs = np.nonzero(csub)
        if len(cxs) == 0:
            continue
        pad = 14
        tx0 = max(0, rx0 + int(cxs.min()) - pad)
        tx1 = min(out.shape[1], rx0 + int(cxs.max()) + pad + 1)
        ty0 = max(0, ry0 + int(cys.min()) - pad)
        ty1 = min(out.shape[0], ry0 + int(cys.max()) + pad + 1)
        crops.append(_scale_crop(out[ty0:ty1, tx0:tx1]))
    return crops


def _extract_candidates(raw_text: str) -> list[str]:
    if not raw_text or raw_text.startswith("__ERR__"):
        return []
    out = []
    # Check P/O map-lot first
    for m in _PO_RE.finditer(raw_text):
        mp = str(int(m.group(1)))
        lt = G.norm_lot(m.group(2))
        if lt:
            out.append(f"P/O {mp}-{lt}")
    # Split tokens
    tokens = re.split(r"[\s,;:|]+", raw_text.upper())
    for tok in tokens:
        tok = tok.strip("()[]{}.,\"'`~")
        if not tok:
            continue
        # Drop footage measurements ending in ' or " or degrees
        if "'" in tok or '"' in tok or "°" in tok:
            continue
        if tok in _STOP_WORDS:
            continue
        # Common OCR glitches: 'O' inside number -> '0', 'I'/'l' -> '1' only if needed later
        tok_clean = tok.replace(".", "")
        if _LOT_RE.match(tok_clean) or _LOT_HYPHEN_RE.match(tok_clean):
            out.append(tok_clean)
    return out


def _pick_best_label(candidates: list[str], valid_lots: set[str], sheet: str) -> tuple[str | None, str]:
    """Return (label, match_kind) preferring exact tax-roll hits on this sheet."""
    if not candidates:
        return None, "none"
    # 1. Exact P/O hit
    for c in candidates:
        if c.startswith("P/O "):
            return c, "po"
    # 2. Exact normalized match against this sheet's tax roll
    for c in candidates:
        nc = G.norm_lot(c)
        if nc and nc in valid_lots:
            return nc, "roll_exact"
    # 3. Simple OCR character repairs (O->0, I->1, S->5, B->8)
    tr = str.maketrans({"O": "0", "I": "1", "L": "1", "Z": "2"})
    for c in candidates:
        nc = G.norm_lot(c.translate(tr))
        if nc and nc in valid_lots:
            return nc, "roll_ocrfix"
    # 4. Fallback: first plausible short lot token (e.g. unassessed/exempt/town lot)
    for c in candidates:
        if len(c) <= 6 and re.match(r"^\d", c):
            # Reject likely frontage numbers (e.g. 3+ digits >= 200 if sheet is rural small count)
            m_num = re.match(r"^(\d+)", c)
            num = int(m_num.group(1)) if m_num else 0
            if num <= 200:
                return G.norm_lot(c), "fallback"
    return None, "none"


def main():
    C.ensure_dirs()
    tfs = G.load_transforms()
    roll = json.load(open(C.TAX_ROLL_JSON))
    valid_by_sheet: dict[str, set[str]] = {}
    for r in roll["records"]:
        m = r.get("map")
        lt = G.norm_lot(r.get("lot"))
        if m and lt:
            valid_by_sheet.setdefault(f"{int(m):02d}" if m.isdigit() else m, set()).add(lt)

    cache = json.load(open(C.OCR_CACHE_JSON)) if os.path.exists(C.OCR_CACHE_JSON) else {}
    target_sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS

    # Collect crops per polygon
    tasks = []
    sheet_feats = {}
    for s in target_sheets:
        path = os.path.join(RAW_POLYS_DIR, f"map_{s}.geojsonl")
        if not os.path.exists(path):
            continue
        feats = G.read_geojsonl(path)
        sheet_feats[s] = feats
        im = cv2.imread(C.sheet_img_path(s), cv2.IMREAD_GRAYSCALE)
        tf = tfs[s]
        is_rural = s in C.RURAL_SHEETS
        for ft in feats:
            pid = f"{s}_{ft['properties']['poly_idx']}"
            if pid in cache:
                continue
            if ft["properties"].get("corridor_suspect") and ft["properties"]["area_ac"] < 1.0:
                cache[pid] = {"raw": [], "label": None, "kind": "corridor_skip"}
                continue
            crops = _poly_crops(im, shape(ft["geometry"]), tf, is_rural)
            tasks.append((s, pid, crops))

    print(f"OCR tasks queued: {len(tasks)} polygons across {len(target_sheets)} sheets (cached={len(cache)}, workers={C.OCR_WORKERS})")

    def _run_one(item):
        s, pid, crops = item
        valid_lots = valid_by_sheet.get(s, set())
        raws = []
        cands = []
        for idx, crop in enumerate(crops):
            txt = _call_ocr(crop, PROMPT)
            raws.append(txt)
            cs = _extract_candidates(txt)
            cands.extend(cs)
            # Early stop if we already found an exact tax-roll lot or P/O label!
            lbl, kind = _pick_best_label(cands, valid_lots, s)
            if kind in ("roll_exact", "po"):
                return pid, {"raw": raws, "cands": cands, "label": lbl, "kind": kind}
        # If nothing matched, retry first crop with explicit prompt
        if not cands and crops:
            txt2 = _call_ocr(crops[0], RETRY_PROMPT)
            raws.append(f"[R]{txt2}")
            cands.extend(_extract_candidates(txt2))
        lbl, kind = _pick_best_label(cands, valid_lots, s)
        return pid, {"raw": raws, "cands": cands, "label": lbl, "kind": kind}

    t0 = time.time()
    done = 0
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            for pid, res in ex.map(_run_one, tasks):
                cache[pid] = res
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    dt = time.time() - t0
                    with open(C.OCR_CACHE_JSON, "w") as f:
                        json.dump(cache, f)
                    rate = done / max(dt, 0.1)
                    print(f"  OCR progress: {done}/{len(tasks)} ({rate:.1f} poly/s, {dt:.1f}s)")

    with open(C.OCR_CACHE_JSON, "w") as f:
        json.dump(cache, f)

    kinds = {}
    for s in target_sheets:
        for ft in sheet_feats.get(s, []):
            pid = f"{s}_{ft['properties']['poly_idx']}"
            k = cache.get(pid, {}).get("kind", "missing")
            kinds[k] = kinds.get(k, 0) + 1
    print(f"OCR done! Label kinds: {kinds}")


if __name__ == "__main__":
    main()
