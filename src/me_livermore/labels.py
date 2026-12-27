"""Stage 4 (2026 upgrade): extract parcel labels (lot_id + acreage) per sheet and
refine with local glm-ocr (<= 3 concurrent workers) for unlabeled / unmatched parcels.

Two complementary passes:
  1. `vector+tesseract`: extracts exact PDF vector text spans (for all 27 1-bit AutoCAD
     sheets!) + Tesseract OCR over the cropped face @ 250 DPI -> `<sheet>.labels.json`,
     and assigns to `<sheet>.polys.json` by point-in-polygon.
  2. `glm-ocr` (`--glm`): for every parcel polygon inside a sheet that lacks a clean
     `lot_id` matching a real 2026 CAMA account (or lacks `acreage_label`), crops the
     masked parcel interior (white outside polygon, trimmed to internal ink bbox, capped
     at max 768 px) and queries `http://localhost:8000/v1/chat/completions` (model
     `glm-ocr`) with at most 3 concurrent workers. Results are cached persistently in
     `data/livermore/work/glm_ocr_cache.jsonl` keyed by `(sheet, poly_id, bbox)` so
     re-runs never repeat OCR calls!

Also scrubs any title-block / legend / road-name / adjacent-sheet boilerplate before
parsing lot IDs and acreages.
"""
from __future__ import annotations
import base64
import concurrent.futures
import json
import os
import re
import sys
import threading
import urllib.request
import numpy as np
import cv2
import pymupdf
import pytesseract
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
import config as C

OCR_DPI = 250
GLM_URL = "http://localhost:8000/v1/chat/completions"
GLM_MODEL = "glm-ocr"
GLM_MAX_WORKERS = 3   # HARD CAP: 23 sibling agents share this server
GLM_CACHE = os.path.join(C.WORK_DIR, "glm_ocr_cache.jsonl")

AC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)\b", re.I)
ACMARK_RE = re.compile(r"^[Aa][CcEeGgOo.]{0,2}$")
# Accept lot labels like "12", "12A", "12-1", "12-1A", "20D", "31-3", "6-10", "15-10"
LOTID_RE = re.compile(r"^\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$")
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
# Boilerplate tokens to ignore (title block, adjacent sheet refs, roads, towns, legend)
BAD_WORDS = re.compile(
    r"\b(?:LIVERMORE|FALLS|MAINE|PROPERTY|MAP|SCALE|FEET|LEGEND|PREPARED|"
    r"PHOTOGRAMMETRIC|METHODS|JOHN|ODONNELL|O'DONNELL|ASSOCIATES|AUBURN|"
    r"ADJACENT|SHEET|COMMON|OWNERSHIP|DEVELOPMENT|SCALED|DIMENSION|PARCEL|"
    r"ROAD|RD|LANE|LN|DRIVE|DR|STREET|ST|AVE|WAY|ROUTE|RT|BROOK|POND|STREAM|"
    r"RIVER|ANDROSCOGGIN|HARTFORD|CANTON|TURNER|JAY|LEEDS|CEMETERY|EASEMENT|"
    r"PRIVATE|VIEW|AREA|DRIVE|OLD|BEAR|MOUNTAIN|BUTTER|HILL|TURKEY|SANDERS|"
    r"POLAND|HATHAWAY|GIBBS|MILL|NORLANDS|WATERS|FISH|MEADOW|CENTER|TOLLY|"
    r"WALLY|GODING|LYFORD|ROCKY|HYDE|PELETIER|PELLITIERE|CRASH|PIKE|SOUTH|"
    r"KEITH|FORD|BEALS|CASEY|DIXON|STRICKLAND|FERRY|MARCUS|RED|PINE|M\.L\.|R/W|"
    r"ML|RW|NO|NOT|ON|OR|IN|OF|TO|BY)\b",
    re.I,
)
# Adjacent sheet labels like "R-13", "U-12", "R - 1", "U - 24"
ADJ_SHEET_RE = re.compile(r"^[RU]\s*-\s*\d{1,2}\b", re.I)


def _strip_zeros(seg: str) -> str:
    m = re.match(r"^0*(\d+)([A-Z]*)$", seg)
    return f"{int(m.group(1))}{m.group(2)}" if m else seg


def norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().upper().replace(" ", "")
    s = re.sub(r"[^A-Z0-9\-]", "", s)
    if not s or ADJ_SHEET_RE.match(s):
        return None
    # Strip trailing AC accidentally stuck on
    s = re.sub(r"AC$", "", s)
    if not LOTID_RE.match(s):
        return None
    # Normalize leading zeros per segment
    segs = [_strip_zeros(p) for p in s.split("-")]
    return "-".join(segs)


def _classify(raw):
    is_acmark = [bool(ACMARK_RE.match(r["text"])) for r in raw]
    for r in raw:
        r["kind"] = None
        r["val"] = None
        up = r["text"].upper().replace(",", "")
        m = re.match(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)$", up, re.I)
        if m:
            v = float(m.group(1))
            if 0.01 <= v <= 2000:
                r["kind"], r["val"] = "acreage", v
    for j, r in enumerate(raw):
        if not is_acmark[j]:
            continue
        cand = [
            k for k, rk in enumerate(raw)
            if NUM_RE.match(rk["text"]) and abs(rk["y"] - r["y"]) < max(r["h"], 10) * 1.4
            and 0 < (r["x"] - rk["x"]) < max(r["h"], 10) * 6.5
        ]
        if cand:
            k = min(cand, key=lambda k: r["x"] - raw[k]["x"])
            v = float(raw[k]["text"].replace(",", ""))
            if 0.01 <= v <= 2000:
                raw[k]["kind"], raw[k]["val"] = "acreage", v
    toks = []
    for r in raw:
        if r["kind"] is None:
            up = r["text"].strip().upper().replace(",", "")
            if ADJ_SHEET_RE.match(up) or BAD_WORDS.fullmatch(up):
                continue
            nl = norm_lot(up)
            if nl:
                r["kind"], r["val"] = "lot", nl
            else:
                continue
        toks.append({
            "kind": r["kind"],
            "val": r["val"],
            "raw": r["text"].strip(),
            "x": round(r["x"], 1),
            "y": round(r["y"], 1),
            "src": r.get("src", "ocr"),
        })
    return toks


def vector_tokens(sheet, meta):
    doc = pymupdf.open(C.pdf_path(sheet))
    page = doc[0]
    k = C.RENDER_DPI / 72.0
    fr = meta["frame_px"]
    pad = max(3, int(meta["dpi"] / 100))
    ox, oy = fr[0] + pad, fr[1] + pad
    raw = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            for sp in l["spans"]:
                t = sp["text"].strip()
                if not t:
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                cx = (x0 + x1) / 2 * k - ox
                cy = (y0 + y1) / 2 * k - oy
                h = (y1 - y0) * k
                raw.append({"text": t, "x": cx, "y": cy, "h": h, "src": "vec"})
    doc.close()
    return raw


def ocr_tokens(sheet, meta):
    """Tesseract pass (skipped gracefully if tesseract binary is absent)."""
    import shutil
    if not shutil.which("tesseract"):
        return []
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    fr = meta["frame_px"]
    pad = max(3, int(meta["dpi"] / 100))
    face = gray[fr[1] + pad:fr[3] - pad, fr[0] + pad:fr[2] - pad]
    s = OCR_DPI / meta["dpi"]
    small = cv2.resize(face, (int(face.shape[1] * s), int(face.shape[0] * s)))
    back = meta["dpi"] / OCR_DPI
    data = pytesseract.image_to_data(
        small, config="--psm 11 --oem 1", output_type=pytesseract.Output.DICT
    )
    raw = []
    for i in range(len(data["text"])):
        t = (data["text"][i] or "").strip()
        if not t or float(data["conf"][i]) < 35:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        raw.append({"text": t, "x": (x + w / 2) * back, "y": (y + h / 2) * back, "h": h * back, "src": "tess"})
    return raw


def load_cama_lookup():
    if not os.path.exists(C.TAX_ROLL_JSON):
        return {}
    tr = json.load(open(C.TAX_ROLL_JSON))
    by_sheet = {}
    for a in tr["accounts"]:
        sh = a["sheet"]
        if sh not in by_sheet:
            by_sheet[sh] = {}
        for al in a["lot_aliases"]:
            nl = norm_lot(al)
            if nl:
                by_sheet[sh].setdefault(nl, []).append(a)
        by_sheet[sh].setdefault(a["lot_norm"], []).append(a)
    return by_sheet


def parse_glm_text(text: str, sheet: str, cama_sheet: dict) -> tuple[list[str], float | None]:
    """Extract candidate lot IDs (preferring ones that exist on this sheet in CAMA)
    and optional acreage from glm-ocr text."""
    if not text:
        return [], None
    clean = text.replace("\n", " ").replace("|", " ").replace(",", " ")
    # Extract acreage first
    ac_val = None
    m_ac = AC_RE.search(clean)
    if m_ac:
        v = float(m_ac.group(1))
        if 0.01 <= v <= 2000:
            ac_val = v
    # Scrub adjacent-sheet refs like "R-13", "U - 12", "U-16-24"
    clean_no_adj = re.sub(r"\b[RU]\s*-\s*\d{1,2}(?:\s*-\s*\d+[A-Z]?)?\b", " ", clean, flags=re.I)
    # Scrub acreages and dimensions like "200'", "145.5'", "300±", "60' R/W"
    clean_no_ac = re.sub(r"\d+(?:\.\d+)?\s*(?:AC|A\.?C\.?|ACRES?)\b", " ", clean_no_adj, flags=re.I)
    clean_no_dim = re.sub(r"\b\d+(?:\.\d+)?\s*['′\"±]+", " ", clean_no_ac)
    # Scrub boilerplate words
    clean_no_bp = BAD_WORDS.sub(" ", clean_no_dim)

    raw_cands = re.findall(r"\b(\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?)\b", clean_no_bp.upper())
    lots = []
    seen = set()
    for rc in raw_cands:
        # Ignore bare decimals or huge numbers that came from dimensions
        nl = norm_lot(rc)
        if not nl or nl in seen:
            continue
        if re.match(r"^\d{3,}$", nl) and nl not in cama_sheet:
            continue
        seen.add(nl)
        lots.append(nl)
    # Prioritize lots actually present in CAMA for this sheet!
    matched = [l for l in lots if l in cama_sheet]
    unmatched = [l for l in lots if l not in cama_sheet]
    return matched + unmatched, ac_val


def _call_glm(img_gray: np.ndarray) -> str:
    # Upscale tiny crops so digits are super crisp; cap max side at 768
    h, w = img_gray.shape
    sc = 1.0
    if max(h, w) > 768:
        sc = 768.0 / max(h, w)
    elif max(h, w) < 220:
        sc = min(2.5, 320.0 / max(h, w))
    if abs(sc - 1.0) > 0.05:
        interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
        img_gray = cv2.resize(img_gray, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=interp)
    # Pad white margin
    img_gray = cv2.copyMakeBorder(img_gray, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode(".png", img_gray)
    if not ok:
        return ""
    b64 = base64.b64encode(buf).decode()
    payload = {
        "model": GLM_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Text Recognition:"},
            ],
        }],
        "max_tokens": 96,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        GLM_URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read())
    return (resp["choices"][0]["message"]["content"] or "").strip()


def _parcel_crop(face: np.ndarray, p: dict) -> np.ndarray | None:
    H, W = face.shape
    x, y, bw, bh = p["bbox_px"]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + bw), min(H, y + bh)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    sub = face[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(p["rings"][0], dtype=np.int32) - [x0, y0]
    cv2.fillPoly(mask, [ext], 255)
    for hr in p["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, dtype=np.int32) - [x0, y0]], 0)
    # Slightly erode mask to strip parcel boundary lines so only interior text remains!
    er = cv2.erode(mask, np.ones((7, 7), np.uint8))
    if er.sum() > 200:
        use_mask = er
    else:
        use_mask = mask
    sub[use_mask == 0] = 255
    # Crop tightly around dark ink inside the eroded polygon
    ink_pts = np.where(sub < 170)
    if len(ink_pts[0]) < 15:
        return None
    iy0, iy1 = int(ink_pts[0].min()), int(ink_pts[0].max()) + 1
    ix0, ix1 = int(ink_pts[1].min()), int(ink_pts[1].max()) + 1
    pad = 12
    iy0 = max(0, iy0 - pad); ix0 = max(0, ix0 - pad)
    iy1 = min(sub.shape[0], iy1 + pad); ix1 = min(sub.shape[1], ix1 + pad)
    return sub[iy0:iy1, ix0:ix1]


def assign_to_polys(sheet, toks, cama_sheet):
    pp = os.path.join(C.WORK_DIR, f"{sheet}.polys.json")
    if not os.path.exists(pp):
        return 0, 0
    poly = json.load(open(pp))
    geoms, idx = [], []
    for i, p in enumerate(poly["parcels"]):
        p["lot_id"] = None
        p["acreage_label"] = None
        p["lot_candidates"] = []
        p["ocr_src"] = None
        try:
            g = Polygon(p["rings"][0], p["rings"][1:])
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty and g.area > 0:
                geoms.append(g)
                idx.append(i)
        except Exception:
            pass
    if geoms:
        tree = STRtree(geoms)
        # Prefer vector tokens over tesseract, and CAMA-valid lots over bogus strings
        toks_sorted = sorted(toks, key=lambda t: (0 if t.get("src") == "vec" else 1))
        for t in toks_sorted:
            pt = Point(t["x"], t["y"])
            for j in tree.query(pt):
                gi = idx[int(j)]
                if geoms[int(j)].contains(pt):
                    p = poly["parcels"][gi]
                    if t["kind"] == "acreage":
                        if p["acreage_label"] is None:
                            p["acreage_label"] = t["val"]
                    elif t["kind"] == "lot":
                        nl = norm_lot(str(t["val"]))
                        if nl:
                            if nl not in p["lot_candidates"]:
                                p["lot_candidates"].append(nl)
                            if p["lot_id"] is None:
                                p["lot_id"] = nl
                                p["ocr_src"] = t.get("src", "tess")
                            elif p["lot_id"] not in cama_sheet and nl in cama_sheet:
                                p["lot_id"] = nl
                                p["ocr_src"] = t.get("src", "tess")
                    break
    nlot = sum(1 for p in poly["parcels"] if p.get("lot_id"))
    nac = sum(1 for p in poly["parcels"] if p.get("acreage_label") is not None)
    json.dump(poly, open(pp, "w"))
    return nlot, nac


def labels_sheet(sheet, cama_by_sheet):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    vec = vector_tokens(sheet, meta) if not meta.get("flattened") else []
    ocr = ocr_tokens(sheet, meta)
    vtoks = _classify(vec)
    otoks = _classify(ocr)
    toks = list(vtoks)
    for o in otoks:
        if not any(abs(o["x"] - v["x"]) < 40 and abs(o["y"] - v["y"]) < 40 and o["kind"] == v["kind"] for v in vtoks):
            toks.append(o)
    out = {"sheet": sheet, "n": len(toks), "n_vector": len(vtoks), "n_ocr": len(otoks), "tokens": toks}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.labels.json"), "w") as f:
        json.dump(out, f)
    nlot, nac = assign_to_polys(sheet, toks, cama_by_sheet.get(sheet, {}))
    out["assigned_lot"] = nlot
    out["assigned_ac"] = nac
    return out


def run_glm_pass(sheets: list[str], cama_by_sheet: dict):
    # Load cache
    cache = {}
    if os.path.exists(GLM_CACHE):
        with open(GLM_CACHE) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    cache[r["ck"]] = r["text"]

    # Build list of parcels needing glm-ocr (skip huge blank margins > 400 ac on R sheets)
    tasks = []
    sheet_polys = {}
    for s in sheets:
        pp = os.path.join(C.WORK_DIR, f"{s}.polys.json")
        if not os.path.exists(pp):
            continue
        poly = json.load(open(pp))
        sheet_polys[s] = poly
        cama_s = cama_by_sheet.get(s, {})
        max_ac = 350.0 if s.startswith("R") else 60.0
        for pi, p in enumerate(poly["parcels"]):
            if p["area_acres_scale"] > max_ac:
                continue
            lid = p.get("lot_id")
            ac = p.get("acreage_label")
            need = (lid is None) or (lid not in cama_s) or (ac is None and s.startswith("R"))
            if not need:
                continue
            bb = p["bbox_px"]
            ck = f"{s}|{p['id']}|{bb[0]},{bb[1]},{bb[2]},{bb[3]}"
            tasks.append((s, pi, ck))

    print(f"GLM-OCR pass: {len(tasks)} parcels to inspect ({sum(1 for _,_,ck in tasks if ck in cache)} cached)", flush=True)
    # Process sheet by sheet so we only hold one raster in RAM at a time
    by_sh = {}
    for s, pi, ck in tasks:
        by_sh.setdefault(s, []).append((pi, ck))

    lock = threading.Lock()
    n_calls = 0
    n_improved = 0
    with open(GLM_CACHE, "a") as fcache:
        for s in sheets:
            items = by_sh.get(s)
            if not items:
                continue
            meta = json.load(open(os.path.join(C.RASTER_DIR, f"{s}.frame.json")))
            fr = meta["frame_px"]
            pad = max(3, int(meta["dpi"] / 100))
            gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{s}.png"), cv2.IMREAD_GRAYSCALE)
            face = gray[fr[1] + pad:fr[3] - pad, fr[0] + pad:fr[2] - pad]
            poly = sheet_polys[s]
            cama_s = cama_by_sheet.get(s, {})

            todo = []
            for pi, ck in items:
                if ck in cache:
                    txt = cache[ck]
                    _apply_glm_result(poly["parcels"][pi], txt, s, cama_s)
                else:
                    crop = _parcel_crop(face, poly["parcels"][pi])
                    if crop is not None:
                        todo.append((pi, ck, crop))

            def worker(item):
                pi, ck, crop = item
                try:
                    txt = _call_glm(crop)
                except Exception as e:
                    txt = ""
                return pi, ck, txt

            if todo:
                with concurrent.futures.ThreadPoolExecutor(max_workers=GLM_MAX_WORKERS) as ex:
                    for pi, ck, txt in ex.map(worker, todo):
                        with lock:
                            cache[ck] = txt
                            fcache.write(json.dumps({"ck": ck, "text": txt}) + "\n")
                            n_calls += 1
                            if n_calls % 50 == 0:
                                fcache.flush()
                        if _apply_glm_result(poly["parcels"][pi], txt, s, cama_s):
                            n_improved += 1

            json.dump(poly, open(os.path.join(C.WORK_DIR, f"{s}.polys.json"), "w"))
            nlot = sum(1 for p in poly["parcels"] if p.get("lot_id"))
            nmatch = sum(1 for p in poly["parcels"] if p.get("lot_id") in cama_s)
            print(f"  {s:4}: total={len(poly['parcels']):3d} lot_id={nlot:3d} cama_hit={nmatch:3d} (todo={len(todo)})", flush=True)
    print(f"GLM-OCR done: {n_calls} API calls, {n_improved} parcels improved", flush=True)


def _apply_glm_result(p: dict, txt: str, sheet: str, cama_s: dict) -> bool:
    if not txt:
        return False
    p["glm_text"] = txt[:240]
    lots, ac = parse_glm_text(txt, sheet, cama_s)
    changed = False
    for nl in lots:
        if nl not in p.setdefault("lot_candidates", []):
            p["lot_candidates"].append(nl)
    if lots:
        best = lots[0]
        cur = p.get("lot_id")
        if cur is None or (cur not in cama_s and best in cama_s):
            p["lot_id"] = best
            p["ocr_src"] = "glm"
            changed = True
    if ac is not None and p.get("acreage_label") is None:
        p["acreage_label"] = ac
        changed = True
    return changed


def main():
    args = sys.argv[1:]
    do_glm = "--glm" in args
    only_glm = "--only-glm" in args
    sheets = [a for a in args if not a.startswith("--")] or C.PARCEL_SHEETS
    cama = load_cama_lookup()
    if not only_glm:
        for s in sheets:
            o = labels_sheet(s, cama)
            print(
                f"{s:5} tokens={o['n']:4d} (vec {o['n_vector']:3d} / ocr {o['n_ocr']:4d})  "
                f"assigned lot={o['assigned_lot']} ac={o['assigned_ac']}",
                flush=True,
            )
    if do_glm or only_glm:
        run_glm_pass(sheets, cama)


if __name__ == "__main__":
    main()
