"""Stage 4: Read lot labels (and 911 house numbers) inside every extracted polygon.

Uses a two-tier pipeline:
  1. Fast masked-polygon Tesseract pass (--psm 11) matching both regular lot numbers
     (e.g. '16A', '9F', 'P/O 6-1') and 911 house numbers against the 2026 RE commitment book.
  2. Local glm-ocr (http://localhost:8000/v1/chat/completions, model='glm-ocr', capped at
     <= 4 workers) for any unmatched/ambiguous polygon that has ink inside it.

Saves:
  data/portagelake/work/map_<sheet>.labels.json
"""
from __future__ import annotations
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import urllib.request
import cv2
import numpy as np
import pytesseract
import config as C
from parse_tax_roll import normalize_lot_token

GLM_URL = "http://localhost:8000/v1/chat/completions"
GLM_MODEL = "glm-ocr"
GLM_WORKERS = 4  # strictly capped <= 4

PO_RE = re.compile(r"\bP\s*/\s*[O0]\s*(\d+[A-Z]?)\s*[-–]\s*(\d+[A-Z]?)\b", re.I)
HOUSE_RE = re.compile(r"\b(\d{1,4})\b")
LOT_RE = re.compile(r"\b(\d{1,3}(?:[-–][A-Z]|[A-Z])?)\b", re.I)
SKIP_WORDS = {"ROAD", "RD", "STREET", "ST", "AVE", "AVENUE", "DRIVE", "DR", "COURT", "CT",
              "LANE", "LN", "PORTAGE", "LAKE", "MAP", "TOWN", "OF", "MAINE", "STATE", "DOT",
              "ROW", "MPS", "CO", "WEST", "COTTAGE", "HAYWARD", "FISH", "RIVER", "BROOK",
              "RIGHT", "WAY", "NORTH", "SOUTH", "EAST", "GARAGE", "LOTS", "CAMPING", "BEACH"}


def build_tax_roll_index(sheet: str, tax_roll: dict):
    """Build valid lot-key dict and 911 house-number -> lot-key dict for a given map sheet."""
    valid_lots = {}  # normalized lot token (e.g. '12A') -> list of accounts
    house_to_lot = {}  # house_num str (e.g. '752') -> list of (lot_tok, acct)
    for r in tax_roll["records"]:
        for key in r["canonical_keys"]:
            m, _, tok = key.partition("-")
            if m != sheet:
                continue
            valid_lots.setdefault(tok, []).append(r)
            situs = r.get("situs_addr") or ""
            hm = re.match(r"^(\d+[A-Z]?)\s+", situs.strip().upper())
            if hm:
                hnum = re.sub(r"[A-Z]+$", "", hm.group(1))
                house_to_lot.setdefault(hnum, []).append((tok, r["account"]))
    # On Map 3 & 9, P/O 6-1 refers to Map 6 Lot 1!
    return valid_lots, house_to_lot


def crop_polygon_image(img: np.ndarray, poly: dict, pad: int = 8) -> tuple[np.ndarray, int]:
    """Return white-masked grayscale crop of polygon interior (returns crop, ink_frac)."""
    H, W = img.shape
    bx, by, bw, bh = poly["bbox_px"]
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(W, bx + bw + pad)
    y1 = min(H, by + bh + pad)
    sub = img[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    ext = np.array(poly["rings"][0], dtype=np.int32) - np.array([x0, y0])
    cv2.fillPoly(mask, [ext], 255)
    for hr in poly["rings"][1:]:
        cv2.fillPoly(mask, [np.array(hr, dtype=np.int32) - np.array([x0, y0])], 0)
    # Erode mask slightly (2-4 px) so outer parcel linework doesn't confuse OCR
    k = 3 if min(bw, bh) > 40 else 1
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    sub[mask == 0] = 255
    ink_px = int(((sub < 160) & (mask > 0)).sum())
    ink_frac = float(ink_px) / max(1, int((mask > 0).sum()))
    # Resize for OCR speed & clarity
    h, w = sub.shape
    if max(h, w) > 1200:
        sc = 1200.0 / max(h, w)
        sub = cv2.resize(sub, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    elif max(h, w) < 120:
        sc = 2.5 if max(h, w) < 60 else 2.0
        sub = cv2.resize(sub, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_CUBIC)
    return sub, ink_px


def parse_candidates(text: str, sheet: str, valid_lots: dict, house_to_lot: dict) -> dict:
    """Interpret OCR text into (lot, po_ref, house_hit, raw_tokens)."""
    txt = text.upper().replace("\n", " ")
    # Check P/O X-Y first (cross-sheet multi-part timberlands!)
    pm = PO_RE.search(txt)
    if pm:
        po_ref = f"{int(pm.group(1))}-{normalize_lot_token(pm.group(2))}"
        return {"lot": None, "po_ref": po_ref, "match_via": "po_ref", "tokens": [po_ref]}

    tokens = re.findall(r"[A-Za-z0-9]+(?:[-–][A-Za-z0-9]+)?", txt)
    tokens_clean = [t for t in tokens if t not in SKIP_WORDS and len(t) <= 8]

    # Prefer exact lot token hits!
    lot_hits = []
    house_hits = []
    for t in tokens_clean:
        tn = normalize_lot_token(t.replace("–", "-"))
        if tn in valid_lots:
            lot_hits.append(tn)
        if t.isdigit() and t in house_to_lot:
            for lt, acct in house_to_lot[t]:
                house_hits.append((t, lt))

    if len(set(lot_hits)) == 1:
        return {"lot": lot_hits[0], "po_ref": None, "match_via": "lot_exact", "tokens": tokens_clean}
    if house_hits:
        # Intersect with lot_hits if multiple
        h_lots = [lt for _, lt in house_hits]
        inter = set(lot_hits) & set(h_lots)
        if len(inter) == 1:
            return {"lot": next(iter(inter)), "po_ref": None, "match_via": "lot+house", "tokens": tokens_clean}
        if len(set(h_lots)) == 1:
            return {"lot": h_lots[0], "po_ref": None, "match_via": "house_911", "tokens": tokens_clean}
    if lot_hits:
        # Return shortest/first plausible lot hit
        return {"lot": lot_hits[0], "po_ref": None, "match_via": "lot_multi", "tokens": tokens_clean}

    # Check common OCR digit confusions for single-token lot label (e.g. 'O'->'0', 'I'/'l'->'1', 'S'->'5')
    # Only for short numeric+letter tokens
    for t in tokens_clean:
        if len(t) <= 4:
            t_fix = t.replace("O", "0").replace("I", "1").replace("L", "1")
            tn = normalize_lot_token(t_fix)
            if tn in valid_lots:
                return {"lot": tn, "po_ref": None, "match_via": "lot_fuzzy", "tokens": tokens_clean}

    # Fallback raw numeric lot label (for exempt/unmatched parcels like DOT, Forest Service, Map 3/9)
    nums = [t for t in tokens_clean if re.match(r"^\d{1,3}[A-Z]?$", t)]
    return {"lot": nums[0] if nums else None, "po_ref": None, "match_via": "raw" if nums else "none", "tokens": tokens_clean}


def call_glm_ocr(crop: np.ndarray, timeout: int = 25) -> str:
    _, buf = cv2.imencode(".png", crop)
    b64 = base64.b64encode(buf).decode()
    body = json.dumps({
        "model": GLM_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Transcribe only the exact numbers and short text visible in this tax map parcel image, separated by spaces. Output nothing else."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 64,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(GLM_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return (data["choices"][0]["message"]["content"] or "").strip()


def ocr_sheet(sheet: str, tax_roll: dict, use_glm: bool = True) -> dict:
    polys_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    pdata = json.load(open(polys_path))
    img = cv2.imread(C.rendered_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    valid_lots, house_to_lot = build_tax_roll_index(sheet, tax_roll)

    # First pass: fast Tesseract on every polygon with ink
    results = {}
    glm_queue = []
    for p in pdata["parcels"]:
        pid = p["id"]
        crop, ink_px = crop_polygon_image(img, p)
        if ink_px < 15:
            results[str(pid)] = {"lot": None, "po_ref": None, "match_via": "blank", "raw": "", "verified": False}
            continue
        # Run tesseract sparse text
        try:
            txt = pytesseract.image_to_string(crop, config="--psm 11 --oem 3")
        except Exception:
            txt = ""
        parsed = parse_candidates(txt, sheet, valid_lots, house_to_lot)
        parsed["raw"] = txt.strip().replace("\n", " | ")[:160]
        parsed["verified"] = parsed["match_via"] in ("lot_exact", "lot+house", "house_911", "po_ref")
        results[str(pid)] = parsed
        if use_glm and not parsed["verified"] and ink_px >= 20:
            glm_queue.append((pid, crop))

    # Second pass: glm-ocr (<= 4 workers!) for unmatched/ambiguous polygons
    glm_improved = 0
    if use_glm and glm_queue:
        def worker(item):
            pid, crop = item
            try:
                return pid, call_glm_ocr(crop)
            except Exception as e:
                return pid, ""
        with ThreadPoolExecutor(max_workers=GLM_WORKERS) as ex:
            futs = [ex.submit(worker, it) for it in glm_queue]
            for fut in as_completed(futs):
                pid, gtxt = fut.result()
                if not gtxt:
                    continue
                gp = parse_candidates(gtxt, sheet, valid_lots, house_to_lot)
                if gp["match_via"] in ("lot_exact", "lot+house", "house_911", "po_ref", "lot_multi", "lot_fuzzy") or (
                    not results[str(pid)]["lot"] and gp["lot"]
                ):
                    gp["raw"] = f"GLM:{gtxt[:140]}"
                    gp["verified"] = gp["match_via"] in ("lot_exact", "lot+house", "house_911", "po_ref")
                    results[str(pid)] = gp
                    glm_improved += 1
                else:
                    results[str(pid)]["raw"] = f"GLM:{gtxt[:140]}"

    # Summary
    n_tot = len(pdata["parcels"])
    n_ver = sum(1 for v in results.values() if v["verified"])
    n_lot = sum(1 for v in results.values() if v["lot"] or v["po_ref"])
    out = {
        "sheet": sheet,
        "n_polys": n_tot,
        "n_with_label": n_lot,
        "n_verified": n_ver,
        "glm_queried": len(glm_queue),
        "glm_improved": glm_improved,
        "labels": results,
    }
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"OCR map_{sheet:>3}: {n_lot:3d}/{n_tot:3d} labeled  ({n_ver:3d} verified)  glm={glm_improved}/{len(glm_queue)}", flush=True)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_glm = "--no-glm" not in sys.argv
    sheets = args or [s for s in C.ALL_SHEETS if s != "22G"]
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    for s in sheets:
        ocr_sheet(s, tax_roll, use_glm=use_glm)


if __name__ == "__main__":
    main()
