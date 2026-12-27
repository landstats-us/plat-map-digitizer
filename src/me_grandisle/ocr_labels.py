"""OCR parcel labels (map/lot, owner, deed book/page) from Grand Isle, ME pure-vector PDFs
using local glm-ocr (http://localhost:8000/v1/chat/completions), strictly capped at <= 4 workers.

Because every sheet is a pure-vector PDF with crisp black stroked text, each parcel is rendered
directly from PyMuPDF at high DPI (up to 600 DPI, capped at 1500 px max side) with pixels
outside the parcel polygon faded to soft white so neighboring labels never bleed in.
"""
from __future__ import annotations
import base64
import concurrent.futures
import hashlib
import html
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
import cv2
import numpy as np
import pymupdf
from shapely import wkt as shp_wkt
from shapely.geometry import Polygon

import config as C
import geo_utils as G

OCR_URL = os.environ.get("OCR_URL", C.OCR_URL)
OCR_MODEL = os.environ.get("OCR_MODEL", C.OCR_MODEL)
MAX_WORKERS = min(4, int(os.environ.get("OCR_WORKERS", C.OCR_WORKERS)))
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_TLS = threading.local()

PROMPT = "Text Recognition:\nPreserve spaces and line breaks."

# Grand Isle parcel maps are 1..64; Northern Aroostook Registry deed books are typically 200..2500.
_DEED_RE = re.compile(r"\b(\d{3,4})\s*/\s*(\d{1,4})\b")
_PARCEL_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2}(?:\.\d+)?(?:-[A-Z0-9]+|[A-Z])?)(?!\d)",
    re.I,
)
_DIM_LINE_RE = re.compile(r"^\s*[\d.,'′±+\-\s()\"xX]+\s*$")
_STOP_WORDS_RE = re.compile(
    r"\b(MATCH\s+LINE|EASTERN\s+MAINE\s+RAILWAY|RUE\s+MAIN|U\.?S\.?\s*ROUTE|CHEMIN\s+GRIVOIS|"
    r"CHEMIN\s+CYR|CHEMIN\s+DOUCETTE|CHEMIN\s+DESJARDINS|CHEMIN\s+GENDREAU|CHEMIN\s+CORBIN|"
    r"CHEMIN\s+NOTRE|RUE\s+PINE|RUE\s+DE\s+LA|RUE\s+MT|RUE\s+LEVESQUE|ST\.?\s*JOHN\s+RIVER|"
    r"DAIGLE\s+BROOK|PAULETTE\s+BROOK|LAVOIE\s+LAKE|REVISED\s+JAN|MATTHEW\s+MACDONALD|"
    r"ASSESSMENT\s+PURPOSES|CONVEYANCES|MADAWASKA|VAN\s+BUREN|AROOSTOOK|GRAND\s+ISLE\s+SCALE|"
    r"THIS\s+MAP|THESE\s+MAPS|SCALE\s+OF|PREPARED\s+BY|64\s+MAPS|JAMES\s+W\.?\s*SEWELL|"
    r"REVISED\s+ACCORDING|TOWN\s+OF\s*,?\s*GRAND\s+ISLE|0\s+FEET|ELECTRONICALLY\s+DIGITIZED)\b",
    re.I,
)


def _get_pdf_doc(sheet: str):
    docs = getattr(_TLS, "docs", None)
    if docs is None:
        docs = {}
        _TLS.docs = docs
    if sheet not in docs:
        docs[sheet] = pymupdf.open(C.sheet_pdf_path(sheet))
    return docs[sheet]


def _clean_text(s: str) -> str:
    t = html.unescape(s or "")
    t = re.sub(r"</?(?:table|tr|td|th|br)[^>]*>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    return t.strip()


def _normalize_parcelid(m: str, lot: str) -> tuple[str, str, str]:
    ms = str(int(m))
    ls = lot.upper().replace(" ", "").replace("--", "-").strip(".-,;")
    return ms, ls, f"{ms}/{ls}"


def parse_parcel_ocr(raw_text: str, sheet: str) -> dict:
    cleaned = _clean_text(raw_text)
    if not cleaned:
        return {"parcelid": None, "map": None, "lot": None, "lot_raw": None,
                "owner": None, "deed_ref": None, "book": None, "page": None, "note": None}

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines() if ln.strip()]
    deeds = []
    parcel_cands = []
    owner_lines = []
    note_lines = []

    for ln in lines:
        if _DIM_LINE_RE.match(ln):
            continue
        if _STOP_WORDS_RE.search(ln):
            continue
        # Extract deed refs (3-4 digit book / 1-4 digit page)
        dm = list(_DEED_RE.finditer(ln))
        deed_spans = []
        for match in dm:
            bk, pg = int(match.group(1)), int(match.group(2))
            if 100 <= bk <= 3500 and 1 <= pg <= 2500:
                deeds.append(f"{bk}/{pg}")
                deed_spans.append(match.span())
        # Remove deed strings before searching parcelid
        ln_no_deed = ln
        for b, p in reversed(deed_spans):
            ln_no_deed = ln_no_deed[:b] + " " + ln_no_deed[p:]
        ln_no_deed = re.sub(r"\s+", " ", ln_no_deed).strip()

        # Search Grand Isle Map/Lot patterns (map in 1..64)
        pm = list(_PARCEL_RE.finditer(ln_no_deed))
        p_spans = []
        for match in pm:
            m_num = int(match.group(1))
            lot_s = match.group(2)
            # Filter out obvious fractions/dates like 1/31 or 10/1 or R.O.W. dimensions
            if 1 <= m_num <= 64:
                # Reject if part of a date like 1/31/2018 or trailing 4-digit year
                after = ln_no_deed[match.end():match.end() + 6]
                if re.match(r"^\s*/\s*\d{2,4}", after):
                    continue
                parcel_cands.append((m_num, lot_s, match.group(0)))
                p_spans.append(match.span())

        rem = ln_no_deed
        for b, p in reversed(p_spans):
            rem = rem[:b] + " " + rem[p:]
        rem = re.sub(r"^[\s,;:\-–—.]+|[\s,;:\-–—.]+$", "", re.sub(r"\s+", " ", rem))
        # Drop pure dimension fragments like 100' 250' ±
        if not rem or _DIM_LINE_RE.match(rem):
            continue
        if re.match(r"^(?:\d+['′±\s.,xX-]+)+$", rem):
            continue
        # Detect notes (r.o.w., easement, dump, cemetery, parking, museum, school, etc.)
        if re.search(r"\b(r\.?o\.?w\.?|easement|dump|cemetery|parking|museum|power\s+line|part\s+of|garage|office|launch|center|lot\s*#?)\b", rem, re.I):
            note_lines.append(rem)
            if re.search(r"\b(town|association|church|society|cemetery|museum|school|public\s+service|maine)\b", rem, re.I):
                owner_lines.append(rem)
        else:
            # Must contain at least 2 letters to be an owner line
            if sum(ch.isalpha() for ch in rem) >= 2:
                owner_lines.append(rem)

    map_s = lot_s = pid = lot_raw = None
    if parcel_cands:
        # Prefer first candidate with hyphen/letter or standalone lot token
        m_num, lt, raw = parcel_cands[0]
        map_s, lot_s, pid = _normalize_parcelid(str(m_num), lt)
        lot_raw = raw.strip()

    # Deduplicate deeds preserving order
    uniq_deeds = list(dict.fromkeys(deeds))
    deed_ref = ", ".join(uniq_deeds) if uniq_deeds else None
    book = uniq_deeds[0].split("/")[0] if uniq_deeds else None
    page = uniq_deeds[0].split("/")[1] if uniq_deeds else None
    # Deduplicate owner lines keeping compact string
    owner = ", ".join(dict.fromkeys(owner_lines))[:240] if owner_lines else None
    note = "; ".join(dict.fromkeys(note_lines))[:240] if note_lines else None
    # If multiple parcel candidates exist (e.g. merged parcel or adjacent label leaked), store in note
    if len(parcel_cands) > 1:
        extra = [f"{m}/{l}" for m, l, _ in parcel_cands[1:]]
        extra_uniq = [x for x in dict.fromkeys(extra) if x != pid]
        if extra_uniq:
            tag = "other_labels:" + ",".join(extra_uniq[:5])
            note = f"{note}; {tag}" if note else tag

    return {
        "parcelid": pid,
        "map": map_s,
        "lot": lot_s,
        "lot_raw": lot_raw,
        "owner": owner,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "note": note,
    }


def render_parcel_crop_png(sheet: str, pdf_wkt: str, pad_pt: float = 4.0, mask_outside: bool = True,
                           zoom_boost: float = 1.0) -> bytes | None:
    """Render high-DPI vector crop of a parcel polygon directly from PyMuPDF (bottom-up -> top-down!)."""
    doc = _get_pdf_doc(sheet)
    pg = doc[0]
    H = float(pg.rect.height)
    W = float(pg.rect.width)
    g = shp_wkt.loads(pdf_wkt)
    x0, y0_bu, x1, y1_bu = g.bounds
    # Convert bottom-up PDF pts to top-down PyMuPDF coords
    rx0 = max(0.0, x0 - pad_pt)
    rx1 = min(W, x1 + pad_pt)
    ry0 = max(0.0, H - y1_bu - pad_pt)
    ry1 = min(H, H - y0_bu + pad_pt)
    if rx1 - rx0 < 2.0 or ry1 - ry0 < 2.0:
        return None
    clip = pymupdf.Rect(rx0, ry0, rx1, ry1)
    # Choose DPI: rural sheets have tiny text (need high DPI); cap max side <= 1400 px
    base_dpi = 360.0 if sheet in C.INSET_SHEETS else (580.0 if sheet != "7" else 700.0)
    dpi = base_dpi * zoom_boost
    max_side_pt = max(clip.width, clip.height)
    if max_side_pt * dpi / 72.0 > 1400.0:
        dpi = 1400.0 * 72.0 / max_side_pt
    dpi = max(110.0, min(dpi, 900.0))
    scale = dpi / 72.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()

    if mask_outside:
        # Build polygon mask in crop pixel coords (slightly buffered +2pt to keep labels touching edge)
        mask = np.zeros((pix.height, pix.width), dtype=np.uint8)
        def _draw_poly(poly):
            ext = np.array([[(x - rx0) * scale, ((H - y) - ry0) * scale] for x, y in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(mask, [ext], 255)
            for ring in poly.interiors:
                hole = np.array([[(x - rx0) * scale, ((H - y) - ry0) * scale] for x, y in ring.coords], dtype=np.int32)
                cv2.fillPoly(mask, [hole], 0)
        if g.geom_type == "Polygon":
            _draw_poly(g)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                if sub.geom_type == "Polygon":
                    _draw_poly(sub)
        # Soft fade outside polygon (92% white) so outside neighbor text doesn't confuse OCR
        outside = mask == 0
        img[outside] = (img[outside].astype(np.float32) * 0.08 + 255.0 * 0.92).astype(np.uint8)

    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return buf.tobytes() if ok else None


def call_glm_ocr(png_bytes: bytes, prompt: str = PROMPT) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 512,
        "temperature": 0.0,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(OCR_URL, data=data, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with _OPENER.open(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == 2:
                return ""
            time.sleep(1.5 * (attempt + 1))
    return ""


def process_one(ft: dict) -> tuple[str, dict]:
    p = ft["properties"]
    sheet = str(p["sheet"])
    pdf_wkt = p["pdf_wkt"]
    key = f"{sheet}:{hashlib.md5(pdf_wkt.encode()).hexdigest()[:12]}"
    # Pass 1: masked crisp crop
    png = render_parcel_crop_png(sheet, pdf_wkt, pad_pt=3.0, mask_outside=True, zoom_boost=1.0)
    raw = call_glm_ocr(png) if png else ""
    parsed = parse_parcel_ocr(raw, sheet)
    # Pass 2: if no parcelid found (tiny lot with leader line or rotated label), try padded slightly-faded crop
    if not parsed["parcelid"]:
        png2 = render_parcel_crop_png(sheet, pdf_wkt, pad_pt=12.0, mask_outside=False, zoom_boost=1.2)
        if png2:
            raw2 = call_glm_ocr(png2)
            parsed2 = parse_parcel_ocr(raw2, sheet)
            if parsed2["parcelid"] or (not parsed["owner"] and parsed2["owner"]):
                raw = raw2
                parsed = parsed2
    return key, {"raw": raw, "parsed": parsed, "sheet": sheet, "seq_id": p["seq_id"]}


def main():
    C.ensure_dirs()
    in_path = os.path.join(C.WORK_DIR, "merged_parcels.geojsonl")
    feats = G.read_geojsonl(in_path)
    if not feats:
        raise RuntimeError(f"Missing {in_path}")

    cache = {}
    if os.path.exists(C.OCR_CACHE_JSON):
        with open(C.OCR_CACHE_JSON) as f:
            cache = json.load(f)

    todo = []
    for ft in feats:
        p = ft["properties"]
        key = f"{p['sheet']}:{hashlib.md5(p['pdf_wkt'].encode()).hexdigest()[:12]}"
        if key not in cache:
            todo.append(ft)
    print(f"OCR total={len(feats)}, cached={len(feats)-len(todo)}, todo={len(todo)}, workers={MAX_WORKERS}")

    t0 = time.time()
    done = 0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(process_one, ft) for ft in todo]
            for fut in concurrent.futures.as_completed(futs):
                key, val = fut.result()
                cache[key] = val
                done += 1
                if done % 25 == 0 or done == len(todo):
                    with open(C.OCR_CACHE_JSON, "w") as f:
                        json.dump(cache, f)
                    dt = time.time() - t0
                    rate = done / max(dt, 0.1)
                    eta = (len(todo) - done) / max(rate, 0.01)
                    print(f"  OCR {done}/{len(todo)} ({rate:.2f}/s, ETA {eta:.0f}s)")

    # Always re-parse from cached raw text (so parser improvements apply instantaneously!)
    out_feats = []
    n_pid = n_own = n_deed = 0
    for idx, ft in enumerate(feats, 1):
        p = ft["properties"]
        sheet = str(p["sheet"])
        key = f"{sheet}:{hashlib.md5(p['pdf_wkt'].encode()).hexdigest()[:12]}"
        raw = cache.get(key, {}).get("raw", "")
        parsed = parse_parcel_ocr(raw, sheet)
        if parsed["parcelid"]:
            n_pid += 1
        if parsed["owner"]:
            n_own += 1
        if parsed["deed_ref"]:
            n_deed += 1
        props = {
            "parcelid": parsed["parcelid"] or f"UNK_{sheet}_{idx}",
            "map": parsed["map"] or sheet,
            "lot": parsed["lot"],
            "lot_raw": parsed["lot_raw"],
            "tier": p["tier"],
            "source_sheet": sheet,
            "source_url": C.sheet_source_url(sheet),
            "calcacres": p["calcacres"],
            "tax_roll_match": "map_label" if parsed["parcelid"] else "unmatched",
            "owner": parsed["owner"],
            "deed_ref": parsed["deed_ref"],
            "book": parsed["book"],
            "page": parsed["page"],
            "taxyear": C.TAX_YEAR,
            "note": parsed["note"],
            "label_raw": raw[:500] if raw else None,
        }
        out_feats.append({"type": "Feature", "properties": props, "geometry": ft["geometry"]})

    G.write_geojsonl(C.PARCELS_GEOJSONL, out_feats)
    print(f"Saved {C.PARCELS_GEOJSONL}: {len(out_feats)} parcels | "
          f"parcelid={n_pid} ({100*n_pid/len(out_feats):.1f}%) | "
          f"owner={n_own} ({100*n_own/len(out_feats):.1f}%) | "
          f"deed_ref={n_deed} ({100*n_deed/len(out_feats):.1f}%)")


if __name__ == "__main__":
    main()
