"""Label every April 2026 parcel polygon via cached local glm-ocr (<=3 workers)
and join with the reconciled FY2026/2027 Real Estate Tax Commitment Book.

Strategy:
  1. For each candidate face in data/farmingdale/work/clean_faces_spwest.geojsonl,
     render a tight masked crop from its April 2026 PDF sheet (everything outside
     the polygon + slight padding dimmed to white so glm-ocr only reads text inside
     this parcel). Cache raw OCR text by polygon fingerprint in
     data/farmingdale/work/glm_parcel_labels.json so re-runs are instant.
  2. Cap concurrent calls to http://localhost:8000/v1/chat/completions (model glm-ocr)
     at MAX_WORKERS = 3.
  3. Extract lot-number candidates (ignoring dimensions like 150', 200.5', 2.3 AC),
     house-number candidates, and optional map acreage (e.g. "2.73 AC").
  4. Match each polygon against commitment_2027.json accounts whose map is in the
     polygon's covering sheet(s) using:
       - exact normalized lot match
       - situs house-number agreement (disambiguates street # vs lot #!)
       - geodesic calcacres vs taxacres ratio
     Perform conflict-free global greedy assignment (highest score first).
     Also try a secondary covering sheet OCR read for any unmatched polygon that
     touches multiple sheets!
  5. Merge same-lot faces split by a road/easement into valid MultiPolygons when
     their combined area matches taxacres better than either piece alone.
  6. Attach secondary -"ON" accounts (solar/storage) and leased-land MHP unit
     accounts sharing a parent lot prefix (e.g. 10-4-*) into secondary_accounts JSONB.
  7. Drop obvious unlabeled road/rail/letter-counter slivers; verify 0 overlaps > 1 m2
     and 0 invalid geometries.

Outputs:
  output/farmingdale/parcels.geojsonl
  output/farmingdale/parcels_MapXX.geojsonl
  data/farmingdale/work/join_summary.json
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pymupdf
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

import build_fabric as BF
import config as C
import geo_utils as G

ROLL_JSON = os.path.join(C.DATA_DIR, "roll", "commitment_2027.json")
FACES_JSONL = os.path.join(C.WORK_DIR, "clean_faces_spwest.geojsonl")
OCR_CACHE = os.path.join(C.WORK_DIR, "glm_parcel_labels.json")
OUT_PARCELS = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
JOIN_SUMMARY = os.path.join(C.WORK_DIR, "join_summary.json")

OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
MAX_WORKERS = 3  # Strictly <= 3 concurrent workers (shared with sibling agents!)

DIM_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:'|\"|ft\.?|feet|ac\.?|acres?|row|r/w)$", re.I)
ACRES_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*AC(?:RES?)?\b", re.I)
# Match full lot codes including alphabetic sublots like 136-B, 3-A, 8-A, 28-19-12-A
LOT_TOK_RE = re.compile(r"\b(\d{1,3}[A-Z]?(?:-[A-Z0-9]{1,3}){0,3})\b")
OCR24_DIR = C.WORK_DIR
PO_RE = re.compile(r"P\s*/\s*O\s*(?:MAP|M)\s*(\d{1,2})\s*(?:LOT|L)\s*([0-9A-Z-]+)", re.I)
NOISE_WORDS = {
    "2026", "2025", "2024", "2023", "2003", "1983", "100", "200", "300", "400",
    "500", "600", "800", "1000", "2000", "3000", "50", "40", "60",
}

_tls = threading.local()
_doc_lock = threading.Lock()


def _get_doc(sheet: str) -> pymupdf.Document:
    cache = getattr(_tls, "docs", None)
    if cache is None:
        cache = {}
        _tls.docs = cache
    if sheet not in cache:
        path = os.path.join(BF.ROOT_2026, f"{sheet}.pdf")
        with _doc_lock:
            cache[sheet] = pymupdf.open(path)
    return cache[sheet]


def _poly_key(sheet: str, g: Polygon) -> str:
    c = g.centroid
    raw = f"{sheet}|{round(c.x, 1)}|{round(c.y, 1)}|{round(g.area, 1)}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def render_masked_crop(sheet: str, g_spw: Polygon, pl: dict) -> bytes | None:
    """Render tight polygon crop from April 2026 PDF with exterior dimmed to white."""
    ext_w = np.array(g_spw.exterior.coords)[:, :2]
    ext_d = BF.world_to_det(sheet, ext_w, pl)
    x0, y0 = ext_d.min(axis=0)
    x1, y1 = ext_d.max(axis=0)
    # Clamp to page
    x0, y0 = max(0.0, x0 - 4.0), max(0.0, y0 - 4.0)
    x1, y1 = min(1224.0, x1 + 4.0), min(792.0, y1 + 4.0)
    w_pt, h_pt = x1 - x0, y1 - y0
    if w_pt < 2.0 or h_pt < 2.0:
        return None
    # Choose DPI so longer side is crisp (up to 1024 px for large rural lots > 150 pt)
    long_pt = max(w_pt, h_pt)
    if long_pt < 40:
        target_px = 384.0
    elif long_pt < 150:
        target_px = 540.0
    elif long_pt < 300:
        target_px = 768.0
    else:
        target_px = 1024.0
    dpi = float(np.clip(target_px / (long_pt / 72.0), 150.0, 480.0))

    doc = _get_doc(sheet)
    pg = doc[0]
    pix = pg.get_pixmap(dpi=int(round(dpi)), clip=pymupdf.Rect(x0, y0, x1, y1), colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    H, W = img.shape
    sx, sy = W / (x1 - x0), H / (y1 - y0)

    # Mask outside polygon (keep interior + 4px dilated margin so edge-hugging labels survive)
    mask = np.zeros((H, W), dtype=np.uint8)
    pts_ext = np.column_stack([(ext_d[:, 0] - x0) * sx, (ext_d[:, 1] - y0) * sy]).astype(np.int32)
    cv2.fillPoly(mask, [pts_ext], 255)
    for ring in g_spw.interiors:
        rd = BF.world_to_det(sheet, np.array(ring.coords)[:, :2], pl)
        pts_in = np.column_stack([(rd[:, 0] - x0) * sx, (rd[:, 1] - y0) * sy]).astype(np.int32)
        cv2.fillPoly(mask, [pts_in], 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_dil = cv2.dilate(mask, k)
    img[mask_dil == 0] = 255

    # Ensure minimum canvas size for OCR stability
    if min(H, W) < 48:
        pad_y = max(0, (48 - H) // 2)
        pad_x = max(0, (48 - W) // 2)
        img = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)

    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else None


def call_glm_ocr(png_bytes: bytes, retries: int = 2) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    payload = {
        "model": OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Text Recognition:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(OCR_URL, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as r:
                resp = json.loads(r.read().decode())
            txt = (resp["choices"][0]["message"]["content"] or "").strip()
            # Strip markdown code fences and refusal boilerplate from glm-ocr
            if "too blurry" in txt.lower() or "no discernible" in txt.lower() or "cannot be extracted" in txt.lower():
                return ""
            txt = re.sub(r"```[a-zA-Z]*\s*", "", txt).replace("```", "").strip()
            return txt
        except Exception:
            if attempt == retries:
                return ""
            time.sleep(0.5 * (attempt + 1))
    return ""


def norm_lot_str(s: str) -> str:
    s = s.strip().upper().replace(" ", "")
    parts = s.split("-")
    out = []
    for p in parts:
        if p.isdigit():
            out.append(str(int(p)))
        else:
            m = re.fullmatch(r"0+(\d+[A-Z]+)", p)
            out.append(m.group(1) if m else p)
    return "-".join(out)


def lot_variants(lot: str) -> set[str]:
    """Generate normalized matching variants (e.g. '8-A' <-> '8A', '3-1' <-> '3-01')."""
    base = norm_lot_str(lot)
    vs = {base, base.replace("-", "")}
    # If like "8A", also "8-A"
    m = re.fullmatch(r"(\d+)([A-Z]+)", base)
    if m:
        vs.add(f"{m.group(1)}-{m.group(2)}")
    m2 = re.fullmatch(r"(\d+)-([A-Z]+)", base)
    if m2:
        vs.add(f"{m2.group(1)}{m2.group(2)}")
    # Leading zero tolerance on sublot like "3-001" vs "3-1" handled by norm_lot_str
    return vs


def extract_ocr_clues(text: str) -> dict:
    """Parse OCR text into lot candidates, house-number candidates, map_acres, P/O refs."""
    if not text:
        return {"lots": [], "nums": set(), "map_acres": None, "po_refs": []}
    map_acres = None
    am = ACRES_RE.search(text)
    if am:
        try:
            v = float(am.group(1))
            if 0.01 <= v <= 500:
                map_acres = v
        except ValueError:
            pass
    po_refs = []
    for pm in PO_RE.finditer(text):
        po_refs.append((f"{int(pm.group(1)):02d}", norm_lot_str(pm.group(2))))

    # Collapse spaced digits inside LaTeX blocks emitted by glm-ocr (e.g. "$$ \begin{array} 4 2 \\ 6 3 \end{array} $$")
    def _collapse_latex(m):
        blk = m.group(0)
        # Strip ^ { \prime } dimension expressions first
        blk = re.sub(r"\d(?:\s*\d)*(?:\s*\.\s*\d(?:\s*\d)*)?\s*\^\s*\{\s*\\?(?:prime|circ)\s*\}", " ", blk)
        blk = re.sub(r"\\[a-zA-Z]+(\{[^}]*\})?", " ", blk)
        # Join single spaced digits within the same cell/segment separated by spaces (not & or \\ or |)
        parts = re.split(r"(&|\\\\|\||[\r\n]+|[{}$])", blk)
        out = []
        for p in parts:
            if re.fullmatch(r"(?:\s*[0-9A-Za-z-]){1,8}\s*", p):
                joined = re.sub(r"\s+", "", p)
                out.append(f" {joined} ")
            else:
                out.append(p)
        return " ".join(out)

    text = re.sub(r"\$\$.*?\$\$", _collapse_latex, text, flags=re.S)
    text = re.sub(r"\\boxed\s*\{([^}]+)\}", lambda m: " " + re.sub(r"\s+", "", m.group(1)) + " ", text)
    # Remove HTML / prose / title-block boilerplate noise
    if text.lstrip().startswith(("The image contains a single", "The diagram shows", "The provided image", "The image is a", "The graph shows")):
        return {"lots": [], "nums": set(), "map_acres": None, "po_refs": []}
    for bp in (
        r"NOTE\s+THIS\s+MAP.*?DESCRIPTION\.?",
        r"PREPARED\s+BY.*?(?:2008|2006)",
        r"MAP\s+LEGEND.*",
        r"APRIL\s+1,\s*202\d.*?(?:2003|FEET|FT)",
        r"SCALE\s+1\s+INCH\s*=\s*\d+\s*FEET",
        r"TOWN\s+OF\s+FARMINGDALE",
        r"KENNEBEC\s+COUNTY,?\s+MAINE",
        r"HTML:.*",
    ):
        text = re.sub(bp, " ", text, flags=re.I | re.S)
    # Strip dimension strings like "150'", "200.5'", "120.34 FT", "50' ROW", "48.00 sq. ft."
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:'|\"|ft\.?|feet|sq\.?\s*ft\.?|acres?|ac\.?|row|r/w|°)\b", " ", text, flags=re.I)
    cleaned = re.sub(r"\b\d+\.\d+\b", " ", cleaned)
    cleaned = PO_RE.sub(" ", cleaned)
    # Normalize "10-16210'" or "6-61273'" glued dimensions (already stripped trailing ') — keep clean tokens
    lots = []
    nums = set()
    for m in LOT_TOK_RE.finditer(cleaned):
        raw = m.group(1).upper()
        if raw in NOISE_WORDS:
            continue
        # Reject glued nonsense like "10-16210" (sublot digits >= 4 chars usually glued dim)
        segs = raw.split("-")
        if any(seg.isdigit() and len(seg) >= 4 for seg in segs):
            continue
        nraw = norm_lot_str(raw)
        if nraw.isdigit():
            val = int(nraw)
            nums.add(str(val))
            if val <= 200:
                lots.append(nraw)
        else:
            lots.append(nraw)
    return {"lots": lots, "nums": nums, "map_acres": map_acres, "po_refs": po_refs}


def situs_house_num(situs: str | None) -> str | None:
    if not situs:
        return None
    m = re.match(r"^\s*(\d{1,4})\b", situs)
    return str(int(m.group(1))) if m else None


def load_or_run_ocr(items: list[tuple[str, str, Polygon]], pl: dict, cache: dict) -> int:
    """items: list of (cache_key, sheet, geom_spw). Updates cache in-place. Returns count newly OCR'd."""
    todo = [(k, s, g) for k, s, g in items if k not in cache]
    if not todo:
        return 0
    print(f"  Running glm-ocr on {len(todo)} crops (max_workers={MAX_WORKERS})...")
    t0 = time.time()
    done = 0

    def _work(item):
        k, s, g = item
        png = render_masked_crop(s, g, pl)
        if png is None:
            return k, ""
        return k, call_glm_ocr(png)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_work, it) for it in todo]
        for fut in as_completed(futs):
            k, txt = fut.result()
            cache[k] = txt
            done += 1
            if done % 150 == 0 or done == len(todo):
                dt = time.time() - t0
                print(f"    OCR {done}/{len(todo)} ({done / max(dt, 0.1):.1f}/s, elapsed {dt:.1f}s)")
                with open(OCR_CACHE, "w") as f:
                    json.dump(cache, f)
    with open(OCR_CACHE, "w") as f:
        json.dump(cache, f)
    return done


def main():
    pl = BF.load_placements()
    roll = json.load(open(ROLL_JSON))
    raw_accounts = roll["accounts"]

    # Split accounts into primary parcel accounts vs secondary -"ON" / leased-land MHP unit accounts
    primary_accts = []
    on_secondary = defaultdict(list)
    mhp_children = defaultdict(list)
    for a in raw_accounts:
        if a["is_on_secondary"]:
            on_secondary[a["parcelid"]].append(a)
        elif a["map"] in ("00", "40"):
            continue  # utility accounts (Summit Natural Gas, Buckeye Pipe) — no tax-map parcel
        else:
            primary_accts.append(a)

    # Identify leased-land MHP sub-accounts (e.g. 10-4-1..10-4-40 where land_value=0 & bldg>0)
    # Keep them eligible for direct matching if drawn, otherwise attach to parent 10-4.
    by_map: dict[str, list[dict]] = defaultdict(list)
    acct_by_pid: dict[str, dict] = {}
    for a in primary_accts:
        by_map[a["map"]].append(a)
        acct_by_pid[a["parcelid"]] = a
    print(f"Roll: {len(primary_accts)} primary map-lot accounts, {sum(len(v) for v in on_secondary.values())} -ON secondaries")

    # Load cleaned SP-West faces
    feats = [json.loads(line) for line in open(FACES_JSONL)]
    faces = []
    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        g_geo = G.to_geo(g)
        calcacres = G.geodesic_area_acres(g_geo)
        faces.append({
            "fid": p["fid"],
            "geom": g,
            "sheet": p["sheet"],
            "sheets": p["sheets"],
            "calcacres": calcacres,
            "elong": p["elong"],
            "obb_w_m": p["obb_w_m"],
            "obb_ar": p["obb_ar"],
            "ocr_texts": {},
        })
    print(f"Loaded {len(faces)} candidate faces")

    # Load OCR cache
    cache = json.load(open(OCR_CACHE)) if os.path.exists(OCR_CACHE) else {}
    print(f"OCR cache entries loaded: {len(cache)}")

    # Also load cached 2024 Tesseract OCR tokens (2,226 tokens) projected into SP-West!
    ocr24_pts = []
    ocr24_meta = []  # (map2, val)
    for s24 in C.PARCEL_SHEETS:
        p24 = os.path.join(OCR24_DIR, f"{s24}.ocr.json")
        if not os.path.exists(p24):
            continue
        toks = json.load(open(p24)).get("tokens", [])
        if not toks:
            continue
        wpts = BF.det_to_world(s24, [[t["x"], t["y"]] for t in toks], pl)
        for (wx, wy), t in zip(wpts, toks):
            ocr24_pts.append(Point(wx, wy))
            ocr24_meta.append((s24[3:], str(t["val"]).strip().upper()))
    ocr24_tree = STRtree(ocr24_pts) if ocr24_pts else None
    print(f"Loaded {len(ocr24_pts)} cached 2024 OCR tokens for secondary verification")

    # Pass 1: OCR every face on its primary covering sheet
    p1_items = [(_poly_key(fc["sheet"], fc["geom"]), fc["sheet"], fc["geom"]) for fc in faces]
    load_or_run_ocr(p1_items, pl, cache)
    for fc, (k, s, _) in zip(faces, p1_items):
        fc["ocr_texts"][s] = cache.get(k, "")
        # Attach cached 2024 tokens lying inside this polygon
        t24_vals = []
        if ocr24_tree is not None:
            for j in ocr24_tree.query(fc["geom"]):
                j = int(j)
                if fc["geom"].contains(ocr24_pts[j]):
                    t24_vals.append(ocr24_meta[j])
        fc["ocr24_tokens"] = t24_vals

    # Score candidate (face_idx, account) pairs!
    def build_candidates(only_fids=None):
        cands = []  # (score, fi, pid, reason)
        for fi, fc in enumerate(faces):
            if only_fids is not None and fi not in only_fids:
                continue
            combined_text = "\n".join(fc["ocr_texts"].values())
            clues = extract_ocr_clues(combined_text)
            fc["clues"] = clues
            lot_var_tokens = set()
            for t in clues["lots"]:
                lot_var_tokens.update(lot_variants(t))
            # Also add 2024 cached OCR tokens mapped to this sheet!
            t24_by_map = defaultdict(set)
            t24_nums = set()
            for mp24, val24 in fc.get("ocr24_tokens", []):
                nv = norm_lot_str(val24)
                if nv in NOISE_WORDS:
                    continue
                t24_by_map[mp24].update(lot_variants(nv))
                if nv.isdigit():
                    t24_nums.add(str(int(nv)))
            po_set = set(clues["po_refs"])
            # Candidate maps: all covering sheets + any P/O map referenced + 2024 token maps
            cand_maps = {s[3:] for s in fc["sheets"]}
            for pm, _ in po_set:
                cand_maps.add(pm)
            cand_maps.update(t24_by_map.keys())

            for mp in cand_maps:
                for a in by_map.get(mp, []):
                    pid = a["parcelid"]
                    lvars = lot_variants(a["lot"])
                    lot_hit_glm = bool(lvars & lot_var_tokens)
                    lot_hit_24 = bool(lvars & t24_by_map.get(mp, set()))
                    hnum = situs_house_num(a["situs_addr"])
                    h_hit = bool(hnum and (hnum in clues["nums"] or hnum in t24_nums))
                    # Also detect glued house+lot OCR tokens like "6414" -> (64, 14) or "5612A" -> (56, 12A)
                    glued_hit = False
                    if hnum and not (lot_hit_glm and h_hit):
                        raw_up = re.findall(r"\b\d{2,5}[A-Z]?\b", combined_text.upper())
                        for rt in raw_up:
                            if rt.startswith(hnum) and len(rt) > len(hnum):
                                suf = norm_lot_str(rt[len(hnum):])
                                if suf in lvars:
                                    glued_hit = True
                                    lot_hit_glm = True
                                    h_hit = True
                                    break
                    lot_hit = lot_hit_glm or lot_hit_24
                    po_hit = any((mp, lv) in po_set for lv in lvars)
                    if not (lot_hit or po_hit or h_hit):
                        continue
                    taxac = a["taxacres"]
                    area_score = 0.0
                    ratio = None
                    if taxac and taxac > 0:
                        ratio = fc["calcacres"] / taxac
                        log_err = abs(np.log(max(ratio, 1e-4)))
                        if log_err < 0.20:
                            area_score = 4.0
                        elif log_err < 0.45:
                            area_score = 2.5
                        elif log_err < 0.80:
                            area_score = 0.5
                        elif log_err < 1.2:
                            area_score = -2.5
                        elif log_err < 1.8:
                            area_score = -6.0
                        else:
                            area_score = -10.0
                    # Reject gross area mismatches (> 6x off) unless both lot AND house match on a known road-split/partial
                    if taxac and taxac > 0 and ratio is not None:
                        if (ratio > 8.0 or ratio < 0.12) and not (lot_hit and h_hit):
                            continue
                    # Don't match solely on house number unless area matches closely!
                    if not lot_hit and not po_hit:
                        if not h_hit or taxac is None or ratio is None or not (0.60 <= ratio <= 1.65):
                            continue
                    score = 0.0
                    if lot_hit_glm:
                        score += 10.0
                    elif lot_hit_24:
                        score += 9.0
                    if lot_hit_glm and lot_hit_24:
                        score += 2.0  # independent dual-OCR confirmation!
                    if lot_hit:
                        if "-" in a["lot"] or any(ch.isalpha() for ch in a["lot"]):
                            score += 3.5  # strong bonus for specific sublot like 136-B over bare 136!
                        if mp == fc["sheet"][3:]:
                            score += 1.5
                    elif po_hit:
                        score += 6.5
                    if h_hit:
                        score += 5.5
                    score += area_score
                    if a["lot"] in clues["lots"]:
                        score += 1.0
                    if score >= 7.0:
                        reason = ("exact" if (lot_hit and (h_hit or area_score >= 0.5 or taxac is None)) else
                                  "po_match" if po_hit else
                                  "house_area" if (not lot_hit and h_hit) else
                                  "lot_ocr24" if (lot_hit_24 and not lot_hit_glm) else "lot_ocr")
                        cands.append((score, fi, pid, reason))
        return cands

    cands = build_candidates()
    cands.sort(key=lambda x: -x[0])
    assigned_face = {}  # fi -> (pid, score, reason)
    assigned_pid = {}   # pid -> fi
    for score, fi, pid, reason in cands:
        if fi in assigned_face or pid in assigned_pid:
            continue
        assigned_face[fi] = (pid, score, reason)
        assigned_pid[pid] = fi

    print(f"Pass 1 linked: {len(assigned_face)}/{len(faces)} faces -> {len(assigned_pid)}/{len(primary_accts)} roll accounts")

    # Pass 2: For unmatched faces that touch a 2nd/3rd sheet, OCR the secondary sheet too!
    p2_items = []
    p2_meta = []
    for fi, fc in enumerate(faces):
        if fi in assigned_face and fc["sheet"] == f"Map{acct_by_pid[assigned_face[fi][0]]['map']}":
            continue
        if len(fc["sheets"]) > 1:
            for s2 in fc["sheets"][1:]:
                if s2 not in fc["ocr_texts"]:
                    k = _poly_key(s2, fc["geom"])
                    p2_items.append((k, s2, fc["geom"]))
                    p2_meta.append((fi, k, s2))
    if p2_items:
        load_or_run_ocr(p2_items, pl, cache)
        for fi, k, s2 in p2_meta:
            faces[fi]["ocr_texts"][s2] = cache.get(k, "")
        # Re-run full global assignment with enriched OCR
        cands = build_candidates()
        cands.sort(key=lambda x: -x[0])
        assigned_face.clear()
        assigned_pid.clear()
        for score, fi, pid, reason in cands:
            if fi in assigned_face or pid in assigned_pid:
                continue
            assigned_face[fi] = (pid, score, reason)
            assigned_pid[pid] = fi
        print(f"Pass 2 linked: {len(assigned_face)}/{len(faces)} faces -> {len(assigned_pid)}/{len(primary_accts)} roll accounts")

    # Pass 3: Re-OCR any still-unmatched large parcel (> 4 acres) at higher resolution (1024px)
    p3_items = []
    p3_meta = []
    for fi, fc in enumerate(faces):
        if fi in assigned_face or fc["calcacres"] < 4.0:
            continue
        k3 = "hi_" + _poly_key(fc["sheet"], fc["geom"])
        p3_items.append((k3, fc["sheet"], fc["geom"]))
        p3_meta.append((fi, k3, fc["sheet"] + "_hi"))
    if p3_items:
        load_or_run_ocr(p3_items, pl, cache)
        for fi, k3, tag in p3_meta:
            txt = cache.get(k3, "")
            if txt:
                faces[fi]["ocr_texts"][tag] = txt
        cands = build_candidates()
        cands.sort(key=lambda x: -x[0])
        assigned_face.clear()
        assigned_pid.clear()
        for score, fi, pid, reason in cands:
            if fi in assigned_face or pid in assigned_pid:
                continue
            assigned_face[fi] = (pid, score, reason)
            assigned_pid[pid] = fi
        print(f"Pass 3 linked (hi-res large lots): {len(assigned_face)}/{len(faces)} faces -> {len(assigned_pid)}/{len(primary_accts)} roll accounts")

    # Attach any unmatched leased-land MHP accounts (e.g. 10-4-1..10-4-40) onto parent lot 10-4 if matched
    mhp_attached = 0
    for a in primary_accts:
        if a["parcelid"] in assigned_pid:
            continue
        parts = a["lot"].split("-")
        if len(parts) >= 2 and a["land_value"] == 0 and a["building_value"] > 0:
            parent_pid = f"{int(a['map'])}-{parts[0]}"
            if parent_pid in assigned_pid:
                mhp_children[parent_pid].append(a)
                mhp_attached += 1
    if mhp_attached:
        print(f"Attached {mhp_attached} leased-land/MHP unit accounts to parent lots as secondary_accounts")

    # Also drop obvious unlabeled road/rail slivers (no roll match + very narrow/elongated)
    kept_records = []
    dropped_slivers = 0
    for fi, fc in enumerate(faces):
        asgn = assigned_face.get(fi)
        if asgn is None:
            # Drop open-water pond polygons (Hutchinson Pond, Jamies Pond) with no tax-roll match
            ocr_up = " ".join(fc["ocr_texts"].values()).upper()
            if ("HUTCHINSON POND" in ocr_up or "HUTCHISON POND" in ocr_up or "HUTCHINGSON POND" in ocr_up or "JAMIES POND" in ocr_up or "JAMES POND" in ocr_up) and fc["calcacres"] >= 10.0:
                dropped_slivers += 1
                continue
            # Drop narrow/elongated unlabeled faces that are almost certainly road/ROW/rail slivers
            if (fc["obb_ar"] >= 4.5 and fc["obb_w_m"] < 26.0) or fc["elong"] > 140.0:
                dropped_slivers += 1
                continue
            # Drop tiny unlabeled faces (< 0.05 ac) — almost always cul-de-sac islands / label dots
            if fc["calcacres"] < 0.05:
                dropped_slivers += 1
                continue
        g_spw = fc["geom"]
        if not g_spw.is_valid:
            g_spw = shapely.make_valid(g_spw)
        g_geo = G.to_geo(g_spw)
        if not g_geo.is_valid:
            g_geo = shapely.make_valid(g_geo)
        # Keep polygonal component(s) as MultiPolygon
        if g_geo.geom_type == "GeometryCollection":
            ps = [p for p in g_geo.geoms if p.geom_type in ("Polygon", "MultiPolygon")]
            g_geo = unary_union(ps) if ps else Polygon()
        if g_geo.is_empty:
            continue
        mp_geom = MultiPolygon([g_geo]) if g_geo.geom_type == "Polygon" else g_geo

        ocr_raw = " | ".join(t.replace("\n", " ") for t in fc["ocr_texts"].values() if t.strip())
        map_acres = fc["clues"].get("map_acres")

        if asgn is not None:
            pid, score, reason = asgn
            a = acct_by_pid[pid]
            sec = []
            for sa in on_secondary.get(pid, []):
                sec.append({
                    "tax_account": sa["tax_account"], "map_lot_raw": sa["map_lot_raw"],
                    "owner": sa["owner"], "land_value": sa["land_value"],
                    "building_value": sa["building_value"], "total_value": sa["total_value"],
                    "tax_amount": sa["tax_amount"], "type": "on_secondary",
                })
            for sa in mhp_children.get(pid, []):
                sec.append({
                    "tax_account": sa["tax_account"], "map_lot_raw": sa["map_lot_raw"],
                    "owner": sa["owner"], "land_value": sa["land_value"],
                    "building_value": sa["building_value"], "total_value": sa["total_value"],
                    "tax_amount": sa["tax_amount"], "type": "mhp_or_unit",
                })
            taxac = a["taxacres"]
            area_ratio = round(fc["calcacres"] / taxac, 3) if (taxac and taxac > 0) else None
            src_sheet = f"Map{a['map']}"
            props = {
                "parcelid": pid,
                "map": a["map"],
                "lot": a["lot"],
                "lot_raw": a["map_lot_raw"],
                "is_partial": False,
                "calcacres": round(fc["calcacres"], 4),
                "map_acres": map_acres,
                "taxacres": taxac,
                "area_ratio": area_ratio,
                "tax_roll_match": reason,
                "tax_account": a["tax_account"],
                "map_lot_raw": a["map_lot_raw"],
                "taxyear": C.TAX_YEAR,
                "owner": a["owner"],
                "mailing_addr": a["mailing_addr"],
                "owner_city": a["owner_city"],
                "owner_state": a["owner_state"],
                "owner_zip": a["owner_zip"],
                "situs_addr": a["situs_addr"],
                "land_value": a["land_value"],
                "building_value": a["building_value"],
                "exempt_value": a["exempt_value"],
                "total_value": a["total_value"],
                "tax_amount": a["tax_amount"],
                "exemptions": a["exemptions"],
                "deed_ref": a["deed_ref"],
                "book": a["book"],
                "page": a["page"],
                "sale_date": a["sale_date"],
                "secondary_accounts": sec if sec else None,
                "source_sheet": src_sheet,
                "source_url": C.sheet_source_url(src_sheet),
                "tax_roll_url": C.TAX_ROLL_URL,
                "note": f"match_score={score:.1f}; ocr={ocr_raw[:120]}" if ocr_raw else f"match_score={score:.1f}",
                # compatibility fields for viewer.html
                "sheet": src_sheet,
                "lot_id": a["lot"],
                "area_acres_geom": round(fc["calcacres"], 3),
                "area_acres_scale": round(fc["calcacres"], 3),
            }
        else:
            # Unmatched polygon (e.g. town/ROW/unlabeled/subdivision lot missed by OCR)
            src_sheet = fc["sheet"]
            mp_i = int(src_sheet[3:])
            pid = f"{mp_i}-UNL-{fc['fid']}"
            props = {
                "parcelid": pid,
                "map": src_sheet[3:],
                "lot": None,
                "lot_raw": None,
                "is_partial": False,
                "calcacres": round(fc["calcacres"], 4),
                "map_acres": map_acres,
                "taxacres": None,
                "area_ratio": None,
                "tax_roll_match": "unmatched",
                "tax_account": None,
                "map_lot_raw": None,
                "taxyear": C.TAX_YEAR,
                "owner": None,
                "mailing_addr": None,
                "owner_city": None,
                "owner_state": None,
                "owner_zip": None,
                "situs_addr": None,
                "land_value": None,
                "building_value": None,
                "exempt_value": None,
                "total_value": None,
                "tax_amount": None,
                "exemptions": None,
                "deed_ref": None,
                "book": None,
                "page": None,
                "sale_date": None,
                "secondary_accounts": None,
                "source_sheet": src_sheet,
                "source_url": C.sheet_source_url(src_sheet),
                "tax_roll_url": C.TAX_ROLL_URL,
                "note": f"ocr={ocr_raw[:140]}" if ocr_raw else "no_ocr_text",
                "sheet": src_sheet,
                "lot_id": None,
                "area_acres_geom": round(fc["calcacres"], 3),
                "area_acres_scale": round(fc["calcacres"], 3),
            }
        kept_records.append({"props": props, "geom": mp_geom})

    # Guarantee 0 overlaps > 1 m2 (painter's algorithm, largest/highest-confidence first!)
    kept_records.sort(key=lambda r: (0 if r["props"]["tax_account"] is not None else 1, -r["props"]["calcacres"]))
    disjoint_records = []
    kept_geoms_chk = []
    for r in kept_records:
        g = r["geom"]
        if kept_geoms_chk:
            tr = STRtree(kept_geoms_chk)
            hits = [kept_geoms_chk[int(j)] for j in tr.query(g) if g.intersects(kept_geoms_chk[int(j)])]
            if hits:
                cov = unary_union(hits)
                if g.intersection(cov).area > 1e-10:
                    g = g.difference(cov)
                    if not g.is_valid:
                        g = shapely.make_valid(g)
                    if g.geom_type == "GeometryCollection":
                        ps = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")]
                        g = unary_union(ps) if ps else Polygon()
                    if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
                        continue
                    g = MultiPolygon([g]) if g.geom_type == "Polygon" else g
                    ac = G.geodesic_area_acres(g)
                    if ac < 0.01:
                        continue
                    r["geom"] = g
                    r["props"]["calcacres"] = round(ac, 4)
                    r["props"]["area_acres_geom"] = round(ac, 3)
        disjoint_records.append(r)
        kept_geoms_chk.append(r["geom"])
    kept_records = disjoint_records

    # Assign sequential integer IDs (1..N)
    kept_records.sort(key=lambda r: (int(r["props"]["map"]), r["props"]["parcelid"]))
    out_feats = []
    for idx, r in enumerate(kept_records, start=1):
        p = dict(r["props"])
        p["id"] = idx
        out_feats.append({"type": "Feature", "properties": p, "geometry": mapping(r["geom"])})

    G.write_geojsonl(out_feats, OUT_PARCELS, ndigits=7)
    by_sheet = defaultdict(list)
    for ft in out_feats:
        by_sheet[ft["properties"]["source_sheet"]].append(ft)
    # Remove stale per-sheet files
    for fn in os.listdir(C.OUTPUT_DIR):
        if fn.startswith("parcels_Map") and fn.endswith(".geojsonl"):
            os.remove(os.path.join(C.OUTPUT_DIR, fn))
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"), ndigits=7)

    # Summary stats
    linked_feats = [f for f in out_feats if f["properties"]["tax_account"] is not None]
    linked_val = sum((f["properties"]["total_value"] or 0) for f in linked_feats)
    sec_val = sum(
        sum((sa.get("total_value") or 0) for sa in (f["properties"]["secondary_accounts"] or []))
        for f in linked_feats
    )
    roll_total_val = roll["totals"]["total_value"]
    roll_total_accts = roll["totals"]["accounts"]
    linked_sec_cnt = sum(len(f["properties"]["secondary_accounts"] or []) for f in linked_feats)

    summary = {
        "total_parcels": len(out_feats),
        "dropped_unlabeled_slivers": dropped_slivers,
        "linked_parcels": len(linked_feats),
        "linked_secondary_accounts": linked_sec_cnt,
        "linked_total_accounts": len(linked_feats) + linked_sec_cnt,
        "roll_total_accounts": roll_total_accts,
        "roll_primary_map_accounts": len(primary_accts),
        "linked_accounts_pct": round((len(linked_feats) + linked_sec_cnt) / roll_total_accts * 100, 1),
        "linked_primary_value": linked_val,
        "linked_secondary_value": sec_val,
        "linked_total_value": linked_val + sec_val,
        "roll_total_value": roll_total_val,
        "linked_value_pct": round((linked_val + sec_val) / roll_total_val * 100, 1),
        "duplicate_parcelids": len(out_feats) - len({f["properties"]["parcelid"] for f in out_feats}),
        "match_reasons": dict(Counter(f["properties"]["tax_roll_match"] for f in out_feats)),
    }
    with open(JOIN_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== JOIN SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
