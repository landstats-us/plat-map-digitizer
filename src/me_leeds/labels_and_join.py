"""Stage 4+6b: High-recall parcel labeling via local glm-ocr (<= 3 workers, cached)
on UNBUTCHERED crisp 1-bit masked polygon crops, joined with the 2027 Leeds Real
Estate Tax Commitment Book.

Crucial lesson learned from v1: connected-component filtering with h>=10 deleted
hyphens ('73-8A' -> '73 8A', '14-1' -> '14 1' -> fake '1') and thick11 eroded bold
lot IDs. Sending the UNTOUCHED original crisp 1-bit raster masked strictly to the
slightly eroded parcel polygon (white outside) preserves every hyphen, apostrophe,
decimal, and bold lot ID cleanly for glm-ocr (~18 crops/s @ 3 workers!).

For very large parcels (max dim > 800 px), we detect glyph-dense regions inside the
mask using a gentle dilation on thin ink and send a clean padded full-parcel crop
(<= 896 px) — or a montage of the top interior ink regions on Pass 2.

Also applies clean text normalization and safe OCR-confusable matching (never
stripping digit-digit hyphens!), prefers compound lot IDs (with '-' or letter)
over bare digits, resolves zoning-split duplicate claims without double-counting
total_value (is_partial=True), and nests '-ON' / fractional accounts into
secondary_accounts JSONB.
"""
from __future__ import annotations
import base64, concurrent.futures, json, os, re, time, urllib.request
from collections import Counter, defaultdict
import numpy as np
import cv2
cv2.setNumThreads(1)
import config as C
import geo_utils as G

GLM_URL = "http://localhost:8000/v1/chat/completions"
GLM_MODEL = "glm-ocr"
MAX_WORKERS = 3   # strictly capped <= 3 (shared across sibling agents!)
CACHE_PATH = os.path.join(C.WORK_DIR, "glm_ocr_cache_v2.json")

ZONING_TOKENS = {
    "LR", "RR", "PA", "RP", "GR", "C", "SP", "I", "R", "S", "ROAD", "RD", "ST",
    "AVE", "LN", "DR", "WAY", "RW", "R/W", "CEM", "CEMETERY", "OWNER", "UNKNOWN",
    "PO", "P/O", "LOT", "LAND", "LAKE", "RIVER", "DEAD", "BROOK", "STREAM",
    "MAINE", "CENTRAL", "POWER", "COMPANY", "RAILROAD", "LINE", "ROUTE",
    "NORTH", "CHURCH", "HILL", "BISHOP", "LEEDS", "WALES", "GREENE", "TURNER",
    "WAYNE", "MONMOUTH", "LIVERMORE", "FALLS", "SPECIAL", "PROTECTION",
    "LEGEND", "SCALE", "INCH", "FEET", "ZONING", "BOUNDARIES", "OUTDATED",
    "CONTACT", "CODE", "ENFORCEMENT", "ASSESSMENT", "PURPOSES", "CONVEYANCES",
    "PROPERTY", "MAP", "TOWN", "ANDROSCOGGIN", "COUNTY", "SEWALL", "OLD", "JAMES",
    "AREA", "NOT", "TO", "ISLAND", "DEANE", "HIGGINS", "GOOGIN", "FISH", "CENTER",
    "TIE", "AC", "ACRES", "MAPPING", "PROBLEM", "DISCONTINUED", "GRISWOLD",
    "BONNEY", "POND", "PITTSTON", "ADDITION", "REGGIES", "KEENES", "CORNER",
    "WADE", "FISH", "ALSTIN", "AUSTIN", "HERRIN", "SABLE", "WOODS", "PLAINS",
    "SHORE", "DR", "DRIVE", "BEACH", "COVE", "POINT", "STINCHFIELD", "QUAKER",
    "RIDGE", "LIBBY", "BRYANT", "GOULD", "BOOTHBY", "BLDG", "B", "P", "M", "N", "E", "W",
}


def load_cache():
    if os.path.exists(CACHE_PATH):
        return json.load(open(CACHE_PATH))
    return {}


def save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    json.dump(cache, open(tmp, "w"))
    os.replace(tmp, CACHE_PATH)


def ask_glm(img_gray: np.ndarray, prompt: str = "Text Recognition:", max_tokens: int = 48) -> str:
    ok, buf = cv2.imencode(".png", img_gray)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode()
    body = {
        "model": GLM_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        GLM_URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                resp = json.loads(r.read())
            return (resp["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            if attempt == 2:
                return ""
            time.sleep(1.0 + attempt)
    return ""


def _pad_resize(img: np.ndarray, pad: int = 16, max_dim: int = 640, min_dim: int = 64) -> np.ndarray:
    im = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    h, w = im.shape
    if max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        # INTER_AREA keeps thin dark text readable when downscaling 1-bit scans
        im = cv2.resize(im, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    elif max(h, w) < min_dim:
        sc = min(2.0, min_dim / max(h, w))
        im = cv2.resize(im, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_CUBIC)
    return im


def _raw_masked_crop(gray_sub: np.ndarray, local_rings: list[np.ndarray], pad_px: int = 0):
    """Mask the UNTOUCHED crisp 1-bit grayscale slice strictly to the parcel polygon
    (white outside). Returns (tight_crop_gray, ink_count) or (None, 0)."""
    H, W = gray_sub.shape
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [local_rings[0].astype(np.int32)], 1)
    for h in local_rings[1:]:
        cv2.fillPoly(mask, [h.astype(np.int32)], 0)
    area = int(mask.sum())
    if area < 150:
        return None, 0
    # Tiny erosion removes only the outer boundary stroke itself (never eats interior text!)
    er = 3 if area > 8000 else (2 if area > 1500 else 1)
    em = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er * 2 + 1, er * 2 + 1)))
    if int(em.sum()) >= 120:
        mask = em
    out = np.where(mask > 0, gray_sub, 255).astype(np.uint8)
    ink = out < C.INK_THRESH
    n_ink = int(ink.sum())
    if n_ink < 25:
        return None, 0
    # Tighten crop tightly around remaining interior ink
    ys, xs = np.where(ink)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(H, int(ys.max()) + 8)
    x0 = max(0, int(xs.min()) - 8)
    x1 = min(W, int(xs.max()) + 8)
    return out[y0:y1, x0:x1], n_ink


def _raw_center_crop_fallback(gray_sub: np.ndarray, local_rings: list[np.ndarray]):
    """For HUGE parcels where resizing the whole polygon to 896px makes a tiny 30px
    lot ID illegible (< 8px tall!), return a clean 1:1 crop centered on the densest
    interior text-sized blob (ignoring thick zoning lines via 1-shot mask only for
    LOCATING the box — the crop pixels themselves are 100% untouched original ink!)."""
    H, W = gray_sub.shape
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [local_rings[0].astype(np.int32)], 1)
    for h in local_rings[1:]:
        cv2.fillPoly(mask, [h.astype(np.int32)], 0)
    em = cv2.erode(mask, np.ones((7, 7), np.uint8))
    if int(em.sum()) > 500:
        mask = em
    out = np.where(mask > 0, gray_sub, 255).astype(np.uint8)
    # Locate text boxes at 0.5x scale (fast!), keeping untouched 1:1 pixels in output!
    sc = 0.5
    small = cv2.resize(out, (max(16, int(W * sc)), max(16, int(H * sc))), interpolation=cv2.INTER_AREA)
    ink_s = (small < 200).astype(np.uint8)
    # Temporarily subtract thick zoning curves JUST to locate label center
    thick_s = cv2.morphologyEx(ink_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    thin_s = ink_s & (~cv2.dilate(thick_s, np.ones((3, 3), np.uint8)))
    # Filter to glyph-like boxes (keeps hyphens when dilating right after)
    n, _, st, _ = cv2.connectedComponentsWithStats(thin_s, 8)
    blob_s = np.zeros_like(thin_s)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 8 <= a <= 900 and max(w, h) <= 65 and min(w, h) >= 2:
            blob_s[y:y + h, x:x + w] = 1
    if not blob_s.any():
        return None
    # Dilate to merge words (like "18-6" or "125 Ac")
    dil = cv2.dilate(blob_s, cv2.getStructuringElement(cv2.MORPH_RECT, (22, 10)))
    nc, _, cst, _ = cv2.connectedComponentsWithStats(dil, 8)
    mask_s = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    dist_s = cv2.distanceTransform(cv2.resize(mask_s, (max(8, mask_s.shape[1] // 2), max(8, mask_s.shape[0] // 2)), interpolation=cv2.INTER_NEAREST), cv2.DIST_L2, 3)
    dmax = float(dist_s.max()) + 1e-6
    cands = []
    for i in range(1, nc):
        bx, by, bw, bh, ba = cst[i]
        if bw < 8 or bh < 7 or bw > 180 or bh > 120:
            continue
        sub_a = int(thin_s[by:by + bh, bx:bx + bw].sum())
        if sub_a < 20:
            continue
        ix = min(dist_s.shape[1] - 1, max(0, int((bx + bw * 0.5) * 0.5)))
        iy = min(dist_s.shape[0] - 1, max(0, int((by + bh * 0.5) * 0.5)))
        cen = float(dist_s[iy, ix]) / dmax
        h_ok = 1.0 if 12 <= bh <= 48 else 0.5
        cands.append(((cen * 1.4 + h_ok * 0.7), bx, by, bw, bh))
    if not cands:
        return None
    cands.sort(reverse=True)
    # Build a clean vertical montage of top 3 untouched 1:1 grayscale crops (padded!)
    strips = []
    for _, bx, by, bw, bh in cands[:3]:
        # convert 0.5x box back to 1:1 coords with generous padding so hyphens/apostrophes stay intact!
        x0 = max(0, int(bx / sc) - 22)
        y0 = max(0, int(by / sc) - 18)
        x1 = min(W, int((bx + bw) / sc) + 22)
        y1 = min(H, int((by + bh) / sc) + 18)
        st_im = _pad_resize(out[y0:y1, x0:x1], pad=12, max_dim=360, min_dim=80)
        strips.append(st_im)
    maxw = max(st.shape[1] for st in strips)
    padded = [cv2.copyMakeBorder(st, 6, 6, 0, maxw - st.shape[1], cv2.BORDER_CONSTANT, value=255) for st in strips]
    return np.vstack(padded)


def norm_lot(s: str) -> str:
    s = s.upper().strip().replace(" ", "").replace("'", "").replace('"', "")
    s = s.strip(".,;:()[]{}-_/")
    parts = []
    for tok in s.split("-"):
        if not tok:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", tok)
        if m:
            parts.append(m.group(1) + m.group(2))
        else:
            parts.append(tok)
    return "-".join(parts)


def alt_lot_keys(s: str) -> set[str]:
    """Normalize digit-letter hyphens ONLY ('14-A' <-> '14A').
    NEVER strip digit-digit hyphens ('14' != '1-4'!)."""
    n = norm_lot(s)
    if not n:
        return set()
    keys = {n}
    keys.add(re.sub(r"(\d)-([A-Z])", r"\1\2", n))
    keys.add(re.sub(r"(\d)([A-Z])", r"\1-\2", n))
    return keys


def _confusable_variants(tok: str) -> set[str]:
    out = {tok}
    subs = [("I", "1"), ("L", "1"), ("O", "0"), ("S", "5"), ("Z", "2"), ("B", "8")]
    for i, ch in enumerate(tok):
        for a, b in subs:
            if ch == a:
                out.add(tok[:i] + b + tok[i + 1:])
            elif ch == b and i > 0:
                out.add(tok[:i] + a + tok[i + 1:])
    return out


def _unwrap_latex(s: str) -> str:
    """Unwrap simple glm-ocr LaTeX like '$ \\mathrm{2 0 0}^{\\circ} 1 8 - 4 $' -> '200° 18-4'."""
    def repl(m):
        inner = m.group(1)
        inner = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", inner)
        inner = re.sub(r"\^\{([^}]*)\}", r" \1 ", inner)
        inner = re.sub(r"_\{([^}]*)\}", r" \1 ", inner)
        inner = re.sub(r"\\circ", "°", inner)
        inner = re.sub(r"\\[a-zA-Z]+", " ", inner)
        # collapse spaced single digits/letters like '1 8 - 4' -> '18-4'
        inner = inner.replace("{", "").replace("}", "")
        inner = re.sub(r"(?<=\b[0-9A-Za-z])\s+(?=[0-9A-Za-z]\b)", "", inner)
        return f" {inner} "
    return re.sub(r"\$([^$]*)\$", repl, s)


def extract_lot_candidates(raw_text: str) -> list[str]:
    """Parse raw glm-ocr output into ordered candidate lot-ID tokens, strongly
    preferring compound IDs (with '-' or letter suffix) over bare digits, and
    rejecting dimensions (apostrophe, decimal, >120), markdown fences, and zoning words."""
    if not raw_text:
        return []
    if "too blurry" in raw_text.lower() or "no discernible" in raw_text.lower():
        return []
    txt = re.sub(r"```[a-z]*|```", " ", raw_text)
    txt = _unwrap_latex(txt)
    txt = txt.replace("–", "-").replace("—", "-").replace("−", "-")

    po_cands = []
    # P/O 6-34 or P/ 6-34 or P/O M11 L26
    for m in re.finditer(r"P/?O?\s*M\.?\s*(\d{1,2})\s*L\.?\s*(\d{1,3}(?:[-A-Za-z0-9]+)?)", txt, re.I):
        po_cands.append(f"PO:{int(m.group(1))}-{norm_lot(m.group(2))}")
    for m in re.finditer(r"P/?O?\s*(\d{1,2})\s*-\s*(\d{1,3}(?:[-A-Za-z0-9]+)?)", txt, re.I):
        po_cands.append(f"PO:{int(m.group(1))}-{norm_lot(m.group(2))}")

    # Join obvious spaced hyphens ("2 - 3" -> "2-3") and spaced trailing letter ("20 A" -> "20A")
    txt = re.sub(r"(\d)\s*-\s*([A-Za-z0-9])", r"\1-\2", txt)
    txt = re.sub(r"\b(\d{1,3})\s+([A-Da-d])\b(?![a-z])", r"\1\2", txt)
    # Remove explicit dimensions ending with ' or " or ° (degrees misread for ')
    txt_nodim = re.sub(r"\b\d+(?:\.\d+)?['′’\"″°]+\s*", " ", txt)
    # Remove explicit acreages like "75Ac", "110 Ac"
    txt_nodim = re.sub(r"\b\d+(?:\.\d+)?\s*Ac(?:res?)?\b", " ", txt_nodim, flags=re.I)

    strong, medium, weak = [], [], []
    for tok in re.split(r"[\s,;\n|]+", txt_nodim):
        # Strip punctuation BUT preserve leading '.' to catch '.058' decimals!
        t = tok.strip().strip("()[]{}:!?*,").rstrip(".")
        if not t or "'" in t or '"' in t or "°" in t or "/" in t:
            continue
        if t.startswith("."):
            continue
        # Handle misread hyphen as dot ONLY for short sublots like '20.3' (never '303.95')
        if "." in t:
            if re.match(r"^\d{1,2}\.\d{1}[A-Za-z]?$", t):
                t = t.replace(".", "-")
            else:
                continue
        tu = t.upper()
        # Strip stray leading lowercase 'r' / 'l' artifacts like 'r69A' -> '69A'
        if re.match(r"^[rRlL]\d{1,3}[A-Z](?:-[A-Z0-9]+)?$", t):
            tu = tu[1:]
        if tu in ZONING_TOKENS or re.match(r"^[A-Z]+$", tu):
            continue
        if re.match(r"^\d+$", tu):
            val = int(tu)
            if 0 < val <= 120:
                weak.append(tu)
            elif 1000 <= val <= 9999:
                # Possible squashed hyphenated lot like '1821' -> '18-2-1' or '18-21'
                s_val = str(val)
                strong.append(f"SQ:{s_val}")
        elif re.match(r"^\d{1,3}[A-Z]?(?:-[A-Z0-9]{1,3}){1,3}$", tu):
            strong.append(tu)
        elif re.match(r"^\d{1,3}[A-Z]{1,2}$", tu):
            medium.append(tu)
        elif re.match(r"^[I|L]\d{1,2}[A-Z]?(?:-[A-Z0-9]+)?$", tu):
            # e.g. 'I2B' -> '12B'
            medium.append("1" + tu[1:])

    seen, out = set(), []
    for c in strong + medium + weak + po_cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def build_roll_index(roll):
    by_pid = defaultdict(list)
    for rec in roll["records"]:
        if rec["is_utility"] or not rec["base_parcelid"]:
            continue
        by_pid[rec["base_parcelid"]].append(rec)

    primary, secondary = {}, {}
    for pid, recs in by_pid.items():
        recs_sorted = sorted(
            recs,
            key=lambda r: (1 if r["is_on_account"] else 0, -(r["total_value"] or 0), -(r["taxacres"] or 0.0), r["tax_account"]),
        )
        primary[pid] = recs_sorted[0]
        if len(recs_sorted) > 1:
            secondary[pid] = recs_sorted[1:]

    map_lookup = defaultdict(set)
    for pid, rec in primary.items():
        mp = rec["map"]
        lot_base = pid.split("-", 1)[1]
        for k in alt_lot_keys(lot_base):
            map_lookup[(mp, k)].add(pid)
    return primary, secondary, map_lookup


def match_token_to_roll(sheet: str, tok: str, map_lookup, primary, geom_acres: float):
    target_map = sheet
    lot_tok = tok
    is_po = False
    if tok.startswith("SQ:"):
        s = tok[3:]
        # Try 3-part ('1821' -> '18-2-1') and 2-part ('1821' -> '18-21') splits; require unique + tight area match!
        splits = [f"{s[:2]}-{s[2]}-{s[3]}", f"{s[:2]}-{s[2:]}", f"{s[0]}-{s[1]}-{s[2:]}", f"{s[0]}-{s[1:]}"]
        hits = set()
        for sp in splits:
            for k in alt_lot_keys(sp):
                hits |= map_lookup.get((target_map, k), set())
        if len(hits) == 1:
            pid = next(iter(hits))
            ta = primary[pid].get("taxacres")
            if ta and ta > 0 and 0.35 <= geom_acres / ta <= 2.8:
                return pid, "squashed_ocr"
        return None, None
    if tok.startswith("PO:"):
        is_po = True
        target_map, lot_tok = tok[3:].split("-", 1)
    hits = set()
    for k in alt_lot_keys(lot_tok):
        hits |= map_lookup.get((target_map, k), set())
    if len(hits) == 1:
        return next(iter(hits)), ("cross_map_po" if is_po else "exact")
    if len(hits) > 1:
        def adiff(p):
            ta = primary[p].get("taxacres")
            return abs(np.log((geom_acres + 0.05) / (ta + 0.05))) if ta and ta > 0 else 9.0
        return min(hits, key=adiff), ("cross_map_po" if is_po else "exact_acre_tiebreak")

    # Single-char OCR confusable (ONLY if unique AND area within 0.25x..4x!)
    chits = set()
    for v in _confusable_variants(norm_lot(lot_tok)):
        for k in alt_lot_keys(v):
            chits |= map_lookup.get((target_map, k), set())
    if len(chits) == 1:
        pid = next(iter(chits))
        ta = primary[pid].get("taxacres")
        if ta and ta > 0 and not (0.25 <= geom_acres / ta <= 4.0):
            return None, None
        return pid, "fuzzy_ocr"
    return None, None


def pick_best_candidate(sheet: str, cands: list[str], map_lookup, primary, geom_acres: float):
    """Evaluate ALL candidates against roll on sheet; pick the best match considering
    both candidate strength (compound '-' / letter vs bare digit) AND taxacres agreement!"""
    matches = []
    for ci, c in enumerate(cands):
        pid, kind = match_token_to_roll(sheet, c, map_lookup, primary, geom_acres)
        if not pid:
            continue
        ta = primary[pid].get("taxacres") or 0.0
        is_compound = ("-" in c or bool(re.search(r"[A-Z]", c))) and not c.startswith("PO:")
        is_po = c.startswith("PO:")
        ar_err = abs(np.log((geom_acres + 0.1) / (ta + 0.1))) if ta > 0 else 1.5
        # Strongly prefer exact compound lot IDs & good area ratio!
        tier = 0 if (kind == "exact" and is_compound) else (
               1 if kind == "exact" else (
               2 if is_po else 3))
        matches.append((tier, ar_err, ci, pid, kind, c))
    if not matches:
        return None, None, None
    matches.sort()
    _, _, _, pid, kind, c = matches[0]
    return pid, kind, c


def main():
    test_n = int(os.environ["LEEDS_OCR_LIMIT"]) if os.environ.get("LEEDS_OCR_LIMIT") else None
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    roll = json.load(open(C.TAX_ROLL_JSON))
    primary, secondary, map_lookup = build_roll_index(roll)

    polys_by_sheet = {}
    for s in C.SHEETS:
        p = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
        polys_by_sheet[s] = {int(it["id"]): it for it in p["parcels"]}

    cache = load_cache()
    print(f"Loaded {len(feats)} polygons, {len(primary)} unique roll parcelids, {len(cache)} cached v2 entries", flush=True)

    by_sheet_feats = defaultdict(list)
    for idx, f in enumerate(feats):
        by_sheet_feats[str(f["properties"]["sheet"])].append((idx, f))

    work_items = []
    limit_left = test_n
    t_prep = time.time()
    for s in sorted(by_sheet_feats.keys(), key=int):
        if limit_left is not None and limit_left <= 0:
            break
        gray = cv2.imread(C.raster_path(s), cv2.IMREAD_GRAYSCALE)
        H_img, W_img = gray.shape
        cnt_s = 0
        for idx, f in by_sheet_feats[s]:
            if limit_left is not None and limit_left <= 0:
                break
            orig_id = f["properties"].get("orig_id")
            po = polys_by_sheet[s].get(int(orig_id)) if orig_id is not None else None
            if po is None:
                continue
            ext = np.asarray(po["rings"][0], float)
            bx0 = max(0, int(ext[:, 0].min()) - 4)
            by0 = max(0, int(ext[:, 1].min()) - 4)
            bx1 = min(W_img, int(ext[:, 0].max()) + 4)
            by1 = min(H_img, int(ext[:, 1].max()) + 4)
            if bx1 <= bx0 + 8 or by1 <= by0 + 8:
                continue
            local_rings = [np.asarray(r, float) - np.array([bx0, by0]) for r in po["rings"]]
            sub_gray = gray[by0:by1, bx0:bx1]
            raw_crop, n_ink = _raw_masked_crop(sub_gray, local_rings)
            if raw_crop is None:
                continue
            ck1 = f"v2p1:{s}:{orig_id}"
            ck2 = f"v2p2:{s}:{orig_id}"
            geom_ac = float(f["properties"]["area_acres_geom"])
            max_side = max(raw_crop.shape)
            if max_side <= 900:
                crop1 = _pad_resize(raw_crop, pad=16, max_dim=768, min_dim=96)
                work_items.append((idx, s, orig_id, geom_ac, ck1, crop1, None, None))
            else:
                # Large parcel: Pass 1 = full downscaled (960px), Pass 2 = 1:1 untouched text-box montage!
                crop1 = _pad_resize(raw_crop, pad=16, max_dim=960, min_dim=96)
                crop2 = _raw_center_crop_fallback(sub_gray, local_rings)
                work_items.append((idx, s, orig_id, geom_ac, ck1, crop1, ck2 if crop2 is not None else None, crop2))
            cnt_s += 1
            if limit_left is not None:
                limit_left -= 1
        del gray
        print(f"  Prepared sheet {s:>2}: {cnt_s:3d} raw crops ({time.time()-t_prep:.1f}s)", flush=True)

    todo1 = [w for w in work_items if w[4] not in cache]
    print(f"Pass 1: {len(work_items)} parcels, {len(todo1)} uncached calls (max_workers={MAX_WORKERS})", flush=True)
    t0 = time.time()
    done = 0

    def run1(it):
        return it[4], ask_glm(it[5], "Text Recognition:", max_tokens=64)

    if todo1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for ck, txt in ex.map(run1, todo1):
                cache[ck] = txt
                done += 1
                if done % 150 == 0 or done == len(todo1):
                    save_cache(cache)
                    dt = time.time() - t0
                    print(f"  Pass 1: {done}/{len(todo1)} ({dt:.1f}s, {done/max(dt,0.1):.1f}/s)", flush=True)

    # Evaluate Pass 1; trigger Pass 2 for unmatched large parcels (or weak-only large parcels!)
    p1_match = {}
    todo2 = []
    for idx, s, orig_id, geom_ac, ck1, _, ck2, crop2 in work_items:
        txt = cache.get(ck1, "")
        cands = extract_lot_candidates(txt)
        pid, kind, tok = pick_best_candidate(s, cands, map_lookup, primary, geom_ac)
        if pid:
            p1_match[idx] = (pid, kind, tok, txt)
        if ck2 and crop2 is not None and ck2 not in cache:
            # Run Pass 2 if unmatched OR if Pass 1 matched with huge area discrepancy (>3x)
            need_p2 = (pid is None)
            if pid is not None:
                ta = primary[pid].get("taxacres") or 0.0
                if ta > 0 and (geom_acres_bad := (geom_ac / ta > 3.5 or ta / max(geom_ac, 0.05) > 3.5)):
                    need_p2 = True
            if need_p2:
                todo2.append((idx, s, orig_id, geom_ac, ck2, crop2))

    print(f"Pass 1 matched {len(p1_match)}/{len(work_items)} parcels. Pass 2 uncached: {len(todo2)}", flush=True)
    if todo2:
        t1 = time.time()
        done2 = 0

        def run2(it):
            return it[4], ask_glm(it[5], "Text Recognition:", max_tokens=48)

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for ck, txt in ex.map(run2, todo2):
                cache[ck] = txt
                done2 += 1
                if done2 % 100 == 0 or done2 == len(todo2):
                    save_cache(cache)
                    print(f"  Pass 2: {done2}/{len(todo2)} ({time.time()-t1:.1f}s)", flush=True)

    # Pass 3: high-res (zero-blur / rotated) targeted pass for still-unmatched Map 15 lots
    # and unmatched >= 0.4ac parcels (especially large rural parcels where Pass 1 downscaled).
    p12_matched = set()
    for idx, s, orig_id, geom_ac, ck1, _, ck2, _ in work_items:
        t1 = cache.get(ck1, "")
        t2 = cache.get(ck2, "") if (ck2 and ck2 in cache) else ""
        if pick_best_candidate(s, extract_lot_candidates(t1), map_lookup, primary, geom_ac)[0] or \
           (t2 and pick_best_candidate(s, extract_lot_candidates(t2), map_lookup, primary, geom_ac)[0]):
            p12_matched.add(idx)

    todo3 = []
    # Re-open sheets only if uncached Pass 3 items exist
    need_p3_by_sheet = defaultdict(list)
    for idx, f in enumerate(feats):
        if idx in p12_matched:
            continue
        fp = f["properties"]
        s = str(fp["sheet"])
        ga = float(fp["area_acres_geom"])
        orig_id = fp.get("orig_id")
        if orig_id is None:
            continue
        if s == "15" or ga >= 0.5:
            ck3a = f"v2p3a:{s}:{orig_id}"
            ck3b = f"v2p3b:{s}:{orig_id}" if s == "15" else None
            if ck3a not in cache or (ck3b and ck3b not in cache):
                need_p3_by_sheet[s].append((idx, orig_id, ga, ck3a, ck3b))

    if need_p3_by_sheet:
        print(f"Pass 3 preparing uncached crops for {sum(len(v) for v in need_p3_by_sheet.values())} unmatched parcels...", flush=True)
        for s in sorted(need_p3_by_sheet.keys(), key=int):
            gray = cv2.imread(C.raster_path(s), cv2.IMREAD_GRAYSCALE)
            H_img, W_img = gray.shape
            # Mask out bottom title block & legend so crops never read Sewall boilerplate
            gray[int(0.865 * H_img):, int(0.72 * W_img):] = 255
            gray[int(0.895 * H_img):, :int(0.46 * W_img)] = 255
            for idx, orig_id, ga, ck3a, ck3b in need_p3_by_sheet[s]:
                po = polys_by_sheet[s].get(int(orig_id))
                if po is None:
                    continue
                ext = np.asarray(po["rings"][0], float)
                bx0 = max(0, int(ext[:, 0].min()) - 4)
                by0 = max(0, int(ext[:, 1].min()) - 4)
                bx1 = min(W_img, int(ext[:, 0].max()) + 4)
                by1 = min(H_img, int(ext[:, 1].max()) + 4)
                if bx1 <= bx0 + 8 or by1 <= by0 + 8:
                    continue
                local_rings = [np.asarray(r, float) - np.array([bx0, by0]) for r in po["rings"]]
                # ZERO erosion for small lots so edge labels survive!
                H_s, W_s = by1 - by0, bx1 - bx0
                mask = np.zeros((H_s, W_s), np.uint8)
                cv2.fillPoly(mask, [local_rings[0].astype(np.int32)], 1)
                for h in local_rings[1:]:
                    cv2.fillPoly(mask, [h.astype(np.int32)], 0)
                sub = np.where(mask > 0, gray[by0:by1, bx0:bx1], 255).astype(np.uint8)
                ink = sub < C.INK_THRESH
                if int(ink.sum()) < 20:
                    continue
                ys, xs = np.where(ink)
                tight = sub[max(0, int(ys.min())-6):min(H_s, int(ys.max())+6),
                            max(0, int(xs.min())-6):min(W_s, int(xs.max())+6)]
                if ck3a not in cache:
                    # High-res 1408px max_dim for crisp 1:1 reading on large parcels!
                    todo3.append((ck3a, _pad_resize(tight, pad=18, max_dim=1408, min_dim=160)))
                if ck3b and ck3b not in cache:
                    # Rotate -35 deg for tilted Map 15 Lakeshore Dr lots!
                    h0, w0 = tight.shape
                    M = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), -35, 1.0)
                    cos, sin = abs(M[0, 0]), abs(M[0, 1])
                    nw, nh = int(h0 * sin + w0 * cos), int(h0 * cos + w0 * sin)
                    M[0, 2] += (nw / 2.0) - w0 / 2.0
                    M[1, 2] += (nh / 2.0) - h0 / 2.0
                    rot = cv2.warpAffine(tight, M, (nw, nh), borderValue=255)
                    todo3.append((ck3b, _pad_resize(rot, pad=18, max_dim=768, min_dim=160)))
            del gray

    if todo3:
        print(f"Pass 3 running {len(todo3)} uncached calls (max_workers={MAX_WORKERS})...", flush=True)
        t3 = time.time()
        done3 = 0
        def run3(it):
            return it[0], ask_glm(it[1], "Text Recognition:", max_tokens=64)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for ck, txt in ex.map(run3, todo3):
                cache[ck] = txt
                done3 += 1
                if done3 % 100 == 0 or done3 == len(todo3):
                    save_cache(cache)
                    print(f"  Pass 3: {done3}/{len(todo3)} ({time.time()-t3:.1f}s)", flush=True)

    # Combine Pass 1, 2, and 3 cleanly (prefer strongest match + closest taxacres)
    raw_matches = {}
    raw_ocr = {}
    work_by_idx = {w[0]: w for w in work_items}
    for idx, f in enumerate(feats):
        fp = f["properties"]
        s = str(fp["sheet"])
        orig_id = fp.get("orig_id")
        geom_ac = float(fp["area_acres_geom"])
        texts = []
        if idx in work_by_idx:
            _, _, _, _, ck1, _, ck2, _ = work_by_idx[idx]
            if ck1 in cache:
                texts.append(("p1", cache[ck1]))
            if ck2 and ck2 in cache:
                texts.append(("p2", cache[ck2]))
        if orig_id is not None:
            for tag, ck in [("p3", f"v2p3a:{s}:{orig_id}"), ("p3r", f"v2p3b:{s}:{orig_id}")]:
                if ck in cache:
                    texts.append((tag, cache[ck]))
        if texts:
            raw_ocr[idx] = " || ".join(t for _, t in texts if t)
        best = None
        for tag, tx in texts:
            cands = extract_lot_candidates(tx)
            pid, kind, tok = pick_best_candidate(s, cands, map_lookup, primary, geom_ac)
            if not pid:
                continue
            ta = primary[pid].get("taxacres") or 0.0
            is_comp = ("-" in tok or bool(re.search(r"[A-Z]", tok))) and not tok.startswith("PO:") and not tok.startswith("SQ:")
            tier = 0 if (kind == "exact" and is_comp) else (1 if kind == "exact" else (2 if kind == "squashed_ocr" else 3))
            ar_err = abs(np.log((geom_ac + 0.1) / (ta + 0.1))) if ta > 0 else 1.5
            cand_key = (tier, ar_err)
            if best is None or cand_key < best[0]:
                klabel = kind if tag == "p1" else f"{kind}_{tag}"
                best = (cand_key, pid, klabel, tok, tx)
        if best is not None:
            _, pid, klabel, tok, tx = best
            raw_matches[idx] = (pid, klabel, tok, tx)

    if test_n is not None:
        print(f"TEST MODE ({test_n}): matched {len(raw_matches)}/{len(work_items)}")
        for idx, m in list(raw_matches.items())[:25]:
            fp = feats[idx]["properties"]
            print(f"  {fp['sheet']:>2} geom={fp['area_acres_geom']:5.2f}ac -> {m[0]:10s} ({m[1]:12s}) tax={str(primary[m[0]]['taxacres']):6s} tok={m[2]!r:8s} ocr={m[3].replace(chr(10),' ')[:55]!r}")
        return

    # Resolve duplicate parcelid claims cleanly (primary carries value; splits get is_partial=True).
    # Guard against stray single-digit '1'..'9' tokens polluting far-away polygons as partials!
    from shapely.geometry import shape
    cents = [shape(f["geometry"]).centroid for f in feats]
    by_pid_claims = defaultdict(list)
    for idx, (pid, kind, tok, raw) in raw_matches.items():
        by_pid_claims[pid].append((idx, kind, tok, raw))

    assigned = {}
    rejected_dup = set()
    for pid, claims in by_pid_claims.items():
        rec = primary[pid]
        ta = rec.get("taxacres") or 0.0
        def score_claim(cl):
            idx, kind, tok, _ = cl
            ga = float(feats[idx]["properties"]["area_acres_geom"])
            tier = 0 if kind.startswith("exact") else (1 if kind.startswith("cross_map") else 2)
            ar_err = abs(np.log((ga + 0.05) / (ta + 0.05))) if ta > 0 else -ga * 0.01
            return (tier, ar_err)
        claims.sort(key=score_claim)
        prim_idx = claims[0][0]
        prim_c = cents[prim_idx]
        for rank, (idx, kind, tok, raw) in enumerate(claims):
            if rank > 0:
                # Reject distant stray bare-integer partial claims (> ~350 m from primary centroid)
                is_bare_small = bool(re.match(r"^\d$", tok))
                d_deg = prim_c.distance(cents[idx])
                if is_bare_small and d_deg > 0.004:
                    rejected_dup.add(idx)
                    continue
            assigned[idx] = (pid, kind if rank == 0 else f"{kind}_partial", tok, raw, rank > 0)

    out_feats = []
    for idx, f in enumerate(feats):
        fp = f["properties"]
        s = str(fp["sheet"])
        ga = float(fp["area_acres_geom"])
        base = {
            "id": int(fp["id"]),
            "parcelid": None,
            "map": s,
            "lot": None,
            "lot_raw": (raw_ocr.get(idx) or "").replace("\n", " ").strip()[:200] or None,
            "is_partial": False,
            "calcacres": round(ga, 4),
            "map_acres": fp.get("acreage_label"),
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
            "source_sheet": f"M{int(s):02d}",
            "source_url": C.pdf_url(s),
            "tax_roll_url": C.TAX_ROLL_URL,
            "note": None,
        }
        if idx in assigned:
            pid, kind, tok, raw, is_part = assigned[idx]
            rec = primary[pid]
            ta = rec.get("taxacres")
            base.update({
                "parcelid": pid,
                "map": rec["map"],
                "lot": pid.split("-", 1)[1],
                "lot_raw": tok,
                "is_partial": is_part,
                "taxacres": None if is_part else ta,
                "area_ratio": round(ga / ta, 3) if (ta and ta > 0 and not is_part) else None,
                "tax_roll_match": kind,
                "tax_account": rec["tax_account"],
                "map_lot_raw": rec["map_lot_raw"],
                "taxyear": rec["taxyear"],
                "owner": rec["owner"],
                "mailing_addr": rec["mailing_addr"],
                "owner_city": rec["owner_city"],
                "owner_state": rec["owner_state"],
                "owner_zip": rec["owner_zip"],
                "situs_addr": rec["situs_addr"],
                "land_value": None if is_part else rec["land_value"],
                "building_value": None if is_part else rec["building_value"],
                "exempt_value": None if is_part else rec["exempt_value"],
                "total_value": None if is_part else rec["total_value"],
                "tax_amount": None if is_part else rec["tax_amount"],
                "exemptions": None if is_part else (rec["exemptions"] or None),
                "deed_ref": rec["deed_ref"],
                "book": rec["book"],
                "page": rec["page_deed"],
                "sale_date": rec["sale_date"],
                "note": "Secondary split fragment (value on primary polygon)" if is_part else None,
            })
            if not is_part and pid in secondary:
                base["secondary_accounts"] = [
                    {
                        "tax_account": r["tax_account"],
                        "map_lot_raw": r["map_lot_raw"],
                        "owner": r["owner"],
                        "is_on_account": r["is_on_account"],
                        "land_value": r["land_value"],
                        "building_value": r["building_value"],
                        "exempt_value": r["exempt_value"],
                        "total_value": r["total_value"],
                        "tax_amount": r["tax_amount"],
                    }
                    for r in secondary[pid]
                ]
        elif raw_ocr.get(idx) and idx not in rejected_dup:
            cands = extract_lot_candidates(raw_ocr[idx])
            if cands and not cands[0].startswith("PO:") and not cands[0].startswith("SQ:") and not re.match(r"^\d$", cands[0]):
                base["lot"] = cands[0]
                base["parcelid"] = f"{s}-{norm_lot(cands[0])}"
        out_feats.append({"type": "Feature", "properties": base, "geometry": f["geometry"]})

    out_path = os.path.join(C.OUTPUT_DIR, "parcels_joined.geojsonl")
    G.write_geojsonl(out_feats, out_path)
    save_cache(cache)

    n_linked_pids = len(by_pid_claims)
    accts_linked = set()
    for pid in by_pid_claims:
        accts_linked.add(primary[pid]["tax_account"])
        for r in secondary.get(pid, []):
            accts_linked.add(r["tax_account"])
    by_acct = {r["tax_account"]: r for r in roll["records"]}
    val_linked = sum(by_acct[a]["total_value"] for a in accts_linked)
    tot_val = roll["reconciliation"]["parsed_totals"]["total"]
    print(f"DONE join v2: {n_linked_pids}/{len(primary)} unique parcelids linked "
          f"({len(accts_linked)}/{roll['reconciliation']['mappable_accounts']} mappable accts, "
          f"${val_linked:,}/${tot_val:,} = {val_linked/tot_val*100:.1f}% value)", flush=True)


if __name__ == "__main__":
    main()
